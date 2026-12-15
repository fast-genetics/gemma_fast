// SPDX-License-Identifier: GPL-3.0-or-later
//! The tests of one trait in the default mode (the changes `lmm_sums` and `lmm_logdet`).
//!
//! GEMMA's method is kept whole: the same grid of lambdas, Brent's solver and Newton's method
//! with the same tolerances and the same tests of their states, the same recursion from
//! `Pab` to `PPab` and `PPPab`, the same formulas for the likelihoods, their derivatives and
//! the three tests, the same places where GEMMA warns, stops or carries a value from one SNP
//! to the next (the search below is `lmm::calc_lambda` statement for statement). What
//! changes is how the sums over people are formed:
//!
//! * **`lmm_sums`.** The first rows of `Pab`, `PPab` and `PPPab` at a lambda are the sums
//!   `Σ_i h_i^k u_a,i u_b,i` (k = 1, 2, 3; `h_i = 1 / (1 + lambda e_i)`; `u` the rotated
//!   covariates, SNP and phenotype). GEMMA forms each with a separate `ddot` over a column of
//!   the table `Uab`, which is stored by rows, so every element of the sum is a load from
//!   another cache line. Here the columns `u_a u_b` (the same products, the same bits as
//!   GEMMA's `Uab`) are stored person after person, and every sum a lambda needs is formed
//!   in one pass, four lanes with fused multiply-adds (`kernels::wdots`). For the lambdas
//!   that every SNP meets (the ends of the grid's intervals, `l_min`, `l_max`, the null
//!   model's lambda), `h`, its square, their traces, the log-determinant and the sums over
//!   the columns without the SNP are computed once per batch; per SNP only the `c + 2`
//!   columns with the SNP are summed. The sums are the same quantities as GEMMA's, rounded
//!   in another order: a relative difference of a few units in the last place of the
//!   largest term.
//! * **`lmm_logdet`.** `Σ_i log|1 + lambda e_i|` of the likelihood is taken as the logarithm
//!   of the product of the factors (`kernels::log_abs_prod`), one logarithm where GEMMA takes
//!   n.
//!
//! The values at a lambda are a function of the SNP and of the bits of the lambda alone, not
//! of what was computed before: so the plain path (one SNP after the other, the portable
//! kernels) and the fast path (threads, speculation, the AVX2 kernels) write the same bytes.
use super::kernels::{log_abs_prod, sum, wdots};
use crate::debug;
use crate::lmm::{get_ab_index, gsl_error, gsl_handler_is_off, gsl_handler_set_off, n_index_of, safe_log, Lmm, SumStat, M_LMM1, M_LMM2, M_LMM3, M_LMM4, M_LMM9};
use crate::mathfunc::safe_sqrt;
use crate::types::Mat;
use fast_gsl::v26::roots::{test_delta, test_interval, Brent, Newton};
use fast_gsl::v26::{cdf, Status};
use fast_libm::Glibc;
use std::cell::RefCell;

/// `h = 1 / (1 + l e)`, `h^2`, and the traces `Σ h`, `Σ h^2` (lane rule).
fn powers(l: f64, eval: &[f64], h: &mut Vec<f64>, h2: &mut Vec<f64>) -> (f64, f64) {
    h.clear();
    h2.clear();
    // GEMMA: v = l * eval (dscal), v += 1, hi = 1 / v
    h.extend(eval.iter().map(|&e| 1.0 / (e * l + 1.0)));
    h2.extend(h.iter().map(|&x| x * x));
    (sum(h), sum(h2))
}

/// `Σ log|1 + l e_i|`: GEMMA's sum of logarithms, or (`lmm_logdet`) the logarithm of the product.
fn logdet(l: f64, eval: &[f64], prod: bool) -> f64 {
    let v = eval.iter().map(move |&e| e * l + 1.0);
    if prod { log_abs_prod(v) } else {
        let mut d = 0.0;
        for x in v { d += safe_log(x.abs()); }
        d
    }
}

/// A lambda every SNP meets, with what does not depend on the SNP.
struct Grid {
    bits: u64,
    h: Vec<f64>,
    h2: Vec<f64>,
    tr1: f64,
    tr2: f64,
    logdet: f64,
    /// Sums over the columns without the SNP, with weights `h` and `h^2` (0 at the others).
    s1: Vec<f64>,
    s2: Vec<f64>,
}

/// What a batch of SNPs shares.
pub(crate) struct Table {
    n_cvt: usize,
    ni_test: usize,
    n_index: usize,
    eval: Vec<f64>,
    /// `u_b` for b = 1 ..= c + 2 at `b - 1` (the covariates, the SNP's place empty, the phenotype).
    u: Vec<Vec<f64>>,
    /// Per index of `Uab`: the column `u_a u_b` without the SNP; empty for those with it.
    fixcol: Vec<Vec<f64>>,
    /// The indices of the columns with the SNP, for b = 1 ..= c + 2.
    snp_idx: Vec<usize>,
    /// The columns without the SNP summed with weight 1 (for `Iab`).
    s0: Vec<f64>,
    ones: Vec<f64>,
    grid: Vec<Grid>,
    prod_logdet: bool,
}

impl Table {
    pub(crate) fn new(lmm: &Lmm, eval: &[f64], utw: &Mat, uty: &[f64]) -> Table {
        let (c, ni_test) = (lmm.n_cvt, lmm.ni_test);
        let n = eval.len();
        let n_index = n_index_of(c);
        let mut u: Vec<Vec<f64>> = Vec::with_capacity(c + 2);
        for b in 1..=c + 2 {
            if b == c + 1 { u.push(Vec::new()); } else if b == c + 2 { u.push(uty.to_vec()); } else { u.push((0..n).map(|i| utw.get(i, b - 1)).collect()); }
        }
        // the columns of `CalcUab(UtW, Uty, Uab)`: `u_b * u_a`
        let mut fixcol = vec![Vec::new(); n_index];
        for a in 1..=c + 2 {
            if a == c + 1 { continue; }
            for b in 1..=a {
                if b == c + 1 { continue; }
                fixcol[get_ab_index(a, b, c)] = (0..n).map(|i| u[b - 1][i] * u[a - 1][i]).collect();
            }
        }
        let snp_idx: Vec<usize> = (1..=c + 2).map(|b| get_ab_index(c + 1, b, c)).collect();
        let ones = vec![1.0; n];
        let fix_idx: Vec<usize> = (0..n_index).filter(|i| !snp_idx.contains(i)).collect();
        let fix_cols: Vec<&[f64]> = fix_idx.iter().map(|&i| fixcol[i].as_slice()).collect();
        let mut s0 = vec![0.0; n_index];
        {
            let mut o = vec![0.0; fix_cols.len()];
            wdots(&[&ones], &fix_cols, &mut o, !crate::par::plain());
            for (k, &i) in fix_idx.iter().enumerate() { s0[i] = o[k]; }
        }
        let prod_logdet = crate::changes::on("lmm_logdet");
        // the lambdas of `CalcLambda`'s grid, as it forms them, and those of the tests
        let interval = safe_log(lmm.l_max / lmm.l_min) / lmm.n_region as f64;
        let mut lambdas: Vec<f64> = (0..=lmm.n_region).map(|i| lmm.l_min * (interval * i as f64).glibc_exp()).collect();
        lambdas.extend([lmm.l_min, lmm.l_max, lmm.l_mle_null]);
        let mut grid: Vec<Grid> = Vec::new();
        for &l in &lambdas {
            if l.is_nan() || grid.iter().any(|g| g.bits == l.to_bits()) { continue; }
            let (mut h, mut h2) = (Vec::new(), Vec::new());
            let (tr1, tr2) = powers(l, eval, &mut h, &mut h2);
            let mut o = vec![0.0; 2 * fix_cols.len()];
            wdots(&[&h, &h2], &fix_cols, &mut o, !crate::par::plain());
            let (mut s1, mut s2) = (vec![0.0; n_index], vec![0.0; n_index]);
            for (k, &i) in fix_idx.iter().enumerate() { s1[i] = o[k]; s2[i] = o[fix_cols.len() + k]; }
            grid.push(Grid { bits: l.to_bits(), logdet: logdet(l, eval, prod_logdet), h, h2, tr1, tr2, s1, s2 });
        }
        Table { n_cvt: c, ni_test, n_index, eval: eval.to_vec(), u, fixcol, snp_idx, s0, ones, grid, prod_logdet }
    }

    fn find(&self, l: f64) -> Option<usize> {
        let b = l.to_bits();
        self.grid.iter().position(|g| g.bits == b)
    }
}

/// What is known of the SNP at hand at one lambda.
struct Slot {
    bits: u64,
    used: u64,
    /// Own powers (a lambda off the grid); for one on the grid only `h3` is kept here.
    h: Vec<f64>,
    h2: Vec<f64>,
    h3: Vec<f64>,
    have_h3: bool,
    tr1: f64,
    tr2: f64,
    logdet: Option<f64>,
    /// The first rows: sums with weights `h`, `h^2`, `h^3`.
    s: [Vec<f64>; 3],
    have: [bool; 3],
    /// `Pab`, `PPab`, `PPPab`.
    m: [Mat; 3],
}

const FREE: usize = 4;

/// One thread's evaluator.
pub(crate) struct Ev<'t> {
    t: &'t Table,
    simd: bool,
    /// The columns with the SNP (`u_b * x`), b = 1 ..= c + 2.
    xcol: Vec<Vec<f64>>,
    /// One slot per lambda of the grid, then [`FREE`] for others.
    slots: Vec<Slot>,
    clock: u64,
    iab: Mat,
    have_iab: bool,
    out: Vec<f64>,
}

/// `CalcPab` (k = 0), `CalcPPab` (k = 1), `CalcPPPab` (k = 2) with `e_mode` 0, from the first
/// row `row0`: GEMMA's recursion over the covariates, statement for statement.
fn recursion(k: usize, n_cvt: usize, row0: &[f64], m: &mut [Mat; 3]) {
    let (lo, hi) = m.split_at_mut(k);
    let out = &mut hi[0];
    for p in 0..=n_cvt + 1 {
        for a in p + 1..=n_cvt + 2 {
            for b in a..=n_cvt + 2 {
                let index_ab = get_ab_index(a, b, n_cvt);
                if p == 0 { out.set(0, index_ab, row0[index_ab]); continue; }
                let index_aw = get_ab_index(a, p, n_cvt);
                let index_bw = get_ab_index(b, p, n_cvt);
                let index_ww = get_ab_index(p, p, n_cvt);
                let v = match k {
                    0 => {
                        let pab = &*out;
                        let ps_ab = pab.get(p - 1, index_ab);
                        let ps_aw = pab.get(p - 1, index_aw);
                        let ps_bw = pab.get(p - 1, index_bw);
                        let ps_ww = pab.get(p - 1, index_ww);
                        if ps_ww != 0.0 { ps_ab - ps_aw * ps_bw / ps_ww } else { ps_ab }
                    }
                    1 => {
                        let (pab, ppab) = (&lo[0], &*out);
                        let ps2_ab = ppab.get(p - 1, index_ab);
                        let ps_aw = pab.get(p - 1, index_aw);
                        let ps_bw = pab.get(p - 1, index_bw);
                        let ps_ww = pab.get(p - 1, index_ww);
                        let ps2_aw = ppab.get(p - 1, index_aw);
                        let ps2_bw = ppab.get(p - 1, index_bw);
                        let ps2_ww = ppab.get(p - 1, index_ww);
                        if ps_ww != 0.0 {
                            let mut p2_ab = ps2_ab + ps_aw * ps_bw * ps2_ww / (ps_ww * ps_ww);
                            p2_ab -= (ps_aw * ps2_bw + ps_bw * ps2_aw) / ps_ww;
                            p2_ab
                        } else { ps2_ab }
                    }
                    _ => {
                        let (pab, ppab, pppab) = (&lo[0], &lo[1], &*out);
                        let ps3_ab = pppab.get(p - 1, index_ab);
                        let ps_aw = pab.get(p - 1, index_aw);
                        let ps_bw = pab.get(p - 1, index_bw);
                        let ps_ww = pab.get(p - 1, index_ww);
                        let ps2_aw = ppab.get(p - 1, index_aw);
                        let ps2_bw = ppab.get(p - 1, index_bw);
                        let ps2_ww = ppab.get(p - 1, index_ww);
                        let ps3_aw = pppab.get(p - 1, index_aw);
                        let ps3_bw = pppab.get(p - 1, index_bw);
                        let ps3_ww = pppab.get(p - 1, index_ww);
                        if ps_ww != 0.0 {
                            let mut p3_ab = ps3_ab - ps_aw * ps_bw * ps2_ww * ps2_ww / (ps_ww * ps_ww * ps_ww);
                            p3_ab -= (ps_aw * ps3_bw + ps_bw * ps3_aw + ps2_aw * ps2_bw) / ps_ww;
                            p3_ab += (ps_aw * ps2_bw * ps2_ww + ps_bw * ps2_aw * ps2_ww + ps_aw * ps_bw * ps3_ww) / (ps_ww * ps_ww);
                            p3_ab
                        } else { ps3_ab }
                    }
                };
                out.set(p, index_ab, v);
            }
        }
    }
}

impl<'t> Ev<'t> {
    pub(crate) fn new(t: &'t Table, simd: bool) -> Ev<'t> {
        let (c, ni) = (t.n_cvt, t.n_index);
        let slot = || Slot {
            bits: 0, used: 0, h: Vec::new(), h2: Vec::new(), h3: Vec::new(), have_h3: false, tr1: 0.0, tr2: 0.0, logdet: None,
            s: [vec![0.0; ni], vec![0.0; ni], vec![0.0; ni]], have: [false; 3],
            m: [Mat::zeros(c + 2, ni), Mat::zeros(c + 2, ni), Mat::zeros(c + 2, ni)],
        };
        let mut slots: Vec<Slot> = (0..t.grid.len() + FREE).map(|_| slot()).collect();
        for s in slots[t.grid.len()..].iter_mut() { s.bits = f64::NAN.to_bits() ^ 1; }
        Ev { t, simd, xcol: vec![Vec::new(); c + 2], slots, clock: 0, iab: Mat::zeros(c + 2, ni), have_iab: false, out: Vec::new() }
    }

    /// The next SNP (`x` = its column of `U'X`): the columns `u_b * x`, as GEMMA's
    /// `CalcUab(UtW, Uty, Utx, Uab)` makes them, and nothing kept.
    pub(crate) fn set_snp(&mut self, x: &[f64]) {
        let c = self.t.n_cvt;
        for b in 1..=c + 2 {
            let col = &mut self.xcol[b - 1];
            col.clear();
            if b == c + 1 { col.extend(x.iter().map(|&v| v * v)); } else { col.extend(self.t.u[b - 1].iter().zip(x).map(|(&u, &v)| u * v)); }
        }
        for s in self.slots.iter_mut() { s.have = [false; 3]; s.have_h3 = false; }
        let g = self.t.grid.len();
        for s in self.slots[g..].iter_mut() { s.bits = f64::NAN.to_bits() ^ 1; s.logdet = None; }
        self.have_iab = false;
    }

    /// The slot of `l` with the first `kmax` of `Pab`, `PPab`, `PPPab` in it.
    fn ensure(&mut self, l: f64, kmax: usize) -> usize {
        let t = self.t;
        let ng = t.grid.len();
        self.clock += 1;
        let k = match t.find(l) {
            Some(g) => g,
            None => {
                let b = l.to_bits();
                match (ng..ng + FREE).find(|&k| self.slots[k].bits == b) {
                    Some(k) => k,
                    None => {
                        let k = (ng..ng + FREE).min_by_key(|&k| self.slots[k].used).unwrap();
                        let s = &mut self.slots[k];
                        s.bits = b;
                        s.have = [false; 3];
                        s.have_h3 = false;
                        s.logdet = None;
                        let (tr1, tr2) = powers(l, &t.eval, &mut s.h, &mut s.h2);
                        s.tr1 = tr1;
                        s.tr2 = tr2;
                        k
                    }
                }
            }
        };
        self.slots[k].used = self.clock;
        let need: Vec<usize> = (0..kmax).filter(|&p| !self.slots[k].have[p]).collect();
        if need.is_empty() { return k; }
        let c = t.n_cvt;
        let s = &mut self.slots[k];
        if need.contains(&2) && !s.have_h3 {
            let (h, h2) = if k < ng { (&t.grid[k].h, &t.grid[k].h2) } else { (&s.h, &s.h2) };
            s.h3.clear();
            s.h3.extend(h2.iter().zip(h.iter()).map(|(&a, &b)| a * b));
            s.have_h3 = true;
        }
        // on the grid, the columns without the SNP are known for h and h^2
        let (known, rest): (Vec<usize>, Vec<usize>) = need.iter().partition(|&&p| k < ng && p < 2);
        let Slot { h, h2, h3, s: sums, .. } = &mut *s;
        let weights: [&[f64]; 3] = if k < ng { [&t.grid[k].h, &t.grid[k].h2, h3] } else { [h, h2, h3] };
        for (group, all) in [(known, false), (rest, true)] {
            if group.is_empty() { continue; }
            let ws: Vec<&[f64]> = group.iter().map(|&p| weights[p]).collect();
            let mut cols: Vec<&[f64]> = self.xcol.iter().map(|v| v.as_slice()).collect();
            let mut idx: Vec<usize> = t.snp_idx.clone();
            if all {
                for (i, f) in t.fixcol.iter().enumerate() { if !f.is_empty() { cols.push(f); idx.push(i); } }
            }
            self.out.resize(ws.len() * cols.len(), 0.0);
            wdots(&ws, &cols, &mut self.out, self.simd);
            for (gi, &p) in group.iter().enumerate() {
                let row = &mut sums[p];
                if !all {
                    let fixed = if p == 0 { &t.grid[k].s1 } else { &t.grid[k].s2 };
                    row.copy_from_slice(fixed);
                }
                for (j, &i) in idx.iter().enumerate() { row[i] = self.out[gi * cols.len() + j]; }
            }
        }
        for p in 0..kmax {
            if !s.have[p] {
                recursion(p, c, &s.s[p], &mut s.m);
                s.have[p] = true;
            }
        }
        k
    }

    fn traces(&self, k: usize) -> (f64, f64) {
        let ng = self.t.grid.len();
        if k < ng { (self.t.grid[k].tr1, self.t.grid[k].tr2) } else { (self.slots[k].tr1, self.slots[k].tr2) }
    }

    /// `LogL_dev1` / `LogRL_dev1`.
    fn dev1(&mut self, restricted: bool, l: f64) -> f64 {
        let k = self.ensure(l, 2);
        self.derivs(restricted, l, k, false).0
    }

    /// `LogL_dev12` / `LogRL_dev12`.
    fn dev12(&mut self, restricted: bool, l: f64) -> (f64, f64) {
        let k = self.ensure(l, 3);
        self.derivs(restricted, l, k, true)
    }

    fn derivs(&self, restricted: bool, l: f64, k: usize, second: bool) -> (f64, f64) {
        let (n_cvt, ni_test) = (self.t.n_cvt, self.t.ni_test);
        let (trace_hi, trace_hihi) = self.traces(k);
        let [pab, ppab, pppab] = &self.slots[k].m;
        let nc_total = n_cvt + 1;
        let index_yy = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt);
        let p_yy = pab.get(nc_total, index_yy);
        let pp_yy = ppab.get(nc_total, index_yy);
        let ypkpy = (p_yy - pp_yy) / l;
        if restricted {
            let df = ni_test as f64 - n_cvt as f64 - 1.0;
            let (mut trace_p, mut trace_pp) = (trace_hi, trace_hihi);
            for i in 0..nc_total {
                let index_ww = get_ab_index(i + 1, i + 1, n_cvt);
                let ps_ww = pab.get(i, index_ww);
                let ps2_ww = ppab.get(i, index_ww);
                trace_p -= ps2_ww / ps_ww;
                if second {
                    let ps3_ww = pppab.get(i, index_ww);
                    trace_pp += ps2_ww * ps2_ww / (ps_ww * ps_ww) - 2.0 * ps3_ww / ps_ww;
                }
            }
            let trace_pk = (df - trace_p) / l;
            let dev1 = -0.5 * trace_pk + 0.5 * df * ypkpy / p_yy;
            if !second { return (dev1, 0.0); }
            let trace_pkpk = (df + trace_pp - 2.0 * trace_p) / (l * l);
            let ppp_yy = pppab.get(nc_total, index_yy);
            let ypkpkpy = (p_yy + ppp_yy - 2.0 * pp_yy) / (l * l);
            let dev2 = 0.5 * trace_pkpk - 0.5 * df * (2.0 * ypkpkpy * p_yy - ypkpy * ypkpy) / (p_yy * p_yy);
            (dev1, dev2)
        } else {
            let trace_hik = (ni_test as f64 - trace_hi) / l;
            let dev1 = -0.5 * trace_hik + 0.5 * ni_test as f64 * ypkpy / p_yy;
            if !second { return (dev1, 0.0); }
            let trace_hikhik = (ni_test as f64 + trace_hihi - 2.0 * trace_hi) / (l * l);
            let ppp_yy = pppab.get(nc_total, index_yy);
            let ypkpkpy = (p_yy + ppp_yy - 2.0 * pp_yy) / (l * l);
            let dev2 = 0.5 * trace_hikhik - 0.5 * ni_test as f64 * (2.0 * ypkpkpy * p_yy - ypkpy * ypkpy) / (p_yy * p_yy);
            (dev1, dev2)
        }
    }

    /// `LogL_f` / `LogRL_f`.
    fn f(&mut self, restricted: bool, l: f64) -> f64 {
        let k = self.ensure(l, 1);
        let t = self.t;
        let ng = t.grid.len();
        let logdet_h = if k < ng { t.grid[k].logdet } else {
            match self.slots[k].logdet { Some(d) => d, None => { let d = logdet(l, &t.eval, t.prod_logdet); self.slots[k].logdet = Some(d); d } }
        };
        let (n_cvt, ni_test) = (t.n_cvt, t.ni_test);
        let nc_total = n_cvt + 1;
        if restricted {
            if !self.have_iab {
                let mut row0 = t.s0.clone();
                let cols: Vec<&[f64]> = self.xcol.iter().map(|v| v.as_slice()).collect();
                self.out.resize(cols.len(), 0.0);
                wdots(&[&t.ones], &cols, &mut self.out, self.simd);
                for (j, &i) in t.snp_idx.iter().enumerate() { row0[i] = self.out[j]; }
                let mut m = [std::mem::replace(&mut self.iab, Mat::zeros(0, 0)), Mat::zeros(0, 0), Mat::zeros(0, 0)];
                recursion(0, n_cvt, &row0, &mut m);
                let [iab, _, _] = m;
                self.iab = iab;
                self.have_iab = true;
            }
            let (pab, iab) = (&self.slots[k].m[0], &self.iab);
            let df = ni_test as f64 - n_cvt as f64 - 1.0;
            let mut logdet_hiw = 0.0;
            for i in 0..nc_total {
                let index_ww = get_ab_index(i + 1, i + 1, n_cvt);
                logdet_hiw += safe_log(pab.get(i, index_ww));
                logdet_hiw -= safe_log(iab.get(i, index_ww));
            }
            let index_ww = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt);
            let mut p_yy = pab.get(nc_total, index_ww);
            if p_yy == 0.0 { p_yy = 0.00000001; }
            let c = 0.5 * df * (safe_log(df) - safe_log(2.0 * std::f64::consts::PI) - 1.0);
            c - 0.5 * logdet_h - 0.5 * logdet_hiw - 0.5 * df * safe_log(p_yy)
        } else {
            let pab = &self.slots[k].m[0];
            let c = 0.5 * ni_test as f64 * (safe_log(ni_test as f64) - safe_log(2.0 * std::f64::consts::PI) - 1.0);
            let index_yy = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt);
            let mut p_yy = pab.get(nc_total, index_yy);
            if p_yy == 0.0 { p_yy = 0.00000001; }
            c - 0.5 * logdet_h - 0.5 * ni_test as f64 * safe_log(p_yy)
        }
    }

    /// `CalcRLWald` (`wald`) or `CalcRLScore`: (beta, se, p), with GEMMA's handling of an
    /// error inside GSL.
    fn wald_or_score(&mut self, wald: bool, l: f64, plink: bool) -> (f64, f64, f64) {
        let k = self.ensure(l, 1);
        let (n_cvt, ni_test) = (self.t.n_cvt, self.t.ni_test);
        let pab = &self.slots[k].m[0];
        let df = ni_test as i32 - n_cvt as i32 - 1;
        let index_yy = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt);
        let index_xx = get_ab_index(n_cvt + 1, n_cvt + 1, n_cvt);
        let index_xy = get_ab_index(n_cvt + 2, n_cvt + 1, n_cvt);
        let p_yy = pab.get(n_cvt, index_yy);
        let p_xx = pab.get(n_cvt, index_xx);
        let p_xy = pab.get(n_cvt, index_xy);
        let px_yy = pab.get(n_cvt + 1, index_yy);
        let beta = p_xy / p_xx;
        let tau = df as f64 / px_yy;
        let se = safe_sqrt(1.0 / (tau * p_xx));
        let _ = plink;
        if wald {
            let (p, e) = cdf::fdist_q_e((p_yy - px_yy) * tau, 1.0, df as f64);
            gsl_error("gsl_cdf_fdist_Q in CalcRLWald", e);
            (beta, se, p)
        } else {
            let (p, e) = cdf::fdist_q_e(ni_test as f64 * p_xy * p_xy / (p_yy * p_xx), 1.0, df as f64);
            gsl_error("gsl_cdf_fdist_Q in CalcRLScore", e);
            (beta, se, p)
        }
    }
}

/// The line of brent.c that reports a value that is not finite (as `lmm::calc_lambda`).
fn brent_badfunc_line(f: &mut impl FnMut(f64) -> f64, x_lower: f64) -> u32 {
    let y = f(x_lower);
    if y - y == 0.0 { 58 } else { 57 }
}

/// `lmm::calc_lambda` with the functions of the evaluator: the same statements.
fn calc_lambda(func_name: u8, ev: &mut Ev, l_min: f64, l_max: f64, n_region: usize) -> (f64, f64) {
    let mut logf = f64::NAN;
    let mut lambda = f64::NAN;
    if func_name != b'R' && func_name != b'L' && func_name != b'r' && func_name != b'l' {
        crate::out::line("func_name only takes 'R' or 'L': 'R' for log-restricted likelihood, 'L' for log-likelihood.");
        return (lambda, logf);
    }
    let restricted = func_name == b'R' || func_name == b'r';
    let ev = RefCell::new(ev);
    let mut dev1 = |l: f64| ev.borrow_mut().dev1(restricted, l);
    let dev2 = |l: f64| ev.borrow_mut().dev12(restricted, l).1;
    let dev12 = |l: f64| ev.borrow_mut().dev12(restricted, l);
    let f = |l: f64| ev.borrow_mut().f(restricted, l);

    let mut lambda_lh: Vec<(f64, f64)> = Vec::new();
    let lambda_interval = safe_log(l_max / l_min) / n_region as f64;
    let (mut lambda_l, mut lambda_h);
    let (mut logf_l, logf_h);
    for i in 0..n_region {
        lambda_l = l_min * (lambda_interval * i as f64).glibc_exp();
        lambda_h = l_min * (lambda_interval * (i as f64 + 1.0)).glibc_exp();
        let dev1_l = dev1(lambda_l);
        let dev1_h = dev1(lambda_h);
        if dev1_l * dev1_h <= 0.0 { lambda_lh.push((lambda_l, lambda_h)); }
    }

    if lambda_lh.is_empty() {
        logf_l = f(l_min);
        logf_h = f(l_max);
        if logf_l >= logf_h { lambda = l_min; logf = logf_l; } else { lambda = l_max; logf = logf_h; }
    } else {
        let (mut l, mut l_temp) = (0.0f64, 0.0f64);
        let mut s_f = Brent::new();
        let mut s_fdf = Newton::new();
        const MAX_ITER: u32 = 100;
        for (i, &(lo, hi)) in lambda_lh.iter().enumerate() {
            lambda_l = lo;
            lambda_h = hi;
            let st = s_f.set(&mut dev1, lambda_l, lambda_h);
            if st != Status::Success && !gsl_handler_is_off() {
                match st {
                    Status::Ebadfunc => debug::gsl_error("function value is not finite", "brent.c", brent_badfunc_line(&mut dev1, lambda_l), st.code()),
                    Status::Einval if lambda_l > lambda_h => debug::gsl_error("invalid interval (lower > upper)", "fsolver.c", 58, st.code()),
                    _ => debug::gsl_error("endpoints do not straddle y=0", "brent.c", 74, st.code()),
                }
            }
            let mut status;
            let mut iter = 0u32;
            loop {
                iter += 1;
                status = s_f.iterate(&mut dev1);
                if status != Status::Success && status != Status::Continue {
                    crate::par::check();
                    crate::out::eline("**** WARNING: Brent did not converge");
                    break;
                }
                l = s_f.root();
                lambda_l = s_f.x_lower();
                lambda_h = s_f.x_upper();
                status = test_interval(lambda_l, lambda_h, 0.0, 1e-1);
                if status != Status::Success && status != Status::Continue { break; }
                if !(status == Status::Continue && iter < crate::lmm::brent_steps()) { break; }
            }
            if status == Status::Continue {
                gsl_handler_set_off();
                break;
            }
            let mut iter2 = 0u32;
            let _ = s_fdf.set(&mut dev1, dev2, l);
            loop {
                iter2 += 1;
                status = s_fdf.iterate(dev12);
                if status != Status::Success && status != Status::Continue { break; }
                l_temp = l;
                l = s_fdf.root();
                status = test_delta(l, l_temp, 0.0, 1e-5);
                if status != Status::Success && status != Status::Continue { break; }
                if !(status == Status::Continue && iter2 < MAX_ITER && l > l_min && l < l_max) { break; }
            }
            if status == Status::Continue || status != Status::Success {
                return (f64::NAN, f64::NAN);
            }
            l = l_temp;
            if l < l_min { l = l_min; }
            if l > l_max { l = l_max; }
            logf_l = f(l);
            if i == 0 {
                logf = logf_l;
                lambda = l;
            } else if logf < logf_l {
                logf = logf_l;
                lambda = l;
            }
        }
        logf_l = f(l_min);
        logf_h = f(l_max);
        if logf_l > logf { lambda = l_min; logf = logf_l; }
        if logf_h > logf { lambda = l_max; logf = logf_h; }
    }
    (lambda, logf)
}

/// The tests of one SNP, as `Lmm::plink_snp` (`plink`: `st` holds the SNP before's results,
/// and what is not computed or a failed fit does not set stays) or `Lmm::bimbam_snp`
/// (`st` starts at 0 and the Wald test runs whatever the search gave). Returns whether a
/// search gave a likelihood that is not a number, after either test: with `-lmm 4` the first
/// can fail and the second not, and then what GEMMA writes depends on the SNP before.
fn snp(lmm: &Lmm, ev: &mut Ev, st: &mut SumStat, plink: bool) -> bool {
    let a_mode = lmm.a_mode;
    let mut failed = false;
    let mut unset = None;
    if a_mode == M_LMM3 || a_mode == M_LMM4 || a_mode == M_LMM9 {
        (st.beta, st.se, st.p_score) = ev.wald_or_score(false, lmm.l_mle_null, plink);
    }
    if a_mode == M_LMM1 || a_mode == M_LMM4 {
        (st.lambda_remle, st.logl_h1) = calc_lambda(b'R', ev, lmm.l_min, lmm.l_max, lmm.n_region);
        failed |= st.logl_h1.is_nan();
        if !plink || !st.logl_h1.is_nan() { (st.beta, st.se, st.p_wald) = ev.wald_or_score(true, st.lambda_remle, plink); }
        else { unset = crate::lmm::failed_fit_unset(a_mode, st); }
    }
    if a_mode == M_LMM2 || a_mode == M_LMM4 || a_mode == M_LMM9 {
        (st.lambda_mle, st.logl_h1) = calc_lambda(b'L', ev, lmm.l_min, lmm.l_max, lmm.n_region);
        failed |= st.logl_h1.is_nan();
        let (p, e) = cdf::chisq_q_e(2.0 * (st.logl_h1 - lmm.logl_mle_h0), 1.0);
        gsl_error(if plink { "gsl_cdf_chisq_Q in AnalyzePlink" } else { "gsl_cdf_chisq_Q in Analyze" }, e);
        st.p_lrt = p;
    }
    if plink && st.logl_h1.is_nan() {
        st.p_lrt = st.logl_h1;
        st.p_wald = st.p_lrt;
    }
    if plink { crate::lmm::failed_fit_note(a_mode, unset, st); }
    failed
}

/// The tests of the first `l` columns of `utxlarge` (`U'X` of a batch) in the default mode:
/// on the plain path one SNP after the other; on the fast path every SNP computed
/// speculatively on several threads and then taken in order, or computed again in its turn
/// where speculation met a place that depends on the SNPs before (`par.rs`), exactly as
/// `Lmm::tests_fast` does for the exact mode. `carry` holds the results of the SNP before for
/// `AnalyzePlink`; `None` for `Analyze`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tests(lmm: &mut Lmm, l: usize, eval: &[f64], utw: &Mat, uty: &[f64], utxlarge: &Mat, carry: Option<&mut SumStat>) {
    let t0 = std::time::Instant::now();
    let (rows, tda) = (utxlarge.size1, utxlarge.tda());
    let column = |i: usize, x: &mut Vec<f64>| { x.clear(); x.extend((0..rows).map(|r| utxlarge.data[r * tda + i])); };
    let out = run(lmm, l, eval, utw, uty, &column, carry);
    lmm.sum_stat.extend(out);
    lmm.time_opt += t0.elapsed().as_secs_f64() / 60.0;
}

/// The tests of `l` SNPs, the SNP `i` given by `column` (its `U'x`), in their order: for
/// [`tests`] and for the pieces of `lmm_stream` (one trait of `gemma_fast batch` among others).
/// `carry` is the results of the SNP before, for `AnalyzePlink`.
pub(crate) fn run(lmm: &Lmm, l: usize, eval: &[f64], utw: &Mat, uty: &[f64], column: &(dyn Fn(usize, &mut Vec<f64>) + Sync), mut carry: Option<&mut SumStat>) -> Vec<SumStat> {
    let plain = crate::par::plain();
    let table = Table::new(lmm, eval, utw, uty);
    let plink = carry.is_some();
    let results: Vec<Option<SumStat>> = if plain { vec![None; l] } else {
        let this: &Lmm = lmm;
        crate::par::map(l, || (Ev::new(&table, true), Vec::new()), |(ev, x), i| {
            column(i, x);
            crate::par::speculate(|| {
                ev.set_snp(x);
                let mut s = SumStat::default();
                let failed = snp(this, ev, &mut s, plink);
                // a failed fit, at either search: what GEMMA writes depends on the SNP before
                if failed || s.logl_h1.is_nan() || s.lambda_remle.is_nan() || s.lambda_mle.is_nan() { None } else { Some(s) }
            }).flatten()
        })
    };
    let a_mode = lmm.a_mode;
    let mut ev = Ev::new(&table, !plain);
    let mut x = Vec::new();
    let mut out = Vec::with_capacity(l);
    for (i, r) in results.into_iter().enumerate() {
        let st = match (r, carry.as_deref_mut()) {
            (Some(s), None) => s,
            (Some(s), Some(c)) => {
                if a_mode != M_LMM2 { c.beta = s.beta; c.se = s.se; }
                if a_mode == M_LMM3 || a_mode == M_LMM4 || a_mode == M_LMM9 { c.p_score = s.p_score; }
                if a_mode == M_LMM1 || a_mode == M_LMM4 { c.lambda_remle = s.lambda_remle; c.p_wald = s.p_wald; }
                if a_mode == M_LMM2 || a_mode == M_LMM4 || a_mode == M_LMM9 { c.lambda_mle = s.lambda_mle; c.p_lrt = s.p_lrt; }
                if a_mode != M_LMM3 { c.logl_h1 = s.logl_h1; }
                *c
            }
            (None, c) => {
                column(i, &mut x);
                ev.set_snp(&x);
                match c {
                    Some(c) => { snp(lmm, &mut ev, c, true); *c }
                    None => { let mut s = SumStat::default(); snp(lmm, &mut ev, &mut s, false); s }
                }
            }
        };
        out.push(st);
    }
    out
}
