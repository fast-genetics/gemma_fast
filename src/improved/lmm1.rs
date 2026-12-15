// SPDX-License-Identifier: GPL-3.0-or-later
//! The tests of one trait in the default mode (the changes `lmm_sums` and `lmm_logdet`).
//!
//! GEMMA's method is kept whole: the same grid of lambdas, Brent's solver and Newton's method
//! with the same tolerances and the same tests of their states, the same recursion from
//! `Pab` to `PPab` and `PPPab`, the same formulas for the likelihoods, their derivatives and
//! the three tests (the search below is `lmm::calc_lambda` statement for statement, with
//! the checks of the rule below between them). What changes is how the sums over people are
//! formed:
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
//!
//! **The rule of the well-posed test.** Sums in another order have other last bits, and
//! where a test has no answer (a SNP that is a combination of the covariates: 0/0) the last
//! bits decide whether GEMMA stops with an error of GSL, warns, writes `nan` or writes the
//! row of the SNP before. So this route computes a SNP only as a trial ([`well_posed`]),
//! whose result is taken where every pivot of `Pab` is above [`PIVOT_MIN`] of its diagonal
//! element, every value is finite, no decision of the search hangs on rounding
//! ([`DEV1_MIN`], [`EDGE_MIN`], [`NEWTON_NOISE`], [`TIE_MIN`]) and nothing is met that GEMMA carries from SNP
//! to SNP, warns about or stops at. Every other SNP is computed by GEMMA's own route, the
//! exact mode's, in its turn ([`run`]): there the sums are GEMMA's, and so is the outcome.
use super::kernels::{log_abs_prod, sum, wdots};
use crate::debug;
use crate::lmm::{calc_uab, calc_uab_x, get_ab_index, gsl_error, gsl_handler_is_off, gsl_handler_set_off, n_index_of, safe_log, FuncParam, Lmm, SumStat, M_LMM1, M_LMM2, M_LMM3, M_LMM4, M_LMM9};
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

/// The rule of the well-posed test: the smallest pivot, relative to its diagonal element, at
/// which a test is still computed here. `Pab` at a lambda is built by eliminating the
/// covariates, the SNP and the phenotype one after the other; the pivot of each is what is
/// left of its weighted sum of squares after the ones before it. Where one is at or below
/// this share of the sum it started from (or is not a positive number), the SNP, a covariate
/// or the phenotype is a combination of the ones before it but for rounding, the tests
/// divide 0 by 0, and their outcome is decided by the last bits of the sums.
pub(crate) const PIVOT_MIN: f64 = 1e-8;
/// The smallest first derivative of the likelihood at a point of the grid, relative to the
/// sum of the absolute values of its two terms: at or below it the sign, by which the
/// intervals of the search are chosen, is decided by rounding.
pub(crate) const DEV1_MIN: f64 = 1e-8;
/// How close (relative) an iterate of Newton's method may come to an end of the range of
/// lambda: the search gives up when an iterate leaves the range.
pub(crate) const EDGE_MIN: f64 = 1e-6;
/// The smallest first derivative at a point Brent's method asks for, relative to the same sum:
/// the sign there chooses the half of the interval the search goes on in. The rounding of the
/// derivative is near 1e-14 of that sum. Seen on public data (449 people, a trait without
/// heritability: a derivative that comes down to 0 without crossing it near lambda 0.102 and
/// crosses it at 0.387; GEMMA's search ended at the first point, where its derivative had
/// come out negative, this route's went on to the second).
pub(crate) const BRENT_MIN: f64 = 1e-10;
/// The rounding of the first derivative of the likelihood near its root, as a multiple of
/// `n / lambda` (n the people analysed): the derivative is the difference of two terms that
/// are each a difference of sums of n terms, divided by lambda. Divided by the second
/// derivative it is the rounding of a step of Newton's method. Where that is above
/// [`NEWTON_CLEAR`] of the step at which the iteration ends (1e-5 of the iterate), or a step
/// is within it of that end, the iterates wander by rounding: the search ends at one step or
/// another, or runs out of its 100 steps and leaves the SNP without a result, by the last
/// bits of the sums. Seen on public data (449 people, the relationship matrix of the
/// chromosome tested, a trait without heritability: a root near lambda 3e-5 at which GEMMA's
/// iterates never came within 1e-5 of each other and this route's did, after ten steps).
pub(crate) const NEWTON_NOISE: f64 = 1e-12;
pub(crate) const NEWTON_CLEAR: f64 = 1e-2;
/// Two candidates for the optimum whose likelihoods are within this (relative) of each other
/// while their lambdas are more than [`TIE_APART`] (relative) apart: which is taken is decided
/// by rounding.
pub(crate) const TIE_MIN: f64 = 1e-11;
pub(crate) const TIE_APART: f64 = 1e-3;

/// Why a trial ended ([`quit`]), for the count of `GEMMA_FAST_TEST_ROUTES`: 0 a place that
/// calls `par::check`, then the rules in the order of [`REASONS`].
const REASONS: [&str; 8] = ["carried state, a warning or a stop", "pivot", "not finite", "derivative at the grid", "Newton at an end of the range", "tie", "Newton within rounding", "derivative in Brent's search"];
thread_local! { static REASON: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

/// Ends the trial at hand (`par::bail`) for the reason `why` of [`REASONS`].
fn quit(why: usize) -> ! {
    REASON.with(|r| r.set(why));
    crate::par::bail()
}

/// Whether a pivot of `pab` (`Pab` at one lambda) is at or below [`PIVOT_MIN`] of its diagonal
/// element, or not a positive finite number.
fn ill_posed(n_cvt: usize, pab: &Mat) -> bool {
    for a in 1..=n_cvt + 2 {
        let i = get_ab_index(a, a, n_cvt);
        let (whole, left) = (pab.get(0, i), pab.get(a - 1, i));
        if !(left > PIVOT_MIN * whole) || !whole.is_finite() { return true; }
    }
    false
}

/// `v`, which must be finite: a value of the likelihood or of a derivative that is not ends
/// the computation ([`bail`]).
#[inline]
fn finite(v: f64) -> f64 { if v.is_finite() { v } else { quit(2) } }

/// Ends the computation where two candidates for the optimum tie ([`TIE_MIN`]).
#[inline]
fn no_tie(l_a: f64, f_a: f64, l_b: f64, f_b: f64) {
    if (f_a - f_b).abs() <= TIE_MIN * f_a.abs().max(f_b.abs()) && (l_a - l_b).abs() > TIE_APART * l_a.abs().max(l_b.abs()) { quit(5) }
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
                // the rule of the well-posed test, at every lambda the tests of the SNP meet
                if p == 0 && ill_posed(c, &s.m[0]) { quit(1) }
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
        finite(self.derivs(restricted, l, k, false).0)
    }

    /// [`Ev::dev1`] at a point of the grid, where its sign chooses the intervals of the
    /// search: it must stand clear of rounding ([`DEV1_MIN`]).
    fn dev1_grid(&mut self, restricted: bool, l: f64) -> f64 {
        let k = self.ensure(l, 2);
        let (d, _, terms) = self.derivs(restricted, l, k, false);
        if !d.is_finite() { quit(2) }
        if !(d.abs() > DEV1_MIN * terms) { quit(3) }
        d
    }

    /// [`Ev::dev1`] at a point of Brent's search, where its sign chooses the half of the
    /// interval: it must stand clear of rounding ([`BRENT_MIN`]).
    fn dev1_brent(&mut self, restricted: bool, l: f64) -> f64 {
        let k = self.ensure(l, 2);
        let (d, _, terms) = self.derivs(restricted, l, k, false);
        if !d.is_finite() { quit(2) }
        if !(d.abs() > BRENT_MIN * terms) { quit(7) }
        d
    }

    /// `LogL_dev12` / `LogRL_dev12`.
    fn dev12(&mut self, restricted: bool, l: f64) -> (f64, f64) {
        let k = self.ensure(l, 3);
        let (d1, d2, _) = self.derivs(restricted, l, k, true);
        (finite(d1), finite(d2))
    }

    /// The first and second derivative, and the sum of the absolute values of the two terms
    /// of the first.
    fn derivs(&self, restricted: bool, l: f64, k: usize, second: bool) -> (f64, f64, f64) {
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
            let terms = (0.5 * trace_pk).abs() + (0.5 * df * ypkpy / p_yy).abs();
            if !second { return (dev1, 0.0, terms); }
            let trace_pkpk = (df + trace_pp - 2.0 * trace_p) / (l * l);
            let ppp_yy = pppab.get(nc_total, index_yy);
            let ypkpkpy = (p_yy + ppp_yy - 2.0 * pp_yy) / (l * l);
            let dev2 = 0.5 * trace_pkpk - 0.5 * df * (2.0 * ypkpkpy * p_yy - ypkpy * ypkpy) / (p_yy * p_yy);
            (dev1, dev2, terms)
        } else {
            let trace_hik = (ni_test as f64 - trace_hi) / l;
            let dev1 = -0.5 * trace_hik + 0.5 * ni_test as f64 * ypkpy / p_yy;
            let terms = (0.5 * trace_hik).abs() + (0.5 * ni_test as f64 * ypkpy / p_yy).abs();
            if !second { return (dev1, 0.0, terms); }
            let trace_hikhik = (ni_test as f64 + trace_hihi - 2.0 * trace_hi) / (l * l);
            let ppp_yy = pppab.get(nc_total, index_yy);
            let ypkpkpy = (p_yy + ppp_yy - 2.0 * pp_yy) / (l * l);
            let dev2 = 0.5 * trace_hikhik - 0.5 * ni_test as f64 * (2.0 * ypkpkpy * p_yy - ypkpy * ypkpy) / (p_yy * p_yy);
            (dev1, dev2, terms)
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
            finite(c - 0.5 * logdet_h - 0.5 * logdet_hiw - 0.5 * df * safe_log(p_yy))
        } else {
            let pab = &self.slots[k].m[0];
            let c = 0.5 * ni_test as f64 * (safe_log(ni_test as f64) - safe_log(2.0 * std::f64::consts::PI) - 1.0);
            let index_yy = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt);
            let mut p_yy = pab.get(nc_total, index_yy);
            if p_yy == 0.0 { p_yy = 0.00000001; }
            finite(c - 0.5 * logdet_h - 0.5 * ni_test as f64 * safe_log(p_yy))
        }
    }

    /// `CalcRLWald` (`wald`) or `CalcRLScore`: (beta, se, p), with GEMMA's handling of an
    /// error inside GSL.
    fn wald_or_score(&mut self, wald: bool, l: f64) -> (f64, f64, f64) {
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
    let mut dev1_brent = |l: f64| ev.borrow_mut().dev1_brent(restricted, l);
    let dev1_grid = |l: f64| ev.borrow_mut().dev1_grid(restricted, l);
    // the second derivative at the last two points Newton's method asked for ([`NEWTON_NOISE`])
    let d2_seen = std::cell::Cell::new((f64::NAN, f64::NAN));
    let dev2 = |l: f64| { let d = ev.borrow_mut().dev12(restricted, l).1; d2_seen.set((d2_seen.get().1, d)); d };
    let dev12 = |l: f64| { let r = ev.borrow_mut().dev12(restricted, l); d2_seen.set((d2_seen.get().1, r.1)); r };
    let n_terms = ev.borrow().t.ni_test as f64;
    let f = |l: f64| ev.borrow_mut().f(restricted, l);

    let mut lambda_lh: Vec<(f64, f64)> = Vec::new();
    let lambda_interval = safe_log(l_max / l_min) / n_region as f64;
    let (mut lambda_l, mut lambda_h);
    let (mut logf_l, logf_h);
    for i in 0..n_region {
        lambda_l = l_min * (lambda_interval * i as f64).glibc_exp();
        lambda_h = l_min * (lambda_interval * (i as f64 + 1.0)).glibc_exp();
        let dev1_l = dev1_grid(lambda_l);
        let dev1_h = dev1_grid(lambda_h);
        if dev1_l * dev1_h <= 0.0 { lambda_lh.push((lambda_l, lambda_h)); }
    }

    if lambda_lh.is_empty() {
        logf_l = f(l_min);
        logf_h = f(l_max);
        no_tie(l_min, logf_l, l_max, logf_h);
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
                status = s_f.iterate(&mut dev1_brent);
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
                // the loop ends without a result when an iterate leaves the range: it must stand clear of its ends
                if !(l > l_min * (1.0 + EDGE_MIN) && l < l_max * (1.0 - EDGE_MIN)) { quit(4) }
                // whether the search ends here, goes on, or runs out of its 100 steps without a result
                // is decided by the step against 1e-5 of the iterate: what the rounding of the first
                // derivative is as a step must be far below that, and the step must stand clear of it
                let (d2_a, d2_b) = d2_seen.get();
                let (step, tol) = ((l - l_temp).abs(), 1e-5 * l.abs());
                let noise = NEWTON_NOISE * n_terms / (l.abs() * d2_a.abs().min(d2_b.abs()));
                if !(noise <= NEWTON_CLEAR * tol) || (step - tol).abs() <= noise { quit(6) }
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
            } else {
                no_tie(lambda, logf, l, logf_l);
                if logf < logf_l {
                    logf = logf_l;
                    lambda = l;
                }
            }
        }
        logf_l = f(l_min);
        logf_h = f(l_max);
        no_tie(lambda, logf, l_min, logf_l);
        if logf_l > logf { lambda = l_min; logf = logf_l; }
        no_tie(lambda, logf, l_max, logf_h);
        if logf_h > logf { lambda = l_max; logf = logf_h; }
    }
    (lambda, logf)
}

/// The tests of one SNP whose test is well-posed: what `Lmm::plink_snp` and `Lmm::bimbam_snp`
/// compute for it, from the sums of the evaluator. It ends ([`bail`], `par::check`) where the
/// test is not well-posed, and its caller then computes the SNP by GEMMA's own route:
///
/// * a pivot of `Pab` at or below [`PIVOT_MIN`] of its diagonal element, at any lambda the
///   tests meet ([`ill_posed`]);
/// * a likelihood, a derivative or a result that is not finite;
/// * a first derivative at a point of the grid that does not stand clear of rounding
///   ([`DEV1_MIN`]), an iterate of Newton's method at an end of the range ([`EDGE_MIN`]), a
///   step of Newton's method that rounding decides ([`NEWTON_NOISE`]), a first derivative at a
///   point of Brent's search that does not stand clear of rounding ([`BRENT_MIN`]), two candidates for the
///   optimum that tie ([`TIE_MIN`]);
/// * every place where GEMMA warns, stops, or reads or changes what it carries from one SNP
///   to the next (an error of GSL, a search of Brent's that fails or runs out of steps, a
///   correction that acts): each calls `par::check`.
///
/// So what it returns is a function of the SNP and of the null model alone, every field
/// finite, with nothing written and nothing carried.
fn well_posed(lmm: &Lmm, ev: &mut Ev, x: &[f64]) -> SumStat {
    let a_mode = lmm.a_mode;
    let mut st = SumStat::default();
    ev.set_snp(x);
    if a_mode == M_LMM3 || a_mode == M_LMM4 || a_mode == M_LMM9 {
        (st.beta, st.se, st.p_score) = ev.wald_or_score(false, lmm.l_mle_null);
    }
    if a_mode == M_LMM1 || a_mode == M_LMM4 {
        (st.lambda_remle, st.logl_h1) = calc_lambda(b'R', ev, lmm.l_min, lmm.l_max, lmm.n_region);
        finite(st.lambda_remle);
        finite(st.logl_h1);
        (st.beta, st.se, st.p_wald) = ev.wald_or_score(true, st.lambda_remle);
    }
    if a_mode == M_LMM2 || a_mode == M_LMM4 || a_mode == M_LMM9 {
        (st.lambda_mle, st.logl_h1) = calc_lambda(b'L', ev, lmm.l_min, lmm.l_max, lmm.n_region);
        finite(st.lambda_mle);
        finite(st.logl_h1);
        let (p, e) = cdf::chisq_q_e(2.0 * (st.logl_h1 - lmm.logl_mle_h0), 1.0);
        gsl_error("gsl_cdf_chisq_Q", e);
        st.p_lrt = p;
    }
    for v in [st.beta, st.se, st.lambda_remle, st.lambda_mle, st.p_wald, st.p_lrt, st.p_score, st.logl_h1] { finite(v); }
    st
}

/// `GEMMA_FAST_TEST_ROUTES=1` (for measurements only): every call of [`run`] writes a line to
/// standard error with the number of its SNPs, how many of them went GEMMA's own route, and
/// for which reason ([`REASONS`]).
fn count_routes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("GEMMA_FAST_TEST_ROUTES"), Ok(v) if !v.is_empty() && v != "0"))
}

/// The tests of the first `l` columns of `utxlarge` (`U'X` of a batch) in the default mode
/// ([`run`]). `carry` holds the results of the SNP before for `AnalyzePlink`; `None` for
/// `Analyze`.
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
///
/// Every SNP is first computed by [`well_posed`], as a trial (`par::trial`): on the fast path
/// by several threads ahead of its turn, on the plain path in its turn. Where the trial gives
/// a result, that is the SNP's. Where it ends, the test of the SNP is ill-posed or meets
/// what GEMMA carries between SNPs, and the SNP is computed in its turn by GEMMA's own route,
/// the one of the exact mode (`Lmm::plink_snp`, `Lmm::bimbam_snp` on GEMMA's table `Uab`),
/// with the results of the SNP before and the state of GSL's handler as they are then. So
/// where the outcome hangs on the last bits of GEMMA's sums (a stop, a warning, a `nan`, a
/// row of the SNP before), the sums are GEMMA's. Whether a trial ends does not depend on the
/// path, the threads or the kernels: the trial is a function of the SNP alone.
pub(crate) fn run(lmm: &Lmm, l: usize, eval: &[f64], utw: &Mat, uty: &[f64], column: &(dyn Fn(usize, &mut Vec<f64>) + Sync), mut carry: Option<&mut SumStat>) -> Vec<SumStat> {
    let plain = crate::par::plain();
    let table = Table::new(lmm, eval, utw, uty);
    let trial = |ev: &mut Ev, x: &[f64]| -> Result<SumStat, usize> {
        REASON.with(|r| r.set(0));
        crate::par::trial(|| well_posed(lmm, ev, x)).ok_or_else(|| REASON.with(|r| r.get()))
    };
    // ahead of their turn: `None` where the tests dropped the result unseen, an error (the
    // reason) where the trial ended
    let ahead: Vec<Option<Result<SumStat, usize>>> = if plain { vec![None; l] } else {
        crate::par::map(l, || (Ev::new(&table, true), Vec::new()), |(ev, x), i| {
            if crate::par::test_bail() { return None; }
            column(i, x);
            Some(trial(ev, x))
        })
    };
    let a_mode = lmm.a_mode;
    let (ni_test, n_cvt) = (lmm.ni_test, lmm.n_cvt);
    let mut ev = Ev::new(&table, !plain);
    let mut x = Vec::new();
    // GEMMA's table `Uab` and its unused `ab`, made when the first SNP goes GEMMA's route
    let mut gemma: Option<(Mat, Vec<f64>)> = None;
    let mut n_gemma = [0usize; REASONS.len()];
    let mut out = Vec::with_capacity(l);
    for (i, r) in ahead.into_iter().enumerate() {
        let r = match r {
            Some(r) => r,
            None => { column(i, &mut x); trial(&mut ev, &x) }
        };
        let st = match (r, carry.as_deref_mut()) {
            (Ok(s), None) => s,
            (Ok(s), Some(c)) => {
                // what the mode computes replaces the SNP before's; the rest stays
                if a_mode != M_LMM2 { c.beta = s.beta; c.se = s.se; }
                if a_mode == M_LMM3 || a_mode == M_LMM4 || a_mode == M_LMM9 { c.p_score = s.p_score; }
                if a_mode == M_LMM1 || a_mode == M_LMM4 { c.lambda_remle = s.lambda_remle; c.p_wald = s.p_wald; }
                if a_mode == M_LMM2 || a_mode == M_LMM4 || a_mode == M_LMM9 { c.lambda_mle = s.lambda_mle; c.p_lrt = s.p_lrt; }
                if a_mode != M_LMM3 { c.logl_h1 = s.logl_h1; }
                *c
            }
            (Err(why), c) => {
                n_gemma[why] += 1;
                column(i, &mut x);
                let (uab, ab) = gemma.get_or_insert_with(|| {
                    let n_index = n_index_of(n_cvt);
                    let mut uab = Mat::zeros(x.len(), n_index);
                    calc_uab(utw, uty, &mut uab);
                    (uab, vec![0.0; n_index])
                });
                calc_uab_x(utw, uty, &x, uab);
                let param1 = FuncParam { calc_null: false, ni_test, n_cvt, eval, uab, ab, e_mode: 0 };
                match c {
                    Some(c) => { lmm.plink_snp(&param1, c); *c }
                    None => lmm.bimbam_snp(&param1),
                }
            }
        };
        out.push(st);
    }
    if count_routes() {
        let why: Vec<String> = REASONS.iter().zip(n_gemma).filter(|x| x.1 > 0).map(|(r, n)| format!("{n} {r}")).collect();
        eprintln!("gemma_fast routes: {l} SNPs, {} by GEMMA's route ({})", n_gemma.iter().sum::<usize>(), why.join(", "));
    }
    out
}
