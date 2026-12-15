// SPDX-License-Identifier: GPL-3.0-or-later
//! The fast path of the tests of one trait (`lmm.rs` is the plain path): the same numbers
//! from less work, and the SNPs of a batch on several threads.
//!
//! Nothing here changes a floating-point operation or its order. What is saved is work the
//! original repeats with the same operands, whose result is therefore the same double:
//!
//! * **The lambdas that do not depend on the SNP.** `CalcLambda` first takes the derivative
//!   at the ends of `n_region` intervals (the same `n_region + 1` values of lambda for every
//!   SNP, each evaluated twice, as the upper end of one interval and the lower end of the
//!   next), and at the end the function at `l_min` and `l_max`; `CalcRLScore` works at the
//!   lambda of the null model. For these lambdas `Hi_eval`, its square, the trace and the
//!   log determinant are computed once per run ([`Table`]). So are the dot products of the
//!   first row of `Pab` and `PPab` over the columns of `Uab` that hold covariates and
//!   phenotype only: they are the same for every SNP. Per SNP, only the columns with the
//!   SNP in them are multiplied.
//! * **One evaluation for two callers.** `Pab` and `PPab` at one lambda are the same in the
//!   likelihood and in the restricted likelihood, and in `CalcRLWald` after the function
//!   value at the root; they are kept per SNP and per lambda ([`Eval`]). `Iab` of `LogRL_f`
//!   does not depend on lambda and is computed once per SNP.
//! * **Newton's first step.** The original's `gsl_root_fdfsolver_set` evaluates the
//!   function and its derivative at one lambda; both are results of `LogL_dev12`
//!   (`LogRL_dev12`), whose first result is formed by the operations of `LogL_dev1`. One
//!   call serves both.
//!
//! Every SNP is computed under `par::speculate`: where the original would warn, stop, or
//! read or change the state of GSL's error handler, the speculative result is dropped and
//! the SNP is computed by the plain path in its turn (see `par.rs`).
use crate::lmm::{ddot_col, get_ab_index, hi_eval, log_l_dev12, log_rl_dev12, n_index_of, powers, safe_log, FuncParam, Lmm, SumStat,
                 M_LMM1, M_LMM2, M_LMM3, M_LMM4, M_LMM9};
use crate::mathfunc::safe_sqrt;
use crate::types::Mat;
use fast_gsl::v26::roots::{test_delta, test_interval, Brent, Newton};
use fast_gsl::v26::{cdf, Status};
use fast_libm::Glibc;
use std::cell::RefCell;

/// What depends on a lambda and not on the SNP.
struct Fixed {
    lambda: f64,
    hi: Vec<f64>,
    hihi: Vec<f64>,
    trace_hi: f64,
    /// The sum of `log|1 + lambda * eval|` as `LogL_f` and `LogRL_f` form it.
    logdet_h: f64,
    /// The first row of `Pab`, for the columns without the SNP.
    pab0: Vec<f64>,
    /// The first row of `PPab`, for the columns without the SNP.
    ppab0: Vec<f64>,
}

/// The lambdas every SNP is evaluated at, with what does not depend on the SNP.
pub(crate) struct Table<'a> {
    n_cvt: usize,
    ni_test: usize,
    eval: &'a [f64],
    fixed: Vec<Fixed>,
    /// Per column of `Uab`: whether the SNP is one of its two factors.
    xcol: Vec<bool>,
}

impl<'a> Table<'a> {
    /// `uab` holds the columns without the SNP (`CalcUab(UtW, Uty, Uab)`).
    pub(crate) fn new(lmm: &Lmm, eval: &'a [f64], uab: &Mat) -> Table<'a> {
        let (n_cvt, ni_test) = (lmm.n_cvt, lmm.ni_test);
        let n_index = n_index_of(n_cvt);
        let mut xcol = vec![false; n_index];
        for b in 1..=n_cvt + 2 { xcol[get_ab_index(n_cvt + 1, b, n_cvt)] = true; }
        let ab = vec![0.0; n_index];
        let p = FuncParam { calc_null: false, ni_test, n_cvt, eval, uab, ab: &ab, e_mode: 0 };
        // the ends of the intervals, as CalcLambda forms them: the upper end of interval i
        // is `l_min * exp(interval * (i + 1))`, the lower end of the next the same product
        let lambda_interval = safe_log(lmm.l_max / lmm.l_min) / lmm.n_region as f64;
        let mut lambdas: Vec<f64> = (0..=lmm.n_region).map(|i| lmm.l_min * (lambda_interval * i as f64).glibc_exp()).collect();
        lambdas.push(lmm.l_min);
        lambdas.push(lmm.l_max);
        lambdas.push(lmm.l_mle_null);
        let mut fixed: Vec<Fixed> = Vec::new();
        for &lambda in &lambdas {
            if lambda.is_nan() || fixed.iter().any(|f| f.lambda.to_bits() == lambda.to_bits()) { continue; }
            let w = powers(lambda, &p, false);
            let (_, v_temp) = hi_eval(lambda, eval, 0);
            let mut logdet_h = 0.0;
            for &d in v_temp.iter() { logdet_h += safe_log(d.abs()); }
            let mut pab0 = vec![0.0; n_index];
            let mut ppab0 = vec![0.0; n_index];
            for i in 0..n_index {
                if xcol[i] { continue; }
                pab0[i] = ddot_col(&w.hi, uab, i);
                ppab0[i] = ddot_col(&w.hihi, uab, i);
            }
            fixed.push(Fixed { lambda, hi: w.hi, hihi: w.hihi, trace_hi: w.trace_hi, logdet_h, pab0, ppab0 });
        }
        Table { n_cvt, ni_test, eval, fixed, xcol }
    }

    fn find(&self, l: f64) -> Option<usize> {
        let b = l.to_bits();
        self.fixed.iter().position(|f| f.lambda.to_bits() == b)
    }
}

/// `Pab` and `PPab` at one lambda for the SNP at hand.
struct Slot { have_pab: bool, have_ppab: bool, pab: Mat, ppab: Mat }

/// One thread's evaluator: its copy of `Uab`, and what it has computed for the SNP at hand.
pub(crate) struct Eval<'t> {
    t: &'t Table<'t>,
    uab: Mat,
    ab: Vec<f64>,
    /// One per fixed lambda, and a last one for the other lambda evaluated most recently.
    slots: Vec<Slot>,
    free_bits: Option<u64>,
    free_hi: Vec<f64>,
    free_hihi: Vec<f64>,
    free_trace_hi: f64,
    free_have_powers: bool,
    iab: Mat,
    have_iab: bool,
    /// `LogRL_dev12` and `LogL_dev12` at the lambda evaluated last.
    dev12: [Option<(u64, f64, f64)>; 2],
}

/// `CalcPab` with `e_mode` 0, the first row taken from `row0` where the column does not hold
/// the SNP.
fn fast_pab(n_cvt: usize, hi_eval: &[f64], uab: &Mat, row0: Option<(&[f64], &[bool])>, pab: &mut Mat) {
    let mut p_ab;
    for p in 0..=n_cvt + 1 {
        for a in p + 1..=n_cvt + 2 {
            for b in a..=n_cvt + 2 {
                let index_ab = get_ab_index(a, b, n_cvt);
                if p == 0 {
                    p_ab = match row0 {
                        Some((r, xcol)) if !xcol[index_ab] => r[index_ab],
                        _ => ddot_col(hi_eval, uab, index_ab),
                    };
                    pab.set(0, index_ab, p_ab);
                } else {
                    let index_aw = get_ab_index(a, p, n_cvt);
                    let index_bw = get_ab_index(b, p, n_cvt);
                    let index_ww = get_ab_index(p, p, n_cvt);
                    let ps_ab = pab.get(p - 1, index_ab);
                    let ps_aw = pab.get(p - 1, index_aw);
                    let ps_bw = pab.get(p - 1, index_bw);
                    let ps_ww = pab.get(p - 1, index_ww);
                    if ps_ww != 0.0 { p_ab = ps_ab - ps_aw * ps_bw / ps_ww; } else { p_ab = ps_ab; }
                    pab.set(p, index_ab, p_ab);
                }
            }
        }
    }
}

/// `CalcPPab` with `e_mode` 0, the first row as in [`fast_pab`].
fn fast_ppab(n_cvt: usize, hihi_eval: &[f64], uab: &Mat, row0: Option<(&[f64], &[bool])>, pab: &Mat, ppab: &mut Mat) {
    let mut p2_ab;
    for p in 0..=n_cvt + 1 {
        for a in p + 1..=n_cvt + 2 {
            for b in a..=n_cvt + 2 {
                let index_ab = get_ab_index(a, b, n_cvt);
                if p == 0 {
                    p2_ab = match row0 {
                        Some((r, xcol)) if !xcol[index_ab] => r[index_ab],
                        _ => ddot_col(hihi_eval, uab, index_ab),
                    };
                    ppab.set(0, index_ab, p2_ab);
                } else {
                    let index_aw = get_ab_index(a, p, n_cvt);
                    let index_bw = get_ab_index(b, p, n_cvt);
                    let index_ww = get_ab_index(p, p, n_cvt);
                    let ps2_ab = ppab.get(p - 1, index_ab);
                    let ps_aw = pab.get(p - 1, index_aw);
                    let ps_bw = pab.get(p - 1, index_bw);
                    let ps_ww = pab.get(p - 1, index_ww);
                    let ps2_aw = ppab.get(p - 1, index_aw);
                    let ps2_bw = ppab.get(p - 1, index_bw);
                    let ps2_ww = ppab.get(p - 1, index_ww);
                    if ps_ww != 0.0 {
                        p2_ab = ps2_ab + ps_aw * ps_bw * ps2_ww / (ps_ww * ps_ww);
                        p2_ab -= (ps_aw * ps2_bw + ps_bw * ps2_aw) / ps_ww;
                    } else {
                        p2_ab = ps2_ab;
                    }
                    ppab.set(p, index_ab, p2_ab);
                }
            }
        }
    }
}

impl<'t> Eval<'t> {
    /// `uab` holds the columns without the SNP.
    pub(crate) fn new(t: &'t Table<'t>, uab: &Mat) -> Eval<'t> {
        let n_index = n_index_of(t.n_cvt);
        let slot = || Slot { have_pab: false, have_ppab: false, pab: Mat::zeros(t.n_cvt + 2, n_index), ppab: Mat::zeros(t.n_cvt + 2, n_index) };
        Eval {
            t, uab: uab.clone(), ab: vec![0.0; n_index],
            slots: (0..=t.fixed.len()).map(|_| slot()).collect(),
            free_bits: None, free_hi: Vec::new(), free_hihi: Vec::new(), free_trace_hi: 0.0, free_have_powers: false,
            iab: Mat::zeros(t.n_cvt + 2, n_index), have_iab: false, dev12: [None, None],
        }
    }

    /// The next SNP: `CalcUab(UtW, Uty, Utx, Uab)` on this thread's copy, and nothing kept.
    pub(crate) fn set_snp(&mut self, utw: &Mat, uty: &[f64], utx: &[f64]) {
        crate::lmm::calc_uab_x(utw, uty, utx, &mut self.uab);
        for s in self.slots.iter_mut() { s.have_pab = false; s.have_ppab = false; }
        self.free_bits = None;
        self.free_have_powers = false;
        self.have_iab = false;
        self.dev12 = [None, None];
    }

    fn param(&self) -> FuncParam<'_> {
        FuncParam { calc_null: false, ni_test: self.t.ni_test, n_cvt: self.t.n_cvt, eval: self.t.eval, uab: &self.uab, ab: &self.ab, e_mode: 0 }
    }

    /// The slot of lambda `l` with `Pab` (and `PPab` if asked for) of this SNP in it.
    fn ensure(&mut self, l: f64, want_ppab: bool) -> usize {
        let t = self.t;
        let n_cvt = t.n_cvt;
        match t.find(l) {
            Some(k) => {
                let f = &t.fixed[k];
                let s = &mut self.slots[k];
                if !s.have_pab { fast_pab(n_cvt, &f.hi, &self.uab, Some((&f.pab0, &t.xcol)), &mut s.pab); s.have_pab = true; }
                if want_ppab && !s.have_ppab { fast_ppab(n_cvt, &f.hihi, &self.uab, Some((&f.ppab0, &t.xcol)), &s.pab, &mut s.ppab); s.have_ppab = true; }
                k
            }
            None => {
                let k = self.slots.len() - 1;
                let new = self.free_bits != Some(l.to_bits());
                if new {
                    self.free_bits = Some(l.to_bits());
                    self.free_have_powers = false;
                    self.slots[k].have_pab = false;
                    self.slots[k].have_ppab = false;
                    // Hi_eval as every function of the plain path opens
                    if !want_ppab { self.free_hi = hi_eval(l, t.eval, 0).0; }
                }
                if want_ppab && !self.free_have_powers {
                    // the opening of LogL_dev1 and LogRL_dev1 (the same Hi_eval again)
                    let w = powers(l, &self.param(), false);
                    self.free_hi = w.hi;
                    self.free_hihi = w.hihi;
                    self.free_trace_hi = w.trace_hi;
                    self.free_have_powers = true;
                }
                let s = &mut self.slots[k];
                if !s.have_pab { fast_pab(n_cvt, &self.free_hi, &self.uab, None, &mut s.pab); s.have_pab = true; }
                if want_ppab && !s.have_ppab { fast_ppab(n_cvt, &self.free_hihi, &self.uab, None, &s.pab, &mut s.ppab); s.have_ppab = true; }
                k
            }
        }
    }

    fn trace_hi(&self, k: usize) -> f64 { if k < self.t.fixed.len() { self.t.fixed[k].trace_hi } else { self.free_trace_hi } }

    /// `LogL_dev1` (`LogRL_dev1` if `restricted`).
    fn dev1(&mut self, restricted: bool, l: f64) -> f64 {
        let k = self.ensure(l, true);
        let (n_cvt, ni_test) = (self.t.n_cvt, self.t.ni_test);
        let trace_hi = self.trace_hi(k);
        let (pab, ppab) = (&self.slots[k].pab, &self.slots[k].ppab);
        let nc_total = n_cvt + 1;
        if restricted {
            let df = ni_test as f64 - n_cvt as f64 - 1.0;
            let mut trace_p = trace_hi;
            for i in 0..nc_total {
                let index_ww = get_ab_index(i + 1, i + 1, n_cvt);
                let ps_ww = pab.get(i, index_ww);
                let ps2_ww = ppab.get(i, index_ww);
                trace_p -= ps2_ww / ps_ww;
            }
            let trace_pk = (df - trace_p) / l;
            let index_ww = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt);
            let p_yy = pab.get(nc_total, index_ww);
            let pp_yy = ppab.get(nc_total, index_ww);
            let ypkpy = (p_yy - pp_yy) / l;
            -0.5 * trace_pk + 0.5 * df * ypkpy / p_yy
        } else {
            let trace_hik = (ni_test as f64 - trace_hi) / l;
            let index_yy = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt);
            let p_yy = pab.get(nc_total, index_yy);
            let pp_yy = ppab.get(nc_total, index_yy);
            let ypkpy = (p_yy - pp_yy) / l;
            -0.5 * trace_hik + 0.5 * ni_test as f64 * ypkpy / p_yy
        }
    }

    /// `LogL_dev12` (`LogRL_dev12`), kept for the lambda evaluated last.
    fn dev12(&mut self, restricted: bool, l: f64) -> (f64, f64) {
        let which = usize::from(!restricted);
        if let Some((b, d1, d2)) = self.dev12[which] { if b == l.to_bits() { return (d1, d2); } }
        let (d1, d2) = if restricted { log_rl_dev12(l, &self.param()) } else { log_l_dev12(l, &self.param()) };
        self.dev12[which] = Some((l.to_bits(), d1, d2));
        (d1, d2)
    }

    /// `LogL_f` (`LogRL_f`).
    fn f(&mut self, restricted: bool, l: f64) -> f64 {
        let k = self.ensure(l, false);
        let t = self.t;
        let (n_cvt, ni_test) = (t.n_cvt, t.ni_test);
        let logdet_h = if k < t.fixed.len() { t.fixed[k].logdet_h } else {
            let (_, v_temp) = hi_eval(l, t.eval, 0);
            let mut d = 0.0;
            for &v in v_temp.iter() { d += safe_log(v.abs()); }
            d
        };
        let nc_total = n_cvt + 1;
        if restricted {
            if !self.have_iab {
                let ones = vec![1.0; t.eval.len()];
                fast_pab(n_cvt, &ones, &self.uab, None, &mut self.iab);
                self.have_iab = true;
            }
            let (pab, iab) = (&self.slots[k].pab, &self.iab);
            let df = ni_test as f64 - n_cvt as f64 - 1.0;
            let mut logdet_hiw = 0.0;
            for i in 0..nc_total {
                let index_ww = get_ab_index(i + 1, i + 1, n_cvt);
                let d = pab.get(i, index_ww);
                logdet_hiw += safe_log(d);
                let d = iab.get(i, index_ww);
                logdet_hiw -= safe_log(d);
            }
            let index_ww = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt);
            let mut p_yy = pab.get(nc_total, index_ww);
            if p_yy == 0.0 { p_yy = 0.00000001; }
            let c = 0.5 * df * (safe_log(df) - safe_log(2.0 * std::f64::consts::PI) - 1.0);
            c - 0.5 * logdet_h - 0.5 * logdet_hiw - 0.5 * df * safe_log(p_yy)
        } else {
            let pab = &self.slots[k].pab;
            let c = 0.5 * ni_test as f64 * (safe_log(ni_test as f64) - safe_log(2.0 * std::f64::consts::PI) - 1.0);
            let index_yy = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt);
            let mut p_yy = pab.get(nc_total, index_yy);
            if p_yy == 0.0 { p_yy = 0.00000001; }
            c - 0.5 * logdet_h - 0.5 * ni_test as f64 * safe_log(p_yy)
        }
    }

    /// `CalcRLWald` (`wald`) and `CalcRLScore`: (beta, se, p).
    fn wald_or_score(&mut self, wald: bool, l: f64) -> (f64, f64, f64) {
        let k = self.ensure(l, false);
        let (n_cvt, ni_test) = (self.t.n_cvt, self.t.ni_test);
        let pab = &self.slots[k].pab;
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
        let (p, e) = if wald {
            cdf::fdist_q_e((p_yy - px_yy) * tau, 1.0, df as f64)
        } else {
            cdf::fdist_q_e(ni_test as f64 * p_xy * p_xy / (p_yy * p_xx), 1.0, df as f64)
        };
        // an error inside GSL meets the handler, or its absence: the plain path's business
        if e.calls > 0 { bail(); }
        (beta, se, p)
    }
}

/// The end of a speculative computation (this file runs only inside `par::speculate`).
fn bail() -> ! {
    crate::par::check();
    unreachable!("lmm_fast outside par::speculate")
}

/// `CalcLambda` on an [`Eval`]: the statements of `lmm::calc_lambda`, the functions taken
/// from the evaluator.
#[allow(unused_assignments)]
fn calc_lambda(func_name: u8, ev: &mut Eval, l_min: f64, l_max: f64, n_region: usize) -> (f64, f64) {
    let (mut lambda, mut logf) = (0.0f64, 0.0f64);
    if func_name != b'R' && func_name != b'L' && func_name != b'r' && func_name != b'l' {
        // the plain path writes a line here
        bail();
    }
    let restricted = func_name == b'R' || func_name == b'r';
    let ev = RefCell::new(ev);
    let dev1 = |l: f64| ev.borrow_mut().dev1(restricted, l);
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
            let st = s_f.set(dev1, lambda_l, lambda_h);
            // the plain path asks the error handler here
            if st != Status::Success { bail(); }
            let mut status;
            let mut iter = 0u32;
            loop {
                iter += 1;
                status = s_f.iterate(dev1);
                if status != Status::Success && status != Status::Continue {
                    // a warning on standard error
                    bail();
                }
                l = s_f.root();
                lambda_l = s_f.x_lower();
                lambda_h = s_f.x_upper();
                status = test_interval(lambda_l, lambda_h, 0.0, 1e-1);
                if status != Status::Success && status != Status::Continue { break; }
                if !(status == Status::Continue && iter < crate::lmm::brent_steps()) { break; }
            }
            if status == Status::Continue {
                // GSL's error handler stays off from here on
                bail();
            }
            let mut iter2 = 0u32;
            // gsl_root_fdfsolver_set: the function and its derivative at `l`
            let _ = s_fdf.set(|x| dev12(x).0, |x| dev12(x).1, l);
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

/// The tests of one SNP as the loops of `AnalyzePlink` and `Analyze` make them, with every
/// result that the mode does not compute left at 0. `None` where the fit failed (the
/// likelihood is not a number): what the original writes then depends on the SNP before.
/// Only inside `par::speculate`.
pub(crate) fn snp(lmm: &Lmm, ev: &mut Eval, utw: &Mat, uty: &[f64], utx: &[f64]) -> Option<SumStat> {
    debug_assert!(crate::par::speculating());
    ev.set_snp(utw, uty, utx);
    let a_mode = lmm.a_mode;
    let mut s = SumStat::default();
    // 3 is before 1
    if a_mode == M_LMM3 || a_mode == M_LMM4 || a_mode == M_LMM9 {
        (s.beta, s.se, s.p_score) = ev.wald_or_score(false, lmm.l_mle_null);
    }
    if a_mode == M_LMM1 || a_mode == M_LMM4 {
        (s.lambda_remle, s.logl_h1) = calc_lambda(b'R', ev, lmm.l_min, lmm.l_max, lmm.n_region);
        if s.logl_h1.is_nan() { return None; }
        (s.beta, s.se, s.p_wald) = ev.wald_or_score(true, s.lambda_remle);
    }
    if a_mode == M_LMM2 || a_mode == M_LMM4 || a_mode == M_LMM9 {
        (s.lambda_mle, s.logl_h1) = calc_lambda(b'L', ev, lmm.l_min, lmm.l_max, lmm.n_region);
        if s.logl_h1.is_nan() { return None; }
        let (p, e) = cdf::chisq_q_e(2.0 * (s.logl_h1 - lmm.logl_mle_h0), 1.0);
        if e.calls > 0 { bail(); }
        s.p_lrt = p;
    }
    Some(s)
}
