// SPDX-License-Identifier: GPL-3.0-or-later
//! The univariate linear mixed model of GEMMA 0.98.5: src/lmm.cpp, operation for operation.
//!
//! Derived from GEMMA (Copyright 2011-2017 Xiang Zhou, 2017 Peter Carbonetto, 2017-2022
//! Pjotr Prins), GPL-3. In scope: the null model (`calc_lambda_null`, `calc_lmm_vg_ve_beta`,
//! `calc_pve`), the association tests of `-lmm 1`, `2`, `3`, `4` from a PLINK `.bed` file
//! (`Lmm::analyze_plink`) or a BIMBAM mean genotype file (`Lmm::analyze_bimbam`), and the
//! `.assoc.txt` file (`Lmm::write_files`). Not here: `AnalyzeGene`, the GXE variants,
//! `MatrixCalcLR`.
//!
//! What the numbers rest on: `gsl_blas_*` calls go to OpenBLAS 0.3.9 (`fast_gsl::v26::blas`),
//! `gsl_vector_scale` is `dscal` in GSL 2.6, the other `gsl_vector_*` operations are plain
//! loops, `log` and `exp` are glibc's (`fast_libm`), the root finders and the distribution
//! tails are GSL's (`fast_gsl::v26::roots`, `cdf`). The original was compiled without FMA and
//! with `NDEBUG`: no product and sum is fused here, and no `assert` of the original is kept
//! (`enforce` is: it is active in the release build).
//!
//! Where the original ends the program (`enforce`, `fail_msg`, GSL's error handler: each
//! writes one line and raises SIGINT, so the process ends with status 130), the code here
//! goes through `crate::debug`, which does the same.
//!
//! The source followed is that of the tag v0.98.5 (the pinned binary), not of later commits.
use crate::debug::{self, enforce_fail};
use crate::fmt::{fixed, sci};
use crate::io::{at_pace, progress_bar};
use crate::mathfunc::safe_sqrt;
use crate::out;
use crate::text::atof;
use crate::types::{Mat, SnpInfo};
use fast_gsl::v26::roots::{test_delta, test_interval, Brent, Newton};
use fast_gsl::v26::{blas, cdf, linalg, Status};
use fast_libm::Glibc;
use fast_openblas::v039 as ob;
use std::collections::BTreeSet;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};

/// `LMM_BATCH_SIZE` of lmm.h: the number of SNPs whose `U'x` is computed in one product.
pub const LMM_BATCH_SIZE: usize = 20000;

/// `M_LMM1` and so on of gemma.h.
pub const M_LMM1: i32 = 1;
pub const M_LMM2: i32 = 2;
pub const M_LMM3: i32 = 3;
pub const M_LMM4: i32 = 4;
pub const M_LMM9: i32 = 9;

/// GSL's error handler is GEMMA's (it ends the program) until `CalcLambda` leaves its loop
/// over the intervals by the `break` after Brent's solver ran out of iterations: the
/// statement that puts the handler back is then skipped, and since the next call saves the
/// handler that is in place (none), GSL's errors are ignored for the rest of the run.
static GSL_HANDLER_OFF: AtomicBool = AtomicBool::new(false);
/// With the correction `gsl_handler` of the default mode the handler is put back at that
/// `break`, and this remembers that GEMMA's would be off: an error of GSL that stops the run
/// from here on is one that GEMMA ignores, and the run says so.
static GSL_HANDLER_WOULD_BE_OFF: AtomicBool = AtomicBool::new(false);

/// The steps Brent's method has in `CalcLambda`: 100. `GEMMA_FAST_TEST_BRENT_STEPS=N` (for
/// the tests of the correction `gsl_handler` only) gives it `N`, so that a search runs out of
/// steps: no input is known on which it does so within 100.
pub(crate) fn brent_steps() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("GEMMA_FAST_TEST_BRENT_STEPS").ok().and_then(|v| v.parse().ok()).filter(|&n| n >= 1).unwrap_or(100))
}

/// The state of the handler: whether it is off, and whether GEMMA's would be (see above).
pub type GslHandler = (bool, bool);

/// The state of the handler, for a caller that keeps one per trait (`lmm_stream.rs`).
pub fn gsl_handler_state() -> GslHandler { crate::par::check(); (GSL_HANDLER_OFF.load(Ordering::Relaxed), GSL_HANDLER_WOULD_BE_OFF.load(Ordering::Relaxed)) }
/// For a caller that runs several analyses in one process: the state of a fresh program.
pub fn gsl_handler_reset() { gsl_handler_set((false, false)) }
/// Not GEMMA's: sets the state of the handler (`lmm_stream.rs` keeps one per trait).
pub(crate) fn gsl_handler_set(state: GslHandler) { GSL_HANDLER_OFF.store(state.0, Ordering::Relaxed); GSL_HANDLER_WOULD_BE_OFF.store(state.1, Ordering::Relaxed); }
/// The `break` of `CalcLambda` after Brent's solver ran out of steps: GEMMA's handler stays
/// off; with the correction `gsl_handler` it is put back, as the statement after the loop
/// would have done.
pub(crate) fn gsl_handler_set_off() {
    crate::par::check();
    if crate::changes::on("gsl_handler") { GSL_HANDLER_WOULD_BE_OFF.store(true, Ordering::Relaxed); } else { GSL_HANDLER_OFF.store(true, Ordering::Relaxed); }
}
/// Asked where GSL has reported an error: whether it is ignored (the handler is off). Where
/// it is not, and GEMMA's handler would be off, the stop that follows is the correction's,
/// and is noted.
pub fn gsl_handler_is_off() -> bool {
    crate::par::check();
    if GSL_HANDLER_OFF.load(Ordering::Relaxed) { return true; }
    if GSL_HANDLER_WOULD_BE_OFF.load(Ordering::Relaxed) { crate::changes::note("gsl_handler", 1); }
    false
}

/// The `nan` that `failed_fit` writes where GEMMA's variable holds a number of an earlier SNP:
/// a quiet NaN with a mark in its low bits. It is written as `nan` like any other; the mark
/// only tells [`failed_fit_note`] of the next SNP, should its search fail too, that GEMMA
/// still has that number there, so that the SNP is counted.
const UNSET: u64 = 0x7ff8_0000_0000_0f17;
fn unset_of(before: f64) -> f64 { if before.is_nan() && before.to_bits() != UNSET { before } else { f64::from_bits(UNSET) } }
fn gemma_has_a_number(before: f64) -> bool { !before.is_nan() || before.to_bits() == UNSET }

/// The correction `failed_fit` of the default mode, for `AnalyzePlink`. The search for the
/// REML lambda of this SNP gave a likelihood that is not a number, so the Wald test did not
/// run, and `st` still holds what the SNP before left: with `-lmm 1` its `beta`, `se` and
/// `p_wald`, with `-lmm 4` its `p_wald` (`beta` and `se` are this SNP's, from the score
/// test). What this SNP did not compute becomes `nan`. Returns what was there, where the
/// correction is on.
pub(crate) fn failed_fit_unset(a_mode: i32, st: &mut SumStat) -> Option<[f64; 3]> {
    if !crate::changes::on("failed_fit") { return None; }
    let before = [st.beta, st.se, st.p_wald];
    if a_mode == M_LMM1 { st.beta = unset_of(st.beta); st.se = unset_of(st.se); }
    st.p_wald = unset_of(st.p_wald);
    Some(before)
}

/// After the tests of the SNP: the note of `failed_fit`, where it changed what is written.
/// With `-lmm 1` that is `beta` and `se` (GEMMA writes `nan` for `p_wald` itself); with
/// `-lmm 4` it is `p_wald`, unless the search for the ML lambda failed too, where GEMMA
/// itself writes `nan`. A SNP that follows another whose search failed counts as well: GEMMA
/// writes for both the values of the last SNP that had some.
pub(crate) fn failed_fit_note(a_mode: i32, before: Option<[f64; 3]>, st: &SumStat) {
    let Some([beta, se, p_wald]) = before else { return };
    let changed = if a_mode == M_LMM1 { gemma_has_a_number(beta) || gemma_has_a_number(se) } else { !st.logl_h1.is_nan() && gemma_has_a_number(p_wald) };
    if changed { crate::changes::note("failed_fit", 1); }
}

/// An error inside a distribution function reaches GEMMA's handler, unless the handler is
/// off. The reason, file and line of GSL's own message are not reproduced: `what` names the
/// call instead.
pub(crate) fn gsl_error(what: &str, e: fast_gsl::v26::Errors) {
    if e.calls > 0 && !gsl_handler_is_off() {
        let code = e.first.map(|s| s.code()).unwrap_or(-1);
        out::eline(&format!("GSL ERROR: {what} errno {code}"));
        debug::raise_sigint();
    }
}

// ---------------------------------------------------------------------------------------
// helpers of mathfunc.cpp, param.cpp, fastblas.cpp, lapack.cpp, gemma_io.cpp

/// `safe_log` of mathfunc.cpp (its check is active only with `-check` or `-debug`).
#[inline]
pub(crate) fn safe_log(d: f64) -> f64 { d.glibc_ln() }

/// `GetabIndex` of param.cpp: the place of the pair (a, b), counted from 1, in the upper
/// triangle of an (n_cvt + 2) x (n_cvt + 2) matrix stored by rows.
pub fn get_ab_index(a: usize, b: usize, n_cvt: usize) -> usize {
    let cols = n_cvt + 2;
    debug_assert!(a <= cols && b <= cols);
    let (mut a1, mut b1) = (a, b);
    if b <= a { a1 = b; b1 = a; }
    (2 * cols - a1 + 2) * (a1 - 1) / 2 + b1 - a1
}

/// `fast_dgemm` of fastblas.cpp: `cblas_dgemm` by rows on views with their own `tda`, after
/// the checks of the original (`m`, `n`: the size of C; `k`: the inner dimension).
#[allow(clippy::too_many_arguments)]
fn fast_dgemm(transa: u8, transb: u8, alpha: f64, m: usize, n: usize, k: usize, a: &[f64], tda_a: usize, b: &[f64], tda_b: usize, beta: f64, c: &mut [f64], tda_c: usize) {
    if m == 0 { enforce_fail("M>0", "src/fastblas.cpp", 193, "fast_cblas_dgemm"); }
    if n == 0 { enforce_fail("N>0", "src/fastblas.cpp", 194, "fast_cblas_dgemm"); }
    if k == 0 { enforce_fail("K>0", "src/fastblas.cpp", 195, "fast_cblas_dgemm"); }
    blas::dgemm(transa, transb, m, n, k, alpha, a, tda_a, b, tda_b, beta, c, tda_c);
}

/// `gsl_vector_scale` of GSL 2.6: `gsl_blas_dscal`.
#[inline]
fn vector_scale(v: &mut [f64], x: f64) { let n = v.len(); ob::dscal(n, x, v, 1); }

/// `safeGetline` of gemma_io.cpp: a line that ends with `\n`, `\r\n`, `\r` or the end of the
/// file. The value says whether the stream reached its end with nothing read (`eofbit`).
fn safe_getline(r: &mut dyn BufRead, t: &mut Vec<u8>) -> bool {
    t.clear();
    loop {
        let c = { let buf = match r.fill_buf() { Ok(b) => b, Err(_) => &[][..] }; if buf.is_empty() { None } else { Some(buf[0]) } };
        match c {
            None => return t.is_empty(),
            Some(b'\n') => { r.consume(1); return false; }
            Some(b'\r') => {
                r.consume(1);
                let next = match r.fill_buf() { Ok(b) if !b.is_empty() => Some(b[0]), _ => None };
                if next == Some(b'\n') { r.consume(1); }
                return false;
            }
            Some(c) => { t.push(c); r.consume(1); }
        }
    }
}

// ---------------------------------------------------------------------------------------

/// `FUNC_PARAM` of lmm.h.
#[derive(Clone, Copy)]
pub struct FuncParam<'a> {
    pub calc_null: bool,
    pub ni_test: usize,
    pub n_cvt: usize,
    pub eval: &'a [f64],
    pub uab: &'a Mat,
    /// Not read when `e_mode` is 0 (the original hands over an array it never filled).
    pub ab: &'a [f64],
    pub e_mode: usize,
}

/// `SUMSTAT` of param.h.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SumStat {
    pub beta: f64,
    pub se: f64,
    pub lambda_remle: f64,
    pub lambda_mle: f64,
    pub p_wald: f64,
    pub p_lrt: f64,
    pub p_score: f64,
    pub logl_h1: f64,
}

/// `v_temp = l * eval` (dscal), `Hi_eval = 1` (or `v_temp` when `e_mode` is not 0),
/// `v_temp += 1`, `Hi_eval /= v_temp`: the opening of every function below. Returns
/// (`Hi_eval`, `v_temp`).
pub(crate) fn hi_eval(l: f64, eval: &[f64], e_mode: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v_temp = eval.to_vec();
    vector_scale(&mut v_temp, l);
    let mut hi = if e_mode == 0 { vec![1.0; eval.len()] } else { v_temp.clone() };
    for v in v_temp.iter_mut() { *v += 1.0; }
    for (h, v) in hi.iter_mut().zip(v_temp.iter()) { *h /= *v; }
    (hi, v_temp)
}

/// `gsl_blas_ddot` of a vector and the column `j` of a matrix.
#[inline]
pub(crate) fn ddot_col(v: &[f64], m: &Mat, j: usize) -> f64 { blas::ddot(v.len(), v, 1, &m.data[j..], m.tda()) }

/// `CalcPab`.
pub fn calc_pab(n_cvt: usize, e_mode: usize, hi_eval: &[f64], uab: &Mat, unused: &[f64], pab: &mut Mat) {
    let mut p_ab;
    for p in 0..=n_cvt + 1 {
        for a in p + 1..=n_cvt + 2 {
            for b in a..=n_cvt + 2 {
                let index_ab = get_ab_index(a, b, n_cvt);
                if p == 0 {
                    p_ab = ddot_col(hi_eval, uab, index_ab);
                    if e_mode != 0 { p_ab = unused[index_ab] - p_ab; }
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

/// `CalcPPab`.
pub fn calc_ppab(n_cvt: usize, e_mode: usize, hihi_eval: &[f64], uab: &Mat, unused_ab: &[f64], pab: &Mat, ppab: &mut Mat) {
    let mut p2_ab;
    for p in 0..=n_cvt + 1 {
        for a in p + 1..=n_cvt + 2 {
            for b in a..=n_cvt + 2 {
                let index_ab = get_ab_index(a, b, n_cvt);
                if p == 0 {
                    p2_ab = ddot_col(hihi_eval, uab, index_ab);
                    if e_mode != 0 { p2_ab = p2_ab - unused_ab[index_ab] + 2.0 * pab.get(0, index_ab); }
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

/// `CalcPPPab`.
#[allow(clippy::too_many_arguments)]
pub fn calc_pppab(n_cvt: usize, e_mode: usize, hihihi_eval: &[f64], uab: &Mat, unused_ab: &[f64], pab: &Mat, ppab: &Mat, pppab: &mut Mat) {
    let mut p3_ab;
    for p in 0..=n_cvt + 1 {
        for a in p + 1..=n_cvt + 2 {
            for b in a..=n_cvt + 2 {
                let index_ab = get_ab_index(a, b, n_cvt);
                if p == 0 {
                    p3_ab = ddot_col(hihihi_eval, uab, index_ab);
                    if e_mode != 0 {
                        p3_ab = unused_ab[index_ab] - p3_ab + 3.0 * ppab.get(0, index_ab) - 3.0 * pab.get(0, index_ab);
                    }
                    pppab.set(0, index_ab, p3_ab);
                } else {
                    let index_aw = get_ab_index(a, p, n_cvt);
                    let index_bw = get_ab_index(b, p, n_cvt);
                    let index_ww = get_ab_index(p, p, n_cvt);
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
                        p3_ab = ps3_ab - ps_aw * ps_bw * ps2_ww * ps2_ww / (ps_ww * ps_ww * ps_ww);
                        p3_ab -= (ps_aw * ps3_bw + ps_bw * ps3_aw + ps2_aw * ps2_bw) / ps_ww;
                        p3_ab += (ps_aw * ps2_bw * ps2_ww + ps_bw * ps2_aw * ps2_ww + ps_aw * ps_bw * ps3_ww) / (ps_ww * ps_ww);
                    } else {
                        p3_ab = ps3_ab;
                    }
                    pppab.set(p, index_ab, p3_ab);
                }
            }
        }
    }
}

#[inline]
pub(crate) fn n_index_of(n_cvt: usize) -> usize { (n_cvt + 2 + 1) * (n_cvt + 2) / 2 }

/// What the derivative functions share: `Hi_eval`, its square and cube, the two traces.
pub(crate) struct Powers { pub(crate) hi: Vec<f64>, pub(crate) hihi: Vec<f64>, hihihi: Vec<f64>, pub(crate) trace_hi: f64, trace_hihi: f64 }

/// The opening of `LogL_dev2`, `LogL_dev12`, `LogRL_dev2`, `LogRL_dev12` (with `cube`) and of
/// `LogL_dev1`, `LogRL_dev1` (without: the cube and the second trace are then not computed).
pub(crate) fn powers(l: f64, p: &FuncParam, cube: bool) -> Powers {
    let ni_test = p.ni_test;
    let (hi, mut v_temp) = hi_eval(l, p.eval, p.e_mode);
    let mut hihi = hi.clone();
    for (x, h) in hihi.iter_mut().zip(hi.iter()) { *x *= *h; }
    let mut hihihi = Vec::new();
    if cube {
        hihihi = hihi.clone();
        for (x, h) in hihihi.iter_mut().zip(hi.iter()) { *x *= *h; }
    }
    for v in v_temp.iter_mut() { *v = 1.0; }
    let n = hi.len();
    let mut trace_hi = blas::ddot(n, &hi, 1, &v_temp, 1);
    let mut trace_hihi = 0.0;
    if cube { trace_hihi = blas::ddot(n, &hihi, 1, &v_temp, 1); }
    if p.e_mode != 0 {
        trace_hi = ni_test as f64 - trace_hi;
        if cube { trace_hihi = 2.0 * trace_hi + trace_hihi - ni_test as f64; }
    }
    Powers { hi, hihi, hihihi, trace_hi, trace_hihi }
}

/// `LogL_f`: the log-likelihood at lambda = `l`.
pub fn log_l_f(l: f64, p: &FuncParam) -> f64 {
    let n_cvt = p.n_cvt;
    let ni_test = p.ni_test;
    let n_index = n_index_of(n_cvt);
    let nc_total = if p.calc_null { n_cvt } else { n_cvt + 1 };
    let mut logdet_h = 0.0;
    let mut pab = Mat::zeros(n_cvt + 2, n_index);
    let (hi, v_temp) = hi_eval(l, p.eval, p.e_mode);
    for &d in v_temp.iter() { logdet_h += safe_log(d.abs()); }
    calc_pab(n_cvt, p.e_mode, &hi, p.uab, p.ab, &mut pab);
    let c = 0.5 * ni_test as f64 * (safe_log(ni_test as f64) - safe_log(2.0 * std::f64::consts::PI) - 1.0);
    let index_yy = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt);
    let mut p_yy = pab.get(nc_total, index_yy);
    if p_yy == 0.0 { p_yy = 0.00000001; } // only an exact zero (later commits clamp more)
    c - 0.5 * logdet_h - 0.5 * ni_test as f64 * safe_log(p_yy)
}

/// `LogL_dev1`: the first derivative of the log-likelihood.
pub fn log_l_dev1(l: f64, p: &FuncParam) -> f64 {
    let n_cvt = p.n_cvt;
    let ni_test = p.ni_test;
    let n_index = n_index_of(n_cvt);
    let nc_total = if p.calc_null { n_cvt } else { n_cvt + 1 };
    let mut pab = Mat::zeros(n_cvt + 2, n_index);
    let mut ppab = Mat::zeros(n_cvt + 2, n_index);
    let w = powers(l, p, false);
    let trace_hi = w.trace_hi;
    calc_pab(n_cvt, p.e_mode, &w.hi, p.uab, p.ab, &mut pab);
    calc_ppab(n_cvt, p.e_mode, &w.hihi, p.uab, p.ab, &pab, &mut ppab);
    let trace_hik = (ni_test as f64 - trace_hi) / l;
    let index_yy = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt);
    let p_yy = pab.get(nc_total, index_yy);
    let pp_yy = ppab.get(nc_total, index_yy);
    let ypkpy = (p_yy - pp_yy) / l;
    -0.5 * trace_hik + 0.5 * ni_test as f64 * ypkpy / p_yy
}

/// `LogL_dev12`: the first and the second derivative of the log-likelihood.
pub fn log_l_dev12(l: f64, p: &FuncParam) -> (f64, f64) {
    let n_cvt = p.n_cvt;
    let ni_test = p.ni_test;
    let n_index = n_index_of(n_cvt);
    let nc_total = if p.calc_null { n_cvt } else { n_cvt + 1 };
    let mut pab = Mat::zeros(n_cvt + 2, n_index);
    let mut ppab = Mat::zeros(n_cvt + 2, n_index);
    let mut pppab = Mat::zeros(n_cvt + 2, n_index);
    let w = powers(l, p, true);
    let (trace_hi, trace_hihi) = (w.trace_hi, w.trace_hihi);
    calc_pab(n_cvt, p.e_mode, &w.hi, p.uab, p.ab, &mut pab);
    calc_ppab(n_cvt, p.e_mode, &w.hihi, p.uab, p.ab, &pab, &mut ppab);
    calc_pppab(n_cvt, p.e_mode, &w.hihihi, p.uab, p.ab, &pab, &ppab, &mut pppab);
    let trace_hik = (ni_test as f64 - trace_hi) / l;
    let trace_hikhik = (ni_test as f64 + trace_hihi - 2.0 * trace_hi) / (l * l);
    let index_yy = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt);
    let p_yy = pab.get(nc_total, index_yy);
    let pp_yy = ppab.get(nc_total, index_yy);
    let ppp_yy = pppab.get(nc_total, index_yy);
    let ypkpy = (p_yy - pp_yy) / l;
    let ypkpkpy = (p_yy + ppp_yy - 2.0 * pp_yy) / (l * l);
    let dev1 = -0.5 * trace_hik + 0.5 * ni_test as f64 * ypkpy / p_yy;
    let dev2 = 0.5 * trace_hikhik - 0.5 * ni_test as f64 * (2.0 * ypkpkpy * p_yy - ypkpy * ypkpy) / (p_yy * p_yy);
    (dev1, dev2)
}

/// `LogL_dev2`: the second derivative of the log-likelihood (the same operations as in
/// `LogL_dev12`).
pub fn log_l_dev2(l: f64, p: &FuncParam) -> f64 { log_l_dev12(l, p).1 }

/// `df` and `nc_total` of the restricted likelihood.
#[inline]
fn rl_df(p: &FuncParam) -> (f64, usize) {
    if p.calc_null { (p.ni_test as f64 - p.n_cvt as f64, p.n_cvt) } else { (p.ni_test as f64 - p.n_cvt as f64 - 1.0, p.n_cvt + 1) }
}

/// `LogRL_f`: the restricted log-likelihood at lambda = `l`.
pub fn log_rl_f(l: f64, p: &FuncParam) -> f64 {
    let n_cvt = p.n_cvt;
    let n_index = n_index_of(n_cvt);
    let (df, nc_total) = rl_df(p);
    let mut logdet_h = 0.0;
    let mut pab = Mat::zeros(n_cvt + 2, n_index);
    let mut iab = Mat::zeros(n_cvt + 2, n_index);
    let (hi, mut v_temp) = hi_eval(l, p.eval, p.e_mode);
    for &d in v_temp.iter() { logdet_h += safe_log(d.abs()); }
    calc_pab(n_cvt, p.e_mode, &hi, p.uab, p.ab, &mut pab);
    for v in v_temp.iter_mut() { *v = 1.0; }
    calc_pab(n_cvt, p.e_mode, &v_temp, p.uab, p.ab, &mut iab);
    // |WHiW| - |WW|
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
    if p_yy == 0.0 { p_yy = 0.00000001; } // only an exact zero (later commits clamp more)
    let c = 0.5 * df * (safe_log(df) - safe_log(2.0 * std::f64::consts::PI) - 1.0);
    c - 0.5 * logdet_h - 0.5 * logdet_hiw - 0.5 * df * safe_log(p_yy)
}

/// `LogRL_dev1`: the first derivative of the restricted log-likelihood.
pub fn log_rl_dev1(l: f64, p: &FuncParam) -> f64 {
    let n_cvt = p.n_cvt;
    let n_index = n_index_of(n_cvt);
    let (df, nc_total) = rl_df(p);
    let mut pab = Mat::zeros(n_cvt + 2, n_index);
    let mut ppab = Mat::zeros(n_cvt + 2, n_index);
    let w = powers(l, p, false);
    let trace_hi = w.trace_hi;
    calc_pab(n_cvt, p.e_mode, &w.hi, p.uab, p.ab, &mut pab);
    calc_ppab(n_cvt, p.e_mode, &w.hihi, p.uab, p.ab, &pab, &mut ppab);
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
}

/// `LogRL_dev12`: the first and the second derivative of the restricted log-likelihood.
pub fn log_rl_dev12(l: f64, p: &FuncParam) -> (f64, f64) {
    let n_cvt = p.n_cvt;
    let n_index = n_index_of(n_cvt);
    let (df, nc_total) = rl_df(p);
    let mut pab = Mat::zeros(n_cvt + 2, n_index);
    let mut ppab = Mat::zeros(n_cvt + 2, n_index);
    let mut pppab = Mat::zeros(n_cvt + 2, n_index);
    let w = powers(l, p, true);
    let (trace_hi, trace_hihi) = (w.trace_hi, w.trace_hihi);
    calc_pab(n_cvt, p.e_mode, &w.hi, p.uab, p.ab, &mut pab);
    calc_ppab(n_cvt, p.e_mode, &w.hihi, p.uab, p.ab, &pab, &mut ppab);
    calc_pppab(n_cvt, p.e_mode, &w.hihihi, p.uab, p.ab, &pab, &ppab, &mut pppab);
    let (mut trace_p, mut trace_pp) = (trace_hi, trace_hihi);
    for i in 0..nc_total {
        let index_ww = get_ab_index(i + 1, i + 1, n_cvt);
        let ps_ww = pab.get(i, index_ww);
        let ps2_ww = ppab.get(i, index_ww);
        let ps3_ww = pppab.get(i, index_ww);
        trace_p -= ps2_ww / ps_ww;
        trace_pp += ps2_ww * ps2_ww / (ps_ww * ps_ww) - 2.0 * ps3_ww / ps_ww;
    }
    let trace_pk = (df - trace_p) / l;
    let trace_pkpk = (df + trace_pp - 2.0 * trace_p) / (l * l);
    let index_ww = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt);
    let p_yy = pab.get(nc_total, index_ww);
    let pp_yy = ppab.get(nc_total, index_ww);
    let ppp_yy = pppab.get(nc_total, index_ww);
    let ypkpy = (p_yy - pp_yy) / l;
    let ypkpkpy = (p_yy + ppp_yy - 2.0 * pp_yy) / (l * l);
    let dev1 = -0.5 * trace_pk + 0.5 * df * ypkpy / p_yy;
    let dev2 = 0.5 * trace_pkpk - 0.5 * df * (2.0 * ypkpkpy * p_yy - ypkpy * ypkpy) / (p_yy * p_yy);
    (dev1, dev2)
}

/// `LogRL_dev2`: the second derivative of the restricted log-likelihood (the same operations
/// as in `LogRL_dev12`).
pub fn log_rl_dev2(l: f64, p: &FuncParam) -> f64 { log_rl_dev12(l, p).1 }

/// `CalcUab(UtW, Uty, Uab)`: the columns of `Uab` that do not involve the SNP: the
/// element-wise products of the columns of `UtW` and `Uty`.
pub fn calc_uab(utw: &Mat, uty: &[f64], uab: &mut Mat) {
    let n_cvt = utw.size2;
    let n = uty.len();
    let mut u_a = vec![0.0; n];
    for a in 1..=n_cvt + 2 {
        if a == n_cvt + 1 { continue; }
        if a == n_cvt + 2 { u_a.copy_from_slice(uty); } else { for i in 0..n { u_a[i] = utw.get(i, a - 1); } }
        for b in (1..=a).rev() {
            if b == n_cvt + 1 { continue; }
            let index_ab = get_ab_index(a, b, n_cvt);
            if b == n_cvt + 2 {
                for i in 0..n { uab.set(i, index_ab, uty[i]); }
            } else {
                for i in 0..n { uab.set(i, index_ab, utw.get(i, b - 1)); }
            }
            for i in 0..n { let v = uab.get(i, index_ab) * u_a[i]; uab.set(i, index_ab, v); }
        }
    }
}

/// `CalcUab(UtW, Uty, Utx, Uab)`: the columns of `Uab` that involve the SNP.
pub fn calc_uab_x(utw: &Mat, uty: &[f64], utx: &[f64], uab: &mut Mat) {
    let n_cvt = utw.size2;
    let n = uty.len();
    for b in 1..=n_cvt + 2 {
        let index_ab = get_ab_index(n_cvt + 1, b, n_cvt);
        if b == n_cvt + 2 {
            for i in 0..n { uab.set(i, index_ab, uty[i]); }
        } else if b == n_cvt + 1 {
            for i in 0..n { uab.set(i, index_ab, utx[i]); }
        } else {
            for i in 0..n { uab.set(i, index_ab, utw.get(i, b - 1)); }
        }
        for i in 0..n { let v = uab.get(i, index_ab) * utx[i]; uab.set(i, index_ab, v); }
    }
}

/// `Calcab(W, y, ab)`: the products of the columns of `W` and `y` (`gsl_blas_ddot` of copies).
pub fn calc_ab(w: &Mat, y: &[f64], ab: &mut [f64]) {
    for v in ab.iter_mut() { *v = 0.0; }
    let n_cvt = w.size2;
    let n = y.len();
    for a in 1..=n_cvt + 2 {
        if a == n_cvt + 1 { continue; }
        let v_a: Vec<f64> = if a == n_cvt + 2 { y.to_vec() } else { w.col(a - 1) };
        for b in (1..=a).rev() {
            if b == n_cvt + 1 { continue; }
            let index_ab = get_ab_index(a, b, n_cvt);
            let v_b: Vec<f64> = if b == n_cvt + 2 { y.to_vec() } else { w.col(b - 1) };
            ab[index_ab] = blas::ddot(n, &v_a, 1, &v_b, 1);
        }
    }
}

/// `Calcab(W, y, x, ab)`.
pub fn calc_ab_x(w: &Mat, y: &[f64], x: &[f64], ab: &mut [f64]) {
    let n_cvt = w.size2;
    for v in ab.iter_mut() { *v = 0.0; }
    let n = y.len();
    for b in 1..=n_cvt + 2 {
        let index_ab = get_ab_index(n_cvt + 1, b, n_cvt);
        let v_b: Vec<f64> = if b == n_cvt + 2 { y.to_vec() } else if b == n_cvt + 1 { x.to_vec() } else { w.col(b - 1) };
        ab[index_ab] = blas::ddot(n, x, 1, &v_b, 1);
    }
}

/// `CalcLambda(func_name, params, l_min, l_max, n_region, lambda, logf)`: the lambda that
/// maximises the restricted log-likelihood (`b'R'`) or the log-likelihood (`b'L'`), and the
/// maximum. Returns (lambda, logf); both NaN when the search failed.
///
/// The first derivative is taken at the ends of `n_region` intervals of equal length on the
/// log scale; in every interval where it changes sign, Brent's solver runs until the bracket
/// is narrower than a tenth of its smaller end, then Newton's method from there until a step
/// is below 1e-5 of the root. The value kept is the root before the last step (`l_temp`),
/// as in the original. The ends of the range are compared last.
///
/// As in 0.98.5, GSL's error handler is GEMMA's while Brent's solver is set up: an interval
/// whose ends have derivatives that are not finite, or of one sign (their product was zero
/// or negative by underflow), ends the program there.
///
/// Oddities kept: (1) when Brent's solver has not converged after 100 steps the original
/// leaves the loop over the intervals without putting GSL's error handler back, so that the
/// handler stays off for the rest of the program (see [`gsl_handler_is_off`]); the result is
/// then the best of the intervals before, or NaN if there was none. (2) When Newton's method
/// leaves the range, or needs more than 100 steps, both results are NaN, whatever the other
/// intervals gave. (3) The two solvers are allocated once and keep their state from one
/// interval to the next when `set` fails.
pub fn calc_lambda(func_name: u8, params: &FuncParam, l_min: f64, l_max: f64, n_region: usize) -> (f64, f64) {
    let mut logf = f64::NAN;
    let mut lambda = f64::NAN;
    if func_name != b'R' && func_name != b'L' && func_name != b'r' && func_name != b'l' {
        out::line("func_name only takes 'R' or 'L': 'R' for log-restricted likelihood, 'L' for log-likelihood.");
        return (lambda, logf);
    }
    let restricted = func_name == b'R' || func_name == b'r';
    let dev1 = |l: f64| if restricted { log_rl_dev1(l, params) } else { log_l_dev1(l, params) };
    let dev2 = |l: f64| if restricted { log_rl_dev2(l, params) } else { log_l_dev2(l, params) };
    let dev12 = |l: f64| if restricted { log_rl_dev12(l, params) } else { log_l_dev12(l, params) };
    let f = |l: f64| if restricted { log_rl_f(l, params) } else { log_l_f(l, params) };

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
            // GEMMA's handler is still on here (0.98.5 turns it off after this call)
            let st = s_f.set(dev1, lambda_l, lambda_h);
            if st != Status::Success && !gsl_handler_is_off() {
                match st {
                    Status::Ebadfunc => debug::gsl_error("function value is not finite", "brent.c", brent_badfunc_line(dev1, lambda_l), st.code()),
                    Status::Einval if lambda_l > lambda_h => debug::gsl_error("invalid interval (lower > upper)", "fsolver.c", 58, st.code()),
                    _ => debug::gsl_error("endpoints do not straddle y=0", "brent.c", 74, st.code()),
                }
            }
            // gsl_set_error_handler_off(): from here on the codes are looked at instead
            let mut status;
            let mut iter = 0u32;
            loop {
                iter += 1;
                status = s_f.iterate(dev1);
                if status != Status::Success && status != Status::Continue {
                    crate::par::check();
                    out::eline("**** WARNING: Brent did not converge");
                    break;
                }
                l = s_f.root();
                lambda_l = s_f.x_lower();
                lambda_h = s_f.x_upper();
                status = test_interval(lambda_l, lambda_h, 0.0, 1e-1);
                if status != Status::Success && status != Status::Continue { break; }
                if !(status == Status::Continue && iter < brent_steps()) { break; }
            }
            if status == Status::Continue {
                // the original breaks here, before gsl_set_error_handler(handler)
                gsl_handler_set_off();
                break;
            }
            let mut iter2 = 0u32;
            let _ = s_fdf.set(dev1, dev2, l);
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

/// The line of brent.c that reports a value that is not finite: 57 for the lower end, 58
/// for the upper one (the function is evaluated once more to tell which; it has no state).
fn brent_badfunc_line(f: impl Fn(f64) -> f64, x_lower: f64) -> u32 {
    let y = f(x_lower);
    if y - y == 0.0 { 58 } else { 57 }
}

/// `CalcLambda(func_name, eval, UtW, Uty, l_min, l_max, n_region, lambda, logl_H0)`: lambda in
/// the null model. Returns (lambda, logl_H0). With a `func_name` that is not `R` or `L` the
/// original leaves both of its arguments untouched; here `None`.
pub fn calc_lambda_null(func_name: u8, eval: &[f64], utw: &Mat, uty: &[f64], l_min: f64, l_max: f64, n_region: usize) -> Option<(f64, f64)> {
    if func_name != b'R' && func_name != b'L' && func_name != b'r' && func_name != b'l' {
        out::line("func_name only takes 'R' or 'L': 'R' for log-restricted likelihood, 'L' for log-likelihood.");
        return None;
    }
    let (n_cvt, ni_test) = (utw.size2, utw.size1);
    let n_index = n_index_of(n_cvt);
    let mut uab = Mat::zeros(ni_test, n_index);
    let mut ab = vec![0.0; n_index];
    calc_uab(utw, uty, &mut uab);
    calc_ab(utw, uty, &mut ab);
    let param0 = FuncParam { calc_null: true, ni_test, n_cvt, eval, uab: &uab, ab: &ab, e_mode: 0 };
    Some(calc_lambda(func_name, &param0, l_min, l_max, n_region))
}

/// `CalcPve`: the REMLE estimate of PVE from lambda and its standard error. Returns
/// (pve, pve_se).
pub fn calc_pve(eval: &[f64], utw: &Mat, uty: &[f64], lambda: f64, trace_g: f64) -> (f64, f64) {
    let (n_cvt, ni_test) = (utw.size2, utw.size1);
    let n_index = n_index_of(n_cvt);
    let mut uab = Mat::zeros(ni_test, n_index);
    let ab = vec![0.0; n_index];
    calc_uab(utw, uty, &mut uab);
    let param0 = FuncParam { calc_null: true, ni_test, n_cvt, eval, uab: &uab, ab: &ab, e_mode: 0 };
    let se = safe_sqrt(-1.0 / log_rl_dev2(lambda, &param0));
    let pve = trace_g * lambda / (trace_g * lambda + 1.0);
    let pve_se = trace_g / ((trace_g * lambda + 1.0) * (trace_g * lambda + 1.0)) * se;
    (pve, pve_se)
}

/// `CalcLmmVgVeBeta`: Vg and Ve from lambda, and the coefficients of the covariates with
/// their standard errors. Returns (vg, ve); `beta` and `se_beta` have one element per
/// covariate.
///
/// Stops as the original does when W'H^-1 W is singular (an exact zero on the diagonal of its
/// LU factors): GSL then reports `GSL_EDOM` from `gsl_linalg_LU_solve` to GEMMA's handler.
pub fn calc_lmm_vg_ve_beta(eval: &[f64], utw: &Mat, uty: &[f64], lambda: f64, beta: &mut [f64], se_beta: &mut [f64]) -> (f64, f64) {
    let (n_cvt, ni_test) = (utw.size2, utw.size1);
    let n_index = n_index_of(n_cvt);
    let ne = eval.len();
    let mut uab = Mat::zeros(ni_test, n_index);
    let ab = vec![0.0; n_index];
    let mut pab = Mat::zeros(n_cvt + 2, n_index);
    let mut whiw = Mat::zeros(n_cvt, n_cvt);
    let mut whiy = vec![0.0; n_cvt];
    let mut vbeta = Mat::zeros(n_cvt, n_cvt);
    calc_uab(utw, uty, &mut uab);

    let mut v_temp = eval.to_vec();
    vector_scale(&mut v_temp, lambda);
    let mut hi = vec![1.0; ne];
    for v in v_temp.iter_mut() { *v += 1.0; }
    for (h, v) in hi.iter_mut().zip(v_temp.iter()) { *h /= *v; }

    // beta
    let mut hiw = utw.clone();
    for i in 0..n_cvt {
        for r in 0..ne { let v = hiw.get(r, i) * hi[r]; hiw.set(r, i, v); }
    }
    fast_dgemm(b'T', b'N', 1.0, n_cvt, n_cvt, ne, &hiw.data, hiw.tda(), &utw.data, utw.tda(), 0.0, &mut whiw.data, n_cvt);
    blas::dgemv(b'T', ne, n_cvt, 1.0, &hiw.data, hiw.tda(), uty, 1, 0.0, &mut whiy, 1);
    let mut pmt = vec![0usize; n_cvt];
    let _sig = linalg::lu_decomp(&mut whiw.data, n_cvt, n_cvt, &mut pmt);
    let s = linalg::lu_solve(&whiw.data, n_cvt, n_cvt, &pmt, &whiy, beta);
    if s != Status::Success && !gsl_handler_is_off() { debug::gsl_error("matrix is singular", "lu.c", 311, s.code()); }
    if s != Status::Success { enforce_fail("input domain error", "src/lapack.cpp", 350, "LUSolve"); }
    let s = linalg::lu_invert(&whiw.data, n_cvt, n_cvt, &pmt, &mut vbeta.data, n_cvt);
    if s != Status::Success && !gsl_handler_is_off() { debug::gsl_error("matrix is singular", "lu.c", 449, s.code()); }
    if s != Status::Success { enforce_fail("input domain error", "src/lapack.cpp", 328, "LUInvert"); }

    // vg and ve
    calc_pab(n_cvt, 0, &hi, &uab, &ab, &mut pab);
    let index_yy = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt);
    let p_yy = pab.get(n_cvt, index_yy);
    let ve = p_yy / (ni_test - n_cvt) as f64;
    let vg = ve * lambda;

    // se(beta): gsl_matrix_scale is a plain loop
    for v in vbeta.data.iter_mut() { *v *= ve; }
    for i in 0..n_cvt { se_beta[i] = safe_sqrt(vbeta.get(i, i)); }
    (vg, ve)
}

/// `class LMM` of lmm.h: what `CopyFromParam` takes from `PARAM`, and the results.
#[derive(Clone, Debug, Default)]
pub struct Lmm {
    /// Analysis mode: 1, 2, 3 or 4 (`-lmm`); 9 behaves as 2 with the score test.
    pub a_mode: i32,
    /// Display pace (`-pace`, 1000 unless given: `DEFAULT_PACE`).
    pub d_pace: usize,
    pub file_bfile: String,
    pub file_geno: String,
    pub file_out: String,
    pub path_out: String,
    /// Empty here: the gene mode is not ported (only its header and rows in `write_files`).
    pub file_gene: String,
    pub l_min: f64,
    pub l_max: f64,
    pub n_region: usize,
    pub l_mle_null: f64,
    pub logl_mle_h0: f64,
    pub ni_total: usize,
    pub ni_test: usize,
    pub ns_total: usize,
    pub ns_test: usize,
    pub ng_total: usize,
    pub ng_test: usize,
    pub n_cvt: usize,
    /// Minutes spent on `U'X` (a clock reading, not a result).
    pub time_utx: f64,
    /// Minutes spent on the tests (a clock reading, not a result).
    pub time_opt: f64,
    /// 0: left out; 1: analysed. One per individual of the genotype file.
    pub indicator_idv: Vec<i32>,
    /// 0: left out (MAF, missingness, not polymorphic, not in `-snps`); 1: analysed.
    pub indicator_snp: Vec<i32>,
    pub snp_info: Vec<SnpInfo>,
    /// `setGWASnps`: the SNPs of the chromosome named by `-loco`; empty otherwise.
    pub set_gwa_snps: BTreeSet<String>,
    /// One per SNP tested, in the order of the tests.
    pub sum_stat: Vec<SumStat>,
}

fn minutes(t: std::time::Instant) -> f64 { t.elapsed().as_secs_f64() / 60.0 }

impl Lmm {
    /// `CalcRLWald`: beta, its standard error and the p-value of the Wald test at lambda `l`.
    /// Returns (beta, se, p_wald).
    pub fn calc_rl_wald(&self, l: f64, params: &FuncParam) -> (f64, f64, f64) {
        let n_cvt = params.n_cvt;
        let n_index = n_index_of(n_cvt);
        let df = self.ni_test as i32 - n_cvt as i32 - 1;
        let mut pab = Mat::zeros(n_cvt + 2, n_index);
        let (hi, _) = hi_eval(l, params.eval, params.e_mode);
        calc_pab(n_cvt, params.e_mode, &hi, params.uab, params.ab, &mut pab);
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
        let (p_wald, e) = cdf::fdist_q_e((p_yy - px_yy) * tau, 1.0, df as f64);
        gsl_error("gsl_cdf_fdist_Q in CalcRLWald", e);
        (beta, se, p_wald)
    }

    /// `CalcRLScore`: beta, its standard error and the p-value of the score test at lambda
    /// `l` (the null model's). Returns (beta, se, p_score).
    pub fn calc_rl_score(&self, l: f64, params: &FuncParam) -> (f64, f64, f64) {
        let n_cvt = params.n_cvt;
        let n_index = n_index_of(n_cvt);
        let df = self.ni_test as i32 - n_cvt as i32 - 1;
        let mut pab = Mat::zeros(n_cvt + 2, n_index);
        let (hi, _) = hi_eval(l, params.eval, params.e_mode);
        calc_pab(n_cvt, params.e_mode, &hi, params.uab, params.ab, &mut pab);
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
        let (p_score, e) = cdf::fdist_q_e(self.ni_test as f64 * p_xy * p_xy / (p_yy * p_xx), 1.0, df as f64);
        gsl_error("gsl_cdf_fdist_Q in CalcRLScore", e);
        (beta, se, p_score)
    }

    /// `U' X` for the first `l` columns of `xlarge` (the product of one batch).
    fn utx_batch(&mut self, u: &Mat, xlarge: &Mat, utxlarge: &mut Mat, l: usize) {
        let t0 = std::time::Instant::now();
        // C is inds x l, A is U (transposed), B is inds x l; the views keep the tda of the
        // whole matrices
        if !(utxlarge.size1 == u.size2 && xlarge.size1 == u.size1) {
            debug::fail_msg("Range error in dgemm");
        }
        // fast_dgemm of fastblas.cpp: its checks, then the product (in column blocks on the fast path)
        let (m, n, k) = (utxlarge.size1, l, u.size1);
        if m == 0 { enforce_fail("M>0", "src/fastblas.cpp", 193, "fast_cblas_dgemm"); }
        if n == 0 { enforce_fail("N>0", "src/fastblas.cpp", 194, "fast_cblas_dgemm"); }
        if k == 0 { enforce_fail("K>0", "src/fastblas.cpp", 195, "fast_cblas_dgemm"); }
        crate::par::dgemm(b'T', b'N', m, n, k, 1.0, &u.data, u.tda(), &xlarge.data, xlarge.tda(), 0.0, &mut utxlarge.data, utxlarge.size2);
        self.time_utx += minutes(t0);
    }

    /// `LMM::Analyze`: the tests for every SNP that `fetch_snp` hands over (its name and one
    /// genotype per individual of the file, NaN for a missing one), in batches of
    /// [`LMM_BATCH_SIZE`]. `w` and `y` are not used, as in the original.
    ///
    /// Kept from the original: after the last SNP the batch is computed once more with the
    /// SNPs left over, also when none is left over. The product `U'X` then has no columns
    /// and the original ends with "ERROR: Enforce failed for N>0": so does every BIMBAM run
    /// in which the number of SNPs tested is 0 or a multiple of 20,000.
    #[allow(clippy::too_many_arguments)]
    pub fn analyze(&mut self, fetch_snp: &mut dyn FnMut(usize) -> (String, Vec<f64>), u: &Mat, eval: &[f64], utw: &Mat, uty: &[f64], _w: &Mat, _y: &[f64], gwasnps: &BTreeSet<String>) {
        if !crate::par::plain() { return crate::lmm_stream::single_generic(self, fetch_snp, u, eval, utw, uty, gwasnps); }
        let process_gwasnps = !gwasnps.is_empty();
        let n_cvt = self.n_cvt;
        let n_index = n_index_of(n_cvt);
        let inds = u.size1;
        if inds != self.ni_test { enforce_fail("inds == ni_test", "src/lmm.cpp", 1487, "Analyze"); }
        let ni_test = self.ni_test;
        let mut x = vec![0.0; inds];
        let mut x_miss = vec![0.0; inds];
        let mut utx = vec![0.0; u.size2];
        let mut uab = Mat::zeros(u.size2, n_index);
        let ab = vec![0.0; n_index];
        let msize = LMM_BATCH_SIZE;
        let mut xlarge = Mat::zeros(inds, msize);
        let mut utxlarge = Mat::zeros(inds, msize);
        calc_uab(utw, uty, &mut uab);

        let mut c = 0usize;
        let num_snps = self.indicator_snp.len();
        if num_snps == 0 { enforce_fail("Zero SNPs to process - data corrupt?", "src/lmm.cpp", 1562, "Analyze"); }
        if num_snps < 50 {
            out::eline(&format!("{num_snps} SNPs"));
            out::eline("**** WARNING: very few SNPs processed");
        }
        let progress_step = if num_snps / 50 > self.d_pace { num_snps / 50 } else { self.d_pace };

        for t in 0..num_snps {
            if at_pace(t, progress_step) || t == num_snps - 1 { progress_bar(t as f64, (num_snps - 1) as f64); }
            if self.indicator_snp[t] == 0 { continue; }
            let (snp, gs) = fetch_snp(t);
            if process_gwasnps && !gwasnps.contains(&snp) { continue; }

            let mut x_total = 0.0;
            let mut pos = 0usize;
            let mut n_miss = 0u32;
            for v in x_miss.iter_mut() { *v = 0.0; }
            for i in 0..self.ni_total {
                if self.indicator_idv[i] == 0 { continue; }
                let geno = gs[i];
                if geno.is_nan() {
                    x_miss[pos] = 1.0;
                    n_miss += 1;
                } else {
                    x[pos] = geno;
                    x_total += geno;
                }
                pos += 1;
            }
            if pos != ni_test { enforce_fail("pos == ni_test", "src/lmm.cpp", 1604, "Analyze"); }
            let x_mean = x_total / (ni_test.wrapping_sub(n_miss as usize)) as f64;
            for i in 0..ni_test { if x_miss[i] == 1.0 { x[i] = x_mean; } }

            let col = c % msize;
            for i in 0..inds { xlarge.set(i, col, x[i]); }
            c += 1;
            if c % msize == 0 {
                self.batch_compute(msize, u, eval, utw, uty, &mut xlarge, &mut utxlarge, &mut utx, &mut uab, &ab);
            }
        }
        // (the correction `lmm_multiple_20000` of the default mode skips the block without a SNP)
        if c % msize == 0 && crate::changes::on("lmm_multiple_20000") { crate::changes::note("lmm_multiple_20000", c as u64); }
        else { self.batch_compute(c % msize, u, eval, utw, uty, &mut xlarge, &mut utxlarge, &mut utx, &mut uab, &ab); }
        progress_bar((num_snps - 1) as f64, (num_snps - 1) as f64);
        out::endl();
    }

    /// The closure `batch_compute` of `LMM::Analyze`.
    #[allow(clippy::too_many_arguments)]
    fn batch_compute(&mut self, l: usize, u: &Mat, eval: &[f64], utw: &Mat, uty: &[f64], xlarge: &mut Mat, utxlarge: &mut Mat, utx: &mut [f64], uab: &mut Mat, ab: &[f64]) {
        self.utx_batch(u, xlarge, utxlarge, l);
        for v in xlarge.data.iter_mut() { *v = 0.0; }
        let (ni_test, n_cvt) = (self.ni_test, self.n_cvt);
        // the default mode's route (`improved::lmm1`); the fast path is `lmm_stream`
        if l > 0 && crate::changes::on("lmm_sums") {
            crate::improved::lmm1::tests(self, l, eval, utw, uty, utxlarge, None);
            return;
        }
        for i in 0..l {
            for (r, v) in utx.iter_mut().enumerate() { *v = utxlarge.get(r, i); }
            calc_uab_x(utw, uty, utx, uab);
            let t0 = std::time::Instant::now();
            let param1 = FuncParam { calc_null: false, ni_test, n_cvt, eval, uab, ab, e_mode: 0 };
            let st = self.bimbam_snp(&param1);
            self.time_opt += minutes(t0);
            self.sum_stat.push(st);
        }
    }

    /// The tests of one SNP in `LMM::Analyze` (BIMBAM input): every result starts at 0.
    pub(crate) fn bimbam_snp(&self, param1: &FuncParam) -> SumStat {
        let a_mode = self.a_mode;
        let (mut lambda_mle, mut lambda_remle, mut beta, mut se, mut p_wald) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut p_lrt, mut p_score) = (0.0, 0.0);
        let mut logl_h1 = 0.0;
        // 3 is before 1
        if a_mode == M_LMM3 || a_mode == M_LMM4 || a_mode == M_LMM9 {
            (beta, se, p_score) = self.calc_rl_score(self.l_mle_null, param1);
        }
        if a_mode == M_LMM1 || a_mode == M_LMM4 {
            (lambda_remle, logl_h1) = calc_lambda(b'R', param1, self.l_min, self.l_max, self.n_region);
            (beta, se, p_wald) = self.calc_rl_wald(lambda_remle, param1);
        }
        if a_mode == M_LMM2 || a_mode == M_LMM4 || a_mode == M_LMM9 {
            (lambda_mle, logl_h1) = calc_lambda(b'L', param1, self.l_min, self.l_max, self.n_region);
            let (p, e) = cdf::chisq_q_e(2.0 * (logl_h1 - self.logl_mle_h0), 1.0);
            gsl_error("gsl_cdf_chisq_Q in Analyze", e);
            p_lrt = p;
        }
        SumStat { beta, se, lambda_remle, lambda_mle, p_wald, p_lrt, p_score, logl_h1 }
    }

    /// The tests of one SNP in `LMM::AnalyzePlink`. `st` holds the eight results as the SNP
    /// before left them (the original declares them before its loop): what the mode does
    /// not compute, and what a failed fit does not set, stays.
    pub(crate) fn plink_snp(&self, param1: &FuncParam, st: &mut SumStat) {
        let a_mode = self.a_mode;
        let mut unset = None;
        // 3 is before 1, for beta
        if a_mode == M_LMM3 || a_mode == M_LMM4 || a_mode == M_LMM9 {
            (st.beta, st.se, st.p_score) = self.calc_rl_score(self.l_mle_null, param1);
        }
        if a_mode == M_LMM1 || a_mode == M_LMM4 {
            (st.lambda_remle, st.logl_h1) = calc_lambda(b'R', param1, self.l_min, self.l_max, self.n_region);
            if !st.logl_h1.is_nan() { (st.beta, st.se, st.p_wald) = self.calc_rl_wald(st.lambda_remle, param1); }
            else { unset = failed_fit_unset(a_mode, st); }
        }
        if a_mode == M_LMM2 || a_mode == M_LMM4 || a_mode == M_LMM9 {
            (st.lambda_mle, st.logl_h1) = calc_lambda(b'L', param1, self.l_min, self.l_max, self.n_region);
            let (p, e) = cdf::chisq_q_e(2.0 * (st.logl_h1 - self.logl_mle_h0), 1.0);
            gsl_error("gsl_cdf_chisq_Q in AnalyzePlink", e);
            st.p_lrt = p;
        }
        if st.logl_h1.is_nan() {
            st.p_lrt = st.logl_h1;
            st.p_wald = st.p_lrt;
        }
        failed_fit_note(a_mode, unset, st);
    }

    /// `LMM::AnalyzeBimbam`: the tests for the SNPs of the BIMBAM mean genotype file
    /// `file_geno`, read as the original's `igzstream` reads it.
    #[allow(clippy::too_many_arguments)]
    pub fn analyze_bimbam(&mut self, u: &Mat, eval: &[f64], utw: &Mat, uty: &[f64], w: &Mat, y: &[f64], gwasnps: &BTreeSet<String>) {
        // an `igzstream`: a file that is not there reads as an empty one
        let mut r = crate::io::open_igz_reader(&self.file_geno);
        self.analyze_bimbam_from(&mut r, u, eval, utw, uty, w, y, gwasnps)
    }

    /// [`Lmm::analyze_bimbam`] on an open file. A line is the SNP's name, two more fields,
    /// and one genotype per individual, separated by spaces, commas or tabs; `NA` is a
    /// missing genotype, everything else is read with `atof`.
    #[allow(clippy::too_many_arguments)]
    pub fn analyze_bimbam_from(&mut self, infile: &mut dyn BufRead, u: &Mat, eval: &[f64], utw: &Mat, uty: &[f64], w: &Mat, y: &[f64], gwasnps: &BTreeSet<String>) {
        let mut fetch_snp = bimbam_fetcher(infile, self.file_geno.clone(), self.ni_total);
        self.analyze(&mut fetch_snp, u, eval, utw, uty, w, y, gwasnps)
    }

    /// `LMM::AnalyzePlink`: the tests for the SNPs of `file_bfile`.bed. `w`, `y` and
    /// `gwasnps` are not used, as in the original.
    ///
    /// Kept from the original: (1) `gwasnps` is ignored, so with `-loco` every SNP that
    /// passed the filters is tested, and `write_files` then pairs the SNPs of the chromosome
    /// with the first results in the list. (2) The results of a SNP start from those of the
    /// SNP before (the variables are declared outside the loop): what a mode does not compute
    /// stays 0, and when the search for lambda fails, beta and se are those of the score test
    /// (`-lmm 4`) or of the SNP before (`-lmm 1`). (3) A read past the end of the file leaves
    /// the byte read last in place, and every read after it fails too.
    #[allow(clippy::too_many_arguments)]
    pub fn analyze_plink(&mut self, u: &Mat, eval: &[f64], utw: &Mat, uty: &[f64], _w: &Mat, _y: &[f64], _gwasnps: &BTreeSet<String>) {
        if !crate::par::plain() { return crate::lmm_stream::single_plink(self, u, eval, utw, uty); }
        let file_bed = format!("{}.bed", self.file_bfile);
        let mut infile = match crate::io::BedStream::open(&file_bed) {
            Some(f) => f,
            None => enforce_fail("error reading genotype (.bed) file", "src/lmm.cpp", 1713, "AnalyzePlink"),
        };

        // lambda_mle, lambda_remle, beta, se, p_wald, p_lrt, p_score and logl_H1 of the
        // original, declared before the loop over the SNPs: all 0 at first
        let mut st = SumStat::default();

        let n_cvt = self.n_cvt;
        let ni_test = self.ni_test;
        let ni_total = self.ni_total;
        let n_index = n_index_of(n_cvt);
        let mut x = vec![0.0; u.size1];
        let mut utx = vec![0.0; u.size2];
        let mut uab = Mat::zeros(u.size2, n_index);
        let ab = vec![0.0; n_index];
        let msize = LMM_BATCH_SIZE;
        let mut xlarge = Mat::zeros(u.size1, msize);
        let mut utxlarge = Mat::zeros(u.size1, msize);
        calc_uab(utw, uty, &mut uab);

        // the number of bytes of a SNP
        let n_bit: i32 = if ni_total % 4 == 0 { (ni_total / 4) as i32 } else { (ni_total / 4 + 1) as i32 };

        // the three magic numbers
        for _ in 0..3 { infile.read(); }

        let (mut c, mut t_last) = (0usize, 0usize);
        let n_snp = self.snp_info.len();
        for t in 0..n_snp { if self.indicator_snp[t] == 0 { continue; } t_last += 1; }
        for t in 0..n_snp {
            if at_pace(t, self.d_pace) || t == n_snp - 1 { progress_bar(t as f64, (n_snp - 1) as f64); }
            if self.indicator_snp[t] == 0 { continue; }

            infile.seekg(t.wrapping_mul(n_bit as i64 as usize).wrapping_add(3));

            let mut x_mean = 0.0f64;
            let mut n_miss = 0i32;
            let mut ci_total = 0i32;
            let mut ci_test = 0i32;
            for i in 0..n_bit {
                let b = infile.read();
                // minor allele homozygous: 2.0; major: 0.0
                for j in 0..4u32 {
                    if i == n_bit - 1 && ci_total == ni_total as i32 { break; }
                    if self.indicator_idv[ci_total as usize] == 0 { ci_total += 1; continue; }
                    let b0 = (b >> (2 * j)) & 1;
                    let b1 = (b >> (2 * j + 1)) & 1;
                    if b0 == 0 {
                        if b1 == 0 { x[ci_test as usize] = 2.0; x_mean += 2.0; } else { x[ci_test as usize] = 1.0; x_mean += 1.0; }
                    } else if b1 == 1 {
                        x[ci_test as usize] = 0.0;
                    } else {
                        x[ci_test as usize] = -9.0;
                        n_miss += 1;
                    }
                    ci_total += 1;
                    ci_test += 1;
                }
            }
            // size_t arithmetic in the original
            x_mean /= ni_test.wrapping_sub(n_miss as i64 as usize) as f64;
            for v in x.iter_mut().take(ni_test) { if *v == -9.0 { *v = x_mean; } }

            let col = c % msize;
            for i in 0..u.size1 { xlarge.set(i, col, x[i]); }
            c += 1;

            if c % msize == 0 || c == t_last {
                let l = if c % msize == 0 { msize } else { c % msize };
                self.utx_batch(u, &xlarge, &mut utxlarge, l);
                for v in xlarge.data.iter_mut() { *v = 0.0; }
                // the default mode's route (`improved::lmm1`); the fast path is `lmm_stream`
                if crate::changes::on("lmm_sums") {
                    crate::improved::lmm1::tests(self, l, eval, utw, uty, &utxlarge, Some(&mut st));
                    continue;
                }
                for i in 0..l {
                    for (r, v) in utx.iter_mut().enumerate() { *v = utxlarge.get(r, i); }
                    calc_uab_x(utw, uty, &utx, &mut uab);
                    let t0 = std::time::Instant::now();
                    let param1 = FuncParam { calc_null: false, ni_test, n_cvt, eval, uab: &uab, ab: &ab, e_mode: 0 };
                    self.plink_snp(&param1, &mut st);
                    self.time_opt += minutes(t0);
                    self.sum_stat.push(st);
                }
            }
        }
        out::endl();
    }

    /// `LMM::WriteFiles`: the file `path_out`/`file_out`.assoc.txt.
    pub fn write_files(&self) {
        let file_str = format!("{}/{}.assoc.txt", self.path_out, self.file_out);
        let f = match std::fs::File::create(&file_str) {
            Ok(f) => f,
            Err(_) => { out::line(&format!("error writing file: {file_str}")); return; }
        };
        let mut outfile = std::io::BufWriter::new(f);
        let _ = self.write_assoc(&mut outfile);
        let _ = outfile.flush();
    }

    /// What `WriteFiles` writes, to any sink.
    pub fn write_assoc(&self, outfile: &mut dyn Write) -> std::io::Result<()> {
        let a_mode = self.a_mode;
        let mut s = String::new();
        let common_header = |s: &mut String| assoc_common_header(a_mode, s);
        let sumstats = |s: &mut String, st: &SumStat| assoc_sumstats(a_mode, s, st);

        if !self.file_gene.is_empty() {
            s.push_str("geneID\t");
            common_header(&mut s);
            outfile.write_all(s.as_bytes())?;
            for (t, st) in self.sum_stat.iter().enumerate() {
                s.clear();
                s.push_str(&self.snp_info[t].rs_number);
                s.push('\t');
                sumstats(&mut s, st);
                outfile.write_all(s.as_bytes())?;
            }
        } else {
            let process_gwasnps = !self.set_gwa_snps.is_empty();
            s.push_str(ASSOC_SNP_HEADER);
            common_header(&mut s);
            outfile.write_all(s.as_bytes())?;
            let mut t = 0usize;
            for (i, info) in self.snp_info.iter().enumerate() {
                if self.indicator_snp[i] == 0 { continue; }
                if process_gwasnps && !self.set_gwa_snps.contains(&info.rs_number) { continue; }
                s.clear();
                assoc_snp(&mut s, info);
                sumstats(&mut s, &self.sum_stat[t]);
                outfile.write_all(s.as_bytes())?;
                t += 1;
            }
        }
        Ok(())
    }
}

/// The columns of a SNP in the table of `WriteFiles`.
pub(crate) const ASSOC_SNP_HEADER: &str = "chr\trs\tps\tn_miss\tallele1\tallele0\taf\t";

/// The header of the results of a test in the table of `WriteFiles`, by mode.
pub(crate) fn assoc_common_header(a_mode: i32, s: &mut String) {
    if a_mode != M_LMM2 { s.push_str("beta\tse\t"); }
    if a_mode != M_LMM3 && a_mode != M_LMM9 { s.push_str("logl_H1\t"); }
    match a_mode {
        M_LMM1 => s.push_str("l_remle\tp_wald\n"),
        M_LMM2 | M_LMM9 => s.push_str("l_mle\tp_lrt\n"),
        M_LMM3 => s.push_str("p_score\n"),
        M_LMM4 => s.push_str("l_remle\tl_mle\tp_wald\tp_lrt\tp_score\n"),
        _ => {}
    }
}

/// The columns of a SNP in a row of the table of `WriteFiles`.
pub(crate) fn assoc_snp(s: &mut String, info: &crate::types::SnpInfo) {
    s.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t", info.chr, info.rs_number, info.base_position, info.n_miss, info.a_minor, info.a_major, fixed(info.maf, 3)));
}

/// The results of a test in a row of the table of `WriteFiles`, by mode.
pub(crate) fn assoc_sumstats(a_mode: i32, s: &mut String, st: &SumStat) {
    // 6 digits, as GEMMA (`GEMMA_FAST_TEST_DIGITS` for the validation of the modes)
    let e = |x: f64| sci(x, crate::changes::assoc_digits());
    if a_mode != M_LMM2 { s.push_str(&e(st.beta)); s.push('\t'); s.push_str(&e(st.se)); s.push('\t'); }
    if a_mode != M_LMM3 && a_mode != M_LMM9 { s.push_str(&e(st.logl_h1)); s.push('\t'); }
    match a_mode {
        M_LMM1 => { s.push_str(&e(st.lambda_remle)); s.push('\t'); s.push_str(&e(st.p_wald)); s.push('\n'); }
        M_LMM2 | M_LMM9 => { s.push_str(&e(st.lambda_mle)); s.push('\t'); s.push_str(&e(st.p_lrt)); s.push('\n'); }
        M_LMM3 => { s.push_str(&e(st.p_score)); s.push('\n'); }
        M_LMM4 => {
            for (k, v) in [st.lambda_remle, st.lambda_mle, st.p_wald, st.p_lrt, st.p_score].iter().enumerate() {
                if k > 0 { s.push('\t'); }
                s.push_str(&e(*v));
            }
            s.push('\n');
        }
        _ => {}
    }
}

/// The SNPs of a BIMBAM mean genotype file as `LMM::AnalyzeBimbam` hands them to `Analyze`:
/// SNP `num` (counted from 0 among all lines of the file, the lines before it read and passed
/// over) as its name and one genotype per individual, NaN for `NA`. A line is the SNP's name,
/// two more fields and the genotypes, separated by spaces, commas or tabs; a genotype is read
/// with `atof`.
pub(crate) fn bimbam_fetcher<'a>(infile: &'a mut dyn BufRead, file_geno: String, ni_total: usize) -> impl FnMut(usize) -> (String, Vec<f64>) + 'a {
    let mut prev_line = 0usize;
    let mut line: Vec<u8> = Vec::new();
    move |num: usize| -> (String, Vec<f64>) {
        while prev_line <= num {
            // also read SNPs that were skipped
            safe_getline(infile, &mut line);
            prev_line += 1;
        }
        const DELIMS: &[u8] = b" , \t";
        // do_strtok_safe of debug.cpp, called inside the lambda of AnalyzeBimbam
        let fail = |src_line: u32| -> ! {
            debug::fail_at_msg("src/lmm.cpp", src_line, &format!("Parsing input file '{file_geno}' failed in function operator()"))
        };
        let mut tk = crate::text::Strtok::new(&line);
        let tok = match tk.next(DELIMS) { Some(t) => t, None => fail(1677) };
        let snp = String::from_utf8_lossy(tok).into_owned();
        if tk.next(DELIMS).is_none() { fail(1681); }
        if tk.next(DELIMS).is_none() { fail(1682); }
        let mut gs = vec![f64::NAN; ni_total];
        for g in gs.iter_mut() {
            let tok = match tk.next(DELIMS) { Some(t) => t, None => fail(1687) };
            if tok != b"NA" { *g = atof(tok); }
        }
        (snp, gs)
    }
}
