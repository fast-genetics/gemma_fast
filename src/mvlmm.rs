// SPDX-License-Identifier: GPL-3.0-or-later
//! The multivariate linear mixed model of GEMMA 0.98.5 (`src/mvlmm.cpp`), operation for
//! operation: the null model (EM, then Newton-Raphson, for REML and for ML), the Wald,
//! likelihood ratio and score tests per SNP from a PLINK `.bed` file or a BIMBAM mean
//! genotype file, the corrected p-values of `-crt`, and the file `.assoc.txt`.
//!
//! Not here: the GXE variants and `Analyzebgen`.
//!
//! The helpers of `mathfunc.cpp`, `lapack.cpp`, `fastblas.cpp` and the part of `lmm.cpp` that
//! `MphInitial` calls (`CalcLambda`, `CalcLmmVgVeBeta` and what they rest on) are private
//! functions of this file.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop, non_snake_case)]

use crate::cstr::Tok;
use crate::debug::{enforce_fail, gsl_error};
use crate::eigenlib::{lu_decomp, lu_invert};
use crate::fmt::{fixed, sci};
use crate::io::{at_pace, progress_bar, BedStream, LineReader, Lines};
use crate::mathfunc::safe_sqrt;
use crate::out;
use crate::text::atof;
use crate::types::{Mat, SnpInfo};
use fast_gsl::v26::{blas, cdf, linalg, roots, Status};
use fast_libm::Glibc;
use fast_openblas::v039;
use std::io::Write;

/// Set once the tests of the SNPs begin: `MphNR` then runs for a SNP, not for the null model.
static IN_SNP_TESTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `MPHSUMSTAT` of mvlmm.h.
#[derive(Clone, Debug, Default)]
pub struct MphSumStat {
    pub v_beta: Vec<f64>,
    pub p_wald: f64,
    pub p_lrt: f64,
    pub p_score: f64,
    pub v_Vg: Vec<f64>,
    pub v_Ve: Vec<f64>,
    pub v_Vbeta: Vec<f64>,
}

// ---------------------------------------------------------------------------------------
// GSL's element-wise operations (GSL 2.6: matrix/oper_source.c, vector/oper_source.c) and
// small helpers on `Mat`.
// ---------------------------------------------------------------------------------------

/// `gsl_matrix_add`.
fn mat_add(a: &mut Mat, b: &Mat) { for (x, y) in a.data.iter_mut().zip(&b.data) { *x += *y; } }
/// `gsl_matrix_sub`.
fn mat_sub(a: &mut Mat, b: &Mat) { for (x, y) in a.data.iter_mut().zip(&b.data) { *x -= *y; } }
/// `gsl_matrix_mul_elements`.
fn mat_mul_elements(a: &mut Mat, b: &Mat) { for (x, y) in a.data.iter_mut().zip(&b.data) { *x *= *y; } }
/// `gsl_matrix_scale` (a plain loop in GSL 2.6).
fn mat_scale(a: &mut Mat, x: f64) { for v in a.data.iter_mut() { *v *= x; } }
/// `gsl_matrix_set_zero` (of the `size1` rows the matrix has now: `xHi_all` is used with
/// fewer rows for the null model).
fn mat_zero(a: &mut Mat) { let n = a.size1 * a.size2; for v in a.data[..n].iter_mut() { *v = 0.0; } }
/// `gsl_matrix_transpose_memcpy`.
fn mat_transpose(a: &Mat) -> Mat {
    let mut t = Mat::zeros(a.size2, a.size1);
    for i in 0..a.size1 { for j in 0..a.size2 { t.data[j * a.size1 + i] = a.data[i * a.size2 + j]; } }
    t
}
/// A copy of the block of `r` rows and `c` columns at (`i0`, `j0`).
fn sub(m: &Mat, i0: usize, j0: usize, r: usize, c: usize) -> Mat {
    let mut s = Mat::zeros(r, c);
    for i in 0..r { s.data[i * c..(i + 1) * c].copy_from_slice(&m.data[(i0 + i) * m.size2 + j0..(i0 + i) * m.size2 + j0 + c]); }
    s
}
/// Writes `s` into the block at (`i0`, `j0`).
fn set_sub(m: &mut Mat, i0: usize, j0: usize, s: &Mat) {
    let c = s.size2;
    for i in 0..s.size1 { m.data[(i0 + i) * m.size2 + j0..(i0 + i) * m.size2 + j0 + c].copy_from_slice(&s.data[i * c..(i + 1) * c]); }
}
/// `gsl_blas_dgemm` on whole matrices.
fn gemm(ta: u8, tb: u8, alpha: f64, a: &Mat, b: &Mat, beta: f64, c: &mut Mat) {
    let k = if ta == b'N' { a.size2 } else { a.size1 };
    blas::dgemm(ta, tb, c.size1, c.size2, k, alpha, &a.data, a.size2, &b.data, b.size2, beta, &mut c.data, c.size2);
}
/// `gsl_blas_dgemv` on a whole matrix and vectors of step 1.
fn gemv(t: u8, alpha: f64, a: &Mat, x: &[f64], beta: f64, y: &mut [f64]) {
    blas::dgemv(t, a.size1, a.size2, alpha, &a.data, a.size2, x, 1, beta, y, 1);
}
/// `gsl_blas_ddot` of two vectors of step 1.
fn dot(x: &[f64], y: &[f64]) -> f64 { blas::ddot(x.len(), x, 1, y, 1) }
/// Copies the upper triangle to the lower one.
fn sym_from_upper(a: &mut Mat) {
    for i in 0..a.size1 { for j in 0..i { let v = a.get(j, i); a.set(i, j, v); } }
}

// ---------------------------------------------------------------------------------------
// mathfunc.cpp, lapack.cpp, fastblas.cpp
// ---------------------------------------------------------------------------------------

/// `safe_log` (mathfunc.cpp): the checks run only in check mode with debugging on.
#[inline]
fn safe_log(d: f64) -> f64 { d.glibc_ln() }

/// `EigenDecomp(G, U, eval, 0)` (lapack.cpp): `dsyevr`. `g` is destroyed.
fn eigen_decomp(g: &mut Mat, u: &mut Mat, eval: &mut [f64]) -> f64 { crate::eigenlib::eigen_decomp(g, u, eval, 0) }

/// `LULndet` (lapack.cpp, line 342).
fn lu_lndet(lu: &Mat) -> f64 {
    let res = linalg::lu_lndet(&lu.data, lu.size1, lu.size2);
    if res.is_infinite() {
        enforce_fail("LU determinant is zero -> LU is not invertable", "src/lapack.cpp", 342, "LULndet");
    }
    res
}

/// `LUSolve` (lapack.cpp, line 350).
fn lu_solve(lu: &Mat, p: &[usize], b: &[f64], x: &mut [f64]) {
    let st = linalg::lu_solve(&lu.data, lu.size1, lu.size2, p, b, x);
    if st != Status::Success {
        gsl_error("matrix is singular", "lu.c", 311, 1);
    }
}

// ---------------------------------------------------------------------------------------
// mvlmm.cpp: the EM algorithm
// ---------------------------------------------------------------------------------------

/// `EigenProc`.
fn eigen_proc(v_g: &Mat, v_e: &Mat, d_l: &mut [f64], ult_veh: &mut Mat, ult_vehi: &mut Mat) -> f64 {
    let d_size = v_g.size1;
    let mut logdet_ve = 0.0;
    let mut lambda = Mat::zeros(d_size, d_size);
    let mut v_e_temp = v_e.clone();
    let mut v_e_h = Mat::zeros(d_size, d_size);
    let mut v_e_hi = Mat::zeros(d_size, d_size);
    let mut vg_vehi = Mat::zeros(d_size, d_size);
    let mut u_l = Mat::zeros(d_size, d_size);

    eigen_decomp(&mut v_e_temp, &mut u_l, d_l);

    for i in 0..d_size {
        let mut d = d_l[i];
        if d <= 0.0 { continue; }
        logdet_ve += safe_log(d);
        let u_col = u_l.col(i);
        d = safe_sqrt(d);
        blas::dsyr(b'U', d_size, d, &u_col, 1, &mut v_e_h.data, d_size);
        d = 1.0 / d;
        blas::dsyr(b'U', d_size, d, &u_col, 1, &mut v_e_hi.data, d_size);
    }
    sym_from_upper(&mut v_e_h);
    sym_from_upper(&mut v_e_hi);

    gemm(b'N', b'N', 1.0, v_g, &v_e_hi, 0.0, &mut vg_vehi);
    gemm(b'N', b'N', 1.0, &v_e_hi, &vg_vehi, 0.0, &mut lambda);

    eigen_decomp(&mut lambda, &mut u_l, d_l);

    for i in 0..d_size { if d_l[i] < 0.0 { d_l[i] = 0.0; } }

    gemm(b'T', b'N', 1.0, &u_l, &v_e_h, 0.0, ult_veh);
    gemm(b'T', b'N', 1.0, &u_l, &v_e_hi, 0.0, ult_vehi);
    logdet_ve
}

/// `CalcQi`. `x` is `c_size` rows of `n_size` numbers.
fn calc_qi(eval: &[f64], d_l: &[f64], x: &Mat, qi: &mut Mat) -> f64 {
    let (n_size, d_size, dc_size) = (eval.len(), d_l.len(), qi.size1);
    let c_size = dc_size / d_size;
    let mut q = Mat::zeros(dc_size, dc_size);
    for i in 0..c_size {
        for j in 0..c_size {
            for l in 0..d_size {
                let dl = d_l[l];
                let d;
                if j < i {
                    d = q.get(j * d_size + l, i * d_size + l);
                } else {
                    let mut s = 0.0;
                    for k in 0..n_size {
                        let d1 = x.get(i, k);
                        let d2 = x.get(j, k);
                        let delta = eval[k];
                        s += d1 * d2 / (dl * delta + 1.0);
                    }
                    d = s;
                }
                q.set(i * d_size + l, j * d_size + l, d);
            }
        }
    }
    let mut pmt = vec![0usize; dc_size];
    lu_decomp(&mut q, &mut pmt);
    lu_invert(&q, &pmt, qi);
    lu_lndet(&q)
}

/// `CalcXHiY`.
fn calc_xhiy(eval: &[f64], d_l: &[f64], x: &Mat, ult_vehi_y: &Mat, xhiy: &mut [f64]) {
    let (n_size, c_size, d_size) = (eval.len(), x.size1, d_l.len());
    for i in 0..d_size {
        let dl = d_l[i];
        for j in 0..c_size {
            let mut d = 0.0;
            for k in 0..n_size {
                let xv = x.get(j, k);
                let y = ult_vehi_y.get(i, k);
                let delta = eval[k];
                d += xv * y / (delta * dl + 1.0);
            }
            xhiy[j * d_size + i] = d;
        }
    }
}

/// `CalcOmega`.
fn calc_omega(eval: &[f64], d_l: &[f64], omega_u: &mut Mat, omega_e: &mut Mat) {
    for k in 0..eval.len() {
        let delta = eval[k];
        for i in 0..d_l.len() {
            let dl = d_l[i];
            let d_u = dl / (delta * dl + 1.0);
            let d_e = delta * d_u;
            omega_u.set(i, k, d_u);
            omega_e.set(i, k, d_e);
        }
    }
}

/// `UpdateU`.
fn update_u(omega_e: &Mat, ult_vehi_y: &Mat, ult_vehi_bx: &Mat, ult_vehi_u: &mut Mat) {
    ult_vehi_u.data.copy_from_slice(&ult_vehi_y.data);
    mat_sub(ult_vehi_u, ult_vehi_bx);
    mat_mul_elements(ult_vehi_u, omega_e);
}

/// `UpdateE`.
fn update_e(ult_vehi_y: &Mat, ult_vehi_bx: &Mat, ult_vehi_u: &Mat, ult_vehi_e: &mut Mat) {
    ult_vehi_e.data.copy_from_slice(&ult_vehi_y.data);
    mat_sub(ult_vehi_e, ult_vehi_bx);
    mat_sub(ult_vehi_e, ult_vehi_u);
}

/// `UpdateL_B`.
fn update_l_b(x: &Mat, xxti: &Mat, ult_vehi_y: &Mat, ult_vehi_u: &Mat, ult_vehi_bx: &mut Mat, ult_vehi_b: &mut Mat) {
    let (c_size, d_size) = (x.size1, ult_vehi_y.size1);
    let mut yux = Mat::zeros(d_size, c_size);
    ult_vehi_bx.data.copy_from_slice(&ult_vehi_y.data);
    mat_sub(ult_vehi_bx, ult_vehi_u);
    gemm(b'N', b'T', 1.0, ult_vehi_bx, x, 0.0, &mut yux);
    gemm(b'N', b'N', 1.0, &yux, xxti, 0.0, ult_vehi_b);
}

/// `UpdateRL_B`.
fn update_rl_b(xhiy: &[f64], qi: &Mat, ult_vehi_b: &mut Mat) {
    let (d_size, c_size, dc_size) = (ult_vehi_b.size1, ult_vehi_b.size2, qi.size1);
    let mut b = vec![0.0; dc_size];
    gemv(b'N', 1.0, qi, xhiy, 0.0, &mut b);
    for i in 0..c_size { for l in 0..d_size { ult_vehi_b.set(l, i, b[i * d_size + l]); } }
}

/// `UpdateV`.
fn update_v(eval: &[f64], u: &Mat, e: &Mat, sigma_uu: &Mat, sigma_ee: &Mat, v_g: &mut Mat, v_e: &mut Mat) {
    let (n_size, d_size) = (eval.len(), u.size1);
    mat_zero(v_g);
    mat_zero(v_e);
    for k in 0..n_size {
        let delta = eval[k];
        if delta == 0.0 { continue; }
        let u_col = u.col(k);
        blas::dsyr(b'U', d_size, 1.0 / delta, &u_col, 1, &mut v_g.data, d_size);
    }
    blas::dsyrk(b'U', b'N', d_size, n_size, 1.0, &e.data, e.size2, 0.0, &mut v_e.data, d_size);
    sym_from_upper(v_g);
    sym_from_upper(v_e);
    mat_add(v_g, sigma_uu);
    mat_add(v_e, sigma_ee);
    mat_scale(v_g, 1.0 / n_size as f64);
    mat_scale(v_e, 1.0 / n_size as f64);
}

/// `CalcSigma`.
fn calc_sigma(func_name: u8, eval: &[f64], d_l: &[f64], x: &Mat, omega_u: &Mat, omega_e: &Mat, ult_veh: &Mat, qi: &Mat, sigma_uu: &mut Mat, sigma_ee: &mut Mat) {
    let (n_size, c_size, d_size, dc_size) = (eval.len(), x.size1, d_l.len(), qi.size1);
    mat_zero(sigma_uu);
    mat_zero(sigma_ee);
    for k in 0..n_size {
        for i in 0..d_size {
            sigma_uu.data[i * d_size + i] += omega_u.get(i, k);
        }
        for i in 0..d_size {
            sigma_ee.data[i * d_size + i] += omega_e.get(i, k);
        }
    }
    if func_name == b'R' || func_name == b'r' {
        let mut m_u = Mat::zeros(dc_size, d_size);
        let mut m_e = Mat::zeros(dc_size, d_size);
        let mut qim = Mat::zeros(dc_size, d_size);
        for k in 0..n_size {
            let delta = eval[k];
            for i in 0..d_size {
                let dl = d_l[i];
                for j in 0..c_size {
                    let xv = x.get(j, k);
                    let d = xv / (delta * dl + 1.0);
                    m_e.set(j * d_size + i, i, d);
                    m_u.set(j * d_size + i, i, d * dl);
                }
            }
            gemm(b'N', b'N', 1.0, qi, &m_u, 0.0, &mut qim);
            gemm(b'T', b'N', delta, &m_u, &qim, 1.0, sigma_uu);
            gemm(b'N', b'N', 1.0, qi, &m_e, 0.0, &mut qim);
            gemm(b'T', b'N', 1.0, &m_e, &qim, 1.0, sigma_ee);
        }
    }
    let mut m = Mat::zeros(d_size, d_size);
    gemm(b'N', b'N', 1.0, sigma_uu, ult_veh, 0.0, &mut m);
    gemm(b'T', b'N', 1.0, ult_veh, &m, 0.0, sigma_uu);
    gemm(b'N', b'N', 1.0, sigma_ee, ult_veh, 0.0, &mut m);
    gemm(b'T', b'N', 1.0, ult_veh, &m, 0.0, sigma_ee);
}

/// `MphCalcLogL`.
fn mph_calc_logl(eval: &[f64], xhiy: &[f64], d_l: &[f64], ult_vehi_y: &Mat, qi: &Mat) -> f64 {
    let (n_size, d_size, dc_size) = (eval.len(), d_l.len(), qi.size1);
    let mut logl = 0.0;
    for k in 0..n_size {
        let delta = eval[k];
        for i in 0..d_size {
            let y = ult_vehi_y.get(i, k);
            let dl = d_l[i];
            let d = delta * dl + 1.0;
            logl += y * y / d + safe_log(d);
        }
    }
    let mut qiv = vec![0.0; dc_size];
    gemv(b'N', 1.0, qi, xhiy, 0.0, &mut qiv);
    let d = dot(xhiy, &qiv);
    logl -= d;
    -0.5 * logl
}

const M_PI: f64 = 3.14159265358979323846;

/// `MphEM`. `x` is `c_size` rows of `n_size` numbers, `y` is `d_size` rows, `b` is `d_size`
/// by `c_size`.
fn mph_em(func_name: u8, max_iter: usize, max_prec: f64, eval: &[f64], x: &Mat, y: &Mat,
          u_hat: &mut Mat, e_hat: &mut Mat, omega_u: &mut Mat, omega_e: &mut Mat, ult_vehi_y: &mut Mat,
          ult_vehi_bx: &mut Mat, ult_vehi_u: &mut Mat, ult_vehi_e: &mut Mat, v_g: &mut Mat, v_e: &mut Mat, b: &mut Mat) -> f64 {
    let (n_size, c_size, d_size) = (eval.len(), x.size1, y.size1);
    let dc_size = d_size * c_size;
    let restricted = func_name == b'R' || func_name == b'r';

    let mut xxt = Mat::zeros(c_size, c_size);
    let mut xxti = Mat::zeros(c_size, c_size);
    let mut d_l = vec![0.0; d_size];
    let mut ult_veh = Mat::zeros(d_size, d_size);
    let mut ult_vehi = Mat::zeros(d_size, d_size);
    let mut ult_vehi_b = Mat::zeros(d_size, c_size);
    let mut qi = Mat::zeros(dc_size, dc_size);
    let mut sigma_uu = Mat::zeros(d_size, d_size);
    let mut sigma_ee = Mat::zeros(d_size, d_size);
    let mut xhiy = vec![0.0; dc_size];
    let mut pmt = vec![0usize; c_size];

    let (mut logl_old, mut logl_new) = (0.0f64, 0.0f64);

    blas::dsyrk(b'U', b'N', c_size, n_size, 1.0, &x.data, x.size2, 0.0, &mut xxt.data, c_size);
    sym_from_upper(&mut xxt);
    lu_decomp(&mut xxt, &mut pmt);
    lu_invert(&xxt, &pmt, &mut xxti);

    let logl_const = if restricted {
        -0.5 * (n_size - c_size) as f64 * d_size as f64 * safe_log(2.0 * M_PI) + 0.5 * d_size as f64 * lu_lndet(&xxt)
    } else {
        -0.5 * n_size as f64 * d_size as f64 * safe_log(2.0 * M_PI)
    };

    for t in 0..max_iter {
        let logdet_ve = eigen_proc(v_g, v_e, &mut d_l, &mut ult_veh, &mut ult_vehi);
        let logdet_q = calc_qi(eval, &d_l, x, &mut qi);

        gemm(b'N', b'N', 1.0, &ult_vehi, y, 0.0, ult_vehi_y);
        calc_xhiy(eval, &d_l, x, ult_vehi_y, &mut xhiy);

        logl_new = logl_const + mph_calc_logl(eval, &xhiy, &d_l, ult_vehi_y, &qi) - 0.5 * n_size as f64 * logdet_ve;
        if restricted {
            logl_new += -0.5 * (logdet_q - c_size as f64 * logdet_ve);
        }
        if t != 0 && (logl_new - logl_old).abs() < max_prec { break; }
        logl_old = logl_new;

        calc_omega(eval, &d_l, omega_u, omega_e);

        if restricted {
            update_rl_b(&xhiy, &qi, &mut ult_vehi_b);
            gemm(b'N', b'N', 1.0, &ult_vehi_b, x, 0.0, ult_vehi_bx);
        } else if t == 0 {
            gemm(b'N', b'N', 1.0, &ult_vehi, b, 0.0, &mut ult_vehi_b);
            gemm(b'N', b'N', 1.0, &ult_vehi_b, x, 0.0, ult_vehi_bx);
        }

        update_u(omega_e, ult_vehi_y, ult_vehi_bx, ult_vehi_u);

        if func_name == b'L' || func_name == b'l' {
            update_l_b(x, &xxti, ult_vehi_y, ult_vehi_u, ult_vehi_bx, &mut ult_vehi_b);
            gemm(b'N', b'N', 1.0, &ult_vehi_b, x, 0.0, ult_vehi_bx);
        }

        update_e(ult_vehi_y, ult_vehi_bx, ult_vehi_u, ult_vehi_e);

        gemm(b'T', b'N', 1.0, &ult_veh, ult_vehi_u, 0.0, u_hat);
        gemm(b'T', b'N', 1.0, &ult_veh, ult_vehi_e, 0.0, e_hat);
        gemm(b'T', b'N', 1.0, &ult_veh, &ult_vehi_b, 0.0, b);

        calc_sigma(func_name, eval, &d_l, x, omega_u, omega_e, &ult_veh, &qi, &mut sigma_uu, &mut sigma_ee);
        update_v(eval, u_hat, e_hat, &sigma_uu, &sigma_ee, v_g, v_e);
    }
    logl_new
}

/// `MphCalcP`. `w` is `c_size` rows of `n_size` numbers.
fn mph_calc_p(eval: &[f64], x_vec: &[f64], w: &Mat, y: &Mat, v_g: &Mat, v_e: &Mat,
              ult_vehi_y: &mut Mat, beta: &mut [f64], vbeta: &mut Mat) -> f64 {
    let (n_size, c_size, d_size) = (eval.len(), w.size1, v_g.size1);
    let dc_size = d_size * c_size;

    let mut d_l = vec![0.0; d_size];
    let mut ult_veh = Mat::zeros(d_size, d_size);
    let mut ult_vehi = Mat::zeros(d_size, d_size);
    let mut qi = Mat::zeros(dc_size, dc_size);
    let mut whix = Mat::zeros(dc_size, d_size);
    let mut qi_whix = Mat::zeros(dc_size, d_size);
    let mut xpx = Mat::zeros(d_size, d_size);
    let mut xpy = vec![0.0; d_size];
    let mut whiy = vec![0.0; dc_size];

    eigen_proc(v_g, v_e, &mut d_l, &mut ult_veh, &mut ult_vehi);
    calc_qi(eval, &d_l, w, &mut qi);

    gemm(b'N', b'N', 1.0, &ult_vehi, y, 0.0, ult_vehi_y);

    for i in 0..d_size {
        let dl = d_l[i];
        let (mut d1, mut d2) = (0.0, 0.0);
        for k in 0..n_size {
            let delta = eval[k];
            let dx = x_vec[k];
            let dy = ult_vehi_y.get(i, k);
            d1 += dx * dy / (delta * dl + 1.0);
            d2 += dx * dx / (delta * dl + 1.0);
        }
        xpy[i] = d1;
        xpx.set(i, i, d2);
        for j in 0..c_size {
            d1 = 0.0;
            d2 = 0.0;
            for k in 0..n_size {
                let delta = eval[k];
                let dx = x_vec[k];
                let dw = w.get(j, k);
                let dy = ult_vehi_y.get(i, k);
                d1 += dx * dw / (delta * dl + 1.0);
                d2 += dy * dw / (delta * dl + 1.0);
            }
            whix.set(j * d_size + i, i, d1);
            whiy[j * d_size + i] = d2;
        }
    }

    gemm(b'N', b'N', 1.0, &qi, &whix, 0.0, &mut qi_whix);
    gemm(b'T', b'N', -1.0, &whix, &qi_whix, 1.0, &mut xpx);
    gemv(b'T', -1.0, &qi_whix, &whiy, 1.0, &mut xpy);

    let mut pmt = vec![0usize; d_size];
    lu_decomp(&mut xpx, &mut pmt);
    lu_solve(&xpx, &pmt, &xpy, &mut d_l);
    lu_invert(&xpx, &pmt, vbeta);

    gemv(b'T', 1.0, &ult_veh, &d_l, 0.0, beta);
    gemm(b'N', b'N', 1.0, vbeta, &ult_veh, 0.0, &mut xpx);
    gemm(b'T', b'N', 1.0, &ult_veh, &xpx, 0.0, vbeta);

    let d = dot(&d_l, &xpy);
    cdf::chisq_q(d, d_size as f64)
}

/// `MphCalcBeta`. `b` and `se_b` may have fewer columns than `w` has rows.
fn mph_calc_beta(eval: &[f64], w: &Mat, y: &Mat, v_g: &Mat, v_e: &Mat, ult_vehi_y: &mut Mat, b: &mut Mat, se_b: &mut Mat) {
    let (n_size, c_size, d_size) = (eval.len(), w.size1, v_g.size1);
    let dc_size = d_size * c_size;

    let mut d_l = vec![0.0; d_size];
    let mut ult_veh = Mat::zeros(d_size, d_size);
    let mut ult_vehi = Mat::zeros(d_size, d_size);
    let mut qi = Mat::zeros(dc_size, dc_size);
    let mut whiy = vec![0.0; dc_size];
    let mut qi_whiy = vec![0.0; dc_size];
    let mut beta = vec![0.0; dc_size];
    let mut vbeta = Mat::zeros(dc_size, dc_size);

    eigen_proc(v_g, v_e, &mut d_l, &mut ult_veh, &mut ult_vehi);
    calc_qi(eval, &d_l, w, &mut qi);

    gemm(b'N', b'N', 1.0, &ult_vehi, y, 0.0, ult_vehi_y);

    for i in 0..d_size {
        let dl = d_l[i];
        for j in 0..c_size {
            let mut d = 0.0;
            for k in 0..n_size {
                let delta = eval[k];
                let dw = w.get(j, k);
                let dy = ult_vehi_y.get(i, k);
                d += dy * dw / (delta * dl + 1.0);
            }
            whiy[j * d_size + i] = d;
        }
    }

    gemv(b'N', 1.0, &qi, &whiy, 0.0, &mut qi_whiy);

    let mut qitemp_sub = Mat::zeros(d_size, d_size);
    let mut vbeta_sub = Mat::zeros(d_size, d_size);
    for i in 0..c_size {
        gemv(b'T', 1.0, &ult_veh, &qi_whiy[i * d_size..(i + 1) * d_size], 0.0, &mut beta[i * d_size..(i + 1) * d_size]);
        for j in 0..c_size {
            if j < i {
                let vbeta_sym = sub(&vbeta, j * d_size, i * d_size, d_size, d_size);
                set_sub(&mut vbeta, i * d_size, j * d_size, &mat_transpose(&vbeta_sym));
            } else {
                let qi_sub = sub(&qi, i * d_size, j * d_size, d_size, d_size);
                gemm(b'N', b'N', 1.0, &qi_sub, &ult_veh, 0.0, &mut qitemp_sub);
                gemm(b'T', b'N', 1.0, &ult_veh, &qitemp_sub, 0.0, &mut vbeta_sub);
                set_sub(&mut vbeta, i * d_size, j * d_size, &vbeta_sub);
            }
        }
    }

    for j in 0..b.size2 {
        for i in 0..b.size1 {
            b.set(i, j, beta[j * d_size + i]);
            se_b.set(i, j, safe_sqrt(vbeta.get(j * d_size + i, j * d_size + i)));
        }
    }
}

// ---------------------------------------------------------------------------------------
// mvlmm.cpp: the Newton-Raphson algorithm
// ---------------------------------------------------------------------------------------

/// `CalcHiQi`. `hi_all` is `d_size` rows of `d_size * n_size` numbers.
fn calc_hiqi(eval: &[f64], x: &Mat, v_g: &Mat, v_e: &Mat, hi_all: &mut Mat, qi: &mut Mat, logdet_h: &mut f64, logdet_q: &mut f64) {
    mat_zero(hi_all);
    mat_zero(qi);
    *logdet_h = 0.0;
    *logdet_q = 0.0;

    let (n_size, c_size, d_size) = (eval.len(), x.size1, v_g.size1);
    let mut mat_dd = Mat::zeros(d_size, d_size);
    let mut ult_veh = Mat::zeros(d_size, d_size);
    let mut ult_vehi = Mat::zeros(d_size, d_size);
    let mut d_l = vec![0.0; d_size];
    let mut hi_k = Mat::zeros(d_size, d_size);

    let logdet_ve = eigen_proc(v_g, v_e, &mut d_l, &mut ult_veh, &mut ult_vehi);
    *logdet_h = n_size as f64 * logdet_ve;
    for k in 0..n_size {
        let delta = eval[k];
        mat_dd.data.copy_from_slice(&ult_vehi.data);
        for i in 0..d_size {
            let dl = d_l[i];
            let d = delta * dl + 1.0;
            v039::dscal(d_size, 1.0 / d, mat_dd.row_mut(i), 1);
            *logdet_h += safe_log(d);
        }
        gemm(b'T', b'N', 1.0, &ult_vehi, &mat_dd, 0.0, &mut hi_k);
        set_sub(hi_all, 0, k * d_size, &hi_k);
    }

    *logdet_q = calc_qi(eval, &d_l, x, qi) - c_size as f64 * logdet_ve;

    let mut out = Mat::zeros(d_size, d_size);
    for i in 0..c_size {
        for j in 0..c_size {
            if j < i {
                let qi_sym = sub(qi, j * d_size, i * d_size, d_size, d_size);
                set_sub(qi, i * d_size, j * d_size, &mat_transpose(&qi_sym));
            } else {
                let qi_sub = sub(qi, i * d_size, j * d_size, d_size, d_size);
                gemm(b'N', b'N', 1.0, &qi_sub, &ult_veh, 0.0, &mut mat_dd);
                gemm(b'T', b'N', 1.0, &ult_veh, &mat_dd, 0.0, &mut out);
                set_sub(qi, i * d_size, j * d_size, &out);
            }
        }
    }
}

/// `Calc_Hiy_all`.
fn calc_hiy_all(y: &Mat, hi_all: &Mat, hiy_all: &mut Mat) {
    mat_zero(hiy_all);
    let (n_size, d_size) = (y.size2, y.size1);
    let mut out = vec![0.0; d_size];
    for k in 0..n_size {
        let hi_k = sub(hi_all, 0, k * d_size, d_size, d_size);
        let y_k = y.col(k);
        gemv(b'N', 1.0, &hi_k, &y_k, 0.0, &mut out);
        hiy_all.set_col(k, &out);
    }
}

/// `Calc_xHi_all`.
fn calc_xhi_all(x: &Mat, hi_all: &Mat, xhi_all: &mut Mat) {
    mat_zero(xhi_all);
    let (n_size, c_size, d_size) = (x.size2, x.size1, hi_all.size1);
    for k in 0..n_size {
        for i in 0..c_size {
            let d = x.get(i, k);
            for a in 0..d_size {
                for b in 0..d_size {
                    let v = hi_all.get(a, k * d_size + b) * d;
                    xhi_all.set(i * d_size + a, k * d_size + b, v);
                }
            }
        }
    }
}

/// `Calc_yHiy`.
fn calc_yhiy(y: &Mat, hiy_all: &Mat) -> f64 {
    let mut yhiy = 0.0;
    let (n_size, d_size, tda) = (y.size2, y.size1, y.size2);
    for k in 0..n_size {
        let d = blas::ddot(d_size, &hiy_all.data[k..], tda, &y.data[k..], tda);
        yhiy += d;
    }
    yhiy
}

/// `Calc_xHiy`.
fn calc_xhiy_nr(y: &Mat, xhi: &Mat, xhiy: &mut [f64]) {
    for v in xhiy.iter_mut() { *v = 0.0; }
    let (n_size, d_size, dc_size) = (y.size2, y.size1, xhi.size1);
    for k in 0..n_size {
        let y_k = y.col(k);
        blas::dgemv(b'N', dc_size, d_size, 1.0, &xhi.data[k * d_size..], xhi.size2, &y_k, 1, 1.0, xhiy, 1);
    }
}

/// `GetIndex`.
fn get_index(i: usize, j: usize, d_size: usize) -> usize {
    if i >= d_size || j >= d_size { return 0; }
    let (s, l) = if j < i { (j, i) } else { (i, j) };
    (2 * d_size - s + 1) * s / 2 + l - s
}

/// `Calc_yHiDHiy`.
fn calc_yhidhiy(eval: &[f64], hiy: &Mat, i: usize, j: usize) -> (f64, f64) {
    let (mut g, mut e) = (0.0, 0.0);
    for k in 0..eval.len() {
        let delta = eval[k];
        let d1 = hiy.get(i, k);
        let d2 = hiy.get(j, k);
        if i == j {
            g += delta * d1 * d2;
            e += d1 * d2;
        } else {
            g += delta * d1 * d2 * 2.0;
            e += d1 * d2 * 2.0;
        }
    }
    (g, e)
}

/// `gsl_blas_daxpy` of a column of `m` (a view with the step `tda`) onto `y` of step `incy`.
#[inline]
fn axpy_col(alpha: f64, m: &Mat, col: usize, y: &mut [f64], incy: usize) {
    blas::daxpy(m.size1, alpha, &m.data[col..], m.size2, y, incy);
}
/// `gsl_blas_ddot` of row `row` of `a` with column `col` of `b`.
#[inline]
fn dot_row_col(a: &Mat, row: usize, off: usize, n: usize, b: &Mat, col: usize) -> f64 {
    blas::ddot(n, &a.data[row * a.size2 + off..], 1, &b.data[col..], b.size2)
}
/// `gsl_blas_ddot` of a vector with column `col` of `b`.
#[inline]
fn dot_vec_col(x: &[f64], b: &Mat, col: usize) -> f64 { blas::ddot(x.len(), x, 1, &b.data[col..], b.size2) }

/// `Calc_xHiDHiy`. `g` and `e` are vectors of the step `inc`.
fn calc_xhidhiy(eval: &[f64], xhi: &Mat, hiy: &Mat, i: usize, j: usize, g: &mut [f64], e: &mut [f64], inc: usize) {
    for a in 0..xhi.size1 { g[a * inc] = 0.0; e[a * inc] = 0.0; }
    let (n_size, d_size) = (eval.len(), hiy.size1);
    for k in 0..n_size {
        let delta = eval[k];
        let mut d = hiy.get(j, k);
        axpy_col(d * delta, xhi, k * d_size + i, g, inc);
        axpy_col(d, xhi, k * d_size + i, e, inc);
        if i != j {
            d = hiy.get(i, k);
            axpy_col(d * delta, xhi, k * d_size + j, g, inc);
            axpy_col(d, xhi, k * d_size + j, e, inc);
        }
    }
}

/// `Calc_xHiDHix`.
fn calc_xhidhix(eval: &[f64], xhi: &Mat, i: usize, j: usize, g: &mut Mat, e: &mut Mat) {
    mat_zero(g);
    mat_zero(e);
    let (n_size, dc_size) = (eval.len(), xhi.size1);
    let d_size = xhi.size2 / n_size;
    let mut mat_dcdc = Mat::zeros(dc_size, dc_size);
    for k in 0..n_size {
        let delta = eval[k];
        mat_zero(&mut mat_dcdc);
        blas::dger(dc_size, dc_size, 1.0, &xhi.data[k * d_size + i..], xhi.size2, &xhi.data[k * d_size + j..], xhi.size2, &mut mat_dcdc.data, dc_size);
        let mut mat_dcdc_t = mat_transpose(&mat_dcdc);
        mat_add(e, &mat_dcdc);
        mat_scale(&mut mat_dcdc, delta);
        mat_add(g, &mat_dcdc);
        if i != j {
            mat_add(e, &mat_dcdc_t);
            mat_scale(&mut mat_dcdc_t, delta);
            mat_add(g, &mat_dcdc_t);
        }
    }
}

/// `Calc_yHiDHiDHiy`: (gg, ee, ge).
fn calc_yhidhidhiy(eval: &[f64], hi: &Mat, hiy: &Mat, i1: usize, j1: usize, i2: usize, j2: usize) -> (f64, f64, f64) {
    let (mut gg, mut ee, mut ge) = (0.0, 0.0, 0.0);
    let (n_size, d_size) = (eval.len(), hiy.size1);
    for k in 0..n_size {
        let delta = eval[k];
        let d_hiy_i1 = hiy.get(i1, k);
        let d_hiy_j1 = hiy.get(j1, k);
        let d_hiy_i2 = hiy.get(i2, k);
        let d_hiy_j2 = hiy.get(j2, k);
        let d_hi_i1i2 = hi.get(i1, k * d_size + i2);
        let d_hi_i1j2 = hi.get(i1, k * d_size + j2);
        let d_hi_j1i2 = hi.get(j1, k * d_size + i2);
        let d_hi_j1j2 = hi.get(j1, k * d_size + j2);
        if i1 == j1 {
            gg += delta * delta * (d_hiy_i1 * d_hi_j1i2 * d_hiy_j2);
            ee += d_hiy_i1 * d_hi_j1i2 * d_hiy_j2;
            ge += delta * (d_hiy_i1 * d_hi_j1i2 * d_hiy_j2);
            if i2 != j2 {
                gg += delta * delta * (d_hiy_i1 * d_hi_j1j2 * d_hiy_i2);
                ee += d_hiy_i1 * d_hi_j1j2 * d_hiy_i2;
                ge += delta * (d_hiy_i1 * d_hi_j1j2 * d_hiy_i2);
            }
        } else {
            gg += delta * delta * (d_hiy_i1 * d_hi_j1i2 * d_hiy_j2 + d_hiy_j1 * d_hi_i1i2 * d_hiy_j2);
            ee += d_hiy_i1 * d_hi_j1i2 * d_hiy_j2 + d_hiy_j1 * d_hi_i1i2 * d_hiy_j2;
            ge += delta * (d_hiy_i1 * d_hi_j1i2 * d_hiy_j2 + d_hiy_j1 * d_hi_i1i2 * d_hiy_j2);
            if i2 != j2 {
                gg += delta * delta * (d_hiy_i1 * d_hi_j1j2 * d_hiy_i2 + d_hiy_j1 * d_hi_i1j2 * d_hiy_i2);
                ee += d_hiy_i1 * d_hi_j1j2 * d_hiy_i2 + d_hiy_j1 * d_hi_i1j2 * d_hiy_i2;
                ge += delta * (d_hiy_i1 * d_hi_j1j2 * d_hiy_i2 + d_hiy_j1 * d_hi_i1j2 * d_hiy_i2);
            }
        }
    }
    (gg, ee, ge)
}

/// `Calc_xHiDHiDHiy`. The three results are vectors of the step `inc`.
fn calc_xhidhidhiy(eval: &[f64], hi: &Mat, xhi: &Mat, hiy: &Mat, i1: usize, j1: usize, i2: usize, j2: usize,
                   gg: &mut [f64], ee: &mut [f64], ge: &mut [f64], inc: usize) {
    for a in 0..xhi.size1 { gg[a * inc] = 0.0; ee[a * inc] = 0.0; ge[a * inc] = 0.0; }
    let (n_size, d_size) = (eval.len(), hiy.size1);
    for k in 0..n_size {
        let delta = eval[k];
        let ci = k * d_size + i1;
        let cj = k * d_size + j1;
        let d_hiy_i = hiy.get(i2, k);
        let d_hiy_j = hiy.get(j2, k);
        let d_hi_i1i2 = hi.get(i1, k * d_size + i2);
        let d_hi_i1j2 = hi.get(i1, k * d_size + j2);
        let d_hi_j1i2 = hi.get(j1, k * d_size + i2);
        let d_hi_j1j2 = hi.get(j1, k * d_size + j2);
        if i1 == j1 {
            axpy_col(delta * delta * d_hi_j1i2 * d_hiy_j, xhi, ci, gg, inc);
            axpy_col(d_hi_j1i2 * d_hiy_j, xhi, ci, ee, inc);
            axpy_col(delta * d_hi_j1i2 * d_hiy_j, xhi, ci, ge, inc);
            if i2 != j2 {
                axpy_col(delta * delta * d_hi_j1j2 * d_hiy_i, xhi, ci, gg, inc);
                axpy_col(d_hi_j1j2 * d_hiy_i, xhi, ci, ee, inc);
                axpy_col(delta * d_hi_j1j2 * d_hiy_i, xhi, ci, ge, inc);
            }
        } else {
            axpy_col(delta * delta * d_hi_j1i2 * d_hiy_j, xhi, ci, gg, inc);
            axpy_col(d_hi_j1i2 * d_hiy_j, xhi, ci, ee, inc);
            axpy_col(delta * d_hi_j1i2 * d_hiy_j, xhi, ci, ge, inc);

            axpy_col(delta * delta * d_hi_i1i2 * d_hiy_j, xhi, cj, gg, inc);
            axpy_col(d_hi_i1i2 * d_hiy_j, xhi, cj, ee, inc);
            axpy_col(delta * d_hi_i1i2 * d_hiy_j, xhi, cj, ge, inc);

            if i2 != j2 {
                axpy_col(delta * delta * d_hi_j1j2 * d_hiy_i, xhi, ci, gg, inc);
                axpy_col(d_hi_j1j2 * d_hiy_i, xhi, ci, ee, inc);
                axpy_col(delta * d_hi_j1j2 * d_hiy_i, xhi, ci, ge, inc);

                axpy_col(delta * delta * d_hi_i1j2 * d_hiy_i, xhi, cj, gg, inc);
                axpy_col(d_hi_i1j2 * d_hiy_i, xhi, cj, ee, inc);
                axpy_col(delta * d_hi_i1j2 * d_hiy_i, xhi, cj, ge, inc);
            }
        }
    }
}

/// `Calc_xHiDHiDHix`.
fn calc_xhidhidhix(eval: &[f64], hi: &Mat, xhi: &Mat, i1: usize, j1: usize, i2: usize, j2: usize, gg: &mut Mat, ee: &mut Mat, ge: &mut Mat) {
    mat_zero(gg);
    mat_zero(ee);
    mat_zero(ge);
    let (n_size, d_size, dc_size) = (eval.len(), hi.size1, xhi.size1);
    let tda = xhi.size2;
    let mut mat_dcdc = Mat::zeros(dc_size, dc_size);
    for k in 0..n_size {
        let delta = eval[k];
        let ci1 = k * d_size + i1;
        let cj1 = k * d_size + j1;
        let ci2 = k * d_size + i2;
        let cj2 = k * d_size + j2;
        let d_hi_i1i2 = hi.get(i1, k * d_size + i2);
        let d_hi_i1j2 = hi.get(i1, k * d_size + j2);
        let d_hi_j1i2 = hi.get(j1, k * d_size + i2);
        let d_hi_j1j2 = hi.get(j1, k * d_size + j2);
        let mut step = |alpha: f64, ca: usize, cb: usize, gg: &mut Mat, ee: &mut Mat, ge: &mut Mat| {
            mat_zero(&mut mat_dcdc);
            blas::dger(dc_size, dc_size, alpha, &xhi.data[ca..], tda, &xhi.data[cb..], tda, &mut mat_dcdc.data, dc_size);
            mat_add(ee, &mat_dcdc);
            mat_scale(&mut mat_dcdc, delta);
            mat_add(ge, &mat_dcdc);
            mat_scale(&mut mat_dcdc, delta);
            mat_add(gg, &mat_dcdc);
        };
        if i1 == j1 {
            step(d_hi_j1i2, ci1, cj2, gg, ee, ge);
            if i2 != j2 {
                step(d_hi_j1j2, ci1, ci2, gg, ee, ge);
            }
        } else {
            step(d_hi_j1i2, ci1, cj2, gg, ee, ge);
            step(d_hi_i1i2, cj1, cj2, gg, ee, ge);
            if i2 != j2 {
                step(d_hi_j1j2, ci1, ci2, gg, ee, ge);
                step(d_hi_i1j2, cj1, ci2, gg, ee, ge);
            }
        }
    }
}

/// `Calc_traceHiD`.
fn calc_trace_hid(eval: &[f64], hi: &Mat, i: usize, j: usize) -> (f64, f64) {
    let (mut g, mut e) = (0.0, 0.0);
    let d_size = hi.size1;
    for k in 0..eval.len() {
        let delta = eval[k];
        let d = hi.get(j, k * d_size + i);
        if i == j {
            g += delta * d;
            e += d;
        } else {
            g += delta * d * 2.0;
            e += d * 2.0;
        }
    }
    (g, e)
}

/// `Calc_traceHiDHiD`: (gg, ee, ge).
fn calc_trace_hidhid(eval: &[f64], hi: &Mat, i1: usize, j1: usize, i2: usize, j2: usize) -> (f64, f64, f64) {
    let (mut gg, mut ee, mut ge) = (0.0, 0.0, 0.0);
    let d_size = hi.size1;
    for k in 0..eval.len() {
        let delta = eval[k];
        let d_hi_i1i2 = hi.get(i1, k * d_size + i2);
        let d_hi_i1j2 = hi.get(i1, k * d_size + j2);
        let d_hi_j1i2 = hi.get(j1, k * d_size + i2);
        let d_hi_j1j2 = hi.get(j1, k * d_size + j2);
        if i1 == j1 {
            gg += delta * delta * d_hi_i1j2 * d_hi_j1i2;
            ee += d_hi_i1j2 * d_hi_j1i2;
            ge += delta * d_hi_i1j2 * d_hi_j1i2;
            if i2 != j2 {
                gg += delta * delta * d_hi_i1i2 * d_hi_j1j2;
                ee += d_hi_i1i2 * d_hi_j1j2;
                ge += delta * d_hi_i1i2 * d_hi_j1j2;
            }
        } else {
            gg += delta * delta * (d_hi_i1j2 * d_hi_j1i2 + d_hi_j1j2 * d_hi_i1i2);
            ee += d_hi_i1j2 * d_hi_j1i2 + d_hi_j1j2 * d_hi_i1i2;
            ge += delta * (d_hi_i1j2 * d_hi_j1i2 + d_hi_j1j2 * d_hi_i1i2);
            if i2 != j2 {
                gg += delta * delta * (d_hi_i1i2 * d_hi_j1j2 + d_hi_j1i2 * d_hi_i1j2);
                ee += d_hi_i1i2 * d_hi_j1j2 + d_hi_j1i2 * d_hi_i1j2;
                ge += delta * (d_hi_i1i2 * d_hi_j1j2 + d_hi_j1i2 * d_hi_i1j2);
            }
        }
    }
    (gg, ee, ge)
}

/// `Calc_tracePD`.
fn calc_trace_pd(eval: &[f64], qi: &Mat, hi: &Mat, xhidhix_all_g: &Mat, xhidhix_all_e: &Mat, i: usize, j: usize) -> (f64, f64) {
    let (dc_size, d_size) = (qi.size1, hi.size1);
    let v = get_index(i, j, d_size);
    let (mut g, mut e) = calc_trace_hid(eval, hi, i, j);
    for k in 0..dc_size {
        let d = dot_row_col(qi, k, 0, dc_size, xhidhix_all_g, v * dc_size + k);
        g -= d;
        let d = dot_row_col(qi, k, 0, dc_size, xhidhix_all_e, v * dc_size + k);
        e -= d;
    }
    (g, e)
}

/// `Calc_tracePDPD`: (gg, ee, ge).
fn calc_trace_pdpd(eval: &[f64], qi: &Mat, hi: &Mat, qixhidhix_all_g: &Mat, qixhidhix_all_e: &Mat,
                   xhidhidhix_all_gg: &Mat, xhidhidhix_all_ee: &Mat, xhidhidhix_all_ge: &Mat,
                   i1: usize, j1: usize, i2: usize, j2: usize) -> (f64, f64, f64) {
    let (dc_size, d_size) = (qi.size1, hi.size1);
    let v_size = d_size * (d_size + 1) / 2;
    let (v1, v2) = (get_index(i1, j1, d_size), get_index(i2, j2, d_size));
    let (mut gg, mut ee, mut ge) = calc_trace_hidhid(eval, hi, i1, j1, i2, j2);
    for i in 0..dc_size {
        let col = (v1 * v_size + v2) * dc_size + i;
        let d = dot_row_col(qi, i, 0, dc_size, xhidhidhix_all_gg, col);
        gg -= d * 2.0;
        let d = dot_row_col(qi, i, 0, dc_size, xhidhidhix_all_ee, col);
        ee -= d * 2.0;
        let d = dot_row_col(qi, i, 0, dc_size, xhidhidhix_all_ge, col);
        ge -= d * 2.0;
    }
    for i in 0..dc_size {
        let d = dot_row_col(qixhidhix_all_g, i, v1 * dc_size, dc_size, qixhidhix_all_g, v2 * dc_size + i);
        gg += d;
        let d = dot_row_col(qixhidhix_all_e, i, v1 * dc_size, dc_size, qixhidhix_all_e, v2 * dc_size + i);
        ee += d;
        let d = dot_row_col(qixhidhix_all_g, i, v1 * dc_size, dc_size, qixhidhix_all_e, v2 * dc_size + i);
        ge += d;
    }
    (gg, ee, ge)
}

/// `Calc_xHiDHiy_all`.
fn calc_xhidhiy_all(eval: &[f64], xhi: &Mat, hiy: &Mat, all_g: &mut Mat, all_e: &mut Mat) {
    mat_zero(all_g);
    mat_zero(all_e);
    let d_size = hiy.size1;
    let tda = all_g.size2;
    for i in 0..d_size {
        for j in i..d_size {
            let v = get_index(i, j, d_size);
            calc_xhidhiy(eval, xhi, hiy, i, j, &mut all_g.data[v..], &mut all_e.data[v..], tda);
        }
    }
}

/// `Calc_xHiDHix_all`.
fn calc_xhidhix_all(eval: &[f64], xhi: &Mat, all_g: &mut Mat, all_e: &mut Mat) {
    mat_zero(all_g);
    mat_zero(all_e);
    let (d_size, dc_size) = (xhi.size2 / eval.len(), xhi.size1);
    let mut g = Mat::zeros(dc_size, dc_size);
    let mut e = Mat::zeros(dc_size, dc_size);
    for i in 0..d_size {
        for j in i..d_size {
            let v = get_index(i, j, d_size);
            calc_xhidhix(eval, xhi, i, j, &mut g, &mut e);
            set_sub(all_g, 0, v * dc_size, &g);
            set_sub(all_e, 0, v * dc_size, &e);
        }
    }
}

/// `Calc_xHiDHiDHiy_all`.
fn calc_xhidhidhiy_all(v_size: usize, eval: &[f64], hi: &Mat, xhi: &Mat, hiy: &Mat, all_gg: &mut Mat, all_ee: &mut Mat, all_ge: &mut Mat) {
    mat_zero(all_gg);
    mat_zero(all_ee);
    mat_zero(all_ge);
    let d_size = hiy.size1;
    let tda = all_gg.size2;
    for i1 in 0..d_size {
        for j1 in i1..d_size {
            let v1 = get_index(i1, j1, d_size);
            for i2 in 0..d_size {
                for j2 in i2..d_size {
                    let v2 = get_index(i2, j2, d_size);
                    let c = v1 * v_size + v2;
                    calc_xhidhidhiy(eval, hi, xhi, hiy, i1, j1, i2, j2, &mut all_gg.data[c..], &mut all_ee.data[c..], &mut all_ge.data[c..], tda);
                }
            }
        }
    }
}

/// `Calc_xHiDHiDHix_all`.
fn calc_xhidhidhix_all(v_size: usize, eval: &[f64], hi: &Mat, xhi: &Mat, all_gg: &mut Mat, all_ee: &mut Mat, all_ge: &mut Mat) {
    mat_zero(all_gg);
    mat_zero(all_ee);
    mat_zero(all_ge);
    let (d_size, dc_size) = (xhi.size2 / eval.len(), xhi.size1);
    let mut gg = Mat::zeros(dc_size, dc_size);
    let mut ee = Mat::zeros(dc_size, dc_size);
    let mut ge = Mat::zeros(dc_size, dc_size);
    for i1 in 0..d_size {
        for j1 in i1..d_size {
            let v1 = get_index(i1, j1, d_size);
            for i2 in 0..d_size {
                for j2 in i2..d_size {
                    let v2 = get_index(i2, j2, d_size);
                    if v2 < v1 { continue; }
                    calc_xhidhidhix(eval, hi, xhi, i1, j1, i2, j2, &mut gg, &mut ee, &mut ge);
                    set_sub(all_gg, 0, (v1 * v_size + v2) * dc_size, &gg);
                    set_sub(all_ee, 0, (v1 * v_size + v2) * dc_size, &ee);
                    set_sub(all_ge, 0, (v1 * v_size + v2) * dc_size, &ge);
                    if v2 != v1 {
                        set_sub(all_gg, 0, (v2 * v_size + v1) * dc_size, &gg);
                        set_sub(all_ee, 0, (v2 * v_size + v1) * dc_size, &ee);
                        set_sub(all_ge, 0, (v2 * v_size + v1) * dc_size, &ge);
                    }
                }
            }
        }
    }
}

/// `gsl_blas_dgemv` (no transpose, alpha 1, beta 0) of the block of `dc_size` columns of
/// `a` at column `j0` (a view with the step of `a`) into column `col` of `out`.
fn gemv_block_to_col(a: &Mat, j0: usize, n: usize, x: &[f64], incx: usize, out: &mut Mat, col: usize) {
    let tda_out = out.size2;
    blas::dgemv(b'N', a.size1, n, 1.0, &a.data[j0..], a.size2, x, incx, 0.0, &mut out.data[col..], tda_out);
}

/// `Calc_xHiDHixQixHiy_all`.
fn calc_xhidhixqixhiy_all(xhidhix_all_g: &Mat, xhidhix_all_e: &Mat, qixhiy: &[f64], out_g: &mut Mat, out_e: &mut Mat) {
    let dc_size = xhidhix_all_g.size1;
    let v_size = xhidhix_all_g.size2 / dc_size;
    for i in 0..v_size {
        gemv_block_to_col(xhidhix_all_g, i * dc_size, dc_size, qixhiy, 1, out_g, i);
        gemv_block_to_col(xhidhix_all_e, i * dc_size, dc_size, qixhiy, 1, out_e, i);
    }
}

/// `Calc_QiVec_all`.
fn calc_qivec_all(qi: &Mat, vec_all_g: &Mat, vec_all_e: &Mat, qivec_all_g: &mut Mat, qivec_all_e: &mut Mat) {
    for i in 0..vec_all_g.size2 {
        gemv_block_to_col(qi, 0, qi.size2, &vec_all_g.data[i..], vec_all_g.size2, qivec_all_g, i);
        gemv_block_to_col(qi, 0, qi.size2, &vec_all_e.data[i..], vec_all_e.size2, qivec_all_e, i);
    }
}

/// `Calc_QiMat_all`.
fn calc_qimat_all(qi: &Mat, mat_all_g: &Mat, mat_all_e: &Mat, qimat_all_g: &mut Mat, qimat_all_e: &mut Mat) {
    let dc_size = qi.size1;
    let v_size = mat_all_g.size2 / mat_all_g.size1;
    for i in 0..v_size {
        let (ta, tc) = (mat_all_g.size2, qimat_all_g.size2);
        blas::dgemm(b'N', b'N', dc_size, dc_size, dc_size, 1.0, &qi.data, dc_size, &mat_all_g.data[i * dc_size..], ta, 0.0, &mut qimat_all_g.data[i * dc_size..], tc);
        blas::dgemm(b'N', b'N', dc_size, dc_size, dc_size, 1.0, &qi.data, dc_size, &mat_all_e.data[i * dc_size..], ta, 0.0, &mut qimat_all_e.data[i * dc_size..], tc);
    }
}

/// `Calc_yPDPy`.
fn calc_ypdpy(eval: &[f64], hiy: &Mat, qixhiy: &[f64], xhidhiy_all_g: &Mat, xhidhiy_all_e: &Mat,
              xhidhixqixhiy_all_g: &Mat, xhidhixqixhiy_all_e: &Mat, i: usize, j: usize) -> (f64, f64) {
    let d_size = hiy.size1;
    let v = get_index(i, j, d_size);
    let (mut g, mut e) = calc_yhidhiy(eval, hiy, i, j);
    let d = dot_vec_col(qixhiy, xhidhiy_all_g, v);
    g -= d * 2.0;
    let d = dot_vec_col(qixhiy, xhidhiy_all_e, v);
    e -= d * 2.0;
    let d = dot_vec_col(qixhiy, xhidhixqixhiy_all_g, v);
    g += d;
    let d = dot_vec_col(qixhiy, xhidhixqixhiy_all_e, v);
    e += d;
    (g, e)
}

/// `gsl_blas_ddot` of column `ca` of `a` with column `cb` of `b`.
#[inline]
fn dot_col_col(a: &Mat, ca: usize, b: &Mat, cb: usize) -> f64 {
    blas::ddot(a.size1, &a.data[ca..], a.size2, &b.data[cb..], b.size2)
}

/// `Calc_yPDPDPy`: (gg, ee, ge).
fn calc_ypdpdpy(eval: &[f64], hi: &Mat, xhi: &Mat, hiy: &Mat, qixhiy: &[f64],
                xhidhiy_all_g: &Mat, xhidhiy_all_e: &Mat, qixhidhiy_all_g: &Mat, qixhidhiy_all_e: &Mat,
                xhidhixqixhiy_all_g: &Mat, xhidhixqixhiy_all_e: &Mat, qixhidhixqixhiy_all_g: &Mat, qixhidhixqixhiy_all_e: &Mat,
                xhidhidhiy_all_gg: &Mat, xhidhidhiy_all_ee: &Mat, xhidhidhiy_all_ge: &Mat,
                xhidhidhix_all_gg: &Mat, xhidhidhix_all_ee: &Mat, xhidhidhix_all_ge: &Mat,
                i1: usize, j1: usize, i2: usize, j2: usize) -> (f64, f64, f64) {
    let (d_size, dc_size) = (hi.size1, xhi.size1);
    let (v1, v2) = (get_index(i1, j1, d_size), get_index(i2, j2, d_size));
    let v_size = d_size * (d_size + 1) / 2;
    let mut tmp = vec![0.0; dc_size];

    let (mut gg, mut ee, mut ge) = calc_yhidhidhiy(eval, hi, hiy, i1, j1, i2, j2);

    let (c12, c21) = (v1 * v_size + v2, v2 * v_size + v1);
    gg -= dot_vec_col(qixhiy, xhidhidhiy_all_gg, c12);
    ee -= dot_vec_col(qixhiy, xhidhidhiy_all_ee, c12);
    ge -= dot_vec_col(qixhiy, xhidhidhiy_all_ge, c12);
    gg -= dot_vec_col(qixhiy, xhidhidhiy_all_gg, c21);
    ee -= dot_vec_col(qixhiy, xhidhidhiy_all_ee, c21);
    ge -= dot_vec_col(qixhiy, xhidhidhiy_all_ge, c21);

    gg -= dot_col_col(xhidhiy_all_g, v1, qixhidhiy_all_g, v2);
    ee -= dot_col_col(xhidhiy_all_e, v1, qixhidhiy_all_e, v2);
    ge -= dot_col_col(xhidhiy_all_g, v1, qixhidhiy_all_e, v2);

    gg += dot_col_col(xhidhixqixhiy_all_g, v1, qixhidhiy_all_g, v2);
    gg += dot_col_col(xhidhixqixhiy_all_g, v2, qixhidhiy_all_g, v1);
    ee += dot_col_col(xhidhixqixhiy_all_e, v1, qixhidhiy_all_e, v2);
    ee += dot_col_col(xhidhixqixhiy_all_e, v2, qixhidhiy_all_e, v1);
    ge += dot_col_col(xhidhixqixhiy_all_g, v1, qixhidhiy_all_e, v2);
    ge += dot_col_col(xhidhixqixhiy_all_e, v2, qixhidhiy_all_g, v1);

    let tda = xhidhidhix_all_gg.size2;
    blas::dgemv(b'N', dc_size, dc_size, 1.0, &xhidhidhix_all_gg.data[c12 * dc_size..], tda, qixhiy, 1, 0.0, &mut tmp, 1);
    gg += dot(&tmp, qixhiy);
    blas::dgemv(b'N', dc_size, dc_size, 1.0, &xhidhidhix_all_ee.data[c12 * dc_size..], tda, qixhiy, 1, 0.0, &mut tmp, 1);
    ee += dot(&tmp, qixhiy);
    blas::dgemv(b'N', dc_size, dc_size, 1.0, &xhidhidhix_all_ge.data[c12 * dc_size..], tda, qixhiy, 1, 0.0, &mut tmp, 1);
    ge += dot(&tmp, qixhiy);

    gg -= dot_col_col(qixhidhixqixhiy_all_g, v1, xhidhixqixhiy_all_g, v2);
    ee -= dot_col_col(qixhidhixqixhiy_all_e, v1, xhidhixqixhiy_all_e, v2);
    ge -= dot_col_col(qixhidhixqixhiy_all_g, v1, xhidhixqixhiy_all_e, v2);
    (gg, ee, ge)
}

/// The trace of a square matrix, added from the first element of the diagonal on.
fn trace_add(m: &Mat, start: f64, scale: f64) -> f64 {
    let mut t = start;
    for k in 0..m.size1 { t += scale * m.get(k, k); }
    t
}
/// 0 minus each element of the diagonal in turn.
fn trace_neg(m: &Mat) -> f64 {
    let mut t = 0.0;
    for k in 0..m.size1 { t -= m.get(k, k); }
    t
}

/// `CalcCRT`: (crt_a, crt_b, crt_c).
fn calc_crt(hessian_inv: &Mat, qi: &Mat, qixhidhix_all_g: &Mat, qixhidhix_all_e: &Mat,
            xhidhidhix_all_gg: &Mat, xhidhidhix_all_ee: &Mat, xhidhidhix_all_ge: &Mat, d_size: usize) -> (f64, f64, f64) {
    let (dc_size, v_size) = (qi.size1, hessian_inv.size1 / 2);
    let c_size = dc_size / d_size;
    let (mut big_b, mut big_c, mut big_d) = (0.0f64, 0.0f64, 0.0f64);
    let o = (c_size - 1) * d_size;

    let dcdc = || Mat::zeros(dc_size, dc_size);
    let dd = || Mat::zeros(d_size, d_size);
    let (mut qimqi_g1, mut qimqi_e1, mut qimqi_g2, mut qimqi_e2) = (dcdc(), dcdc(), dcdc(), dcdc());
    let (mut qs_g1, mut qs_e1, mut qs_g2, mut qs_e2) = (dd(), dd(), dd(), dd());
    let (mut qimqimqi_gg, mut qimqimqi_ge, mut qimqimqi_ee) = (dcdc(), dcdc(), dcdc());
    let (mut qimmqi_gg, mut qimmqi_ge, mut qimmqi_ee) = (dcdc(), dcdc(), dcdc());
    let mut qi_si = dd();
    let mut m_dd = dd();
    let mut m_dcdc = dcdc();

    let mut qi_sub = sub(qi, o, o, d_size, d_size);
    let mut pmt = vec![0usize; d_size];
    lu_decomp(&mut qi_sub, &mut pmt);
    lu_invert(&qi_sub, &pmt, &mut qi_si);

    let tq = qixhidhix_all_g.size2;
    let tm = xhidhidhix_all_gg.size2;
    // A block of dc_size columns of a wide matrix times a dc_size square matrix, or the
    // square matrix times the block.
    let blk_a = |a: &Mat, j0: usize, tda: usize, b: &Mat, beta: f64, c: &mut Mat| {
        blas::dgemm(b'N', b'N', dc_size, dc_size, dc_size, 1.0, &a.data[j0..], tda, &b.data, dc_size, beta, &mut c.data, dc_size);
    };
    let blk_b = |a: &Mat, b: &Mat, j0: usize, tda: usize, c: &mut Mat| {
        blas::dgemm(b'N', b'N', dc_size, dc_size, dc_size, 1.0, &a.data, dc_size, &b.data[j0..], tda, 0.0, &mut c.data, dc_size);
    };

    for v1 in 0..v_size {
        blk_a(qixhidhix_all_g, v1 * dc_size, tq, qi, 0.0, &mut qimqi_g1);
        blk_a(qixhidhix_all_e, v1 * dc_size, tq, qi, 0.0, &mut qimqi_e1);

        gemm(b'N', b'N', 1.0, &sub(&qimqi_g1, o, o, d_size, d_size), &qi_si, 0.0, &mut qs_g1);
        let tr_cg1 = trace_neg(&qs_g1);
        gemm(b'N', b'N', 1.0, &sub(&qimqi_e1, o, o, d_size, d_size), &qi_si, 0.0, &mut qs_e1);
        let tr_ce1 = trace_neg(&qs_e1);

        for v2 in v1..v_size {
            blk_a(qixhidhix_all_g, v2 * dc_size, tq, qi, 0.0, &mut qimqi_g2);
            blk_a(qixhidhix_all_e, v2 * dc_size, tq, qi, 0.0, &mut qimqi_e2);

            gemm(b'N', b'N', 1.0, &sub(&qimqi_g2, o, o, d_size, d_size), &qi_si, 0.0, &mut qs_g2);
            let tr_cg2 = trace_neg(&qs_g2);
            gemm(b'N', b'N', 1.0, &sub(&qimqi_e2, o, o, d_size, d_size), &qi_si, 0.0, &mut qs_e2);
            let tr_ce2 = trace_neg(&qs_e2);

            gemm(b'N', b'N', 1.0, &qs_g1, &qs_g2, 0.0, &mut m_dd);
            let tr_cc_gg = trace_add(&m_dd, 0.0, 1.0);
            gemm(b'N', b'N', 1.0, &qs_g1, &qs_e2, 0.0, &mut m_dd);
            gemm(b'N', b'N', 1.0, &qs_e1, &qs_g2, 1.0, &mut m_dd);
            let tr_cc_ge = trace_add(&m_dd, 0.0, 1.0);
            gemm(b'N', b'N', 1.0, &qs_e1, &qs_e2, 0.0, &mut m_dd);
            let tr_cc_ee = trace_add(&m_dd, 0.0, 1.0);

            blk_a(qixhidhix_all_g, v1 * dc_size, tq, &qimqi_g2, 0.0, &mut qimqimqi_gg);
            blk_a(qixhidhix_all_g, v1 * dc_size, tq, &qimqi_e2, 0.0, &mut qimqimqi_ge);
            blk_a(qixhidhix_all_e, v1 * dc_size, tq, &qimqi_g2, 1.0, &mut qimqimqi_ge);
            blk_a(qixhidhix_all_e, v1 * dc_size, tq, &qimqi_e2, 0.0, &mut qimqimqi_ee);

            gemm(b'N', b'N', 1.0, &sub(&qimqimqi_gg, o, o, d_size, d_size), &qi_si, 0.0, &mut m_dd);
            let mut tr_b_gg = trace_neg(&m_dd);
            gemm(b'N', b'N', 1.0, &sub(&qimqimqi_ge, o, o, d_size, d_size), &qi_si, 0.0, &mut m_dd);
            let mut tr_b_ge = trace_neg(&m_dd);
            gemm(b'N', b'N', 1.0, &sub(&qimqimqi_ee, o, o, d_size, d_size), &qi_si, 0.0, &mut m_dd);
            let mut tr_b_ee = trace_neg(&m_dd);

            let c12 = (v1 * v_size + v2) * dc_size;
            blk_b(qi, xhidhidhix_all_gg, c12, tm, &mut m_dcdc);
            gemm(b'N', b'N', 1.0, &m_dcdc, qi, 0.0, &mut qimmqi_gg);
            blk_b(qi, xhidhidhix_all_ge, c12, tm, &mut m_dcdc);
            gemm(b'N', b'N', 1.0, &m_dcdc, qi, 0.0, &mut qimmqi_ge);
            blk_b(qi, xhidhidhix_all_ee, c12, tm, &mut m_dcdc);
            gemm(b'N', b'N', 1.0, &m_dcdc, qi, 0.0, &mut qimmqi_ee);

            gemm(b'N', b'N', 1.0, &sub(&qimmqi_gg, o, o, d_size, d_size), &qi_si, 0.0, &mut m_dd);
            tr_b_gg = trace_add(&m_dd, tr_b_gg, 1.0);
            gemm(b'N', b'N', 1.0, &sub(&qimmqi_ge, o, o, d_size, d_size), &qi_si, 0.0, &mut m_dd);
            for k in 0..d_size { tr_b_ge += 2.0 * m_dd.get(k, k); }
            gemm(b'N', b'N', 1.0, &sub(&qimmqi_ee, o, o, d_size, d_size), &qi_si, 0.0, &mut m_dd);
            tr_b_ee = trace_add(&m_dd, tr_b_ee, 1.0);

            let tr_d_gg = 2.0 * tr_b_gg;
            let tr_d_ge = 2.0 * tr_b_ge;
            let tr_d_ee = 2.0 * tr_b_ee;

            let h_gg = -1.0 * hessian_inv.get(v1, v2);
            let h_ge = -1.0 * hessian_inv.get(v1, v2 + v_size);
            let h_ee = -1.0 * hessian_inv.get(v1 + v_size, v2 + v_size);

            big_b += h_gg * tr_b_gg + h_ge * tr_b_ge + h_ee * tr_b_ee;
            big_c += h_gg * (tr_cc_gg + 0.5 * tr_cg1 * tr_cg2)
                + h_ge * (tr_cc_ge + 0.5 * tr_cg1 * tr_ce2 + 0.5 * tr_ce1 * tr_cg2)
                + h_ee * (tr_cc_ee + 0.5 * tr_ce1 * tr_ce2);
            big_d += h_gg * (tr_cc_gg + 0.5 * tr_d_gg) + h_ge * (tr_cc_ge + 0.5 * tr_d_ge) + h_ee * (tr_cc_ee + 0.5 * tr_d_ee);

            if v1 != v2 {
                big_b += h_gg * tr_b_gg + h_ge * tr_b_ge + h_ee * tr_b_ee;
                big_c += h_gg * (tr_cc_gg + 0.5 * tr_cg1 * tr_cg2)
                    + h_ge * (tr_cc_ge + 0.5 * tr_cg1 * tr_ce2 + 0.5 * tr_ce1 * tr_cg2)
                    + h_ee * (tr_cc_ee + 0.5 * tr_ce1 * tr_ce2);
                big_d += h_gg * (tr_cc_gg + 0.5 * tr_d_gg) + h_ge * (tr_cc_ge + 0.5 * tr_d_ge) + h_ee * (tr_cc_ee + 0.5 * tr_d_ee);
            }
        }
    }
    (2.0 * big_d - big_c, 2.0 * big_b, big_c)
}

/// `CalcDev`.
fn calc_dev(func_name: u8, eval: &[f64], qi: &Mat, hi: &Mat, xhi: &Mat, hiy: &Mat, qixhiy: &[f64],
            gradient: &mut [f64], hessian_inv: &mut Mat, crt_a: &mut f64, crt_b: &mut f64, crt_c: &mut f64) {
    let (dc_size, d_size) = (qi.size1, hi.size1);
    let c_size = dc_size / d_size;
    let v_size = d_size * (d_size + 1) / 2;
    let restricted = func_name == b'R' || func_name == b'r';

    let mut hessian = Mat::zeros(v_size * 2, v_size * 2);
    let mut xhidhiy_all_g = Mat::zeros(dc_size, v_size);
    let mut xhidhiy_all_e = Mat::zeros(dc_size, v_size);
    let mut xhidhix_all_g = Mat::zeros(dc_size, v_size * dc_size);
    let mut xhidhix_all_e = Mat::zeros(dc_size, v_size * dc_size);
    let mut xhidhixqixhiy_all_g = Mat::zeros(dc_size, v_size);
    let mut xhidhixqixhiy_all_e = Mat::zeros(dc_size, v_size);
    let mut qixhidhiy_all_g = Mat::zeros(dc_size, v_size);
    let mut qixhidhiy_all_e = Mat::zeros(dc_size, v_size);
    let mut qixhidhix_all_g = Mat::zeros(dc_size, v_size * dc_size);
    let mut qixhidhix_all_e = Mat::zeros(dc_size, v_size * dc_size);
    let mut qixhidhixqixhiy_all_g = Mat::zeros(dc_size, v_size);
    let mut qixhidhixqixhiy_all_e = Mat::zeros(dc_size, v_size);
    let mut xhidhidhiy_all_gg = Mat::zeros(dc_size, v_size * v_size);
    let mut xhidhidhiy_all_ee = Mat::zeros(dc_size, v_size * v_size);
    let mut xhidhidhiy_all_ge = Mat::zeros(dc_size, v_size * v_size);
    let mut xhidhidhix_all_gg = Mat::zeros(dc_size, v_size * v_size * dc_size);
    let mut xhidhidhix_all_ee = Mat::zeros(dc_size, v_size * v_size * dc_size);
    let mut xhidhidhix_all_ge = Mat::zeros(dc_size, v_size * v_size * dc_size);

    calc_xhidhiy_all(eval, xhi, hiy, &mut xhidhiy_all_g, &mut xhidhiy_all_e);
    calc_xhidhix_all(eval, xhi, &mut xhidhix_all_g, &mut xhidhix_all_e);
    calc_xhidhixqixhiy_all(&xhidhix_all_g, &xhidhix_all_e, qixhiy, &mut xhidhixqixhiy_all_g, &mut xhidhixqixhiy_all_e);
    calc_xhidhidhiy_all(v_size, eval, hi, xhi, hiy, &mut xhidhidhiy_all_gg, &mut xhidhidhiy_all_ee, &mut xhidhidhiy_all_ge);
    calc_xhidhidhix_all(v_size, eval, hi, xhi, &mut xhidhidhix_all_gg, &mut xhidhidhix_all_ee, &mut xhidhidhix_all_ge);

    calc_qivec_all(qi, &xhidhiy_all_g, &xhidhiy_all_e, &mut qixhidhiy_all_g, &mut qixhidhiy_all_e);
    calc_qivec_all(qi, &xhidhixqixhiy_all_g, &xhidhixqixhiy_all_e, &mut qixhidhixqixhiy_all_g, &mut qixhidhixqixhiy_all_e);
    calc_qimat_all(qi, &xhidhix_all_g, &xhidhix_all_e, &mut qixhidhix_all_g, &mut qixhidhix_all_e);

    for i1 in 0..d_size {
        for j1 in i1..d_size {
            let v1 = get_index(i1, j1, d_size);
            let (ypdpy_g, ypdpy_e) = calc_ypdpy(eval, hiy, qixhiy, &xhidhiy_all_g, &xhidhiy_all_e, &xhidhixqixhiy_all_g, &xhidhixqixhiy_all_e, i1, j1);
            let (dev1_g, dev1_e);
            if restricted {
                let (tpd_g, tpd_e) = calc_trace_pd(eval, qi, hi, &xhidhix_all_g, &xhidhix_all_e, i1, j1);
                dev1_g = -0.5 * tpd_g + 0.5 * ypdpy_g;
                dev1_e = -0.5 * tpd_e + 0.5 * ypdpy_e;
            } else {
                let (thid_g, thid_e) = calc_trace_hid(eval, hi, i1, j1);
                dev1_g = -0.5 * thid_g + 0.5 * ypdpy_g;
                dev1_e = -0.5 * thid_e + 0.5 * ypdpy_e;
            }
            gradient[v1] = dev1_g;
            gradient[v1 + v_size] = dev1_e;

            for i2 in 0..d_size {
                for j2 in i2..d_size {
                    let v2 = get_index(i2, j2, d_size);
                    if v2 < v1 { continue; }
                    let (y_gg, y_ee, y_ge) = calc_ypdpdpy(eval, hi, xhi, hiy, qixhiy, &xhidhiy_all_g, &xhidhiy_all_e,
                        &qixhidhiy_all_g, &qixhidhiy_all_e, &xhidhixqixhiy_all_g, &xhidhixqixhiy_all_e,
                        &qixhidhixqixhiy_all_g, &qixhidhixqixhiy_all_e, &xhidhidhiy_all_gg, &xhidhidhiy_all_ee, &xhidhidhiy_all_ge,
                        &xhidhidhix_all_gg, &xhidhidhix_all_ee, &xhidhidhix_all_ge, i1, j1, i2, j2);
                    let (t_gg, t_ee, t_ge) = if restricted {
                        calc_trace_pdpd(eval, qi, hi, &qixhidhix_all_g, &qixhidhix_all_e, &xhidhidhix_all_gg, &xhidhidhix_all_ee, &xhidhidhix_all_ge, i1, j1, i2, j2)
                    } else {
                        calc_trace_hidhid(eval, hi, i1, j1, i2, j2)
                    };
                    let dev2_gg = 0.5 * t_gg - y_gg;
                    let dev2_ee = 0.5 * t_ee - y_ee;
                    let dev2_ge = 0.5 * t_ge - y_ge;

                    hessian.set(v1, v2, dev2_gg);
                    hessian.set(v1 + v_size, v2 + v_size, dev2_ee);
                    hessian.set(v1, v2 + v_size, dev2_ge);
                    hessian.set(v2 + v_size, v1, dev2_ge);
                    if v1 != v2 {
                        hessian.set(v2, v1, dev2_gg);
                        hessian.set(v2 + v_size, v1 + v_size, dev2_ee);
                        hessian.set(v2, v1 + v_size, dev2_ge);
                        hessian.set(v1 + v_size, v2, dev2_ge);
                    }
                }
            }
        }
    }

    let mut pmt = vec![0usize; v_size * 2];
    lu_decomp(&mut hessian, &mut pmt);
    lu_invert(&hessian, &pmt, hessian_inv);

    if c_size > 1 {
        let (a, b, c) = calc_crt(hessian_inv, qi, &qixhidhix_all_g, &qixhidhix_all_e, &xhidhidhix_all_gg, &xhidhidhix_all_ee, &xhidhidhix_all_ge, d_size);
        *crt_a = a;
        *crt_b = b;
        *crt_c = c;
    } else {
        *crt_a = 0.0;
        *crt_b = 0.0;
        *crt_c = 0.0;
    }
}

/// `UpdateVgVe`.
fn update_vg_ve(hessian_inv: &Mat, gradient: &[f64], step_scale: f64, v_g: &mut Mat, v_e: &mut Mat) {
    let (v_size, d_size) = (gradient.len() / 2, v_g.size1);
    let mut vec_v = vec![0.0; v_size * 2];
    for i in 0..d_size {
        for j in i..d_size {
            let v = get_index(i, j, d_size);
            vec_v[v] = v_g.get(i, j);
            vec_v[v + v_size] = v_e.get(i, j);
        }
    }
    gemv(b'N', -1.0 * step_scale, hessian_inv, gradient, 1.0, &mut vec_v);
    for i in 0..d_size {
        for j in i..d_size {
            let v = get_index(i, j, d_size);
            let d = vec_v[v];
            v_g.set(i, j, d);
            v_g.set(j, i, d);
            let d = vec_v[v + v_size];
            v_e.set(i, j, d);
            v_e.set(j, i, d);
        }
    }
}

/// `MphNR`. The original leaves `Qi`, `xHiy`, `QixHiy`, the gradient and the two log
/// determinants uninitialised; they are read before they are written only when the first
/// `V_g` or `V_e` is not positive definite, and are zero here.
fn mph_nr(func_name: u8, max_iter: usize, max_prec: f64, eval: &[f64], x: &Mat, y: &Mat,
          hi_all: &mut Mat, xhi_all: &mut Mat, hiy_all: &mut Mat, v_g: &mut Mat, v_e: &mut Mat, hessian_inv: &mut Mat,
          crt_a: &mut f64, crt_b: &mut f64, crt_c: &mut f64) -> f64 {
    let (n_size, c_size, d_size) = (eval.len(), x.size1, y.size1);
    let dc_size = d_size * c_size;
    let v_size = d_size * (d_size + 1) / 2;
    let restricted = func_name == b'R' || func_name == b'r';

    // Without a step (`-nri 0`) the original scales and, for the null model, prints the
    // inverse of a Hessian it has allocated and never written. In the test of a SNP
    // (`-nri` below 10) that matrix is the null model's and is not read again.
    if max_iter == 0 && !IN_SNP_TESTS.load(std::sync::atomic::Ordering::Relaxed) {
        crate::debug::unwritten("the multivariate null model without a Newton-Raphson step (-nri 0): the standard errors of V_g and V_e");
    }

    let (mut logdet_h, mut logdet_q) = (0.0f64, 0.0f64);
    let (mut logl_old, mut logl_new) = (0.0f64, 0.0f64);

    let mut vg_save = Mat::zeros(d_size, d_size);
    let mut ve_save = Mat::zeros(d_size, d_size);
    let mut v_temp = Mat::zeros(d_size, d_size);
    let mut u_temp = Mat::zeros(d_size, d_size);
    let mut d_temp = vec![0.0; d_size];
    let mut xhiy = vec![0.0; dc_size];
    let mut qixhiy = vec![0.0; dc_size];
    let mut qi = Mat::zeros(dc_size, dc_size);
    let mut xxt = Mat::zeros(c_size, c_size);
    let mut gradient = vec![0.0; v_size * 2];

    blas::dsyrk(b'U', b'N', c_size, n_size, 1.0, &x.data, x.size2, 0.0, &mut xxt.data, c_size);
    sym_from_upper(&mut xxt);
    let mut pmt = vec![0usize; c_size];
    lu_decomp(&mut xxt, &mut pmt);

    let logl_const = if restricted {
        -0.5 * (n_size - c_size) as f64 * d_size as f64 * safe_log(2.0 * M_PI) + 0.5 * d_size as f64 * lu_lndet(&xxt)
    } else {
        -0.5 * n_size as f64 * d_size as f64 * safe_log(2.0 * M_PI)
    };

    for t in 0..max_iter {
        vg_save.data.copy_from_slice(&v_g.data);
        ve_save.data.copy_from_slice(&v_e.data);

        let mut step_scale = 1.0;
        let mut step_iter = 0usize;
        let mut flag_pd;
        loop {
            v_g.data.copy_from_slice(&vg_save.data);
            v_e.data.copy_from_slice(&ve_save.data);

            if t != 0 {
                update_vg_ve(hessian_inv, &gradient, step_scale, v_g, v_e);
            }

            flag_pd = 1;
            v_temp.data.copy_from_slice(&v_e.data);
            eigen_decomp(&mut v_temp, &mut u_temp, &mut d_temp);
            for i in 0..d_size { if d_temp[i] <= 0.0 { flag_pd = 0; } }
            v_temp.data.copy_from_slice(&v_g.data);
            eigen_decomp(&mut v_temp, &mut u_temp, &mut d_temp);
            for i in 0..d_size { if d_temp[i] <= 0.0 { flag_pd = 0; } }

            if flag_pd == 1 {
                calc_hiqi(eval, x, v_g, v_e, hi_all, &mut qi, &mut logdet_h, &mut logdet_q);
                calc_hiy_all(y, hi_all, hiy_all);
                calc_xhi_all(x, hi_all, xhi_all);

                calc_xhiy_nr(y, xhi_all, &mut xhiy);
                gemv(b'N', 1.0, &qi, &xhiy, 0.0, &mut qixhiy);

                let mut ypy = dot(&qixhiy, &xhiy);
                ypy = calc_yhiy(y, hiy_all) - ypy;

                if restricted {
                    logl_new = logl_const - 0.5 * logdet_h - 0.5 * logdet_q - 0.5 * ypy;
                } else {
                    logl_new = logl_const - 0.5 * logdet_h - 0.5 * ypy;
                }
            }

            step_scale /= 2.0;
            step_iter += 1;
            if !((flag_pd == 0 || logl_new < logl_old || logl_new - logl_old > 10.0) && step_iter < 10 && t != 0) { break; }
        }

        // With a first V_g or V_e that is not positive definite, CalcDev below reads Hi_all,
        // xHi_all and Hiy_all as an earlier call left them: for a SNP, as the SNP before did.
        // It also reads Qi and QixHiy, which this call allocated and has not written: in the
        // original they hold what the heap held. In the test of a SNP the original went on
        // with numbers that changed with the SNPs tested before; in the fit of the null model
        // it stopped as with zeros in some runs (`-lmm 4` on six people) and went on to a
        // result that changed from run to run in others (`-lmin 0`, `-lmax nan`). There is
        // no result to follow in either place.
        if t == 0 && flag_pd == 0 {
            crate::par::check();
            if IN_SNP_TESTS.load(std::sync::atomic::Ordering::Relaxed) {
                crate::debug::unwritten("the multivariate test of a SNP whose first V_g or V_e is not positive definite (MphNR)");
            }
            crate::debug::unwritten("the multivariate null model with a first V_g or V_e that is not positive definite (MphNR)");
        }

        if t != 0 {
            if logl_new < logl_old || flag_pd == 0 {
                v_g.data.copy_from_slice(&vg_save.data);
                v_e.data.copy_from_slice(&ve_save.data);
                break;
            }
            if logl_new - logl_old < max_prec { break; }
        }

        logl_old = logl_new;

        calc_dev(func_name, eval, &qi, hi_all, xhi_all, hiy_all, &qixhiy, &mut gradient, hessian_inv, crt_a, crt_b, crt_c);
    }

    mat_scale(hessian_inv, -1.0);
    logl_new
}

/// `MphInitial`. `x` is `c_size` rows of `n_size` numbers; `b` is `d_size` by `c_size`.
fn mph_initial(em_iter: usize, em_prec: f64, nr_iter: usize, nr_prec: f64, eval: &[f64], x: &Mat, y: &Mat,
               l_min: f64, l_max: f64, n_region: usize, v_g: &mut Mat, v_e: &mut Mat, b: &mut Mat) {
    mat_zero(v_g);
    mat_zero(v_e);
    mat_zero(b);

    let (n_size, c_size, d_size) = (eval.len(), x.size1, y.size1);
    let xt = mat_transpose(x);

    for i in 0..d_size {
        let y_row = y.row(i);
        let (lambda, _logl) = calc_lambda_r(eval, &xt, y_row, l_min, l_max, n_region);
        let (vg, ve) = calc_lmm_vg_ve_beta(eval, &xt, y_row, lambda);
        v_g.set(i, i, vg);
        v_e.set(i, i, ve);
    }

    if d_size > 4 {
        let m2n = || Mat::zeros(2, n_size);
        let (mut u_hat, mut e_hat, mut omega_u, mut omega_e) = (m2n(), m2n(), m2n(), m2n());
        let (mut ult_vehi_y, mut ult_vehi_bx, mut ult_vehi_u, mut ult_vehi_e) = (m2n(), m2n(), m2n(), m2n());
        let mut hi_all = Mat::zeros(2, 2 * n_size);
        let mut hiy_all = Mat::zeros(2, n_size);
        let mut xhi_all = Mat::zeros(2 * c_size, 2 * n_size);
        let mut hessian = Mat::zeros(6, 6);
        let mut y_sub = Mat::zeros(2, n_size);
        let mut vg_sub = Mat::zeros(2, 2);
        let mut ve_sub = Mat::zeros(2, 2);
        // The original allocates B_sub without setting it; MphEM('R') writes it before it
        // reads it.
        let mut b_sub = Mat::zeros(2, c_size);
        let (mut a, mut bb, mut c) = (0.0, 0.0, 0.0);

        for i in 0..d_size {
            y_sub.row_mut(0).copy_from_slice(y.row(i));
            for j in i + 1..d_size {
                y_sub.row_mut(1).copy_from_slice(y.row(j));

                mat_zero(&mut vg_sub);
                mat_zero(&mut ve_sub);
                vg_sub.set(0, 0, v_g.get(i, i));
                ve_sub.set(0, 0, v_e.get(i, i));
                vg_sub.set(1, 1, v_g.get(j, j));
                ve_sub.set(1, 1, v_e.get(j, j));

                mph_em(b'R', em_iter, em_prec, eval, x, &y_sub, &mut u_hat, &mut e_hat, &mut omega_u, &mut omega_e,
                       &mut ult_vehi_y, &mut ult_vehi_bx, &mut ult_vehi_u, &mut ult_vehi_e, &mut vg_sub, &mut ve_sub, &mut b_sub);
                mph_nr(b'R', nr_iter, nr_prec, eval, x, &y_sub, &mut hi_all, &mut xhi_all, &mut hiy_all, &mut vg_sub, &mut ve_sub,
                       &mut hessian, &mut a, &mut bb, &mut c);

                v_g.set(i, j, vg_sub.get(0, 1));
                v_g.set(j, i, vg_sub.get(0, 1));
                v_e.set(i, j, ve_sub.get(0, 1));
                v_e.set(j, i, ve_sub.get(0, 1));
            }
        }
    }

    let mut ult_vehi_y = Mat::zeros(d_size, n_size);
    let mut d_l = vec![0.0; d_size];
    let mut ult_veh = Mat::zeros(d_size, d_size);
    let mut ult_vehi = Mat::zeros(d_size, d_size);
    let mut qi = Mat::zeros(d_size * c_size, d_size * c_size);
    let mut xhiy = vec![0.0; d_size * c_size];
    let mut beta = vec![0.0; d_size * c_size];

    eigen_proc(v_g, v_e, &mut d_l, &mut ult_veh, &mut ult_vehi);
    calc_qi(eval, &d_l, x, &mut qi);

    gemm(b'N', b'N', 1.0, &ult_vehi, y, 0.0, &mut ult_vehi_y);

    for i in 0..d_size {
        let dl = d_l[i];
        for j in 0..c_size {
            let mut d = 0.0;
            for k in 0..n_size {
                let delta = eval[k];
                let dx = x.get(j, k);
                let dy = ult_vehi_y.get(i, k);
                d += dy * dx / (delta * dl + 1.0);
            }
            xhiy[j * d_size + i] = d;
        }
    }

    gemv(b'N', 1.0, &qi, &xhiy, 0.0, &mut beta);

    let mut col = vec![0.0; d_size];
    for i in 0..c_size {
        gemv(b'T', 1.0, &ult_veh, &beta[i * d_size..(i + 1) * d_size], 0.0, &mut col);
        b.set_col(i, &col);
    }
}

/// `PCRT`.
fn pcrt(mode: usize, d_size: usize, p_value: f64, crt_a: f64, crt_b: f64, crt_c: f64) -> f64 {
    let q = d_size as f64;
    let chisq = cdf::chisq_qinv(p_value, d_size as f64);
    let chisq_crt;
    if mode == 1 {
        let a = crt_c / (2.0 * q * (q + 2.0));
        let b = 1.0 + (crt_a + crt_b) / (2.0 * q);
        chisq_crt = (-1.0 * b + safe_sqrt(b * b + 4.0 * a * chisq)) / (2.0 * a);
    } else if mode == 2 {
        chisq_crt = chisq / (1.0 + crt_a / (2.0 * q));
    } else {
        chisq_crt = chisq;
    }
    cdf::chisq_q(chisq_crt, d_size as f64)
}

// ---------------------------------------------------------------------------------------
// lmm.cpp and param.cpp: what `MphInitial` calls (the null model of one trait, REML)
// ---------------------------------------------------------------------------------------

/// `GetabIndex` (param.cpp).
fn getab_index(a: usize, b: usize, n_cvt: usize) -> usize {
    let cols = n_cvt + 2;
    if !(a <= cols && b <= cols) { enforce_fail("GetabIndex problem", "src/param.cpp", 1402, "GetabIndex"); }
    let (a1, b1) = if b <= a { (b, a) } else { (a, b) };
    (2 * cols - a1 + 2) * (a1 - 1) / 2 + b1 - a1
}

/// `CalcUab(UtW, Uty, Uab)` (lmm.cpp): the columns of the null model.
fn calc_uab(utw: &Mat, uty: &[f64], uab: &mut Mat) {
    let n_cvt = utw.size2;
    let n = uty.len();
    let mut u_a = vec![0.0; n];
    for a in 1..=n_cvt + 2 {
        if a == n_cvt + 1 { continue; }
        if a == n_cvt + 2 { u_a.copy_from_slice(uty); } else { for i in 0..n { u_a[i] = utw.get(i, a - 1); } }
        for b in (1..=a).rev() {
            if b == n_cvt + 1 { continue; }
            let index_ab = getab_index(a, b, n_cvt);
            for i in 0..n {
                let v = if b == n_cvt + 2 { uty[i] } else { utw.get(i, b - 1) };
                uab.set(i, index_ab, v * u_a[i]);
            }
        }
    }
}

/// `CalcPab` with `e_mode == 0`.
fn calc_pab(n_cvt: usize, hi_eval: &[f64], uab: &Mat, pab: &mut Mat) {
    for p in 0..=n_cvt + 1 {
        for a in p + 1..=n_cvt + 2 {
            for b in a..=n_cvt + 2 {
                let index_ab = getab_index(a, b, n_cvt);
                if p == 0 {
                    let p_ab = dot_vec_col(hi_eval, uab, index_ab);
                    pab.set(0, index_ab, p_ab);
                } else {
                    let index_aw = getab_index(a, p, n_cvt);
                    let index_bw = getab_index(b, p, n_cvt);
                    let index_ww = getab_index(p, p, n_cvt);
                    let ps_ab = pab.get(p - 1, index_ab);
                    let ps_aw = pab.get(p - 1, index_aw);
                    let ps_bw = pab.get(p - 1, index_bw);
                    let ps_ww = pab.get(p - 1, index_ww);
                    let p_ab = if ps_ww != 0.0 { ps_ab - ps_aw * ps_bw / ps_ww } else { ps_ab };
                    pab.set(p, index_ab, p_ab);
                }
            }
        }
    }
}

/// `CalcPPab` with `e_mode == 0`.
fn calc_ppab(n_cvt: usize, hihi_eval: &[f64], uab: &Mat, pab: &Mat, ppab: &mut Mat) {
    for p in 0..=n_cvt + 1 {
        for a in p + 1..=n_cvt + 2 {
            for b in a..=n_cvt + 2 {
                let index_ab = getab_index(a, b, n_cvt);
                if p == 0 {
                    let p2_ab = dot_vec_col(hihi_eval, uab, index_ab);
                    ppab.set(0, index_ab, p2_ab);
                } else {
                    let index_aw = getab_index(a, p, n_cvt);
                    let index_bw = getab_index(b, p, n_cvt);
                    let index_ww = getab_index(p, p, n_cvt);
                    let ps2_ab = ppab.get(p - 1, index_ab);
                    let ps_aw = pab.get(p - 1, index_aw);
                    let ps_bw = pab.get(p - 1, index_bw);
                    let ps_ww = pab.get(p - 1, index_ww);
                    let ps2_aw = ppab.get(p - 1, index_aw);
                    let ps2_bw = ppab.get(p - 1, index_bw);
                    let ps2_ww = ppab.get(p - 1, index_ww);
                    let mut p2_ab;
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

/// `CalcPPPab` with `e_mode == 0`.
fn calc_pppab(n_cvt: usize, hihihi_eval: &[f64], uab: &Mat, pab: &Mat, ppab: &Mat, pppab: &mut Mat) {
    for p in 0..=n_cvt + 1 {
        for a in p + 1..=n_cvt + 2 {
            for b in a..=n_cvt + 2 {
                let index_ab = getab_index(a, b, n_cvt);
                if p == 0 {
                    let p3_ab = dot_vec_col(hihihi_eval, uab, index_ab);
                    pppab.set(0, index_ab, p3_ab);
                } else {
                    let index_aw = getab_index(a, p, n_cvt);
                    let index_bw = getab_index(b, p, n_cvt);
                    let index_ww = getab_index(p, p, n_cvt);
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
                    let mut p3_ab;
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

/// `FUNC_PARAM` of the null model (`calc_null == true`, `e_mode == 0`).
struct FuncParam<'a> { ni_test: usize, n_cvt: usize, eval: &'a [f64], uab: &'a Mat }

impl FuncParam<'_> {
    fn n_index(&self) -> usize { (self.n_cvt + 2 + 1) * (self.n_cvt + 2) / 2 }

    /// `Hi_eval = 1 / (l * eval + 1)` as the three functions make it: `gsl_vector_scale`
    /// (OpenBLAS's `dscal`), `gsl_vector_add_constant`, `gsl_vector_div`. Returns
    /// (`Hi_eval`, `v_temp`).
    fn hi_eval(&self, l: f64) -> (Vec<f64>, Vec<f64>) {
        let n = self.eval.len();
        let mut v_temp = self.eval.to_vec();
        v039::dscal(n, l, &mut v_temp, 1);
        let mut hi_eval = vec![1.0; n];
        for v in v_temp.iter_mut() { *v += 1.0; }
        for i in 0..n { hi_eval[i] /= v_temp[i]; }
        (hi_eval, v_temp)
    }

    /// `LogRL_f`.
    fn log_rl_f(&self, l: f64) -> f64 {
        let n_cvt = self.n_cvt;
        let n_index = self.n_index();
        let nc_total = n_cvt;
        let df = self.ni_test as f64 - n_cvt as f64;
        let (mut logdet_h, mut logdet_hiw) = (0.0, 0.0);
        let mut pab = Mat::zeros(n_cvt + 2, n_index);
        let mut iab = Mat::zeros(n_cvt + 2, n_index);
        let (hi_eval, mut v_temp) = self.hi_eval(l);
        for i in 0..self.eval.len() {
            let d = v_temp[i];
            logdet_h += safe_log(d.abs());
        }
        calc_pab(n_cvt, &hi_eval, self.uab, &mut pab);
        for v in v_temp.iter_mut() { *v = 1.0; }
        calc_pab(n_cvt, &v_temp, self.uab, &mut iab);
        for i in 0..nc_total {
            let index_ww = getab_index(i + 1, i + 1, n_cvt);
            let d = pab.get(i, index_ww);
            logdet_hiw += safe_log(d);
            let d = iab.get(i, index_ww);
            logdet_hiw -= safe_log(d);
        }
        let index_ww = getab_index(n_cvt + 2, n_cvt + 2, n_cvt);
        let mut p_yy = pab.get(nc_total, index_ww);
        if p_yy == 0.0 { p_yy = 0.00000001; }
        let c = 0.5 * df * (safe_log(df) - safe_log(2.0 * M_PI) - 1.0);
        c - 0.5 * logdet_h - 0.5 * logdet_hiw - 0.5 * df * safe_log(p_yy)
    }

    /// `LogRL_dev1`.
    fn log_rl_dev1(&self, l: f64) -> f64 {
        let n_cvt = self.n_cvt;
        let n_index = self.n_index();
        let n = self.eval.len();
        let nc_total = n_cvt;
        let df = self.ni_test as f64 - n_cvt as f64;
        let mut pab = Mat::zeros(n_cvt + 2, n_index);
        let mut ppab = Mat::zeros(n_cvt + 2, n_index);
        let (hi_eval, mut v_temp) = self.hi_eval(l);
        let mut hihi_eval = hi_eval.clone();
        for i in 0..n { hihi_eval[i] *= hi_eval[i]; }
        for v in v_temp.iter_mut() { *v = 1.0; }
        let trace_hi = dot(&hi_eval, &v_temp);

        calc_pab(n_cvt, &hi_eval, self.uab, &mut pab);
        calc_ppab(n_cvt, &hihi_eval, self.uab, &pab, &mut ppab);

        let mut trace_p = trace_hi;
        for i in 0..nc_total {
            let index_ww = getab_index(i + 1, i + 1, n_cvt);
            let ps_ww = pab.get(i, index_ww);
            let ps2_ww = ppab.get(i, index_ww);
            trace_p -= ps2_ww / ps_ww;
        }
        let trace_pk = (df - trace_p) / l;
        let index_ww = getab_index(n_cvt + 2, n_cvt + 2, n_cvt);
        let p_yy = pab.get(nc_total, index_ww);
        let pp_yy = ppab.get(nc_total, index_ww);
        let ypkpy = (p_yy - pp_yy) / l;
        -0.5 * trace_pk + 0.5 * df * ypkpy / p_yy
    }

    /// `LogRL_dev12`: (dev1, dev2). `LogRL_dev2` computes its value with the same operations.
    fn log_rl_dev12(&self, l: f64) -> (f64, f64) {
        let n_cvt = self.n_cvt;
        let n_index = self.n_index();
        let n = self.eval.len();
        let nc_total = n_cvt;
        let df = self.ni_test as f64 - n_cvt as f64;
        let mut pab = Mat::zeros(n_cvt + 2, n_index);
        let mut ppab = Mat::zeros(n_cvt + 2, n_index);
        let mut pppab = Mat::zeros(n_cvt + 2, n_index);
        let (hi_eval, mut v_temp) = self.hi_eval(l);
        let mut hihi_eval = hi_eval.clone();
        for i in 0..n { hihi_eval[i] *= hi_eval[i]; }
        let mut hihihi_eval = hihi_eval.clone();
        for i in 0..n { hihihi_eval[i] *= hi_eval[i]; }
        for v in v_temp.iter_mut() { *v = 1.0; }
        let trace_hi = dot(&hi_eval, &v_temp);
        let trace_hihi = dot(&hihi_eval, &v_temp);

        calc_pab(n_cvt, &hi_eval, self.uab, &mut pab);
        calc_ppab(n_cvt, &hihi_eval, self.uab, &pab, &mut ppab);
        calc_pppab(n_cvt, &hihihi_eval, self.uab, &pab, &ppab, &mut pppab);

        let (mut trace_p, mut trace_pp) = (trace_hi, trace_hihi);
        for i in 0..nc_total {
            let index_ww = getab_index(i + 1, i + 1, n_cvt);
            let ps_ww = pab.get(i, index_ww);
            let ps2_ww = ppab.get(i, index_ww);
            let ps3_ww = pppab.get(i, index_ww);
            trace_p -= ps2_ww / ps_ww;
            trace_pp += ps2_ww * ps2_ww / (ps_ww * ps_ww) - 2.0 * ps3_ww / ps_ww;
        }
        let trace_pk = (df - trace_p) / l;
        let trace_pkpk = (df + trace_pp - 2.0 * trace_p) / (l * l);
        let index_ww = getab_index(n_cvt + 2, n_cvt + 2, n_cvt);
        let p_yy = pab.get(nc_total, index_ww);
        let pp_yy = ppab.get(nc_total, index_ww);
        let ppp_yy = pppab.get(nc_total, index_ww);
        let ypkpy = (p_yy - pp_yy) / l;
        let ypkpkpy = (p_yy + ppp_yy - 2.0 * pp_yy) / (l * l);
        let dev1 = -0.5 * trace_pk + 0.5 * df * ypkpy / p_yy;
        let dev2 = 0.5 * trace_pkpk - 0.5 * df * (2.0 * ypkpkpy * p_yy - ypkpy * ypkpy) / (p_yy * p_yy);
        (dev1, dev2)
    }
}

/// `CalcLambda('R', eval, UtW, Uty, l_min, l_max, n_region, lambda, logl_H0)` (lmm.cpp):
/// (lambda, logl).
fn calc_lambda_r(eval: &[f64], utw: &Mat, uty: &[f64], l_min: f64, l_max: f64, n_region: usize) -> (f64, f64) {
    let (n_cvt, ni_test) = (utw.size2, utw.size1);
    let n_index = (n_cvt + 2 + 1) * (n_cvt + 2) / 2;
    let mut uab = Mat::zeros(ni_test, n_index);
    calc_uab(utw, uty, &mut uab);
    let p = FuncParam { ni_test, n_cvt, eval, uab: &uab };

    let mut logf = f64::NAN;
    let mut lambda = f64::NAN;

    let mut lambda_lh: Vec<(f64, f64)> = Vec::new();
    let lambda_interval = safe_log(l_max / l_min) / n_region as f64;

    for i in 0..n_region {
        let lambda_l = l_min * (lambda_interval * i as f64).glibc_exp();
        let lambda_h = l_min * (lambda_interval * (i as f64 + 1.0)).glibc_exp();
        let dev1_l = p.log_rl_dev1(lambda_l);
        let dev1_h = p.log_rl_dev1(lambda_h);
        if dev1_l * dev1_h <= 0.0 { lambda_lh.push((lambda_l, lambda_h)); }
    }

    if lambda_lh.is_empty() {
        let logf_l = p.log_rl_f(l_min);
        let logf_h = p.log_rl_f(l_max);
        if logf_l >= logf_h {
            lambda = l_min;
            logf = logf_l;
        } else {
            lambda = l_max;
            logf = logf_h;
        }
    } else {
        let (mut l, mut l_temp) = (0.0f64, 0.0f64);
        let mut s_f = roots::Brent::new();
        let mut s_fdf = roots::Newton::new();
        let max_iter = 100u32;
        for i in 0..lambda_lh.len() {
            let (mut lambda_l, mut lambda_h) = lambda_lh[i];
            // the error handler is still GEMMA's here
            if s_f.set(|x| p.log_rl_dev1(x), lambda_l, lambda_h) != Status::Success {
                gsl_error("endpoints do not straddle y=0", "brent.c", 74, 4);
            }
            let mut status;
            let mut iter = 0u32;
            loop {
                iter += 1;
                status = s_f.iterate(|x| p.log_rl_dev1(x));
                if status != Status::Success && status != Status::Continue {
                    crate::out::eline("**** WARNING: Brent did not converge");
                    break;
                }
                l = s_f.root();
                lambda_l = s_f.x_lower();
                lambda_h = s_f.x_upper();
                status = roots::test_interval(lambda_l, lambda_h, 0.0, 1e-1);
                if status != Status::Success && status != Status::Continue { break; }
                if !(status == Status::Continue && iter < max_iter) { break; }
            }
            if status == Status::Continue { break; }

            let mut iter2 = 0u32;
            s_fdf.set(|x| p.log_rl_dev12(x).0, |x| p.log_rl_dev12(x).1, l);
            loop {
                iter2 += 1;
                status = s_fdf.iterate(|x| p.log_rl_dev12(x));
                if status != Status::Success && status != Status::Continue { break; }
                l_temp = l;
                l = s_fdf.root();
                status = roots::test_delta(l, l_temp, 0.0, 1e-5);
                if status != Status::Success && status != Status::Continue { break; }
                if !(status == Status::Continue && iter2 < max_iter && l > l_min && l < l_max) { break; }
            }
            if status == Status::Continue || status != Status::Success {
                return (f64::NAN, f64::NAN);
            }

            // the iterate before the last one (lmm.cpp, `l = l_temp`)
            l = l_temp;
            if l < l_min { l = l_min; }
            if l > l_max { l = l_max; }
            let logf_l = p.log_rl_f(l);
            if i == 0 || logf < logf_l {
                logf = logf_l;
                lambda = l;
            }
        }
        let logf_l = p.log_rl_f(l_min);
        let logf_h = p.log_rl_f(l_max);
        if logf_l > logf {
            lambda = l_min;
            logf = logf_l;
        }
        if logf_h > logf {
            lambda = l_max;
            logf = logf_h;
        }
    }
    (lambda, logf)
}

/// `CalcLmmVgVeBeta` (lmm.cpp): (vg, ve). beta and its standard errors are computed, as in
/// the original, and not used by the caller.
fn calc_lmm_vg_ve_beta(eval: &[f64], utw: &Mat, uty: &[f64], lambda: f64) -> (f64, f64) {
    let (n_cvt, ni_test) = (utw.size2, utw.size1);
    let n_index = (n_cvt + 2 + 1) * (n_cvt + 2) / 2;
    let n = eval.len();

    let mut uab = Mat::zeros(ni_test, n_index);
    let mut pab = Mat::zeros(n_cvt + 2, n_index);
    let mut whiw = Mat::zeros(n_cvt, n_cvt);
    let mut whiy = vec![0.0; n_cvt];
    let mut vbeta = Mat::zeros(n_cvt, n_cvt);
    let mut beta = vec![0.0; n_cvt];

    calc_uab(utw, uty, &mut uab);

    let mut v_temp = eval.to_vec();
    v039::dscal(n, lambda, &mut v_temp, 1);
    let mut hi_eval = vec![1.0; n];
    for v in v_temp.iter_mut() { *v += 1.0; }
    for i in 0..n { hi_eval[i] /= v_temp[i]; }

    let mut hiw = utw.clone();
    for i in 0..n_cvt { for k in 0..n { hiw.data[k * n_cvt + i] *= hi_eval[k]; } }

    gemm(b'T', b'N', 1.0, &hiw, utw, 0.0, &mut whiw);
    gemv(b'T', 1.0, &hiw, uty, 0.0, &mut whiy);

    let mut pmt = vec![0usize; n_cvt];
    lu_decomp(&mut whiw, &mut pmt);
    lu_solve(&whiw, &pmt, &whiy, &mut beta);
    lu_invert(&whiw, &pmt, &mut vbeta);

    calc_pab(n_cvt, &hi_eval, &uab, &mut pab);

    let index_yy = getab_index(n_cvt + 2, n_cvt + 2, n_cvt);
    let p_yy = pab.get(n_cvt, index_yy);

    let ve = p_yy / (ni_test - n_cvt) as f64;
    let vg = ve * lambda;
    (vg, ve)
}

// ---------------------------------------------------------------------------------------
// The class MVLMM
// ---------------------------------------------------------------------------------------

/// `LMM_BATCH_SIZE` of lmm.h: SNPs whose genotypes are rotated by `U` in one product.
const LMM_BATCH_SIZE: usize = 20000;

/// `fail_at_msg` of debug.h through `do_strtok_safe` (debug.cpp): a line of the genotype file
/// has too few fields.
fn strtok_fail(line: u32) -> ! {
    crate::debug::fail_at_msg("src/mvlmm.cpp", line, "Parsing input file failed in function AnalyzeBimbam")
}

/// The class `MVLMM` of mvlmm.h: the fields `CopyFromParam` fills, the results
/// `CopyToParam` hands back, and `sumStat`.
#[derive(Clone, Debug, Default)]
pub struct Mvlmm {
    /// Analysis mode: 1 Wald, 2 likelihood ratio, 3 score, 4 all three.
    pub a_mode: i32,
    /// Display pace of the progress bar.
    pub d_pace: usize,
    pub file_bfile: String,
    pub file_geno: String,
    pub file_out: String,
    pub path_out: String,

    pub l_min: f64,
    pub l_max: f64,
    pub n_region: usize,
    pub logl_remle_h0: f64,
    pub logl_mle_h0: f64,
    pub vg_remle_null: Vec<f64>,
    pub ve_remle_null: Vec<f64>,
    pub vg_mle_null: Vec<f64>,
    pub ve_mle_null: Vec<f64>,
    pub vvg_remle_null: Vec<f64>,
    pub vve_remle_null: Vec<f64>,
    pub vvg_mle_null: Vec<f64>,
    pub vve_mle_null: Vec<f64>,
    pub beta_remle_null: Vec<f64>,
    pub se_beta_remle_null: Vec<f64>,
    pub beta_mle_null: Vec<f64>,
    pub se_beta_mle_null: Vec<f64>,
    pub p_nr: f64,
    pub em_iter: usize,
    pub nr_iter: usize,
    pub em_prec: f64,
    pub nr_prec: f64,
    pub crt: usize,

    pub ni_total: usize,
    pub ni_test: usize,
    pub ns_total: usize,
    pub ns_test: usize,
    pub n_cvt: usize,
    pub n_ph: usize,

    /// 0 missing, 1 available for analysis.
    pub indicator_idv: Vec<i32>,
    /// 0 ignored, 1 available for analysis.
    pub indicator_snp: Vec<i32>,
    pub snp_info: Vec<SnpInfo>,

    /// One entry per analysed SNP.
    pub sum_stat: Vec<MphSumStat>,
}

/// What `AnalyzePlink` and `AnalyzeBimbam` keep between the null model and the SNPs.
#[derive(Clone)]
struct Work {
    n_size: usize, d_size: usize, c_size: usize, #[allow(dead_code)] dc_size: usize,
    u_hat: Mat, e_hat: Mat, omega_u: Mat, omega_e: Mat,
    ult_vehi_y: Mat, ult_vehi_bx: Mat, ult_vehi_u: Mat, ult_vehi_e: Mat,
    hi_all: Mat, hiy_all: Mat, xhi_all: Mat, hessian: Mat,
    y: Mat, x: Mat, x_sub: Mat, v_g: Mat, v_e: Mat, b: Mat,
    beta: Vec<f64>, vbeta: Mat, v_g_null: Mat, v_e_null: Mat, b_null: Mat,
    logl_h0: f64, p_wald: f64, p_lrt: f64, p_score: f64,
    crt_a: f64, crt_b: f64, crt_c: f64,
    /// Not the original's (the fast path of `batch`): the column of `U' X` of the last SNP
    /// that ran `MphNR` in a speculative computation, whose work arrays (`Hi_all`,
    /// `xHi_all`, `Hiy_all`, the Hessian, the correction factors) this struct therefore
    /// does not hold yet. `None`: it holds what the original holds.
    last_nr: Option<Vec<f64>>,
}

impl Mvlmm {
    /// The part of `AnalyzePlink` and `AnalyzeBimbam` before the SNPs: the null model by
    /// REML and by ML, its results into the fields and onto standard output.
    fn null_model(&mut self, eval: &[f64], utw: &Mat, uty: &Mat) -> Work {
        let (n_size, d_size, c_size) = (uty.size1, uty.size2, utw.size2);
        let dc_size = d_size * (c_size + 1);
        let v_size = d_size * (d_size + 1) / 2;
        let dn = || Mat::zeros(d_size, n_size);

        let mut w = Work {
            n_size, d_size, c_size, dc_size,
            u_hat: dn(), e_hat: dn(), omega_u: dn(), omega_e: dn(),
            ult_vehi_y: dn(), ult_vehi_bx: dn(), ult_vehi_u: dn(), ult_vehi_e: dn(),
            hi_all: Mat::zeros(d_size, d_size * n_size), hiy_all: dn(),
            xhi_all: Mat::zeros(dc_size, d_size * n_size),
            hessian: Mat::zeros(v_size * 2, v_size * 2),
            y: mat_transpose(uty), x: Mat::zeros(c_size + 1, n_size), x_sub: mat_transpose(utw),
            v_g: Mat::zeros(d_size, d_size), v_e: Mat::zeros(d_size, d_size), b: Mat::zeros(d_size, c_size + 1),
            beta: vec![0.0; d_size], vbeta: Mat::zeros(d_size, d_size),
            v_g_null: Mat::zeros(d_size, d_size), v_e_null: Mat::zeros(d_size, d_size), b_null: Mat::zeros(d_size, c_size + 1),
            logl_h0: 0.0, p_wald: 0.0, p_lrt: 0.0, p_score: 0.0, crt_a: 0.0, crt_b: 0.0, crt_c: 0.0,
            last_nr: None,
        };
        w.x.data[..c_size * n_size].copy_from_slice(&w.x_sub.data);
        let mut se_b_null = Mat::zeros(d_size, c_size);
        // B_sub: the first c_size columns of B
        let mut b_sub = Mat::zeros(d_size, c_size);
        // xHi_all_sub: the first d_size * c_size rows of xHi_all
        w.xhi_all.size1 = d_size * c_size;

        mph_initial(self.em_iter, self.em_prec, self.nr_iter, self.nr_prec, eval, &w.x_sub, &w.y, self.l_min, self.l_max, self.n_region,
                    &mut w.v_g, &mut w.v_e, &mut b_sub);
        mph_em(b'R', self.em_iter, self.em_prec, eval, &w.x_sub, &w.y, &mut w.u_hat, &mut w.e_hat, &mut w.omega_u, &mut w.omega_e,
               &mut w.ult_vehi_y, &mut w.ult_vehi_bx, &mut w.ult_vehi_u, &mut w.ult_vehi_e, &mut w.v_g, &mut w.v_e, &mut b_sub);
        let mut logl_h0 = mph_nr(b'R', self.nr_iter, self.nr_prec, eval, &w.x_sub, &w.y, &mut w.hi_all, &mut w.xhi_all, &mut w.hiy_all,
                                 &mut w.v_g, &mut w.v_e, &mut w.hessian, &mut w.crt_a, &mut w.crt_b, &mut w.crt_c);
        mph_calc_beta(eval, &w.x_sub, &w.y, &w.v_g, &w.v_e, &mut w.ult_vehi_y, &mut b_sub, &mut se_b_null);

        let mut c = 0;
        self.vg_remle_null.clear();
        self.ve_remle_null.clear();
        for i in 0..d_size {
            for j in i..d_size {
                self.vg_remle_null.push(w.v_g.get(i, j));
                self.ve_remle_null.push(w.v_e.get(i, j));
                self.vvg_remle_null.push(w.hessian.get(c, c));
                self.vve_remle_null.push(w.hessian.get(c + v_size, c + v_size));
                c += 1;
            }
        }
        self.beta_remle_null.clear();
        self.se_beta_remle_null.clear();
        for i in 0..se_b_null.size1 {
            for j in 0..se_b_null.size2 {
                self.beta_remle_null.push(b_sub.get(i, j));
                self.se_beta_remle_null.push(se_b_null.get(i, j));
            }
        }
        self.logl_remle_h0 = logl_h0;

        print_null("REMLE", &w.v_g, &w.v_e, &w.hessian, logl_h0);

        mph_em(b'L', self.em_iter, self.em_prec, eval, &w.x_sub, &w.y, &mut w.u_hat, &mut w.e_hat, &mut w.omega_u, &mut w.omega_e,
               &mut w.ult_vehi_y, &mut w.ult_vehi_bx, &mut w.ult_vehi_u, &mut w.ult_vehi_e, &mut w.v_g, &mut w.v_e, &mut b_sub);
        logl_h0 = mph_nr(b'L', self.nr_iter, self.nr_prec, eval, &w.x_sub, &w.y, &mut w.hi_all, &mut w.xhi_all, &mut w.hiy_all,
                         &mut w.v_g, &mut w.v_e, &mut w.hessian, &mut w.crt_a, &mut w.crt_b, &mut w.crt_c);
        mph_calc_beta(eval, &w.x_sub, &w.y, &w.v_g, &w.v_e, &mut w.ult_vehi_y, &mut b_sub, &mut se_b_null);

        c = 0;
        self.vg_mle_null.clear();
        self.ve_mle_null.clear();
        for i in 0..d_size {
            for j in i..d_size {
                self.vg_mle_null.push(w.v_g.get(i, j));
                self.ve_mle_null.push(w.v_e.get(i, j));
                self.vvg_mle_null.push(w.hessian.get(c, c));
                self.vve_mle_null.push(w.hessian.get(c + v_size, c + v_size));
                c += 1;
            }
        }
        self.beta_mle_null.clear();
        self.se_beta_mle_null.clear();
        for i in 0..se_b_null.size1 {
            for j in 0..se_b_null.size2 {
                self.beta_mle_null.push(b_sub.get(i, j));
                self.se_beta_mle_null.push(se_b_null.get(i, j));
            }
        }
        self.logl_mle_h0 = logl_h0;

        print_null("MLE", &w.v_g, &w.v_e, &w.hessian, logl_h0);

        for i in 0..d_size { for j in 0..c_size { w.b.set(i, j, b_sub.get(i, j)); } }
        w.xhi_all.size1 = dc_size;
        w.v_g_null.data.copy_from_slice(&w.v_g.data);
        w.v_e_null.data.copy_from_slice(&w.v_e.data);
        w.b_null.data.copy_from_slice(&w.b.data);
        w.logl_h0 = logl_h0;
        w
    }

    /// The end of a batch in `AnalyzePlink` and `AnalyzeBimbam`: `UtXlarge = U' Xlarge` for
    /// the first `l` columns, `Xlarge` set to zero, then the tests of each SNP.
    fn batch(&mut self, w: &mut Work, u: &Mat, eval: &[f64], xlarge: &mut Mat, utxlarge: &mut Mat, l: usize) {
        IN_SNP_TESTS.store(true, std::sync::atomic::Ordering::Relaxed);
        let n_size = w.n_size;
        let n = u.size1;
        // in column blocks on the fast path (par.rs)
        crate::par::dgemm(b'T', b'N', n, l, n, 1.0, &u.data, u.size2, &xlarge.data, xlarge.size2, 0.0, &mut utxlarge.data, utxlarge.size2);
        for v in xlarge.data.iter_mut() { *v = 0.0; }

        let tda = utxlarge.size2;
        let mut x_row = vec![0.0; n_size];
        // The fast path, unless a step of the SNP loop would run with no iteration at all
        // (`-emi` or `-nri` below 10): then MphNR leaves the correction factors and the
        // Hessian of an earlier SNP in place, and every SNP depends on the ones before.
        if !crate::par::plain() && self.em_iter / 10 > 0 && self.nr_iter / 10 > 0 {
            let results: Vec<Option<(MphSumStat, bool)>> = {
                let (this, base): (&Mvlmm, &Work) = (self, w);
                crate::par::map(l, || (base.clone(), vec![0.0; n_size]), |(mine, x_row), i| {
                    for k in 0..n_size { x_row[k] = utxlarge.data[k * tda + i]; }
                    crate::par::speculate(|| this.snp_tests(mine, eval, x_row))
                })
            };
            for (i, r) in results.into_iter().enumerate() {
                match r {
                    Some((st, nr)) => {
                        // the work arrays of MphNR are now as this SNP leaves them
                        if nr { w.last_nr = Some((0..n_size).map(|k| utxlarge.data[k * tda + i]).collect()); }
                        self.sum_stat.push(st);
                    }
                    None => {
                        // The plain path for this SNP, from the state the original has here:
                        // the work arrays as the last SNP that ran MphNR left them. That SNP
                        // read none of them before writing it (or it would not have a
                        // speculative result), so computing it again leaves them so.
                        if let Some(x) = w.last_nr.take() { let _ = self.snp_tests(w, eval, &x); }
                        for k in 0..n_size { x_row[k] = utxlarge.data[k * tda + i]; }
                        let (st, _) = self.snp_tests(w, eval, &x_row);
                        self.sum_stat.push(st);
                    }
                }
            }
            return;
        }
        for i in 0..l {
            for k in 0..n_size { x_row[k] = utxlarge.data[k * tda + i]; }
            let (st, _) = self.snp_tests(w, eval, &x_row);
            self.sum_stat.push(st);
        }
    }

    /// The tests of one SNP in `AnalyzePlink` and `AnalyzeBimbam`: `x_row` is its column of
    /// `U' X`. The second value says whether `MphNR` ran.
    fn snp_tests(&self, w: &mut Work, eval: &[f64], x_row: &[f64]) -> (MphSumStat, bool) {
        let (d_size, c_size) = (w.d_size, w.c_size);
        let (a_mode, p_nr, crt) = (self.a_mode, self.p_nr, self.crt);
        let mut nr = false;
        w.x.row_mut(c_size).copy_from_slice(x_row);

        w.v_g.data.copy_from_slice(&w.v_g_null.data);
        w.v_e.data.copy_from_slice(&w.v_e_null.data);
        w.b.data.copy_from_slice(&w.b_null.data);

        // 3 is before 1.
        if a_mode == 3 || a_mode == 4 {
            w.p_score = mph_calc_p(eval, x_row, &w.x_sub, &w.y, &w.v_g_null, &w.v_e_null, &mut w.ult_vehi_y, &mut w.beta, &mut w.vbeta);
            if w.p_score < p_nr && crt == 1 {
                nr = true;
                mph_nr(b'R', 1, self.nr_prec * 10.0, eval, &w.x, &w.y, &mut w.hi_all, &mut w.xhi_all, &mut w.hiy_all,
                       &mut w.v_g, &mut w.v_e, &mut w.hessian, &mut w.crt_a, &mut w.crt_b, &mut w.crt_c);
                w.p_score = pcrt(3, d_size, w.p_score, w.crt_a, w.crt_b, w.crt_c);
            }
        }

        if a_mode == 2 || a_mode == 4 {
            let mut logl_h1 = mph_em(b'L', self.em_iter / 10, self.em_prec * 10.0, eval, &w.x, &w.y, &mut w.u_hat, &mut w.e_hat,
                                     &mut w.omega_u, &mut w.omega_e, &mut w.ult_vehi_y, &mut w.ult_vehi_bx, &mut w.ult_vehi_u, &mut w.ult_vehi_e,
                                     &mut w.v_g, &mut w.v_e, &mut w.b);
            mph_calc_p(eval, x_row, &w.x_sub, &w.y, &w.v_g, &w.v_e, &mut w.ult_vehi_y, &mut w.beta, &mut w.vbeta);
            w.p_lrt = cdf::chisq_q(2.0 * (logl_h1 - w.logl_h0), d_size as f64);

            if w.p_lrt < p_nr {
                nr = true;
                logl_h1 = mph_nr(b'L', self.nr_iter / 10, self.nr_prec * 10.0, eval, &w.x, &w.y, &mut w.hi_all, &mut w.xhi_all, &mut w.hiy_all,
                                 &mut w.v_g, &mut w.v_e, &mut w.hessian, &mut w.crt_a, &mut w.crt_b, &mut w.crt_c);
                mph_calc_p(eval, x_row, &w.x_sub, &w.y, &w.v_g, &w.v_e, &mut w.ult_vehi_y, &mut w.beta, &mut w.vbeta);
                w.p_lrt = cdf::chisq_q(2.0 * (logl_h1 - w.logl_h0), d_size as f64);
                if crt == 1 {
                    w.p_lrt = pcrt(2, d_size, w.p_lrt, w.crt_a, w.crt_b, w.crt_c);
                }
            }
        }

        if a_mode == 1 || a_mode == 4 {
            mph_em(b'R', self.em_iter / 10, self.em_prec * 10.0, eval, &w.x, &w.y, &mut w.u_hat, &mut w.e_hat,
                   &mut w.omega_u, &mut w.omega_e, &mut w.ult_vehi_y, &mut w.ult_vehi_bx, &mut w.ult_vehi_u, &mut w.ult_vehi_e,
                   &mut w.v_g, &mut w.v_e, &mut w.b);
            w.p_wald = mph_calc_p(eval, x_row, &w.x_sub, &w.y, &w.v_g, &w.v_e, &mut w.ult_vehi_y, &mut w.beta, &mut w.vbeta);

            if w.p_wald < p_nr {
                nr = true;
                mph_nr(b'R', self.nr_iter / 10, self.nr_prec * 10.0, eval, &w.x, &w.y, &mut w.hi_all, &mut w.xhi_all, &mut w.hiy_all,
                       &mut w.v_g, &mut w.v_e, &mut w.hessian, &mut w.crt_a, &mut w.crt_b, &mut w.crt_c);
                w.p_wald = mph_calc_p(eval, x_row, &w.x_sub, &w.y, &w.v_g, &w.v_e, &mut w.ult_vehi_y, &mut w.beta, &mut w.vbeta);
                if crt == 1 {
                    w.p_wald = pcrt(1, d_size, w.p_wald, w.crt_a, w.crt_b, w.crt_c);
                }
            }
        }

        let v_beta = w.beta.clone();
        let (mut v_vg, mut v_ve, mut v_vbeta) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..d_size {
            for j in i..d_size {
                v_vg.push(w.v_g.get(i, j));
                v_ve.push(w.v_e.get(i, j));
                v_vbeta.push(w.vbeta.get(i, j));
            }
        }
        (MphSumStat { v_beta, p_wald: w.p_wald, p_lrt: w.p_lrt, p_score: w.p_score, v_Vg: v_vg, v_Ve: v_ve, v_Vbeta: v_vbeta }, nr)
    }

    /// `MVLMM::AnalyzePlink`. `u` and `eval` are the eigenvectors and eigenvalues of the
    /// relatedness matrix, `utw` (`ni_test` by `n_cvt`) and `uty` (`ni_test` by `n_ph`) the
    /// rotated covariates and phenotypes.
    pub fn analyze_plink(&mut self, u: &Mat, eval: &[f64], utw: &Mat, uty: &Mat) {
        let file_bed = format!("{}.bed", self.file_bfile);
        let mut infile = match BedStream::open(&file_bed) {
            Some(f) => f,
            None => {
                out::line(&format!("error reading bed file:{file_bed}"));
                return;
            }
        };

        let mut w = self.null_model(eval, utw, uty);
        let n_size = w.n_size;
        let (ni_total, ni_test) = (self.ni_total, self.ni_test);

        let n_bit = if ni_total % 4 == 0 { ni_total / 4 } else { ni_total / 4 + 1 };

        let mut t_last = 0usize;
        for t in 0..self.indicator_snp.len() { if self.indicator_snp[t] != 0 { t_last += 1; } }

        // The original allocates LMM_BATCH_SIZE columns; no more than t_last are used.
        let msize = LMM_BATCH_SIZE;
        let cols = msize.min(t_last.max(1));
        let mut xlarge = Mat::zeros(u.size1, cols);
        let mut utxlarge = Mat::zeros(u.size1, cols);
        let mut x = vec![0.0; n_size];
        let mut csnp = 0usize;

        let n_snp = self.snp_info.len();
        for t in 0..n_snp {
            if at_pace(t, self.d_pace) || t == n_snp - 1 {
                progress_bar(t as f64, (n_snp - 1) as f64);
            }
            if self.indicator_snp[t] == 0 { continue; }

            // n_bit, and 3 is the number of magic numbers
            infile.seekg(t * n_bit + 3);

            let mut x_mean = 0.0;
            let mut n_miss = 0usize;
            let mut ci_total = 0usize;
            let mut ci_test = 0usize;
            for i in 0..n_bit {
                let b = infile.read();
                for j in 0..4 {
                    if i == n_bit - 1 && ci_total == ni_total { break; }
                    if self.indicator_idv[ci_total] == 0 {
                        ci_total += 1;
                        continue;
                    }
                    let b0 = (b >> (2 * j)) & 1;
                    let b1 = (b >> (2 * j + 1)) & 1;
                    if b0 == 0 {
                        if b1 == 0 {
                            x[ci_test] = 2.0;
                            x_mean += 2.0;
                        } else {
                            x[ci_test] = 1.0;
                            x_mean += 1.0;
                        }
                    } else if b1 == 1 {
                        x[ci_test] = 0.0;
                    } else {
                        x[ci_test] = -9.0;
                        n_miss += 1;
                    }
                    ci_total += 1;
                    ci_test += 1;
                }
            }

            x_mean /= (ni_test as i32 - n_miss as i32) as f64;

            for i in 0..ni_test {
                if x[i] == -9.0 { x[i] = x_mean; }
            }

            xlarge.set_col(csnp % msize, &x);
            csnp += 1;

            if csnp % msize == 0 || csnp == t_last {
                let l = if csnp % msize == 0 { msize } else { csnp % msize };
                self.batch(&mut w, u, eval, &mut xlarge, &mut utxlarge, l);
            }
        }
        out::endl();
    }

    /// `MVLMM::AnalyzeBimbam`.
    pub fn analyze_bimbam(&mut self, u: &Mat, eval: &[f64], utw: &Mat, uty: &Mat) {
        // an `igzstream`: a file that is not there reads as an empty one
        let buf = crate::io::open_igzstream(&self.file_geno);
        let mut infile = LineReader::new(&buf, Lines::Safe);

        let mut w = self.null_model(eval, utw, uty);
        let n_size = w.n_size;
        let (ni_total, ni_test) = (self.ni_total, self.ni_test);

        let mut t_last = 0usize;
        for t in 0..self.indicator_snp.len() { if self.indicator_snp[t] != 0 { t_last += 1; } }

        let msize = LMM_BATCH_SIZE;
        let cols = msize.min(t_last.max(1));
        let mut xlarge = Mat::zeros(u.size1, cols);
        let mut utxlarge = Mat::zeros(u.size1, cols);
        let mut x = vec![0.0; n_size];
        let mut x_miss = vec![0.0; n_size];
        let mut csnp = 0usize;

        for t in 0..self.indicator_snp.len() {
            // safeGetline: a line ends with "\n", "\r\n" or "\r"
            let line = infile.safe_getline();
            if at_pace(t, self.d_pace) || t == self.ns_total.wrapping_sub(1) {
                progress_bar(t as f64, (self.ns_total as f64) - 1.0);
            }
            if self.indicator_snp[t] == 0 { continue; }

            const DELIMS: &[u8] = b" ,\t";
            let mut tok = Tok::new(line);
            if tok.next(DELIMS).is_none() { strtok_fail(3218); }
            if tok.next(DELIMS).is_none() { strtok_fail(3219); }
            if tok.next(DELIMS).is_none() { strtok_fail(3220); }

            let mut x_mean = 0.0;
            let mut c_phen = 0usize;
            let mut n_miss = 0usize;
            for v in x_miss.iter_mut() { *v = 0.0; }
            for i in 0..ni_total {
                let ch = match tok.next(DELIMS) { Some(s) => s, None => strtok_fail(3227) };
                if self.indicator_idv[i] == 0 { continue; }
                if ch == b"NA" {
                    x_miss[c_phen] = 0.0;
                    n_miss += 1;
                } else {
                    let geno = atof(ch);
                    x[c_phen] = geno;
                    x_miss[c_phen] = 1.0;
                    x_mean += geno;
                }
                c_phen += 1;
            }

            x_mean /= (ni_test as i32 - n_miss as i32) as f64;

            for i in 0..ni_test {
                if x_miss[i] == 0.0 { x[i] = x_mean; }
            }

            xlarge.set_col(csnp % msize, &x);
            csnp += 1;

            if csnp % msize == 0 || csnp == t_last {
                let l = if csnp % msize == 0 { msize } else { csnp % msize };
                self.batch(&mut w, u, eval, &mut xlarge, &mut utxlarge, l);
            }
        }
        out::endl();
    }

    /// `MVLMM::WriteFiles`: `path_out/file_out.assoc.txt`.
    pub fn write_files(&self) {
        let file_str = format!("{}/{}.assoc.txt", self.path_out, self.file_out);
        let outfile = match std::fs::File::create(&file_str) {
            Ok(f) => f,
            Err(_) => {
                out::line(&format!("error writing file: {file_str}"));
                return;
            }
        };
        let mut out = std::io::BufWriter::new(outfile);
        let n_ph = self.n_ph;
        let mut s = String::from("chr\trs\tps\tn_miss\tallele1\tallele0\taf\t");
        for i in 0..n_ph { s.push_str(&format!("beta_{}\t", i + 1)); }
        for i in 0..n_ph { for j in i..n_ph { s.push_str(&format!("Vbeta_{}_{}\t", i + 1, j + 1)); } }
        match self.a_mode {
            1 => s.push_str("p_wald\n"),
            2 => s.push_str("p_lrt\n"),
            3 => s.push_str("p_score\n"),
            4 => s.push_str("p_wald\tp_lrt\tp_score\n"),
            _ => {}
        }
        let _ = out.write_all(s.as_bytes());

        let mut t = 0usize;
        for i in 0..self.snp_info.len() {
            if self.indicator_snp[i] == 0 { continue; }
            let info = &self.snp_info[i];
            let st = &self.sum_stat[t];
            s.clear();
            s.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t", info.chr, info.rs_number, info.base_position, info.n_miss,
                                info.a_minor, info.a_major, fixed(info.maf, 3)));
            for k in 0..n_ph { s.push_str(&sci(st.v_beta[k], crate::changes::assoc_digits())); s.push('\t'); }
            let mut c = 0;
            for a in 0..n_ph { for _ in a..n_ph { s.push_str(&sci(st.v_Vbeta[c], crate::changes::assoc_digits())); s.push('\t'); c += 1; } }
            match self.a_mode {
                1 => { s.push_str(&sci(st.p_wald, crate::changes::assoc_digits())); s.push('\n'); }
                2 => { s.push_str(&sci(st.p_lrt, crate::changes::assoc_digits())); s.push('\n'); }
                3 => { s.push_str(&sci(st.p_score, crate::changes::assoc_digits())); s.push('\n'); }
                4 => { s.push_str(&format!("{}\t{}\t{}\n", sci(st.p_wald, crate::changes::assoc_digits()), sci(st.p_lrt, crate::changes::assoc_digits()), sci(st.p_score, crate::changes::assoc_digits()))); }
                _ => {}
            }
            let _ = out.write_all(s.as_bytes());
            t += 1;
        }
        let _ = out.flush();
    }
}

/// The lines on the null model that `AnalyzePlink` and `AnalyzeBimbam` write to standard
/// output (`fixed`, precision 4).
fn print_null(name: &str, v_g: &Mat, v_e: &Mat, hessian: &Mat, logl: f64) {
    let d_size = v_g.size1;
    let v_size = d_size * (d_size + 1) / 2;
    let mut s = String::new();
    s.push_str(&format!("{name} estimate for Vg in the null model: \n"));
    for i in 0..d_size {
        for j in 0..=i { s.push_str(&fixed(v_g.get(i, j), 4)); s.push('\t'); }
        s.push('\n');
    }
    s.push_str("se(Vg): \n");
    for i in 0..d_size {
        for j in 0..=i {
            let c = get_index(i, j, d_size);
            s.push_str(&fixed(safe_sqrt(hessian.get(c, c)), 4));
            s.push('\t');
        }
        s.push('\n');
    }
    s.push_str(&format!("{name} estimate for Ve in the null model: \n"));
    for i in 0..d_size {
        for j in 0..=i { s.push_str(&fixed(v_e.get(i, j), 4)); s.push('\t'); }
        s.push('\n');
    }
    s.push_str("se(Ve): \n");
    for i in 0..d_size {
        for j in 0..=i {
            let c = get_index(i, j, d_size);
            s.push_str(&fixed(safe_sqrt(hessian.get(c + v_size, c + v_size)), 4));
            s.push('\t');
        }
        s.push('\n');
    }
    s.push_str(&format!("{name} likelihood = {}\n", fixed(logl, 4)));
    // `cout.setf(std::ios_base::fixed, std::ios_base::floatfield); cout.precision(4);`
    out::set_fixed();
    out::set_precision(4);
    out::put(&s);
    out::flush();
}
