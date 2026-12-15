// SPDX-License-Identifier: GPL-3.0-or-later
//! The functions of mathfunc.cpp (GEMMA 0.98.5) that the set-up of an analysis uses.
use crate::types::Mat;
use fast_gsl::v26::blas;

/// `EIGEN_MINVALUE` of mathfunc.h.
pub const EIGEN_MINVALUE: f64 = 1e-10;

/// `safe_sqrt`. The first test of the original is `fabs(d < 0.001)`, the absolute value of
/// a comparison, so every number below 0.001, the negative ones included, is replaced by
/// its absolute value: the square root of a negative number is that of its absolute value.
///
/// The correction `sqrt_negative` of the default mode puts the bracket where it was meant,
/// `fabs(d) < 0.001`: a number within 0.001 of zero has the root of its absolute value, and
/// one at or below -0.001 gives `nan`, which the run notes.
pub fn safe_sqrt(d: f64) -> f64 {
    if d <= -0.001 && crate::changes::on("sqrt_negative") {
        crate::changes::note("sqrt_negative", 1);
        return f64::NAN;
    }
    let mut d1 = d;
    if d < 0.001 { d1 = d.abs(); }
    if d1 < 0.0 { return f64::NAN; }
    d1.sqrt()
}

/// `CenterMatrix(gsl_matrix *G)`: `G - 1 (1'G)/n - (G 1) 1'/n + 1 1' (1'G1)/n^2`, computed
/// on the upper triangle and copied to the lower one.
pub fn center_matrix(g: &mut Mat) {
    let n = g.size1;
    let w = vec![1.0f64; n];
    let mut gw = vec![0.0f64; n];
    blas::dgemv(b'N', n, g.size2, 1.0, &g.data, g.tda(), &w, 1, 0.0, &mut gw, 1);
    blas::dsyr2(b'U', n, -1.0 / n as f64, &gw, 1, &w, 1, &mut g.data, n);
    let d = blas::ddot(n, &w, 1, &gw, 1);
    blas::dsyr(b'U', n, d / (n as f64 * n as f64), &w, 1, &mut g.data, n);
    for i in 0..n {
        for j in 0..i {
            let d = g.get(j, i);
            g.set(i, j, d);
        }
    }
}

/// `has_negative_values_but_one`: whether more than one element is below `-EIGEN_MINVALUE`.
pub fn has_negative_values_but_one(v: &[f64]) -> bool {
    let mut one_skipped = false;
    for &x in v {
        if x < -EIGEN_MINVALUE {
            if one_skipped { return true; }
            one_skipped = true;
        }
    }
    false
}

/// `CalcUtX(U, X, UtX)`: `U'X` (fast_dgemm, which is `cblas_dgemm` on matrices by rows).
pub fn calc_utx(u: &Mat, x: &Mat, utx: &mut Mat) {
    let (m, n) = (utx.size1, utx.size2);
    // fast_cblas_dgemm: [M x N] = [MA x NA][MB x NB], or "Range error in dgemm"
    if !(m == u.size2 && n == x.size2 && u.size1 == x.size1) { crate::debug::fail_msg("Range error in dgemm"); }
    let k = u.size1;
    if m == 0 { crate::debug::enforce_fail("M>0", "src/fastblas.cpp", 193, "fast_cblas_dgemm"); }
    if n == 0 { crate::debug::enforce_fail("N>0", "src/fastblas.cpp", 194, "fast_cblas_dgemm"); }
    if k == 0 { crate::debug::enforce_fail("K>0", "src/fastblas.cpp", 195, "fast_cblas_dgemm"); }
    blas::dgemm(b'T', b'N', m, n, k, 1.0, &u.data, u.tda(), &x.data, x.tda(), 0.0, &mut utx.data, n);
}

/// `CalcUtX(U, x, Utx)` for a vector: `U'x`.
pub fn calc_utx_vec(u: &Mat, x: &[f64], utx: &mut [f64]) {
    blas::dgemv(b'T', u.size1, u.size2, 1.0, &u.data, u.tda(), x, 1, 0.0, utx, 1);
}

/// `CalcHWE(n_hom1, n_hom2, n_ab)`: the exact test of Hardy-Weinberg equilibrium of
/// Wigginton, Cutler and Abecasis, as GEMMA carries it.
pub fn calc_hwe(n_hom1: usize, n_hom2: usize, n_ab: usize) -> f64 {
    if n_hom1 + n_hom2 + n_ab == 0 { return 1.0; }
    let n_aa = (if n_hom1 < n_hom2 { n_hom1 } else { n_hom2 }) as i32;
    let n_bb = (if n_hom1 < n_hom2 { n_hom2 } else { n_hom1 }) as i32;
    let n_ab = n_ab as i32;
    let rare_copies = 2 * n_aa + n_ab;
    let genotypes = n_ab + n_bb + n_aa;
    let mut het_probs = vec![0.0f64; rare_copies as usize + 1];
    let mut mid = ((rare_copies as i64 * (2 * genotypes as i64 - rare_copies as i64)) / (2 * genotypes as i64)) as i32;
    if ((rare_copies & 1) ^ (mid & 1)) != 0 { mid += 1; }
    let mut curr_hets = mid;
    let mut curr_homr = (rare_copies - mid) / 2;
    let mut curr_homc = genotypes - curr_hets - curr_homr;
    het_probs[mid as usize] = 1.0;
    let mut sum = het_probs[mid as usize];
    while curr_hets > 1 {
        het_probs[curr_hets as usize - 2] = het_probs[curr_hets as usize] * curr_hets as f64 * (curr_hets as f64 - 1.0)
            / (4.0 * (curr_homr as f64 + 1.0) * (curr_homc as f64 + 1.0));
        sum += het_probs[curr_hets as usize - 2];
        curr_homr += 1;
        curr_homc += 1;
        curr_hets -= 2;
    }
    curr_hets = mid;
    curr_homr = (rare_copies - mid) / 2;
    curr_homc = genotypes - curr_hets - curr_homr;
    while curr_hets <= rare_copies - 2 {
        het_probs[curr_hets as usize + 2] = het_probs[curr_hets as usize] * 4.0 * curr_homr as f64 * curr_homc as f64
            / ((curr_hets as f64 + 2.0) * (curr_hets as f64 + 1.0));
        sum += het_probs[curr_hets as usize + 2];
        curr_homr -= 1;
        curr_homc -= 1;
        curr_hets += 2;
    }
    for p in het_probs.iter_mut() { *p /= sum; }
    let mut p_hwe = 0.0;
    let at = het_probs[n_ab as usize];
    for &p in het_probs.iter() {
        if p > at { continue; }
        p_hwe += p;
    }
    if p_hwe > 1.0 { 1.0 } else { p_hwe }
}
