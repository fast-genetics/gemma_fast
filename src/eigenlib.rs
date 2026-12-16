// SPDX-License-Identifier: GPL-3.0-or-later
//! The functions of lapack.cpp (GEMMA 0.98.5) that the set-up of an analysis uses: the LU
//! decomposition and inverse through GSL, and the eigendecomposition through LAPACK.
use crate::debug::{enforce_fail, gsl_error, gsl_strerror, warning_msg};
use fast_openblas::v039::syev::dsyev_lower;
use crate::mathfunc::{has_negative_values_but_one, EIGEN_MINVALUE};
use crate::out;
use crate::types::Mat;
use fast_gsl::v26::{linalg, Status};
use fast_openblas::v039::syevr::{dsyevr_lower_v2, dsyevr_lwork};

/// `LUDecomp(LU, p, signum)`: `gsl_linalg_LU_decomp`, which reports nothing for a singular
/// matrix. The value is the sign of the permutation.
pub fn lu_decomp(lu: &mut Mat, p: &mut [usize]) -> i32 {
    let n = lu.size1;
    linalg::lu_decomp(&mut lu.data, n, n, p)
}

/// `LUInvert(LU, p, ret_inverse)`: `gsl_linalg_LU_invert`. For a singular matrix GSL calls
/// the error handler, which ends the program.
pub fn lu_invert(lu: &Mat, p: &[usize], inverse: &mut Mat) {
    let n = lu.size1;
    match linalg::lu_invert(&lu.data, n, n, p, &mut inverse.data, n) {
        Status::Success => {}
        Status::Edom => gsl_error("matrix is singular", "lu.c", 449, 1),
        other => enforce_fail(gsl_strerror(other as i32), "src/lapack.cpp", 328, "LUInvert"),
    }
}

/// `lapack_eigen_symmv(A, eval, evec, flag_largematrix)`: all eigenvalues and eigenvectors
/// of a symmetric matrix. With the flag 1 (`-eigen`) LAPACK's `dsyev`, otherwise (the
/// association tests) `dsyevr` with `ABSTOL = 1e-7`. The matrix is stored by rows and
/// LAPACK reads its lower triangle by columns, which is the upper triangle of the matrix as
/// GEMMA holds it. `a` is destroyed; the eigenvectors are the columns of `evec`.
pub fn lapack_eigen_symmv(a: &mut Mat, eval: &mut [f64], evec: &mut Mat, flag_largematrix: usize) {
    let n = a.size1;
    if n != a.size2 || n != eval.len() {
        out::line("Matrix needs to be symmetric and same dimension in lapack_eigen_symmv.");
        return;
    }
    if flag_largematrix == 1 {
        // GEMMA gives LWORK = 3 N, with which dsytrd and dorgqr run their unblocked forms
        let info = dsyev_lower(n, &mut a.data, n, eval, 3 * n);
        if info != 0 {
            out::line("Eigen decomposition unsuccessful in lapack_eigen_symmv.");
            return;
        }
        // gsl_matrix_memcpy(evec, A); gsl_matrix_transpose(evec);
        for i in 0..n { for j in 0..n { evec.data[i * n + j] = a.data[j * n + i]; } }
    } else {
        let mut isuppz = vec![0i32; 2 * n];
        // On a matrix that holds a NaN or an infinity LAPACK's bisection can run for ever,
        // and GEMMA with it: there is no result to give, so the run is refused.
        let info = match dsyevr_lower_v2(n, &mut a.data, n, 1.0e-7, eval, &mut evec.data, n, &mut isuppz, dsyevr_lwork(n)) {
            Ok(r) => r.info,
            Err(_) => crate::debug::not_ported("an eigendecomposition on which GEMMA never ends (the matrix holds a NaN or an infinity)"),
        };
        if info != 0 {
            crate::par::check();
            crate::out::eput(&format!("ERROR: value of INFO is {info}"));
            enforce_fail("lapack_eigen_symmv failed", "src/lapack.cpp", 224, "lapack_eigen_symmv");
        }
        // gsl_matrix_transpose(evec)
        for i in 0..n {
            for j in 0..i {
                let (x, y) = (evec.data[i * n + j], evec.data[j * n + i]);
                evec.data[i * n + j] = y;
                evec.data[j * n + i] = x;
            }
        }
    }
}

/// `EigenDecomp`: [`lapack_eigen_symmv`], and the mean of the eigenvalues.
pub fn eigen_decomp(g: &mut Mat, u: &mut Mat, eval: &mut [f64], flag_largematrix: usize) -> f64 {
    lapack_eigen_symmv(g, eval, u, flag_largematrix);
    let mut d = 0.0;
    for &x in eval.iter() { d += x; }
    d / eval.len() as f64
}

/// `EigenDecomp_Zeroed`: [`eigen_decomp`], then every eigenvalue below 1e-10 becomes 0. It
/// warns when more than one eigenvalue is 0 afterwards. The value is the mean of the
/// eigenvalues after that.
pub fn eigen_decomp_zeroed(g: &mut Mat, u: &mut Mat, eval: &mut [f64], flag_largematrix: usize) -> f64 {
    eigen_decomp(g, u, eval, flag_largematrix);
    let mut d = 0.0;
    let mut count_zero_eigenvalues = 0;
    for x in eval.iter_mut() {
        if *x < 1e-10 { *x = 0.0; }
        if *x == 0.0 { count_zero_eigenvalues += 1; }
        d += *x;
    }
    d /= eval.len() as f64;
    if count_zero_eigenvalues > 1 {
        warning_msg(&format!("Matrix G has {count_zero_eigenvalues} eigenvalues close to zero"));
    }
    // after the zeroing no eigenvalue is negative, so this never warns; it is the original's
    if has_negative_values_but_one(eval) {
        warning_msg("K has more than one negative eigenvalues!");
    }
    let _ = EIGEN_MINVALUE;
    d
}
