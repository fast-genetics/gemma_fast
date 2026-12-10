// SPDX-License-Identifier: GPL-3.0-or-later
//! TEMPORARY: LAPACK's `dsyev` as GEMMA's `-eigen` calls it. This file belongs in the shared
//! library (fast_core, `fast_openblas::v039`), with an answer key of its own from the
//! library; it is here until the shared routine `dsyev_lower` is released, and is then
//! replaced by one call of it. Its interface follows `dsyevr_lower`.
//!
//! LAPACK 3.9.0 as OpenBLAS 0.3.9 bundles it (lapack-netlib/SRC: dsyev.f, dorgtr.f,
//! dorgqr.f, dorg2r.f, dsteqr.f, dlartg.f, dlasr.f), compiled without contraction of a
//! product and a sum. `JOBZ = 'V'`, `UPLO = 'L'`.
use crate::debug::not_ported;
use fast_openblas::v039::dense::{dlansy_max_lower, dlarf_left, dsytd2_lower};
use fast_openblas::v039::dscal;
use fast_openblas::v039::level3::dswap;
use fast_openblas::v039::stemr::{dlaev2, dlanst_m, dlapy2, dlascl_g};

/// `DLAMCH('S')`: the smallest normal double.
const SAFMIN: f64 = f64::MIN_POSITIVE;
/// `DLAMCH('E')`: 2^-53.
const EPS: f64 = 1.1102230246251565e-16;
/// `DLAMCH('P')`: 2^-52.
const PREC: f64 = 2.220446049250313e-16;

/// The `LWORK` GEMMA gives `dsyev`: `3 N`. With it `dsytrd` and `dorgqr` receive `N`
/// numbers of workspace, which is too little for a block size of 2, so both run their
/// unblocked forms (`dsytd2`, `dorg2r`).
pub fn dsyev_lwork(n: usize) -> usize { 3 * n }

/// `DSYEV('V', 'L', N, A, LDA, W, WORK, LWORK, INFO)` with `LWORK = 3 N`. `a` (`lda` by `n`,
/// by columns; its lower triangle is read) becomes the eigenvectors, a column each; `w` the
/// eigenvalues in ascending order. The value is `INFO`.
pub fn dsyev_lower(n: usize, a: &mut [f64], lda: usize, w: &mut [f64], lwork: usize) -> i32 {
    assert!(lwork == 3 * n, "only the workspace GEMMA gives is followed");
    if n == 0 { return 0; }
    if n == 1 { w[0] = a[0]; a[0] = 1.0; return 0; }
    let smlnum = SAFMIN / PREC;
    let bignum = 1.0 / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = bignum.sqrt();
    let anrm = dlansy_max_lower(n, a, lda);
    if (anrm > 0.0 && anrm < rmin) || anrm > rmax {
        // dsyev scales the triangle here (dlascl of type 'L'); that path is not ported
        not_ported("a relationship matrix whose largest element is below 1e-146 or above 1e146 in absolute value is not ported for -eigen");
    }
    let mut e = vec![0.0f64; n];
    let mut tau = vec![0.0f64; n];
    dsytd2_lower(n, a, lda, w, &mut e, &mut tau);
    dorgtr_lower(n, a, lda, &tau);
    dsteqr_v(n, w, &mut e, a, lda)
}

/// `DORGTR('L', ...)` with a workspace too small for blocks: the reflectors are moved one
/// column to the right and `dorg2r` forms the matrix they stand for.
fn dorgtr_lower(n: usize, a: &mut [f64], lda: usize, tau: &[f64]) {
    if n == 0 { return; }
    for j in (1..n).rev() {
        a[j * lda] = 0.0;
        for i in j + 1..n { a[i + j * lda] = a[i + (j - 1) * lda]; }
    }
    a[0] = 1.0;
    for i in 1..n { a[i] = 0.0; }
    if n > 1 { dorg2r(n - 1, n - 1, n - 1, &mut a[1 + lda..], lda, tau); }
}

/// `DORG2R(M, N, K, A, LDA, TAU, WORK, INFO)`
fn dorg2r(m: usize, n: usize, k: usize, a: &mut [f64], lda: usize, tau: &[f64]) {
    if n == 0 { return; }
    for j in k..n {
        for l in 0..m { a[l + j * lda] = 0.0; }
        a[j + j * lda] = 1.0;
    }
    for i in (0..k).rev() {
        if i + 1 < n {
            a[i + i * lda] = 1.0;
            let (head, tail) = a.split_at_mut((i + 1) * lda);
            let v = &head[i + i * lda..i * lda + m];
            dlarf_left(m - i, n - i - 1, v, tau[i], &mut tail[i..], lda);
        }
        if i + 1 < m { dscal(m - i - 1, -tau[i], &mut a[i + 1 + i * lda..], 1); }
        a[i + i * lda] = 1.0 - tau[i];
        for l in 0..i { a[l + i * lda] = 0.0; }
    }
}

/// `DLARTG(F, G, CS, SN, R)` of LAPACK 3.9.0: `(cs, sn, r)`.
fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    // SAFMN2 = 2 ** INT(LOG(SAFMIN / EPS) / LOG(2) / 2) = 2^-484
    const SAFMN2: f64 = f64::from_bits((1023 - 484) << 52);
    const SAFMX2: f64 = 1.0 / SAFMN2;
    if g == 0.0 { return (1.0, 0.0, f); }
    if f == 0.0 { return (0.0, 1.0, g); }
    let fmax = |x: f64, y: f64| if x >= y || y.is_nan() { x } else { y };
    let (mut f1, mut g1) = (f, g);
    let mut scale = fmax(f1.abs(), g1.abs());
    let (mut cs, mut sn, mut r);
    if scale >= SAFMX2 {
        let mut count = 0;
        loop {
            count += 1;
            f1 *= SAFMN2;
            g1 *= SAFMN2;
            scale = fmax(f1.abs(), g1.abs());
            if !(scale >= SAFMX2) { break; }
        }
        r = (f1 * f1 + g1 * g1).sqrt();
        cs = f1 / r;
        sn = g1 / r;
        for _ in 0..count { r *= SAFMX2; }
    } else if scale <= SAFMN2 {
        let mut count = 0;
        loop {
            count += 1;
            f1 *= SAFMX2;
            g1 *= SAFMX2;
            scale = fmax(f1.abs(), g1.abs());
            if !(scale <= SAFMN2) { break; }
        }
        r = (f1 * f1 + g1 * g1).sqrt();
        cs = f1 / r;
        sn = g1 / r;
        for _ in 0..count { r *= SAFMN2; }
    } else {
        r = (f1 * f1 + g1 * g1).sqrt();
        cs = f1 / r;
        sn = g1 / r;
    }
    if f.abs() > g.abs() && cs < 0.0 { cs = -cs; sn = -sn; r = -r; }
    (cs, sn, r)
}

/// `DLASR('R', 'V', DIRECT, M, N, C, S, A, LDA)`: the plane rotations `(c[j], s[j])` of the
/// columns `j` and `j + 1`, applied from the right to the `m` by `n` matrix `a`, forwards
/// (`b'F'`) or backwards (`b'B'`).
fn dlasr_rv(direct: u8, m: usize, n: usize, c: &[f64], s: &[f64], a: &mut [f64], lda: usize) {
    if m == 0 || n == 0 { return; }
    let mut one = |j: usize| {
        let (ctemp, stemp) = (c[j], s[j]);
        if ctemp != 1.0 || stemp != 0.0 {
            let (left, right) = a.split_at_mut((j + 1) * lda);
            let (cj, cj1) = (&mut left[j * lda..j * lda + m], &mut right[..m]);
            for i in 0..m {
                let temp = cj1[i];
                cj1[i] = ctemp * temp - stemp * cj[i];
                cj[i] = stemp * temp + ctemp * cj[i];
            }
        }
    };
    if direct == b'F' { for j in 0..n - 1 { one(j); } } else { for j in (0..n - 1).rev() { one(j); } }
}

/// `DSTEQR('V', N, D, E, Z, LDZ, WORK, INFO)`: the eigenvalues of the tridiagonal matrix
/// (`d`, `e`) by the implicit QL or QR method, its rotations applied to `z`.
fn dsteqr_v(n: usize, d: &mut [f64], e: &mut [f64], z: &mut [f64], ldz: usize) -> i32 {
    const MAXIT: usize = 30;
    if n <= 1 { return 0; }
    let eps = EPS;
    let eps2 = eps * eps;
    let safmin = SAFMIN;
    let safmax = 1.0 / safmin;
    let ssfmax = safmax.sqrt() / 3.0;
    let ssfmin = safmin.sqrt() / eps2;
    let mut work = vec![0.0f64; 2 * n];
    let nmaxit = n * MAXIT;
    let mut jtot = 0usize;
    let sign = |a: f64, b: f64| if b.is_sign_negative() { -a.abs() } else { a.abs() };
    // The indices are those of the Fortran text, counted from 1.
    macro_rules! D { ($i:expr) => { d[($i) - 1] }; }
    macro_rules! E { ($i:expr) => { e[($i) - 1] }; }
    macro_rules! W { ($i:expr) => { work[($i) - 1] }; }
    let mut l1 = 1usize;
    let nm1 = n - 1;
    loop {
        // 10
        if l1 > n { break; }
        if l1 > 1 { E!(l1 - 1) = 0.0; }
        let mut m = n;
        if l1 <= nm1 {
            for mm in l1..=nm1 {
                let tst = E!(mm).abs();
                if tst == 0.0 { m = mm; break; }
                if tst <= (D!(mm).abs().sqrt() * D!(mm + 1).abs().sqrt()) * eps {
                    E!(mm) = 0.0;
                    m = mm;
                    break;
                }
            }
        }
        // 30
        let mut l = l1;
        let lsv = l;
        let mut lend = m;
        let lendsv = lend;
        l1 = m + 1;
        if lend == l { continue; }
        let anorm = dlanst_m((lend - l + 1) as i32, &d[l - 1..], &e[l - 1..]);
        let mut iscale = 0;
        if anorm == 0.0 { continue; }
        if anorm > ssfmax {
            iscale = 1;
            dlascl_g(anorm, ssfmax, (lend - l + 1) as i32, &mut d[l - 1..]);
            dlascl_g(anorm, ssfmax, (lend - l) as i32, &mut e[l - 1..]);
        } else if anorm < ssfmin {
            iscale = 2;
            dlascl_g(anorm, ssfmin, (lend - l + 1) as i32, &mut d[l - 1..]);
            dlascl_g(anorm, ssfmin, (lend - l) as i32, &mut e[l - 1..]);
        }
        if D!(lend).abs() < D!(l).abs() {
            lend = lsv;
            l = lendsv;
        }
        if lend > l {
            // QL iteration: look for a small subdiagonal element
            loop {
                // 40
                let mut m = lend;
                if l != lend {
                    for mm in l..lend {
                        let tst = E!(mm).abs() * E!(mm).abs();
                        if tst <= (eps2 * D!(mm).abs()) * D!(mm + 1).abs() + safmin { m = mm; break; }
                    }
                }
                // 60
                if m < lend { E!(m) = 0.0; }
                let mut p = D!(l);
                if m == l {
                    // 80: an eigenvalue is found
                    D!(l) = p;
                    l += 1;
                    if l <= lend { continue; }
                    break;
                }
                if m == l + 1 {
                    let (rt1, rt2, c, s) = dlaev2(D!(l), E!(l), D!(l + 1));
                    W!(l) = c;
                    W!(n - 1 + l) = s;
                    let (wc, ws) = work.split_at(n - 1);
                    dlasr_rv(b'B', n, 2, &wc[l - 1..], &ws[l - 1..], &mut z[(l - 1) * ldz..], ldz);
                    D!(l) = rt1;
                    D!(l + 1) = rt2;
                    E!(l) = 0.0;
                    l += 2;
                    if l <= lend { continue; }
                    break;
                }
                if jtot == nmaxit { break; }
                jtot += 1;
                // form the shift
                let mut g = (D!(l + 1) - p) / (2.0 * E!(l));
                let mut r = dlapy2(g, 1.0);
                g = D!(m) - p + (E!(l) / (g + sign(r, g)));
                let mut s = 1.0;
                let mut c = 1.0;
                p = 0.0;
                let mm1 = m - 1;
                for i in (l..=mm1).rev() {
                    let f = s * E!(i);
                    let b = c * E!(i);
                    let (cc, ss, rr) = dlartg(g, f);
                    c = cc; s = ss; r = rr;
                    if i != m - 1 { E!(i + 1) = r; }
                    g = D!(i + 1) - p;
                    r = (D!(i) - g) * s + 2.0 * c * b;
                    p = s * r;
                    D!(i + 1) = g + p;
                    g = c * r - b;
                    W!(i) = c;
                    W!(n - 1 + i) = -s;
                }
                let mm = m - l + 1;
                {
                    let (wc, ws) = work.split_at(n - 1);
                    dlasr_rv(b'B', n, mm, &wc[l - 1..], &ws[l - 1..], &mut z[(l - 1) * ldz..], ldz);
                }
                D!(l) = D!(l) - p;
                E!(l) = g;
            }
        } else {
            // QR iteration: look for a small superdiagonal element
            loop {
                // 90
                let mut m = lend;
                if l != lend {
                    let lendp1 = lend + 1;
                    for mm in (lendp1..=l).rev() {
                        let tst = E!(mm - 1).abs() * E!(mm - 1).abs();
                        if tst <= (eps2 * D!(mm).abs()) * D!(mm - 1).abs() + safmin { m = mm; break; }
                    }
                }
                // 110
                if m > lend { E!(m - 1) = 0.0; }
                let mut p = D!(l);
                if m == l {
                    // 130: an eigenvalue is found
                    D!(l) = p;
                    if l == 1 { break; }
                    l -= 1;
                    if l >= lend { continue; }
                    break;
                }
                if m + 1 == l {
                    let (rt1, rt2, c, s) = dlaev2(D!(l - 1), E!(l - 1), D!(l));
                    W!(m) = c;
                    W!(n - 1 + m) = s;
                    let (wc, ws) = work.split_at(n - 1);
                    dlasr_rv(b'F', n, 2, &wc[m - 1..], &ws[m - 1..], &mut z[(l - 2) * ldz..], ldz);
                    D!(l - 1) = rt1;
                    D!(l) = rt2;
                    E!(l - 1) = 0.0;
                    if l < 2 + lend { break; }
                    l -= 2;
                    continue;
                }
                if jtot == nmaxit { break; }
                jtot += 1;
                // form the shift
                let mut g = (D!(l - 1) - p) / (2.0 * E!(l - 1));
                let mut r = dlapy2(g, 1.0);
                g = D!(m) - p + (E!(l - 1) / (g + sign(r, g)));
                let mut s = 1.0;
                let mut c = 1.0;
                p = 0.0;
                let lm1 = l - 1;
                for i in m..=lm1 {
                    let f = s * E!(i);
                    let b = c * E!(i);
                    let (cc, ss, rr) = dlartg(g, f);
                    c = cc; s = ss; r = rr;
                    if i != m { E!(i - 1) = r; }
                    g = D!(i) - p;
                    r = (D!(i + 1) - g) * s + 2.0 * c * b;
                    p = s * r;
                    D!(i) = g + p;
                    g = c * r - b;
                    W!(i) = c;
                    W!(n - 1 + i) = s;
                }
                let mm = l - m + 1;
                {
                    let (wc, ws) = work.split_at(n - 1);
                    dlasr_rv(b'F', n, mm, &wc[m - 1..], &ws[m - 1..], &mut z[(m - 1) * ldz..], ldz);
                }
                D!(l) = D!(l) - p;
                E!(lm1) = g;
            }
        }
        // 140: undo the scaling
        if iscale == 1 {
            dlascl_g(ssfmax, anorm, (lendsv - lsv + 1) as i32, &mut d[lsv - 1..]);
            dlascl_g(ssfmax, anorm, (lendsv - lsv) as i32, &mut e[lsv - 1..]);
        } else if iscale == 2 {
            dlascl_g(ssfmin, anorm, (lendsv - lsv + 1) as i32, &mut d[lsv - 1..]);
            dlascl_g(ssfmin, anorm, (lendsv - lsv) as i32, &mut e[lsv - 1..]);
        }
        if jtot < nmaxit { continue; }
        // the iterations are used up
        let mut info = 0;
        for i in 1..n { if E!(i) != 0.0 { info += 1; } }
        return info;
    }
    // 160: the eigenvalues and their vectors in ascending order, by selection
    for ii in 2..=n {
        let i = ii - 1;
        let mut k = i;
        let mut p = D!(i);
        for j in ii..=n {
            if D!(j) < p { k = j; p = D!(j); }
        }
        if k != i {
            D!(k) = D!(i);
            D!(i) = p;
            let (lo, hi) = z.split_at_mut((k - 1) * ldz);
            dswap(n, &mut lo[(i - 1) * ldz..], 1, hi, 1);
        }
    }
    0
}
