// SPDX-License-Identifier: GPL-3.0-or-later
//! The arithmetic of the default mode's routes: sums in an order of this program's choosing,
//! the same on every processor, every number of threads and every run.
//!
//! **The lane rule.** A sum over `i` of `w[i] * c[i]` is formed in four lanes: element `i`
//! goes to lane `i % 4`, each lane is a chain of fused multiply-adds (`mul_add`, correctly
//! rounded on every platform) in the order of `i`, starting from 0, and the lanes are folded
//! as `(l0 + l1) + (l2 + l3)`. The AVX2 form runs the four lanes in one register and the
//! portable form one after the other: the operations of each lane are the same, so the bits
//! are (the tests at the end of this file compare the two on random input). Which columns are summed together
//! in one pass changes nothing: every sum has its own lanes.
//!
//! Plain sums (`Σ h`) follow the same rule with additions.

/// Whether the AVX2 and FMA forms may run (x86-64 processors that have both); elsewhere, and
/// on the plain path, the portable form runs.
pub fn simd_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::OnceLock;
        static S: OnceLock<bool> = OnceLock::new();
        *S.get_or_init(|| std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

#[inline(always)]
fn fold(a: [f64; 4]) -> f64 { (a[0] + a[1]) + (a[2] + a[3]) }

/// `out[k * cols.len() + j] = Σ_i ws[k][i] * cols[j][i]` by the lane rule. `simd` asks for the
/// AVX2 form where the processor has it (the bits do not depend on it).
pub fn wdots(ws: &[&[f64]], cols: &[&[f64]], out: &mut [f64], simd: bool) {
    let m = cols.len();
    debug_assert!(out.len() >= ws.len() * m);
    #[cfg(target_arch = "x86_64")]
    {
        if simd && simd_available() {
            // SAFETY: the processor has AVX2 and FMA (checked above)
            unsafe { x86::wdots(ws, cols, out) };
            return;
        }
    }
    let _ = simd;
    for (k, w) in ws.iter().enumerate() {
        for (j, c) in cols.iter().enumerate() {
            out[k * m + j] = dot_portable(w, c);
        }
    }
}

/// One sum of [`wdots`], portable form.
pub fn dot_portable(w: &[f64], c: &[f64]) -> f64 {
    let n = w.len().min(c.len());
    let mut acc = [0.0f64; 4];
    let n4 = n & !3;
    let mut i = 0;
    while i < n4 {
        for l in 0..4 { acc[l] = w[i + l].mul_add(c[i + l], acc[l]); }
        i += 4;
    }
    for i in n4..n { acc[i & 3] = w[i].mul_add(c[i], acc[i & 3]); }
    fold(acc)
}

/// `Σ_i v[i]` by the lane rule (additions).
pub fn sum(v: &[f64]) -> f64 {
    let mut acc = [0.0f64; 4];
    let n4 = v.len() & !3;
    let mut i = 0;
    while i < n4 {
        for l in 0..4 { acc[l] += v[i + l]; }
        i += 4;
    }
    for (i, &x) in v.iter().enumerate().skip(n4) { acc[i & 3] += x; }
    fold(acc)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// [`super::wdots`] with the four lanes in one register: groups of columns, all weights
    /// of a group at once (as many as fit in the sixteen registers).
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn wdots(ws: &[&[f64]], cols: &[&[f64]], out: &mut [f64]) {
        let m = cols.len();
        match ws.len() {
            1 => run::<1, 8>(ws, cols, out),
            2 => run::<2, 4>(ws, cols, out),
            3 => run::<3, 3>(ws, cols, out),
            _ => {
                for (k, w) in ws.iter().enumerate() {
                    let one = [*w];
                    run::<1, 8>(&one, cols, &mut out[k * m..(k + 1) * m]);
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn run<const K: usize, const G: usize>(ws: &[&[f64]], cols: &[&[f64]], out: &mut [f64]) {
        let m = cols.len();
        let mut j = 0;
        while j + G <= m { group::<K, G>(ws, cols, j, out); j += G; }
        match m - j {
            0 => {}
            1 => group::<K, 1>(ws, cols, j, out),
            2 => group::<K, 2>(ws, cols, j, out),
            3 => group::<K, 3>(ws, cols, j, out),
            4 => group::<K, 4>(ws, cols, j, out),
            5 => group::<K, 5>(ws, cols, j, out),
            6 => group::<K, 6>(ws, cols, j, out),
            _ => group::<K, 7>(ws, cols, j, out),
        }
    }

    /// Columns `j0 .. j0 + G` against the `K` weights.
    #[inline(always)]
    unsafe fn group<const K: usize, const G: usize>(ws: &[&[f64]], cols: &[&[f64]], j0: usize, out: &mut [f64]) {
        let m = cols.len();
        let n = ws[0].len();
        let n4 = n & !3;
        let mut acc = [[_mm256_setzero_pd(); G]; K];
        let wp: [*const f64; K] = std::array::from_fn(|k| ws[k].as_ptr());
        let cp: [*const f64; G] = std::array::from_fn(|jj| cols[j0 + jj].as_ptr());
        let mut i = 0;
        while i < n4 {
            let wv: [__m256d; K] = std::array::from_fn(|k| _mm256_loadu_pd(wp[k].add(i)));
            for jj in 0..G {
                let cv = _mm256_loadu_pd(cp[jj].add(i));
                for k in 0..K { acc[k][jj] = _mm256_fmadd_pd(wv[k], cv, acc[k][jj]); }
            }
            i += 4;
        }
        for k in 0..K {
            for jj in 0..G {
                let mut lanes = [0.0f64; 4];
                _mm256_storeu_pd(lanes.as_mut_ptr(), acc[k][jj]);
                let (w, c) = (ws[k], cols[j0 + jj]);
                for i in n4..n { lanes[i & 3] = w[i].mul_add(c[i], lanes[i & 3]); }
                out[k * m + j0 + jj] = super::fold(lanes);
            }
        }
    }
}

/// `Σ_i log|v_i|` as the logarithm of the product of the `|v_i|`, kept in range by moving
/// its binary exponent into an integer after every factor (four lanes, element `i` in lane
/// `i % 4`, the lanes multiplied in order). Exact but for one rounding per factor and the
/// final logarithm, where the sum of logarithms rounds once per term. Where a factor is 0,
/// not finite or subnormal, the sum of logarithms is returned instead (`ln` of each term,
/// glibc's), so that infinities and NaN come out as from the sum.
pub fn log_abs_prod(v: impl Iterator<Item = f64> + Clone) -> f64 {
    use fast_libm::Glibc;
    const EXP: u64 = 0x7ff << 52;
    let mut man = [1.0f64; 4];
    let mut ex = [0i64; 4];
    let mut special = false;
    for (i, x) in v.clone().enumerate() {
        let a = x.abs();
        if !a.is_normal() { special = true; break; }
        let l = i & 3;
        let p = man[l] * a;
        let b = p.to_bits();
        // p is a product of a number in [1, 2) and a normal number: normal, or infinite
        let e = ((b & EXP) >> 52) as i64;
        if e == 0x7ff || e == 0 { special = true; break; }
        ex[l] += e - 1023;
        man[l] = f64::from_bits((b & !EXP) | (1023u64 << 52));
    }
    if special {
        let mut s = 0.0;
        for x in v { s += x.abs().glibc_ln(); }
        return s;
    }
    // the four lanes: mantissas in [1, 2), their product below 16
    let m = (man[0] * man[1]) * (man[2] * man[3]);
    let e = (ex[0] + ex[1]) + (ex[2] + ex[3]);
    m.glibc_ln() + e as f64 * std::f64::consts::LN_2
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small generator of its own, so that the test needs nothing else.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 4.0 - 2.0
        }
    }

    #[test]
    fn the_vector_form_gives_the_bits_of_the_portable_form() {
        let mut r = Rng(0x9e3779b97f4a7c15);
        for n in [0usize, 1, 3, 4, 5, 7, 8, 13, 64, 101, 1000, 1003] {
            for (k, m) in [(1usize, 1usize), (1, 9), (2, 5), (3, 7), (3, 3), (2, 16)] {
                let ws: Vec<Vec<f64>> = (0..k).map(|_| (0..n).map(|_| r.next()).collect()).collect();
                let cs: Vec<Vec<f64>> = (0..m).map(|_| (0..n).map(|_| r.next() * 1e3).collect()).collect();
                let (wr, cr): (Vec<&[f64]>, Vec<&[f64]>) = (ws.iter().map(|v| &v[..]).collect(), cs.iter().map(|v| &v[..]).collect());
                let (mut a, mut b) = (vec![0.0; k * m], vec![0.0; k * m]);
                wdots(&wr, &cr, &mut a, true);
                wdots(&wr, &cr, &mut b, false);
                for i in 0..k * m { assert_eq!(a[i].to_bits(), b[i].to_bits(), "n {n} k {k} m {m} element {i}"); }
                for (kk, w) in wr.iter().enumerate() {
                    for (j, c) in cr.iter().enumerate() { assert_eq!(b[kk * m + j].to_bits(), dot_portable(w, c).to_bits()); }
                }
            }
        }
    }

    #[test]
    fn the_logarithm_of_the_product_is_the_sum_of_the_logarithms() {
        use fast_libm::Glibc;
        let mut r = Rng(12345);
        for n in [1usize, 2, 5, 100, 5000] {
            let v: Vec<f64> = (0..n).map(|_| { let x = r.next(); x.abs() * 10f64.powi((r.next() * 100.0) as i32) + 1e-300 }).collect();
            let s: f64 = v.iter().map(|x| x.glibc_ln()).sum();
            let p = log_abs_prod(v.iter().copied());
            assert!((p - s).abs() <= 1e-12 * s.abs().max(1.0), "n {n}: {p} against {s}");
        }
        // a zero or a subnormal factor: the sum of logarithms itself
        let v = [2.0, 0.0, 3.0];
        assert_eq!(log_abs_prod(v.iter().copied()), f64::NEG_INFINITY);
    }
}
