// SPDX-License-Identifier: GPL-3.0-or-later
//! The relationship matrix in the default mode (the change `kin_sym`).
//!
//! GEMMA adds `Xlarge Xlarge'` to the matrix once per batch of 20,000 SNPs, over all 20,000
//! columns of `Xlarge` (those of a last, partly filled batch being zero), and computes every
//! element of the product, though the matrix is symmetric. Here a batch adds the product of
//! its filled columns only, and only the blocks on and above the diagonal are computed: the
//! rows in blocks of [`BLOCK`], each pair of blocks one call of the same `dgemm` (OpenBLAS's
//! order of operations within a block, `fast_gsl`), the pairs on several threads. The lower
//! triangle is the mirror of the upper one at the end (`mirror`), as GEMMA's `PlinkKin` makes
//! it too. A block's sums do not depend on the threads, because the blocks do not.
use crate::types::Mat;
use fast_gsl::v26::blas;

/// Rows per block: a constant, so that the result does not depend on the number of threads.
pub const BLOCK: usize = 128;

/// `kin += X X'` over the first `used` columns of `xlarge` (people by columns), the blocks on
/// and above the diagonal only.
pub fn add_xxt_upper(xlarge: &Mat, used: usize, kin: &mut Mat) {
    let n = kin.size1;
    if used == 0 || n == 0 { return; }
    let tda = xlarge.tda();
    let nb = n.div_ceil(BLOCK);
    let pairs: Vec<(usize, usize)> = (0..nb).flat_map(|i| (i..nb).map(move |j| (i, j))).collect();
    let block = |b: usize| (b * BLOCK, ((b + 1) * BLOCK).min(n));
    let threads_ok = !crate::par::plain();
    let compute = |&(bi, bj): &(usize, usize)| -> Vec<f64> {
        let ((r0, r1), (c0, c1)) = (block(bi), block(bj));
        let (m, w) = (r1 - r0, c1 - c0);
        let mut part = vec![0.0f64; m * w];
        blas::dgemm(b'N', b'T', m, w, used, 1.0, &xlarge.data[r0 * tda..], tda, &xlarge.data[c0 * tda..], tda, 0.0, &mut part, w);
        part
    };
    let parts: Vec<Vec<f64>> = if threads_ok {
        crate::par::map(pairs.len(), || (), |_, p| compute(&pairs[p]))
    } else {
        pairs.iter().map(compute).collect()
    };
    for (&(bi, bj), part) in pairs.iter().zip(parts.iter()) {
        let ((r0, r1), (c0, c1)) = (block(bi), block(bj));
        let w = c1 - c0;
        for r in r0..r1 {
            let row = &mut kin.data[r * n + c0..r * n + c1];
            for (x, &p) in row.iter_mut().zip(&part[(r - r0) * w..(r - r0 + 1) * w]) { *x += p; }
        }
    }
}

/// The lower triangle from the upper one.
pub fn mirror(kin: &mut Mat) {
    let n = kin.size1;
    for i in 0..n {
        for j in 0..i {
            let d = kin.get(j, i);
            kin.set(i, j, d);
        }
    }
}
