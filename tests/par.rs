// SPDX-License-Identifier: GPL-3.0-or-later
//! The product in column blocks (`gemma_fast::par::dgemm_blocks`) against the one call of
//! `gsl_blas_dgemm` it stands for, on random matrices of many shapes: every bit of every
//! element. The shapes cover what decides the order of the sums in the kernel: an odd and an
//! even number of rows, a number of columns that is and is not a multiple of four, an inner
//! dimension below, at and above the chunks of 256, both transpositions the program uses and
//! the two it does not, and a product added to a matrix that holds numbers already.
use fast_gsl::v26::blas;
use gemma_fast::par::dgemm_blocks;

/// SplitMix64.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    /// A number between -4 and 4 with all its bits, now and then a genotype (0, 1, 2) or 0.
    fn value(&mut self) -> f64 {
        let r = self.next();
        match r % 10 {
            0 => 0.0,
            1 | 2 => ((r >> 8) % 3) as f64,
            _ => ((r >> 11) as f64 / (1u64 << 53) as f64) * 8.0 - 4.0,
        }
    }
    fn matrix(&mut self, len: usize) -> Vec<f64> { (0..len).map(|_| self.value()).collect() }
}

#[test]
fn the_blocks_give_the_bits_of_the_one_call() {
    let mut rng = Rng(20261214);
    let rows = [1usize, 2, 3, 4, 5, 8, 9, 16, 31];
    let cols = [8usize, 9, 10, 11, 12, 23, 40, 64, 77, 258, 1031];
    let inner = [1usize, 2, 7, 64, 255, 256, 257, 513];
    let (mut products, mut elements) = (0usize, 0usize);
    for &m in &rows {
        for &n in &cols {
            for (ik, &k) in inner.iter().enumerate() {
                // the large shapes with some of the inner dimensions only, to keep the test short
                if n > 100 && m > 9 && ik % 3 != 0 { continue; }
                for (ta, tb) in [(b'T', b'N'), (b'N', b'T'), (b'N', b'N'), (b'T', b'T')] {
                    // row-major: op(A) has m rows and k columns, op(B) k rows and n columns
                    let (a_rows, a_cols) = if ta == b'N' { (m, k) } else { (k, m) };
                    let (b_rows, b_cols) = if tb == b'N' { (k, n) } else { (n, k) };
                    let a = rng.matrix(a_rows * a_cols);
                    let b = rng.matrix(b_rows * b_cols);
                    let (alpha, beta) = match rng.next() % 4 { 0 => (1.0, 0.0), 1 => (1.0, 1.0), 2 => (-0.5, 1.0), _ => (2.0, 0.25) };
                    let c0 = rng.matrix(m * n);
                    let mut want = c0.clone();
                    blas::dgemm(ta, tb, m, n, k, alpha, &a, a_cols, &b, b_cols, beta, &mut want, n);
                    for threads in [2usize, 3, 4, 7] {
                        let mut got = c0.clone();
                        dgemm_blocks(threads, ta, tb, m, n, k, alpha, &a, a_cols, &b, b_cols, beta, &mut got, n);
                        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                            assert!(g.to_bits() == w.to_bits(), "{}{} m {m} n {n} k {k} alpha {alpha} beta {beta}, {threads} threads: element {i} is {g:e}, and the one call gives {w:e}", ta as char, tb as char);
                        }
                    }
                    products += 1;
                    elements += m * n;
                }
            }
        }
    }
    assert!(products > 2000 && elements > 1_000_000, "{products} products, {elements} elements");
}

/// A matrix of the shape of the relationship matrix's product: more rows than a block is
/// wide, an odd number of them, and thousands of inner columns.
#[test]
fn the_blocks_give_the_bits_of_the_one_call_for_a_large_product() {
    let mut rng = Rng(7);
    for (ta, tb, m, n, k) in [(b'N', b'T', 301usize, 301usize, 1500usize), (b'T', b'N', 301, 1030, 301), (b'T', b'N', 300, 2001, 300)] {
        let (a_rows, a_cols) = if ta == b'N' { (m, k) } else { (k, m) };
        let (b_rows, b_cols) = if tb == b'N' { (k, n) } else { (n, k) };
        let a = rng.matrix(a_rows * a_cols);
        let b = rng.matrix(b_rows * b_cols);
        let c0 = rng.matrix(m * n);
        let mut want = c0.clone();
        blas::dgemm(ta, tb, m, n, k, 1.0, &a, a_cols, &b, b_cols, 1.0, &mut want, n);
        for threads in [2usize, 4, 5] {
            let mut got = c0.clone();
            dgemm_blocks(threads, ta, tb, m, n, k, 1.0, &a, a_cols, &b, b_cols, 1.0, &mut got, n);
            assert!(got.iter().zip(want.iter()).all(|(g, w)| g.to_bits() == w.to_bits()), "{}{} m {m} n {n} k {k}, {threads} threads", ta as char, tb as char);
        }
    }
}
