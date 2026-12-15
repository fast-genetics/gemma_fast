// SPDX-License-Identifier: GPL-3.0-or-later
//! The relationship matrix: `PlinkKin` and `BimbamKin` of gemma_io.cpp (GEMMA 0.98.5).
//!
//! Both fill a matrix `Xlarge` of all individuals by `K_BATCH_SIZE` columns, a column per
//! SNP (centred, and for `-gk 2` scaled), and add `Xlarge Xlarge'` to the matrix whenever
//! the columns are used up and once at the end, with one call of `cblas_dgemm` over all
//! 20,000 columns, the unused ones being zero. The product is made in the same way here,
//! because the order in which OpenBLAS adds the terms depends on the number of columns.
use crate::cstr::{atof, text, Tok, SCT};
use crate::debug::{enforce_fail, fail_at_msg, fail_msg, warning_msg};
use crate::io::{at_pace, bed_n_bit, progress_bar, BedStream, Lines};
use crate::out;
use crate::types::Mat;
use std::collections::BTreeSet;

/// `K_BATCH_SIZE` of param.h.
pub const K_BATCH_SIZE: usize = 20000;

/// The columns of `Xlarge` the product of the last block needs when only the first `used`
/// of its `k` columns hold SNPs and the others are zero: `used` rounded up to a multiple of
/// 256, if that is at most what `k` leaves before its last chunks; otherwise `k`.
///
/// Why the bits are the same: OpenBLAS sums the inner dimension in chunks, 256 while at least
/// 512 remain and the remainder in two halves. Up to where its last chunks begin, a product of
/// `k` columns has chunks of 256, and so has one of `k'` columns, `k'` a multiple of 256: on
/// `0..k'` the chunks are the same. Each chunk is summed from zero and then added to the
/// matrix. The chunks beyond `k'` hold only zeros: their sum is +0, and adding +0 changes a
/// number only if it is -0, which no element of the matrix is (it starts at +0, and a sum is
/// -0 only when both terms are).
/// `tests/par.rs` compares the two on random blocks, every bit.
pub fn inner_columns(used: usize, k: usize) -> usize {
    const Q: usize = 256;
    // where the last two chunks of `k` begin (the last one alone when fewer than 512 remain)
    let full = if k >= 2 * Q { (k / Q - 1) * Q } else { 0 };
    let trimmed = used.div_ceil(Q) * Q;
    if trimmed <= full { trimmed } else { k }
}

/// `fast_eigen_dgemm("N", "T", 1.0, Xlarge, Xlarge, 1.0, matrix_kin)`: one call on the plain
/// path. On the fast path the zero columns past the first `used` ones are left out where that
/// gives the same bits ([`inner_columns`]), and the product is made by its blocks on and
/// above the diagonal ([`add_xxt_by_blocks`]), which gives the bits of the one call too.
fn add_xxt(xlarge: &Mat, kin: &mut Mat, used: usize) {
    let (m, n, k) = (kin.size1, kin.size2, xlarge.size2);
    if !(m == xlarge.size1 && n == xlarge.size1) { fail_msg("Range error in dgemm"); }
    if m == 0 { enforce_fail("M>0", "src/fastblas.cpp", 193, "fast_cblas_dgemm"); }
    if crate::par::plain() {
        fast_gsl::v26::blas::dgemm(b'N', b'T', m, n, k, 1.0, &xlarge.data, xlarge.tda(), &xlarge.data, xlarge.tda(), 1.0, &mut kin.data, n);
    } else {
        add_xxt_by_blocks(&xlarge.data, xlarge.tda(), inner_columns(used, k), &mut kin.data, n);
    }
}

/// Rows and columns per block of [`add_xxt_by_blocks`]: a constant and a multiple of four,
/// so that the result depends neither on the number of threads nor on the cut.
pub const SYM_BLOCK: usize = 128;

/// `kin += X X'` over the first `k` columns of `x` (`n` rows of `tda` numbers), every element
/// with the bits that the one call `dgemm("N", "T", n, n, k, 1.0, x, x, 1.0, kin)` gives,
/// for a `kin` that is symmetric in every bit but for its last row when `n` is odd (which is
/// what these products leave, from a matrix of zeros on).
///
/// Only the blocks on and above the diagonal are computed, each pair of blocks with one call
/// of the same `dgemm` on the numbers the matrix holds there, the pairs on the threads; the
/// rest is their mirror. Why that is the one call's result: an element of OpenBLAS's product
/// is a chain of sums over the inner dimension, in chunks that depend on `k` alone, of the
/// products of its row and its column, added chunk by chunk to what the matrix held. The
/// chain of (i, j) and that of (j, i) multiply the same pairs in the same order from numbers
/// that are equal, so the two are equal. The one exception (`par::dgemm` describes it) is the
/// last row of an odd number of rows, whose elements before column `n - n % 4` are summed in
/// four accumulators: every block here starts at a multiple of four, so the elements of that
/// row in the blocks on the diagonal side are on the same side of that line as in the whole,
/// and the part of that row below the diagonal is not mirrored but computed, as the one row
/// of a product of its own. `tests/par.rs` compares this with the one call on random
/// matrices of many shapes, over several products one after the other, every bit.
pub fn add_xxt_by_blocks(x: &[f64], tda: usize, k: usize, kin: &mut [f64], n: usize) {
    use fast_gsl::v26::blas;
    if n == 0 { return; }
    let nb = n.div_ceil(SYM_BLOCK);
    let block = |b: usize| (b * SYM_BLOCK, ((b + 1) * SYM_BLOCK).min(n));
    let pairs: Vec<(usize, usize)> = (0..nb).flat_map(|i| (i..nb).map(move |j| (i, j))).collect();
    let last_row = n % 2 == 1 && n > 1;
    let kin_now: &[f64] = kin;
    // the jobs: the pairs of blocks, and after them the last row of an odd number of rows
    let parts: Vec<Vec<f64>> = crate::par::map(pairs.len() + last_row as usize, || (), |_, p| {
        if p == pairs.len() {
            let mut part = kin_now[(n - 1) * n..].to_vec();
            blas::dgemm(b'N', b'T', 1, n, k, 1.0, &x[(n - 1) * tda..], tda, x, tda, 1.0, &mut part, n);
            return part;
        }
        let ((r0, r1), (c0, c1)) = (block(pairs[p].0), block(pairs[p].1));
        let (m, w) = (r1 - r0, c1 - c0);
        let mut part = vec![0.0f64; m * w];
        for r in 0..m { part[r * w..(r + 1) * w].copy_from_slice(&kin_now[(r0 + r) * n + c0..(r0 + r) * n + c1]); }
        blas::dgemm(b'N', b'T', m, w, k, 1.0, &x[r0 * tda..], tda, &x[c0 * tda..], tda, 1.0, &mut part, w);
        part
    });
    for (&(bi, bj), part) in pairs.iter().zip(parts.iter()) {
        let ((r0, r1), (c0, c1)) = (block(bi), block(bj));
        let w = c1 - c0;
        for r in r0..r1 { kin[r * n + c0..r * n + c1].copy_from_slice(&part[(r - r0) * w..(r - r0 + 1) * w]); }
    }
    // below the diagonal: the mirror, and in the last row of an odd number its own product
    let mirrored = if last_row { n - 1 } else { n };
    for i in 0..mirrored { for j in 0..i { kin[i * n + j] = kin[j * n + i]; } }
    if last_row { kin[(n - 1) * n..n * n - 1].copy_from_slice(&parts[pairs.len()][..n - 1]); }
}

/// What both functions do with the genotypes of one SNP once they are read: the mean
/// replaces a missing one, the mean is taken off, for `-gk 2` the result is divided by the
/// standard deviation, and it becomes the next column of `Xlarge`.
struct Batch { xlarge: Mat, ns_test: usize }

impl Batch {
    fn new(ni_total: usize) -> Batch { Batch { xlarge: Mat::zeros(ni_total, K_BATCH_SIZE), ns_test: 0 } }
    fn add(&mut self, geno: &mut [f64], geno_mean: f64, geno_var: f64, k_mode: i32, kin: &mut Mat) {
        // gsl_vector_add_constant(geno, -1.0 * geno_mean)
        let c = -1.0 * geno_mean;
        for g in geno.iter_mut() { *g += c; }
        if k_mode == 2 && geno_var != 0.0 {
            // gsl_vector_scale(geno, 1.0 / sqrt(geno_var))
            let s = 1.0 / geno_var.sqrt();
            for g in geno.iter_mut() { *g *= s; }
        }
        let col = self.ns_test % K_BATCH_SIZE;
        for (i, &g) in geno.iter().enumerate() { self.xlarge.data[i * K_BATCH_SIZE + col] = g; }
        self.ns_test += 1;
        if self.ns_test % K_BATCH_SIZE == 0 {
            add_xxt(&self.xlarge, kin, K_BATCH_SIZE);
            for v in self.xlarge.data.iter_mut() { *v = 0.0; }
        }
    }
    fn finish(&mut self, kin: &mut Mat) {
        if self.ns_test % K_BATCH_SIZE != 0 {
            add_xxt(&self.xlarge, kin, self.ns_test % K_BATCH_SIZE);
        }
    }
}

/// `PlinkKin(file_bed, indicator_snp, k_mode, display_pace, matrix_kin)`: the relationship
/// matrix of all individuals of a PLINK fileset from the SNPs with `indicator_snp` 1.
pub fn plink_kin(file_bed: &str, indicator_snp: &[i32], k_mode: i32, display_pace: i32, kin: &mut Mat) -> bool {
    let Some(mut infile) = BedStream::open(file_bed) else {
        out::line(&format!("error reading bed file:{file_bed}"));
        return false;
    };
    let ni_total = kin.size1;
    let mut geno = vec![0.0f64; ni_total];
    let mut batch = Batch::new(ni_total);
    let n_bit = bed_n_bit(ni_total);
    for _ in 0..3 { infile.read(); }
    let pace = display_pace as i64 as usize;
    let n_snp = indicator_snp.len();
    for t in 0..n_snp {
        if at_pace(t, pace) || t == n_snp - 1 { progress_bar(t as f64, n_snp.wrapping_sub(1) as f64); }
        if indicator_snp[t] == 0 { continue; }
        infile.seekg(t * n_bit + 3);
        let mut geno_mean = 0.0f64;
        let mut n_miss = 0usize;
        let mut ci_total = 0usize;
        let mut geno_var = 0.0f64;
        for i in 0..n_bit {
            let b = infile.read();
            for j in 0..4 {
                if i == n_bit - 1 && ci_total == ni_total { break; }
                let (lo, hi) = ((b >> (2 * j)) & 1, (b >> (2 * j + 1)) & 1);
                if lo == 0 {
                    if hi == 0 { geno[ci_total] = 2.0; geno_mean += 2.0; geno_var += 4.0; }
                    else { geno[ci_total] = 1.0; geno_mean += 1.0; geno_var += 1.0; }
                } else if hi == 1 {
                    geno[ci_total] = 0.0;
                } else {
                    geno[ci_total] = -9.0;
                    n_miss += 1;
                }
                ci_total += 1;
            }
        }
        geno_mean /= (ni_total - n_miss) as f64;
        geno_var += geno_mean * geno_mean * n_miss as f64;
        geno_var /= ni_total as f64;
        geno_var -= geno_mean * geno_mean;
        for g in geno.iter_mut() { if *g == -9.0 { *g = geno_mean; } }
        batch.add(&mut geno, geno_mean, geno_var, k_mode, kin);
    }
    batch.finish(kin);
    out::endl();
    // gsl_matrix_scale(matrix_kin, 1.0 / (double)ns_test)
    let s = 1.0 / batch.ns_test as f64;
    for v in kin.data.iter_mut() { *v *= s; }
    for i in 0..ni_total {
        for j in 0..i {
            let d = kin.get(j, i);
            kin.set(i, j, d);
        }
    }
    true
}

/// `BimbamKin(file_geno, ksnps, indicator_snp, k_mode, display_pace, matrix_kin, test_nind)`:
/// the same from a BIMBAM mean genotype file, and only from the SNPs of `ksnps` when that
/// set is not empty (leave one chromosome out).
pub fn bimbam_kin(file_geno: &str, ksnps: &BTreeSet<String>, indicator_snp: &[i32], k_mode: i32, display_pace: i32, kin: &mut Mat, test_nind: bool) -> bool {
    let mut lines = crate::io::StreamLines::new(crate::io::open_igz_reader(file_geno), Lines::Safe);
    let process_ksnps = !ksnps.is_empty();
    let ni_total = kin.size1;
    let mut geno = vec![0.0f64; ni_total];
    let mut geno_miss = vec![0.0f64; ni_total];
    let mut batch = Batch::new(ni_total);
    let pace = display_pace as i64 as usize;
    let n_snp = indicator_snp.len();
    for t in 0..n_snp {
        let line = lines.safe_getline();
        if at_pace(t, pace) { progress_bar(t as f64, n_snp.wrapping_sub(1) as f64); }
        if indicator_snp[t] == 0 { continue; }
        // tokenize_whitespace: every token, cut to 256 bytes (strndup)
        let mut tok = Tok::new(line);
        let mut tokens: Vec<&[u8]> = Vec::with_capacity(ni_total + 3);
        match tok.next(SCT) {
            Some(x) => tokens.push(&x[..x.len().min(256)]),
            None => fail_at_msg("src/gemma_io.cpp", 89, &format!("Parsing input file '{file_geno}' failed in function tokenize_whitespace")),
        }
        while let Some(x) = tok.next(SCT) { tokens.push(&x[..x.len().min(256)]); }
        if test_nind {
            // `uint token_num = tokens.size()`
            let token_num = tokens.len() as u32;
            if token_num as usize != ni_total + 3 {
                crate::out::eline(&text(line));
                crate::out::eline(&format!("{} != {}", token_num.wrapping_sub(3), ni_total));
                warning_msg("Columns in geno file do not match # individuals in phenotypes");
            }
            if token_num as usize > ni_total + 3 {
                enforce_fail("not enough genotype fields for marker", "src/gemma_io.cpp", 1454, "BimbamKin");
            }
        }
        if process_ksnps && !ksnps.contains(&text(tokens[0])) { continue; }
        let mut geno_mean = 0.0f64;
        let mut n_miss = 0usize;
        let mut geno_var = 0.0f64;
        for v in geno_miss.iter_mut() { *v = 0.0; }
        for i in 0..ni_total {
            let Some(&field) = tokens.get(i + 3) else {
                enforce_fail(&format!("{} number of fields", text(line)), "src/gemma_io.cpp", 1475, "BimbamKin")
            };
            if field.len() >= 2 && &field[..2] == b"NA" {
                geno_miss[i] = 0.0;
                n_miss += 1;
            } else {
                let d = atof(field);
                geno[i] = d;
                geno_miss[i] = 1.0;
                geno_mean += d;
                geno_var += d * d;
            }
        }
        geno_mean /= (ni_total - n_miss) as f64;
        geno_var += geno_mean * geno_mean * n_miss as f64;
        geno_var /= ni_total as f64;
        geno_var -= geno_mean * geno_mean;
        for i in 0..ni_total { if geno_miss[i] == 0.0 { geno[i] = geno_mean; } }
        batch.add(&mut geno, geno_mean, geno_var, k_mode, kin);
    }
    batch.finish(kin);
    progress_bar(100.0, 100.0);
    out::endl();
    // enforce_gsl(gsl_matrix_scale(matrix_kin, 1.0 / (double)ns_test))
    let s = 1.0 / batch.ns_test as f64;
    for v in kin.data.iter_mut() { *v *= s; }
    true
}
