// SPDX-License-Identifier: GPL-3.0-or-later
//! The random cohort of `tests/batch.rs`, also for `tests/modes.rs`: a fixed seed gives a
//! fixed cohort.
#![allow(dead_code)]
use std::fmt::Write as _;
use std::path::Path;

/// SplitMix64.
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn u(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    pub fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
    pub fn normal(&mut self) -> f64 { (0..12).map(|_| self.u()).sum::<f64>() - 6.0 }
}

/// The number of traits of [`make_data`].
pub const TRAITS: usize = 24;

/// A cohort of `n` people and `m` SNPs in `dir` (`d.bed`, `d.bim`, `d.fam` with [`TRAITS`]
/// traits, the same as BIMBAM files `d.geno.txt` and `d.pheno.txt`, `d.covar.txt`). The
/// traits: 1 to 6 without a missing value (one group), 7 to 10 with one pattern of missing
/// values (a second group), 11 to 20 each with missing values of its own, 21 with every value
/// missing (GEMMA stops: no individual), 22 a constant, 23 and 24 with one more pattern.
/// `d.covar.txt` has an intercept, a covariate, and the SNP in the middle of the file.
pub fn make_data(dir: &Path, seed: u64, n: usize, m: usize) {
    let mut rng = Rng(seed);
    let mut geno: Vec<Vec<Option<u8>>> = Vec::with_capacity(m);
    for _ in 0..m {
        let f = 0.03 + 0.94 * rng.u();
        let mut g: Vec<Option<u8>> = (0..n).map(|_| Some((rng.u() < f) as u8 + (rng.u() < f) as u8)).collect();
        if rng.below(20) == 0 { g = vec![Some(0); n]; }
        let miss = if rng.below(10) == 0 { 0.1 } else { 0.01 };
        // the SNP in the middle is whole: it is the second covariate, and a test of it has no
        // solution (with `-r2 1` it is tested, and some runs of GEMMA stop there)
        if geno.len() != m / 2 { for x in g.iter_mut() { if rng.u() < miss { *x = None; } } }
        geno.push(g);
    }
    let causal: Vec<usize> = (0..5).map(|_| rng.below(m)).collect();
    let covar: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
    let shared_miss: Vec<bool> = (0..n).map(|_| rng.below(8) == 0).collect();
    let shared_miss2: Vec<bool> = (0..n).map(|_| rng.below(5) == 0).collect();
    let mut pheno = vec![vec![None::<f64>; TRAITS]; n];
    for t in 0..TRAITS {
        let own: Vec<bool> = (0..n).map(|_| rng.below(6) == 0).collect();
        for i in 0..n {
            let mut x = rng.normal() + 0.3 * covar[i];
            for (c, &j) in causal.iter().enumerate() { x += 0.3 * (((c + t) % 3) as f64 - 1.0) * geno[j][i].unwrap_or(1) as f64; }
            let missing = match t + 1 {
                1..=6 => false,
                7..=10 => shared_miss[i],
                21 => true,
                22 => { x = 2.5; false }
                23 | 24 => shared_miss2[i],
                _ => own[i],
            };
            pheno[i][t] = if missing { None } else { Some(x) };
        }
    }
    let mut bed = vec![0x6cu8, 0x1b, 0x01];
    let (mut bim, mut bimbam) = (String::new(), String::new());
    let mut pos = 0usize;
    for (j, g) in geno.iter().enumerate() {
        pos += 1 + rng.below(4000);
        writeln!(bim, "{}\trs{}\t0\t{}\tA\tG", 1 + j * 2 / m, j + 1, pos).unwrap();
        let mut bytes = vec![0u8; n.div_ceil(4)];
        write!(bimbam, "rs{}, A, G", j + 1).unwrap();
        for (i, x) in g.iter().enumerate() {
            let code = match x { Some(2) => 0b00, Some(1) => 0b10, Some(_) => 0b11, None => 0b01 };
            bytes[i / 4] |= code << (2 * (i % 4));
            match x { Some(v) => write!(bimbam, ", {v}").unwrap(), None => bimbam.push_str(", NA") }
        }
        bimbam.push('\n');
        bed.extend_from_slice(&bytes);
    }
    let (mut fam, mut ph, mut cv) = (String::new(), String::new(), String::new());
    for i in 0..n {
        write!(fam, "f{i} i{i} 0 0 {}", 1 + i % 2).unwrap();
        for t in 0..TRAITS {
            match pheno[i][t] {
                Some(x) => { write!(fam, " {x:.6}").unwrap(); write!(ph, "{}{x:.6}", if t > 0 { "\t" } else { "" }).unwrap(); }
                None => { fam.push_str(" -9"); write!(ph, "{}NA", if t > 0 { "\t" } else { "" }).unwrap(); }
            }
        }
        fam.push('\n');
        ph.push('\n');
        writeln!(cv, "1\t{:.6}\t{}", covar[i], geno[m / 2][i].unwrap_or(1)).unwrap();
    }
    let put = |name: &str, bytes: &[u8]| std::fs::write(dir.join(name), bytes).unwrap();
    put("d.bed", &bed); put("d.bim", bim.as_bytes()); put("d.fam", fam.as_bytes());
    put("d.geno.txt", bimbam.as_bytes()); put("d.pheno.txt", ph.as_bytes()); put("d.covar.txt", cv.as_bytes());
}
