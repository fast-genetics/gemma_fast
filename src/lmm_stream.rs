// SPDX-License-Identifier: GPL-3.0-or-later
//! The fast path of the tests of one trait over a genotype file (`lmm.rs` holds the plain
//! path): for the run of one trait, and for several traits whose individuals are the same
//! (`gemma_fast batch`, `batch.rs`), which then share the reading of the genotypes and their
//! rotation by the eigenvectors.
//!
//! Not GEMMA's, and no operation on numbers is altered. The original goes through the file
//! in batches of [`LMM_BATCH_SIZE`] SNPs: it reads the genotypes of a batch into a matrix of
//! `n x 20,000` doubles, multiplies it by `U'` into a second such matrix, and then tests the
//! SNPs of the batch one after the other. Here:
//!
//! * **The reading is the original's**, SNP for SNP with its progress bars, and the batches
//!   end where the original's end, so that what is written to standard output before a SNP's
//!   test (and so what a stop leaves on it) is the same. What is kept of a batch is what was
//!   read: the bytes of the `.bed` file (a quarter of a byte per person and SNP), or for a
//!   BIMBAM file the genotypes as doubles.
//! * **The product and the tests go by pieces of a batch** ([`piece_width`] SNPs, a multiple
//!   of four): the genotypes of a piece are formed as the original forms them, multiplied by
//!   `U'`, and tested. A piece is a block of columns of the original's product, and blocks of
//!   columns that start at a multiple of four give the bits of the whole product
//!   (`par::dgemm`, `tests/par.rs`), so every `U'x` is the original's. Memory: two pieces in
//!   place of two batches.
//! * **The tests** of a piece are computed speculatively (`lmm_fast.rs`), on several threads,
//!   over every pair of trait and SNP; then, trait after trait and SNP after SNP, each result
//!   is taken, or computed on the plain path where speculation gave none, with the state the
//!   original carries from one SNP to the next (the results of the SNP before in
//!   `AnalyzePlink`, the state of GSL's error handler) kept per trait.
//!
//! In `gemma_fast batch` a trait whose run stops (GEMMA's `enforce`, a GSL error) is marked
//! stopped and left out of the rest; the reading and the product go on for the others. A
//! stop in what the traits share (the reading of the file) stops every trait still running.
use crate::debug::{enforce_fail, Stop};
use crate::io::{at_pace, progress_bar, BedStream};
use crate::lmm::{calc_uab, calc_uab_x, n_index_of, FuncParam, Lmm, SumStat, LMM_BATCH_SIZE, M_LMM1, M_LMM2, M_LMM3, M_LMM4, M_LMM9};
use crate::lmm_fast::{Eval, Table};
use crate::out;
use crate::types::Mat;
use std::collections::BTreeSet;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};

/// One trait of the pass.
pub(crate) struct Job<'a> {
    /// Its parameters (mode, range of lambda, null model, numbers of individuals and
    /// covariates); the vectors of the file are not read from it.
    pub lmm: &'a Lmm,
    /// `U'y`.
    pub uty: &'a [f64],
    /// The results of the SNP before (`AnalyzePlink` declares them before its loop).
    pub carry: SumStat,
    /// Whether GSL's errors are ignored from here on (`lmm::gsl_handler_is_off`), for this trait.
    pub gsl_off: crate::lmm::GslHandler,
    /// What the corrections of the default mode did in its tests (`changes::note`).
    pub notes: crate::changes::Notes,
    /// Where its run stopped, in `gemma_fast batch`.
    pub stop: Option<Stop>,
    /// The results of its SNPs since the caller last took them.
    pub results: Vec<SumStat>,
    /// What its tests wrote to standard error while [`out::capture`] was on.
    pub stderr: Vec<u8>,
}

impl<'a> Job<'a> {
    pub(crate) fn new(lmm: &'a Lmm, uty: &'a [f64], gsl_off: crate::lmm::GslHandler) -> Job<'a> {
        Job { lmm, uty, carry: SumStat::default(), gsl_off, notes: Vec::new(), stop: None, results: Vec::new(), stderr: Vec::new() }
    }
}

/// What the traits of a pass share.
pub(crate) struct Shared<'a> {
    pub u: &'a Mat,
    pub eval: &'a [f64],
    pub utw: &'a Mat,
    pub indicator_idv: &'a [i32],
    pub indicator_snp: &'a [i32],
    pub ni_total: usize,
    pub ni_test: usize,
    pub d_pace: usize,
}

/// The genotypes of one batch as they were read.
enum Read<'b> {
    /// The bytes of each SNP of the `.bed` file, `n_bit` per SNP.
    Bed { bytes: &'b [u8], n_bit: usize },
    /// `x` of each SNP (BIMBAM), `ni_test` per SNP.
    Dense(&'b [f64]),
}

/// The number of SNPs of a piece: a multiple of four, about 32 MB of doubles per matrix of a
/// piece. `GEMMA_FAST_TEST_PIECE=N` (for the tests) sets it to `N` rounded down to a multiple
/// of four, at least four, so that small inputs are cut into many pieces too.
pub(crate) fn piece_width(ni_test: usize) -> usize {
    static TEST: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    if let Some(n) = *TEST.get_or_init(|| std::env::var("GEMMA_FAST_TEST_PIECE").ok().and_then(|v| v.parse().ok())) {
        return (n & !3).max(4);
    }
    let w = (4_194_304 / ni_test.max(1)).clamp(64, 2048);
    w & !3
}

/// The SNP of `bytes` (a `.bed` row) as `AnalyzePlink` forms it into `x`: 0, 1 or 2 copies of
/// the minor allele, a missing genotype replaced by the mean of the others.
fn decode_bed(bytes: &[u8], s: &Shared, x: &mut [f64]) {
    let n_bit = bytes.len() as i32;
    let ni_total = s.ni_total;
    let mut x_mean = 0.0f64;
    let mut n_miss = 0i32;
    let mut ci_total = 0i32;
    let mut ci_test = 0i32;
    for i in 0..n_bit {
        let b = bytes[i as usize];
        for j in 0..4u32 {
            if i == n_bit - 1 && ci_total == ni_total as i32 { break; }
            if s.indicator_idv[ci_total as usize] == 0 { ci_total += 1; continue; }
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
    x_mean /= s.ni_test.wrapping_sub(n_miss as i64 as usize) as f64;
    for v in x.iter_mut().take(s.ni_test) { if *v == -9.0 { *v = x_mean; } }
}

/// `LMM::AnalyzePlink` on the fast path, for every trait of `jobs`. `after` is called after
/// every piece, with the results of its SNPs in each trait's `results`. Returns the minutes
/// spent on `U'X` and on the tests (clock readings for the log).
pub(crate) fn plink(file_bfile: &str, n_snp: usize, s: &Shared, jobs: &mut [Job], after: &mut dyn FnMut(&mut [Job])) -> (f64, f64) {
    let file_bed = format!("{file_bfile}.bed");
    let mut infile = match BedStream::open(&file_bed) {
        Some(f) => f,
        None => enforce_fail("error reading genotype (.bed) file", "src/lmm.cpp", 1713, "AnalyzePlink"),
    };
    let ni_total = s.ni_total;
    let n_bit: i32 = if ni_total % 4 == 0 { (ni_total / 4) as i32 } else { (ni_total / 4 + 1) as i32 };
    for _ in 0..3 { infile.read(); }
    let msize = LMM_BATCH_SIZE;
    let mut times = (0.0, 0.0);
    let mut bytes: Vec<u8> = Vec::new();
    let (mut c, mut t_last) = (0usize, 0usize);
    for t in 0..n_snp { if s.indicator_snp[t] == 0 { continue; } t_last += 1; }
    for t in 0..n_snp {
        if at_pace(t, s.d_pace) || t == n_snp - 1 { progress_bar(t as f64, (n_snp - 1) as f64); }
        if s.indicator_snp[t] == 0 { continue; }
        infile.seekg(t.wrapping_mul(n_bit as i64 as usize).wrapping_add(3));
        for _ in 0..n_bit { bytes.push(infile.read()); }
        c += 1;
        if c % msize == 0 || c == t_last {
            let l = if c % msize == 0 { msize } else { c % msize };
            batch(s, l, &Read::Bed { bytes: &bytes, n_bit: n_bit as usize }, true, jobs, after, &mut times);
            bytes.clear();
        }
    }
    out::endl();
    times
}

/// `LMM::Analyze` (BIMBAM input) on the fast path, for every trait of `jobs`, with the SNPs
/// that `fetch_snp` hands over. See [`plink`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn generic(fetch_snp: &mut dyn FnMut(usize) -> (String, Vec<f64>), gwasnps: &BTreeSet<String>, s: &Shared, jobs: &mut [Job], after: &mut dyn FnMut(&mut [Job])) -> (f64, f64) {
    let process_gwasnps = !gwasnps.is_empty();
    let inds = s.u.size1;
    if inds != s.ni_test { enforce_fail("inds == ni_test", "src/lmm.cpp", 1487, "Analyze"); }
    let ni_test = s.ni_test;
    let mut x = vec![0.0; inds];
    let mut x_miss = vec![0.0; inds];
    let msize = LMM_BATCH_SIZE;
    let mut times = (0.0, 0.0);
    let mut xs: Vec<f64> = Vec::new();
    let mut c = 0usize;
    let num_snps = s.indicator_snp.len();
    if num_snps == 0 { enforce_fail("Zero SNPs to process - data corrupt?", "src/lmm.cpp", 1562, "Analyze"); }
    if num_snps < 50 {
        out::eline(&format!("{num_snps} SNPs"));
        out::eline("**** WARNING: very few SNPs processed");
        // The warning belongs to every job. Save it before in_turn clears
        // the shared capture, even when no SNP survives the filters.
        if out::capturing() {
            let (_, stderr) = out::capture_take();
            for job in jobs.iter_mut() { job.stderr.extend_from_slice(&stderr); }
        }
    }
    let progress_step = if num_snps / 50 > s.d_pace { num_snps / 50 } else { s.d_pace };
    for t in 0..num_snps {
        if at_pace(t, progress_step) || t == num_snps - 1 { progress_bar(t as f64, (num_snps - 1) as f64); }
        if s.indicator_snp[t] == 0 { continue; }
        let (snp, gs) = fetch_snp(t);
        if process_gwasnps && !gwasnps.contains(&snp) { continue; }
        let mut x_total = 0.0;
        let mut pos = 0usize;
        let mut n_miss = 0u32;
        for v in x_miss.iter_mut() { *v = 0.0; }
        for i in 0..s.ni_total {
            if s.indicator_idv[i] == 0 { continue; }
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
        xs.extend_from_slice(&x);
        c += 1;
        if c % msize == 0 {
            batch(s, msize, &Read::Dense(&xs), false, jobs, after, &mut times);
            xs.clear();
        }
    }
    // also with no SNP left over, as the original (which then stops: see `Lmm::analyze`)
    // (the correction `lmm_multiple_20000` of the default mode skips the block without a SNP)
    if c % msize == 0 && crate::changes::on("lmm_multiple_20000") { crate::changes::note("lmm_multiple_20000", c as u64); }
    else { batch(s, c % msize, &Read::Dense(&xs), false, jobs, after, &mut times); }
    progress_bar((num_snps - 1) as f64, (num_snps - 1) as f64);
    out::endl();
    times
}

fn minutes(t: std::time::Instant) -> f64 { t.elapsed().as_secs_f64() / 60.0 }

/// The product and the tests of one batch of `l` SNPs, piece by piece.
#[allow(clippy::too_many_arguments)]
fn batch(s: &Shared, l: usize, read: &Read, plink: bool, jobs: &mut [Job], after: &mut dyn FnMut(&mut [Job]), times: &mut (f64, f64)) {
    let u = s.u;
    // the checks of `utx_batch` and of `fast_dgemm`, for the product of the whole batch
    let (m, k) = (u.size1, u.size1);
    if m == 0 { enforce_fail("M>0", "src/fastblas.cpp", 193, "fast_cblas_dgemm"); }
    if l == 0 { enforce_fail("N>0", "src/fastblas.cpp", 194, "fast_cblas_dgemm"); }
    if k == 0 { enforce_fail("K>0", "src/fastblas.cpp", 195, "fast_cblas_dgemm"); }
    let ni_test = s.ni_test;
    let pw = piece_width(ni_test);
    let wmax = pw.min(l);
    let mut xp = vec![0.0f64; m * wmax];
    let mut utxp = vec![0.0f64; m * wmax];
    let mut x = vec![0.0f64; m];
    for q in (0..l).step_by(pw) {
        let w = pw.min(l - q);
        let t0 = std::time::Instant::now();
        // the columns q..q + w of the original's matrix of genotypes
        for j in 0..w {
            match read {
                Read::Bed { bytes, n_bit } => decode_bed(&bytes[(q + j) * n_bit..(q + j + 1) * n_bit], s, &mut x),
                Read::Dense(xs) => x.copy_from_slice(&xs[(q + j) * ni_test..(q + j + 1) * ni_test]),
            }
            for i in 0..m { xp[i * w + j] = x[i]; }
        }
        crate::par::dgemm(b'T', b'N', m, w, k, 1.0, &u.data, u.tda(), &xp[..m * w], w, 0.0, &mut utxp[..m * w], w);
        times.0 += minutes(t0);
        let t1 = std::time::Instant::now();
        tests(s, &utxp[..m * w], w, plink, jobs);
        times.1 += minutes(t1);
        after(jobs);
    }
}

/// The tests of the `w` SNPs of a piece (`utx`: `ni_test` rows of `w`) for every trait still
/// running.
fn tests(s: &Shared, utx: &[f64], w: usize, plink: bool, jobs: &mut [Job]) {
    let live: Vec<usize> = (0..jobs.len()).filter(|&j| jobs[j].stop.is_none()).collect();
    if live.is_empty() { return; }
    let rows = s.ni_test;
    if crate::changes::on("lmm_sums") {
        // the default mode's route (`improved::lmm1`): trait after trait, its SNPs on the threads
        let column = |i: usize, x: &mut Vec<f64>| { x.clear(); x.extend((0..rows).map(|r| utx[r * w + i])); };
        for &j in &live {
            in_turn(&mut jobs[j], &mut |job: &mut Job| {
                let carry = if plink { Some(&mut job.carry) } else { None };
                let r = crate::improved::lmm1::run(job.lmm, w, s.eval, s.utw, job.uty, &column, carry);
                job.results.extend(r);
            });
        }
        return;
    }
    // traits at a time: each needs its `Uab` and table of fixed lambdas while it is tested
    let wave = (4 * crate::par::threads()).max(1);
    for part in live.chunks(wave) {
        let lmms: Vec<&Lmm> = part.iter().map(|&j| jobs[j].lmm).collect();
        let utys: Vec<&[f64]> = part.iter().map(|&j| jobs[j].uty).collect();
        let uabs: Vec<Mat> = crate::par::map(part.len(), || (), |_, k| {
            let mut uab = Mat::zeros(rows, n_index_of(lmms[k].n_cvt));
            calc_uab(s.utw, utys[k], &mut uab);
            uab
        });
        let tables: Vec<Table> = crate::par::map(part.len(), || (), |_, k| Table::new(lmms[k], s.eval, &uabs[k]));
        let results: Vec<Option<SumStat>> = {
            let (tables, uabs) = (&tables, &uabs);
            crate::par::map(part.len() * w, || (None::<(usize, Eval)>, vec![0.0; rows]), |(ev, x), p| {
                let (k, i) = (p / w, p % w);
                if ev.as_ref().map(|e| e.0) != Some(k) { *ev = Some((k, Eval::new(&tables[k], &uabs[k]))); }
                for (r, v) in x.iter_mut().enumerate() { *v = utx[r * w + i]; }
                let ev = &mut ev.as_mut().unwrap().1;
                crate::par::speculate(|| crate::lmm_fast::snp(lmms[k], ev, s.utw, utys[k], x)).flatten()
            })
        };
        for (k, &j) in part.iter().enumerate() {
            let res = &results[k * w..(k + 1) * w];
            in_turn(&mut jobs[j], &mut |job: &mut Job| take(s, utx, w, plink, job, res, &uabs[k]));
        }
    }
}

/// The tests of one trait for a piece, in its turn: with its own state of GSL's handler, its
/// standard error taken aside while `out::capture` is on, and a stop of GEMMA's caught as the
/// stop of this trait alone in `gemma_fast batch`.
fn in_turn(job: &mut Job, f: &mut dyn FnMut(&mut Job)) {
    crate::lmm::gsl_handler_set(job.gsl_off);
    let outer_notes = crate::changes::notes_swap(std::mem::take(&mut job.notes));
    let trap = crate::debug::trapping();
    let capturing = out::capturing();
    if capturing { out::capture_take(); }
    let r = catch_unwind(AssertUnwindSafe(|| f(&mut *job)));
    if capturing { job.stderr.extend(out::capture_take().1); }
    job.gsl_off = crate::lmm::gsl_handler_state();
    job.notes = crate::changes::notes_swap(outer_notes);
    if let Err(e) = r {
        match e.downcast_ref::<Stop>() {
            Some(st) if trap => { job.stop = Some(*st); job.results.clear(); }
            _ => resume_unwind(e),
        }
    }
}

/// The results of one trait for the SNPs of a piece, in their order: each speculative result
/// taken (merged with the results of the SNP before, for `AnalyzePlink`), or the SNP computed
/// on the plain path where speculation gave none.
fn take(s: &Shared, utx: &[f64], w: usize, plink: bool, job: &mut Job, res: &[Option<SumStat>], uab0: &Mat) {
    let lmm = job.lmm;
    let a_mode = lmm.a_mode;
    let (ni_test, n_cvt) = (lmm.ni_test, lmm.n_cvt);
    let mut uab: Option<Mat> = None;
    let mut x = vec![0.0; s.ni_test];
    let ab = vec![0.0; n_index_of(n_cvt)];
    for (i, r) in res.iter().enumerate() {
        let st = match (r, plink) {
            (Some(sv), false) => *sv,
            (Some(sv), true) => {
                let c = &mut job.carry;
                // what the mode computes replaces the SNP before's; the rest stays
                if a_mode != M_LMM2 { c.beta = sv.beta; c.se = sv.se; }
                if a_mode == M_LMM3 || a_mode == M_LMM4 || a_mode == M_LMM9 { c.p_score = sv.p_score; }
                if a_mode == M_LMM1 || a_mode == M_LMM4 { c.lambda_remle = sv.lambda_remle; c.p_wald = sv.p_wald; }
                if a_mode == M_LMM2 || a_mode == M_LMM4 || a_mode == M_LMM9 { c.lambda_mle = sv.lambda_mle; c.p_lrt = sv.p_lrt; }
                if a_mode != M_LMM3 { c.logl_h1 = sv.logl_h1; }
                *c
            }
            (None, _) => {
                for (r, v) in x.iter_mut().enumerate() { *v = utx[r * w + i]; }
                let uab = uab.get_or_insert_with(|| uab0.clone());
                calc_uab_x(s.utw, job.uty, &x, uab);
                let param1 = FuncParam { calc_null: false, ni_test, n_cvt, eval: s.eval, uab, ab: &ab, e_mode: 0 };
                if plink { lmm.plink_snp(&param1, &mut job.carry); job.carry } else { lmm.bimbam_snp(&param1) }
            }
        };
        job.results.push(st);
    }
}

/// `Lmm::analyze_plink` on the fast path: the one trait of the run.
pub(crate) fn single_plink(lmm: &mut Lmm, u: &Mat, eval: &[f64], utw: &Mat, uty: &[f64]) {
    let (results, times) = {
        let l: &Lmm = lmm;
        let s = Shared { u, eval, utw, indicator_idv: &l.indicator_idv, indicator_snp: &l.indicator_snp, ni_total: l.ni_total, ni_test: l.ni_test, d_pace: l.d_pace };
        let mut jobs = [Job::new(l, uty, crate::lmm::gsl_handler_state())];
        let times = plink(&l.file_bfile, l.snp_info.len(), &s, &mut jobs, &mut |_| {});
        let [job] = jobs;
        crate::changes::note_all(&job.notes);
        (job.results, times)
    };
    lmm.sum_stat.extend(results);
    lmm.time_utx += times.0;
    lmm.time_opt += times.1;
}

/// `Lmm::analyze` on the fast path: the one trait of the run.
#[allow(clippy::too_many_arguments)]
pub(crate) fn single_generic(lmm: &mut Lmm, fetch_snp: &mut dyn FnMut(usize) -> (String, Vec<f64>), u: &Mat, eval: &[f64], utw: &Mat, uty: &[f64], gwasnps: &BTreeSet<String>) {
    let (results, times) = {
        let l: &Lmm = lmm;
        let s = Shared { u, eval, utw, indicator_idv: &l.indicator_idv, indicator_snp: &l.indicator_snp, ni_total: l.ni_total, ni_test: l.ni_test, d_pace: l.d_pace };
        let mut jobs = [Job::new(l, uty, crate::lmm::gsl_handler_state())];
        // the results of every piece go to the run's list as they come: the original's
        // stop after the last SNP (see `Lmm::analyze`) comes after all of them
        let times = generic(fetch_snp, gwasnps, &s, &mut jobs, &mut |_| {});
        let [job] = jobs;
        crate::changes::note_all(&job.notes);
        (job.results, times)
    };
    lmm.sum_stat.extend(results);
    lmm.time_utx += times.0;
    lmm.time_opt += times.1;
}
