// SPDX-License-Identifier: GPL-3.0-or-later
//! `gemma_fast batch`: the tests of the linear mixed model (`-lmm 1` to `4`, `9`) for many
//! phenotype columns of one data set, each written as the run of GEMMA for that column alone
//! writes it. Not GEMMA's.
//!
//! A job is the run `gemma_fast <options> -n <column> -o <job>`; its files
//! (`<outdir>/<job>.assoc.txt`, `<outdir>/<job>.log.txt`) are byte for byte that run's. What
//! the jobs share is done once:
//!
//! * The individuals of a job are those with its phenotype and every covariate; jobs whose
//!   individuals (and so covariates) are the same form a group. A group makes one pass over
//!   the genotype file for the SNP filters, reads the relationship matrix, decomposes it and
//!   rotates the covariates once, and reads and rotates the genotypes once for all its jobs
//!   (`lmm_stream.rs`). A job with a pattern of missing values of its own is a group of one.
//! * A job's own work: its phenotype, `U'y`, the null model, and its tests, which run on
//!   several threads together with those of the other jobs of its group.
//!
//! Where the run of a job would stop (GEMMA's checks, an error of GSL, an error in its files),
//! the job is marked with the exit status and message of that run and has no files, as the run
//! would leave none; the other jobs go on. A stop in what a group shares stops each job of the
//! group. `<outdir>/<prefix>.jobs.tsv` has a row per job.
use crate::debug::{self, Stop};
use crate::gemma::{assign, lmm_null_model, print_header, write_log};
use crate::lmm::{self, Lmm};
use crate::lmm_stream::{self, Job, Shared};
use crate::mathfunc::{calc_utx, center_matrix, safe_sqrt};
use crate::out;
use crate::param::{GenoPass, Param, SharedPass};
use crate::types::Mat;
use std::collections::BTreeMap;
use std::io::Write;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

const USAGE: &str = "\
usage: gemma_fast batch <options of one run of GEMMA> (--traits LIST | --jobs FILE) [-o PREFIX]

  Runs `gemma_fast <options> -n <column> -o <job>` for every job, and writes each job's
  files as that run writes them. The options are those of one run of the linear mixed model
  (-lmm 1, 2, 3, 4 or 9, one phenotype column per job), without -n.

  --traits LIST  phenotype columns, as 1-100,105,110-120; job names PREFIX_<column>
  --jobs FILE    a table with a header and the columns job_id and n (tab-separated)
  -o PREFIX      the name of the table of jobs, PREFIX.jobs.tsv (default: result)
  -outdir DIR    as in GEMMA (default: ./output/)

  Exit status: 0 every job ended as its run ends with 0; 1 some job did not (see the table);
  2 the command line or the list of jobs is wrong, or the analysis is not one batch runs.
";

/// How a job ended.
#[derive(Clone, Debug)]
struct Ended { status: i32, message: String, warnings: usize }

/// What a job has after its files were read.
struct Ready {
    par: Param,
    y: Vec<f64>,
    /// What the corrections of the default mode did while the job's files were read.
    notes: crate::changes::Notes,
}

struct JobRow {
    id: String,
    column: String,
    group: usize,
    group_size: usize,
    ni_test: usize,
    n_cvt: usize,
    ns_test: usize,
    end: Option<Ended>,
    warnings: usize,
}

fn usage_error(msg: &str) -> i32 {
    out::err_line(&format!("gemma_fast batch: {msg}"));
    out::err_text(USAGE);
    2
}

/// The columns of `--traits`.
fn parse_traits(list: &str) -> Option<Vec<usize>> {
    let mut v = Vec::new();
    for part in list.split(',') {
        let part = part.trim();
        if let Some((a, b)) = part.split_once('-') {
            let (a, b): (usize, usize) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
            if a == 0 || b < a { return None; }
            v.extend(a..=b);
        } else {
            let a: usize = part.parse().ok()?;
            if a == 0 { return None; }
            v.push(a);
        }
    }
    if v.is_empty() { None } else { Some(v) }
}

fn parse_jobs_file(path: &str) -> Result<Vec<(String, String)>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<&str> = lines.next().ok_or(format!("{path} is empty"))?.split('\t').map(|s| s.trim()).collect();
    let ci = header.iter().position(|&h| h == "job_id").ok_or(format!("{path} has no column job_id"))?;
    let cn = header.iter().position(|&h| h == "n").ok_or(format!("{path} has no column n"))?;
    let mut jobs = Vec::new();
    for (k, l) in lines.enumerate() {
        let f: Vec<&str> = l.split('\t').map(|s| s.trim()).collect();
        let (id, n) = (f.get(ci).copied().unwrap_or(""), f.get(cn).copied().unwrap_or(""));
        match n.parse::<usize>() {
            Ok(c) if c >= 1 => jobs.push((id.to_string(), c.to_string())),
            _ => return Err(format!("{path}, row {}: n must be a phenotype column, a whole number of at least 1, and is '{n}'", k + 2)),
        }
    }
    Ok(jobs)
}

/// The first line of what a job wrote that says why it stopped.
fn message_of(stdout: &[u8], stderr: &[u8]) -> String {
    let text = format!("{}\n{}", String::from_utf8_lossy(stderr), String::from_utf8_lossy(stdout));
    let pick = |l: &&str| {
        let t = l.trim();
        t.to_ascii_lowercase().contains("error") || t.contains("FAILED") || t.starts_with("gemma_fast:") || t.contains("not ported") || t.contains("undefined")
    };
    text.lines().find(pick).map(|l| l.trim().to_string()).unwrap_or_default()
}

fn count_warnings(stderr: &[u8]) -> usize {
    String::from_utf8_lossy(stderr).lines().filter(|l| l.contains("WARNING")).count()
}

thread_local! {
    /// The warnings of the last call of `guarded`.
    static LAST_WARNINGS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The warnings that the last call of `guarded` caught on standard error.
fn last_warnings() -> usize { LAST_WARNINGS.with(|c| c.get()) }

/// `f()` with GEMMA's stops caught: `Err` with the exit status of the run and what it wrote.
fn guarded<R>(f: impl FnOnce() -> Result<R, i32>) -> Result<R, Ended> {
    let r = catch_unwind(AssertUnwindSafe(f));
    let (o, e) = out::capture_take();
    let warnings = count_warnings(&e);
    LAST_WARNINGS.with(|c| c.set(warnings));
    match r {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(status)) => Err(Ended { status, message: message_of(&o, &e), warnings }),
        Err(p) => match p.downcast_ref::<Stop>() {
            Some(s) => Err(Ended { status: s.status, message: message_of(&o, &e), warnings }),
            None => {
                let what = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                Err(Ended { status: 101, message: format!("gemma_fast: internal error: {what}"), warnings })
            }
        },
    }
}

/// What `main` does for one run up to and including the reading of the files
/// (`Assign`, `CheckParam`, `ReadFiles`, `CheckData`), with the pass over the genotype file
/// made as `pass` says. `Err` holds the exit status of the run.
fn read_job(argv: &[String], pass: &mut GenoPass) -> Result<Param, i32> {
    out::reset();
    lmm::gsl_handler_reset();
    let _ = crate::changes::notes_take();
    let mut par = Param::new();
    assign(argv, &mut par);
    if std::fs::File::open(&par.path_out).is_err() {
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut d = std::fs::DirBuilder::new();
        #[cfg(unix)]
        { use std::os::unix::fs::DirBuilderExt; d.mode(0o744); }
        let _ = d.create(&par.path_out);
    }
    if !debug::is_quiet_mode() { print_header(); }
    if par.error { return Err(1); }
    if debug::is_quiet_mode() { out::silence(); }
    par.check_param();
    if par.error { return Err(1); }
    out::line("Reading Files ... ");
    par.read_files_with(pass);
    if par.error {
        out::line("error! fail to read files. ");
        return Err(1);
    }
    par.check_data();
    if par.error {
        out::line("error! fail to check data. ");
        return Err(1);
    }
    Ok(par)
}

/// The covariates and the one phenotype of a job, as `BatchRun` copies them.
fn cvt_phen(par: &Param) -> (Mat, Vec<f64>) {
    let mut y = Mat::zeros(par.ni_test, par.n_ph);
    let mut w = Mat::zeros(y.size1, par.n_cvt);
    par.copy_cvt_phen(&mut w, &mut y, 0);
    let yc = y.col(0);
    (w, yc)
}

/// What a group shares after its files: the eigenvectors and eigenvalues, `trace_G`, `U'W`.
struct Decomposed { u: Mat, eval: Vec<f64>, trace_g: f64, time_eigen: f64, utw: Mat }

/// `BatchRun` from the relationship matrix to `UtW`, for the job `par` (the group's first).
fn decompose(par: &mut Param, w: &Mat) -> Result<Decomposed, i32> {
    let n = par.ni_test;
    let mut u = Mat::zeros(n, n);
    let mut eval = vec![0.0f64; n];
    let mut time_eigen = 0.0;
    let trace_g;
    if !par.file_kin.is_empty() {
        let mut g = Mat::zeros(n, n);
        let mut weight = vec![0.0f64; n];
        crate::io::read_file_kin(&par.file_kin, &par.indicator_idv, &par.mapID2num, par.k_mode as i64 as usize, &mut g);
        if par.error {
            out::line("error! fail to read kinship/relatedness file. ");
            return Err(1);
        }
        center_matrix(&mut g);
        if !par.file_weight.is_empty() {
            par.copy_weight(&mut weight);
            for i in 0..g.size1 {
                let wi = weight[i];
                for j in i..g.size2 {
                    let wj = weight[j];
                    let mut d = g.get(i, j);
                    if wi <= 0.0 || wj <= 0.0 { d = 0.0; } else { d /= safe_sqrt(wi * wj); }
                    g.set(i, j, d);
                    if j != i { g.set(j, i, d); }
                }
            }
        }
        out::line("Start Eigen-Decomposition...");
        let t = Instant::now();
        trace_g = crate::eigenlib::eigen_decomp_zeroed(&mut g, &mut u, &mut eval, 0);
        if !par.file_weight.is_empty() {
            for i in 0..u.size1 {
                let mut wi = weight[i];
                if wi <= 0.0 { wi = 0.0; } else { wi = safe_sqrt(wi); }
                for x in u.row_mut(i) { *x *= wi; }
            }
        }
        time_eigen = t.elapsed().as_secs_f64() / 60.0;
    } else {
        crate::io::read_file_eigen_u(&par.file_ku, &mut par.error, &mut u);
        if par.error {
            out::line("error! fail to read the U file. ");
            return Err(1);
        }
        crate::io::read_file_eigen_d(&par.file_kd, &mut par.error, &mut eval);
        if par.error {
            out::line("error! fail to read the D file. ");
            return Err(1);
        }
        let mut t = 0.0;
        for x in eval.iter_mut() {
            if *x < 1e-10 { *x = 0.0; }
            t += *x;
        }
        trace_g = t / eval.len() as f64;
    }
    let mut utw = Mat::zeros(n, w.size2);
    calc_utx(&u, w, &mut utw);
    Ok(Decomposed { u, eval, trace_g, time_eigen, utw })
}

/// The `Lmm` of a job, as `lmm_analyze` makes it, without the vectors of the file (the group
/// holds those once).
fn lmm_of(par: &Param) -> Lmm {
    Lmm {
        a_mode: par.a_mode as i32,
        d_pace: par.d_pace,
        file_bfile: par.file_bfile.clone(),
        file_geno: par.file_geno.clone(),
        file_out: par.file_out.clone(),
        path_out: par.path_out.clone(),
        file_gene: String::new(),
        l_min: par.l_min,
        l_max: par.l_max,
        n_region: par.n_region,
        l_mle_null: par.l_mle_null,
        logl_mle_h0: par.logl_mle_H0,
        ni_total: par.ni_total,
        ni_test: par.ni_test,
        ns_total: par.ns_total,
        ns_test: par.ns_test,
        ng_total: 0,
        ng_test: 0,
        n_cvt: par.n_cvt,
        time_utx: 0.0,
        time_opt: 0.0,
        indicator_idv: Vec::new(),
        indicator_snp: Vec::new(),
        snp_info: Vec::new(),
        set_gwa_snps: Default::default(),
        sum_stat: Vec::new(),
    }
}

/// GEMMA's log counts SNPs before the chromosome selection. The batch table
/// counts the SNPs in the association file. Count once per group.
fn tested_snps(par: &Param, info: &[crate::types::SnpInfo]) -> usize {
    if par.setGWASnps.is_empty() { return par.ns_test; }
    info.iter().zip(&par.indicator_snp)
        .filter(|(snp, pass)| **pass != 0 && par.setGWASnps.contains(&snp.rs_number)).count()
}

/// An output error invalidates the pair, including a table already written when
/// the log fails. Never remove a directory, special file or link.
pub(crate) fn discard_outputs(name: &str) {
    let Some(base) = name.strip_suffix(".assoc.txt").or_else(|| name.strip_suffix(".log.txt")) else { return };
    for ext in ["assoc.txt", "log.txt"] {
        let path = format!("{base}.{ext}");
        if std::fs::symlink_metadata(&path).is_ok_and(|m| m.is_file()) {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub(crate) fn output_error(name: &str, e: &std::io::Error) -> ! {
    discard_outputs(name);
    debug::stop(&format!("error writing file: {name} ({e})"));
}

/// The table of results of a job, written as its results come, under another name until the
/// job has ended.
struct Assoc { part: String, file: String, w: Option<std::io::BufWriter<std::fs::File>>, opened: bool, err: Option<std::io::Error> }

impl Assoc {
    fn open(par: &Param, job: usize) -> Assoc {
        let file = format!("{}/{}.assoc.txt", par.path_out, par.file_out);
        // A legal final name can already be at the filesystem's length limit.
        // Keep the temporary name short and never truncate another run's file.
        let part = format!("{}/.gemma_fast-{}-{job}.part", par.path_out, std::process::id());
        let (w, err) = match std::fs::File::create_new(&part) {
            Ok(f) => (Some(std::io::BufWriter::new(f)), None),
            Err(e) => (None, Some(e)),
        };
        let mut a = Assoc { part, file, opened: w.is_some(), w, err };
        let mut s = String::from(lmm::ASSOC_SNP_HEADER);
        lmm::assoc_common_header(par.a_mode as i32, &mut s);
        a.write(s.as_bytes());
        a
    }
    /// A write that fails is the last, as with the stream of the job's own run.
    fn write(&mut self, b: &[u8]) {
        let Some(w) = self.w.as_mut() else { return };
        if let Err(e) = w.write_all(b) {
            if let Some(w) = self.w.take() { let _ = w.into_parts(); }
            self.err = Some(e);
        }
    }
    /// A failed open or rename leaves no usable result in either mode. Where a
    /// write failed after opening: the part that was written in place and no word, as
    /// the run of the job leaves it in the exact mode; in the default mode the end of the
    /// job (`output_truncated`).
    fn finish(mut self) {
        if !self.opened { output_error(&self.file, self.err.as_ref().unwrap()); }
        if let Some(mut w) = self.w.take() {
            if let Err(e) = w.flush() { let _ = w.into_parts(); self.err = Some(e); }
        }
        if let Some(e) = self.err.take() {
            if crate::changes::on("output_truncated") { crate::outfile::stop(&self.file, &e, &self.part); }
        }
        if let Err(e) = std::fs::rename(&self.part, &self.file) {
            let _ = std::fs::remove_file(&self.part);
            output_error(&self.file, &e);
        }
    }
    fn discard(mut self) {
        self.w = None;
        if self.opened { let _ = std::fs::remove_file(&self.part); }
    }
}

/// `gemma_fast batch ...`; `argv[1]` is `batch`. The value is the exit status.
pub fn main(argv: &[String]) -> i32 {
    let mut opts: Vec<String> = Vec::new();
    let (mut traits, mut jobs_file, mut prefix): (Option<String>, Option<String>, Option<String>) = (None, None, None);
    let mut i = 2;
    while i < argv.len() {
        let a = argv[i].as_str();
        let mut take = |name: &str, slot: &mut Option<String>| -> Result<(), i32> {
            if slot.is_some() { return Err(usage_error(&format!("{name} is given twice"))); }
            match argv.get(i + 1) {
                Some(v) => { *slot = Some(v.clone()); i += 1; Ok(()) }
                None => Err(usage_error(&format!("{name} wants a value"))),
            }
        };
        let r = match a {
            "-h" | "--help" => { out::own(USAGE); return 0; }
            "--traits" => take("--traits", &mut traits),
            "--jobs" => take("--jobs", &mut jobs_file),
            "-o" => take("-o", &mut prefix),
            "-n" => Err(usage_error("-n is set by each job (--traits or --jobs)")),
            _ => { opts.push(argv[i].clone()); Ok(()) }
        };
        if let Err(s) = r { return s; }
        i += 1;
    }
    let prefix = prefix.unwrap_or_else(|| "result".to_string());
    let jobs: Vec<(String, String)> = match (&traits, &jobs_file) {
        (Some(_), Some(_)) => return usage_error("give --traits or --jobs, not both"),
        (None, None) => return usage_error("give --traits or --jobs"),
        (Some(t), None) => match parse_traits(t) {
            Some(cols) => cols.iter().map(|c| (format!("{prefix}_{c}"), c.to_string())).collect(),
            None => return usage_error(&format!("--traits must be a list of columns such as 1-10,12, and is '{t}'")),
        },
        (None, Some(f)) => match parse_jobs_file(f) { Ok(j) => j, Err(e) => return usage_error(&e) },
    };
    if jobs.is_empty() { return usage_error("there is no job"); }
    {
        let mut seen = std::collections::BTreeSet::new();
        for (id, _) in &jobs {
            if id.is_empty() || id.starts_with('-') || id.contains(std::path::is_separator) || id.chars().any(|c| c.is_whitespace()) {
                return usage_error(&format!("'{id}' cannot be the name of a job (it is part of file names)"));
            }
            if !seen.insert(id.clone()) { return usage_error(&format!("the job {id} is given twice")); }
        }
    }
    let job_argv = |k: usize| -> Vec<String> {
        let mut v = vec![argv[0].clone()];
        v.extend(opts.iter().cloned());
        v.extend(["-n".to_string(), jobs[k].1.clone(), "-o".to_string(), jobs[k].0.clone()]);
        v
    };

    debug::set_trap(true);
    out::capture(true);

    // the analysis: what the options ask for
    let mut probe = Param::new();
    let mut probe_argv = vec![argv[0].clone()];
    probe_argv.extend(opts.iter().cloned());
    let probed = guarded(|| { assign(&probe_argv, &mut probe); Ok(()) });
    if let Err(e) = probed {
        out::capture(false);
        out::err_line(&e.message);
        return if e.status == 0 { 2 } else { e.status };
    }
    if ![1, 2, 3, 4, 9].contains(&probe.a_mode) {
        out::capture(false);
        return usage_error("batch runs the tests of the linear mixed model (-lmm 1, 2, 3, 4 or 9) with a relationship matrix (-k, or -d and -u)");
    }
    let path_out = probe.path_out.clone();
    let quiet = debug::is_quiet_mode();
    let progress = |s: &str| if !quiet { out::err_line(&format!("gemma_fast batch: {s}")); };

    let t_all = Instant::now();
    let mut rows: Vec<JobRow> = jobs.iter().map(|(id, c)| JobRow { id: id.clone(), column: c.clone(), group: 0, group_size: 0, ni_test: 0, n_cvt: 0, ns_test: 0, end: None, warnings: 0 }).collect();

    if crate::par::plain() {
        // the plain path: each job as its own run, one after the other
        for (k, row) in rows.iter_mut().enumerate() {
            row.group = k + 1;
            row.group_size = 1;
            let r = guarded(|| {
                out::reset();
                lmm::gsl_handler_reset();
                let _ = crate::changes::notes_take();
                let args = job_argv(k);
                let par = crate::gemma::analyze(&args)?;
                row.ni_test = par.ni_test;
                row.n_cvt = par.n_cvt;
                row.ns_test = tested_snps(&par, &par.snpInfo);
                write_log(&args, &par);
                Ok(())
            });
            row.warnings = last_warnings();
            if let Err(e) = r { row.end = Some(e); }
        }
        return finish(&rows, &path_out, &prefix, quiet, t_all);
    }

    // which jobs share their individuals and covariates: their files read without the pass
    // over the genotypes
    type Key = (Vec<i32>, Vec<u64>, Vec<u64>);
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut by_key: BTreeMap<Key, usize> = BTreeMap::new();
    for k in 0..jobs.len() {
        let mut pass = GenoPass::Skip { seen: None };
        let r = guarded(|| { let p = read_job(&job_argv(k), &mut pass)?; Ok(cvt_phen(&p).0) });
        match (r, pass) {
            (Ok(w), GenoPass::Skip { seen: Some((idv, wb)) }) => {
                let key: Key = (idv, wb, w.data.iter().map(|x| x.to_bits()).chain([w.size1 as u64, w.size2 as u64]).collect());
                let g = *by_key.entry(key).or_insert_with(|| { groups.push(Vec::new()); groups.len() - 1 });
                groups[g].push(k);
            }
            (Ok(_), _) => { groups.push(vec![k]); }
            (Err(e), _) => { rows[k].warnings = e.warnings; rows[k].end = Some(e); }
        }
    }
    progress(&format!("{} jobs, {} groups of jobs with the same individuals", jobs.len(), groups.len()));

    for (gi, members) in groups.iter().enumerate() {
        let t_group = Instant::now();
        for &k in members { rows[k].group = gi + 1; rows[k].group_size = members.len(); }
        // the files of each job, with one pass over the genotypes for the group
        let mut pass = GenoPass::Shared { kept: None };
        let mut ready: Vec<(usize, Ready)> = Vec::new();
        let mut lead: Option<(Param, Mat)> = None;
        for &k in members {
            match guarded(|| read_job(&job_argv(k), &mut pass)) {
                Ok(mut par) => {
                    rows[k].warnings += last_warnings();
                    let (w, y) = cvt_phen(&par);
                    rows[k].ni_test = par.ni_test;
                    rows[k].n_cvt = par.n_cvt;
                    if lead.is_none() { lead = Some((par.clone(), w)); }
                    slim(&mut par);
                    ready.push((k, Ready { par, y, notes: crate::changes::notes_take() }));
                }
                Err(e) => { rows[k].warnings += e.warnings; rows[k].end = Some(e); }
            }
        }
        let (Some((mut lead_par, w)), GenoPass::Shared { kept: Some(kept) }) = (lead, pass) else { continue };
        let kept: SharedPass = kept;
        let ns_test = tested_snps(&lead_par, &kept.snp_info);
        for (k, _) in &ready { rows[*k].ns_test = ns_test; }
        // the relationship matrix, its decomposition, U'W
        let _ = crate::changes::notes_take();
        let dec = guarded(|| decompose(&mut lead_par, &w));
        for (k, _) in &ready { rows[*k].warnings += last_warnings(); }
        // what a correction did in what the group shares is in the log of every job
        let shared_notes = crate::changes::notes_take();
        for (_, r) in ready.iter_mut() { crate::changes::merge(&mut r.notes, &shared_notes); }
        let dec = match dec {
            Ok(d) => d,
            Err(e) => {
                for (k, _) in &ready { rows[*k].end = Some(e.clone()); }
                continue;
            }
        };
        progress(&format!("group {} of {}: {} jobs, {} individuals, {} SNPs", gi + 1, groups.len(), ready.len(), lead_par.ni_test, ns_test));
        // U'y of every job, on several threads (one product per job, as each run makes it)
        let utys: Vec<Vec<f64>> = crate::par::map(ready.len(), || (), |_, j| {
            let y = &ready[j].1.y;
            let ym = Mat { size1: y.len(), size2: 1, data: y.clone() };
            let mut uty = Mat::zeros(y.len(), 1);
            calc_utx(&dec.u, &ym, &mut uty);
            uty.data
        });
        // the null model of every job, in turn
        let mut live: Vec<(usize, Param, lmm::GslHandler)> = Vec::new();
        let mut live_notes: Vec<crate::changes::Notes> = Vec::new();
        let mut live_uty: Vec<Vec<f64>> = Vec::new();
        for ((k, r), uty) in ready.into_iter().zip(utys) {
            let mut par = r.par;
            let mut notes = r.notes;
            par.trace_G = dec.trace_g;
            par.time_eigen = dec.time_eigen;
            let res = guarded(|| {
                lmm::gsl_handler_reset();
                let _ = crate::changes::notes_take();
                let mut b = Mat::zeros(1, par.n_cvt);
                let mut se_b = Mat::zeros(1, par.n_cvt);
                lmm_null_model(&mut par, &dec.eval, &dec.utw, &uty, &mut b, &mut se_b);
                par.print_summary();
                Ok(lmm::gsl_handler_state())
            });
            match res {
                Ok(off) => {
                    rows[k].warnings += last_warnings();
                    crate::changes::merge(&mut notes, &crate::changes::notes_take());
                    live.push((k, par, off));
                    live_uty.push(uty);
                    live_notes.push(notes);
                }
                Err(e) => { rows[k].warnings += e.warnings; rows[k].end = Some(e); }
            }
        }
        if live.is_empty() { continue; }
        // the tests, for all jobs of the group at once
        let lmms: Vec<Lmm> = live.iter().map(|(_, p, _)| lmm_of(p)).collect();
        let mut assocs: Vec<Option<Assoc>> = live.iter().map(|(k, p, _)| Some(Assoc::open(p, *k))).collect();
        let mut sjobs: Vec<Job> = live.iter().zip(&lmms).zip(&live_uty).map(|(((_, _, off), l), uty)| Job::new(l, uty, *off)).collect();
        for (job, notes) in sjobs.iter_mut().zip(live_notes) { job.notes = notes; }
        let _ = crate::changes::notes_take();
        let gwasnps = lead_par.setGWASnps.clone();
        let a_mode = lead_par.a_mode as i32;
        let s = Shared {
            u: &dec.u, eval: &dec.eval, utw: &dec.utw, indicator_idv: &lead_par.indicator_idv, indicator_snp: &kept.indicator_snp,
            ni_total: lead_par.ni_total, ni_test: lead_par.ni_test, d_pace: lead_par.d_pace,
        };
        // the rows of the table: the SNPs that pass, in order (and with -loco only those of
        // the chromosome, for a BIMBAM file), as `WriteFiles` pairs them with the results
        let snp_info = &kept.snp_info;
        let mut cursor = 0usize;
        let mut write_piece = |jobs: &mut [Job]| {
            let _ = out::capture_take();
            let n_new = jobs.iter().filter(|j| j.stop.is_none()).map(|j| j.results.len()).max().unwrap_or(0);
            if n_new == 0 { return; }
            // the SNP columns of the next rows, once for all jobs
            let mut prefixes: Vec<String> = Vec::with_capacity(n_new);
            while prefixes.len() < n_new && cursor < snp_info.len() {
                let i = cursor;
                cursor += 1;
                if kept.indicator_snp[i] == 0 { continue; }
                if !gwasnps.is_empty() && !gwasnps.contains(&snp_info[i].rs_number) { continue; }
                let mut p = String::new();
                lmm::assoc_snp(&mut p, &snp_info[i]);
                prefixes.push(p);
            }
            let texts: Vec<Option<Vec<u8>>> = crate::par::map(jobs.len(), || String::new(), |s, j| {
                if jobs[j].stop.is_some() { return None; }
                let mut b = Vec::new();
                for (p, st) in prefixes.iter().zip(&jobs[j].results) {
                    s.clear();
                    s.push_str(p);
                    lmm::assoc_sumstats(a_mode, s, st);
                    b.extend_from_slice(s.as_bytes());
                }
                Some(b)
            });
            for (j, t) in texts.into_iter().enumerate() {
                if let (Some(t), Some(a)) = (t, assocs[j].as_mut()) { a.write(&t); }
                jobs[j].results.clear();
                if jobs[j].stop.is_some() { if let Some(a) = assocs[j].take() { a.discard(); } }
            }
        };
        let run = guarded(|| {
            let times = if !lead_par.file_bfile.is_empty() {
                lmm_stream::plink(&lead_par.file_bfile, snp_info.len(), &s, &mut sjobs, &mut write_piece)
            } else {
                let mut r = crate::io::open_igz_reader(&lead_par.file_geno);
                let mut fetch = lmm::bimbam_fetcher(&mut r, lead_par.file_geno.clone(), lead_par.ni_total);
                lmm_stream::generic(&mut fetch, &gwasnps, &s, &mut sjobs, &mut write_piece)
            };
            Ok(times)
        });
        drop(write_piece);
        // what a correction did in what the jobs share (the reading, the last block)
        let shared_notes = crate::changes::notes_take();
        for job in sjobs.iter_mut() { crate::changes::merge(&mut job.notes, &shared_notes); }
        let times = match run {
            Ok(t) => t,
            Err(e) => {
                // a stop in what the jobs share: every job still running ends with it
                for (j, (k, _, _)) in live.iter().enumerate() {
                    if sjobs[j].stop.is_none() { rows[*k].end = Some(e.clone()); }
                }
                (0.0, 0.0)
            }
        };
        for (j, (k, par, _)) in live.iter_mut().enumerate() {
            let job = &sjobs[j];
            rows[*k].warnings += count_warnings(&job.stderr);
            if let Some(st) = job.stop {
                if rows[*k].end.is_none() {
                    rows[*k].end = Some(Ended { status: st.status, message: message_of(&[], &job.stderr), warnings: 0 });
                }
                if let Some(a) = assocs[j].take() { a.discard(); }
                continue;
            }
            if rows[*k].end.is_some() { if let Some(a) = assocs[j].take() { a.discard(); } continue; }
            // `WriteFiles`, then the log, as the run of the job writes them
            let fin = guarded(|| {
                out::reset();
                if let Some(a) = assocs[j].take() { a.finish(); }
                par.time_UtX = times.0;
                par.time_opt = times.1;
                par.time_total = t_group.elapsed().as_secs_f64() / 60.0;
                let _ = crate::changes::notes_swap(job.notes.clone());
                write_log(&job_argv(*k), par);
                Ok(())
            });
            rows[*k].warnings += last_warnings();
            if let Err(e) = fin { rows[*k].end = Some(e); }
        }
    }
    finish(&rows, &path_out, &prefix, quiet, t_all)
}

/// The table of jobs, and the exit status of the batch.
fn finish(rows: &[JobRow], path_out: &str, prefix: &str, quiet: bool, t_all: Instant) -> i32 {
    let _ = crate::changes::notes_take();
    let _ = out::capture_take();
    out::capture(false);
    debug::set_trap(false);
    let mut t = String::from("job_id\tn\tstatus\texit\tgroup\tgroup_size\tni_test\tn_cvt\tns_test\twarnings\tmessage\n");
    let mut failed = 0usize;
    for r in rows {
        let (status, exit, msg) = match &r.end {
            None => ("ok", 0, String::new()),
            Some(e) => { failed += 1; ("error", e.status, e.message.replace(['\t', '\n'], " ")) }
        };
        t.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", r.id, r.column, status, exit, r.group, r.group_size, r.ni_test, r.n_cvt, r.ns_test, r.warnings, msg));
    }
    let table = format!("{}/{}.jobs.tsv", path_out, prefix);
    if std::fs::write(&table, t).is_err() {
        out::err_line(&format!("gemma_fast batch: cannot write {table}"));
        return 2;
    }
    if !quiet { out::err_line(&format!("gemma_fast batch: {} jobs, {} ended with an error; {} ({:.1} s)", rows.len(), failed, table, t_all.elapsed().as_secs_f64())); }
    if failed > 0 { 1 } else { 0 }
}

/// A job's parameters without what the group holds once (the SNPs, the tables read).
fn slim(par: &mut Param) {
    par.snpInfo = Vec::new();
    par.indicator_snp = Vec::new();
    par.pheno = Vec::new();
    par.cvt = Vec::new();
    par.indicator_pheno = Vec::new();
    par.indicator_cvt = Vec::new();
    par.indicator_cvt_ghost = Vec::new();
    par.mapID2num = BTreeMap::new();
    par.mapRS2chr = BTreeMap::new();
    par.mapRS2bp = BTreeMap::new();
    par.mapRS2cM = BTreeMap::new();
    par.setSnps = Default::default();
    par.setKSnps = Default::default();
    par.setGWASnps = Default::default();
}
