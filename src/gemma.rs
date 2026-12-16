// SPDX-License-Identifier: GPL-3.0-or-later
//! gemma.cpp of GEMMA 0.98.5: the command line (`GEMMA::Assign`), the run of an analysis
//! (`GEMMA::BatchRun`) and the log (`GEMMA::WriteLog`).
//!
//! `BatchRun` is followed for the relationship matrix (`-gk`), the eigendecomposition
//! (`-eigen`) and the set-up of the association tests (`-lmm`, `-lm`) up to where the
//! original enters its classes `LMM`, `MVLMM` and `LM`; those entries are the four
//! functions at the end of this file.
use crate::cstr::{atof, atoi, atol};
use crate::debug::{self, info_msg, not_ported};
use crate::eigenlib::eigen_decomp_zeroed;
use crate::io;
use crate::{lm, lmm, mvlmm};
use crate::mathfunc::{calc_utx, center_matrix, safe_sqrt};
use crate::out;
use crate::param::*;
use crate::types::Mat;
use std::collections::BTreeSet;
use std::time::Instant;

pub const GEMMA_VERSION: &str = "0.98.5";
pub const GEMMA_DATE: &str = "2021-08-25";
pub const GEMMA_YEAR: &str = "2021";

/// `GEMMA::PrintHeader`
pub fn print_header() {
    out::line(&format!("GEMMA {GEMMA_VERSION} ({GEMMA_DATE}) by Xiang Zhou, Pjotr Prins and team (C) 2012-{GEMMA_YEAR}"));
}

/// `GEMMA::PrintLicense`: the text the original prints.
pub fn print_license() {
    out::put(include_str!("help/license.txt"));
    out::flush();
}

/// `GEMMA::PrintHelp(option)`: the text the original prints, which describes the original:
/// what of it this program does not hold is in the README.
pub fn print_help(option: i32) {
    let text = match option {
        0 => include_str!("help/h0.txt"),
        1 => include_str!("help/h1.txt"),
        2 => include_str!("help/h2.txt"),
        3 => include_str!("help/h3.txt"),
        4 => include_str!("help/h4.txt"),
        5 => include_str!("help/h5.txt"),
        6 => include_str!("help/h6.txt"),
        7 => include_str!("help/h7.txt"),
        8 => include_str!("help/h8.txt"),
        9 => include_str!("help/h9.txt"),
        10 => include_str!("help/h10.txt"),
        11 => include_str!("help/h11.txt"),
        12 => include_str!("help/h12.txt"),
        13 => include_str!("help/h13.txt"),
        14 => include_str!("help/h14.txt"),
        _ => include_str!("help/h99.txt"),
    };
    out::put(text);
    out::flush();
}

/// The options of GEMMA that take a value and belong to parts that are not ported.
const NOT_PORTED_WITH_VALUE: &[&str] = &[
    "-mbfile", "--mbfile", "-mb", "-mg", "-gxe", "-wsnp", "-wcat", "-mk", "-cat", "-mcat", "-catc", "-mcatc", "-beta", "-bf",
    "-hyp", "-cor", "-study", "-ref", "-mstudy", "-mref", "-epm", "-en", "-ebv", "-emu", "-mu", "-gene", "-r", "-gs", "-gq",
    "-gw", "-sample", "-calccor", "-vc", "-ci", "-pve", "-blocks", "-bslmm", "-hmin", "-hmax", "-rmin", "-rmax", "-pmin",
    "-pmax", "-smin", "-smax", "-gmean", "-hscale", "-rscale", "-pscale", "-w", "-s", "-rpace", "-wpace", "-mh", "-predict",
    "-windowcm", "-windowbp", "-windowns", "-nind", "-issue",
];
/// The same without a value.
const NOT_PORTED_FLAG: &[&str] = &["-noconstrain", "-debug-data", "-debug", "-check", "-strict", "-legacy"];

/// `GEMMA::Assign`: the command line into the parameters. As in the original, an option
/// that wants a value and is followed by nothing, or by a word that starts with `-`, is
/// passed over without a message.
pub fn assign(argv: &[String], par: &mut Param) {
    const ONLY_ONE: &str = "error! only one of -gk -gs -eigen -vc -lm -lmm -bslmm -predict -calccor options is allowed.";
    let argc = argv.len();
    let mut i = 1;
    // `argv[i + 1] == NULL || argv[i + 1][0] == '-'`
    let no_value = |i: usize| i + 1 >= argc || argv[i + 1].as_bytes().first() == Some(&b'-');
    while i < argc {
        let a = argv[i].as_str();
        macro_rules! value {
            () => {{
                if no_value(i) { i += 1; continue; }
                i += 1;
                argv[i].as_str()
            }};
        }
        // an analysis option: `base + atoi(value)`, or `default` without a value
        macro_rules! mode {
            ($base:expr, $default:expr) => {{
                if par.a_mode != 0 {
                    par.error = true;
                    out::line(ONLY_ONE);
                    break;
                }
                if no_value(i) { par.a_mode = $default; i += 1; continue; }
                i += 1;
                par.a_mode = ($base as i32).wrapping_add(atoi(argv[i].as_bytes())) as u32;
            }};
        }
        if NOT_PORTED_WITH_VALUE.contains(&a) || NOT_PORTED_FLAG.contains(&a) {
            not_ported(&format!("the option {a} of GEMMA is not ported"));
        }
        match a {
            "-bfile" | "--bfile" | "-b" => { par.file_bfile = value!().to_string(); }
            "-silence" | "--quiet" => debug::set_quiet_mode(true),
            "-g" => { par.file_geno = value!().to_string(); }
            "-p" => { par.file_pheno = value!().to_string(); }
            "-a" => { par.file_anno = value!().to_string(); }
            "-widv" => { par.file_weight = value!().to_string(); }
            "-k" => { par.file_kin = value!().to_string(); }
            "-u" => { par.file_ku = value!().to_string(); }
            "-d" => { par.file_kd = value!().to_string(); }
            "-c" => { par.file_cvt = value!().to_string(); }
            "-snps" => { par.file_snps = value!().to_string(); }
            "-km" => { par.k_mode = atoi(value!().as_bytes()); }
            "-n" => {
                par.p_column.clear();
                while i + 1 < argc && argv[i + 1].as_bytes().first() != Some(&b'-') {
                    i += 1;
                    par.p_column.push(atoi(argv[i].as_bytes()) as i64 as usize);
                }
            }
            "-pace" => { par.d_pace = atoi(value!().as_bytes()) as i64 as usize; }
            "-outdir" => { par.path_out = value!().to_string(); }
            "-o" => { par.file_out = value!().to_string(); }
            "-miss" => { par.miss_level = atof(value!().as_bytes()); }
            "-maf" => { let v = value!(); if par.maf_level != -1.0 { par.maf_level = atof(v.as_bytes()); } }
            "-hwe" => { par.hwe_level = atof(value!().as_bytes()); }
            "-r2" => { par.r2_level = atof(value!().as_bytes()); }
            "-notsnp" => par.maf_level = -1.0,
            "-loco" => {
                // `assert(argv[i + 1])` is compiled out: at the end of the command line the
                // original makes a string from a null pointer
                if i + 1 >= argc { debug::undefined("-loco as the last word of the command line"); }
                i += 1;
                par.loco = argv[i].clone();
            }
            "-gk" => mode!(20, M_KIN),
            "-eigen" => mode!(30, 31),
            "-lm" => mode!(50, 51),
            "-fa" | "-lmm" => mode!(0, 1),
            "-lmin" => { par.l_min = atof(value!().as_bytes()); }
            "-lmax" => { par.l_max = atof(value!().as_bytes()); }
            "-region" => { par.n_region = atoi(value!().as_bytes()) as i64 as usize; }
            "-pnr" => { par.p_nr = atof(value!().as_bytes()); }
            "-emi" => { par.em_iter = atoi(value!().as_bytes()) as i64 as usize; }
            "-nri" => { par.nr_iter = atoi(value!().as_bytes()) as i64 as usize; }
            "-emp" => { par.em_prec = atof(value!().as_bytes()); }
            "-nrp" => { par.nr_prec = atof(value!().as_bytes()); }
            "-crt" => par.crt = 1,
            // the seed of GSL's generator, which none of the ported analyses draws from
            "-seed" => { par.randseed = atol(value!().as_bytes()); }
            // the checks these two switch off are only made in debug or check mode
            "-no-check" => debug::set_no_check_mode(true),
            "-no-fpe-check" => debug::set_no_fpe_check_mode(true),
            // not GEMMA's (GEMMA 0.98.5 has no option of this name): the exact mode
            "-exact" => crate::changes::set_exact_from_command_line(),
            _ => {
                out::line(&format!("error! unrecognized option: {a}"));
                par.error = true;
            }
        }
        i += 1;
    }
    // The analyses that GEMMA has and this program does not; `-lmm 11` asks for one too.
    if [5, 11, 12, 13, 14, 15, 25, 26, 27, 28, 41, 42, 43, 61, 62, 63, 66, 67, 71].contains(&par.a_mode) {
        not_ported(&format!("the analysis mode {} of GEMMA is not ported", par.a_mode));
    }
}

/// What `main` does around `Assign`, `CheckParam`, `BatchRun` and `WriteLog`. The value is
/// the exit status.
pub fn run(argv: &[String]) -> i32 {
    // not GEMMA's: the run starts without a note of a correction (src/changes.rs)
    let _ = crate::changes::notes_take();
    let argc = argv.len();
    let b = |k: usize, j: usize| argv[k].as_bytes().get(j).copied();
    if argc <= 1 {
        print_header();
        print_help(0);
        return 0;
    }
    if argc == 2 && b(1, 0) == Some(b'-') && b(1, 1) == Some(b'h') {
        print_header();
        print_help(0);
        return 0;
    }
    if argc == 3 && b(1, 0) == Some(b'-') && b(1, 1) == Some(b'h') {
        print_header();
        print_help(atoi(argv[2].as_bytes()));
        return 0;
    }
    if argc == 2 && b(1, 0) == Some(b'-') && b(1, 1) == Some(b'l') {
        print_header();
        print_license();
        return 0;
    }
    match analyze(argv) {
        Ok(par) => { write_log(argv, &par); 0 }
        Err(status) => status,
    }
}

/// The same analysis for a single run and a plain batch job. Keep the counts for
/// the job table, even when the run is silent.
pub(crate) fn analyze(argv: &[String]) -> Result<Param, i32> {
    let mut par = Param::new();
    assign(argv, &mut par);

    // `ifstream check_dir(path_out); if (!check_dir) mkdir(path_out, S_IRWXU | S_IRGRP | S_IROTH);`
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
    batch_run(&mut par);
    if par.error { return Err(1); }
    Ok(par)
}

fn minutes(since: Instant) -> f64 { since.elapsed().as_secs_f64() / 60.0 }

/// `GEMMA::BatchRun`
pub fn batch_run(par: &mut Param) {
    let time_begin = Instant::now();
    out::line("Reading Files ... ");
    par.read_files();
    if par.error {
        out::line("error! fail to read files. ");
        return;
    }
    par.check_data();
    if par.error {
        out::line("error! fail to check data. ");
        return;
    }

    // Generate Kinship matrix (optionally using LOCO)
    if par.a_mode == M_KIN || par.a_mode == M_KIN2 {
        out::line("Calculating Relatedness Matrix ... ");
        let mut g = Mat::zeros(par.ni_total, par.ni_total);
        let time_start = Instant::now();
        par.calc_kin(&mut g);
        par.time_G = minutes(time_start);
        if par.error {
            out::line("error! fail to calculate relatedness matrix. ");
            return;
        }
        if par.a_mode == M_KIN { par.write_matrix(&g, "cXX"); } else { par.write_matrix(&g, "sXX"); }
    }

    // LM.
    if (51..=54).contains(&par.a_mode) {
        let mut y = Mat::zeros(par.ni_test, par.n_ph);
        let mut w = Mat::zeros(y.size1, par.n_cvt);
        // set covariates matrix W and phenotype matrix Y; an intercept should be included in W
        par.copy_cvt_phen(&mut w, &mut y, 0);
        if par.n_ph == 1 {
            let y_col = y.col(0);
            lm_analyze(par, &w, &y_col);
        }
    }

    // LMM or mvLMM or Eigen-Decomposition
    if [M_LMM1, M_LMM2, M_LMM3, M_LMM4, M_LMM5, M_LMM9, M_EIGEN].contains(&par.a_mode) {
        let mut y = Mat::zeros(par.ni_test, par.n_ph);
        let mut w = Mat::zeros(y.size1, par.n_cvt);
        let mut b = Mat::zeros(y.size2, w.size2); // B is a d by c matrix
        let mut se_b = Mat::zeros(y.size2, w.size2);
        let mut g = Mat::zeros(y.size1, y.size1);
        let mut u = Mat::zeros(y.size1, y.size1);
        let mut utw = Mat::zeros(y.size1, w.size2);
        let mut uty = Mat::zeros(y.size1, y.size2);
        let mut eval = vec![0.0f64; y.size1];
        let mut weight = vec![0.0f64; y.size1];
        par.copy_cvt_phen(&mut w, &mut y, 0);

        // read relatedness matrix G
        if !par.file_kin.is_empty() {
            io::read_file_kin(&par.file_kin, &par.indicator_idv, &par.mapID2num, par.k_mode as i64 as usize, &mut g);
            if par.error {
                out::line("error! fail to read kinship/relatedness file. ");
                return;
            }
            // center matrix G
            center_matrix(&mut g);
            // if residual weights are provided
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
            // eigen-decomposition and calculate trace_G
            out::line("Start Eigen-Decomposition...");
            let time_start = Instant::now();
            par.trace_G = eigen_decomp_zeroed(&mut g, &mut u, &mut eval, if par.a_mode == M_EIGEN { 1 } else { 0 });
            if !par.file_weight.is_empty() {
                for i in 0..u.size1 {
                    let mut wi = weight[i];
                    if wi <= 0.0 { wi = 0.0; } else { wi = safe_sqrt(wi); }
                    // gsl_vector_scale(&Urow.vector, wi)
                    for x in u.row_mut(i) { *x *= wi; }
                }
            }
            par.time_eigen = minutes(time_start);
            // not GEMMA's, which keeps G to the end: nothing reads it after the decomposition
            drop(std::mem::replace(&mut g, Mat::zeros(0, 0)));
        } else {
            io::read_file_eigen_u(&par.file_ku, &mut par.error, &mut u);
            if par.error {
                out::line("error! fail to read the U file. ");
                return;
            }
            io::read_file_eigen_d(&par.file_kd, &mut par.error, &mut eval);
            if par.error {
                out::line("error! fail to read the D file. ");
                return;
            }
            par.trace_G = 0.0;
            for x in eval.iter_mut() {
                if *x < 1e-10 { *x = 0.0; }
                par.trace_G += *x;
            }
            par.trace_G /= eval.len() as f64;
        }

        if par.a_mode == M_EIGEN {
            par.write_matrix(&u, "eigenU");
            par.write_vector(&eval, "eigenD");
        } else {
            // calculate UtW and Uty
            calc_utx(&u, &w, &mut utw);
            calc_utx(&u, &y, &mut uty);
            // calculate REMLE/MLE estimate and pve for univariate model
            if par.n_ph == 1 {
                let uty_col = uty.col(0);
                lmm_null_model(par, &eval, &utw, &uty_col, &mut b, &mut se_b);
                par.print_summary();
                // M_LMM5 writes the residuals here; the mode is refused in `assign`
            }
            // Fit LMM or mvLMM (w. LOCO)
            if [M_LMM1, M_LMM2, M_LMM3, M_LMM4, M_LMM9].contains(&par.a_mode) {
                if par.n_ph == 1 {
                    let y_col = y.col(0);
                    let uty_col = uty.col(0);
                    let gwasnps = par.setGWASnps.clone();
                    lmm_analyze(par, &u, &eval, &utw, &uty_col, &w, &y_col, &gwasnps);
                } else {
                    mvlmm_analyze(par, &u, &eval, &utw, &uty);
                }
            }
        }
    }
    par.time_total = minutes(time_begin);
}

/// `GEMMA::WriteLog`: `<outdir>/<name>.log.txt`.
pub fn write_log(argv: &[String], par: &Param) {
    use std::fmt::Write;
    let file_str = format!("{}/{}.log.txt", par.path_out, par.file_out);
    let g = |x: f64| crate::fmt::general(x, 6);
    let tab = |j: usize| if j == 0 { "" } else { "\t" };
    let mut s = String::new();
    let _ = writeln!(s, "##");
    let _ = writeln!(s, "## GEMMA Version    = {GEMMA_VERSION} ({GEMMA_DATE})");
    // The original names its build here (profile, compiler, OpenBLAS with its kernel and
    // threads); this program names its own.
    let _ = writeln!(s, "## Build profile    = gemma_fast {}", env!("CARGO_PKG_VERSION"));
    let _ = writeln!(s, "## GSL Version      = 2.6");
    let _ = writeln!(s, "## OpenBlas         = the order of operations of OpenBLAS 0.3.9, Haswell kernels, one thread (fast_core)");
    // not GEMMA's: the mode, in the default mode only (the exact mode's log is GEMMA's)
    if let Some(line) = crate::changes::log_line() { let _ = writeln!(s, "{line}"); }
    for (name, text) in crate::changes::note_lines() { let _ = writeln!(s, "## gemma_fast {name} = {text}"); }
    let _ = writeln!(s, "##");
    let _ = write!(s, "## Command Line Input = ");
    for a in argv { let _ = write!(s, "{a} "); }
    let _ = writeln!(s);
    let _ = writeln!(s, "##");
    let _ = writeln!(s, "## Date = {}", asctime_now());
    let _ = writeln!(s, "##");
    let _ = writeln!(s, "## Summary Statistics:");
    let _ = writeln!(s, "## number of total individuals = {}", par.ni_total);
    let _ = writeln!(s, "## number of analyzed individuals = {}", par.ni_test);
    let _ = writeln!(s, "## number of covariates = {}", par.n_cvt);
    let _ = writeln!(s, "## number of phenotypes = {}", par.n_ph);
    let _ = writeln!(s, "## number of total SNPs/var = {}", par.ns_total);
    let _ = writeln!(s, "## number of analyzed SNPs/var = {}", par.ns_test);
    let a = par.a_mode;
    if [1, 2, 3, 4, 5, 9].contains(&a) {
        let _ = writeln!(s, "## REMLE log-likelihood in the null model = {}", g(par.logl_remle_H0));
        let _ = writeln!(s, "## MLE log-likelihood in the null model = {}", g(par.logl_mle_H0));
        if par.n_ph == 1 {
            let _ = writeln!(s, "## pve estimate in the null model = {}", g(par.pve_null));
            let _ = writeln!(s, "## se(pve) in the null model = {}", g(par.pve_se_null));
            let _ = writeln!(s, "## vg estimate in the null model = {}", g(par.vg_remle_null));
            let _ = writeln!(s, "## ve estimate in the null model = {}", g(par.ve_remle_null));
            let _ = write!(s, "## beta estimate in the null model = ");
            for &x in &par.beta_remle_null { let _ = write!(s, "  {}", g(x)); }
            let _ = writeln!(s);
            let _ = write!(s, "## se(beta) = ");
            for &x in &par.se_beta_remle_null { let _ = write!(s, "  {}", g(x)); }
            let _ = writeln!(s);
        } else {
            let n_ph = par.n_ph;
            let idx = |i: usize, j: usize| { let (lo, hi) = (i.min(j), i.max(j)); (2 * n_ph - lo + 1) * lo / 2 + hi - lo };
            // an element the analysis did not leave is outside the vector in the original
            let at = |v: &[f64], c: usize| -> f64 {
                match v.get(c) { Some(&x) => x, None => debug::undefined("the log of a multivariate analysis that left no estimates") }
            };
            // (title, vector, the whole row or the lower triangle, as a standard error)
            let blocks: [(&str, &[f64], bool, bool); 8] = [
                ("## REMLE estimate for Vg in the null model: ", &par.Vg_remle_null, false, false),
                ("## se(Vg): ", &par.VVg_remle_null, false, true),
                ("## REMLE estimate for Ve in the null model: ", &par.Ve_remle_null, false, false),
                ("## se(Ve): ", &par.VVe_remle_null, false, true),
                ("## MLE estimate for Vg in the null model: ", &par.Vg_mle_null, true, false),
                ("## se(Vg): ", &par.VVg_mle_null, false, true),
                ("## MLE estimate for Ve in the null model: ", &par.Ve_mle_null, true, false),
                ("## se(Ve): ", &par.VVe_mle_null, false, true),
            ];
            for (title, v, whole, se) in blocks {
                let _ = writeln!(s, "{title}");
                for i in 0..n_ph {
                    let end = if whole { n_ph } else { i + 1 };
                    for j in 0..end {
                        let x = at(v, idx(i, j));
                        let _ = write!(s, "{}{}", tab(j), g(if se { safe_sqrt(x) } else { x }));
                    }
                    let _ = writeln!(s);
                }
            }
            let _ = writeln!(s, "## estimate for B (d by c) in the null model (columns correspond to the covariates provided in the file): ");
            for i in 0..n_ph {
                for j in 0..par.n_cvt { let _ = write!(s, "{}{}", tab(j), g(at(&par.beta_remle_null, i * par.n_cvt + j))); }
                let _ = writeln!(s);
            }
            let _ = writeln!(s, "## se(B): ");
            for i in 0..n_ph {
                for j in 0..par.n_cvt { let _ = write!(s, "{}{}", tab(j), g(at(&par.se_beta_remle_null, i * par.n_cvt + j))); }
                let _ = writeln!(s);
            }
        }
    }
    let _ = writeln!(s, "##");
    let _ = writeln!(s, "## Computation Time:");
    let _ = writeln!(s, "## total computation time = {} min ", g(par.time_total));
    let _ = writeln!(s, "## computation time break down: ");
    if a == M_KIN || a == M_KIN2 {
        let _ = writeln!(s, "##      time on calculating relatedness matrix = {} min ", g(par.time_G));
    }
    if a == M_EIGEN {
        let _ = writeln!(s, "##      time on eigen-decomposition = {} min ", g(par.time_eigen));
    }
    if [M_LMM1, M_LMM2, M_LMM3, M_LMM4, M_LMM5].contains(&a) {
        let _ = writeln!(s, "##      time on eigen-decomposition = {} min ", g(par.time_eigen));
        let _ = writeln!(s, "##      time on calculating UtX = {} min ", g(par.time_UtX));
    }
    if (1..=4).contains(&a) || a == 9 || (51..=54).contains(&a) {
        let _ = writeln!(s, "##      time on optimization = {} min ", g(par.time_opt));
    }
    let _ = writeln!(s, "##");
    if !crate::outfile::write(&file_str, s.as_bytes()) {
        out::line(&format!("error writing log file: {file_str}"));
        return;
    }
    info_msg("Done");
}

/// `asctime(gmtime(now))` without its newline: the log of the original has local time, and
/// this program does not read the time zone.
fn asctime_now() -> String {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let (days, secs) = (t.div_euclid(86400), t.rem_euclid(86400));
    // the civil date of a day count (days since 1970-01-01), by the usual era arithmetic
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    let wday = (days + 4).rem_euclid(7) as usize;
    const WD: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MN: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    format!("{} {} {:2} {:02}:{:02}:{:02} {}", WD[wday], MN[(m - 1) as usize], d, secs / 3600, secs % 3600 / 60, secs % 60, y)
}

// ---------------------------------------------------------------------------------------
// The four places where `BatchRun` enters lmm.cpp, mvlmm.cpp and lm.cpp.
// ---------------------------------------------------------------------------------------

/// The null model of one phenotype, as `BatchRun` computes it before the tests: the MLE and
/// the REMLE of lambda with the estimates at each, and the PVE.
pub(crate) fn lmm_null_model(par: &mut Param, eval: &[f64], utw: &Mat, uty_col: &[f64], b: &mut Mat, se_b: &mut Mat) {
    let n_cvt = b.size2;
    let (mut beta, mut se_beta) = (b.row(0).to_vec(), se_b.row(0).to_vec());
    if let Some((l, logl)) = lmm::calc_lambda_null(b'L', eval, utw, uty_col, par.l_min, par.l_max, par.n_region) {
        par.l_mle_null = l;
        par.logl_mle_H0 = logl;
    }
    (par.vg_mle_null, par.ve_mle_null) = lmm::calc_lmm_vg_ve_beta(eval, utw, uty_col, par.l_mle_null, &mut beta, &mut se_beta);
    par.beta_mle_null.clear();
    par.se_beta_mle_null.clear();
    for i in 0..n_cvt {
        par.beta_mle_null.push(beta[i]);
        par.se_beta_mle_null.push(se_beta[i]);
    }
    if let Some((l, logl)) = lmm::calc_lambda_null(b'R', eval, utw, uty_col, par.l_min, par.l_max, par.n_region) {
        par.l_remle_null = l;
        par.logl_remle_H0 = logl;
    }
    (par.vg_remle_null, par.ve_remle_null) = lmm::calc_lmm_vg_ve_beta(eval, utw, uty_col, par.l_remle_null, &mut beta, &mut se_beta);
    par.beta_remle_null.clear();
    par.se_beta_remle_null.clear();
    for i in 0..n_cvt {
        par.beta_remle_null.push(beta[i]);
        par.se_beta_remle_null.push(se_beta[i]);
    }
    (par.pve_null, par.pve_se_null) = lmm::calc_pve(eval, utw, uty_col, par.l_remle_null, par.trace_G);
    b.row_mut(0).copy_from_slice(&beta);
    se_b.row_mut(0).copy_from_slice(&se_beta);
}

/// `LMM cLmm; cLmm.CopyFromParam(cPar);`, the analysis of the genotype file, `WriteFiles`
/// and `CopyToParam`.
#[allow(clippy::too_many_arguments)]
fn lmm_analyze(par: &mut Param, u: &Mat, eval: &[f64], utw: &Mat, uty_col: &[f64], w: &Mat, y_col: &[f64], gwasnps: &BTreeSet<String>) {
    let mut c = lmm::Lmm {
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
        indicator_idv: par.indicator_idv.clone(),
        // taken, not copied (they are given back below): a copy of the SNPs of a large file is
        // not small
        indicator_snp: std::mem::take(&mut par.indicator_snp),
        snp_info: std::mem::take(&mut par.snpInfo),
        set_gwa_snps: par.setGWASnps.clone(),
        sum_stat: Vec::new(),
    };
    if !par.file_bfile.is_empty() {
        c.analyze_plink(u, eval, utw, uty_col, w, y_col, gwasnps);
    } else {
        c.analyze_bimbam(u, eval, utw, uty_col, w, y_col, gwasnps);
    }
    c.write_files();
    par.indicator_snp = std::mem::take(&mut c.indicator_snp);
    par.snpInfo = std::mem::take(&mut c.snp_info);
    par.time_UtX = c.time_utx;
    par.time_opt = c.time_opt;
}

/// `MVLMM cMvlmm; cMvlmm.CopyFromParam(cPar);`, the analysis, `WriteFiles` and `CopyToParam`.
fn mvlmm_analyze(par: &mut Param, u: &Mat, eval: &[f64], utw: &Mat, uty: &Mat) {
    // No test is computed in this mode, and the original writes the effect sizes from
    // memory it never set (seen: 1.275333e-316 in every row).
    if par.a_mode == M_LMM9 {
        not_ported("-lmm 9 with several phenotypes: GEMMA writes numbers it never set there, and has no defined result");
    }
    let mut c = mvlmm::Mvlmm {
        a_mode: par.a_mode as i32,
        d_pace: par.d_pace,
        file_bfile: par.file_bfile.clone(),
        file_geno: par.file_geno.clone(),
        file_out: par.file_out.clone(),
        path_out: par.path_out.clone(),
        l_min: par.l_min,
        l_max: par.l_max,
        n_region: par.n_region,
        p_nr: par.p_nr,
        em_iter: par.em_iter,
        nr_iter: par.nr_iter,
        em_prec: par.em_prec,
        nr_prec: par.nr_prec,
        crt: par.crt,
        ni_total: par.ni_total,
        ni_test: par.ni_test,
        ns_total: par.ns_total,
        ns_test: par.ns_test,
        n_cvt: par.n_cvt,
        n_ph: par.n_ph,
        indicator_idv: par.indicator_idv.clone(),
        // taken, not copied (given back below)
        indicator_snp: std::mem::take(&mut par.indicator_snp),
        snp_info: std::mem::take(&mut par.snpInfo),
        ..Default::default()
    };
    let time_start = Instant::now();
    if !par.file_bfile.is_empty() { c.analyze_plink(u, eval, utw, uty); } else { c.analyze_bimbam(u, eval, utw, uty); }
    // The original divides this time into the products with U and the tests; the log's
    // lines on time are no result.
    par.time_UtX = 0.0;
    par.time_opt = minutes(time_start);
    c.write_files();
    par.indicator_snp = std::mem::take(&mut c.indicator_snp);
    par.snpInfo = std::mem::take(&mut c.snp_info);
    par.Vg_remle_null = c.vg_remle_null;
    par.Ve_remle_null = c.ve_remle_null;
    par.Vg_mle_null = c.vg_mle_null;
    par.Ve_mle_null = c.ve_mle_null;
    par.VVg_remle_null = c.vvg_remle_null;
    par.VVe_remle_null = c.vve_remle_null;
    par.VVg_mle_null = c.vvg_mle_null;
    par.VVe_mle_null = c.vve_mle_null;
    par.beta_remle_null = c.beta_remle_null;
    par.se_beta_remle_null = c.se_beta_remle_null;
    par.beta_mle_null = c.beta_mle_null;
    par.se_beta_mle_null = c.se_beta_mle_null;
    par.logl_remle_H0 = c.logl_remle_h0;
    par.logl_mle_H0 = c.logl_mle_h0;
}

/// `LM cLm; cLm.CopyFromParam(cPar);`, the analysis, `WriteFiles` and `CopyToParam`.
fn lm_analyze(par: &mut Param, w: &Mat, y_col: &[f64]) {
    let mut c = lm::Lm {
        a_mode: par.a_mode as i32,
        d_pace: par.d_pace,
        file_bfile: par.file_bfile.clone(),
        file_geno: par.file_geno.clone(),
        file_out: par.file_out.clone(),
        path_out: par.path_out.clone(),
        file_gene: String::new(),
        ni_total: par.ni_total,
        ni_test: par.ni_test,
        ns_total: par.ns_total,
        ns_test: par.ns_test,
        ng_total: 0,
        ng_test: 0,
        n_cvt: par.n_cvt,
        time_opt: 0.0,
        indicator_idv: par.indicator_idv.clone(),
        // taken, not copied (given back below)
        indicator_snp: std::mem::take(&mut par.indicator_snp),
        snp_info: std::mem::take(&mut par.snpInfo),
        sum_stat: Vec::new(),
    };
    let r = if !par.file_bfile.is_empty() { c.analyze_plink(w, y_col) } else { c.analyze_bimbam(w, y_col) };
    if let Err(lm::LmError::Io(msg)) = r {
        // the original returns from the analysis here and then writes results it never stored
        out::line(&msg);
        debug::undefined("the linear model without its genotype file");
    }
    if let Err(lm::LmError::Io(msg)) = c.write_files() { out::line(&msg); }
    par.indicator_snp = std::mem::take(&mut c.indicator_snp);
    par.snpInfo = std::mem::take(&mut c.snp_info);
    par.time_opt = c.time_opt;
}
