// SPDX-License-Identifier: GPL-3.0-or-later
//! The default mode against the exact mode, on the whole bundled key.
//!
//! Every case of `tests/key/cases.tsv` is run twice, in the exact mode (`GEMMA_FAST_EXACT=1`,
//! GEMMA's bytes, which `tests/key.rs` holds to the key) and in the default mode, with every
//! number of `.assoc.txt` written with 17 digits after the point (`GEMMA_FAST_TEST_DIGITS`),
//! so that a difference below GEMMA's six digits is seen. The two runs must agree:
//!
//! * the exit status, standard output, standard error and every file other than
//!   `.assoc.txt` and the log byte for byte, the relationship matrices among them; the log
//!   but for the one line that names the mode;
//! * in `.assoc.txt` the header, the number of rows, every field that is not a number, which
//!   numbers are `nan` or infinite, and every p-value on the same side of 5e-8 and of 0.05;
//! * every number within the bound of its column ([`bound`]), relative to the larger of the
//!   two values (`beta` relative to its standard error).
//!
//! The largest differences per column are printed (`--nocapture`);
//! `GEMMA_FAST_MODES_OFF=name[,name]` runs the default mode with those changes off, so that
//! each change can be measured alone. Further tests: the
//! switches (`-exact`, `GEMMA_FAST_OFF`, `gemma_fast changes`) and the vector kernels.
//!
//! The corrections of the default mode (`failed_fit`, `sqrt_negative`, `gsl_handler`,
//! `bed_truncated`, `last_line`, `na_cr`, `lmm_multiple_20000`, `output_truncated`) change more
//! than last digits
//! where they act. A case of the key in which one acts is named in [`CORRECTED`] with the
//! correction and with what may differ for it; every other case must be free of them. Each
//! correction has a test of its own below, on input made in the test: the error in the exact
//! mode, the corrected result in the default mode (by an independent route where there is
//! one), the exact mode's behaviour with the correction switched off alone, and the line of
//! the log exactly where the correction acted.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")) }
fn bin() -> String { std::env::var("GEMMA_FAST_BIN").unwrap_or_else(|_| env!("CARGO_BIN_EXE_gemma_fast").to_string()) }

const MODE_LINE: &str = "## gemma_fast mode  = default";

#[path = "common/cohort.rs"]
mod cohort;

/// The changes of the default mode that are speed-ups, and those that are corrections.
const SPEEDUPS: &str = "lmm_sums,lmm_logdet";
const CORRECTIONS: [&str; 8] = ["failed_fit", "sqrt_negative", "gsl_handler", "bed_truncated", "last_line", "na_cr", "lmm_multiple_20000", "output_truncated"];

/// The cases of the key in which a correction acts: the case, the correction, and the starts
/// of the lines of the log and of standard output that differ for it (beside the lines that
/// say so). `lmm4_tiny_n2`: the estimate of lambda of the null model is at the lower end of
/// its range, where the second derivative of the likelihood is positive, so the variance of
/// the estimate is negative; GEMMA prints the root of its absolute value as `se(pve)`, the
/// default mode prints `nan`. `lmm4_flat_n3` (and the same with `-region 1`): the same in the null model of a trait without
/// heritability (the case is in the key for another reason: the search for the ML lambda of
/// one of its SNPs ends without a result in GEMMA, by rounding; the default mode must end so
/// too, which it does by computing that SNP by GEMMA's own route).
const CORRECTED: &[(&str, &str, &[&str])] = &[
    ("lmm4_tiny_n2", "sqrt_negative", &["## se(pve) in the null model =", "se(pve) ="]),
    ("lmm4_flat_n3", "sqrt_negative", &["## se(pve) in the null model =", "se(pve) ="]),
    ("lmm4_flat_n3_region1", "sqrt_negative", &["## se(pve) in the null model =", "se(pve) ="]),
];

/// The lines of standard error by which a run says that a correction acted: (name, line).
fn notes_of(stderr: &str) -> Vec<(String, String)> {
    stderr.lines().filter_map(|l| {
        let rest = l.strip_prefix("gemma_fast: ")?;
        let (name, _) = rest.split_once(": ")?;
        CORRECTIONS.contains(&name).then(|| (name.to_string(), l.to_string()))
    }).collect()
}

/// `text` without the lines by which a run says that a correction acted (`## gemma_fast NAME
/// = ...` in the log, `gemma_fast: NAME: ...` on standard error) and without the lines that
/// start with one of `starts`.
fn without_notes(text: &str, starts: &[&str]) -> String {
    text.split_inclusive('\n').filter(|l| {
        !CORRECTIONS.iter().any(|c| l.starts_with(&format!("## gemma_fast {c} = ")) || l.starts_with(&format!("gemma_fast: {c}: ")))
            && !starts.iter().any(|p| l.starts_with(p))
    }).collect()
}

/// The largest relative difference allowed between the two modes, per column of
/// `.assoc.txt`: the bounds that AGENTS.md and docs/IMPROVED_MODE.md state. Their reasons
/// (docs/IMPROVED_MODE.md): the sums of the two routes differ in their last bits (near 1e-15
/// of a sum), and a test is taken down this route only while no pivot of its projection is
/// below 1e-8 of its diagonal element, so what is divided by a pivot agrees to about 1e-7 at
/// worst; lambda is the root of a search that is taken down this route only while the rounding
/// of its points moves the root by less than 1e-7 of it. `p_lrt` has a bound of its own
/// ([`lrt_bound`]). Seen on 1,800 random command lines: lambda 7.5e-10, `beta` 4.4e-8 of its
/// standard error, `se` 2.2e-8, `p_wald` 3.3e-8, `p_score` 4.3e-8, `logl_H1` 1.5e-9.
fn bound(col: &str) -> f64 {
    match col {
        "logl_H1" => 1e-8,
        "l_remle" | "l_mle" => 1e-7,
        "beta" => 1e-6,         // relative to se
        "se" => 1e-6,
        c if c.starts_with("p_") => 1e-6,
        _ => 0.0,                 // af and the rest: computed the same way in both modes
    }
}

/// How far `p_lrt` may differ between the modes when twice the likelihood of the row differs
/// by `ds`: (what follows from `ds`, what is allowed beside it). `p_lrt` is the upper tail of
/// the chi-square distribution with one degree of freedom at 2 (logl_H1 - logl_H0), and the
/// likelihood of the null model is the same number in both modes. The density of that
/// distribution falls with its argument, so the tail over an interval of width `ds` is at most
/// the tail from 0 to `ds`, which is below sqrt(2 ds / pi); and where the tail is at most a
/// half (an argument above 0.455), the density is below the tail itself, so the difference is
/// below `ds` times the larger of the two p-values (1.5 is taken for the 1). Beside it, the
/// rounding of the tail function itself: [`P_LRT_BESIDE`] of the p-value.
fn lrt_bound(p: f64, ds: f64) -> (f64, f64) {
    let from_ds = if p <= 0.5 { 1.5 * ds * p } else { (2.0 * ds / std::f64::consts::PI).sqrt() };
    (from_ds, P_LRT_BESIDE * p)
}
const P_LRT_BESIDE: f64 = 1e-12;

/// The rule of validation/key/log_filter.py, and the line of the mode removed.
fn filter_log(text: &str) -> (String, bool) {
    let drop = ["## Build profile", "## GCC version", "## OpenBlas", "##   arch", "##   threads", "##   parallel type", "## Date"];
    let mut out = String::new();
    let mut mode = false;
    for line in text.split_inclusive('\n') {
        if line.starts_with("## Computation Time:") { break; }
        if line.starts_with(MODE_LINE) { mode = true; continue; }
        if drop.iter().any(|d| line.starts_with(d)) { continue; }
        out.push_str(line);
    }
    (out, mode)
}

fn list(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    v.sort();
    v
}

fn link_dir(from: &Path, to: &Path) {
    #[cfg(unix)]
    { std::os::unix::fs::symlink(from, to).unwrap(); }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(to).unwrap();
        for e in std::fs::read_dir(from).unwrap() { let e = e.unwrap(); std::fs::copy(e.path(), to.join(e.file_name())).unwrap(); }
    }
}

type Outputs = BTreeMap<String, Vec<u8>>;

/// Every case of the key in one mode: the outputs of each case.
fn run_key(tag: &str, env: &[(&str, &str)]) -> Vec<(String, String, Outputs)> {
    let key = root().join("tests/key");
    let work = std::env::temp_dir().join(format!("gemma_fast_modes_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(work.join("output")).unwrap();
    link_dir(&key.join("data"), &work.join("data"));
    let mut all = Vec::new();
    for line in std::fs::read_to_string(key.join("cases.tsv")).unwrap().lines() {
        if line.is_empty() || line.starts_with('#') { continue; }
        let (name, args) = line.split_once('\t').unwrap();
        let before = list(&work.join("output"));
        let out = Command::new(bin()).current_dir(&work)
            .env_remove("GEMMA_FAST_PLAIN").env_remove("GEMMA_FAST_TEST_BAIL").env_remove("GEMMA_FAST_OFF").env_remove("GEMMA_FAST_EXACT")
            .env("GEMMA_FAST_THREADS", "4").env("GEMMA_FAST_TEST_DIGITS", "17").envs(env.iter().copied())
            .args(args.split_whitespace()).args(["-outdir", "output", "-o", name]).output().unwrap();
        let mut got = Outputs::new();
        got.insert("stdout".into(), out.stdout);
        got.insert("stderr".into(), out.stderr);
        got.insert("status".into(), format!("{}\n", out.status.code().unwrap_or(-1)).into_bytes());
        for f in list(&work.join("output")) {
            if !before.contains(&f) { got.insert(f.clone(), std::fs::read(work.join("output").join(&f)).unwrap()); }
        }
        all.push((name.to_string(), args.to_string(), got));
    }
    let _ = std::fs::remove_dir_all(&work);
    all
}

#[derive(Default)]
struct Worst { n: usize, differ: usize, differ6: usize, rel: f64, at: String }

fn num(s: &str) -> Option<f64> { s.parse::<f64>().ok() }

/// Compares two `.assoc.txt` files; returns the problems, and adds to the worst differences.
fn compare_assoc(case: &str, ex: &str, im: &str, worst: &mut BTreeMap<String, Worst>, six: &mut bool) -> Vec<String> {
    let mut problems = Vec::new();
    let (el, il): (Vec<&str>, Vec<&str>) = (ex.lines().collect(), im.lines().collect());
    if el.len() != il.len() { return vec![format!("{} rows against {}", il.len(), el.len())]; }
    if el.is_empty() { return problems; }
    if el[0] != il[0] { return vec![format!("header {} against {}", il[0], el[0])]; }
    let head: Vec<&str> = el[0].split('\t').collect();
    let se_col = head.iter().position(|c| *c == "se");
    let logl_col = head.iter().position(|c| *c == "logl_H1");
    for (r, (a, b)) in el.iter().zip(&il).enumerate().skip(1) {
        let (fa, fb): (Vec<&str>, Vec<&str>) = (a.split('\t').collect(), b.split('\t').collect());
        if fa.len() != fb.len() { problems.push(format!("row {r}: {} fields against {}", fb.len(), fa.len())); continue; }
        for (k, (x, y)) in fa.iter().zip(&fb).enumerate() {
            let col = head.get(k).copied().unwrap_or("?");
            match (num(x), num(y)) {
                (Some(u), Some(v)) => {
                    if u.is_nan() != v.is_nan() || u.is_infinite() != v.is_infinite() {
                        problems.push(format!("row {r} {col}: {y} against {x}"));
                        continue;
                    }
                    if !u.is_finite() { continue; }
                    if col.starts_with("p_") {
                        for t in [5e-8, 0.05] { if (u < t) != (v < t) { problems.push(format!("row {r} {col}: {y} against {x}, on the other side of {t:e}")); } }
                    }
                    let scale = if col == "beta" { se_col.and_then(|s| num(fa[s])).unwrap_or(0.0).abs() } else { u.abs().max(v.abs()) };
                    let d = (u - v).abs();
                    let rel = if d == 0.0 { 0.0 } else if scale > 0.0 { d / scale } else { f64::INFINITY };
                    let w = worst.entry(col.to_string()).or_default();
                    w.n += 1;
                    if d != 0.0 { w.differ += 1; }
                    // as GEMMA prints it: six digits after the point
                    if format!("{u:.6e}") != format!("{v:.6e}") { w.differ6 += 1; *six = true; }
                    if rel > w.rel { w.rel = rel; w.at = format!("{case} row {r}: {x} / {y}"); }
                    // p_lrt is the chi-square tail of twice the difference of two likelihoods: what the
                    // likelihood of the row moves by, the tail turns into its own measure ([`lrt_bound`])
                    let logl = if col == "p_lrt" { logl_col.and_then(|c| Some((num(fa[c])?, num(fb[c])?))) } else { None };
                    if let Some((le, li)) = logl {
                        let allowed = lrt_bound(u.max(v), 2.0 * (le - li).abs());
                        let wl = worst.entry("p_lrt beyond its likelihood".to_string()).or_default();
                        wl.n += 1;
                        if d > allowed.0 { wl.differ += 1; if d / scale > wl.rel { wl.rel = d / scale; wl.at = format!("{case} row {r}: {x} / {y}"); } }
                        if d > allowed.0 + allowed.1 { problems.push(format!("row {r} {col}: {y} against {x}, a difference of {d:.3e} where the likelihoods of the row allow {:.3e}", allowed.0 + allowed.1)); }
                    } else if rel > bound(col) { problems.push(format!("row {r} {col}: {y} against {x}, relative difference {rel:.3e} above {:.0e}", bound(col))); }
                }
                _ => if x != y { problems.push(format!("row {r} {col}: '{y}' against '{x}'")); },
            }
        }
    }
    problems
}

#[test]
fn the_default_mode_differs_from_the_exact_mode_only_within_the_bounds() {
    let exact = run_key("exact", &[("GEMMA_FAST_EXACT", "1")]);
    // GEMMA_FAST_MODES_OFF=name[,name]: the default mode with these changes off, to measure
    // each change alone
    let off = std::env::var("GEMMA_FAST_MODES_OFF").unwrap_or_default();
    let default = run_key("default", &[("GEMMA_FAST_OFF", off.as_str())]);
    let mut worst: BTreeMap<String, Worst> = BTreeMap::new();
    let (mut bad, mut changed, mut changed6, mut shown) = (0usize, 0usize, 0usize, 0usize);
    let mut acted: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for ((name, args, e), (_, _, d)) in exact.iter().zip(&default) {
        let mut problems = Vec::new();
        let (mut differs, mut six) = (false, false);
        // the corrections that acted in this case, as its run says, and what the test allows
        let said: Vec<String> = notes_of(&String::from_utf8_lossy(&d["stderr"])).into_iter().map(|n| n.0).collect();
        let allowed: Vec<&(&str, &str, &[&str])> = CORRECTED.iter().filter(|c| c.0 == name && !off.split(',').any(|o| o.trim() == c.1)).collect();
        for c in &said {
            acted.entry(c.clone()).or_default().push(name.clone());
            if !allowed.iter().any(|a| a.1 == c) { problems.push(format!("the correction {c} acted, and the case is not named for it in CORRECTED")); }
        }
        for a in &allowed { if !said.iter().any(|c| c == a.1) { problems.push(format!("the correction {} did not act, and the case is named for it in CORRECTED", a.1)); } }
        if !notes_of(&String::from_utf8_lossy(&e["stderr"])).is_empty() { problems.push("the exact mode names a correction".to_string()); }
        let starts: Vec<&str> = allowed.iter().flat_map(|a| a.2.iter().copied()).collect();
        for f in e.keys().chain(d.keys()).collect::<std::collections::BTreeSet<_>>() {
            let (x, y) = match (e.get(f), d.get(f)) {
                (Some(x), Some(y)) => (x, y),
                (None, _) => { problems.push(format!("{f}: written in the default mode only")); continue; }
                (_, None) => { problems.push(format!("{f}: written in the exact mode only")); continue; }
            };
            if f.ends_with(".log.txt") {
                let ((lx, mx), (ly, my)) = (filter_log(&String::from_utf8_lossy(x)), filter_log(&String::from_utf8_lossy(y)));
                if mx { problems.push(format!("{f}: the exact mode names the default mode")); }
                if !my { problems.push(format!("{f}: the default mode does not say so")); }
                // a correction that acted has its line in the log, as on standard error
                for c in &said { if !ly.lines().any(|l| l.starts_with(&format!("## gemma_fast {c} = "))) { problems.push(format!("{f}: no line of the correction {c}")); } }
                if lx.lines().any(|l| CORRECTIONS.iter().any(|c| l.starts_with(&format!("## gemma_fast {c} = ")))) { problems.push(format!("{f}: the exact mode names a correction")); }
                if without_notes(&lx, &starts) != without_notes(&ly, &starts) { problems.push(format!("{f}: differs beyond the line of the mode{}", if starts.is_empty() { "" } else { " and the lines of its correction" })); }
            } else if f == "stdout" || f == "stderr" {
                let (tx, ty) = (String::from_utf8_lossy(x), String::from_utf8_lossy(y));
                if without_notes(&tx, &starts) != without_notes(&ty, &starts) { problems.push(format!("{f}: differs")); }
            } else if f.ends_with(".assoc.txt") {
                if x != y { differs = true; }
                problems.extend(compare_assoc(name, &String::from_utf8_lossy(x), &String::from_utf8_lossy(y), &mut worst, &mut six).into_iter().map(|p| format!("{f}: {p}")));
            } else if x != y {
                problems.push(format!("{f}: differs"));
            }
        }
        if differs { changed += 1; }
        if six { changed6 += 1; }
        if !problems.is_empty() {
            bad += 1;
            if shown < 12 { shown += 1; eprintln!("{name}: gemma {args}"); for p in problems.iter().take(8) { eprintln!("    {p}"); } }
        }
    }
    eprintln!("{} cases; {changed} with an .assoc.txt that differs at 17 digits, {changed6} at GEMMA's 6", exact.len());
    for c in CORRECTIONS { let v = acted.get(c).cloned().unwrap_or_default(); eprintln!("correction {c}: acted in {} cases {}", v.len(), v.join(" ")); }
    eprintln!("column      numbers  differ  at 6 digits  largest relative difference");
    for (c, w) in &worst { eprintln!("{c:<10} {:>8} {:>7} {:>12}  {:.3e}  {}", w.n, w.differ, w.differ6, w.rel, w.at); }
    assert!(!exact.is_empty());
    assert!(bad == 0, "{bad} cases differ between the modes beyond what is allowed");
}

fn run_in(dir: &Path, env: &[(&str, &str)], args: &[&str]) -> std::process::Output {
    Command::new(bin()).current_dir(dir)
        .env_remove("GEMMA_FAST_PLAIN").env_remove("GEMMA_FAST_TEST_BAIL").env_remove("GEMMA_FAST_OFF").env_remove("GEMMA_FAST_EXACT").env_remove("GEMMA_FAST_TEST_DIGITS")
        .envs(env.iter().copied()).args(args).output().unwrap()
}

fn scratch(tag: &str) -> PathBuf {
    let w = std::env::temp_dir().join(format!("gemma_fast_modes_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&w);
    std::fs::create_dir_all(&w).unwrap();
    link_dir(&root().join("tests/key/data"), &w.join("data"));
    w
}

fn read(w: &Path, f: &str) -> Vec<u8> { std::fs::read(w.join("output").join(f)).unwrap_or_default() }

#[test]
fn the_switches_of_the_two_modes() {
    let w = scratch("switches");
    let lmm = ["-bfile", "data/small", "-k", "data/small.k2.txt", "-km", "2", "-lmm", "4", "-c", "data/small.covar.txt"];
    let digits = [("GEMMA_FAST_TEST_DIGITS", "17")];
    let go = |o: &str, env: &[(&str, &str)], extra: &[&str]| {
        let mut a: Vec<&str> = lmm.to_vec();
        a.extend_from_slice(extra);
        a.extend_from_slice(&["-o", o]);
        let out = run_in(&w, env, &a);
        assert_eq!(out.status.code(), Some(0), "{o}: {}", String::from_utf8_lossy(&out.stdout));
        read(&w, &format!("{o}.assoc.txt"))
    };
    let ex_env = go("ex_env", &[digits[0], ("GEMMA_FAST_EXACT", "1")], &[]);
    let ex_arg = go("ex_arg", &digits, &["-exact"]);
    let every = format!("{SPEEDUPS},{}", CORRECTIONS.join(","));
    let all_off = go("all_off", &[digits[0], ("GEMMA_FAST_OFF", every.as_str())], &[]);
    let default = go("default", &digits, &[]);
    assert!(!ex_env.is_empty());
    assert_eq!(ex_env, ex_arg, "-exact and GEMMA_FAST_EXACT=1 give other numbers");
    assert_eq!(ex_env, all_off, "every change off is not the exact mode");
    assert_ne!(ex_env, default, "the default mode gives the exact numbers to 17 digits on this case; pick a case where it does not");
    let (le, me) = filter_log(&String::from_utf8_lossy(&read(&w, "ex_arg.log.txt")));
    let (ld, md) = filter_log(&String::from_utf8_lossy(&read(&w, "default.log.txt")));
    assert!(!me && md, "the log names the mode only in the default mode");
    let strip = |s: &str| s.lines().filter(|l| !l.starts_with("## Command Line Input")).collect::<Vec<_>>().join("\n");
    assert_eq!(strip(&le), strip(&ld));
    let (lo, mo) = filter_log(&String::from_utf8_lossy(&read(&w, "all_off.log.txt")));
    assert!(mo && lo.contains("") && String::from_utf8_lossy(&read(&w, "all_off.log.txt")).contains("changes on: none"));
    // GEMMA_FAST_EXACT=0 and empty are the default mode
    let z = go("zero", &[digits[0], ("GEMMA_FAST_EXACT", "0")], &[]);
    assert_eq!(z, default);
    // a name that is not a change stops the program
    let out = run_in(&w, &[("GEMMA_FAST_OFF", "lmm_sums,nothing")], &lmm);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("'nothing'"));
    // the list
    let out = run_in(&w, &[], &["changes"]);
    assert_eq!(out.status.code(), Some(0));
    let text = String::from_utf8_lossy(&out.stdout);
    for n in SPEEDUPS.split(',').chain(CORRECTIONS) { assert!(text.lines().any(|l| l == n), "{n} is not listed"); }
    // a correction is marked as one, a speed-up is not
    let what = |n: &str| text.lines().skip_while(|l| *l != n).nth(1).unwrap_or("").trim().to_string();
    for n in CORRECTIONS { assert!(what(n).starts_with("correction. "), "{n} is not marked as a correction: {}", what(n)); }
    for n in SPEEDUPS.split(',') { assert!(what(n).starts_with("speed-up. "), "{n} is not marked as a speed-up: {}", what(n)); }
    // the default mode gives the same bytes on the plain path, one thread and four
    let p = go("plain", &[digits[0], ("GEMMA_FAST_PLAIN", "1")], &[]);
    let t1 = go("t1", &[digits[0], ("GEMMA_FAST_THREADS", "1")], &[]);
    let t4 = go("t4", &[digits[0], ("GEMMA_FAST_THREADS", "4"), ("GEMMA_FAST_TEST_BAIL", "3")], &[]);
    assert_eq!(p, t1);
    assert_eq!(p, t4);
    let _ = std::fs::remove_dir_all(&w);
}

// ---------------------------------------------------------------------------------------
// The corrections of the default mode, each on input made here.

const EXACT: &[(&str, &str)] = &[("GEMMA_FAST_EXACT", "1")];
const DEFAULT: &[(&str, &str)] = &[];
/// The default mode with the speed-ups off: the exact mode's numbers and the corrections.
const ONLY: &[(&str, &str)] = &[("GEMMA_FAST_OFF", SPEEDUPS)];
/// The default mode on the plain path, and on three threads with some results computed again.
const PLAIN: &[(&str, &str)] = &[("GEMMA_FAST_PLAIN", "1")];
const BACK: &[(&str, &str)] = &[("GEMMA_FAST_THREADS", "3"), ("GEMMA_FAST_TEST_BAIL", "2")];

struct Ran { status: i32, stdout: String, stderr: String, name: String, dir: PathBuf }

impl Ran {
    fn file(&self, ext: &str) -> Vec<u8> { read(&self.dir, &format!("{}.{ext}", self.name)) }
    fn has(&self, ext: &str) -> bool { self.dir.join("output").join(format!("{}.{ext}", self.name)).exists() }
    fn assoc(&self) -> String { String::from_utf8(self.file("assoc.txt")).unwrap() }
    /// The line of the correction `name` on standard error, if the run has one. The log has
    /// the same sentence exactly when standard error has (and the run wrote a log).
    fn note(&self, name: &str) -> Option<String> {
        let line = notes_of(&self.stderr).into_iter().find(|n| n.0 == name).map(|n| n.1);
        if self.has("log.txt") {
            let log = String::from_utf8_lossy(&self.file("log.txt")).into_owned();
            let in_log = log.lines().find(|l| l.starts_with(&format!("## gemma_fast {name} = "))).map(|l| l.split_once(" = ").unwrap().1.to_string());
            assert_eq!(in_log, line.as_ref().map(|l| l.split_once(&format!("{name}: ")).unwrap().1.to_string()), "{}: the log and standard error do not say the same of {name}", self.name);
        }
        line
    }
    /// No correction other than those of `names` has a line.
    fn only_notes(&self, names: &[&str]) {
        for (n, l) in notes_of(&self.stderr) { assert!(names.contains(&n.as_str()), "{}: {l}", self.name); }
    }
}

/// One run in `w` with the output under `w/output/<o>.*`.
fn ran(w: &Path, env: &[(&str, &str)], args: &str, o: &str) -> Ran {
    let out = Command::new(bin()).current_dir(w)
        .env_remove("GEMMA_FAST_PLAIN").env_remove("GEMMA_FAST_TEST_BAIL").env_remove("GEMMA_FAST_OFF").env_remove("GEMMA_FAST_EXACT").env_remove("GEMMA_FAST_TEST_DIGITS")
        .env_remove("GEMMA_FAST_THREADS").env_remove("GEMMA_FAST_TEST_BRENT_STEPS").env_remove("GEMMA_FAST_TEST_PIECE").env_remove("GEMMA_FAST_TEST_ROUTES")
        .envs(env.iter().copied()).args(args.split_whitespace()).args(["-o", o]).output().unwrap();
    Ran { status: out.status.code().unwrap_or(-1), stdout: String::from_utf8_lossy(&out.stdout).into_owned(), stderr: String::from_utf8_lossy(&out.stderr).into_owned(), name: o.to_string(), dir: w.to_path_buf() }
}

/// The default mode with the speed-ups and the change `name` off.
fn off(name: &str) -> String { format!("{SPEEDUPS},{name}") }

fn is_nan(field: &str) -> bool { field.trim_start_matches('-') == "nan" }

/// The fields of two tables of results that differ: (SNP, column, the first's, the second's).
/// The tables must have the same rows.
fn differing(a: &str, b: &str) -> Vec<(String, String, String, String)> {
    let (la, lb): (Vec<&str>, Vec<&str>) = (a.lines().collect(), b.lines().collect());
    assert_eq!(la.len(), lb.len(), "the tables have other numbers of rows");
    assert_eq!(la[0], lb[0]);
    let head: Vec<&str> = la[0].split('\t').collect();
    let mut v = Vec::new();
    for (x, y) in la.iter().zip(&lb).skip(1) {
        let (fx, fy): (Vec<&str>, Vec<&str>) = (x.split('\t').collect(), y.split('\t').collect());
        assert_eq!(fx.len(), fy.len());
        for k in 0..fx.len() { if fx[k] != fy[k] { v.push((fx[1].to_string(), head[k].to_string(), fx[k].to_string(), fy[k].to_string())); } }
    }
    v
}

/// The field of the column `col` in the row of the SNP `rs`.
fn field(assoc: &str, rs: &str, col: &str) -> String {
    let k = assoc.lines().next().unwrap().split('\t').position(|c| c == col).unwrap_or_else(|| panic!("no column {col}"));
    let row = assoc.lines().find(|l| l.split('\t').nth(1) == Some(rs)).unwrap_or_else(|| panic!("no row of {rs}"));
    row.split('\t').nth(k).unwrap().to_string()
}

fn rows(assoc: &str) -> usize { assoc.lines().count().saturating_sub(1) }

/// `failed_fit`. The cohort of `tests/batch.rs` with the seed 208564395: with the SNP filters
/// off, the SNP rs351 is tested, which is a covariate; for the second trait its search for the
/// REML lambda gives a likelihood that is not a number and its search for the ML lambda does
/// not.
#[test]
fn failed_fit_what_a_snp_did_not_compute_is_nan() {
    let w = scratch("failed_fit");
    cohort::make_data(&w, 208564395, 83, 700);
    assert_eq!(ran(&w, EXACT, "-bfile d -gk 1", "k").status, 0);
    let odd = "-k output/k.cXX.txt -c d.covar.txt -maf 0 -miss 1 -r2 1 -notsnp -n 2";
    let plink = format!("-bfile d {odd}");
    let said = |r: &Ran| r.note("failed_fit");

    // -lmm 4: GEMMA writes the p_wald of the SNP before; beta and se are the score test's
    let ex = ran(&w, EXACT, &format!("{plink} -lmm 4"), "ex4");
    assert_eq!(ex.status, 0);
    let ea = ex.assoc();
    assert!(!is_nan(&field(&ea, "rs351", "p_wald")) && field(&ea, "rs351", "p_wald") == field(&ea, "rs350", "p_wald"), "the exact mode does not carry p_wald");
    assert!(!is_nan(&field(&ea, "rs351", "logl_H1")) && field(&ea, "rs351", "p_wald") != field(&ea, "rs352", "p_wald"));
    assert!(said(&ex).is_none());
    // the default mode with GEMMA's sums: the same table, but for that one field
    let on = ran(&w, ONLY, &format!("{plink} -lmm 4"), "on4");
    assert_eq!(on.status, 0);
    assert_eq!(differing(&ea, &on.assoc()), vec![("rs351".to_string(), "p_wald".to_string(), field(&ea, "rs350", "p_wald"), "nan".to_string())]);
    assert!(said(&on).unwrap().contains(": 1 SNP with"), "{}", on.stderr);
    // the default mode as it is, on the fast path, the plain path, and with results computed again
    let mut tables = Vec::new();
    for (tag, env) in [("d4", DEFAULT), ("p4", PLAIN), ("b4", BACK)] {
        let r = ran(&w, env, &format!("{plink} -lmm 4"), tag);
        assert_eq!(r.status, 0);
        let a = r.assoc();
        assert!(is_nan(&field(&a, "rs351", "p_wald")) && !is_nan(&field(&a, "rs351", "p_lrt")) && !is_nan(&field(&a, "rs351", "logl_H1")), "{tag}");
        assert_eq!(rows(&a), rows(&ea));
        assert_eq!(a.lines().filter(|l| l.split('\t').any(is_nan)).count(), on.assoc().lines().filter(|l| l.split('\t').any(is_nan)).count(), "{tag}: other rows with nan");
        assert!(said(&r).unwrap().contains(": 1 SNP with"), "{tag}: {}", r.stderr);
        tables.push(a);
    }
    assert!(tables.iter().all(|t| *t == tables[0]), "the default mode's table depends on the path");
    // switched off alone: GEMMA's row, and no line
    let no = ran(&w, &[("GEMMA_FAST_OFF", off("failed_fit").as_str())], &format!("{plink} -lmm 4"), "off4");
    assert_eq!(no.assoc(), ea);
    assert!(said(&no).is_none());
    let no = ran(&w, &[("GEMMA_FAST_OFF", "failed_fit")], &format!("{plink} -lmm 4"), "off4b");
    assert!(field(&no.assoc(), "rs351", "p_wald") == field(&no.assoc(), "rs350", "p_wald") && said(&no).is_none());

    // -lmm 1: GEMMA writes beta and se of the SNP before
    let ex = ran(&w, EXACT, &format!("{plink} -lmm 1"), "ex1");
    let ea = ex.assoc();
    for c in ["beta", "se"] { assert!(!is_nan(&field(&ea, "rs351", c)) && field(&ea, "rs351", c) == field(&ea, "rs350", c), "the exact mode does not carry {c}"); }
    assert!(is_nan(&field(&ea, "rs351", "p_wald")) && is_nan(&field(&ea, "rs351", "logl_H1")));
    let on = ran(&w, ONLY, &format!("{plink} -lmm 1"), "on1");
    assert_eq!(differing(&ea, &on.assoc()), vec![
        ("rs351".to_string(), "beta".to_string(), field(&ea, "rs350", "beta"), "nan".to_string()),
        ("rs351".to_string(), "se".to_string(), field(&ea, "rs350", "se"), "nan".to_string())]);
    assert!(said(&on).is_some());
    for (tag, env) in [("d1", DEFAULT), ("p1", PLAIN), ("b1", BACK)] {
        let r = ran(&w, env, &format!("{plink} -lmm 1"), tag);
        let a = r.assoc();
        assert!(is_nan(&field(&a, "rs351", "beta")) && is_nan(&field(&a, "rs351", "se")) && !is_nan(&field(&a, "rs351", "l_remle")), "{tag}");
        assert!(said(&r).unwrap().contains(": 1 SNP with"), "{tag}");
    }
    let no = ran(&w, &[("GEMMA_FAST_OFF", off("failed_fit").as_str())], &format!("{plink} -lmm 1"), "off1");
    assert_eq!(no.assoc(), ea);
    assert!(said(&no).is_none());

    // -lmm 2 and 3 carry nothing, and neither does BIMBAM input (every SNP starts at 0 there,
    // and the Wald test runs whatever the search gave): nothing to correct, and no line
    for (tag, args) in [("l2", format!("{plink} -lmm 2")), ("l3", format!("{plink} -lmm 3")),
                        ("g4", format!("-g d.geno.txt -p d.pheno.txt {odd} -lmm 4")), ("g1", format!("-g d.geno.txt -p d.pheno.txt {odd} -lmm 1"))] {
        let (ex, on, de) = (ran(&w, EXACT, &args, &format!("{tag}_ex")), ran(&w, ONLY, &args, &format!("{tag}_on")), ran(&w, DEFAULT, &args, &format!("{tag}_de")));
        assert_eq!(ex.status, 0, "{tag}");
        assert_eq!(ex.assoc(), on.assoc(), "{tag}");
        assert!(said(&on).is_none() && said(&de).is_none(), "{tag}");
    }
    // and no line where no search fails
    let fine = ran(&w, DEFAULT, "-bfile d -k output/k.cXX.txt -lmm 4 -n 1", "fine");
    assert_eq!(fine.status, 0);
    assert!(said(&fine).is_none() && !fine.assoc().contains("nan"));
    let _ = std::fs::remove_dir_all(&w);
}

/// `sqrt_negative`. The second trait of the set `tiny`: the estimate of lambda of the null
/// model is at the lower end of its range, and the variance of the estimate (minus one over
/// the second derivative of the likelihood there) is negative.
#[test]
fn sqrt_negative_the_root_of_a_negative_variance_is_nan() {
    let w = scratch("sqrt_negative");
    assert_eq!(ran(&w, EXACT, "-bfile data/tiny -gk 1", "k").status, 0);
    let args = "-bfile data/tiny -n 2 -k output/k.cXX.txt -lmm 4";
    let se_line = |r: &Ran| String::from_utf8_lossy(&r.file("log.txt")).lines().find(|l| l.starts_with("## se(pve) in the null model = ")).unwrap().rsplit(' ').next().unwrap().to_string();
    let said = |r: &Ran| r.note("sqrt_negative");
    let ex = ran(&w, EXACT, args, "ex");
    assert_eq!(ex.status, 0);
    let se: f64 = se_line(&ex).parse().unwrap();
    assert!(se.is_finite() && se > 0.0, "the exact mode writes no standard error: {se}");
    assert!(said(&ex).is_none());
    for (tag, env) in [("on", ONLY), ("de", DEFAULT), ("pl", PLAIN)] {
        let r = ran(&w, env, args, tag);
        assert_eq!(r.status, 0);
        assert_eq!(se_line(&r), "nan", "{tag}");
        assert!(r.stdout.contains("se(pve) =nan"), "{tag}");
        assert!(said(&r).unwrap().contains(": 1 square root of"), "{tag}: {}", r.stderr);
        r.only_notes(&["sqrt_negative"]);
        if tag == "on" {
            // everything else is the exact mode's
            assert_eq!(r.assoc(), ex.assoc());
            let strip = |x: &Ran| without_notes(&filter_log(&String::from_utf8_lossy(&x.file("log.txt"))).0, &["## se(pve) in the null model =", "## Command Line Input"]);
            assert_eq!(strip(&r), strip(&ex));
        }
    }
    let no = ran(&w, &[("GEMMA_FAST_OFF", off("sqrt_negative").as_str())], args, "off");
    assert_eq!(se_line(&no), se_line(&ex));
    assert_eq!(no.assoc(), ex.assoc());
    assert!(said(&no).is_none());
    // the first trait has a positive variance: no line
    let fine = ran(&w, DEFAULT, "-bfile data/tiny -k output/k.cXX.txt -lmm 4", "fine");
    assert!(said(&fine).is_none() && se_line(&fine).parse::<f64>().unwrap().is_finite());
    let _ = std::fs::remove_dir_all(&w);
}

/// `gsl_handler`. No input is known on which Brent's search runs out of its 100 steps, so the
/// test gives it one step (`GEMMA_FAST_TEST_BRENT_STEPS`, a switch for this test only). The
/// cohort of `tests/batch.rs` with the seed 1, trait 23, filters off: the test of the SNP that
/// is a covariate ends in an error of GSL, which stops the run in both modes.
#[test]
fn gsl_handler_an_error_of_gsl_stops_the_run_after_brent_ran_out_of_steps() {
    let w = scratch("gsl_handler");
    cohort::make_data(&w, 1, 83, 700);
    assert_eq!(ran(&w, EXACT, "-bfile d -gk 1", "k").status, 0);
    let args = "-bfile d -k output/k.cXX.txt -c d.covar.txt -lmm 1 -maf 0 -miss 1 -r2 1 -notsnp -n 23";
    let steps = ("GEMMA_FAST_TEST_BRENT_STEPS", "1");
    let said = |r: &Ran| r.note("gsl_handler");
    let stopped = |r: &Ran| r.status == 130 && r.stderr.contains("GSL ERROR: ") && !r.has("assoc.txt") && !r.has("log.txt");
    // with Brent's 100 steps the error of GSL stops the run, in both modes, and no correction acts
    let ex = ran(&w, EXACT, args, "ex");
    assert!(stopped(&ex), "the cohort has no error of GSL: status {}", ex.status);
    let de = ran(&w, DEFAULT, args, "de");
    assert!(stopped(&de) && said(&de).is_none());
    // Brent runs out of steps at an earlier SNP: GEMMA's handler stays off, the error of GSL is
    // ignored, and the run goes on to its end
    let ex1 = ran(&w, &[EXACT[0], steps], args, "ex1");
    assert_eq!(ex1.status, 0, "{}", ex1.stderr);
    assert!(ex1.has("assoc.txt") && !ex1.stderr.contains("GSL ERROR") && said(&ex1).is_none());
    // the default mode puts the handler back: the run stops where it stops with 100 steps, and says why
    for (tag, env) in [("on1", &[ONLY[0], steps][..]), ("de1", &[steps][..]), ("pl1", &[PLAIN[0], steps][..]), ("ba1", &[BACK[0], BACK[1], steps][..])] {
        let r = ran(&w, env, args, tag);
        assert!(stopped(&r), "{tag}: status {}: {}", r.status, r.stderr);
        assert!(said(&r).is_some(), "{tag}: {}", r.stderr);
        // Even without a log the run reports the five failed fits before the GSL stop.
        assert!(r.note("failed_fit").is_some_and(|l| l.starts_with("gemma_fast: failed_fit: 5 SNPs ")), "{tag}: {}", r.stderr);
        r.only_notes(&["failed_fit", "gsl_handler"]);
        assert_eq!(notes_of(&r.stderr).len(), 2, "{tag}: {}", r.stderr);
        let gsl = |x: &Ran| x.stderr.lines().find(|l| l.contains("GSL ERROR: ")).unwrap().rsplit("GSL ERROR: ").next().unwrap().to_string();
        if tag == "on1" { assert_eq!(gsl(&r), gsl(&ex), "another error than with 100 steps"); }
    }
    // switched off alone: GEMMA's behaviour
    let no = ran(&w, &[("GEMMA_FAST_OFF", "gsl_handler"), steps], args, "off1");
    assert_eq!(no.status, 0);
    assert!(said(&no).is_none() && no.has("assoc.txt"));
    // (a search that runs out of steps gives a likelihood that is not a number: `failed_fit` acts too)
    let no = ran(&w, &[("GEMMA_FAST_OFF", format!("{},failed_fit", off("gsl_handler")).as_str()), steps], args, "off1b");
    assert_eq!(no.status, 0);
    assert_eq!(no.assoc(), ex1.assoc());
    assert!(said(&no).is_none());
    // no line where Brent ran out of steps and no error of GSL follows
    let fine = ran(&w, &[steps], "-bfile d -k output/k.cXX.txt -lmm 1 -n 1", "fine");
    assert_eq!(fine.status, 0);
    assert!(said(&fine).is_none() && fine.assoc().contains("nan"), "Brent did not run out of steps");
    // in a batch the stop is that job's alone
    let b = ran(&w, &[steps], "batch -bfile d -k output/k.cXX.txt -c d.covar.txt -lmm 1 -maf 0 -miss 1 -r2 1 -notsnp --traits 1,23 -outdir output", "b");
    assert_eq!(b.status, 1);
    let table = String::from_utf8(b.file("jobs.tsv")).unwrap();
    let job = |id: &str| -> Vec<String> { table.lines().find(|l| l.starts_with(&format!("{id}\t"))).unwrap().split('\t').map(str::to_string).collect() };
    assert_eq!((job("b_1")[2].as_str(), job("b_1")[3].as_str()), ("ok", "0"), "{table}");
    assert_eq!((job("b_23")[2].as_str(), job("b_23")[3].as_str()), ("error", "130"), "{table}");
    assert!(job("b_23")[10].starts_with("GSL ERROR: "), "{table}");
    let own = ran(&w, &[steps], "-bfile d -k output/k.cXX.txt -c d.covar.txt -lmm 1 -maf 0 -miss 1 -r2 1 -notsnp -n 1", "own_1");
    assert_eq!(own.status, 0);
    assert_eq!(read(&w, "b_1.assoc.txt"), own.file("assoc.txt"));
    assert!(!w.join("output/b_23.assoc.txt").exists());
    let _ = std::fs::remove_dir_all(&w);
}

/// `bed_truncated`. The set `tiny` (12 people, 40 SNPs: 3 + 40 x 3 = 123 bytes) with a `.bed`
/// file cut to 100 bytes, with three bytes too many, and with other bytes at its start.
#[test]
fn bed_truncated_a_bed_file_of_the_wrong_size_stops_the_run() {
    let w = scratch("bed_truncated");
    assert_eq!(ran(&w, EXACT, "-bfile data/tiny -gk 1", "k").status, 0);
    let bed = std::fs::read(w.join("data/tiny.bed")).unwrap();
    assert_eq!(bed.len(), 123);
    let set = |name: &str, bytes: &[u8]| {
        std::fs::write(w.join(format!("{name}.bed")), bytes).unwrap();
        for e in ["bim", "fam"] { std::fs::copy(w.join(format!("data/tiny.{e}")), w.join(format!("{name}.{e}"))).unwrap(); }
    };
    set("short", &bed[..100]);
    set("long", &[&bed[..], b"abc"].concat());
    set("magic", &[&[0x6cu8, 0x1b, 0x00][..], &bed[3..]].concat());
    set("whole", &bed);
    let analyses = [("gk", "-gk 1", "cXX.txt"), ("lmm", "-k output/k.cXX.txt -lmm 1", "assoc.txt"), ("lm", "-lm 1", "assoc.txt"), ("mv", "-k output/k.cXX.txt -lmm 1 -n 1 2", "assoc.txt"), ("eigen", "-k output/k.cXX.txt -eigen", "eigenD.txt")];
    for (tag, analysis, ext) in analyses {
        // GEMMA reads the cut file to its end and beyond without a word
        let ex = ran(&w, EXACT, &format!("-bfile short {analysis}"), &format!("ex_{tag}"));
        if tag != "mv" { assert_eq!(ex.status, 0, "{tag}: {}", ex.stderr); }
        if tag == "gk" {
            let log = String::from_utf8_lossy(&ex.file("log.txt")).into_owned();
            let whole = ran(&w, EXACT, "-bfile whole -gk 1", "ex_whole");
            assert!(log.contains("## number of total SNPs/var = 40") && ex.file(ext) != whole.file(ext), "the exact mode sees the cut");
        }
        for (name, found) in [("short", 100), ("long", 126)] {
            let de = ran(&w, DEFAULT, &format!("-bfile {name} {analysis}"), &format!("de_{tag}_{name}"));
            assert_eq!(de.status, 2, "{tag} {name}: {}", de.stderr);
            let line = de.stderr.lines().last().unwrap();
            assert!(line.starts_with(&format!("gemma_fast: bed_truncated: {name}.bed has {found} bytes; 3 + 40 SNPs x 3 bytes (12 people) = 123 bytes are expected.")), "{tag} {name}: {line}");
            assert!(!de.has(ext) && !de.has("log.txt"), "{tag} {name}: a file was written");
        }
        let de = ran(&w, DEFAULT, &format!("-bfile magic {analysis}"), &format!("de_{tag}_magic"));
        assert_eq!(de.status, 2);
        assert!(de.stderr.lines().last().unwrap().starts_with("gemma_fast: bed_truncated: magic.bed does not start with the three bytes 6c 1b 01") && de.stderr.contains("it starts with 6c 1b 00"), "{}", de.stderr);
        // switched off alone: what GEMMA makes of the file
        let no = ran(&w, &[("GEMMA_FAST_OFF", off("bed_truncated").as_str())], &format!("-bfile short {analysis}"), &format!("off_{tag}"));
        assert_eq!(no.status, ex.status, "{tag}");
        assert_eq!(no.file(ext), ex.file(ext), "{tag}");
        // a file of the right size: no stop, no line
        let ok = ran(&w, DEFAULT, &format!("-bfile whole {analysis}"), &format!("ok_{tag}"));
        if tag != "mv" { assert_eq!(ok.status, 0, "{tag}: {}", ok.stderr); }
        assert!(!ok.stderr.contains("bed_truncated"), "{tag}");
    }
    // a batch: every job stops, with the message in the table
    let b = ran(&w, DEFAULT, "batch -bfile short -k output/k.cXX.txt -lmm 1 --traits 1,2 -outdir output", "b");
    assert_eq!(b.status, 1);
    let table = String::from_utf8(b.file("jobs.tsv")).unwrap();
    assert_eq!(table.lines().filter(|l| l.contains("\terror\t2\t") && l.contains("gemma_fast: bed_truncated: short.bed has 100 bytes")).count(), 2, "{table}");
    // a file that is not there is GEMMA's own stop, in both modes
    let none = ran(&w, DEFAULT, "-bfile data/absent -gk 1", "none");
    assert_eq!(none.status, 1);
    assert!(none.stdout.contains("error") && !none.stderr.contains("bed_truncated"));
    let _ = std::fs::remove_dir_all(&w);
}

/// [`ran`] with a limit of 16 blocks of 512 bytes on every file the program writes, and the
/// signal for it ignored: a write beyond the limit fails, as it does on a full disk, after
/// the part that fits was written.
#[cfg(unix)]
fn ran_limited(w: &Path, env: &[(&str, &str)], args: &str, o: &str) -> Ran {
    let out = Command::new("sh").current_dir(w).args(["-c", "trap '' XFSZ; ulimit -f 16; exec \"$@\"", "sh"]).arg(bin())
        .env_remove("GEMMA_FAST_PLAIN").env_remove("GEMMA_FAST_TEST_BAIL").env_remove("GEMMA_FAST_OFF").env_remove("GEMMA_FAST_EXACT").env_remove("GEMMA_FAST_TEST_DIGITS")
        .env_remove("GEMMA_FAST_THREADS").env_remove("GEMMA_FAST_TEST_BRENT_STEPS").env_remove("GEMMA_FAST_TEST_PIECE").env_remove("GEMMA_FAST_TEST_ROUTES")
        .envs(env.iter().copied()).args(args.split_whitespace()).args(["-o", o]).output().unwrap();
    Ran { status: out.status.code().unwrap_or(-1), stdout: String::from_utf8_lossy(&out.stdout).into_owned(), stderr: String::from_utf8_lossy(&out.stderr).into_owned(), name: o.to_string(), dir: w.to_path_buf() }
}

/// `output_truncated`. An output file that cannot be written whole: GEMMA tests the stream
/// only when it opens the file, so the file is cut where the first write failed, nothing says
/// so and the status is 0 (seen in the pinned binary with the output directory on a full
/// file system, with this limit on the size of a file, and with the file a link to
/// `/dev/full`; the exact mode left the same bytes in each). The default mode stops with
/// status 2 and leaves no part of the file.
#[cfg(unix)]
#[test]
fn output_truncated_a_file_that_cannot_be_written_whole_stops_the_run() {
    let w = scratch("output_truncated");
    assert_eq!(ran(&w, EXACT, "-bfile data/small -gk 1", "k").status, 0);
    let analyses = [
        ("gk", "-bfile data/small -gk 1", "cXX.txt"),
        ("eigen", "-bfile data/small -k output/k.cXX.txt -eigen", "eigenU.txt"),
        ("lmm", "-bfile data/small -k output/k.cXX.txt -lmm 4", "assoc.txt"),
        ("lmmb", "-g data/small.geno.txt -p data/small.pheno.txt -k output/k.cXX.txt -lmm 4", "assoc.txt"),
        ("lm", "-bfile data/small -lm 4", "assoc.txt"),
        ("mv", "-bfile data/small -k output/k.cXX.txt -lmm 4 -n 1 2", "assoc.txt"),
    ];
    for (tag, args, ext) in analyses {
        let whole = ran(&w, EXACT, args, &format!("whole_{tag}"));
        assert_eq!(whole.status, 0, "{tag}: {}", whole.stderr);
        let all = whole.file(ext);
        // the exact mode, as GEMMA: the part that fits, no word, status 0, and the log after it
        let ex = ran_limited(&w, EXACT, args, &format!("ex_{tag}"));
        let part = ex.file(ext);
        assert_eq!(ex.status, 0, "{tag}: {}", ex.stderr);
        assert!(!part.is_empty() && part.len() < all.len() && all.starts_with(&part), "{tag}: {} of {} bytes", part.len(), all.len());
        assert!(!ex.stdout.contains("error writing") && !ex.stderr.contains("gemma_fast:"), "{tag}: {}{}", ex.stdout, ex.stderr);
        assert_eq!(ex.stdout, whole.stdout, "{tag}");
        assert!(ex.has("log.txt"), "{tag}");
        // the default mode: the stop, and no part of the file
        let de = ran_limited(&w, DEFAULT, args, &format!("de_{tag}"));
        assert_eq!(de.status, 2, "{tag}: {}", de.stderr);
        let line = de.stderr.lines().last().unwrap();
        assert!(line.starts_with(&format!("gemma_fast: output_truncated: ./output//de_{tag}.{ext} could not be written whole (")), "{tag}: {line}");
        assert!(!de.has(ext) && !de.has("log.txt"), "{tag}: a file is left");
        // switched off alone: the exact mode's file and end
        let no = ran_limited(&w, &[("GEMMA_FAST_OFF", off("output_truncated").as_str())], args, &format!("off_{tag}"));
        assert_eq!(no.status, 0, "{tag}");
        assert_eq!(no.file(ext), part, "{tag}");
        // without the limit: the whole file, no stop, no line
        let ok = ran(&w, ONLY, args, &format!("ok_{tag}"));
        assert_eq!(ok.status, 0, "{tag}: {}", ok.stderr);
        assert_eq!(ok.file(ext), all, "{tag}");
        assert!(!ok.stderr.contains("output_truncated"), "{tag}");
    }
    // a batch: in the exact mode the part of each table, in the default mode every job an error
    let b = "batch -bfile data/small -k output/k.cXX.txt -lmm 4 --traits 1,2";
    let ex = ran_limited(&w, EXACT, b, "bx");
    assert_eq!(ex.status, 0, "{}", ex.stderr);
    for c in [1, 2] {
        let whole = ran(&w, EXACT, &format!("-bfile data/small -k output/k.cXX.txt -lmm 4 -n {c}"), &format!("bw_{c}")).file("assoc.txt");
        let part = read(&w, &format!("bx_{c}.assoc.txt"));
        assert!(!part.is_empty() && part.len() < whole.len() && whole.starts_with(&part), "job {c}");
    }
    let de = ran_limited(&w, DEFAULT, b, "bd");
    assert_eq!(de.status, 1, "{}", de.stderr);
    let table = String::from_utf8(de.file("jobs.tsv")).unwrap();
    assert_eq!(table.lines().filter(|l| l.contains("\terror\t2\t") && l.contains("gemma_fast: output_truncated: ") && l.contains(".assoc.txt could not be written whole")).count(), 2, "{table}");
    for c in [1, 2] { for e in ["assoc.txt", "assoc.txt.part", "log.txt"] { assert!(!w.join(format!("output/bd_{c}.{e}")).exists(), "bd_{c}.{e} is left"); } }
    // a file that takes no byte (a full disk from the first write on), and the log alone
    #[cfg(target_os = "linux")]
    {
        for (o, f) in [("fx", "cXX.txt"), ("fd", "cXX.txt"), ("lx", "log.txt"), ("ld", "log.txt")] { std::os::unix::fs::symlink("/dev/full", w.join(format!("output/{o}.{f}"))).unwrap(); }
        let ex = ran(&w, EXACT, "-bfile data/small -gk 1", "fx");
        assert!(ex.status == 0 && !ex.stdout.contains("error writing"), "{}", ex.stdout);
        let de = ran(&w, DEFAULT, "-bfile data/small -gk 1", "fd");
        assert_eq!(de.status, 2);
        assert!(de.stderr.lines().last().unwrap().starts_with("gemma_fast: output_truncated: ./output//fd.cXX.txt could not be written whole ("), "{}", de.stderr);
        // what is not a regular file is not removed
        assert!(std::fs::symlink_metadata(w.join("output/fd.cXX.txt")).is_ok());
        let whole = ran(&w, EXACT, "-bfile data/small -gk 1", "k").file("cXX.txt");
        let ex = ran(&w, EXACT, "-bfile data/small -gk 1", "lx");
        assert!(ex.status == 0 && !ex.stdout.contains("error writing") && ex.file("cXX.txt") == whole, "{}", ex.stdout);
        let de = ran(&w, DEFAULT, "-bfile data/small -gk 1", "ld");
        assert_eq!(de.status, 2);
        assert!(de.stderr.lines().last().unwrap().starts_with("gemma_fast: output_truncated: ./output//ld.log.txt could not be written whole ("), "{}", de.stderr);
        assert_eq!(de.file("cXX.txt"), whole, "the matrix was whole before the log failed");
    }
    // a file that cannot be opened is GEMMA's own line and status 0, in both modes
    std::fs::create_dir_all(w.join("output/dir.cXX.txt")).unwrap();
    for env in [EXACT, DEFAULT] {
        let r = ran(&w, env, "-bfile data/small -gk 1", "dir");
        assert_eq!(r.status, 0);
        assert!(r.stdout.contains("error writing file: ./output//dir.cXX.txt") && !r.stderr.contains("output_truncated"), "{}", r.stdout);
    }
    let _ = std::fs::remove_dir_all(&w);
}

/// The analyses that read a BIMBAM genotype file, and the file each writes.
const BIMBAM: [(&str, &str, &str); 4] = [
    ("gk", "-gk 1", "cXX.txt"),
    ("lmm", "-k output/k.cXX.txt -lmm 4", "assoc.txt"),
    ("lm", "-lm 4", "assoc.txt"),
    ("mv", "-k output/k.cXX.txt -lmm 1 -n 1 2", "assoc.txt"),
];

/// `last_line`. The genotype file of the set `small` with one more SNP at its end (a copy of
/// one that is analysed, under the name `rsLAST`), with and without the newline of that line.
#[test]
fn last_line_a_last_line_without_its_newline_is_read() {
    let w = scratch("last_line");
    assert_eq!(ran(&w, EXACT, "-g data/small.geno.txt -p data/small.pheno.txt -gk 1", "k").status, 0);
    let geno = std::fs::read_to_string(w.join("data/small.geno.txt")).unwrap();
    assert!(geno.ends_with('\n'));
    let first = ran(&w, EXACT, "-g data/small.geno.txt -p data/small.pheno.txt -lm 1", "first").assoc();
    let rs = first.lines().nth(1).unwrap().split('\t').nth(1).unwrap().to_string();
    let line = geno.lines().find(|l| l.split(',').next().map(str::trim) == Some(rs.as_str())).unwrap();
    let more = format!("{geno}rsLAST{}\n", &line[rs.len()..]);
    std::fs::write(w.join("ok.geno.txt"), &more).unwrap();
    std::fs::write(w.join("cut.geno.txt"), &more[..more.len() - 1]).unwrap();
    let said = |r: &Ran| r.note("last_line");
    for (tag, analysis, ext) in BIMBAM {
        let on = |file: &str| format!("-g {file}.geno.txt -p data/small.pheno.txt {analysis}");
        // GEMMA: the SNP of the last line is in no analysis
        let (ex_ok, ex_cut) = (ran(&w, EXACT, &on("ok"), &format!("{tag}_ex_ok")), ran(&w, EXACT, &on("cut"), &format!("{tag}_ex_cut")));
        assert_eq!((ex_ok.status, ex_cut.status), (0, 0), "{tag}");
        assert_ne!(ex_ok.file(ext), ex_cut.file(ext), "{tag}: the exact mode reads the last line");
        if ext == "assoc.txt" {
            assert!(ex_ok.assoc().contains("\trsLAST\t") && !ex_cut.assoc().contains("\trsLAST\t"), "{tag}");
            assert_eq!(rows(&ex_cut.assoc()) + 1, rows(&ex_ok.assoc()), "{tag}");
        }
        assert!(said(&ex_cut).is_none());
        // the default mode: the bytes of the run on the file that ends with a newline
        for (way, env) in [("de", DEFAULT), ("pl", PLAIN)] {
            let (ok, cut) = (ran(&w, env, &on("ok"), &format!("{tag}_{way}_ok")), ran(&w, env, &on("cut"), &format!("{tag}_{way}_cut")));
            assert_eq!((ok.status, cut.status), (0, 0), "{tag} {way}");
            assert!(!cut.file(ext).is_empty());
            assert_eq!(ok.file(ext), cut.file(ext), "{tag} {way}: the result depends on the last newline");
            assert!(said(&cut).is_some() && said(&ok).is_none(), "{tag} {way}");
            cut.only_notes(&["last_line"]);
            let counts = |r: &Ran| String::from_utf8_lossy(&r.file("log.txt")).lines().filter(|l| l.contains("SNPs/var")).map(str::to_string).collect::<Vec<_>>();
            assert_eq!(counts(&ok), counts(&cut), "{tag} {way}");
        }
        // switched off alone: GEMMA's result
        let no = ran(&w, &[("GEMMA_FAST_OFF", off("last_line").as_str())], &on("cut"), &format!("{tag}_off"));
        assert_eq!(no.file(ext), ex_cut.file(ext), "{tag}");
        assert!(said(&no).is_none());
    }
    // An incomplete last record changes whether the run stops. The failed
    // run has no log, so the correction must also be visible on stderr.
    std::fs::write(w.join("short.geno.txt"), format!("{geno}rsLAST,A,C,1")).unwrap();
    let args = "-g short.geno.txt -p data/small.pheno.txt -lm 1";
    let ex = ran(&w, EXACT, args, "short_ex");
    assert_eq!(ex.status, 0);
    assert_eq!(ex.assoc(), first);
    let de = ran(&w, DEFAULT, args, "short_de");
    assert_eq!(de.status, 130);
    assert!(de.stderr.contains("Parsing input file"));
    assert_eq!(de.stderr.matches("gemma_fast: last_line:").count(), 1);
    assert!(!de.has("log.txt") && !de.has("assoc.txt"));
    let _ = std::fs::remove_dir_all(&w);
}

/// `na_cr`. The genotype file of the set `small` with `NA` as the last person's genotype of
/// five more SNPs, with Unix and with Windows line ends; and the `.bim` file and a `-snps` file
/// with Windows line ends.
#[test]
fn na_cr_a_carriage_return_is_not_part_of_the_last_field() {
    let w = scratch("na_cr");
    assert_eq!(ran(&w, EXACT, "-g data/small.geno.txt -p data/small.pheno.txt -gk 1", "k").status, 0);
    let geno = std::fs::read_to_string(w.join("data/small.geno.txt")).unwrap();
    let analysed: Vec<String> = ran(&w, EXACT, "-g data/small.geno.txt -p data/small.pheno.txt -lm 1", "first").assoc().lines().skip(1).map(|l| l.split('\t').nth(1).unwrap().to_string()).collect();
    let chosen: Vec<&String> = analysed.iter().step_by(analysed.len() / 5).take(5).collect();
    let mut unix = String::new();
    for l in geno.lines() {
        let name = l.split(',').next().unwrap().trim();
        if chosen.iter().any(|c| *c == name) { unix.push_str(&l[..l.rfind(',').unwrap() + 1]); unix.push_str(" NA\n"); } else { unix.push_str(l); unix.push('\n'); }
    }
    // (the set has such lines of its own)
    let na_last = unix.lines().filter(|l| l.ends_with("NA")).count();
    assert!(na_last >= 5);
    let crlf = |t: &str| t.replace('\n', "\r\n");
    std::fs::write(w.join("unix.geno.txt"), &unix).unwrap();
    std::fs::write(w.join("win.geno.txt"), crlf(&unix)).unwrap();
    // (no line of this one ends in NA)
    let clean: String = geno.lines().map(|l| if l.ends_with("NA") { format!("{} 1\n", &l[..l.rfind(',').unwrap() + 1]) } else { format!("{l}\n") }).collect();
    std::fs::write(w.join("plain_win.geno.txt"), crlf(&clean)).unwrap();
    let said = |r: &Ran| r.note("na_cr");
    for (tag, analysis, ext) in BIMBAM {
        let on = |file: &str| format!("-g {file}.geno.txt -p data/small.pheno.txt {analysis}");
        // GEMMA: the pass that filters the SNPs (and the linear model) reads the genotype 0 for
        // `NA` and a carriage return, so the two files give other results
        let (ex_unix, ex_win) = (ran(&w, EXACT, &on("unix"), &format!("{tag}_ex_unix")), ran(&w, EXACT, &on("win"), &format!("{tag}_ex_win")));
        assert_eq!((ex_unix.status, ex_win.status), (0, 0), "{tag}");
        if tag == "lm" { assert_ne!(ex_unix.file(ext), ex_win.file(ext), "the exact mode's linear model takes NA and a carriage return as missing"); }
        if tag == "lmm" || tag == "lm" { let col = if tag == "lm" { "n_mis" } else { "n_miss" }; assert_ne!(field(&ex_unix.assoc(), chosen[0], col), field(&ex_win.assoc(), chosen[0], col), "{tag}"); }
        assert!(said(&ex_win).is_none());
        // the default mode: the bytes of the run on the Unix file
        for (way, env) in [("de", DEFAULT), ("pl", PLAIN)] {
            let (a, b) = (ran(&w, env, &on("unix"), &format!("{tag}_{way}_unix")), ran(&w, env, &on("win"), &format!("{tag}_{way}_win")));
            assert_eq!((a.status, b.status), (0, 0), "{tag} {way}");
            assert!(!b.file(ext).is_empty());
            assert_eq!(a.file(ext), b.file(ext), "{tag} {way}: the result depends on the line ends");
            assert!(said(&a).is_none(), "{tag} {way}");
            assert!(said(&b).unwrap().contains(&format!(": {na_last} lines of")), "{tag} {way}: {}", b.stderr);
            b.only_notes(&["na_cr"]);
        }
        let no = ran(&w, &[("GEMMA_FAST_OFF", off("na_cr").as_str())], &on("win"), &format!("{tag}_off"));
        assert_eq!(no.file(ext), ex_win.file(ext), "{tag}");
        assert!(said(&no).is_none());
        // Windows line ends and no NA at the end of a line: GEMMA reads the numbers as they are, and no line
        let (ex, de) = (ran(&w, EXACT, &on("plain_win"), &format!("{tag}_ex_plain")), ran(&w, ONLY, &on("plain_win"), &format!("{tag}_on_plain")));
        assert_eq!(ex.file(ext), de.file(ext), "{tag}");
        assert!(said(&de).is_none(), "{tag}");
    }
    // a .bim file with Windows line ends: GEMMA's second allele ends in a carriage return
    for e in ["bed", "fam"] { std::fs::copy(w.join(format!("data/small.{e}")), w.join(format!("win.{e}"))).unwrap(); }
    std::fs::write(w.join("win.bim"), crlf(&std::fs::read_to_string(w.join("data/small.bim")).unwrap())).unwrap();
    let (ex_unix, ex_win) = (ran(&w, EXACT, "-bfile data/small -lm 1", "bim_ex_unix"), ran(&w, EXACT, "-bfile win -lm 1", "bim_ex_win"));
    assert!(ex_win.assoc().contains("\r\t") && !ex_unix.assoc().contains('\r'));
    let (de_unix, de_win) = (ran(&w, DEFAULT, "-bfile data/small -lm 1", "bim_de_unix"), ran(&w, DEFAULT, "-bfile win -lm 1", "bim_de_win"));
    assert_eq!(de_unix.assoc(), de_win.assoc());
    assert_eq!(de_unix.assoc(), ex_unix.assoc());
    assert!(said(&de_win).unwrap().contains(": 400 lines of") && said(&de_unix).is_none(), "{}", de_win.stderr);
    assert_eq!(ran(&w, &[("GEMMA_FAST_OFF", off("na_cr").as_str())], "-bfile win -lm 1", "bim_off").assoc(), ex_win.assoc());
    // a -snps file with Windows line ends: GEMMA's names end in a carriage return, and no SNP has such a name
    let names: Vec<&str> = ex_unix.assoc().lines().skip(1).take(30).map(|l| l.split('\t').nth(1).unwrap()).collect::<Vec<_>>().into_iter().map(|s| Box::leak(s.to_string().into_boxed_str()) as &str).collect();
    std::fs::write(w.join("unix.snps.txt"), names.join("\n") + "\n").unwrap();
    std::fs::write(w.join("win.snps.txt"), names.join("\r\n") + "\r\n").unwrap();
    let (ex_unix, ex_win) = (ran(&w, EXACT, "-bfile data/small -lm 1 -snps unix.snps.txt", "snps_ex_unix"), ran(&w, EXACT, "-bfile data/small -lm 1 -snps win.snps.txt", "snps_ex_win"));
    assert_eq!((rows(&ex_unix.assoc()), rows(&ex_win.assoc())), (30, 0));
    let (de_unix, de_win) = (ran(&w, DEFAULT, "-bfile data/small -lm 1 -snps unix.snps.txt", "snps_de_unix"), ran(&w, DEFAULT, "-bfile data/small -lm 1 -snps win.snps.txt", "snps_de_win"));
    assert_eq!(de_unix.assoc(), de_win.assoc());
    assert_eq!(rows(&de_win.assoc()), 30);
    assert!(said(&de_win).unwrap().contains(": 30 lines of") && said(&de_unix).is_none());
    let _ = std::fs::remove_dir_all(&w);
}

/// `lmm_multiple_20000`. The set `wide` (21,000 SNPs) with `-snps`: the first 20,001 SNPs that
/// are analysed, the first 20,000 of them, and none.
#[test]
fn lmm_multiple_20000_the_empty_last_block_is_skipped() {
    let w = scratch("multiple");
    let files = "-g data/wide.geno.txt -p data/wide.pheno.txt";
    assert_eq!(ran(&w, EXACT, &format!("{files} -gk 1"), "k").status, 0);
    let all = ran(&w, EXACT, &format!("{files} -k output/k.cXX.txt -lmm 1"), "all").assoc();
    let names: Vec<&str> = all.lines().skip(1).map(|l| l.split('\t').nth(1).unwrap()).collect();
    assert!(names.len() > 20_001);
    std::fs::write(w.join("s20001.txt"), names[..20_001].join("\n") + "\n").unwrap();
    std::fs::write(w.join("s20000.txt"), names[..20_000].join("\n") + "\n").unwrap();
    std::fs::write(w.join("s0.txt"), "no_such_snp\n").unwrap();
    let said = |r: &Ran| r.note("lmm_multiple_20000");
    let stopped = |r: &Ran| r.status == 130 && r.stdout.contains("ERROR: Enforce failed for N>0 in src/fastblas.cpp at line 194 in fast_cblas_dgemm") && !r.has("assoc.txt");
    for lmm in ["1", "4"] {
        let on = |snps: &str| format!("{files} -k output/k.cXX.txt -lmm {lmm} -snps {snps}.txt");
        // GEMMA: 20,001 SNPs are analysed and written, 20,000 stop the run after the last SNP
        let ex1 = ran(&w, EXACT, &on("s20001"), &format!("ex1_{lmm}"));
        assert_eq!((ex1.status, rows(&ex1.assoc())), (0, 20_001));
        let ex0 = ran(&w, EXACT, &on("s20000"), &format!("ex0_{lmm}"));
        assert!(stopped(&ex0), "the exact mode does not stop: status {}", ex0.status);
        assert!(said(&ex0).is_none());
        // the default mode with GEMMA's sums: the rows of the run of 20,001 SNPs without its last
        let on0 = ran(&w, ONLY, &on("s20000"), &format!("on0_{lmm}"));
        assert_eq!(on0.status, 0, "{}", on0.stderr);
        let want = ex1.assoc();
        assert_eq!(on0.assoc(), want[..want.trim_end().rfind('\n').unwrap() + 1], "-lmm {lmm}");
        assert!(said(&on0).unwrap().contains(": 20000 SNPs were analysed"), "{}", on0.stderr);
        // the default mode as it is, on the fast and on the plain path
        let de1 = ran(&w, DEFAULT, &on("s20001"), &format!("de1_{lmm}")).assoc();
        for (way, env) in [("de", DEFAULT), ("pl", PLAIN)] {
            let r = ran(&w, env, &on("s20000"), &format!("{way}0_{lmm}"));
            assert_eq!(r.status, 0, "{way}");
            assert_eq!(r.assoc(), de1[..de1.trim_end().rfind('\n').unwrap() + 1], "-lmm {lmm} {way}");
            assert!(said(&r).is_some(), "{way}");
            r.only_notes(&["lmm_multiple_20000"]);
            assert!(said(&ran(&w, env, &on("s20001"), &format!("{way}1_{lmm}"))).is_none(), "{way}");
        }
        // switched off alone: GEMMA's stop
        let no = ran(&w, &[("GEMMA_FAST_OFF", off("lmm_multiple_20000").as_str())], &on("s20000"), &format!("off0_{lmm}"));
        assert!(stopped(&no) && said(&no).is_none());
    }
    // no SNP analysed: GEMMA stops in the same place; with a PLINK fileset it writes the header
    // of the table and ends with status 0, and so does the default mode here
    let none = format!("{files} -k output/k.cXX.txt -lmm 1 -snps s0.txt");
    assert!(stopped(&ran(&w, EXACT, &none, "none_ex")));
    let plink = ran(&w, EXACT, "-bfile data/wide -k output/k.cXX.txt -lmm 1 -snps s0.txt", "none_plink");
    assert_eq!((plink.status, plink.assoc().lines().count()), (0, 1));
    let de = ran(&w, DEFAULT, &none, "none_de");
    assert_eq!(de.status, 0);
    assert_eq!(de.assoc(), plink.assoc());
    assert!(said(&de).unwrap().contains(": no SNP was analysed"));
    let _ = std::fs::remove_dir_all(&w);
}

// ---------------------------------------------------------------------------------------
// Where a test has no answer: the two modes end alike.

/// Every correction off: the default mode's speed-ups alone, which must leave every discrete
/// outcome of the exact mode in place.
const SPEEDUPS_ONLY: &[(&str, &str)] = &[("GEMMA_FAST_OFF", "failed_fit,sqrt_negative,gsl_handler,bed_truncated,last_line,na_cr,lmm_multiple_20000,output_truncated"), ("GEMMA_FAST_TEST_DIGITS", "17"), ("GEMMA_FAST_THREADS", "1")];
const EXACT17: &[(&str, &str)] = &[("GEMMA_FAST_EXACT", "1"), ("GEMMA_FAST_TEST_DIGITS", "17"), ("GEMMA_FAST_THREADS", "1")];

/// What the runs of one cohort gave: [both 0, both 130, the exact mode alone 130, the default
/// mode alone 130, another pair of statuses], the runs with a row that has a `nan`, and the
/// problems.
#[derive(Default)]
struct Parting { ends: [usize; 5], with_nan: usize, problems: Vec<String> }

/// One cohort of `tests/common/cohort.rs` with the SNP filters off, so that the SNP that is a
/// covariate (and every SNP without variation) is tested: every trait but the one without a
/// value, `-lmm 1` and `-lmm 4`, from the PLINK and from the BIMBAM files, in the exact mode
/// and in the default mode with the corrections off. Everything discrete must be the same:
/// the exit status, standard output, standard error, whether a table is written, its rows,
/// every field that is not a number, every `nan`; and the numbers within the bounds of
/// [`bound`].
fn parting(seed: u64, n: usize, m: usize) -> Parting {
    let w = scratch(&format!("parting_{seed}"));
    cohort::make_data(&w, seed, n, m);
    assert_eq!(ran(&w, EXACT, "-bfile d -gk 1", "k").status, 0);
    let mut p = Parting::default();
    let mut worst = BTreeMap::new();
    for input in ["-bfile d", "-g d.geno.txt -p d.pheno.txt"] {
        for t in (1..=cohort::TRAITS).filter(|&t| t != 21) {
            for lmm in [1, 4] {
                let args = format!("{input} -k output/k.cXX.txt -c d.covar.txt -maf 0 -miss 1 -r2 1 -notsnp -n {t} -lmm {lmm}");
                let (ex, de) = (ran(&w, EXACT17, &args, "ex"), ran(&w, SPEEDUPS_ONLY, &args, "de"));
                let k = match (ex.status, de.status) { (0, 0) => 0, (130, 130) => 1, (130, 0) => 2, (0, 130) => 3, _ => 4 };
                p.ends[k] += 1;
                let mut bad = Vec::new();
                if ex.status != de.status { bad.push(format!("status {} in the exact mode, {} in the default mode", ex.status, de.status)); }
                if ex.stderr != de.stderr { bad.push("standard error differs".to_string()); }
                if ex.stdout != de.stdout { bad.push("standard output differs".to_string()); }
                if ex.has("assoc.txt") != de.has("assoc.txt") { bad.push("a table in one mode only".to_string()); }
                else if ex.has("assoc.txt") {
                    let (a, b) = (ex.assoc(), de.assoc());
                    if a.lines().skip(1).any(|l| l.split('\t').any(is_nan)) { p.with_nan += 1; }
                    bad.extend(compare_assoc("", &a, &b, &mut worst, &mut false));
                }
                for f in ["ex.assoc.txt", "de.assoc.txt", "ex.log.txt", "de.log.txt"] { let _ = std::fs::remove_file(w.join("output").join(f)); }
                if !bad.is_empty() { p.problems.push(format!("seed {seed}: gemma {args}: {}", bad[..bad.len().min(4)].join("; "))); }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&w);
    p
}

/// The seeds of [`parting`] on which the modes ended with different statuses before the rule
/// of `improved::lmm1` (a SNP whose test is ill-posed goes GEMMA's own route).
const PARTED: [u64; 4] = [1000, 1001, 1005, 208564395];

/// A SNP that is a combination of the covariates has no answer: GEMMA stops there in some
/// runs and writes a row without meaning in others, by the last bits of sums that should
/// cancel. The default mode must do what GEMMA does, run by run. On cohorts that parted
/// before the rule, and on fresh ones at every run of the test (their seeds are printed;
/// `GEMMA_FAST_SEED=<n>` gives the first, `GEMMA_FAST_PARTING_COHORTS=<n>` their number).
#[test]
fn the_modes_end_alike_where_a_test_is_ill_posed() {
    let fresh: usize = std::env::var("GEMMA_FAST_PARTING_COHORTS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let first: u64 = match std::env::var("GEMMA_FAST_SEED") {
        Ok(v) => v.parse().expect("GEMMA_FAST_SEED is a whole number"),
        Err(_) => std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64 % 1_000_000_007,
    };
    let only_fresh = std::env::var("GEMMA_FAST_PARTING_COHORTS").is_ok();
    let mut seeds: Vec<u64> = if only_fresh { Vec::new() } else { PARTED.to_vec() };
    seeds.extend((0..fresh as u64).map(|i| first + i));
    eprintln!("the seeds of the cohorts: {seeds:?}");
    let next = std::sync::atomic::AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(seeds.len().max(1));
    let parts: Vec<Parting> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|_| s.spawn(|| {
            let mut v = Vec::new();
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= seeds.len() { break; }
                // the cohorts that parted before are of 83 people and 700 SNPs; a fresh one has a size of its own
                let (n, m) = if PARTED.contains(&seeds[i]) { (83, 700) } else { (40 + (seeds[i] % 90) as usize, 300 + (seeds[i] / 7 % 500) as usize) };
                v.push(parting(seeds[i], n, m));
            }
            v
        })).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let mut ends = [0usize; 5];
    let (mut with_nan, mut problems) = (0usize, Vec::new());
    for p in parts { for k in 0..5 { ends[k] += p.ends[k]; } with_nan += p.with_nan; problems.extend(p.problems); }
    eprintln!("{} cohorts, {} runs per mode: both modes 0 in {}, both 130 in {}, the exact mode alone 130 in {}, the default mode alone 130 in {}, other statuses in {}; {} runs with nan in a row; {} runs with a difference",
              seeds.len(), ends.iter().sum::<usize>(), ends[0], ends[1], ends[2], ends[3], ends[4], with_nan, problems.len());
    for p in problems.iter().take(20) { eprintln!("    {p}"); }
    assert!(problems.is_empty(), "{} runs differ between the modes in more than last digits", problems.len());
}

// ---------------------------------------------------------------------------------------
// Random sets of options: the speed-ups of the default mode against the exact mode.

/// The cohorts of [`the_speed_ups_stay_within_the_bounds_under_random_options`]: the seed of
/// each (its people and SNPs follow from it).
const OPTION_COHORTS: [u64; 6] = [52301, 52302, 52303, 52304, 52305, 52306];

/// `sets` random command lines on the cohort of `seed`, each run in the exact mode and in the
/// default mode with the corrections off: the problems, and the largest differences.
fn option_sets(seed: u64, sets: usize) -> (Vec<String>, BTreeMap<String, Worst>, usize) {
    let w = scratch(&format!("options_{seed}"));
    let (n, m) = (50 + (seed % 7) as usize * 35, 250 + (seed % 5) as usize * 90);
    cohort::make_data(&w, seed, n, m);
    assert_eq!(ran(&w, EXACT, "-bfile d -gk 1", "k").status, 0);
    assert_eq!(ran(&w, EXACT, "-bfile d -gk 2", "k").status, 0);
    let mut rng = cohort::Rng(seed ^ 0x5eed_0915);
    let (mut problems, mut worst, mut tables) = (Vec::new(), BTreeMap::new(), 0usize);
    for i in 0..sets {
        let mut pick = |v: &[&str]| v[rng.below(v.len())].to_string();
        let input = pick(&["-bfile d", "-bfile d", "-g d.geno.txt -p d.pheno.txt"]);
        let kin = pick(&["-k output/k.cXX.txt", "-k output/k.cXX.txt", "-k output/k.sXX.txt"]);
        let lmm = pick(&["1", "2", "3", "4", "4", "4"]);
        let region = pick(&["", "", "-region 1", "-region 1", "-region 2", "-region 3", "-region 5", "-region 20", "-region 50", "-region 200"]);
        let range = pick(&["", "", "", "-lmin 0.001 -lmax 1000", "-lmin 0.01 -lmax 100", "-lmin 1e-6 -lmax 1e6", "-lmin 0.2 -lmax 5", "-lmax 10", "-lmin 0.1"]);
        let covar = pick(&["", "-c d.covar.txt"]);
        let filter = pick(&["", "", "-maf 0.05", "-maf 0 -miss 1 -r2 1", "-miss 0.02", "-notsnp", "-hwe 0.01"]);
        // every trait but the one without a value; the first six are whole
        let trait_ = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 15, 20, 22, 23][rng.below(14)];
        let args = [input.as_str(), kin.as_str(), "-n", &trait_.to_string(), "-lmm", lmm.as_str(), region.as_str(), range.as_str(), covar.as_str(), filter.as_str()]
            .iter().filter(|a| !a.is_empty()).copied().collect::<Vec<_>>().join(" ");
        let (ex, de) = (ran(&w, EXACT17, &args, "ex"), ran(&w, SPEEDUPS_ONLY, &args, "de"));
        let mut bad = Vec::new();
        if ex.status != de.status { bad.push(format!("status {} in the exact mode, {} in the default mode", ex.status, de.status)); }
        if ex.stderr != de.stderr { bad.push("standard error differs".to_string()); }
        if ex.stdout != de.stdout { bad.push("standard output differs".to_string()); }
        if ex.has("assoc.txt") != de.has("assoc.txt") { bad.push("a table in one mode only".to_string()); }
        else if ex.has("assoc.txt") {
            tables += 1;
            bad.extend(compare_assoc(&format!("seed {seed} set {i} ({args})"), &ex.assoc(), &de.assoc(), &mut worst, &mut false));
        }
        for f in ["ex.assoc.txt", "de.assoc.txt", "ex.log.txt", "de.log.txt"] { let _ = std::fs::remove_file(w.join("output").join(f)); }
        if !bad.is_empty() { problems.push(format!("seed {seed} set {i}: gemma {args}: {}", bad[..bad.len().min(4)].join("; "))); }
    }
    let _ = std::fs::remove_dir_all(&w);
    (problems, worst, tables)
}

/// The two speed-ups of the default mode (`lmm_sums`, `lmm_logdet`) under options drawn at
/// random: 60 command lines on each of six cohorts (360 calls per mode; from PLINK and from
/// BIMBAM files, either relationship matrix, every `-lmm`, `-region` from 1 to 200, ranges of
/// lambda, covariates, the SNP filters, traits with and without missing values). Everything
/// discrete must be the same in the two modes (the exit status, standard output and error,
/// the rows, every `nan`, every p-value on its side of 5e-8 and of 0.05) and every number
/// within the bound of its column ([`bound`], [`lrt_bound`]). The largest differences are
/// printed. `GEMMA_FAST_OPTION_SETS=<n>` gives the command lines per cohort,
/// `GEMMA_FAST_OPTION_SEED=<s>` six other cohorts (seeds s to s + 5).
#[test]
fn the_speed_ups_stay_within_the_bounds_under_random_options() {
    let sets: usize = std::env::var("GEMMA_FAST_OPTION_SETS").ok().and_then(|v| v.parse().ok()).unwrap_or(60);
    let seeds: Vec<u64> = match std::env::var("GEMMA_FAST_OPTION_SEED") {
        Ok(v) => { let s: u64 = v.parse().expect("GEMMA_FAST_OPTION_SEED is a whole number"); (s..s + 6).collect() }
        Err(_) => OPTION_COHORTS.to_vec(),
    };
    let parts: Vec<(Vec<String>, BTreeMap<String, Worst>, usize)> = std::thread::scope(|s| {
        let hs: Vec<_> = seeds.iter().map(|&seed| s.spawn(move || option_sets(seed, sets))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (mut problems, mut worst, mut tables): (Vec<String>, BTreeMap<String, Worst>, usize) = (Vec::new(), BTreeMap::new(), 0);
    for (p, w, t) in parts {
        problems.extend(p);
        tables += t;
        for (c, x) in w {
            let y = worst.entry(c).or_default();
            y.n += x.n; y.differ += x.differ; y.differ6 += x.differ6;
            if x.rel > y.rel { y.rel = x.rel; y.at = x.at; }
        }
    }
    eprintln!("{} cohorts {seeds:?}, {} command lines per mode, {tables} with a table in both; {} with a difference beyond the bounds", seeds.len(), seeds.len() * sets, problems.len());
    eprintln!("column      numbers  differ  at 6 digits  largest relative difference");
    for (c, w) in &worst { eprintln!("{c:<10} {:>8} {:>7} {:>12}  {:.3e}  {}", w.n, w.differ, w.differ6, w.rel, w.at); }
    for p in problems.iter().take(20) { eprintln!("    {p}"); }
    assert!(tables * 2 > seeds.len() * sets, "fewer than half of the command lines gave a table");
    assert!(problems.is_empty(), "{} command lines differ between the modes beyond the bounds", problems.len());
}

// ---------------------------------------------------------------------------------------
// What GEMMA has no result for is refused, in both modes.

/// `-pace 0`: GEMMA divides the number of the SNP by the display pace and dies of a division
/// by zero (SIGFPE, status 136) wherever it counts SNPs: the relationship matrix, `-lm`,
/// `-lmm` from a PLINK fileset or from fewer than 50 SNPs of a BIMBAM file, the multivariate
/// tests. Both modes refuse those runs with status 2 and write no file. `-eigen` counts no
/// SNP, and `-lmm` from 50 SNPs or more of a BIMBAM file takes the larger of the pace and a
/// fiftieth of the SNPs: those run, as in GEMMA (the bundled key holds their bytes).
#[test]
fn pace_0_is_refused_wherever_gemma_divides_by_it() {
    let w = scratch("pace0");
    assert_eq!(ran(&w, EXACT, "-bfile data/small -gk 1", "k").status, 0);
    assert_eq!(ran(&w, EXACT, "-g data/tiny.geno.txt -p data/tiny.pheno.txt -gk 1", "kt").status, 0);
    let refused = [
        "-bfile data/small -gk 1", "-bfile data/small -gk 2", "-g data/small.geno.txt -p data/small.pheno.txt -gk 1",
        "-bfile data/small -lm 1", "-g data/small.geno.txt -p data/small.pheno.txt -lm 4",
        "-bfile data/small -k output/k.cXX.txt -lmm 1", "-bfile data/small -k output/k.cXX.txt -lmm 4",
        "-g data/tiny.geno.txt -p data/tiny.pheno.txt -k output/kt.cXX.txt -lmm 4",
        "-bfile data/small -n 1 2 -k output/k.cXX.txt -lmm 1", "-g data/small.geno.txt -p data/small.pheno.txt -n 1 2 -k output/k.cXX.txt -lmm 4",
    ];
    for mode in [EXACT, DEFAULT, PLAIN, BACK] {
        for args in refused {
            let r = ran(&w, mode, &format!("{args} -pace 0"), "r");
            assert_eq!(r.status, 2, "{args}: {}", r.stderr);
            assert!(r.stderr.lines().last().unwrap_or("").starts_with("gemma_fast: -pace 0: "), "{args}: {}", r.stderr);
            for ext in ["log.txt", "assoc.txt", "cXX.txt", "sXX.txt"] { assert!(!r.has(ext), "{args}: wrote r.{ext}"); }
            // and a pace above 0 runs
            let fine = ran(&w, mode, &format!("{args} -pace 1"), "f");
            assert_eq!(fine.status, 0, "{args} -pace 1: {}", fine.stderr);
        }
        for args in ["-bfile data/small -k output/k.cXX.txt -eigen", "-g data/small.geno.txt -p data/small.pheno.txt -k output/k.cXX.txt -lmm 4"] {
            let r = ran(&w, mode, &format!("{args} -pace 0"), "e");
            assert_eq!(r.status, 0, "{args}: {}", r.stderr);
        }
    }
    let _ = std::fs::remove_dir_all(&w);
}
