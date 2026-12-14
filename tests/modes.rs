// SPDX-License-Identifier: GPL-3.0-or-later
//! The default mode against the exact mode, on the whole bundled key.
//!
//! Every case of `tests/key/cases.tsv` is run twice, in the exact mode (`GEMMA_FAST_EXACT=1`,
//! GEMMA's bytes, which `tests/key.rs` holds to the key) and in the default mode, with every
//! number of `.assoc.txt` written with 17 digits after the point (`GEMMA_FAST_TEST_DIGITS`),
//! so that a difference below GEMMA's six digits is seen. The two runs must agree:
//!
//! * the exit status, standard output, standard error and every file other than
//!   `.assoc.txt`, the relationship matrices and the log byte for byte; the log but for the
//!   one line that names the mode; the relationship matrices to [`KIN_BOUND`] of their
//!   largest element (in the matrix, "at 6 digits" counts the printed elements that differ);
//! * in `.assoc.txt` the header, the number of rows, every field that is not a number, which
//!   numbers are `nan` or infinite, and every p-value on the same side of 5e-8 and of 0.05;
//! * every number within the bound of its column ([`bound`]), relative to the larger of the
//!   two values (`beta` relative to its standard error).
//!
//! The largest differences per column are printed (`--nocapture`);
//! `GEMMA_FAST_MODES_OFF=name[,name]` runs the default mode with those changes off, so that
//! each change can be measured alone. Further tests: the
//! switches (`-exact`, `GEMMA_FAST_OFF`, `gemma_fast changes`) and the vector kernels.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")) }
fn bin() -> String { std::env::var("GEMMA_FAST_BIN").unwrap_or_else(|_| env!("CARGO_BIN_EXE_gemma_fast").to_string()) }

const MODE_LINE: &str = "## gemma_fast mode  = default";

/// The largest relative difference allowed between the two modes, per column of
/// `.assoc.txt`. The reasons are in docs/IMPROVED_MODE.md: lambda is the optimum of a search
/// that stops at a relative step of 1e-5, and the sums it rests on differ in their last bits,
/// so lambda can move within that tolerance; what is computed from lambda moves with it.
fn bound(col: &str) -> f64 {
    match col {
        "logl_H1" => 1e-9,
        "l_remle" | "l_mle" => 1e-4,
        "beta" => 1e-5,         // relative to se
        "se" => 1e-5,
        c if c.starts_with("p_") => 1e-4,
        _ => 0.0,                 // af and the rest: computed the same way in both modes
    }
}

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
                    if rel > bound(col) { problems.push(format!("row {r} {col}: {y} against {x}, relative difference {rel:.3e} above {:.0e}", bound(col))); }
                }
                _ => if x != y { problems.push(format!("row {r} {col}: '{y}' against '{x}'")); },
            }
        }
    }
    problems
}

/// The largest difference allowed in a relationship matrix (`kin_sym`), relative to the
/// largest element of the matrix: the product of the last block of SNPs over fewer columns is
/// split into other partial sums by the kernel, which can move the last of the ten printed
/// digits of an element.
const KIN_BOUND: f64 = 2e-9;

/// Compares two relationship matrices as GEMMA writes them: the same shape, every element
/// within [`KIN_BOUND`] of the largest one.
fn compare_matrix(ex: &str, im: &str, worst: &mut BTreeMap<String, Worst>, case: &str) -> Option<String> {
    if ex == im { return None; }
    let parse = |t: &str| -> Vec<Vec<f64>> { t.lines().map(|l| l.split('\t').map(|v| v.parse::<f64>().unwrap_or(f64::NAN)).collect()).collect() };
    let (a, b) = (parse(ex), parse(im));
    if a.len() != b.len() || a.iter().zip(&b).any(|(x, y)| x.len() != y.len()) { return Some("another shape".into()); }
    let scale = a.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    let w = worst.entry("(matrix)".to_string()).or_default();
    let mut bad = None;
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        for (j, (u, v)) in x.iter().zip(y).enumerate() {
            w.n += 1;
            if u.to_bits() == v.to_bits() { continue; }
            if u.is_nan() || v.is_nan() { bad = Some(format!("element {i},{j}: {v} against {u}")); continue; }
            w.differ += 1;
            w.differ6 += 1;
            let rel = (u - v).abs() / scale;
            if rel > w.rel { w.rel = rel; w.at = format!("{case} element {i},{j}: {u} / {v}"); }
            if rel > KIN_BOUND { bad = Some(format!("element {i},{j}: {v} against {u}, {rel:.3e} of the largest element")); }
        }
    }
    bad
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
    for ((name, args, e), (_, _, d)) in exact.iter().zip(&default) {
        let mut problems = Vec::new();
        let (mut differs, mut six) = (false, false);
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
                if lx != ly { problems.push(format!("{f}: differs beyond the line of the mode")); }
            } else if f.ends_with(".assoc.txt") {
                if x != y { differs = true; }
                problems.extend(compare_assoc(name, &String::from_utf8_lossy(x), &String::from_utf8_lossy(y), &mut worst, &mut six).into_iter().map(|p| format!("{f}: {p}")));
            } else if f.ends_with(".cXX.txt") || f.ends_with(".sXX.txt") {
                if let Some(p) = compare_matrix(&String::from_utf8_lossy(x), &String::from_utf8_lossy(y), &mut worst, name) { problems.push(format!("{f}: {p}")); }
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
    let all_off = go("all_off", &[digits[0], ("GEMMA_FAST_OFF", "lmm_sums,lmm_logdet,kin_sym")], &[]);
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
    for n in ["lmm_sums", "lmm_logdet", "kin_sym"] { assert!(text.lines().any(|l| l == n), "{n} is not listed"); }
    // the default mode gives the same bytes on the plain path, one thread and four
    let p = go("plain", &[digits[0], ("GEMMA_FAST_PLAIN", "1")], &[]);
    let t1 = go("t1", &[digits[0], ("GEMMA_FAST_THREADS", "1")], &[]);
    let t4 = go("t4", &[digits[0], ("GEMMA_FAST_THREADS", "4"), ("GEMMA_FAST_TEST_BAIL", "3")], &[]);
    assert_eq!(p, t1);
    assert_eq!(p, t4);
    let _ = std::fs::remove_dir_all(&w);
}
