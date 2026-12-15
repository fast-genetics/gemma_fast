// SPDX-License-Identifier: GPL-3.0-or-later
//! The bundled answer key: every case of `tests/key/cases.tsv`, run in its order in one work
//! directory (a later case reads the output of an earlier one), compared with what GEMMA
//! 0.98.5 wrote (`tests/key/manifest.tsv`: size and SHA-256 of each file of each case; the
//! files up to 200 kB are also in `tests/key/expected`, so that the first differing line can
//! be named). Compared: the exit status, standard output, standard error, and every file the
//! case wrote; the log without its lines on the machine and the clock (the rule of
//! `validation/key/log_filter.py`, repeated in `filter_log`).
//!
//! A case named `refused_*` is one on which GEMMA has no defined result (it dies of a division
//! by zero, or computes from memory it never wrote). The key holds GEMMA's exit status of it
//! as a record only; required of gemma_fast is the refusal: status 2, a last line of standard
//! error that starts with `gemma_fast: `, and no file written.
//!
//! `GEMMA_FAST_ONLY=<prefix>` compares only the cases whose name starts with the prefix
//! (every case is still run, for the files later ones read). `GEMMA_FAST_BIN=<path>` runs
//! another binary.
//!
//! Every run is in the exact mode (`GEMMA_FAST_EXACT=1`); `tests/modes.rs` runs the key in the
//! default mode. The key is run three ways, and each must give GEMMA's bytes: on the plain path
//! (`GEMMA_FAST_PLAIN=1`: the original's steps, one SNP after the other), and on the fast
//! path with one thread and with four (`GEMMA_FAST_THREADS`).
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")) }

/// The rule of validation/key/log_filter.py.
fn filter_log(text: &str) -> String {
    let drop = ["## Build profile", "## GCC version", "## OpenBlas", "##   arch", "##   threads", "##   parallel type", "## Date"];
    let head = "## Command Line Input = ";
    let mut out = String::new();
    for line in text.split_inclusive('\n') {
        if line.starts_with("## Computation Time:") { break; }
        if drop.iter().any(|d| line.starts_with(d)) { continue; }
        if let Some(rest) = line.strip_prefix(head) {
            out.push_str(head);
            out.push_str("gemma ");
            out.push_str(rest.split_once(' ').map(|x| x.1).unwrap_or(""));
        } else { out.push_str(line); }
    }
    out
}

fn sha(bytes: &[u8]) -> String { Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect() }

fn first_difference(got: &[u8], want: &[u8]) -> String {
    let (g, w) = (String::from_utf8_lossy(got), String::from_utf8_lossy(want));
    for (i, (a, b)) in g.lines().zip(w.lines()).enumerate() {
        if a != b { return format!("line {}:\n      got  {}\n      want {}", i + 1, a.chars().take(300).collect::<String>(), b.chars().take(300).collect::<String>()); }
    }
    format!("{} lines against {}", g.lines().count(), w.lines().count())
}

#[test]
fn the_bundled_key_on_the_plain_path() { run_key("plain", &[("GEMMA_FAST_PLAIN", "1")]); }

#[test]
fn the_bundled_key_on_one_thread() { run_key("t1", &[("GEMMA_FAST_THREADS", "1")]); }

#[test]
fn the_bundled_key_on_four_threads() { run_key("t4", &[("GEMMA_FAST_THREADS", "4")]); }

fn run_key(way: &str, env: &[(&str, &str)]) {
    let bin = std::env::var("GEMMA_FAST_BIN").unwrap_or_else(|_| env!("CARGO_BIN_EXE_gemma_fast").to_string());
    let only = std::env::var("GEMMA_FAST_ONLY").unwrap_or_default();
    let key = root().join("tests/key");
    let mut manifest: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for line in std::fs::read_to_string(key.join("manifest.tsv")).unwrap().lines() {
        let f: Vec<&str> = line.split('\t').collect();
        manifest.entry(f[0].to_string()).or_default().push((f[1].to_string(), f[3].to_string()));
    }
    let work = std::env::temp_dir().join(format!("gemma_fast_key_{}_{way}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(work.join("output")).unwrap();
    link_dir(&key.join("data"), &work.join("data"));
    let (mut n, mut bad, mut shown) = (0usize, 0usize, 0usize);
    for line in std::fs::read_to_string(key.join("cases.tsv")).unwrap().lines() {
        if line.is_empty() || line.starts_with('#') { continue; }
        let (name, args) = line.split_once('\t').unwrap();
        let before: Vec<String> = list(&work.join("output"));
        let out = Command::new(&bin).current_dir(&work).env_remove("GEMMA_FAST_PLAIN").env_remove("GEMMA_FAST_THREADS").env_remove("GEMMA_FAST_TEST_BAIL").env_remove("GEMMA_FAST_OFF").env_remove("GEMMA_FAST_TEST_DIGITS").env("GEMMA_FAST_EXACT", "1").envs(env.iter().copied()).args(args.split_whitespace()).args(["-outdir", "output", "-o", name]).output().unwrap();
        if !name.starts_with(&only) { continue; }
        n += 1;
        if name.starts_with("refused_") {
            assert!(manifest.contains_key(name), "{name} is not in the manifest");
            let err = String::from_utf8_lossy(&out.stderr).into_owned();
            let mut problems = Vec::new();
            if out.status.code() != Some(2) { problems.push(format!("status {:?}, not the 2 of a refusal", out.status.code())); }
            if !err.lines().last().unwrap_or("").starts_with("gemma_fast: ") { problems.push(format!("no line `gemma_fast: ...` at the end of standard error: {err}")); }
            for f in list(&work.join("output")) { if !before.contains(&f) { problems.push(format!("{f}: written by a run that is refused")); } }
            if !problems.is_empty() {
                bad += 1;
                eprintln!("{way}: {name}: gemma {args}");
                for p in &problems { eprintln!("    {p}"); }
            }
            continue;
        }
        let mut got: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        got.insert("stdout".into(), out.stdout);
        got.insert("stderr".into(), out.stderr);
        got.insert("status".into(), format!("{}\n", out.status.code().unwrap_or(-1)).into_bytes());
        for f in list(&work.join("output")) {
            if before.contains(&f) { continue; }
            let mut bytes = std::fs::read(work.join("output").join(&f)).unwrap();
            if f == format!("{name}.log.txt") { bytes = filter_log(&String::from_utf8_lossy(&bytes)).into_bytes(); }
            got.insert(f, bytes);
        }
        let want = manifest.get(name).unwrap_or_else(|| panic!("{name} is not in the manifest"));
        let mut problems = Vec::new();
        for (f, h) in want {
            match got.get(f) {
                None => problems.push(format!("{f}: not written")),
                Some(b) if &sha(b) != h => {
                    let e = key.join("expected").join(name).join(f);
                    let d = if e.exists() { first_difference(b, &std::fs::read(e).unwrap()) } else { format!("{} bytes, another hash (the file is in the manifest only)", b.len()) };
                    problems.push(format!("{f}: {d}"));
                }
                _ => {}
            }
        }
        for f in got.keys() { if !want.iter().any(|(w, _)| w == f) { problems.push(format!("{f}: written, and the original writes no such file")); } }
        if !problems.is_empty() {
            bad += 1;
            if shown < 12 { shown += 1; eprintln!("{way}: {name}: gemma {args}"); for p in &problems { eprintln!("    {p}"); } }
        }
    }
    let _ = std::fs::remove_dir_all(&work);
    assert!(n > 0, "no case was compared");
    assert!(bad == 0, "{way}: {bad} of {n} cases differ from GEMMA 0.98.5");
}

fn list(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    v.sort();
    v
}

/// The data directory in the work directory: a link where the system has them, else a copy.
fn link_dir(from: &Path, to: &Path) {
    #[cfg(unix)]
    { std::os::unix::fs::symlink(from, to).unwrap(); }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(to).unwrap();
        for e in std::fs::read_dir(from).unwrap() { let e = e.unwrap(); std::fs::copy(e.path(), to.join(e.file_name())).unwrap(); }
    }
}
