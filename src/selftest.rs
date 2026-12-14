// SPDX-License-Identifier: GPL-3.0-or-later
//! `gemma_fast selftest`: nine cases of the bundled answer key (`tests/key`), compiled into
//! the program with their data. Each is run by this same program in a fresh directory, in the
//! order of the key (a later case reads the matrix an earlier one wrote), and its exit status,
//! standard output, standard error and every file it writes are compared, byte for byte, with
//! what GEMMA 0.98.5 wrote; the log without its lines on the machine and the clock (the rule of
//! `validation/key/log_filter.py`). No tolerance on any platform.
//!
//! The relationship matrix of the set `small` is too large for `tests/key/expected` (the key
//! holds its size and SHA-256 only); the copy compared here is `examples/expected/gk1_small.cXX.txt`,
//! which `tests/selftest.rs` holds to the hash of the key.
use std::path::Path;
use std::process::Command;

macro_rules! data { ($f:literal) => { ($f, include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/key/data/", $f)).as_slice()) }; }
macro_rules! want { ($case:literal, $f:literal) => { ($f, include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/key/expected/", $case, "/", $f)).as_slice()) }; }

const DATA: &[(&str, &[u8])] = &[
    data!("small.bed"), data!("small.bim"), data!("small.fam"), data!("small.geno.txt"), data!("small.pheno.txt"),
    data!("tiny.bed"), data!("tiny.bim"), data!("tiny.fam"),
];

const KIN_SMALL: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/expected/gk1_small.cXX.txt"));

struct Case { name: &'static str, args: &'static str, want: &'static [(&'static str, &'static [u8])] }

const CASES: &[Case] = &[
    Case { name: "gk1_small", args: "-bfile data/small -gk 1",
        want: &[want!("gk1_small", "status"), want!("gk1_small", "stdout"), want!("gk1_small", "stderr"), want!("gk1_small", "gk1_small.log.txt"), ("gk1_small.cXX.txt", KIN_SMALL)] },
    Case { name: "gk1_small_bimbam", args: "-g data/small.geno.txt -p data/small.pheno.txt -gk 1",
        want: &[want!("gk1_small_bimbam", "status"), want!("gk1_small_bimbam", "stdout"), want!("gk1_small_bimbam", "stderr"), want!("gk1_small_bimbam", "gk1_small_bimbam.log.txt"), ("gk1_small_bimbam.cXX.txt", KIN_SMALL)] },
    Case { name: "gk1_tiny", args: "-bfile data/tiny -gk 1",
        want: &[want!("gk1_tiny", "status"), want!("gk1_tiny", "stdout"), want!("gk1_tiny", "stderr"), want!("gk1_tiny", "gk1_tiny.log.txt"), want!("gk1_tiny", "gk1_tiny.cXX.txt")] },
    Case { name: "eigen_tiny", args: "-bfile data/tiny -k output/gk1_tiny.cXX.txt -eigen",
        want: &[want!("eigen_tiny", "status"), want!("eigen_tiny", "stdout"), want!("eigen_tiny", "stderr"), want!("eigen_tiny", "eigen_tiny.log.txt"), want!("eigen_tiny", "eigen_tiny.eigenD.txt"), want!("eigen_tiny", "eigen_tiny.eigenU.txt")] },
    Case { name: "lmm4_small", args: "-bfile data/small -k output/gk1_small.cXX.txt -lmm 4",
        want: &[want!("lmm4_small", "status"), want!("lmm4_small", "stdout"), want!("lmm4_small", "stderr"), want!("lmm4_small", "lmm4_small.log.txt"), want!("lmm4_small", "lmm4_small.assoc.txt")] },
    Case { name: "lmm4_small_bimbam", args: "-g data/small.geno.txt -p data/small.pheno.txt -k output/gk1_small_bimbam.cXX.txt -lmm 4",
        want: &[want!("lmm4_small_bimbam", "status"), want!("lmm4_small_bimbam", "stdout"), want!("lmm4_small_bimbam", "stderr"), want!("lmm4_small_bimbam", "lmm4_small_bimbam.log.txt"), want!("lmm4_small_bimbam", "lmm4_small_bimbam.assoc.txt")] },
    Case { name: "mv4_small", args: "-bfile data/small -n 1 2 -k output/gk1_small.cXX.txt -lmm 4",
        want: &[want!("mv4_small", "status"), want!("mv4_small", "stdout"), want!("mv4_small", "stderr"), want!("mv4_small", "mv4_small.log.txt"), want!("mv4_small", "mv4_small.assoc.txt")] },
    Case { name: "lm4_small", args: "-bfile data/small -lm 4",
        want: &[want!("lm4_small", "status"), want!("lm4_small", "stdout"), want!("lm4_small", "stderr"), want!("lm4_small", "lm4_small.log.txt"), want!("lm4_small", "lm4_small.assoc.txt")] },
    Case { name: "err_k_wrong_size", args: "-bfile data/small -k output/gk1_tiny.cXX.txt -lmm 4",
        want: &[want!("err_k_wrong_size", "status"), want!("err_k_wrong_size", "stdout"), want!("err_k_wrong_size", "stderr")] },
];

/// The rule of validation/key/log_filter.py: the log without its lines on the build, the
/// machine and the clock, and with `gemma` for the program's path.
pub fn filter_log(text: &str) -> String {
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

fn first_difference(got: &[u8], want: &[u8]) -> String {
    let (g, w) = (String::from_utf8_lossy(got), String::from_utf8_lossy(want));
    for (i, (a, b)) in g.lines().zip(w.lines()).enumerate() {
        if a != b {
            return format!("line {}:\n      got  {}\n      want {}", i + 1, a.chars().take(200).collect::<String>(), b.chars().take(200).collect::<String>());
        }
    }
    format!("{} lines against {}, {} bytes against {}", g.lines().count(), w.lines().count(), got.len(), want.len())
}

fn list(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = match std::fs::read_dir(dir) {
        Ok(d) => d.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect(),
        Err(_) => Vec::new(),
    };
    v.sort();
    v
}

/// Runs the cases with the program `exe`. `Ok` is the line of a passed run, `Err` the lines of
/// a failed one (they start with `selftest FAILED:`).
pub fn run(exe: &Path) -> Result<String, String> {
    let work = std::env::temp_dir().join(format!("gemma_fast_selftest_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    let result = run_in(exe, &work);
    let _ = std::fs::remove_dir_all(&work);
    result
}

fn run_in(exe: &Path, work: &Path) -> Result<String, String> {
    let fail = |what: String| format!("selftest FAILED: {what}");
    for d in ["data", "output"] {
        std::fs::create_dir_all(work.join(d)).map_err(|e| fail(format!("cannot make {}: {e}", work.join(d).display())))?;
    }
    for (name, bytes) in DATA {
        std::fs::write(work.join("data").join(name), bytes).map_err(|e| fail(format!("cannot write {name}: {e}")))?;
    }
    let (mut files, mut problems) = (0usize, Vec::new());
    for case in CASES {
        let before = list(&work.join("output"));
        let out = Command::new(exe).current_dir(work).env("GEMMA_FAST_EXACT", "1").env_remove("GEMMA_FAST_OFF").env_remove("GEMMA_FAST_TEST_DIGITS").args(case.args.split_whitespace()).args(["-outdir", "output", "-o", case.name]).output()
            .map_err(|e| fail(format!("cannot run {}: {e}", exe.display())))?;
        let mut got: Vec<(String, Vec<u8>)> = vec![
            ("status".into(), format!("{}\n", out.status.code().unwrap_or(-1)).into_bytes()),
            ("stdout".into(), out.stdout),
            ("stderr".into(), out.stderr),
        ];
        for f in list(&work.join("output")) {
            if before.contains(&f) { continue; }
            let mut bytes = std::fs::read(work.join("output").join(&f)).map_err(|e| fail(format!("cannot read {f}: {e}")))?;
            if f == format!("{}.log.txt", case.name) { bytes = filter_log(&String::from_utf8_lossy(&bytes)).into_bytes(); }
            got.push((f, bytes));
        }
        for (f, want) in case.want {
            files += 1;
            match got.iter().find(|(g, _)| g == f) {
                None => problems.push(format!("{}: {f}: not written", case.name)),
                Some((_, b)) if b.as_slice() != *want => problems.push(format!("{}: {f}: {}", case.name, first_difference(b, want))),
                _ => {}
            }
        }
        for (g, _) in &got {
            if !case.want.iter().any(|(f, _)| f == g) { problems.push(format!("{}: {g}: written, and GEMMA writes no such file", case.name)); }
        }
    }
    if problems.is_empty() {
        Ok(format!("gemma_fast {} selftest: {} runs, {} outputs (exit status, standard output, standard error, files), every byte as GEMMA 0.98.5 wrote it: ok",
            env!("CARGO_PKG_VERSION"), CASES.len(), files))
    } else {
        let mut s = format!("selftest FAILED: {} of {} outputs differ from GEMMA 0.98.5", problems.len(), files);
        for p in problems.iter().take(20) { s.push_str("\n  "); s.push_str(p); }
        Err(s)
    }
}
