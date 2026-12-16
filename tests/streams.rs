// SPDX-License-Identifier: GPL-3.0-or-later
//! Standard output and standard error that cannot be written to: a pipe whose reader has
//! gone (`gemma_fast changes | head`), a full disk. The program must never end with a panic
//! (status 101). Its own commands, whose whole result is the text on standard output, say
//! that it could not be written and end with status 2; a run of GEMMA's command line goes on
//! without the stream, as GEMMA's `cout` and `cerr` do after a failed write.
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn bin() -> &'static str { env!("CARGO_BIN_EXE_gemma_fast") }

fn work_dir(tag: &str) -> PathBuf {
    let work = std::env::temp_dir().join(format!("gemma_fast_streams_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();
    work
}

/// A pipe nobody reads: its reading end is closed before the program starts, so the first
/// write fails, whatever the timing.
fn closed_pipe() -> Stdio {
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    Stdio::from(writer)
}

fn no_panic(stderr: &[u8], what: &str) {
    let text = String::from_utf8_lossy(stderr);
    assert!(!text.contains("panicked"), "{what}: {text}");
}

/// `gemma_fast changes | head`, `selftest` and the help of `batch` into a closed pipe: one
/// line that says so, status 2.
#[test]
fn an_own_command_into_a_closed_pipe_ends_with_a_message_and_status_2() {
    for args in [&["changes"][..], &["selftest"], &["batch", "-h"]] {
        let out = Command::new(bin()).args(args).stdout(closed_pipe()).stderr(Stdio::piped()).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        no_panic(&out.stderr, &args.join(" "));
        assert_eq!(out.status.code(), Some(2), "{args:?}: {err}");
        assert_eq!(err.lines().count(), 1, "{args:?}: {err}");
        assert!(err.starts_with("gemma_fast: cannot write to standard output: "), "{args:?}: {err}");
    }
}

/// The same commands with a reader are unchanged: the text, status 0, nothing on standard error.
#[test]
fn an_own_command_with_a_reader_writes_its_text() {
    let out = Command::new(bin()).arg("changes").output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0));
    assert!(out.stderr.is_empty());
    assert!(text.starts_with("The changes of the default mode of gemma_fast, in two kinds."), "{text}");
    for name in ["lmm_sums", "lmm_logdet", "failed_fit", "sqrt_negative", "gsl_handler", "bed_truncated", "last_line", "na_cr", "lmm_multiple_20000", "output_truncated"] {
        assert!(text.lines().any(|l| l == name), "{name} is not listed: {text}");
    }
    assert!(text.ends_with('\n') && !text.ends_with("\n\n"));
    let out = Command::new(bin()).args(["batch", "-h"]).output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out.stdout).contains("--traits"));
}

/// A full disk under standard output (`/dev/full` refuses every write as a full disk does).
#[cfg(target_os = "linux")]
#[test]
fn an_own_command_onto_a_full_disk_ends_with_a_message_and_status_2() {
    for args in [&["changes"][..], &["selftest"], &["batch", "-h"]] {
        let full = std::fs::OpenOptions::new().write(true).open("/dev/full").unwrap();
        let out = Command::new(bin()).args(args).stdout(full).stderr(Stdio::piped()).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        no_panic(&out.stderr, &args.join(" "));
        assert_eq!(out.status.code(), Some(2), "{args:?}: {err}");
        assert!(err.starts_with("gemma_fast: cannot write to standard output: ") && err.contains("os error 28"), "{args:?}: {err}");
    }
}

/// A run of GEMMA's command line and a batch whose standard output and standard error go
/// into closed pipes: the run ends as it does with readers, and its files are the same bytes.
#[test]
fn a_run_without_its_streams_writes_its_files() {
    let work = work_dir("run");
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/key/data");
    for f in ["tiny.bed", "tiny.bim", "tiny.fam"] { std::fs::copy(data.join(f), work.join(f)).unwrap(); }
    let run = |args: &str, outdir: &str, streams: bool| {
        let mut c = Command::new(bin());
        c.current_dir(&work).env("GEMMA_FAST_EXACT", "1").env("GEMMA_FAST_THREADS", "2").args(args.split_whitespace()).args(["-outdir", outdir]);
        if streams { c.stdout(Stdio::piped()).stderr(Stdio::piped()); } else { c.stdout(closed_pipe()).stderr(closed_pipe()); }
        c.output().unwrap()
    };
    // the relationship matrix first, with readers, for both directories
    for d in ["with", "without"] { assert_eq!(run("-bfile tiny -gk 1 -o k", d, true).status.code(), Some(0)); }
    for (name, args) in [
        ("gk", "-bfile tiny -gk 1 -o gk"),
        ("lmm", "-bfile tiny -k with/k.cXX.txt -lmm 4 -o lmm"),
        ("lm", "-bfile tiny -lm 4 -o lm"),
        // a stop of GEMMA with a line on standard error (status 130): a matrix that is not there
        ("stop", "-bfile tiny -k with/none.txt -lmm 1 -o stop"),
        ("batch", "batch -bfile tiny -k with/k.cXX.txt -lmm 1 --traits 1-2 -o batch"),
    ] {
        let a = run(args, "with", true);
        let b = run(args, "without", false);
        assert_ne!(b.status.code(), Some(101), "{name}: a panic");
        assert_eq!(a.status.code(), b.status.code(), "{name}");
        assert!(!a.stdout.is_empty() || !a.stderr.is_empty(), "{name} writes nothing to its streams: the case shows nothing");
    }
    let names = |d: &str| { let mut v: Vec<String> = std::fs::read_dir(work.join(d)).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect(); v.sort(); v };
    assert_eq!(names("with"), names("without"));
    let mut compared = 0;
    for f in names("with") {
        // the log holds the date and the times, the table of jobs nothing of the kind
        if f.ends_with(".log.txt") { continue; }
        assert_eq!(std::fs::read(work.join("with").join(&f)).unwrap(), std::fs::read(work.join("without").join(&f)).unwrap(), "{f}");
        compared += 1;
    }
    assert!(compared >= 6, "{compared} files compared: {:?}", names("with"));
    let _ = std::fs::remove_dir_all(&work);
}

/// Standard error onto a full disk: the run and the batch end as they do otherwise.
#[cfg(target_os = "linux")]
#[test]
fn a_run_with_standard_error_on_a_full_disk_ends_as_it_does_otherwise() {
    let work = work_dir("full");
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/key/data");
    for f in ["tiny.bed", "tiny.bim", "tiny.fam"] { std::fs::copy(data.join(f), work.join(f)).unwrap(); }
    for (args, status) in [
        ("-bfile tiny -gk 1 -outdir out -o k", 0),
        ("-bfile tiny -k out/none.txt -lmm 1 -outdir out -o stop", 130),
        ("batch -bfile tiny -k out/k.cXX.txt -lmm 1 --traits 1-2 -outdir out -o b", 0),
        ("batch -bfile tiny -k out/k.cXX.txt -lmm 1 -outdir out -o b", 2),
    ] {
        let full = || std::fs::OpenOptions::new().write(true).open("/dev/full").unwrap();
        let out = Command::new(bin()).current_dir(&work).env("GEMMA_FAST_EXACT", "1").args(args.split_whitespace()).stdout(full()).stderr(full()).output().unwrap();
        assert_eq!(out.status.code(), Some(status), "{args}");
    }
    assert!(work.join("out/b.jobs.tsv").exists());
    let _ = std::fs::remove_dir_all(&work);
}
