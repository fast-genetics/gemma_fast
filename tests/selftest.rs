// SPDX-License-Identifier: GPL-3.0-or-later
//! `gemma_fast selftest`: it passes with this program, it fails with another one, the word is
//! taken only when it stands alone, and the files it holds are those of the key.
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")) }
fn bin() -> &'static str { env!("CARGO_BIN_EXE_gemma_fast") }

#[test]
fn selftest_passes() {
    let out = Command::new(bin()).arg("selftest").output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{text}");
    assert_eq!(text.lines().count(), 1, "{text}");
    assert!(text.starts_with("gemma_fast ") && text.trim_end().ends_with("every byte as GEMMA 0.98.5 wrote it: ok"), "{text}");
    assert!(text.contains(" 9 runs, "), "{text}");
    assert!(out.stderr.is_empty());
}

/// A program that writes nothing and ends with status 0 is told apart from GEMMA.
#[test]
fn selftest_fails_with_another_program() {
    let other = if cfg!(windows) { PathBuf::from("C:\\Windows\\System32\\where.exe") } else { PathBuf::from("/bin/true") };
    if !other.exists() { return; }
    let lines = gemma_fast::selftest::run(&other).unwrap_err();
    assert!(lines.starts_with("selftest FAILED: "), "{lines}");
    assert!(lines.contains("gk1_small: gk1_small.cXX.txt: not written"), "{lines}");
}

/// `selftest` is this program's word only when it is the whole command line; anywhere else
/// GEMMA's own parsing has it, with GEMMA's message and status.
#[test]
fn selftest_with_more_words_is_gemmas() {
    let out = Command::new(bin()).args(["selftest", "-gk", "1"]).output().unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stdout).contains("error! unrecognized option: selftest"));
}

/// The relationship matrix of `small` is in the key by its hash only; the copy that selftest
/// and the example compare with has that hash.
#[test]
fn the_matrix_of_the_example_is_the_keys() {
    let bytes = std::fs::read(root().join("examples/expected/gk1_small.cXX.txt")).unwrap();
    let hash: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    let manifest = std::fs::read_to_string(root().join("tests/key/manifest.tsv")).unwrap();
    for case in ["gk1_small", "gk1_small_bimbam"] {
        let line = manifest.lines().find(|l| l.starts_with(&format!("{case}\t{case}.cXX.txt\t"))).unwrap();
        assert_eq!(line.split('\t').nth(3).unwrap(), hash, "{case}");
    }
}
