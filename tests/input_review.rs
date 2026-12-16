// SPDX-License-Identifier: GPL-3.0-or-later
//! Regressions from the independent review. Both modes must refuse unreadable
//! inputs before a changed set of markers can be mistaken for a successful run.
use flate2::{write::GzEncoder, Compression};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const Y: &[u8] = include_bytes!("key/data/tiny.pheno.txt");
const FIRST: &[u8] = b"rs1,A,T,1,0,1,1,0,1,0,1,1,1,1,1\n";
const SECOND: &[u8] = b"rs2,T,C,2,1,1,2,2,1,0,0,0,2,2,0\n";

fn work(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gemma_fast_input_{}_{tag}", std::process::id()));
    fs::create_dir(&d).unwrap();
    fs::write(d.join("y"), Y).unwrap();
    fs::write(d.join("g"), [FIRST, SECOND].concat()).unwrap();
    d
}

fn run(d: &Path, mode: &str, name: &str, args: &str) -> Output {
    let bin = std::env::var("GEMMA_FAST_BIN").unwrap_or_else(|_| env!("CARGO_BIN_EXE_gemma_fast").to_string());
    Command::new(bin).current_dir(d)
        .env("GEMMA_FAST_EXACT", mode).env("GEMMA_FAST_THREADS", "1")
        .args(args.split_whitespace()).args(["-o", name]).output().unwrap()
}

fn refused(d: &Path, mode: &str, name: &str, args: &str, message: &str) {
    let r = run(d, mode, name, args);
    let err = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(2), "{name}: {err}");
    assert!(err.contains(message), "{name}: {err}");
    for suffix in ["assoc.txt", "log.txt"] {
        assert!(!d.join(format!("output/{name}.{suffix}")).exists());
    }
}

fn gzip(data: &[u8]) -> Vec<u8> {
    let mut gz = GzEncoder::new(Vec::new(), Compression::default());
    gz.write_all(data).unwrap();
    gz.finish().unwrap()
}

fn bad_crc(mut gz: Vec<u8>) -> Vec<u8> {
    let pos = gz.len() - 8;
    gz[pos] ^= 1;
    gz
}

#[test]
fn gzip_error_after_complete_rows_is_not_eof() {
    let d = work("gzip");
    let (a, b) = (gzip(FIRST), gzip(SECOND));
    let both = [&a[..], &b[..]].concat();
    fs::write(d.join("both"), &both).unwrap();
    // Terminal zero padding spans a buffer boundary. It cannot conceal a
    // damaged member, trailing garbage or a later member.
    let padding = vec![0; 70_000];
    fs::write(d.join("padded"), [&both[..], &padding].concat()).unwrap();
    fs::write(d.join("junk"), [&both[..], b"garbage"].concat()).unwrap();
    fs::write(d.join("after_padding"), [&both[..], &padding, b"x"].concat()).unwrap();
    fs::write(d.join("between"), [&a[..], &[0], &b].concat()).unwrap();
    fs::write(d.join("bad_padded"), [&bad_crc(both)[..], &padding].concat()).unwrap();
    fs::write(d.join("bad_first"), [bad_crc(a.clone()), b.clone()].concat()).unwrap();
    fs::write(d.join("bad_last"), [a.clone(), bad_crc(b.clone())].concat()).unwrap();
    fs::write(d.join("short"), &a[..a.len()-1]).unwrap();
    fs::write(d.join("bad_y"), bad_crc(gzip(Y))).unwrap();
    for mode in ["0", "1"] {
        for g in ["g", "both", "padded"] {
            assert!(run(&d, mode, g, &format!("-g {g} -p y -lm 4")).status.success());
        }
        let plain = fs::read_to_string(d.join("output/g.assoc.txt")).unwrap();
        assert_eq!(plain.lines().count(), 3);
        assert_eq!(plain, fs::read_to_string(d.join("output/both.assoc.txt")).unwrap());
        assert_eq!(plain, fs::read_to_string(d.join("output/padded.assoc.txt")).unwrap());
        // The genotypes stream in the first pass, the phenotypes are read in full.
        for g in ["bad_first", "bad_last", "short", "bad_padded", "junk", "after_padding", "between"] {
            refused(&d, mode, g, &format!("-g {g} -p y -lm 4"), &format!("cannot read gzip input {g}"));
        }
        refused(&d, mode, "y", "-g g -p bad_y -lm 4", "cannot read gzip input bad_y");
    }
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn distinct_marker_ids_must_not_turn_into_the_same_key() {
    let d = work("markers");
    let mut latin = [FIRST, SECOND].concat();
    latin[2] = 0xe9;
    latin[FIRST.len()+2] = 0xf1;
    fs::write(d.join("latin"), latin).unwrap();
    fs::write(d.join("requested"), b"rs\xe9\n").unwrap();
    fs::write(d.join("unicode"), ["rsé".as_bytes(), &FIRST[3..], "rsñ".as_bytes(), &SECOND[3..]].concat()).unwrap();
    fs::write(d.join("one"), "rsé\n").unwrap();
    fs::write(d.join("anno"), b"rs\xe9,1,1\nrs\xf1,2,1\n").unwrap();
    for mode in ["0", "1"] {
        refused(&d, mode, "subset", "-g latin -p y -snps requested -lm 4", "requested: invalid UTF-8");
        refused(&d, mode, "all", "-g latin -p y -lm 4", "latin: invalid UTF-8");
        refused(&d, mode, "anno", "-g g -p y -a anno -lm 4", "anno: invalid UTF-8");
        assert!(run(&d, mode, "ok", "-g unicode -p y -snps one -lm 4").status.success());
        let assoc = fs::read_to_string(d.join("output/ok.assoc.txt")).unwrap();
        let ids: Vec<_> = assoc.lines().skip(1).map(|row| row.split('\t').nth(1).unwrap()).collect();
        assert_eq!(ids, ["rsé"]);
    }
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn annotation_errors_quote_the_same_bytes_as_gemma() {
    let d = work("diagnostic");
    let cases: &[(&[u8], &[u8])] = &[
        (b"rs1,X49,2\n", b"rs1 in src/gemma_io.cpp at line 308 in ReadFile_anno\n"),
        (b"\x1f\x8b\x08\0binary", b"\x1f\x8b\x08 in src/gemma_io.cpp at line 301 in ReadFile_anno\n"),
        (b"rs1\n", b"rs1 Bad format in src/gemma_io.cpp at line 301 in ReadFile_anno\n"),
    ];
    for &(line, message) in cases {
        fs::write(d.join("anno"), line).unwrap();
        for mode in ["0", "1"] {
            let r = run(&d, mode, "bad", "-g g -p y -a anno -lm 4");
            assert_eq!(r.status.code(), Some(130));
            assert!(r.stdout.ends_with(&[&b"ERROR: Enforce failed for "[..], message].concat()), "{:?}", r.stdout);
        }
    }
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn corrupt_genotypes_fail_every_affected_batch_job() {
    let d = work("batch");
    fs::write(d.join("damaged"), bad_crc(gzip(&[FIRST, SECOND].concat()))).unwrap();
    fs::write(d.join("k"), include_bytes!("key/expected/gk1_tiny_bimbam/gk1_tiny_bimbam.cXX.txt")).unwrap();
    for mode in ["0", "1"] {
        let r = run(&d, mode, "bad", "batch -g damaged -p y -k k -lmm 4 --traits 1-2");
        assert_eq!(r.status.code(), Some(1), "{}", String::from_utf8_lossy(&r.stderr));
        let table = fs::read_to_string(d.join("output/bad.jobs.tsv")).unwrap();
        assert_eq!(table.lines().count(), 3);
        for row in table.lines().skip(1) {
            assert!(row.contains("\terror\t2\t") && row.contains("cannot read gzip input damaged"), "{row}");
        }
        assert_eq!(fs::read_dir(d.join("output")).unwrap().count(), 1);
    }
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn plink_marker_and_sample_names_are_also_checked() {
    let d = work("plink");
    let bim = include_bytes!("key/data/tiny.bim");
    let fam = include_bytes!("key/data/tiny.fam");
    fs::write(d.join("p.bed"), include_bytes!("key/data/tiny.bed")).unwrap();
    for (name, data) in [("p.bim", &bim[..]), ("p.fam", &fam[..])] {
        fs::write(d.join("p.bim"), bim).unwrap();
        fs::write(d.join("p.fam"), fam).unwrap();
        let mut invalid = data.to_vec();
        let second = data.iter().position(|c| c.is_ascii_whitespace()).unwrap() + 1;
        invalid[second] = 0xff;
        fs::write(d.join(name), invalid).unwrap();
        for mode in ["0", "1"] {
            refused(&d, mode, "bad", "-bfile p -lm 4", &format!("{name}: invalid UTF-8"));
        }
    }
    fs::remove_dir_all(d).unwrap();
}
