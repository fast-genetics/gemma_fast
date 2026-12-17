// SPDX-License-Identifier: GPL-3.0-or-later
//! Batch regressions from the independent review of 0.1.0. The associations
//! and logs of each job have a separate reference in tests/batch.rs.
use std::fs;
use std::path::PathBuf;
use std::process::Command;

const INPUT: &[&str] = &[
    "-g", "tests/key/data/small.geno.txt", "-p", "tests/key/data/small.pheno.txt",
    "-a", "tests/key/data/small.anno.txt", "-loco", "2",
];

fn command() -> Command {
    let mut c = Command::new(std::env::var_os("GEMMA_FAST_BIN").unwrap_or_else(|| env!("CARGO_BIN_EXE_gemma_fast").into()));
    c.env_remove("GEMMA_FAST_OFF").env_remove("GEMMA_FAST_EXACT").env_remove("GEMMA_FAST_PLAIN");
    c
}

struct Work(PathBuf);

impl Work {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("gemma_fast_batch_review_{}_{name}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let kin = command().args(INPUT).args(["-gk", "1", "-o", "k", "-outdir"]).arg(&dir).output().unwrap();
        assert!(kin.status.success(), "{}", String::from_utf8_lossy(&kin.stderr));
        Work(dir)
    }

    fn batch(&self, exact: bool, plain: bool, jobs: &str, status: i32) -> String {
        let list = self.0.join("jobs.tsv");
        fs::write(&list, format!("job_id\tn\n{jobs}")).unwrap();
        let mut c = command();
        if exact { c.env("GEMMA_FAST_EXACT", "1"); }
        if plain { c.env("GEMMA_FAST_PLAIN", "1"); }
        let out = c.arg("batch").args(INPUT).arg("-k").arg(self.0.join("k.cXX.txt"))
            .args(["-lmm", "4", "-silence", "--jobs"]).arg(list).arg("-outdir").arg(&self.0).output().unwrap();
        assert_eq!(out.status.code(), Some(status), "{out:?}");
        assert!(!fs::read_dir(&self.0).unwrap().any(|e| e.unwrap().path().extension().is_some_and(|s| s == "part")));
        if status == 2 { return String::new(); }
        fs::read_to_string(self.0.join("result.jobs.tsv")).unwrap()
    }
}

impl Drop for Work {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

#[test]
fn batch_counts_are_for_the_tested_snps_and_the_log_keeps_gemmas_count() {
    let w = Work::new("counts");
    for exact in [false, true] {
        for plain in [false, true] {
            let table = w.batch(exact, plain, "a\t1\nb\t2\n", 0);
            let rows: Vec<_> = table.lines().skip(1).map(|l| l.split('\t').collect::<Vec<_>>()).collect();
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0][6..9], ["141", "1", "118"]);
            for row in rows {
                let assoc = fs::read_to_string(w.0.join(format!("{}.assoc.txt", row[0]))).unwrap();
                let log = fs::read_to_string(w.0.join(format!("{}.log.txt", row[0]))).unwrap();
                assert_eq!(row[8], (assoc.lines().count() - 1).to_string());
                assert!(log.contains(&format!("## number of analyzed individuals = {}\n", row[6])));
                assert!(log.contains(&format!("## number of covariates = {}\n", row[7])));
                if row[0] == "a" { assert!(log.contains("## number of analyzed SNPs/var = 346\n")); }
            }
        }
    }
}

// On a filesystem with a 255-byte component limit a 252-byte final name fits,
// but appending ".part" to it used to leave trait 1 in place for trait 2.
#[cfg(target_os = "linux")]
#[test]
fn a_long_id_writes_the_new_trait_on_a_rerun() {
    let w = Work::new("long");
    let id = "a".repeat(242);
    let file = w.0.join(format!("{id}.assoc.txt"));
    for exact in [false, true] {
        w.batch(exact, true, &format!("{id}\t1\n"), 0);
        let first = fs::read(&file).unwrap();
        w.batch(exact, false, &format!("{id}\t2\ncontrol\t2\n"), 0);
        let second = fs::read(&file).unwrap();
        assert_ne!(first, second);
        assert_eq!(second, fs::read(w.0.join("control.assoc.txt")).unwrap());
    }
}

#[test]
fn a_failed_open_or_rename_fails_only_that_job_even_when_silent() {
    let w = Work::new("blocked");
    for f in ["a.assoc.txt", "b.log.txt"] { fs::create_dir(w.0.join(f)).unwrap(); }
    for exact in [false, true] {
        for plain in [false, true] {
            fs::write(w.0.join("a.log.txt"), "old log").unwrap();
            fs::write(w.0.join("b.assoc.txt"), "old results").unwrap();
            let table = w.batch(exact, plain, "a\t1\nb\t1\nc\t1\n", 1);
            for (id, name) in [("a", "a.assoc.txt"), ("b", "b.log.txt")] {
                assert!(table.lines().any(|l| l.starts_with(&format!("{id}\t1\terror\t2\t")) && l.contains(name)), "{table}");
                assert!(w.0.join(name).is_dir());
            }
            assert!(!w.0.join("a.log.txt").exists());
            assert!(!w.0.join("b.assoc.txt").exists());
            assert!(table.contains("c\t1\tok\t0\t"));
            for f in ["c.assoc.txt", "c.log.txt"] { assert!(w.0.join(f).is_file()); }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn a_failed_log_write_removes_the_association_file() {
    let w = Work::new("full");
    std::os::unix::fs::symlink("/dev/full", w.0.join("a.log.txt")).unwrap();
    for plain in [false, true] {
        let table = w.batch(false, plain, "a\t1\nb\t1\n", 1);
        assert!(table.lines().any(|l| l.starts_with("a\t1\terror\t2\t") && l.contains("output_truncated:") && l.contains("a.log.txt")), "{table}");
        assert!(table.contains("b\t1\tok\t0\t"));
        assert!(!w.0.join("a.assoc.txt").exists());
        assert!(w.0.join("a.log.txt").is_symlink());
    }
}

#[test]
fn a_job_id_cannot_be_parsed_as_a_gemma_option() {
    let w = Work::new("option");
    w.batch(false, false, "-silence\t1\n", 2);
    assert!(!w.0.join("result.assoc.txt").exists());
}

#[test]
fn each_bimbam_job_counts_the_shared_small_panel_warning() {
    let w = Work::new("warnings");
    let input = [
        "-g", "tests/key/data/tiny.geno.txt", "-p", "tests/key/data/tiny.pheno.txt",
        "-k", "tests/key/expected/gk1_tiny_bimbam/gk1_tiny_bimbam.cXX.txt", "-lmm", "4",
    ];
    for exact in ["0", "1"] {
        let mut counts = Vec::new();
        for col in ["1", "2"] {
            let run = command().env("GEMMA_FAST_EXACT", exact).args(input)
                .args(["-n", col, "-outdir"]).arg(&w.0).output().unwrap();
            assert!(run.status.success(), "{run:?}");
            let err = String::from_utf8(run.stderr).unwrap();
            assert!(err.contains("WARNING: very few SNPs processed"));
            counts.push(err.lines().filter(|l| l.contains("WARNING")).count().to_string());
        }
        for plain in ["0", "1"] {
            let run = command().env("GEMMA_FAST_EXACT", exact).env("GEMMA_FAST_PLAIN", plain)
                .arg("batch").args(input).args(["--traits", "1-2", "-outdir"]).arg(&w.0).output().unwrap();
            assert!(run.status.success(), "{run:?}");
            let table = fs::read_to_string(w.0.join("result.jobs.tsv")).unwrap();
            let got: Vec<_> = table.lines().skip(1).map(|row| row.split('\t').nth(9).unwrap()).collect();
            assert_eq!(got, counts, "{table}");
        }
    }
}
