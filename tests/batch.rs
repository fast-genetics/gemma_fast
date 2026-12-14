// SPDX-License-Identifier: GPL-3.0-or-later
//! `gemma_fast batch` against the runs it stands for: every job's files (`.assoc.txt`, and the
//! log without its lines on the machine and the clock) must be byte for byte those of
//! `gemma_fast <options> -n <column> -o <job>`, and the job's row of the table must have that
//! run's exit status; on the bundled data and on a cohort drawn at random with many traits
//! and many patterns of missing values (a new seed at every run; `GEMMA_FAST_SEED=<n>`
//! repeats one), on the plain path, on one thread and on four, with small pieces and with
//! speculative results dropped.
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

fn bin() -> String { std::env::var("GEMMA_FAST_BIN").unwrap_or_else(|_| env!("CARGO_BIN_EXE_gemma_fast").to_string()) }

/// SplitMix64.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn u(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
    fn normal(&mut self) -> f64 { (0..12).map(|_| self.u()).sum::<f64>() - 6.0 }
}

/// The number of traits of [`make_data`].
const TRAITS: usize = 24;

/// A cohort of `n` people and `m` SNPs in `dir` (`d.bed`, `d.bim`, `d.fam` with [`TRAITS`]
/// traits, the same as BIMBAM files `d.geno.txt` and `d.pheno.txt`, `d.covar.txt`). The
/// traits: 1 to 6 without a missing value (one group), 7 to 10 with one pattern of missing
/// values (a second group), 11 to 20 each with missing values of its own, 21 with every value
/// missing (GEMMA stops: no individual), 22 a constant, 23 and 24 with one more pattern.
/// `d.covar.txt` has an intercept, a covariate, and the SNP in the middle of the file.
fn make_data(dir: &Path, seed: u64, n: usize, m: usize) {
    let mut rng = Rng(seed);
    let mut geno: Vec<Vec<Option<u8>>> = Vec::with_capacity(m);
    for _ in 0..m {
        let f = 0.03 + 0.94 * rng.u();
        let mut g: Vec<Option<u8>> = (0..n).map(|_| Some((rng.u() < f) as u8 + (rng.u() < f) as u8)).collect();
        if rng.below(20) == 0 { g = vec![Some(0); n]; }
        let miss = if rng.below(10) == 0 { 0.1 } else { 0.01 };
        // the SNP in the middle is whole: it is the second covariate, and a test of it has no
        // solution (with `-r2 1` it is tested, and some runs of GEMMA stop there)
        if geno.len() != m / 2 { for x in g.iter_mut() { if rng.u() < miss { *x = None; } } }
        geno.push(g);
    }
    let causal: Vec<usize> = (0..5).map(|_| rng.below(m)).collect();
    let covar: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
    let shared_miss: Vec<bool> = (0..n).map(|_| rng.below(8) == 0).collect();
    let shared_miss2: Vec<bool> = (0..n).map(|_| rng.below(5) == 0).collect();
    let mut pheno = vec![vec![None::<f64>; TRAITS]; n];
    for t in 0..TRAITS {
        let own: Vec<bool> = (0..n).map(|_| rng.below(6) == 0).collect();
        for i in 0..n {
            let mut x = rng.normal() + 0.3 * covar[i];
            for (c, &j) in causal.iter().enumerate() { x += 0.3 * (((c + t) % 3) as f64 - 1.0) * geno[j][i].unwrap_or(1) as f64; }
            let missing = match t + 1 {
                1..=6 => false,
                7..=10 => shared_miss[i],
                21 => true,
                22 => { x = 2.5; false }
                23 | 24 => shared_miss2[i],
                _ => own[i],
            };
            pheno[i][t] = if missing { None } else { Some(x) };
        }
    }
    let mut bed = vec![0x6cu8, 0x1b, 0x01];
    let (mut bim, mut bimbam) = (String::new(), String::new());
    let mut pos = 0usize;
    for (j, g) in geno.iter().enumerate() {
        pos += 1 + rng.below(4000);
        writeln!(bim, "{}\trs{}\t0\t{}\tA\tG", 1 + j * 2 / m, j + 1, pos).unwrap();
        let mut bytes = vec![0u8; n.div_ceil(4)];
        write!(bimbam, "rs{}, A, G", j + 1).unwrap();
        for (i, x) in g.iter().enumerate() {
            let code = match x { Some(2) => 0b00, Some(1) => 0b10, Some(_) => 0b11, None => 0b01 };
            bytes[i / 4] |= code << (2 * (i % 4));
            match x { Some(v) => write!(bimbam, ", {v}").unwrap(), None => bimbam.push_str(", NA") }
        }
        bimbam.push('\n');
        bed.extend_from_slice(&bytes);
    }
    let (mut fam, mut ph, mut cv) = (String::new(), String::new(), String::new());
    for i in 0..n {
        write!(fam, "f{i} i{i} 0 0 {}", 1 + i % 2).unwrap();
        for t in 0..TRAITS {
            match pheno[i][t] {
                Some(x) => { write!(fam, " {x:.6}").unwrap(); write!(ph, "{}{x:.6}", if t > 0 { "\t" } else { "" }).unwrap(); }
                None => { fam.push_str(" -9"); write!(ph, "{}NA", if t > 0 { "\t" } else { "" }).unwrap(); }
            }
        }
        fam.push('\n');
        ph.push('\n');
        writeln!(cv, "1\t{:.6}\t{}", covar[i], geno[m / 2][i].unwrap_or(1)).unwrap();
    }
    let put = |name: &str, bytes: &[u8]| std::fs::write(dir.join(name), bytes).unwrap();
    put("d.bed", &bed); put("d.bim", bim.as_bytes()); put("d.fam", fam.as_bytes());
    put("d.geno.txt", bimbam.as_bytes()); put("d.pheno.txt", ph.as_bytes()); put("d.covar.txt", cv.as_bytes());
}

/// The rule of validation/key/log_filter.py (as in tests/key.rs), with the run's name taken
/// out of its command line.
fn filter_log(text: &str) -> String {
    let drop = ["## Build profile", "## GCC version", "## OpenBlas", "##   arch", "##   threads", "##   parallel type", "## Date"];
    let head = "## Command Line Input = ";
    let mut out = String::new();
    for line in text.split_inclusive('\n') {
        if line.starts_with("## Computation Time:") { break; }
        if drop.iter().any(|d| line.starts_with(d)) { continue; }
        if let Some(rest) = line.strip_prefix(head) {
            // the directory of the run differs between the ways
            let words: Vec<&str> = rest.split(' ').collect();
            out.push_str(head);
            for (k, w) in words.iter().enumerate() {
                if k > 0 && words[k - 1] == "-outdir" { out.push_str("DIR"); } else { out.push_str(w); }
                if k + 1 < words.len() { out.push(' '); }
            }
        } else { out.push_str(line); }
    }
    out
}

fn command(work: &Path, env: &[(&str, &str)]) -> Command {
    let mut c = Command::new(bin());
    c.current_dir(work).env_remove("GEMMA_FAST_PLAIN").env_remove("GEMMA_FAST_THREADS").env_remove("GEMMA_FAST_TEST_BAIL").env_remove("GEMMA_FAST_TEST_PIECE").envs(env.iter().copied());
    c
}

/// What a run left: its exit status, and its two files (filtered log) if it wrote them.
type Left = (i32, Option<Vec<u8>>, Option<String>, usize);

fn files_of(outdir: &Path, name: &str) -> (Option<Vec<u8>>, Option<String>) {
    let a = std::fs::read(outdir.join(format!("{name}.assoc.txt"))).ok();
    let l = std::fs::read(outdir.join(format!("{name}.log.txt"))).ok().map(|b| filter_log(&String::from_utf8_lossy(&b)));
    (a, l)
}

/// The single runs of the jobs `(name, column)`, each as `gemma_fast <args> -n <column> -o <name>`.
fn single_runs(work: &Path, outdir: &str, args: &str, jobs: &[(String, usize)]) -> BTreeMap<String, Left> {
    let mut m = BTreeMap::new();
    for (name, col) in jobs {
        let out = command(work, &[]).args(args.split_whitespace()).args(["-outdir", outdir, "-n", &col.to_string(), "-o", name]).output().unwrap();
        let (a, l) = files_of(&work.join(outdir), name);
        let warnings = String::from_utf8_lossy(&out.stderr).lines().filter(|l| l.contains("WARNING")).count();
        m.insert(name.clone(), (out.status.code().unwrap_or(-1), a, l, warnings));
    }
    m
}

/// The table of jobs: job_id to (status word, exit status, group, message, warnings).
fn jobs_table(path: &Path) -> BTreeMap<String, (String, i32, usize, String, usize)> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().unwrap().split('\t').collect();
    assert_eq!(head, ["job_id", "n", "status", "exit", "group", "group_size", "ni_test", "n_cvt", "ns_test", "warnings", "message"]);
    lines.map(|l| { let f: Vec<&str> = l.split('\t').collect(); (f[0].to_string(), (f[2].to_string(), f[3].parse().unwrap(), f[4].parse().unwrap(), f[10].to_string(), f[9].parse().unwrap())) }).collect()
}

const WAYS: [(&str, &[(&str, &str)]); 4] = [
    ("plain", &[("GEMMA_FAST_PLAIN", "1")]),
    ("t1", &[("GEMMA_FAST_THREADS", "1")]),
    ("t4", &[("GEMMA_FAST_THREADS", "4")]),
    ("t3_piece8_back5", &[("GEMMA_FAST_THREADS", "3"), ("GEMMA_FAST_TEST_PIECE", "8"), ("GEMMA_FAST_TEST_BAIL", "5")]),
];

/// `gemma_fast batch <args> --traits <cols> -o b` in every way against the single runs.
/// Returns the groups of the fast path, by job.
fn compare(work: &Path, tag: &str, args: &str, cols: &[usize], expect_errors: Option<bool>) -> BTreeMap<String, usize> {
    let outdir = format!("out_{tag}");
    std::fs::create_dir_all(work.join(&outdir)).unwrap();
    let jobs: Vec<(String, usize)> = cols.iter().map(|c| (format!("b_{c}"), *c)).collect();
    let want = single_runs(work, &format!("out_{tag}_single"), args, &jobs);
    let list = cols.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(",");
    let mut groups = BTreeMap::new();
    let mut problems = Vec::new();
    for (way, env) in WAYS {
        let dir = work.join(format!("{outdir}_{way}"));
        let _ = std::fs::remove_dir_all(&dir);
        let out = command(work, env).arg("batch").args(args.split_whitespace()).args(["-outdir", &format!("{outdir}_{way}"), "--traits", &list, "-o", "b"]).output().unwrap();
        let table = jobs_table(&dir.join("b.jobs.tsv"));
        if way == "t4" { eprintln!("{tag}:\n{}", std::fs::read_to_string(dir.join("b.jobs.tsv")).unwrap()); }
        let any_error = want.values().any(|w| w.0 != 0);
        assert_eq!(out.status.code(), Some(if any_error { 1 } else { 0 }), "{tag} {way}: {}", String::from_utf8_lossy(&out.stderr));
        if let Some(x) = expect_errors { assert_eq!(any_error, x, "{tag}: the single runs {} end with an error", if any_error { "do" } else { "do not" }); }
        for (name, w) in &want {
            let (a, l) = files_of(&dir, name);
            let row = &table[name];
            if row.1 != w.0 { problems.push(format!("{tag} {way} {name}: exit {} where the run's is {}", row.1, w.0)); }
            if (row.0 == "ok") != (w.0 == 0) { problems.push(format!("{tag} {way} {name}: status {}", row.0)); }
            if row.0 != "ok" && row.3.is_empty() { problems.push(format!("{tag} {way} {name}: no message")); }
            if row.4 != w.3 { problems.push(format!("{tag} {way} {name}: {} warnings where the run writes {}", row.4, w.3)); }
            if a != w.1 { problems.push(format!("{tag} {way} {name}: .assoc.txt is not the run's")); }
            if l != w.2 { problems.push(format!("{tag} {way} {name}: .log.txt is not the run's")); }
            if way == "t4" { groups.insert(name.clone(), row.2); }
        }
        // nothing left over: no file of a job that has none in its run
        for e in std::fs::read_dir(&dir).unwrap() {
            let f = e.unwrap().file_name().to_string_lossy().into_owned();
            if f.ends_with(".part") { problems.push(format!("{tag} {way}: {f} left over")); }
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    groups
}

fn seed() -> u64 {
    match std::env::var("GEMMA_FAST_SEED") {
        Ok(v) => v.parse().expect("GEMMA_FAST_SEED is a whole number"),
        Err(_) => std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64 % 1_000_000_007,
    }
}

fn work_dir(tag: &str) -> PathBuf {
    let work = std::env::temp_dir().join(format!("gemma_fast_batch_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();
    work
}

#[test]
fn every_job_writes_what_its_run_writes_on_a_cohort_of_many_traits() {
    let seed = seed();
    eprintln!("GEMMA_FAST_SEED={seed}");
    many_traits(seed, "many");
}

/// A cohort on which, with `-lmm 4` on PLINK files, the search of REML fails for a SNP and
/// the search of ML does not: GEMMA then writes the `p_wald` of the SNP before, and the
/// default mode's fast path once wrote 0 there (it looked only at the likelihood of the second
/// search when it decided whether a speculative result could be kept).
#[test]
fn every_job_writes_what_its_run_writes_where_only_the_first_search_fails() {
    many_traits(208564395, "many_fixed");
}

fn many_traits(seed: u64, tag: &str) {
    let work = work_dir(tag);
    make_data(&work, seed, 83, 700);
    let k = command(&work, &[]).args(["-bfile", "d", "-gk", "1", "-outdir", "out", "-o", "k"]).output().unwrap();
    assert_eq!(k.status.code(), Some(0));
    let kb = command(&work, &[]).args(["-g", "d.geno.txt", "-p", "d.pheno.txt", "-gk", "1", "-outdir", "out", "-o", "kb"]).output().unwrap();
    assert_eq!(kb.status.code(), Some(0));
    let all: Vec<usize> = (1..=TRAITS).chain([TRAITS + 1]).collect();
    let groups = compare(&work, "plink4", "-bfile d -k out/k.cXX.txt -c d.covar.txt -lmm 4", &all, Some(true));
    // the jobs with the same individuals share a group, the others do not
    assert!((2..=6).all(|c| groups[&format!("b_{c}")] == groups["b_1"]), "{groups:?}");
    assert!((8..=10).all(|c| groups[&format!("b_{c}")] == groups["b_7"]), "{groups:?}");
    assert_eq!(groups["b_23"], groups["b_24"]);
    assert_ne!(groups["b_1"], groups["b_7"]);
    compare(&work, "plink1", "-bfile d -k out/k.cXX.txt -lmm 1 -maf 0.05", &[1, 2, 7, 8, 11, 12, 22], Some(false));
    compare(&work, "plink2", "-bfile d -k out/k.cXX.txt -lmm 2", &[3, 9, 13], Some(false));
    compare(&work, "plink3", "-bfile d -k out/k.cXX.txt -lmm 3 -notsnp", &[4, 10, 14], Some(false));
    compare(&work, "bimbam4", "-g d.geno.txt -p d.pheno.txt -k out/kb.cXX.txt -c d.covar.txt -lmm 4", &[1, 2, 7, 8, 15, 21, 23, 24], Some(true));
    // the tests of the covariate SNP: the runs of some traits may stop in the middle of the SNPs
    compare(&work, "plink4_odd", "-bfile d -k out/k.cXX.txt -c d.covar.txt -lmm 4 -maf 0 -miss 1 -r2 1 -notsnp", &[1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 22, 23, 24], None);
    compare(&work, "plink1_odd", "-bfile d -k out/k.cXX.txt -c d.covar.txt -lmm 1 -maf 0 -miss 1 -r2 1 -notsnp", &[1, 7, 11, 14, 15], None);
    compare(&work, "bimbam9", "-g d.geno.txt -p d.pheno.txt -k out/kb.cXX.txt -lmm 9", &[5, 6, 16], Some(false));
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn every_job_writes_what_its_run_writes_on_the_bundled_data() {
    let work = work_dir("key");
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/key/data");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&data, work.join("data")).unwrap();
    #[cfg(not(unix))]
    { let _ = data; return; }
    for (name, args) in [("ks", "-bfile data/small -gk 1"), ("kt", "-bfile data/tall -gk 1"), ("es", "-bfile data/small -k out/ks.cXX.txt -eigen")] {
        let o = command(&work, &[]).args(args.split_whitespace()).args(["-outdir", "out", "-o", name]).output().unwrap();
        assert_eq!(o.status.code(), Some(0), "{args}");
    }
    compare(&work, "small", "-bfile data/small -k out/ks.cXX.txt -c data/small.covar.txt -lmm 4", &[1, 2, 3, 4], Some(false));
    compare(&work, "small_du", "-bfile data/small -d out/es.eigenD.txt -u out/es.eigenU.txt -lmm 1", &[1, 2, 3, 4], Some(true));
    compare(&work, "small_p", "-bfile data/small -p data/small.pheno.txt -k out/ks.cXX.txt -lmm 4", &[1, 3, 4], Some(false));
    compare(&work, "tall", "-bfile data/tall -k out/kt.cXX.txt -lmm 4", &[1, 2, 3], Some(false));
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn a_list_of_jobs_names_the_files() {
    let work = work_dir("jobs");
    make_data(&work, 7, 41, 120);
    assert_eq!(command(&work, &[]).args(["-bfile", "d", "-gk", "1", "-outdir", "out", "-o", "k"]).output().unwrap().status.code(), Some(0));
    std::fs::write(work.join("jobs.tsv"), "job_id\tn\tnote\nfirst\t3\tx\nsecond\t11\ty\n").unwrap();
    let out = command(&work, &[]).args(["batch", "-bfile", "d", "-k", "out/k.cXX.txt", "-lmm", "4", "--jobs", "jobs.tsv", "-outdir", "out", "-o", "run"]).output().unwrap();
    assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
    let want = single_runs(&work, "single", "-bfile d -k out/k.cXX.txt -lmm 4", &[("first".into(), 3), ("second".into(), 11)]);
    for (name, w) in &want {
        let (a, l) = files_of(&work.join("out"), name);
        assert_eq!(a, w.1, "{name}");
        assert_eq!(l, w.2, "{name}");
    }
    let table = jobs_table(&work.join("out/run.jobs.tsv"));
    assert_eq!(table.keys().cloned().collect::<Vec<_>>(), ["first", "second"]);
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn a_wrong_batch_command_is_refused() {
    let work = work_dir("refused");
    for args in [
        "batch -bfile d -k k -lmm 4",
        "batch -bfile d -k k -lmm 4 --traits 1-3 -n 2",
        "batch -bfile d -k k -lmm 4 --traits 0",
        "batch -bfile d -k k -lmm 4 --traits 3-1",
        "batch -bfile d -k k -lmm 4 --traits 1 --jobs j",
        "batch -bfile d -gk 1 --traits 1-3",
        "batch -bfile d -lm 4 --traits 1-3",
    ] {
        let out = command(&work, &[]).args(args.split_whitespace()).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "{args}: {}", String::from_utf8_lossy(&out.stderr));
    }
    let _ = std::fs::remove_dir_all(&work);
}
