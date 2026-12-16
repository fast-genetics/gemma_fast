// SPDX-License-Identifier: GPL-3.0-or-later
//! The fast path against the plain path on input nobody has seen: a cohort drawn at random
//! (a new seed at every run of the test; `GEMMA_FAST_SEED=<n>` repeats one), every analysis
//! with a fast path run with `GEMMA_FAST_PLAIN=1` and with `GEMMA_FAST_THREADS` 1, 3 and 4,
//! and the exit status, standard output, standard error and every file compared byte for
//! byte (the log without its lines on the machine and the clock). The answer key
//! (`tests/key.rs`) holds each way to GEMMA; this holds the ways to each other where the key
//! has no case. Each comparison runs in the exact mode and in the default mode
//! (`GEMMA_FAST_EXACT` 1 and 0): the routes of the default mode must be as independent of the
//! path and the threads as GEMMA's.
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

/// A cohort of `n` people and `m` SNPs in `dir`: `d.bed`, `d.bim`, `d.fam` (three traits),
/// `d.geno.txt` and `d.pheno.txt` (the same as BIMBAM files), `d.covar.txt`, and
/// `d.short.*`, the same fileset with a `.bed` file that ends too early. Among the SNPs:
/// missing genotypes, monomorphic and nearly monomorphic ones, copies of earlier SNPs, and
/// one in the middle that is a covariate (with `-r2 1` it is tested: the fit has no solution,
/// and the original then writes values of the SNP before it).
fn make_data(dir: &Path, seed: u64, n: usize, m: usize) {
    let mut rng = Rng(seed);
    // relatives: a child takes an allele of each of two earlier people
    let parents: Vec<Option<(usize, usize)>> = (0..n).map(|i| if i >= 4 && rng.u() < 0.5 { Some((rng.below(i), rng.below(i))) } else { None }).collect();
    let mut geno: Vec<Vec<Option<u8>>> = Vec::with_capacity(m);
    for j in 0..m {
        let f = 0.03 + 0.94 * rng.u();
        let mut hap: Vec<(u8, u8)> = Vec::with_capacity(n);
        for p in parents.iter() {
            match *p {
                None => hap.push(((rng.u() < f) as u8, (rng.u() < f) as u8)),
                Some((a, b)) => { let (x, y) = (hap[a], hap[b]); hap.push((if rng.below(2) == 0 { x.0 } else { x.1 }, if rng.below(2) == 0 { y.0 } else { y.1 })); }
            }
        }
        let mut g: Vec<Option<u8>> = hap.iter().map(|h| Some(h.0 + h.1)).collect();
        match if j == m / 2 { 24 } else { rng.below(25) } {
            0 => g = vec![Some(0); n],
            1 => g = (0..n).map(|i| Some((i == j % n) as u8)).collect(),
            2 if j > 0 => g = geno[rng.below(j)].clone(),
            3 => g = vec![Some(1); n],
            _ => {}
        }
        let miss = if rng.below(10) == 0 { 0.2 } else { 0.01 };
        // the SNP in the middle is whole: it is a covariate, and a test of it has no solution
        if j != m / 2 { for x in g.iter_mut() { if rng.u() < miss { *x = None; } } }
        geno.push(g);
    }
    // traits: effects of a few SNPs, a shared family part through the genotypes, and noise
    let causal: Vec<usize> = (0..6).map(|_| rng.below(m)).collect();
    let covar: Vec<[f64; 2]> = (0..n).map(|i| [rng.normal(), geno[m / 2][i].unwrap_or(1) as f64]).collect();
    let mut pheno = vec![[0.0f64; 3]; n];
    for (i, row) in pheno.iter_mut().enumerate() {
        let shared = rng.normal();
        for (t, v) in row.iter_mut().enumerate() {
            let mut x = 0.6 * shared + rng.normal() + 0.3 * covar[i][0];
            for (c, &j) in causal.iter().enumerate() { x += 0.4 * (((c + t) % 3) as f64 - 1.0) * geno[j][i].unwrap_or(1) as f64; }
            *v = x;
        }
    }
    let missing_pheno: Vec<[bool; 3]> = (0..n).map(|_| [rng.below(30) == 0, rng.below(30) == 0, rng.below(30) == 0]).collect();

    let mut bed = vec![0x6cu8, 0x1b, 0x01];
    let (mut bim, mut bimbam) = (String::new(), String::new());
    let mut pos = 0usize;
    for (j, g) in geno.iter().enumerate() {
        pos += 1 + rng.below(4000);
        writeln!(bim, "{}\trs{}\t0\t{}\tA\tG", 1 + j * 3 / m, j + 1, pos).unwrap();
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
        let cell = |t: usize| if missing_pheno[i][t] { ("-9".to_string(), "NA".to_string()) } else { let s = format!("{:.6}", pheno[i][t]); (s.clone(), s) };
        let (a, b, c) = (cell(0), cell(1), cell(2));
        writeln!(fam, "f{i} i{i} 0 0 {} {} {} {}", 1 + i % 2, a.0, b.0, c.0).unwrap();
        writeln!(ph, "{}\t{}\t{}", a.1, b.1, c.1).unwrap();
        writeln!(cv, "1\t{:.6}\t{}", covar[i][0], covar[i][1]).unwrap();
    }
    let put = |name: &str, bytes: &[u8]| std::fs::write(dir.join(name), bytes).unwrap();
    put("d.bed", &bed); put("d.bim", bim.as_bytes()); put("d.fam", fam.as_bytes());
    put("d.geno.txt", bimbam.as_bytes()); put("d.pheno.txt", ph.as_bytes()); put("d.covar.txt", cv.as_bytes());
    put("d.short.bed", &bed[..3 + n.div_ceil(4) * (m * 2 / 3) + 1]); put("d.short.bim", bim.as_bytes()); put("d.short.fam", fam.as_bytes());
}

/// The rule of validation/key/log_filter.py (as in tests/key.rs).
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

/// One run: what it wrote, by name (`status`, `stdout`, `stderr`, and its files).
fn run(work: &Path, env: &[(&str, &str)], name: &str, args: &str) -> BTreeMap<String, Vec<u8>> {
    let outdir = work.join("output");
    let before: Vec<String> = std::fs::read_dir(&outdir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    let out = Command::new(bin()).current_dir(work).env_remove("GEMMA_FAST_PLAIN").env_remove("GEMMA_FAST_THREADS").env_remove("GEMMA_FAST_TEST_BAIL").env_remove("GEMMA_FAST_TEST_PIECE").env_remove("GEMMA_FAST_OFF").env_remove("GEMMA_FAST_TEST_DIGITS").env_remove("GEMMA_FAST_TEST_BRENT_STEPS").env_remove("GEMMA_FAST_TEST_ROUTES").env("GEMMA_FAST_EXACT", "1").envs(env.iter().copied())
        .args(args.split_whitespace()).args(["-outdir", "output", "-o", name]).output().unwrap();
    let mut got = BTreeMap::new();
    got.insert("status".to_string(), format!("{:?}", out.status.code()).into_bytes());
    got.insert("stdout".to_string(), out.stdout);
    got.insert("stderr".to_string(), out.stderr);
    for e in std::fs::read_dir(&outdir).unwrap() {
        let f = e.unwrap().file_name().to_string_lossy().into_owned();
        if before.contains(&f) { continue; }
        let mut bytes = std::fs::read(outdir.join(&f)).unwrap();
        if f.ends_with(".log.txt") { bytes = filter_log(&String::from_utf8_lossy(&bytes)).into_bytes(); }
        // the name of the run is part of the file's name: take it off, so that the ways compare
        got.insert(f.strip_prefix(name).unwrap_or(&f).to_string(), bytes);
        if !f.ends_with(".cXX.txt") { std::fs::remove_file(outdir.join(&f)).unwrap(); }
    }
    got
}

/// The ways of the fast path. The last three drop every third, seventh or fifth speculative result
/// (`GEMMA_FAST_TEST_BAIL`), which sends those SNPs back to the plain path in their turn.
const WAYS: [(&str, &[(&str, &str)]); 6] = [
    ("t1", &[("GEMMA_FAST_THREADS", "1")]),
    ("t3", &[("GEMMA_FAST_THREADS", "3")]),
    ("t4", &[("GEMMA_FAST_THREADS", "4")]),
    ("t4_back3", &[("GEMMA_FAST_THREADS", "4"), ("GEMMA_FAST_TEST_BAIL", "3")]),
    ("t1_back7", &[("GEMMA_FAST_THREADS", "1"), ("GEMMA_FAST_TEST_BAIL", "7")]),
    // the tests of the linear mixed model in pieces of 12 SNPs (`lmm_stream.rs`), not 2,048
    ("t3_piece12", &[("GEMMA_FAST_THREADS", "3"), ("GEMMA_FAST_TEST_PIECE", "12"), ("GEMMA_FAST_TEST_BAIL", "5")]),
];

/// A table of results with every number replaced by what kind it is: what must be the same in
/// the two modes whatever the last digits.
fn kinds(assoc: &[u8]) -> String {
    String::from_utf8_lossy(assoc).lines().map(|l| l.split('\t').map(|f| match f.parse::<f64>() {
        Ok(v) if v.is_nan() => "nan",
        Ok(v) if v.is_infinite() => "inf",
        Ok(_) if f.contains(['.', 'e']) => "number",
        _ => f,
    }).collect::<Vec<_>>().join("\t")).collect::<Vec<_>>().join("\n")
}

/// The corrections of the default mode, for `GEMMA_FAST_OFF`: without them the default mode
/// is the speed-ups alone, which change no discrete outcome.
const CORRECTIONS: &str = "failed_fit,sqrt_negative,gsl_handler,bed_truncated,last_line,na_cr,lmm_multiple_20000,output_truncated";

/// The tests of one trait in the default mode with the corrections off (`got`, the speed-ups
/// alone) against the exact mode (`exact`): the same exit status, standard output and standard
/// error, the same files, and in the table the same rows, names and counts, with a number
/// where the other has a number, `nan` where it has `nan`. Also where a SNP is a covariate and
/// GEMMA stops or writes a row without meaning: such a SNP goes GEMMA's own route in the
/// default mode (`improved::lmm1`), so the two modes end alike.
fn alike(name: &str, args: &str, exact: &BTreeMap<String, Vec<u8>>, got: &BTreeMap<String, Vec<u8>>, problems: &mut Vec<String>) {
    for f in exact.keys().chain(got.keys()).collect::<std::collections::BTreeSet<_>>() {
        let same = match (exact.get(f), got.get(f)) {
            (Some(_), Some(_)) if f == ".log.txt" => true,
            (Some(a), Some(b)) if f == ".assoc.txt" => kinds(a) == kinds(b),
            (a, b) => a == b,
        };
        if !same { problems.push(format!("{name}: {f} of the default mode without the corrections is not the exact mode's in kind: gemma {args}")); }
    }
}

/// The cases: name, arguments, and 0 (the plain path must end with status 0) or -1 (it may
/// also end with 130, as GEMMA does: the multivariate fit of a random cohort can stop on a
/// singular matrix, and so can a test with the filters off; the tests of one trait then end
/// in the default mode as they end in the exact mode, see [`alike`]), or 2 (the correction `bed_truncated` stops the run
/// with status 2 in the default mode; 0 in the exact mode). A case whose name ends in `_brent1`
/// runs with Brent's search held to one step (`GEMMA_FAST_TEST_BRENT_STEPS`), which is how the
/// corrections `gsl_handler` and `failed_fit` meet the threads and the pieces.
fn compare(work: &Path, seed: u64, cases: &[(&str, &str, i32)], mode: Mode) {
    let mut problems = Vec::new();
    for &(name, args, status) in cases {
        let with = |env: &[(&'static str, &'static str)]| -> Vec<(&'static str, &'static str)> {
            let mut v = env.to_vec();
            v.push(("GEMMA_FAST_EXACT", mode.exact()));
            if name.ends_with("_brent1") { v.push(("GEMMA_FAST_TEST_BRENT_STEPS", "1")); }
            v
        };
        let plain = run(work, &with(&[("GEMMA_FAST_PLAIN", "1")]), &format!("{name}_plain"), args);
        // The case does what it was written for: it ends as GEMMA ends (0, or 130 where a check
        // of GEMMA or an error of GSL stops it, which a random cohort can meet in the
        // multivariate model), never as a refused command line; a case marked 0 must end with 0.
        let code = String::from_utf8_lossy(&plain["status"]).into_owned();
        if status == 2 && matches!(mode, Mode::Default) {
            assert_eq!(code, "Some(2)", "seed {seed}: {name}");
            assert!(String::from_utf8_lossy(&plain["stderr"]).starts_with("gemma_fast: bed_truncated: "), "seed {seed}: {name}");
        } else {
        // or, in the multivariate model, as the refusal of a null model in which GEMMA reads
        // memory it has not written (docs/GEMMA_NOTES.md, 5.7), which a random cohort can meet
        // as well: status 2 on every path, which the comparison below holds
        let refused = code == "Some(2)" && name.starts_with("mv") && String::from_utf8_lossy(&plain["stderr"]).starts_with("gemma_fast: the multivariate null model");
        assert!(code == "Some(0)" || (status < 0 && (code == "Some(130)" || refused)), "seed {seed}: {name}: gemma {args}: status {code}\n{}", String::from_utf8_lossy(&plain["stderr"]));
        if code == "Some(0)" && !args.contains("-gk") { assert!(plain.contains_key(".assoc.txt"), "seed {seed}: {name}: no table of results"); }
        }
        // the tests of one trait: the speed-ups of the default mode leave every discrete outcome
        // of the exact mode in place, on the plain path and on the threads
        if matches!(mode, Mode::Default) && name.starts_with("lmm") {
            let mut exact_env = vec![("GEMMA_FAST_PLAIN", "1"), ("GEMMA_FAST_EXACT", "1")];
            if name.ends_with("_brent1") { exact_env.push(("GEMMA_FAST_TEST_BRENT_STEPS", "1")); }
            let exact = run(work, &exact_env, &format!("{name}_exact"), args);
            for (tag, env) in [("offp", &[("GEMMA_FAST_PLAIN", "1"), ("GEMMA_FAST_OFF", CORRECTIONS)][..]), ("off4", &[("GEMMA_FAST_THREADS", "4"), ("GEMMA_FAST_TEST_PIECE", "12"), ("GEMMA_FAST_OFF", CORRECTIONS)][..])] {
                let got = run(work, &with(env), &format!("{name}_{tag}"), args);
                alike(name, args, &exact, &got, &mut problems);
            }
        }
        for (way, env) in WAYS {
            let got = run(work, &with(env), &format!("{name}_{way}"), args);
            let files: std::collections::BTreeSet<&String> = plain.keys().chain(got.keys()).collect();
            for f in files {
                // the log holds the name of the run in its command line
                let norm = |b: Option<&Vec<u8>>, tag: &str| b.map(|b| if f == ".log.txt" { String::from_utf8_lossy(b).replace(&format!("{name}_{tag}"), name).into_bytes() } else { b.clone() });
                let (a, b) = (norm(plain.get(f), "plain"), norm(got.get(f), way));
                if a != b { problems.push(format!("{name} ({way}): {f} is not the plain path's: gemma {args}")); }
            }
        }
    }
    assert!(problems.is_empty(), "seed {seed} (GEMMA_FAST_SEED={seed} repeats it), {:?} mode:\n{}", mode, problems.join("\n"));
}

/// The mode the comparison runs in: GEMMA's numbers, or the default mode's routes
/// (`src/changes.rs`), which must be as independent of the path and the threads.
#[derive(Clone, Copy, Debug)]
enum Mode { Exact, Default }
impl Mode {
    fn exact(self) -> &'static str { match self { Mode::Exact => "1", Mode::Default => "0" } }
}

fn seed() -> u64 {
    match std::env::var("GEMMA_FAST_SEED") {
        Ok(v) => v.parse().expect("GEMMA_FAST_SEED is a whole number"),
        Err(_) => std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64 % 1_000_000_007,
    }
}

fn work_dir(tag: &str, seed: u64, n: usize, m: usize) -> PathBuf {
    let work = std::env::temp_dir().join(format!("gemma_fast_fast_{}_{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(work.join("output")).unwrap();
    make_data(&work, seed, n, m);
    work
}

#[test]
fn the_fast_path_writes_what_the_plain_path_writes() { plain_and_fast(Mode::Exact, 0) }

#[test]
fn the_fast_path_writes_what_the_plain_path_writes_in_the_default_mode() { plain_and_fast(Mode::Default, 2) }

fn plain_and_fast(mode: Mode, shift: u64) {
    let seed = seed().wrapping_add(shift);
    let work = work_dir(&format!("a{}", mode.exact()), seed, 97, 900);
    // the relationship matrix the tests read: the plain path's
    let k = run(&work, &[("GEMMA_FAST_PLAIN", "1"), ("GEMMA_FAST_EXACT", mode.exact())], "k", "-bfile d -gk 1");
    assert_eq!(k["status"], b"Some(0)", "seed {seed}");
    let k2 = run(&work, &[("GEMMA_FAST_PLAIN", "1"), ("GEMMA_FAST_EXACT", mode.exact())], "kb", "-g d.geno.txt -p d.pheno.txt -gk 1");
    assert_eq!(k2["status"], b"Some(0)", "seed {seed}");
    compare(&work, seed, &[
        ("gk1", "-bfile d -gk 1", 0),
        ("gk2", "-bfile d -gk 2", 0),
        ("gk1_bimbam", "-g d.geno.txt -p d.pheno.txt -gk 1", 0),
        ("lmm1", "-bfile d -k output/k.cXX.txt -lmm 1", 0),
        ("lmm2", "-bfile d -k output/k.cXX.txt -c d.covar.txt -lmm 2", 0),
        ("lmm3", "-bfile d -k output/k.cXX.txt -c d.covar.txt -lmm 3 -n 2", 0),
        ("lmm4", "-bfile d -k output/k.cXX.txt -c d.covar.txt -lmm 4", 0),
        ("lmm4_odd", "-bfile d -k output/k.cXX.txt -lmm 4 -maf 0 -miss 1 -r2 1 -notsnp", -1),
        ("lmm4_odd_covar", "-bfile d -k output/k.cXX.txt -c d.covar.txt -lmm 4 -maf 0 -miss 1 -r2 1 -notsnp", -1),
        ("lmm1_odd_covar", "-bfile d -k output/k.cXX.txt -c d.covar.txt -lmm 1 -maf 0 -miss 1 -r2 1 -notsnp", -1),
        // the multivariate fit of the covariate SNP ends the program in the middle of the SNPs for
        // some cohorts and not for others
        ("mv4_odd_covar", "-bfile d -k output/k.cXX.txt -c d.covar.txt -lmm 4 -n 1 2 -maf 0 -miss 1 -r2 1 -notsnp", -1),
        ("lm4_odd_covar", "-bfile d -c d.covar.txt -lm 4 -maf 0 -miss 1 -r2 1 -notsnp", -1),
        ("lmm4_bimbam", "-g d.geno.txt -p d.pheno.txt -k output/kb.cXX.txt -lmm 4", 0),
        ("lmm4_region", "-bfile d -k output/k.cXX.txt -lmm 4 -lmin 0.01 -lmax 100 -region 7", 0),
        ("mv1", "-bfile d -k output/k.cXX.txt -lmm 1 -n 1 2", -1),
        ("mv4", "-bfile d -k output/k.cXX.txt -c d.covar.txt -lmm 4 -n 1 2 3", -1),
        ("mv2_crt", "-bfile d -k output/k.cXX.txt -lmm 2 -n 1 3 -crt", -1),
        ("mv4_few_steps", "-bfile d -k output/k.cXX.txt -lmm 4 -n 1 2 -emi 5 -nri 5", -1),
        ("mv4_bimbam", "-g d.geno.txt -p d.pheno.txt -k output/kb.cXX.txt -lmm 4 -n 1 2", -1),
        ("lm1", "-bfile d -lm 1", 0),
        ("lm4", "-bfile d -c d.covar.txt -lm 4 -n 3", 0),
        ("lm4_bimbam", "-g d.geno.txt -p d.pheno.txt -lm 4", 0),
        ("lm4_short_bed", "-bfile d.short -lm 4", 2),
        ("lmm1_odd_covar_brent1", "-bfile d -k output/k.cXX.txt -c d.covar.txt -lmm 1 -maf 0 -miss 1 -r2 1 -notsnp", -1),
        ("lmm4_odd_brent1", "-bfile d -k output/k.cXX.txt -lmm 4 -maf 0 -miss 1 -r2 1 -notsnp", -1),
        ("lmm4_bimbam_brent1", "-g d.geno.txt -p d.pheno.txt -k output/kb.cXX.txt -lmm 4", -1),
    ], mode);
    let _ = std::fs::remove_dir_all(&work);
}

/// More SNPs than a block of 20,000, so that the tests cross a block's end.
#[test]
fn the_fast_path_writes_what_the_plain_path_writes_across_blocks() { across_blocks(Mode::Exact, 1) }

#[test]
fn the_fast_path_writes_what_the_plain_path_writes_across_blocks_in_the_default_mode() { across_blocks(Mode::Default, 3) }

fn across_blocks(mode: Mode, shift: u64) {
    let seed = seed().wrapping_add(shift);
    let work = work_dir(&format!("b{}", mode.exact()), seed, 41, 20_600);
    let k = run(&work, &[("GEMMA_FAST_PLAIN", "1"), ("GEMMA_FAST_EXACT", mode.exact())], "k", "-bfile d -gk 1");
    assert_eq!(k["status"], b"Some(0)", "seed {seed}");
    compare(&work, seed, &[
        ("gk1", "-bfile d -gk 1", 0),
        ("lmm4", "-bfile d -k output/k.cXX.txt -c d.covar.txt -lmm 4", 0),
        ("mv1", "-bfile d -k output/k.cXX.txt -lmm 1 -n 1 2", -1),
        ("lm2", "-bfile d -lm 2", 0),
    ], mode);
    let _ = std::fs::remove_dir_all(&work);
}

/// A value of GEMMA_FAST_THREADS that is not a number of threads stops the program.
#[test]
fn a_wrong_number_of_threads_is_refused() {
    for v in ["0", "four", "-1", "1.5"] {
        let out = Command::new(bin()).env("GEMMA_FAST_THREADS", v).args(["-bfile", "nothing", "-gk", "1"]).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "{v}");
        assert_eq!(String::from_utf8_lossy(&out.stderr), format!("gemma_fast: GEMMA_FAST_THREADS must be a whole number of at least 1, and is '{v}'\n"));
        assert!(out.stdout.is_empty());
    }
}
