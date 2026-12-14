# gemma_fast (notes for people, scripts and AI agents)

gemma_fast computes what GEMMA 0.98.5 computes for an association study with a linear mixed
model (the relationship matrix, its eigendecomposition, the mixed model for one trait and for
several traits together, the linear model) and writes GEMMA's files, byte for byte with
`-exact` (by default some last digits can differ, see "The two modes"). Part 1
is how to use it, part 2 how to work on this repository.

**State: version 0.0.0, nothing released.** The exact port exists and passes its bundled
answer key (107 runs of GEMMA's binary on synthetic data) on Linux x86-64, and beside it
there is a first fast path (threads over the SNPs and in the matrix products, less work in
the tests of one trait) that writes the same bytes. Not done: a campaign on public data, a
held-out review, a benchmark, a run on another platform, a batch mode for many traits. A
first measurement on simulated data ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)) says: on one
thread it needs more CPU time than GEMMA (2.4 to 49 times, the linear model apart); on four
threads the tests of one trait on 200,000 SNPs and 500 people took 60 s against GEMMA's 132 s
on its one thread, and the relationship matrix 34 s against 5 s. Until the other steps are
done there is no reason to prefer it to GEMMA. The proposal and the measurements of
GEMMA's cost are in [fast-genetics/skills, issue 55](https://github.com/fast-genetics/skills/issues/55).

# Part 1: using the tool

## What of the original is here, and what is not

gemma_fast is not all of GEMMA 0.98.5. It covers the association tests and what they need.

| Here | As |
|---|---|
| The relationship matrix, centred and standardised: `-gk 1`, `-gk 2` | GEMMA's own command line |
| The eigendecomposition of a relationship matrix: `-eigen` | the same |
| The linear mixed model for one trait: `-lmm 1` (Wald), `2` (likelihood ratio), `3` (score), `4` (all), with covariates (`-c`), from a matrix (`-k`) or its eigendecomposition (`-d`, `-u`) | the same |
| The multivariate linear mixed model: `-lmm 1` to `4` with several traits in `-n`, with `-crt` | the same |
| The linear model: `-lm 1` to `4` | the same |
| Input as a PLINK 1 binary fileset (`-bfile`) or as BIMBAM mean genotypes (`-g`, `-p`, `-a`), plain or gzip-compressed | the same |
| The SNP filters `-miss`, `-maf`, `-hwe`, `-r2`, `-notsnp`, `-snps`, and `-loco` | the same |
| The help texts `-h`, `-h 1` to `-h 14`, `-license` | the same |

| Not here | Why |
|---|---|
| BSLMM (`-bslmm`) and prediction (`-predict`) | another method (an MCMC sampler), with an answer key of its own to build |
| Variance components (`-vc`, `-ci`) and their summary-statistics options | other methods, not ported so far |
| Gene-environment tests (`-gxe`), expression input (`-gene`), `-calccor`, several filesets (`-mbfile`, `-mg`, `-mk`) | not ported so far |
| `-debug`, `-check`, `-strict`, `-legacy`, `-noconstrain`, `-debug-data`, `-issue` | they change what GEMMA checks and where it stops; each would need its own cases |
| Many traits in one run (genotypes read and rotated once) | planned in issue 55, not built |
| Speed on one thread | the matrix kernels follow GEMMA's one operation at a time; the fast path has threads and saves work in the tests of one trait only |
| A mode that corrects GEMMA's errors | the default mode has speed-ups only; corrections are a later step |

An option of the right-hand table stops the program with a line `gemma_fast: the option
-NAME of GEMMA is not ported` and status 2.

To have a part added, look first whether it is listed here, then propose it in an issue of
[fast-genetics/skills](https://github.com/fast-genetics/skills/issues) that names this tool: a part
of GEMMA is added to this tool, not made as a new one. The method is the
[`extend-tool` skill](https://github.com/fast-genetics/skills/blob/main/plugins/fast-genetics/skills/extend-tool/SKILL.md).

## When to use it, and when GEMMA is fine

* **Today: use GEMMA.** gemma_fast is not released and was run on synthetic data only. It
  is faster than GEMMA on the clock only with several threads, only in the tests, and only
  for few people (first measurement, four threads against GEMMA's one: half the time for one
  trait at 500 people, 1.3 times GEMMA's time at 2,000); the relationship matrix is 7 to
  11 times slower on four threads.
* What it gives already: GEMMA's bytes from a program that builds from source with a Rust
  toolchain alone, with any number of threads, whatever the processor. GEMMA's own numbers
  depend on the kernels its OpenBLAS picks for the processor and on its threads; gemma_fast
  always gives those of the Haswell kernels on one thread, with any number of threads of its
  own.
* What it is for once the next steps are done (issue 55): many traits, the multivariate
  test, and a genome of SNPs at a few thousand people, where GEMMA spends its time in a
  per-SNP optimisation on one thread.

## Get it

No binary is released. Build from source, which needs a Rust toolchain (1.89 or newer), and
run `selftest`:

```bash
git clone https://github.com/fast-genetics/gemma_fast && cd gemma_fast
cargo build --release && target/release/gemma_fast selftest
```

`selftest` runs nine bundled cases (both matrices' inputs, `-eigen`, the mixed model from
PLINK and from BIMBAM files, two traits together, the linear model, and one run on which
GEMMA dies with status 130) with the program itself and compares exit status, standard
output, standard error and every file with GEMMA's. It prints
`gemma_fast X.Y.Z selftest: 9 runs, 44 outputs (...), every byte as GEMMA 0.98.5 wrote it: ok`
and exits 0, or prints `selftest FAILED:` with the outputs and first lines that differ and
exits 1. It is this program's word only as the whole command line (`gemma_fast selftest`).

Linux x86-64 is the only platform the tests were run on. The code compiles for Linux arm64,
macOS on Apple silicon and Windows x86-64 (`cargo check`); run `selftest` there before use.
Container recipes are in `container/`; no image has been built or published.

## The two modes

* **Default:** GEMMA's method by faster routes. Some sums of the tests of one trait (`-lmm`
  with one trait) are formed in another order, so the last digits of `beta`, `se`,
  `logl_H1`, `l_remle`, `l_mle` and the p-values can differ from GEMMA's (in the bundled key:
  lambda by at most 1e-5 relative, which is the tolerance of GEMMA's own search, the
  statistics by at most 4e-10 relative). No test, row, `nan`, status or chosen optimum
  differs, and no p-value crosses 5e-8 or 0.05, in any run measured. The relationship
  matrix (`-gk`) is GEMMA's bytes where every block of 20,000 SNPs is full, and can differ in
  the last printed digit of a few elements where the last block is not. Every other output
  (`-eigen`, several traits, `-lm`, standard output, standard error, the exit status) is
  GEMMA's bytes. The log has one more line, `## gemma_fast mode
  = default, ...`. No error of GEMMA is corrected in either mode.
* **Exact:** `-exact` anywhere on the command line (it is not an option of GEMMA 0.98.5), or
  `GEMMA_FAST_EXACT=1` (set, not empty, not `0`). GEMMA 0.98.5's result byte for byte,
  errors included. Use it to reproduce an analysis made with GEMMA, and to compare with
  GEMMA. "GEMMA" here means the static Linux binary of GEMMA's release 0.98.5, run with
  `OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell`.
* The changes of the default mode have names: `gemma_fast changes` lists them (`lmm_sums`,
  `lmm_logdet`, `kin_sym`), `GEMMA_FAST_OFF=name[,name]` turns some off (an unknown name:
  status 2). What each does, what it changes and by how much:
  [docs/IMPROVED_MODE.md](docs/IMPROVED_MODE.md).
* Both modes write the same bytes with any number of threads and on the plain path.

## Threads, and the plain path

The command line is GEMMA's, so the two switches of the program are environment variables
(the switches of the modes are in "The two modes"). Nothing that is written depends on them: not a byte of a file, of standard output or of
standard error, and not the exit status.

* `GEMMA_FAST_THREADS=N`: the number of threads (default: all cores). They are used for the
  tests of the SNPs (`-lmm` with one trait or several, `-lm` with a PLINK fileset) and for
  the three large matrix products (the relationship matrix of `-gk`, and the rotation of
  each block of genotypes in `-lmm`). A value that is not a whole number of at least 1 stops
  the program with status 2. Reading the files, `-eigen`, the null model and `-lm` with
  BIMBAM files run on one thread.
* `GEMMA_FAST_PLAIN=1`: the plain path, the original's steps one after the other on one
  thread with no shortcut. It is what the fast path is tested against; use it when a result
  of the fast path is in doubt, and report a difference as an error of the program.

The default is the number of cores the system gives the process (on Linux its affinity mask
and the limit of its control group). On a batch system that sets neither, give
`GEMMA_FAST_THREADS` the cores of the job.

## The usual run

```bash
gemma_fast -bfile mydata -gk 1 -o mydata                               # output/mydata.cXX.txt
gemma_fast -bfile mydata -k output/mydata.cXX.txt -lmm 4 -o mydata     # output/mydata.assoc.txt
gemma_fast -bfile mydata -k output/mydata.cXX.txt -lmm 4 -n 1 2 -o mv  # traits 1 and 2 together
gemma_fast -bfile mydata -lm 4 -o lm                                   # the linear model
gemma_fast -bfile mydata -k output/mydata.cXX.txt -eigen -o mydata     # output/mydata.eigenD.txt, .eigenU.txt
gemma_fast -bfile mydata -d output/mydata.eigenD.txt -u output/mydata.eigenU.txt -lmm 1 -o again
```

A runnable copy on synthetic data, compared with GEMMA's stored output: `./examples/run.sh`.

Inputs (GEMMA's, read as GEMMA reads them)

* `-bfile P`: the PLINK fileset `P.bed`, `P.bim`, `P.fam`. The phenotype is column 6 of the
  `.fam` file; further columns are further traits, chosen with `-n`. `-9` and `NA` are
  missing. People with a missing phenotype or covariate are left out of the analysis.
* `-g FILE -p FILE [-a FILE]`: BIMBAM mean genotypes (a row per SNP: name, two alleles, a
  value per person; `NA` is missing), a phenotype file (a row per person, a column per
  trait), and an annotation file (name, position, chromosome), without which the columns
  `chr` and `ps` are `-9`.
* `-k FILE`: a relationship matrix as `-gk` writes it (`-km 2` for the three-column form).
  `-d FILE -u FILE`: eigenvalues and eigenvectors as `-eigen` writes them, in place of `-k`.
* `-c FILE`: covariates, a row per person; give a column of 1 for the intercept.
* `-n 1 2 ...`: which phenotype columns; more than one with `-lmm` is the multivariate model.
* `-snps FILE`: test only these SNPs. `-miss 0.05`, `-maf 0.01`, `-r2 0.9999`, `-hwe 0` are
  GEMMA's defaults for the SNP filters; `-notsnp` switches the frequency filter off.

Outputs: under `output/` in the working directory, or `-outdir DIR`; the names start with
the value of `-o` (default `result`).

* `-gk 1`: `PREFIX.cXX.txt`; `-gk 2`: `PREFIX.sXX.txt` (n by n, tab-separated, 10 digits).
* `-eigen`: `PREFIX.eigenD.txt`, `PREFIX.eigenU.txt`.
* `-lmm`, `-lm`: `PREFIX.assoc.txt`: `chr rs ps n_miss allele1 allele0 af`, then for one trait
  `beta se logl_H1 l_remle l_mle p_wald p_lrt p_score` (the columns of the tests asked for),
  for several traits `beta_1 ... Vbeta_1_1 ...` and the p-values, for `-lm`
  `chr rs ps n_mis n_obs allele1 allele0 af beta se` and the p-values. `beta` is the effect
  of `allele1`.
* Every run: `PREFIX.log.txt`. It is GEMMA's log except for the lines that describe the
  program and the machine (`## Build profile`, `## GCC version`, `## OpenBlas` and the lines
  on its kernel and threads, which here name gemma_fast and the kernels it follows), the
  date (UTC here, local time in GEMMA) and the computation times.
* Standard output and standard error are GEMMA's, progress bar included. After the first
  progress bar GEMMA prints every number on standard output without decimals (`pve estimate
  =0` and the like); the log has the full values.

No p-value is read by any command: the tests take genotypes and phenotypes. P-values are
written as GEMMA writes them (`%e` of a double); nothing here treats one that underflows to
0 differently from GEMMA, and no case of the key has one.

## Exit status, messages, files

* 0: done.
* 1: GEMMA's own `error!` stops: an unrecognised option (`error! unrecognized option: -x`),
  a value out of range, a file of the fileset that cannot be opened, `-eigen` with two
  traits. The message is GEMMA's, on standard output.
* 130: a check of GEMMA failed. GEMMA then raises SIGINT against itself and dies, which a
  shell reports as 130; gemma_fast ends with status 130 and the same output. The line is
  GEMMA's: `ERROR: Enforce failed for ... in src/FILE.cpp at line N in FUNCTION` on standard
  output, `**** FAILED: ...` on standard error, or `GSL ERROR: ...`. Seen for: a relationship
  matrix, covariate, annotation or `-snps` file that cannot be opened (a fileset, genotype or
  phenotype file that cannot be opened is status 1), a matrix of the wrong size, `-loco`
  without `-a`, a phenotype
  column that is not there, eigenvector files of other people, a singular matrix in the
  multivariate model. What standard output had not yet flushed is lost, as in GEMMA. A
  script that calls GEMMA and treats 130 as "interrupted by the user" must not do so here
  or there.
* 2: not GEMMA's. The message starts with `gemma_fast:`. Either the option or analysis is
  not ported (the table above; also `-lmm 9` with several traits, `-pace 0`, a relationship
  matrix whose largest element is below 1e-146 or above 1e146 for `-eigen`), or GEMMA reads
  outside its arrays on this input and has no defined result (`-loco` as the last word of
  the command line, a covariate file with fewer rows than there are people or with rows of
  unequal length).
* A run that stops may leave no log and no output file; a file of an earlier run under the
  same prefix is not removed.

## Things that go wrong

All of these are GEMMA's behaviour, reproduced. `docs/GEMMA_NOTES.md` has each with its
place in GEMMA's source.

* **`-loco` with PLINK files leaves no chromosome out.** `-gk 1 -loco 2` on a fileset writes
  the matrix of all SNPs, and `-lmm ... -loco 2` tests all SNPs: the same files as without
  `-loco` (but `-a` is still demanded). Only with BIMBAM files does `-loco` work. For
  leave-one-chromosome-out on PLINK data, split the fileset by chromosome yourself.
* **A mixed-model run on BIMBAM files stops when the number of analysed SNPs is a multiple
  of 20,000** (20,000, 40,000, ...; also when it is 0): status 130 after the last SNP, and
  no `.assoc.txt`. This is `-lmm` with one trait; the multivariate model, `-lm` and `-gk`
  are not affected, and neither is PLINK input. Drop or add one SNP.
* **A genotype file without a final newline loses its last SNP** (BIMBAM input): the count
  of SNPs is one less, without a message.
* **Windows line ends in a BIMBAM genotype file**: an `NA` in the last column, followed by a
  carriage return, is not taken as missing when the SNPs are filtered and counted, and is
  read as the genotype 0 by the linear model and by the pass that filters the SNPs. Convert
  the file to Unix line ends first.
* **A truncated `.bed` file is not detected.** The SNPs beyond the cut are read as copies
  of the last byte that was there; they are filtered or tested like any other, and the run
  ends with status 0. The magic bytes of the file are not checked either. Check the size of
  the file: 3 + SNPs x ceil(people / 4) bytes.
* **`-lmm 1` on PLINK files, where the fit of a SNP fails** (the likelihood is not a number):
  the row has `beta` and `se` of the SNP before it, and `nan` as p-value. With `-lmm 4` it
  has the values of the score test's fit. Do not read `beta` in a row whose p-value is `nan`.
* **A negative variance gives a standard error, not `nan`**: GEMMA's square root takes the
  absolute value of a negative number, so `se` and the standard errors in the log can be the
  root of a variance estimate that was negative.
* **An option that needs a value and has none** (the last word, or followed by a word that
  starts with `-`) is skipped without a message. `-maf` after `-notsnp` is ignored.
  `-ksnps` is in GEMMA's help and is not an option.
* **`-eigen` and `-lmm -k` use two different eigensolvers** (LAPACK's `dsyev` and `dsyevr`),
  and `-eigen` writes 10 digits: `-lmm -d -u` gives other last digits than `-lmm -k` on the
  same matrix. Both are GEMMA's.
* **Other last digits than your own GEMMA.** A GEMMA built against another BLAS, run on
  several threads, or left to pick the kernels of the processor gives other last digits than
  the pinned binary on one thread with the Haswell kernels, and so than gemma_fast.
* **Speed and memory.** On one thread 2.4 to 49 times GEMMA's CPU time in a first
  measurement (the relationship matrix is the worst, and the more people the worse); the
  linear model costs what GEMMA's costs. Threads help the tests and the matrix products, see
  "Threads, and the plain path". Memory is GEMMA's (8 bytes per pair of people for each
  matrix held; blocks of 20,000 SNPs as doubles) plus the work arrays of each thread: 0.8 to
  2.2 times GEMMA's peak in that measurement.
* **A build that needs half the CPU time in the matrix products:**
  `RUSTFLAGS="-C target-feature=+fma" cargo build --release` lets the compiler use the
  processor's fused multiply-add where the default build calls a function for it. The bytes
  written are the same (the key passes with such a binary). It does not start on an x86-64
  processor without FMA, so it is not the default.

## Do not

* Do not use it for results today in place of GEMMA: it is unreleased and was compared on
  synthetic data only.
* Do not expect BSLMM, variance components, prediction or the debug options.
* Do not expect `-loco` to do anything with PLINK files.
* Do not pass a VCF, BGEN or PGEN file: GEMMA reads none, and neither does this.
* Do not compare with GEMMA on several threads or with other kernels and call a difference
  in the last digits an error of the port: compare with the pinned binary run as above, and
  give gemma_fast `-exact`. A default-mode run differs from GEMMA in the last digits of the
  tests of one trait by design.
* Do not claim it is faster than GEMMA without saying where: one measurement on simulated
  data says it is on the clock with four threads in the tests for 500 people, and that it is
  slower on one thread, for 2,000 people, and in the relationship matrix
  ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)).
* Do not give it more threads than the job has cores: set `GEMMA_FAST_THREADS`.

# Part 2: improving this repository

## Build and test

```bash
./build.sh                      # cargo build --release, copies bin/gemma_fast, runs selftest
cargo test --release            # the bundled answer key (tests/key): 107 runs, every byte, three ways; about eight minutes on four cores
GEMMA_FAST_ONLY=lmm4_ cargo test --release --test key     # compare only the cases whose name starts so (all are still run)
GEMMA_FAST_SEED=5 cargo test --release --test fast        # the fast path against the plain path on one random cohort again
./examples/run.sh               # the example, compared with GEMMA's stored output
```

`tests/key.rs` runs the whole key three times, on the plain path (`GEMMA_FAST_PLAIN=1`), on
the fast path with one thread and with four (`GEMMA_FAST_THREADS`): each must give GEMMA's
bytes. `tests/fast.rs` draws a cohort at random at every run (the seed is printed when it
fails) and compares every output of the fast path, with 1, 3 and 4 threads and with
speculative results dropped on purpose (`GEMMA_FAST_TEST_BAIL`), with the plain path's.
`tests/par.rs` compares the product in column blocks with the one call, every bit.

No GEMMA is needed for the tests. The key is rebuilt with the pinned binary
(`container/original/gemma_original.def` says where it comes from and checks its SHA-256):
`GEMMA=/path/to/gemma-0.98.5 bash validation/key/make_key.sh`. Nothing in `tests/key/data`,
`tests/key/expected` or `tests/key/manifest.tsv` is edited by hand. A new case is a line in
`tests/key/cases.tsv` (the cases run in order in one directory, so a later one may read
`output/<earlier name>.*`), a new input a function of `validation/key/make_data.py`.

The original must be run as `make_key.sh` runs it: `env --default-signal=INT`, one thread,
Haswell kernels. Without the first, a shell script that runs GEMMA in the background or
under some harnesses hands it an ignored SIGINT, GEMMA's `raise(SIGINT)` does nothing, and
GEMMA runs on past its failed check: other output, another status.

## Which file holds what

| File | Holds |
|---|---|
| `src/gemma.rs`, `src/main.rs` | `gemma.cpp`: the command line (`Assign`), the run of an analysis (`BatchRun`), the log; the refusals of what is not ported; `main`, with `selftest` before it |
| `src/param.rs` | `param.cpp`: the options, reading the files, the checks (`CheckParam`, `CheckData`), the filters, `CalcKin`, writing matrices |
| `src/io.rs`, `src/text.rs`, `src/cstr.rs` | `gemma_io.cpp`: the readers, each with the line function and delimiters of the original; glibc's `atof`, `atoi`, `strtok`; the gzip input |
| `src/kin.rs` | `PlinkKin`, `BimbamKin`: the relationship matrix in blocks of 20,000 SNPs, one `dgemm` per block |
| `src/eigenlib.rs`, `src/dsyev.rs` | `lapack.cpp`: the eigendecomposition (`dsyev` for `-eigen`, `dsyevr` for the tests), LU through GSL. `src/dsyev.rs` is LAPACK's `dsyev` and is temporary: it belongs in fast_core with a key of its own |
| `src/lmm.rs` | `lmm.cpp`: the null model and the tests of one trait (the plain path, and the loop that hands the SNPs of a block to the fast one) |
| `src/lmm_fast.rs` | the fast path of the tests of one trait: the quantities of a block that do not depend on the SNP, computed once; what the original computes twice for one lambda, computed once |
| `src/mvlmm.rs` | `mvlmm.cpp`: the multivariate model |
| `src/lm.rs` | `lm.cpp`: the linear model |
| `src/changes.rs` | not GEMMA's: the two modes (`-exact`, `GEMMA_FAST_EXACT`), the named changes of the default mode, `GEMMA_FAST_OFF`, the line of the log, `gemma_fast changes` |
| `src/improved/` | the routes of the default mode: `lmm1.rs` the tests of one trait (`lmm_sums`, `lmm_logdet`), `kin.rs` the relationship matrix by its upper triangle (`kin_sym`), `kernels.rs` the sums in four lanes (AVX2 and portable, the same bits) and the logarithm of a product |
| `src/par.rs` | not GEMMA's: the switches `GEMMA_FAST_PLAIN` and `GEMMA_FAST_THREADS`, the threads, the rule of speculation (a SNP computed out of turn is kept only if it met nothing the original carries between SNPs), the product in column blocks |
| `src/mathfunc.rs`, `src/types.rs` | `mathfunc.cpp`; a matrix as GSL holds one |
| `src/debug.rs` | `debug.cpp`: what happens when a check fails (the statuses 130 and 2) |
| `src/out.rs`, `src/fmt.rs` | `std::cout` with its buffer and format state; `%e`, `%f`, `%g` |
| `src/help/` | GEMMA's help texts and licence text, as its binary prints them |
| `src/selftest.rs` | `selftest`: nine cases of the key compiled into the program |
| `tests/key.rs`, `tests/key/` | the answer key and its comparison, on the plain path, one thread and four; `tests/selftest.rs` |
| `tests/fast.rs`, `tests/par.rs` | the fast path against the plain path on fresh random input, in both modes; the product in column blocks against the one call |
| `tests/modes.rs` | the whole key in the default mode against the exact mode: what may differ, by how much, and that nothing discrete does; the switches of the modes |
| `validation/bench/` | a first timing on simulated data: `make_bench_data.py`, `run_bench.sh`, `timed.py`, `first_measurement.tsv` |
| `validation/key/` | what makes the key: `make_data.py` (the synthetic sets), `extra_inputs.py`, `log_filter.py`, `make_key.sh` |
| `examples/` | a runnable example with GEMMA's output |
| `container/` | the recipes of the tool's images; `container/original/` the recipe of the original. None is built |
| `docs/` | VALIDATION, BENCHMARKS (a first measurement, not the benchmark), GEMMA_NOTES; `releases/` is empty until a first version |

From [fast_core](https://github.com/fast-genetics/fast_core), pinned by tag in `Cargo.toml`:
`fast_openblas::v039` (OpenBLAS 0.3.9's kernels and the LAPACK it bundles), `fast_gsl::v26`
(GSL 2.6: the tails, the root solvers, LU, `gsl_blas`), `fast_libm` (glibc's functions, and
`v231` for `log1p` and `hypot` of the glibc inside GEMMA's binary).

## Rules for a change

* **A change to a code path that affects results comes with the key rerun:** `cargo test
  --release`. Once a public campaign exists (`docs/VALIDATION.md`), with that too. The
  output must stay GEMMA's in every byte; do not loosen a comparison, and do not change
  `tests/key` to fit the program.
* **Raising the tag of a shared crate** (`fast_core`) is not a change to a code path that affects
  results: a released routine there never changes a bit, and that repository's CI holds it
  to that. It comes with the bundled key (`cargo test --release`), which CI runs on the pull request, and
  with nothing more; the public campaign is for changes to the code of this repository.
  The pull request is opened by the crate's release, and says whether a routine used here
  was rewritten: then see [CONTRIBUTING.md, "Raising a pin"](https://github.com/fast-genetics/skills/blob/main/CONTRIBUTING.md#raising-a-pin).
* **The order of floating-point operations is part of the result.** Do not reorder a sum,
  replace a division by a multiplication, let the compiler fuse a multiply and an add, or
  link a BLAS.
* **Never call a function of the system's maths library in code that produces results**
  (`f64::exp`, `ln`, `powf` and the like; `sqrt` is exact and allowed). Use fast_core's; a
  routine of GSL, OpenBLAS, LAPACK or glibc that is missing is added there with its own
  answer key, not written here. `src/dsyev.rs` is the one exception, and is to move.
* **A speed-up** goes beside the plain path, never in its place, behind a switch that turns
  it off (`GEMMA_FAST_PLAIN=1`; `par::plain()`), and is tested against the plain path
  (`tests/fast.rs`) and the key (`tests/key.rs` runs it three ways). One that changes a byte
  is not a speed-up. The ones that exist are in `src/par.rs` and `src/lmm_fast.rs`.
* **What a SNP's test takes from the SNP before it** is part of the result: the state of
  GSL's error handler, the values a failed fit leaves in place, the work arrays of the
  multivariate model, a warning on standard error, the end of the program. Code that reads
  or changes any of it, writes to standard output or standard error, or ends the program,
  calls `par::check()` first (`debug.rs` and `out.rs` do it for everything that goes through
  them), so that a thread that computes a SNP out of turn drops it and the SNP is computed
  in its turn on the plain path. New carried state without that call is an error the key
  may not find: add a case to `tests/fast.rs` that meets it.
* **The three large products** (`par::dgemm`) are cut into column blocks of a multiple of
  four columns, which gives the bits of the one call (`tests/par.rs`). Do not cut them
  another way, and not by rows, without that test on the new cut.
* **The exact mode is GEMMA's bytes**, and every test of it stays as it is: `tests/key.rs`,
  `tests/selftest.rs`, `selftest` and `examples/run.sh` run with `GEMMA_FAST_EXACT=1`.
* **A change of the default mode** (a route to GEMMA's answer that gives other last digits)
  is a named entry of `CHANGES` in `src/changes.rs`, checked with `changes::on(name)` (false
  in the exact mode and when named in `GEMMA_FAST_OFF`), with its code in `src/improved/`
  and a small hook in GEMMA's file. Its sums are in an order the program fixes: the same on
  every processor and number of threads, explicit `mul_add` where a fused operation is
  meant, no function of the system's maths library. It comes with its bound in
  `tests/modes.rs` (which must also show that nothing discrete differs: a test, a row, a
  `nan`, a p-value across 5e-8 or 0.05, the optimum of lambda), its section in
  `docs/IMPROVED_MODE.md` with what was measured on the key and on simulated cohorts, and a
  row of the README's folded section. A route that changes a discrete result is not taken.
  `GEMMA_FAST_TEST_DIGITS=N` (for this measurement only) writes `.assoc.txt` with N digits.
* **A correction** of an error of GEMMA (none exists) would be a named change of the default
  mode too, with a line that says when it changed a result, a case in the key, and a
  paragraph in `docs/GEMMA_NOTES.md` and in the README's folded section. Whether to have
  one is the maintainers' decision.
* **What GEMMA leaves undefined is refused, not guessed** (`debug::undefined`: status 2), and
  what is not ported is refused by name (`debug::not_ported`).
* **No code that only one architecture can run** without a portable path beside it: the
  AVX2 sums of `src/improved/kernels.rs` have their portable form, with the same operations,
  and a test that compares the two. Check the other targets before pushing: `cargo check
  --release --tests --target aarch64-apple-darwin` (and `x86_64-pc-windows-msvc`, `aarch64-unknown-linux-gnu`), after
  `rustup target add`. That is weaker than running the tests there.
* **CI:** `ci.yml` runs the secret scan, the build, `selftest` and the key on Linux x86-64,
  once per pull request and on main. It has not run yet. There is no `release.yml` so far: it is
  added from the template of the port-tool skill with the first release.
* **Releasing:** raise `version` in `Cargo.toml` and add `docs/releases/vX.Y.Z.md` in a pull
  request; the release is made when it is merged. Not before the steps listed in
  `docs/VALIDATION.md` under "Not done yet". See [CONTRIBUTING.md](CONTRIBUTING.md) and the
  organisation's rules linked there.

## What must never be written here

This repository is public, or will be made public with its whole history at once: every
commit of every branch, commit messages, branch names, release files, container images, CI
logs, and the text of issues, pull requests and their comments. A session that has worked on
a cluster or with private data knows things that must not arrive here. Before every commit,
push, issue, pull request and comment, read what you are about to write and look for:

* **Restricted data and what is derived from it:** genotypes, per-variant statistics, LD
  matrices, per-locus or per-sample results. Aggregate counts and timings of a private run
  may be reported, marked as private, if its data access agreement allows it; if you do not
  know that it does, ask.
* **What identifies an unpublished analysis:** the names of its cohorts, datasets, traits or
  studies, its dates, its design, the names of its pipeline stages, its file layout. Write
  "a private production run", not what it was.
* **Where the work ran:** the names of clusters, partitions, queues, accounts and projects,
  host names, user names, home and scratch paths, job logs and job ids.
* **Credentials:** tokens, keys, passwords, and the contents of environment variables.
* **Links into private places:** private documents, internal chats, private repositories.

Test data and examples are synthetic or public and downloadable, never a piece of private
data cut small. Validation scripts that are committed run on public data only; a script
written for a private run stays out of the repository.

If you are not sure whether something may be said, do not write it: describe it in general
terms and ask the person who directs the work. If you find that something of this kind is
already in the repository, in an issue or in a pull request, say so to that person at once,
without repeating it in a new public text, and do not rewrite history on your own.

## Contributing, and where the work is tracked

The organisation's rules are written in one place and hold here:
[CONTRIBUTING.md of fast-genetics/skills](https://github.com/fast-genetics/skills/blob/main/CONTRIBUTING.md).
Read it before starting work: where issues are filed and how work is tracked, who merges a
pull request (the rule differs for members of the organisation and for contributors from
outside), and the bar a tool must meet. The method for making a tool is the
[`port-tool` skill](https://github.com/fast-genetics/skills/blob/main/plugins/fast-genetics/skills/port-tool/SKILL.md).
