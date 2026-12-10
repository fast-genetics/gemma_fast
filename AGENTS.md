# gemma_fast (notes for people, scripts and AI agents)

gemma_fast computes what GEMMA 0.98.5 computes for an association study with a linear mixed
model (the relationship matrix, its eigendecomposition, the mixed model for one trait and for
several traits together, the linear model) and writes GEMMA's files, byte for byte. Part 1
is how to use it, part 2 how to work on this repository.

**State: version 0.0.0, nothing released.** The exact port exists and passes its bundled
answer key (107 runs of GEMMA's binary on synthetic data) on Linux x86-64. Not done: any
speed-up, a campaign on public data, a held-out review, a benchmark, a run on another
platform, a batch mode for many traits. The one timing taken is slower than GEMMA (the
multivariate test on 21,000 SNPs, one thread: 4.2 minutes against 3.5). Until those steps
are done there is no reason to prefer it to GEMMA. The proposal and the measurements of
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
| Any speed-up, and threads | the next step of the method; this is the plain port |
| A mode that corrects GEMMA's errors | there is one mode, GEMMA's result; corrections are a later step |

An option of the right-hand table stops the program with a line `gemma_fast: the option
-NAME of GEMMA is not ported` and status 2.

To have a part added, look first whether it is listed here, then propose it in an issue of
[fast-genetics/skills](https://github.com/fast-genetics/skills/issues) that names this tool: a part
of GEMMA is added to this tool, not made as a new one. The method is the
[`extend-tool` skill](https://github.com/fast-genetics/skills/blob/main/plugins/fast-genetics/skills/extend-tool/SKILL.md).

## When to use it, and when GEMMA is fine

* **Today: use GEMMA.** gemma_fast is not released, was run on synthetic data only, and is
  not faster.
* What it gives already: GEMMA's bytes from a program that builds from source with a Rust
  toolchain alone, on one thread, whatever the processor. GEMMA's own numbers depend on the
  kernels its OpenBLAS picks for the processor and on its threads; gemma_fast always gives
  those of the Haswell kernels on one thread.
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

## There is one mode

GEMMA 0.98.5's result, errors included. No `--exact` switch exists, because nothing else
does. "GEMMA" here means the static Linux binary of GEMMA's release 0.98.5, run with
`OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell`.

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
* **Speed and memory.** One thread, no shortcut: about GEMMA's time on one thread or more.
  Memory is GEMMA's (8 bytes per pair of people for each matrix held; blocks of 20,000 SNPs
  as doubles).

## Do not

* Do not use it for results today in place of GEMMA: it is unreleased and was compared on
  synthetic data only.
* Do not expect BSLMM, variance components, prediction or the debug options.
* Do not expect `-loco` to do anything with PLINK files.
* Do not pass a VCF, BGEN or PGEN file: GEMMA reads none, and neither does this.
* Do not compare with GEMMA on several threads or with other kernels and call a difference
  in the last digits an error of the port: compare with the pinned binary run as above.
* Do not claim it is faster than GEMMA: nothing has been measured that says so.

# Part 2: improving this repository

## Build and test

```bash
./build.sh                      # cargo build --release, copies bin/gemma_fast, runs selftest
cargo test --release            # the bundled answer key (tests/key): 107 runs, every byte; about six minutes
GEMMA_FAST_ONLY=lmm4_ cargo test --release --test key     # compare only the cases whose name starts so (all are still run)
./examples/run.sh               # the example, compared with GEMMA's stored output
```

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
| `src/lmm.rs` | `lmm.cpp`: the null model and the tests of one trait |
| `src/mvlmm.rs` | `mvlmm.cpp`: the multivariate model |
| `src/lm.rs` | `lm.cpp`: the linear model |
| `src/mathfunc.rs`, `src/types.rs` | `mathfunc.cpp`; a matrix as GSL holds one |
| `src/debug.rs` | `debug.cpp`: what happens when a check fails (the statuses 130 and 2) |
| `src/out.rs`, `src/fmt.rs` | `std::cout` with its buffer and format state; `%e`, `%f`, `%g` |
| `src/help/` | GEMMA's help texts and licence text, as its binary prints them |
| `src/selftest.rs` | `selftest`: nine cases of the key compiled into the program |
| `tests/key.rs`, `tests/key/` | the answer key and its comparison; `tests/selftest.rs` |
| `validation/key/` | what makes the key: `make_data.py` (the synthetic sets), `extra_inputs.py`, `log_filter.py`, `make_key.sh` |
| `examples/` | a runnable example with GEMMA's output |
| `container/` | the recipes of the tool's images; `container/original/` the recipe of the original. None is built |
| `docs/` | VALIDATION, GEMMA_NOTES; `releases/` is empty until a first version |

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
* **A speed-up** (none exists) goes beside the plain path, never in its place, behind a
  switch that turns it off, and is tested against the plain path and the key. One that
  changes a byte is not a speed-up.
* **A correction** of an error of GEMMA (none exists) would make a second, default mode: a
  named switch, `--exact` for GEMMA's result, a line that says when it changed a result, a
  case in the key, a paragraph in `docs/GEMMA_NOTES.md` and in the README's folded section.
  Whether to have one is the maintainers' decision.
* **What GEMMA leaves undefined is refused, not guessed** (`debug::undefined`: status 2), and
  what is not ported is refused by name (`debug::not_ported`).
* **No code that only one architecture can run** without a portable path beside it; there is
  none. Check the other targets before pushing: `cargo check --release --tests --target
  aarch64-apple-darwin` (and `x86_64-pc-windows-msvc`, `aarch64-unknown-linux-gnu`), after
  `rustup target add`. That is weaker than running the tests there.
* **CI:** `ci.yml` runs the secret scan, the build, `selftest` and the key on Linux x86-64,
  once per pull request and on main. `release.yml` is the template's; with version 0.0.0 and
  no notes its first job fails, which is the state until the first release is prepared.
  Neither has run yet.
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
