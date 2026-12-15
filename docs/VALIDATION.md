# Validation of gemma_fast

**State on 10 December 2026: version 0.0.0, nothing released.** One tier of the answer key
exists, the bundled one. It passes in every byte on Linux x86-64. The other tiers and the
review that the method asks for before a release are not done; they are listed at the end,
and no number in this file stands for them.

## The original, pinned

GEMMA 0.98.5 (25 August 2021), the static executable of its release on GitHub,
`gemma-0.98.5-linux-static-AMD64`, SHA-256
`ad3f3f43a2f8a1c00e71fae8f43676614170e06c99fc766a947acfe45605969b`. Its log names GCC 7.5.0,
GSL 2.6 and OpenBLAS 0.3.9 built with every kernel (`DYNAMIC_ARCH`); it holds glibc 2.31.
`container/original/gemma_original.def` downloads it and checks the hash (the recipe has
not been built; the key was made with the executable run directly).

GEMMA has no single output. Its numbers move in the last digits with

* **the kernels OpenBLAS picks for the processor** (the binary of 2021 does not know newer
  processors and falls back to older kernels on them), and
* **the number of threads** OpenBLAS uses.

The key is therefore made, and "the same as GEMMA" is defined, with
`OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1` on an x86-64 processor with AVX2 and FMA.
gemma_fast reproduces that order of operations on every machine.

## The bundled key

`tests/key`: 107 command lines (`cases.tsv`), run in order in one directory by the pinned
binary, each stored with its exit status, standard output, standard error and every file it
wrote: 516 outputs (`manifest.tsv`: size and SHA-256 of each). The 488 outputs up to 200 kB
are also stored whole in `tests/key/expected`, so that a difference can be named by its
line; the 28 larger ones are held by size and hash.

| Family | Cases | What they cover |
|---|---:|---|
| `gk1_*`, `gk2_*` | 24 | both matrices, PLINK and BIMBAM input, dosages, `-n`, a phenotype file with a fileset, `-maf`, `-hwe`, `-r2`, `-notsnp`, `-snps`, `-loco`, covariates, all four sets |
| `eigen_*` | 7 | `-eigen` from both matrices, on all four sets |
| `lmm*` | 36 | `-lmm 1` to `4` and without a number, covariates with and without an intercept, BIMBAM with and without annotation, `-d -u`, the filters, `-loco`, `-lmin -lmax -region`, `-km 2`, each trait, all four sets |
| `mv*` | 15 | the multivariate model with 2, 3 and 4 traits, each test, covariates, BIMBAM, `-crt`, the iteration options, `-loco`, the sets `tall` and `wide` |
| `lm*` | 11 | `-lm 1` to `4` and without a number, covariates, BIMBAM, all four sets |
| `err_*` | 14 | command lines GEMMA stops on or answers oddly: 6 with status 1, 7 with status 130, 1 that runs (`-lmm 9`) |

18 of the cases read BIMBAM files, the others PLINK filesets. Of the 107, 94 end with
status 0, 6 with 1 and 7 with 130.

The data are synthetic, made by `validation/key/make_data.py` with a generator of its own
(no library, the same bytes on every machine). Nothing is real data.

| Set | People | SNPs | Chromosomes | Traits | Made for |
|---|---:|---:|---:|---:|---|
| `small` | 150, in families | 400 | 3 | 4 | the ordinary run; missing genotypes and phenotypes, SNPs that fail each filter |
| `tiny` | 12 | 40 | 2 | 2 | the smallest runs, and those with nearly nothing left |
| `wide` | 60 | 21,000 | 4 | 2 | more SNPs than one block of 20,000 |
| `tall` | 600 | 120 | 2 | 3 | matrices large enough for the blocked LAPACK routines |

### What is compared

Exit status, standard output, standard error and every file a case writes, byte for byte.
A file the original does not write is an error too. Of the log (`PREFIX.log.txt`) these
lines are left out, in the key and in the comparison (`validation/key/log_filter.py`, the
same rule in `tests/key.rs`):

* `## Build profile`, `## GCC version`, `## OpenBlas` and its lines `arch`, `threads`,
  `parallel type`: they describe the program and the machine;
* `## Date`;
* everything from `## Computation Time:` on;
* in `## Command Line Input`, the path of the program is replaced by `gemma`.

Every other line of the log (the options, the counts, the estimates of the null model) is
compared.

### Running it

```bash
cargo test --release            # 107 runs, 516 outputs, every byte, three ways; about eight minutes on four cores
target/release/gemma_fast selftest    # nine of the cases, compiled into the program; three seconds
./examples/run.sh               # four of the files, with cmp
```

Last run on 10 December 2026, Linux x86-64: 107 of 107 cases identical; `selftest` 9 runs
and 44 outputs identical.

### Making it

```bash
GEMMA=/path/to/gemma-0.98.5-linux-static-AMD64 bash validation/key/make_key.sh
```

The script checks the SHA-256 of the executable, makes the data again, and runs every case
as

```bash
env --default-signal=INT OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 gemma ARGS -outdir output -o NAME
```

**Why `env --default-signal=INT`.** Where a check fails, GEMMA prints a line and calls
`raise(SIGINT)` (`debug.h`: `enforce`, `fail_msg`; `debug.cpp`: the handler of GSL errors),
"to keep the stack trace for gdb". A program started from a script can inherit SIGINT as
ignored (a shell does this for background jobs, and some harnesses for everything they
start). Then the raise does nothing, and GEMMA runs on past the check it failed: it reads a
matrix of the wrong size, writes other output, ends with another status. The first version
of this key was made that way and had to be made again. With the signal at its default the
process dies at the check, a shell reports 130, and what standard output had buffered is
lost; that is what the key holds and what gemma_fast does (it ends with status 130 itself,
without raising a signal).

## Other comparisons with the binary

* During development about 150 further command lines were run through both programs on
  synthetic data (variations of options and of malformed input). They are not stored in the
  repository, so the figure cannot be checked or repeated from it; it is reported, not shown.
* On 10 December 2026, 36 command lines were run through both programs to check the
  behaviours that `AGENTS.md` warns about, on variations of the sets `tiny` and `wide`: a
  BIMBAM file with Windows line ends and an `NA` in the last column, a file without a final
  newline, a truncated `.bed` file, 20,000 and 19,999 and 0 analysed SNPs, files that do not
  exist, a gzip-compressed genotype file. Exit status, standard output, standard error and
  the output files were the same in all 36. These inputs are not part of the key yet; they should become cases of it.

## Platforms

Tested on Linux x86-64 only. `cargo check --release --tests` passes for
`aarch64-unknown-linux-gnu`, `aarch64-apple-darwin` and `x86_64-pc-windows-msvc`; no test
was run on any of them. The only architecture-specific code of the program's own is the AVX2
form of the sums of the default mode (`src/improved/kernels.rs`), which has a portable form
beside it with the same operations, tested against it; the shared routines are tested on all
four platforms in fast_core, so the same bytes are expected there; that is not a
measurement.

## The fast path against the plain path

The program has two paths that must write the same bytes: the plain one
(`GEMMA_FAST_PLAIN=1`: the original's steps, one SNP after the other) and the fast one
(threads over the SNPs and in the large matrix products, and work saved in the tests of one
trait; `GEMMA_FAST_THREADS`). What holds them together:

* **The key, three ways** (`tests/key.rs`): all 107 runs on the plain path, on the fast path
  with one thread and with four. Each way must give GEMMA's bytes.
* **A random cohort at every run of the tests** (`tests/fast.rs`): 97 people and 900 SNPs,
  and 41 people and 20,600 SNPs (more than a block), drawn from a seed taken from the clock,
  as a PLINK fileset and as BIMBAM files. 30 command lines (the relationship matrix, the
  tests of one trait in all four modes, of two and three traits, the linear model; with the
  filters off, so that monomorphic SNPs and a SNP that is itself a covariate are tested; a
  `.bed` file that ends too early, which the default mode refuses with status 2; three
  runs with Brent's search held to one step by `GEMMA_FAST_TEST_BRENT_STEPS=1`, so that the
  search gives up at many SNPs) are run on the plain path and on the fast path with 1, 3
  and 4 threads, and with every third or seventh SNP sent back from the fast path to the
  plain one on purpose. Status, standard output, standard error and every file must be the
  plain path's. Among the cases are a fit without a solution, for which the original writes
  values of the SNP before it, and, for some cohorts, a multivariate fit or a search for
  lambda that ends the program with an error of GSL in the middle of the SNPs (seed
  126839719 has both).
* **The matrix product in blocks** (`tests/par.rs`): 3,088 products of random matrices of
  many shapes, cut for 2, 3, 4 and 7 threads, against the one call: every bit. Also the
  last block of the relationship matrix without its zero columns (`kin::inner_columns`)
  against the product over all 20,000 (or fewer) columns, for numbers of SNPs at and around
  the chunks of 256 and the end of the block.
* **The batch command** (`tests/batch.rs`): `gemma_fast batch` on bundled sets of the key and
  on a random set of 24 traits (with missing values shared by some traits, of one trait
  alone, everywhere, and a constant trait; PLINK and BIMBAM input; GEMMA's filters on and
  off; runs that stop with GEMMA's errors), on the plain path, with 1 and 4 threads, and
  with 3 threads, pieces of 8 SNPs and speculative results sent back. Every job's files,
  exit status and count of warnings must be those of `gemma_fast ... -n <column>` for that
  job alone, and a job that stops must have its message in the table.
* **The measurements** ([BENCHMARKS.md](BENCHMARKS.md)): on two simulated cohorts
  (500 people and 200,000 SNPs; 2,000 people and 50,000 SNPs) the matrix and the tables of
  results of every way of running the exact port were GEMMA's bytes, in the first
  measurement and again in the third, with fast_core's new kernels (the exact mode on four
  threads; in the default mode the tests of two traits and the linear model too).

What this does not show: that every place where the original carries something from one SNP
to the next was found. The kinds of place that were found are named in `src/par.rs`; the key has no
case, and no random cohort is known to have met one, in which GEMMA's root finder gives up
with its warning and leaves GSL's error handler off for the SNPs after it. The tests reach
that place only with a switch that shortens the search (`GEMMA_FAST_TEST_BRENT_STEPS=1`, in
`tests/fast.rs` and `tests/modes.rs`), in both modes; no run of the pinned binary shows it.

## The default mode against the exact mode

The default mode ([IMPROVED_MODE.md](IMPROVED_MODE.md)) forms some sums in another order and
corrects seven errors of GEMMA; the exact mode is what the key holds. What is checked:

* **The key in both modes** (`tests/modes.rs`): all 107 cases, `.assoc.txt` with 17 digits.
  Everything but `.assoc.txt`, the relationship matrices and the line of the log that names
  the mode is the same bytes, except where a correction acted: that is one case of 107
  (`lmm4_tiny_n2`, where `sqrt_negative` makes `se(pve)` of the null model `nan` in the log
  and on standard output), named in the test, which fails on any other; the matrices are within 2e-9 of their largest element (in the
  key they are the same bytes); in `.assoc.txt` nothing discrete differs and every number is
  within the bound of its column.

  | Column | Numbers | Differ (17 digits) | Differ (6 digits) | Largest relative difference | Bound |
  |---|---:|---:|---:|---:|---:|
  | `beta` (relative to `se`) | 94,103 | 67,604 | 0 | 8.1e-11 | 1e-5 |
  | `se` | 94,103 | 54,953 | 0 | 2.5e-11 | 1e-5 |
  | `logl_H1` | 70,646 | 19,840 | 0 | 9.3e-13 | 1e-9 |
  | `l_remle` | 70,300 | 21,466 | 27 | 5.8e-6 | 1e-4 |
  | `l_mle` | 49,396 | 19,962 | 26 | 1.0e-5 | 1e-4 |
  | `p_wald` | 117,213 | 29,645 | 0 | 6.9e-11 | 1e-4 |
  | `p_lrt` | 95,856 | 15,079 | 0 | 3.6e-10 | 1e-4 |
  | `p_score` | 95,510 | 43,454 | 0 | 2.8e-11 | 1e-4 |
  | the columns of several traits, of `-lm`, `af`, the matrices | | 0 | 0 | 0 | |

  37 cases have an `.assoc.txt` that differs at 17 digits, 3 at GEMMA's six digits (in
  lambda only).
* **Three simulated cohorts** (500 people and 200,000 SNPs, 2,000 and 50,000, 1,000 and
  20,000): 5, 9 and 1 rows of the tests differ at six digits, none discretely; the
  relationship matrix is the same bytes for the first and the last, and differs in the tenth
  digit of 16 of 4 million elements for the second. The tables are in
  [IMPROVED_MODE.md](IMPROVED_MODE.md#simulated-cohorts).
* **The corrections** (`tests/modes.rs`, one test each): on input the test makes (a cohort
  of two people on which a fit fails, a cut `.bed` file, a genotype file without its last
  newline, files with Windows line ends, 20,000 and 0 analysed SNPs of the set `wide`, a
  search held to one step), the error in the exact mode, the corrected files in the default
  mode on the fast and on the plain path, the correction switched off alone giving the exact
  mode's files, and the line in the log and on standard error exactly when the correction
  acted. Where there is an independent route to the right result the test takes it: the same
  file with its newline, with Unix line ends, the run of 20,001 SNPs without its last row,
  the exact mode's own values for every field the correction does not touch. Each error was
  also seen in the pinned binary, except `gsl_handler`, which no known input reaches
  ([GEMMA_NOTES.md](GEMMA_NOTES.md), section 7). Counts on the key: `sqrt_negative` changes
  1 run of 107, the other six none.
* **Where a test is ill-posed** (`tests/modes.rs`,
  `the_modes_end_alike_where_a_test_is_ill_posed`): with the filters off, a SNP that equals
  a covariate stops GEMMA with an error of GSL in some runs and gives a row without meaning
  in others, by the last bits of its sums. The default mode computes such a SNP by GEMMA's
  own route, so the two modes end alike: on 30 random cohorts 919 of 2,760 runs differed
  discretely before that rule (456 in the exit status) and none with it, and none of 11,040
  runs on 120 fresh cohorts ([IMPROVED_MODE.md](IMPROVED_MODE.md#where-a-test-is-ill-posed):
  the rule in exact terms, the counts, the cost, and what it does not prove). The comparison
  is the exact mode against the default mode with the corrections off; the test repeats it
  on four of those cohorts and two fresh ones at every run.
* **The fast path in the default mode** (`tests/fast.rs`, `tests/modes.rs`): the plain path,
  one thread and several, with speculation dropped on purpose, write the same bytes in the
  default mode too; the AVX2 sums give the bits of the portable ones (unit tests of
  `src/improved/kernels.rs`, on random input).

## Not done yet

Each of these is required by the organisation's method before a release
([port-tool](https://github.com/fast-genetics/skills/blob/main/plugins/fast-genetics/skills/port-tool/SKILL.md)).

* **A public campaign.** No comparison on public data has been run. (GEMMA's own example,
  the mouse data of its repository, and a chromosome of the 1000 Genomes panel were used to
  measure GEMMA's cost before the port began; gemma_fast was not run on them.)
* **Simulated cohorts of realistic size.** Not run. The largest set of the key has 600
  people; the largest number of SNPs is 21,000.
* **A held-out review** by an agent that did not write the port. Not made.
* **A benchmark.** None. Three measurements exist ([BENCHMARKS.md](BENCHMARKS.md)):
  simulated data, one machine, one run of each command.
* **Speed of the multivariate model on one thread.** In the third measurement, with
  fast_core's new kernels, one thread needs less CPU time than GEMMA for the relationship
  matrix, the tests of one trait and the linear model, but 1.04 to 1.27 times GEMMA's for
  the tests of two traits (products of small matrices per SNP).
* **A second mode.** None; the errors of GEMMA in `docs/GEMMA_NOTES.md` are reproduced.
* **The other platforms.** Not run.
* **The container images.** Recipes only; none was built.
* **CI.** The workflows are written and have not run.
* **Gaps of the key that are known:** no case with a truncated or malformed fileset, with
  Windows line ends, with a file that lacks its final newline, with exactly 20,000 analysed
  SNPs, with gzip-compressed input, or with a SNP whose fit fails; the text of GSL's error
  messages is reproduced for the errors the key meets, not for all GSL can raise.
