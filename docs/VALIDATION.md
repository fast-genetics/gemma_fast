# Validation of gemma_fast

**State on 16 December 2026, for the first release (0.1.0).** Two tiers of the answer key
exist: the bundled one (137 runs on synthetic data) and a campaign on public data (99
command lines on 1,940 mice and on 449 people with up to 6.7 million SNPs). In the exact
mode both pass in every byte on Linux x86-64: of the public campaign, all 679 outputs of
the 96 cases that GEMMA ran and gemma_fast does not refuse. One difference of the exact
mode is known and not repaired: in a run whose results are all NaN it gives NaN wherever
GEMMA gives NaN and can differ in its sign ("The held-out review", the sweep). The campaign found four things that the bundled key had not,
all repaired ("What the campaign found"). One held-out review was made, on 15 and 16 December 2026: its first run failed on 1 of 551
calls in each mode and showed three errors of the documents; after the repairs the same
reviewer ran its unchanged set again, and every call passed ("The held-out review"). What
is known and open is listed at the end.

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

`tests/key`: 137 command lines (`cases.tsv`), run in order in one directory by the pinned
binary. 126 are stored with their exit status, standard output, standard error and every
file they wrote: 614 outputs (`manifest.tsv`: size and SHA-256 of each). The 582 outputs up
to 200 kB are also stored whole in `tests/key/expected`, so that a difference can be named
by its line; the 32 larger ones are held by size and hash. The other 11 cases (`refused_*`)
are command lines on which GEMMA has no result to compare with: it dies of a division by
zero, or computes from memory it has not written, so that its output can change from run to
run. Of those only GEMMA's exit status is stored, as a record, and gemma_fast must refuse
them ("What is compared").

| Family | Cases | What they cover |
|---|---:|---|
| `gk1_*`, `gk2_*` | 25 | both matrices, PLINK and BIMBAM input, dosages, `-n`, a phenotype file with a fileset, `-maf`, `-hwe`, `-r2`, `-notsnp`, `-snps`, `-loco`, covariates, all four sets, and the matrix of `flat` |
| `eigen_*` | 7 | `-eigen` from both matrices, on all four sets |
| `lmm*` | 46 | `-lmm 1` to `4` and without a number, covariates with and without an intercept, BIMBAM with and without annotation, `-d -u`, the filters, `-loco`, `-lmin -lmax -region`, `-km 2`, each trait, all four sets, and `lmm4_flat_n3`; nine of them with `-region 1`, `2`, `3` or `100` on all five sets (one interval is the whole range from `l_min` to `l_max`, the case the held-out review found the default mode's largest differences in) |
| `mv*` | 16 | the multivariate model with 2, 3 and 4 traits, each test, covariates, BIMBAM, `-crt`, the iteration options, `-loco`, `-region 1`, the sets `tall` and `wide` |
| `lm*` | 11 | `-lm 1` to `4` and without a number, covariates, BIMBAM, all four sets |
| `err_*` | 13 | command lines GEMMA stops on or answers oddly: 6 with status 1, 6 with status 130, 1 that runs (`-lmm 9`) |
| `pace_*` | 6 | `-pace` with values from 1 up in every analysis that counts SNPs, both formats: the output is that of any pace |
| `pace0_*` | 2 | `-pace 0` in the two analyses that do not divide by it (`-eigen`, and `-lmm` on BIMBAM files with 50 SNPs or more) |
| `refused_*` | 11 | 8 with `-pace 0` where GEMMA divides by it (both matrices, `-lm`, `-lmm`, the multivariate model, both formats; GEMMA dies with status 136), and 3 of the multivariate null model that GEMMA computes from memory it has not written (`-nri 0`; a first `V_g` that is not positive definite, with `-lmin 0` and with two traits of six people) |

26 of the cases read BIMBAM files, the others PLINK filesets. Of the 126 that are compared,
114 end with status 0, 6 with 1 and 6 with 130. GEMMA's status of the 11 refused ones is
136 in 8, 0 in 2 and 130 in 1.

The data are synthetic, made by `validation/key/make_data.py` with a generator of its own
(no library, the same bytes on every machine). Nothing is real data.

| Set | People | SNPs | Chromosomes | Traits | Made for |
|---|---:|---:|---:|---:|---|
| `small` | 150, in families | 400 | 3 | 4 | the ordinary run; missing genotypes and phenotypes, SNPs that fail each filter |
| `tiny` | 12 | 40 | 2 | 2 | the smallest runs, and those with nearly nothing left |
| `wide` | 60 | 21,000 | 4 | 2 | more SNPs than one block of 20,000 |
| `tall` | 600 | 120 | 2 | 3 | matrices large enough for the blocked LAPACK routines |
| `flat` | 100, unrelated | 3,000 (40 tested) | 2 | 8 | a likelihood that is flat in lambda, so that Newton's steps wander by rounding: the case the public campaign found (fileset only) |

### What is compared

Exit status, standard output, standard error and every file a case writes, byte for byte.
A file the original does not write is an error too. For a case named `refused_*`: the exit
status is 2, the last line of standard error starts with `gemma_fast: `, and no file is
written, on the plain path, on one thread and on four. Of the log (`PREFIX.log.txt`) these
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
cargo test --release            # 137 runs (126 in 614 outputs, 11 refusals), every byte, three ways; with the other tests about eight minutes on four cores
target/release/gemma_fast selftest    # nine of the cases, compiled into the program; three seconds
./examples/run.sh               # four of the files, with cmp
```

Last run on 16 December 2026, Linux x86-64: 137 of 137 cases as required (126 identical,
11 refused); `selftest` 9 runs and 44 outputs identical.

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

## Streams that cannot be written

`tests/streams.rs`: standard output and standard error as a pipe whose reader has gone and,
on Linux, as `/dev/full`, which refuses every write as a full disk does. The program's own
commands (`changes`, `selftest`, `batch -h`), whose result is their text, end with
`gemma_fast: cannot write to standard output: ...` and status 2; a run of GEMMA's command
line (`-gk`, `-lmm`, `-lm`, a run that GEMMA's check stops, a batch) ends with the status
it has with readers and writes the same files. No run ends with a panic. Before 16 December
2026 these commands ended with a panic (status 101), which the held-out set and the key
had not met.

**An output file that cannot be written whole.** GEMMA's behaviour was taken from the pinned
binary on 16 December 2026 by three routes, on the set `small` of the key, for `-gk 1`,
`-eigen`, `-lmm 4` from a fileset and from BIMBAM files, `-lm 4` and two traits together:
the output directory on a file system of 64 kB and of 16 kB that fills during the run (a
`tmpfs` with a size limit, mounted for this), a limit of 8,192 bytes on the size of a file
with its signal ignored (`trap '' XFSZ; ulimit -f 16`, where a write beyond the limit fails
with "File too large" after the part that fits; without the `trap` the program dies of
SIGXFSZ, which is another thing), and the output file as a link to `/dev/full`. In all of
them GEMMA ended with status 0, printed nothing about the file, and left it cut where the
first write failed (65,536, 16,384 and 8,192 bytes; later files empty). The exact mode gave
the same status, the same standard output and standard error (but for the lines that name
the program) and the same bytes of every file but the log in each of these runs; before
that day it printed `error writing file: NAME` where GEMMA prints nothing. The default mode
stops (`output_truncated`). `tests/modes.rs` holds both modes to this with the limit on the
size of a file and with `/dev/full`
(`output_truncated_a_file_that_cannot_be_written_whole_stops_the_run`); the file system
that fills is not in a test, because mounting one needs rights a test does not have, and no
case of the key stores GEMMA's output there.

## The fast path against the plain path

The program has two paths that must write the same bytes: the plain one
(`GEMMA_FAST_PLAIN=1`: the original's steps, one SNP after the other) and the fast one
(threads over the SNPs and in the large matrix products, and work saved in the tests of one
trait; `GEMMA_FAST_THREADS`). What holds them together:

* **The key, three ways** (`tests/key.rs`): all 137 runs on the plain path, on the fast path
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
corrects eight errors of GEMMA; the exact mode is what the key holds. What is checked:

* **The key in both modes** (`tests/modes.rs`): all 137 cases, `.assoc.txt` with 17 digits.
  Everything but `.assoc.txt` and the line of the log that names
  the mode is the same bytes, the relationship matrices too, except where a correction acted: that is three cases of 137
  (`lmm4_tiny_n2`, `lmm4_flat_n3` and `lmm4_flat_n3_region1`, where `sqrt_negative` makes `se(pve)` of the null model `nan` in the log
  and on standard output), named in the test, which fails on any other; the refused cases are refused alike; in `.assoc.txt` nothing discrete differs and every number is
  within the bound of its column. The bounds are the ones the documents state
  ([IMPROVED_MODE.md](IMPROVED_MODE.md#lmm_sums-the-sums-of-the-tests-of-one-trait)); until
  the held-out review the test allowed 1e-5 and 1e-4 where the documents said 2e-6.

  | Column | Numbers | Differ (17 digits) | Differ (6 digits) | Largest relative difference | Bound |
  |---|---:|---:|---:|---:|---:|
  | `beta` (relative to `se`) | 117,400 | 80,054 | 0 | 1.6e-11 | 1e-6 |
  | `se` | 117,400 | 63,735 | 0 | 1.5e-11 | 1e-6 |
  | `logl_H1` | 93,942 | 19,720 | 0 | 3.9e-11 | 1e-8 |
  | `l_remle` | 93,251 | 20,250 | 0 | 1.2e-10 | 1e-7 |
  | `l_mle` | 72,000 | 17,950 | 0 | 4.3e-11 | 1e-7 |
  | `p_wald` | 141,201 | 31,125 | 0 | 1.7e-11 | 1e-6 |
  | `p_lrt` | 119,152 | 15,103 | 12 | 5.8e-8 | by the two likelihoods; 0 of 71,654 beyond it |
  | `p_score` | 118,461 | 55,599 | 0 | 5.6e-9 | 1e-6 |
  | the columns of several traits, of `-lm`, `af`, the matrices | | 0 | 0 | 0 | the same bytes |

  48 cases have an `.assoc.txt` that differs at 17 digits, 2 at GEMMA's six digits
  (`lmm4_flat_n3` and `lmm4_flat_n3_region1`, six values of `p_lrt` near 1 each). Before the rules on Newton's steps
  and on Brent's point
  ([IMPROVED_MODE.md](IMPROVED_MODE.md#where-a-test-is-ill-posed), items 5 and 9) the lambdas of
  the set `wide` differed by up to 1e-5 relative, the tolerance of GEMMA's search; the SNPs
  concerned now go GEMMA's route.
* **Random option sets** (`tests/modes.rs`,
  `the_speed_ups_stay_within_the_bounds_under_random_options`): 360 command lines per mode
  at every run of the tests (six random cohorts, 60 sets of options each: `-lmm 1` to `4`,
  both formats, both matrices, `-region` 1 to 200, ranges of lambda, covariates, filters),
  held to the same requirements and bounds as the key. Largest relative differences in
  those 360 and, in brackets, in a run of 1,800 (16 December 2026): `beta` 1.1e-8 of `se`
  (4.4e-8), `se` 6.0e-9 (2.2e-8), `logl_H1` 1.5e-9 (1.5e-9), `l_remle` 5.5e-10 (7.5e-10),
  `l_mle` 4.8e-11 (5.6e-11), `p_wald` 8.9e-9 (3.3e-8), `p_score` 8.9e-9 (4.3e-8), `p_lrt`
  8.8e-6 (2.2e-5), each at a p near 1 and none beyond what its likelihoods allow. Nothing
  discrete differs, and no p-value is across 5e-8 or 0.05.
* **`-pace 0`** (`tests/modes.rs`, `pace_0_is_refused_wherever_gemma_divides_by_it`): every
  analysis and both formats, in both modes: status 2, the `gemma_fast:` line and no file
  where GEMMA divides by the pace, and the bytes of the same run without `-pace` where it
  does not.
* **Three simulated cohorts** (500 people and 200,000 SNPs, 2,000 and 50,000, 1,000 and
  20,000; measured before the held-out review and not again): 5, 9 and 1 rows of the tests
  differ at six digits, none discretely. The tables are in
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
  3 runs of 137, the other six none; on public data see "The public campaign".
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

## The public campaign

Run on 15 and 16 December 2026 on Linux x86-64, on public data only, whole, after the
repairs that followed the held-out review. Three programs ran every
case: the pinned binary of GEMMA 0.98.5, `gemma_fast -exact` and `gemma_fast` in its default
mode. The tables of results are in `docs/results/public/` (times and counts, no result per
variant); the scripts are in `validation/public/`, numbered in the order they are run.

### The data

| Data | What | People | SNPs | Traits |
|---|---|---:|---:|---:|
| `mouse` | the example of GEMMA's own repository at the tag `v0.98.5`: mice of a heterogeneous stock, as a PLINK fileset and as BIMBAM mean genotypes | 1,940 | 12,226 | 6, each missing for 360 to 1,287 mice |
| `geuv` | the people of GEUVADIS (E-GEUV-1: expression in lymphoblastoid cell lines) who are in the 30x phased panel of the 1000 Genomes Project on GRCh38: CEU 91, FIN 92, GBR 86, TSI 91, YRI 89 | 449 | see below | 102: the expression of the first 100 genes of chromosome 22 of the GEUVADIS table and of HLA-DQA1 and HLA-DQB1 |

The filesets of `geuv`, all of biallelic single-nucleotide variants:

| Set | SNPs | What |
|---|---:|---|
| `geuv_genome` | 6,671,528 | the 22 autosomes, frequency 5% or more among the 449 |
| `geuv6` | 786,418 | chromosome 6 with the MHC, frequency 1% or more; 54,947 of its SNPs are in the MHC |
| `geuv22` | 183,388 | chromosome 22, frequency 1% or more |
| `geuv_thin` | 254,822 | of `geuv_genome`, SNPs at least 10,000 base pairs apart: the set the relationship matrices are made from |
| `geuv_b` | 47,601 | chromosomes 21 and 22 of `geuv_genome`, at least 1,000 base pairs apart, as BIMBAM mean genotypes compressed with gzip, with annotation |

The covariates of `geuv` are an intercept, the sex and four columns for the populations; of
`mouse`, an intercept and the sex. Nothing was imputed or simulated. The mice and the 449
people are small cohorts: the campaign has many SNPs and few people, and no public
genotypes of tens of thousands of people exist to run. What more people cost is in the
simulated cohorts below.

`01_download.sh` fetches 30 files (the six files of the example from
raw.githubusercontent.com, the expression table from ftp.ebi.ac.uk, the sample table and the
22 VCF files, 29.8 GB, from ftp.1000genomes.ebi.ac.uk), checks each against its SHA-256 in
`validation/public/downloads.sha256`, and converts each VCF file to a fileset with PLINK 2
and removes it. `02_prepare.sh` makes the sets above; the SHA-256 of the 27 files it makes
are in `validation/public/prepared.sha256`, so that a second machine can see that it runs
the same input. No file of the data is in the repository.

### The cases

`validation/public/cases.tsv`: 99 command lines, 54 on `mouse` and 45 on `geuv`. Each
program runs them in order in a directory of its own, so that a later case reads what an
earlier case of the same program wrote (the tests read the relationship matrix or the
eigendecomposition of an earlier case: every chain is `-gk`, then `-eigen` or `-lmm`).

| Kind | Cases | What they cover |
|---|---:|---|
| `-gk` | 19 | both matrices, PLINK and BIMBAM input, `-n`, `-maf`, a phenotype file with a fileset, `-loco` with both formats, the whole genome (one matrix of 6.7 million SNPs, 334 blocks) |
| `-eigen` | 5 | of both matrices, of the matrix of the whole genome |
| `-lmm`, one trait | 42 | `-lmm 1` to `4`, with and without covariates, both formats with and without annotation, `-d -u`, each trait of the mice, the filters, `-snps`, `-notsnp`, `-loco`, a matrix of the SNPs that are tested, chromosome 6 with a trait of the MHC, the whole genome |
| `-lmm`, several traits | 14 | 2, 3 and 4 traits, each test, covariates, `-crt`, both formats, `-d -u`, `-snps`, `-loco` |
| `-lm` | 15 | `-lm 1` to `4`, covariates, both formats, the MHC, the whole genome |
| `gemma_fast batch` | 4 | 6 traits of the mice from both formats (every trait has its own pattern of missing values), 40 and 20 traits of `geuv` (one group); GEMMA runs one run per trait |

Three cases are not three programs against each other. `gg_lmm4_c` (the whole genome, `-lmm
4` with covariates) was not run by GEMMA: it needs about two hours there (an estimate, 199
CPU seconds for the same command on chromosome 22 times 36.4 for the SNPs), so its files are
compared between the two modes only, and `gg_lmm1` is the case of the whole genome that all
three ran. `g6_mv2_mhc` and `m_mv4_n1356` are runs on which GEMMA has no defined result
(below); they are marked `undefined` in the table of cases.

### What is compared

`04_compare.py`, in four parts.

1. **The exact mode against GEMMA**: exit status, standard output, standard error and every
   file, byte for byte, with the lines of the log left out that the bundled key leaves out
   ("What is compared" above). For a batch: each job's two files against the files of
   GEMMA's run of that trait, and its exit status in the table of jobs. A difference is
   reported with its file and first line.
2. **The default mode against the exact mode**: the exit status, which files exist, the rows
   of every table, every field that is not a number, every `nan` and infinity, every p-value
   on its side of 5e-8 and of 0.05 and the optimum of lambda (two values of `l_remle` or
   `l_mle` more than 1e-3 apart, relative, are two optima) must be equal, unless the difference is of the kind a
   correction makes and the log of the run says that correction acted; such differences are
   counted per correction. Numbers are compared per column (how many differ as printed, and
   the largest relative difference).
3. **Threads**: the files of the runs on four threads against those on one.
4. **The routes**: how many tests of a SNP the default mode computed by GEMMA's own route,
   and why (`GEMMA_FAST_TEST_ROUTES=1`).

`04_compare.py --plant CASE` shows that the comparison finds a difference: it changes one
digit of one number of an output file of the exact mode, and in the default mode's table
removes a row, turns a number into `nan`, moves a p-value across 5e-8, doubles a lambda and
changes a name, all in copies of the results, and requires each to be reported. It was run on `gb_lmm1_c_noanno`: every planted difference was found.

### The result

**The exact mode against GEMMA.** 96 cases were run by both (164 runs of GEMMA: a batch is
one run per trait there); 95 end with status 0 and 1 with status 130, in both programs.
679 outputs were compared (exit status, standard output, standard error, the log and every
other file): **679 are identical.** Of the other three cases, `gg_lmm4_c` was not run by
GEMMA, and `g6_mv2_mhc` and `m_mv4_n1356` are refused by gemma_fast with status 2 in both
modes, where GEMMA dies with status 130, the first after 193 CPU seconds (finding 1
below). The largest files compared are the tables of the whole genome: 6,671,528 rows each
(`gg_lmm1`, `gg_lm1_c`).

**The default mode against the exact mode.** All 99 cases; nothing discrete differs that a
correction does not account for. The numbers are in "The two modes on public data".

**Threads.** The default mode on four threads wrote the bytes of the default mode on one
thread in all 99 cases (634 outputs; of the standard error of a batch, whose last line says
how many seconds it took, every byte but those seconds).

### What the campaign found

Four things, all repaired in the program before the numbers below were taken. The bundled
key had passed with each of them.

1. **The exact mode differed from GEMMA in one case**, `g6_mv2_mhc`: two expression traits
   of the MHC (HLA-DQA1 and HLA-DQB1, standard deviations near 180) tested together on the
   54,947 SNPs of the MHC with `-lmm 2`. On the first 52 SNPs of that list GEMMA ended with
   status 0 and the port stopped with `GSL ERROR: matrix is singular in lu.c at line 449`
   at the 49th. The cause is in GEMMA: where the EM steps of a SNP leave a `V_g` or `V_e`
   that is not positive definite, `MphNR` computes the deviation of the likelihood from
   two matrices it has allocated and not filled (`Qi`, `QixHiy`; `mvlmm.cpp`, lines 2634
   to 2738), so the row GEMMA writes depends on what the memory held: the same SNP had
   `beta` 43.45 and 90.41 when it was the first SNP of a run and 47.78 and 93.66 after 48
   others, in two runs of the pinned binary. On the whole list GEMMA itself dies with
   status 130 after about 200 CPU seconds. GEMMA has no defined result there, so the repair is a
   refusal, as for the other places where GEMMA reads what it has not written: both modes
   stop at such a SNP with status 2 and say why ([GEMMA_NOTES.md](GEMMA_NOTES.md), 5.7).
   The case stays in the table of cases, marked `undefined`: the comparison requires the
   refusal and counts no output of it. The same spot in the null model, which a case of the key (two traits of the six
   people of `tiny`) and one of the mice (`m_mv4_n1356`) reach, was at first left as it
   was, because GEMMA's result there was the same in every run seen (a stop with `matrix is
   singular`, status 130) and the port's equalled it. The sweep of odd option values that
   followed the held-out review showed that this was luck: with `-lmin 0` on the set
   `small` GEMMA reaches the same lines, ends with status 0 and writes standard errors near
   7e22.
   Since 16 December 2026 both modes refuse the null model there too; the key's case is
   `refused_mv4_tiny_null` (with `refused_mv4_small_lmin0`), and `m_mv4_n1356` is marked
   `undefined` like `g6_mv2_mhc`. No small synthetic
   input that reaches the refusal in the test of a SNP was found (the sets of the key,
   pairs of their traits, traits scaled by 50 to 1,000), so no bundled case holds that
   one; the public case does.
2. **The default mode differed discretely from the exact mode in one case** with the
   corrections off, `g22_lmm1_own` (183,388 SNPs of chromosome 22, the relationship matrix
   of those same SNPs, a trait of which that matrix explains nothing): in 4 rows GEMMA and
   the exact mode write `nan` for `logl_H1`, `l_remle` and `p_wald`, because the iterates of
   Newton's method wander by rounding near a lambda of 3e-5 and do not come within 1e-5 of
   each other in 100 steps; the default mode's iterates met that test by chance after 10
   steps, and it wrote a fit. The rule by which a SNP goes GEMMA's route
   ([IMPROVED_MODE.md](IMPROVED_MODE.md#where-a-test-is-ill-posed)) had no check there and
   has one now (item 5). A search over synthetic cohorts found the same in one SNP, which
   is the key's case `lmm4_flat_n3` (set `flat`).
3. **The default mode chose another optimum of lambda in 2 rows** of one case
   (`gb_batch20`: one trait of its 20, 47,601 SNPs each): `l_mle` 0.3865 where GEMMA has
   0.1023 in one row, `l_remle` 0.2445 where GEMMA has 0.1023 in another. There the derivative of the likelihood crosses 0 three times inside one
   interval of the grid; Brent's method came to the first root to the last digit, where the
   sign of the derivative is rounding, and GEMMA's sums and the default mode's gave it two
   signs: GEMMA's search ended at that root and the default mode's went on to the third,
   whose likelihood is higher by 1e-5 of it. Both are outcomes of GEMMA's method, but
   the optimum is a discrete result, and the default mode has to give GEMMA's. The rule has
   a check there now (item 6: the sign of the derivative at every point Brent's method asks
   for). The first form of the comparison did not report such rows as discrete (they showed
   as a largest relative difference of 0.74 in `l_mle`); it now does, for two lambdas more
   than 1e-3 apart. Searches over synthetic cohorts (about 650 cohorts of 40 to 200 people
   with 8 traits each, unrelated and in families, `-lmm 4`) found no such row, so no bundled case holds
   it; the public cases do.
4. **The count of `failed_fit` was too low** where the fits of two SNPs in a row fail: the
   second was not counted. The rows were right; the line of the log now counts both.

### The two modes on public data

The default mode against the exact mode, each in its own chain (a test of the default mode
reads the relationship matrix the default mode made, which is now the exact mode's, byte
for byte). Of 523 files and streams, 414 are the same bytes. No row, name, `nan`, exit
status, side of a p-value or optimum of lambda differs but where a correction acted (next
section).

| What | Cases | Numbers | Differ as printed | Largest difference |
|---|---:|---:|---:|---|
| relationship matrices | 19 | 43,012,408 elements | 0 | 0 |
| eigendecompositions | 5 | 8,148,660 | 0 | 0 |
| several traits and the linear model, rows | 29 | 9,166,950 rows | 0 | 0 |
| the tests of one trait, rows (`lmm_sums`, `lmm_logdet`) | 46 | 25,740,188 rows | 537,822 rows, in 22 cases | per column below |

Until 15 December 2026 the default mode made its own relationship matrix (`kin_sym`),
which differed from GEMMA's in last digits; the eigendecompositions and the multivariate
tests that read it then differed too, one case by 2e-3 in a `p_wald`. That change is
removed ("The held-out review"), and with it every difference outside the tests of one
trait.

The comparison reads the tables as printed, with six digits:

| Column | Numbers | Differ as printed | Largest relative difference, as printed |
|---|---:|---:|---:|
| `af` | 34,907,138 | 0 | 0 |
| `beta` (relative to `se`) | 33,815,157 | 18,174 | 1.7e-6 |
| `se` | 33,815,157 | 268 | 9.7e-7 |
| `logl_H1` | 25,546,032 | 880 | 5.8e-7 |
| `l_remle` | 25,317,311 | 946 | 9.8e-7 |
| `l_mle` | 10,147,571 | 37 | 5.9e-7 |
| `p_wald` | 34,027,168 | 7,321 | 9.9e-7 |
| `p_lrt` | 11,343,197 | 518,006 | 9.3e-4 |
| `p_score` | 11,356,233 | 12,634 | 1.0e-6 |
| `beta_1`, `beta_2`, ... (several traits) | 1,420,434 | 0 | 0 |
| `Vbeta_1_1`, ... (several traits) | 2,277,811 | 0 | 0 |

A difference of about 1e-6 in this table is one unit of the last printed digit, not the
size of the difference. For that, 66 of the cases (every one that is a matrix, an
eigendecomposition or tests of one trait, without the whole genome) were run again in both
modes with 17 digits and held, row by row, against the bounds that `tests/modes.rs`
enforces on the key: in 11,948,154 rows of tests the largest differences were 5.1e-8 of
its `se` for `beta`, 5.5e-9 for `se`, 1.0e-9 for `logl_H1`, 2.2e-8 for `l_remle`, 6.3e-9
for `l_mle`, 1.1e-7 for `p_wald` and 4.4e-7 for `p_score`, each within its bound, and no
`p_lrt` beyond the bound its two likelihoods give
([IMPROVED_MODE.md](IMPROVED_MODE.md#public-data-with-every-digit)). That run is not a
committed script and was not made for the whole genome.

What stands out, and why:

* **`p_lrt`, 518,006 values.** Nearly all are p-values near 1: the statistic is twice the
  difference of two likelihoods that agree in ten or more digits, so its last digits are
  those of the sums, and near 1 the p-value moves with them (at most 9.3e-4, a `p_lrt` of
  0.99999 against 0.99906). For a `p_lrt` up to 0.5 the largest difference with every
  digit was 1.6e-6. No p-value crosses 0.05 or 5e-8.
* **The log and standard output**: no number differs but in the lines of a correction.

**By GEMMA's own route.** Of the 25,740,188 tests of a SNP in the 46 cases of the tests of
one trait, the default mode computed 552,161 (2.1%) by GEMMA's route because the outcome
could hang on the last bits of GEMMA's sums
([IMPROVED_MODE.md](IMPROVED_MODE.md#where-a-test-is-ill-posed)): none of the 353,247 on
the mice, 2.2% of those on the 449 people, and up to a quarter in single cases
(`g22_lmm4_s_n50`, `gb_lmm2_snps22`: traits of which the relationship matrix explains
nothing). The reasons: the sign of the derivative at a point of the grid 230,548, a step
of Newton's method within rounding 170,746, the sign of the derivative at a point of
Brent's search 146,521, a point of Brent's search that rounding can move (item 9, added
after the held-out review) 4,346.

### The corrections on public data

A correction acted when the log of the default mode's run has its line. In the 99 cases:

| Correction | Cases | Count in the logs | Where |
|---|---:|---:|---|
| `failed_fit` | 4 | 506 rows | `g22_lmm1_own` (12 rows), `g6_lmm4_c` (52), `g6_lmm1_n102` (131), and 11 of the 40 jobs of `g22_batch40` (311) |
| `sqrt_negative` | 15 | 42 | 10 cases of the tests of one trait and the two batches of `geuv`: `se(pve)` of the null model, the root of a negative variance, is `nan` (traits of which the matrix explains nothing); `g22_mv1_n123_c`, `gb_mv4_n1to4_snps22` and the run that is refused: standard errors of `Vg` and `Ve` |
| `gsl_handler`, `bed_truncated`, `last_line`, `na_cr`, `lmm_multiple_20000` | 0 | 0 | the inputs of the campaign are well-formed, and no case has a multiple of 20,000 SNPs analysed |
| `output_truncated` | 0 | 0 | added after the first campaign and counted in the lanes run again on 16 December 2026; it acts only where a write to an output file fails |

`failed_fit` is the one that matters to a reader of GEMMA's tables: in those 506 rows GEMMA
writes the `beta` and `se` (or, with `-lmm 4`, the `p_wald`) of the SNP before, beside a
`nan`. Every field the comparison found changed is one of these two kinds, in a run whose
log names the correction.

### Running the campaign

```bash
# PLINK 2 and python3 with numpy are needed; the work directory needs about 25 GB (3 GB of data, the rest the outputs of five lanes)
export W=$HOME/gemma_fast_public                      # any directory outside the repository
bash validation/public/01_download.sh $W              # 30 files, 29.8 GB downloaded, each checked by its SHA-256
bash validation/public/02_prepare.sh $W               # the sets; checks validation/public/prepared.sha256
cargo build --release
GEMMA=/path/to/gemma-0.98.5 python3 validation/public/03_campaign.py --work $W    # GEMMA, -exact and the default mode, one thread each, side by side
python3 validation/public/03_campaign.py --work $W --programs default4,routes     # four threads, alone
python3 validation/public/04_compare.py --work $W --out docs/results/public       # exit status 1 on any difference
python3 validation/public/04_compare.py --work $W --plant gb_lmm1_c_noanno
python3 validation/public/05_tables.py docs/results/public/times.tsv totals       # the tables of BENCHMARKS.md
```

`03_campaign.py` checks the SHA-256 of the binary of GEMMA and does not run a case again
that is in its table of times. On the machine of [BENCHMARKS.md](BENCHMARKS.md) the three
lanes took about two and a half hours on the clock (GEMMA's lane is the longest), the runs
on four threads about 45 minutes. Last run on 15 and 16 December 2026, with the result
above. Two changes to `src/` were made after it (the last before them is the commit
`d8d51f8`): how the program writes to standard error and writes the text of `changes`,
`selftest` and `batch -h` (`src/out.rs` and the lines that call it; "Streams that cannot
be written"), and how an output file is written (`src/outfile.rs` and the writers that
call it: the same bytes through one routine that remembers a failed write, and the
correction `output_truncated`). After both, on 16 December 2026, the lanes of the exact
mode and of the default mode on one thread were run again with the binary of commit
`214c6f5` against GEMMA's stored lane (two runs at once, so their times are not those of
the benchmark and the tables of times were not replaced), and `04_compare.py` gave the
result above: 679 of 679 outputs of the exact mode identical to GEMMA's, no discrete
difference between the modes that a correction does not explain, the same counts of the
corrections (`output_truncated`: 0). After the pin of fast_core was raised to 0.27.0 and the
eigendecomposition moved to `dsyevr_lower_v2` (the same day), the same two lanes were run
once more with that build, with the same result in every count, and the sweep of odd
values below was run again. The lane on four threads and the lane of the routes
were not run again. The bundled key, which compares standard output and standard
error of every run in every byte, passed after it; the machine was restarted during it, and the cases not yet in the tables of times
were run after the restart ([BENCHMARKS.md](BENCHMARKS.md), "What ran at once").

## Simulated cohorts

The public data have at most 1,940 people. For the benchmark's scaling
([BENCHMARKS.md](BENCHMARKS.md#scaling)) eight simulated cohorts were run through the same
campaign and comparison: 500 to 8,000 people at 20,000 SNPs, and 40,000 to 160,000 SNPs at
1,000 people (`validation/synthetic/scaling_cohorts.tsv`: the seeds; `make_bench_data.py` makes
them, and `scaling_cohorts.sha256` holds the hashes of the filesets), with `-gk 1`, `-lmm 4`
with two covariates, `-lmm 4` on two traits for every fifth SNP, and `-lm 4`: 32 cases
(`validation/bench/scaling_cases.tsv`). Simulated data are no public campaign; they are
here because every run that is timed is also compared.

* The exact mode against GEMMA: 32 cases, 160 outputs, **160 identical**.
* The default mode against the exact mode: nothing discrete differs and no correction
  acted. Of 380,000 rows of the tests of one trait 58 differ as printed (55 `p_lrt`, by at
  most 5.9e-7, and three `beta`, by at most 9.6e-10); no row of the two-trait cases and of
  the linear model differs, and none of the 88,250,000 elements of the matrices (run again
  on 16 December 2026, after the default mode's own matrix was removed).
* Threads: each mode on four threads wrote the bytes of its run on one thread, in all 32
  cases (160 outputs each).

```bash
GEMMA=/path/to/gemma-0.98.5 OUT=docs/results/scaling bash validation/bench/scaling.sh $HOME/gemma_fast_scaling gemma,exact,default,default4,exact4
```


## The held-out review

On 15 December 2026 an agent that had not written the port, running on another model than
the one that wrote it, tested it on a set of its own, following the organisation's
[`review-port` skill](https://github.com/fast-genetics/skills/blob/main/plugins/fast-genetics/skills/review-port/SKILL.md).
The review was directed by the session that ported the tool, for the maintainer who
directs the port; the names of the two models and of the harness are for the maintainer to
add here. The reviewer fixed its set, and the hash of its manifest was posted in
[fast-genetics/skills, issue 55](https://github.com/fast-genetics/skills/issues/55), before
it had opened the port's tests, validation, documents (beyond the sections of `AGENTS.md`
on using the tool) or source, and before it ran the tool. The developers did not see the
set before the repairs; the findings were passed on in words.

**The set.** 551 calls (`validation/heldout/2026-12-15/calls.json`; manifest SHA-256
`ac1b99b032e041099fda47fc27108a6327316f56560435b21f9516bfa727dd89`): the help texts (17),
`-gk` (23), `-eigen` (9), `-lmm` with one trait (41) and with several (14), `-lm` (12),
chained runs (7), `batch` (11), hard input (15), input GEMMA stops on (26), 364 option
sets drawn at random from a seed, 5 options documented as not ported, 3 inputs documented
as undefined in GEMMA and 4 calls outside what the documents list. The data: 1000 Genomes
phase 3, chromosome 21 (661, 489 and 2,504 people, up to 60,000 SNPs, as PLINK and as
BIMBAM) with simulated phenotypes, and simulated cohorts of 12 to 500 people from the
reviewer's own seeds. GEMMA ran 546 of the calls, twice, with the same bytes both times
(about 2,700 seconds); the other 5 are the refusals. None of the calls is a run of the
bundled key: the reviewer wrote them on data of its own before it could read the key. What is compared: exit
status, standard output and error, every file, and the log without the lines on the
machine, the date and the timings (the rules are the docstring of `common.py`).

**The two runs.** The tool at commit `5e753ea` for the first, at `a4e9378` for the second.

| Run | Mode | Identical | Differing as documented | Failing |
|---|---|---:|---:|---:|
| first, 15 December | `-exact` | 550 | 0 | 1 |
| first, 15 December | default | 461 | 89 | 1 |
| after the repairs, 16 December | `-exact` | 551 | 0 | 0 |
| after the repairs, 16 December | default | 495 | 56 | 0 |

The first-run result was posted in the issue before anything was repaired. The 56
differences of the default mode in the second run: 12 calls in which a correction acted
and said so (`bed_truncated` 4, `last_line` 2, `na_cr` 2, `lmm_multiple_20000` 2,
`failed_fit` 2), 1 refusal of an analysis mode outside the documents, and 43 tests of one
trait whose last digits differ by `lmm_sums` and `lmm_logdet`. The reviewer ran its 318
calls with tests of one trait again with 17 digits and held them to the bounds of
`tests/modes.rs`: none was exceeded (largest: lambda 7.4e-10, `beta` 3.6e-8 of its `se`,
`se` 1.1e-8, `p_wald` 2.8e-8, `p_score` 1.1e-7, `logl_H1` 1.4e-9, `p_lrt` 1.2e-6 for p up
to 0.5 and 1.4e-4 for a p near 1), and no p-value crossed 0.05 or 5e-8. These bounds are of
the doubles: in a printed table of seven digits a value can move by one unit of its last
digit while its bound holds. Time over the set on four cores: `-exact` 776 and 819
seconds, default 643 and 674.

**What the reviewer could not confirm, and what it did not test.** The refusals of the
multivariate null model rest on a reading of GEMMA's source: the reviewer's one call near
them gives GEMMA's bytes, and it could not show the read of unwritten memory from outside.
Not in its set: `-nri 0`, `-lmin 0` in the multivariate model, `-pace 0` on BIMBAM files
with fewer than 50 SNPs, numbers of threads other than the default, and any platform but
Linux x86-64. The difference in the sign of NaN (below) was confirmed outside the set;
none of the 551 calls reaches it.

**To run it again:** `validation/heldout/2026-12-15/README.md`. The set is spent: it is
part of the public key now, and a later review makes its own.

**What the first run found**, each repaired at its cause:

1. **`-pace 0` made the program panic** (a division by zero in Rust, status 101) in `-lm`,
   `-lmm` and the multivariate model. GEMMA divides by the pace too and dies of SIGFPE
   (status 136, no message, no file), so there is no result to reproduce. Repair: every
   place that counts SNPs asks one function (`io::at_pace`), which refuses a pace of 0 with
   status 2 and a `gemma_fast:` line before any file is written; the two analyses in which
   GEMMA does not divide by it (`-eigen`, and `-lmm` on BIMBAM files with 50 SNPs or more)
   run and give GEMMA's bytes ([GEMMA_NOTES.md](GEMMA_NOTES.md), 2.7). The key holds 8
   refusals, those 2 runs and 6 runs with other paces; refusals are a kind of case of
   their own in the key now (`refused_*`, "The bundled key").
2. **The default mode's relationship matrix changed multivariate results beyond the last
   digits.** The public campaign had seen a `p_wald` move by 2e-3 and had left the
   question whether `kin_sym` was worth it to the maintainers. The review settled it: on
   three traits with `-lmm 2 -n 1 2 3` and the default mode's own matrix, a `p_lrt` of
   6.7e-4 against 1.1e-3, a `beta` of the other sign, and 3 and 12 p-values across 0.05 in
   two runs. `kin_sym` is removed; `-gk` is GEMMA's bytes in both modes. The part of it
   that gives the same bytes (the product by blocks on and above the diagonal) is kept in
   both modes, with a test against the one call
   ([IMPROVED_MODE.md](IMPROVED_MODE.md#the-relationship-matrix-is-not-changed)).
3. **The bounds the documents gave for the default mode were exceeded.** With `-region 1`
   the review saw `p_wald` 1.35e-5 and `beta` 5.4e-5 (of its `se`) from GEMMA's, and a
   `p_lrt` near 1 by 1.4e-4, where the documents said "at most 2e-6" and 1.0e-6: those
   were the largest differences of one campaign, written as if they were bounds, and no
   test held them. The cause was a decision of Brent's method that the rule did not
   guard; it does now ([IMPROVED_MODE.md](IMPROVED_MODE.md#where-a-test-is-ill-posed), item
   9). The bounds in the documents are now the ones `tests/modes.rs` enforces, on the key
   (which has nine more cases with `-region`) and on option sets drawn at random. What
   cannot be excluded is said there: a p-value within about 1e-6 (relative) of a threshold
   can be on its other side.
4. **`lmm_multiple_20000` was described too narrowly**: it also acts when no SNP is left
   to test (0 is a multiple of 20,000). The documents say so now.

**The sweep that followed.** `validation/sweep/odd_values.py` runs GEMMA and gemma_fast
(with `-exact`, on two threads) on odd values of every option that takes a number (0,
negative, a fraction, text, `nan`, `inf`, very large) in every analysis and both formats,
on the sets of the key, and compares exit status, standard output and error and every
file. Last run on 16 December 2026, with
a limit of 120 seconds a run: 2,540 command lines, of which 2,474 ended as GEMMA's in
every byte, 6 in every byte but the sign of a NaN, 54 were refused, 6 ran out of time in
both programs (searches that never end early, as `-emp 0`), and none failed; no run of
gemma_fast ended with a status other than GEMMA's or 2. The 54 refusals: 40 with a pace
that reads as 0 (`-pace 0`, `0.5`, `abc`, `nan`, `inf`: GEMMA dies of SIGFPE, status 136);
10 with `-nri` reading as 0 in the multivariate model and 4 with `-lmin` reading as 0
there, where GEMMA ended with status 0 on numbers it took from memory it had not written
([GEMMA_NOTES.md](GEMMA_NOTES.md), 5.7). The 6 with another sign of NaN are the
multivariate model with `-lmax 99999999999`, `nan` or `inf`, in both formats: every
statistic of such a run is NaN, and gemma_fast prints `nan` in places where GEMMA prints
`-nan`, and in standard output also `-nan` where GEMMA prints `nan`. This is a difference
of the exact mode that is not repaired: NaN wherever GEMMA gives NaN, the sign not always
GEMMA's, no number affected. It has more than one cause (the shared eigenvalue routine
given a matrix of NaN, and the arithmetic of the EM steps on NaNs of both signs), and a
second route to it is outside the sweep: `-eigen` with a matrix file that holds `nan` or
`inf`, run by hand on 16 December 2026 ([GEMMA_NOTES.md](GEMMA_NOTES.md), 5.8).
What the sweep found before the repairs, beside the panic: the null model of the
multivariate fit went on with zeros where GEMMA reads unwritten memory, and `-nri 0`
printed standard errors GEMMA has no defined value for; both are refused now.

## Known and open

What the first release does not have. None of it is hidden by a number above.

* **The names of the models and the harness** that ported and that reviewed, in "The
  held-out review": for the maintainer to add.
* **The benchmark's repeats.** The benchmark ([BENCHMARKS.md](BENCHMARKS.md)) has one run
  of each command, and its charts are drawn from those; GEMMA on several threads was not
  measured.
* **Cohorts of realistic size on public data.** None exist to download; the public data
  have 449 and 1,940 people. Simulated cohorts go to 8,000 people ("Simulated cohorts").
  Nothing was run with tens of thousands of people.
* **Bundled cases for two of the campaign's findings.** The refusal where GEMMA's
  multivariate test reads unwritten memory, and the SNP whose derivative crosses 0 three
  times inside one interval of the grid, are held by the public cases only: no small
  synthetic input that reaches either was found.
* **Speed of the multivariate model on one thread.** It needs 1.09 to 1.21 times GEMMA's CPU
  time on the public data (products of small matrices per SNP).
* **The other platforms.** Not run: `cargo check` for the three targets, nothing more
  ("Platforms"). No binary is released for them.
* **The sign of NaN in the exact mode**, in a run whose results are all NaN: the
  multivariate model with `-lmax` of 1e11 or more, `nan` or `inf`, and `-eigen` with a
  matrix file that holds `nan` or `inf`. NaN wherever GEMMA gives NaN, `nan` against
  `-nan` in places; no number is affected ("The held-out review", the sweep).
* **An output file that cannot be opened** is GEMMA's line on standard output and status 0
  in both modes; the default mode stops only where a file that was opened could not be
  written whole (`output_truncated`). A failure that the system reports only when the file
  is closed is seen by neither mode ([AGENTS.md](../AGENTS.md#things-that-go-wrong)).
* **The images of the release** are built, and `selftest` is run in each, by the release
  workflow; before the first release no image had been built, so its run is the first
  check of the two recipes. The recipe of the original's container
  (`container/original/`) has not been built: the key was made with the executable run
  directly.
* **The public campaign after the last two changes to `src/`**: the lanes of the two modes
  on one thread were run again and compared; the lane on four threads and the lane of the
  routes were not ("Running the campaign").
* **The public campaign in CI.** It needs 30 GB of downloads and hours of GEMMA; it is run
  by hand ("Running the campaign"), not by a workflow.
* **Gaps of the key that are known:** no case with a truncated or malformed fileset, with
  Windows line ends, with a file that lacks its final newline, with exactly 20,000 analysed
  SNPs, with gzip-compressed input, or with a SNP whose fit fails (the tests of the
  corrections make such input themselves, `tests/modes.rs`, but GEMMA's output on it is not
  stored); the text of GSL's error messages is reproduced for the errors the key meets, not
  for all GSL can raise.
