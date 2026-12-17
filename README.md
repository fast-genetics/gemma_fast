<h1 align="center">gemma_fast</h1>

<p align="center"><b>Mixed-model association tests, the relationship matrix and its eigendecomposition.<br>GEMMA 0.98.5's output files, byte for byte with <code>-exact</code> and to the last digits by default, at 4.3× less CPU time.</b></p>

<p align="center">
  <a href="https://github.com/fast-genetics/gemma_fast/releases/latest"><img alt="release" src="https://img.shields.io/github/v/release/fast-genetics/gemma_fast?color=2a78d6"></a>
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-GPL--3.0-2a78d6"></a>
  <a href="#install"><img alt="platform" src="https://img.shields.io/badge/platform-Linux%20x86--64%20tested-59636e"></a>
  <a href="docs/VALIDATION.md"><img alt="validated" src="https://img.shields.io/badge/bundled%20key-126%20matches%20%2B%2011%20refusals-1baf7a"></a>
</p>

| 4.3× | 0 of 679 | 1 file |
|:---:|:---:|:---:|
| less CPU time than GEMMA on one thread, over 96 command lines on public data, one run each (2.5× with `-exact`); the tests of several traits need 1.09 to 1.21 times GEMMA's | outputs of the 0.1.1 public campaign differ from GEMMA 0.98.5 with `-exact`. The bundled key has 126 matches and 11 expected refusals | no dependencies; tested on Linux x86-64 only |

gemma_fast is a rewrite in Rust of the parts of
[GEMMA](https://github.com/genetics-statistics/GEMMA) 0.98.5 that most analyses use: the
relationship matrix (`-gk 1`, `-gk 2`), its eigendecomposition (`-eigen`), the linear mixed
model for one trait and for several traits together (`-lmm 1` to `4`), and the linear model
(`-lm 1` to `4`), from PLINK or BIMBAM files, with GEMMA's own command line. The method is
unchanged: every sum is formed in the order in which GEMMA's binary forms it (OpenBLAS 0.3.9
with its Haswell kernels on one thread, LAPACK, GSL 2.6, glibc 2.31), so in the exact mode
(`-exact`) the files are the same bytes. It holds the exact port, a fast
path beside it (threads over the SNPs, and less work in the tests of one trait), which writes
the same bytes, and a default mode that forms some sums of the tests of one trait in another
order (the last digits can differ; [the default mode](#default-mode)) and corrects eight
errors of GEMMA ([errors that are fixed](#errors-that-are-fixed)). The
exact mode in 0.1.0 was compared with GEMMA on public data (GEMMA's example of 1,940 mice, and 449
people with up to 6.7 million SNPs): every one of the 679 outputs of the 96 command lines
that GEMMA ran and gemma_fast does not refuse is GEMMA's bytes ([docs/VALIDATION.md](docs/VALIDATION.md#the-public-campaign)),
and the same runs are the benchmark ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)). An
[independent review of 0.1.0](docs/VALIDATION.md#independent-review-of-010) found that a
batch could report success while leaving the results of a previous trait in place.
See the [0.1.1 release notes](docs/releases/v0.1.1.md) for when to rerun an analysis.
What is known and open: the benchmark is one run of each command, no test was run on
another platform than Linux x86-64, and the tests of several traits are not faster than
GEMMA on one thread ([docs/VALIDATION.md](docs/VALIDATION.md#known-and-open)). For a single
small run GEMMA itself is fine.

It covers these parts, not all of GEMMA:
[what is here and what is not](AGENTS.md#what-of-the-original-is-here-and-what-is-not).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/cpu-public-dark.svg">
  <img alt="CPU seconds on one thread on public data, GEMMA against gemma_fast with -exact and in its default mode: the whole campaign of 96 cases 8,239, 3,336 and 1,916; the tests of one trait on 449 people 2,497, 969 and 491; 40 and 20 traits in a batch 4,509, 1,339 and 472; the tests of several traits on 449 people 375, 403 and 408; the relationship matrix 184, 146 and 141; the linear model 109, 78 and 77; the tests of one trait on 1,940 mice 221, 135 and 83; of several traits on the mice 108, 133 and 130" src="docs/img/cpu-public-light.svg" width="760">
</picture>

<sub>Each group of three bars is a set of command lines of the public campaign, with the
number of cases in brackets: the CPU seconds (user plus system, summed over the cases) of
GEMMA 0.98.5 on one thread (grey), of gemma_fast with `-exact` on one thread (light blue),
and of gemma_fast in its default mode on one thread (blue, its label in bold). Within a
group the bars are drawn as a share of GEMMA's, so a bar longer than GEMMA's is a group in
which gemma_fast needs more; the labels give the seconds and how many times less or more
than GEMMA's they are. Each command was run once, on one machine with four cores. The same
numbers are in the table below; every group is in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#by-analysis). Drawn by
`validation/bench/plot_bench.py` from `docs/results/public/times.tsv`.</sub>

The benchmark ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)) is the public
campaign, on one machine with four cores, one run of each command, against GEMMA on one
thread, which is the GEMMA whose bytes these are. CPU seconds on one thread, and seconds on
the clock on four:

| | Cases | GEMMA | `-exact` | default | default, four threads, on the clock |
|---|---:|---:|---:|---:|---:|
| The whole campaign | 96 | 8,239 | 3,336 | 1,916 | 1,157 (GEMMA: 8,366) |
| 449 people, `-lmm` with one trait | 18 | 2,497 | 969 | 491 | 327 |
| 449 people, 40 and 20 traits in a `batch` | 2 | 4,509 | 1,339 | 472 | 320 |
| 449 people, `-lmm` with several traits | 5 | 375 | 403 | 408 | 155 |
| 449 people, `-gk` | 8 | 184 | 146 | 141 | 90 |
| 449 people, `-lm` | 8 | 109 | 78 | 77 | 61 |
| 1,940 mice, `-lmm` with one trait | 23 | 221 | 135 | 83 | 65 |
| 1,940 mice, `-lmm` with several traits | 7 | 108 | 133 | 130 | 47 |

Where GEMMA is as good or better: the tests of several traits on one thread (GEMMA needs
0.82 and 0.92 of gemma_fast's CPU time), the peak memory of `-gk` and `-lm` on a whole
genome (1.5 against 2.0 GB, 3.1 against 3.5 GB), and what is listed in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#where-gemma-is-as-good-or-better). GEMMA with
several threads was not measured.

## Install

```bash
curl -L -o gemma_fast https://github.com/fast-genetics/gemma_fast/releases/latest/download/gemma_fast-x86_64-linux
chmod +x gemma_fast && ./gemma_fast selftest
```

One file, nothing else to install: Linux on Intel or AMD, glibc 2.17 or newer, the reference
platform, where the files are identical to GEMMA 0.98.5's with `-exact`. On other systems
build it from source, which needs a Rust toolchain (1.89 or newer) and a few minutes:

```bash
git clone https://github.com/fast-genetics/gemma_fast && cd gemma_fast
cargo build --release && target/release/gemma_fast selftest
```

`selftest` runs nine cases of the bundled key with the program itself and compares every
byte with what GEMMA 0.98.5 wrote; it prints one line and exits 0, or prints
`selftest FAILED:` with the first line that differs and exits 1.

| System | Results |
|---|---|
| Linux, x86-64 | the reference platform for all 614 compared outputs and 11 expected refusals |
| Linux, arm64 | not run; the code compiles for it (`cargo check`) |
| macOS on Apple silicon | not run; the code compiles for it (`cargo check`) |
| Windows, x86-64 | not run; the code compiles for it (`cargo check`) |

The program has no code that only one architecture can run (the AVX2 sums of the default
mode have a portable form beside them that gives the same bits), and takes every other sum
and every maths function from [fast_core](https://github.com/fast-genetics/fast_core), which
is tested on all four platforms. That the other three give the same bytes is expected, not measured:
run `selftest` there. Containers: `docker run ghcr.io/fast-genetics/gemma_fast:latest` (or
`apptainer pull docker://ghcr.io/fast-genetics/gemma_fast:latest`), or the Apptainer image
of the release, `gemma_fast-X.Y.Z-x86_64.sif`; both are built from source by the release
workflow, which runs `selftest` in each.

## Quick start

```bash
gemma_fast -bfile mydata -gk 1 -o mydata                               # output/mydata.cXX.txt
gemma_fast -bfile mydata -k output/mydata.cXX.txt -lmm 4 -o mydata     # output/mydata.assoc.txt
gemma_fast -bfile mydata -k output/mydata.cXX.txt -lmm 4 -n 1 2 -o mv  # two traits together
```

It uses all cores; `GEMMA_FAST_THREADS=4` sets the number, and the output does not depend on
it. `GEMMA_FAST_PLAIN=1` runs the plain port, one step of GEMMA after the other.

The command line is GEMMA's: put `gemma_fast` where `gemma` stood. In: a PLINK fileset
(`-bfile`) or BIMBAM files (`-g`, `-p`, `-a`), and for the mixed model a relationship matrix
(`-k`) or its eigendecomposition (`-d`, `-u`). Out: GEMMA's files under `output/` (or
`-outdir`), with GEMMA's names. A runnable example on synthetic data, compared with GEMMA's
stored output: `./examples/run.sh`.

There are two modes. The default one reaches GEMMA's answer by faster routes: GEMMA's method,
with some sums formed in another order, so that the last digits of some numbers of
`.assoc.txt` can differ from GEMMA's (in the bundled key by at most 1e-5 relative in lambda,
far less in the statistics; see [the default mode](#default-mode)). It also corrects eight errors of
GEMMA, each under a name of its own; when one of them changed the result of a run, the log
and a line on standard error that starts with `gemma_fast: <name>:` say so
([Errors of GEMMA that are fixed here](#errors-that-are-fixed)). `-exact` on the command line, or `GEMMA_FAST_EXACT=1`, gives
GEMMA's result byte for byte, with its errors and oddities
([docs/GEMMA_NOTES.md](docs/GEMMA_NOTES.md)).

For many traits of one data set, `gemma_fast batch` runs the tests of one trait for each
phenotype column and writes each column's files as its own run writes them in the same mode;
the genotypes are read and rotated once for all columns with the same people:

```bash
gemma_fast batch -bfile mydata -k output/mydata.cXX.txt -lmm 4 --traits 1-200 -o run1
# output/run1_1.assoc.txt, output/run1_1.log.txt, ..., and output/run1.jobs.tsv, a row per trait
```

A trait on which GEMMA would stop is marked in `run1.jobs.tsv` with GEMMA's exit status and
message, and the others go on. Always check the job table before using a result.
Both modes report failed creation or replacement of a job's files as an error.
If you use `-exact`, check available space too. Like GEMMA, it can leave a partial
file if a write fails after the file was opened. See
[AGENTS.md](AGENTS.md#batch-many-traits).

For BIMBAM, `-g` and `-p` accept gzip. Use plain text for the annotation file
(`-a`). Use UTF-8 for identifiers and alleles. Both modes stop on invalid
name bytes or a gzip decompression error. Convert legacy encodings consistently
across files, and get a fresh copy of any damaged file.

## Is it really the same?

| What was compared with GEMMA 0.98.5 (the static binary of its release) | How much | Different |
|---|---:|---:|
| Bundled key, exact mode: exit status, standard output, standard error and every output file, on five synthetic sets (12 to 600 people, 40 to 21,000 SNPs) | 137 runs: 126 compared in 614 outputs, 11 on which GEMMA dies or has no defined result and which must be refused | **0** |
| Default vs exact at 17 digits | 137 bundled runs and 360 random option sets | Within the [tested bounds](#default-mode). Three bundled runs changed through `sqrt_negative`. The [three earlier simulated cohorts](docs/IMPROVED_MODE.md#simulated-cohorts) predate the final search rule. |
| Public data, [exact mode in 0.1.1](docs/VALIDATION.md#public-campaign-on-011), 99 command lines on 1,940 mice and on 449 people ([docs/VALIDATION.md](docs/VALIDATION.md#the-public-campaign)) | 679 outputs of the 96 cases that GEMMA ran and gemma_fast does not refuse | **0** |
| Public data with more than 1,940 people | not done: none was found to download | |
| [First held-out review](docs/VALIDATION.md#the-held-out-review) | 543 calls with GEMMA references and 8 refusal checks | One failure per mode on the first run. All 551 checks passed after repairs, including refusals. |
| [Independent review of 0.1.0](docs/VALIDATION.md#independent-review-of-010) | 1,202 single calls and 7 batches | 10 exact differences in single calls, including 8 documented refusals. A separate row count exposed incorrect batch metadata. |

The comparison is on Linux x86-64, with GEMMA held to one thread and to OpenBLAS's Haswell
kernels (`OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell`): GEMMA's own numbers move with
the kernels OpenBLAS picks for the processor and with its threads, so "the same as GEMMA"
means the same as this binary run this way. Of the log, the lines on the build, the machine,
the date and the time taken are left out. During development about 150 further command
lines were run through both programs on synthetic data; they are not stored in the
repository and cannot be repeated from it. Everything is in
[docs/VALIDATION.md](docs/VALIDATION.md), with what is missing.

<a name="errors-that-are-fixed"></a>
<details>
<summary><b>Errors of GEMMA that are fixed here</b></summary>

The default mode corrects eight errors of GEMMA 0.98.5. Each has a name, is listed by
`gemma_fast changes` as a correction, and can be switched off alone
(`GEMMA_FAST_OFF=name[,name]`); `-exact` switches all of them off. When a correction changed
what a completed single run wrote, the log has a line `## gemma_fast <name> = ...` and standard error a line
`gemma_fast: <name>: ...`, with a count where there is one. A stopped single run names prior
corrections on standard error even when there is no log. In a batch, read the log for
each successful job and the table for failures. "How often" below is the bundled key (137 runs on
synthetic data); on the 99 command lines of the public campaign `failed_fit` acted in 4
(506 rows), `sqrt_negative` in 15 and five others in none (`output_truncated` was added
after that run; it acts only where a write fails)
([docs/VALIDATION.md](docs/VALIDATION.md#the-corrections-on-public-data)). The
long form of each, with the place in GEMMA's source, is in
[docs/GEMMA_NOTES.md](docs/GEMMA_NOTES.md).

**`failed_fit`: a SNP whose search for lambda failed.** With PLINK files GEMMA keeps `beta`,
`se` and `p_wald` in variables that outlive a SNP and skips the Wald test when the
likelihood of a SNP is not a number: with `-lmm 1` the row then holds the `beta` and `se` of
the SNP before it, with `-lmm 4` its `p_wald`. gemma_fast writes `nan` for what the SNP did
not compute. In the key: 0 of 137 runs (it needs a fit that fails, which was met with two
people and the filters off).

**`sqrt_negative`: the root of a negative variance.** GEMMA's `safe_sqrt` has a bracket in
the wrong place and returns the root of the absolute value for every negative number, so a
standard error whose variance came out negative is printed as an ordinary number.
gemma_fast returns `nan` for a variance of -0.001 or less, as the function's own last
branch says. This can also change a multivariate `-crt` Wald p-value to `nan`,
including a value below 5×10⁻⁸ in GEMMA. Treat that test as unavailable. In the key: 3 of 137 runs (`lmm4_tiny_n2`, 2 people, and `lmm4_flat_n3` with and without `-region 1`: `se(pve)` of the null model is
`nan` where GEMMA prints 0.442274).

**`gsl_handler`: errors of GSL ignored after a search ran out of steps.** When Brent's
search for lambda has not converged after 100 steps, GEMMA leaves its loop without switching
GSL's error handler back on, and for the rest of the run an error of GSL no longer stops the
program. gemma_fast stops at such an error, as GEMMA does before that point, and says that
GEMMA would have gone on. In the key: 0 of 137 runs. No input is known on which Brent's
search runs out of steps; the test reaches the place with a switch that shortens the search.

**`bed_truncated`: a `.bed` file of the wrong size.** GEMMA never tests its reads of a `.bed`
file and does not compare the three bytes at its start: a file that was cut short gives
results for every SNP, those behind the cut decoded from the last byte read, with status 0.
gemma_fast stops with status 2 and a message that names the size expected and the size
found, also for a file that is longer than expected or does not start with `6c 1b 01` (PLINK
refuses these too). In the key: 0 of 137 runs.

**`last_line`: a genotype file without a final newline.** The pass of GEMMA that filters and
counts the SNPs of a BIMBAM genotype file drops a last line that does not end in a newline,
and the SNP is lost without a word. gemma_fast reads it. The other readers of GEMMA
(phenotypes, covariates, annotation, PLINK's text files) read such a line. In the key: 0 of
137 runs.

**`na_cr`: Windows line ends.** Some readers of GEMMA keep the carriage return of a line as
part of its last field. In a BIMBAM genotype file a missing genotype `NA` of the last person
is then not missing but the genotype 0, in the SNP filter and in the linear model; in a
`.bim` file the second allele, and in a `-snps` file every name, ends in a carriage return,
so that no SNP of a `-snps` list is found. gemma_fast reads these lines without the carriage
return and counts them. In the key: 0 of 137 runs.

**`lmm_multiple_20000`: an empty last block.** The mixed model for one trait on BIMBAM files
works in blocks of 20,000 SNPs and ends with a product over the rest; when the number of
analysed SNPs is a multiple of 20,000, or 0 (no SNP is left to test after the filters or
of a `-snps` list), the rest is empty, GEMMA's own check of that
product fails, and the run stops with status 130 and no table of results. gemma_fast skips
the empty block and writes the table (with no SNP: its header, as GEMMA does with PLINK
files). In the key: 0 of 137 runs (the key has no such run, because GEMMA writes nothing
there).

**`output_truncated`: an output file that could not be written whole.** GEMMA tests an
output file when it opens it and never after. On a full disk, over a quota or at a limit on
the size of a file, the matrix, the eigenvectors, the table of results or the log is cut
where the first write failed, nothing is printed, and the run ends with status 0. gemma_fast
removes the part that was written and stops with status 2 and the name of the file; in a
batch the job is an error. In the key: 0 of 137 runs (no run of the key has a full disk; the
test makes one with a limit on the size of a file and with `/dev/full`).

Not corrected, and the same in both modes: with PLINK files `-loco` leaves no chromosome
out, neither in the relationship matrix nor in the tests. Correcting it would change which
SNPs an analysis uses, which is more than a slip to repair; it is a decision of the
maintainers.

`-exact` turns all of this off, and with it the two speed-ups of the default mode that
leave GEMMA's order of operations ([the next section](#default-mode)).

</details>

<a name="default-mode"></a>
<details>
<summary><b>The default mode: faster routes to GEMMA's answer</b></summary>

Each change is named; `gemma_fast changes` lists them, `GEMMA_FAST_OFF=name[,name]` turns
some off, and `-exact` (or `GEMMA_FAST_EXACT=1`) turns them all off. The two below are
speed-ups; the corrections are in the section above. The log of a run in the default mode
names the mode in one line.

| Change | Where | What GEMMA does | What the default mode does | Difference from GEMMA |
|---|---|---|---|---|
| `lmm_sums` | `-lmm` with one trait | forms every sum over people of the search for lambda with its own dot product over a table stored by rows, again at every evaluation | all sums of a lambda in one pass over columns stored person after person, in four lanes; the sums at the grid's lambdas without the SNP once per block. A SNP whose test is ill-posed (a pivot below 1e-8 of its sum of squares, a value that is not finite, a decision of the search within rounding, an error of GSL) is computed by GEMMA's own route instead | last digits. Bounds that the tests enforce, relative: lambda 1e-7, `beta` 1e-6 of its `se`, `se`, `p_wald` and `p_score` 1e-6, `logl_H1` 1e-8, `p_lrt` what the difference of the likelihoods allows (a `p_lrt` near 1 moved by up to 2.2e-5 in 1,800 random command lines). No exit status, warning, row or `nan`; no p-value crossed 5e-8 or 0.05 in anything run, but one within about 1e-6 (relative) of a threshold can |
| `lmm_logdet` | with `lmm_sums` | n logarithms per likelihood | the logarithm of a product kept in range | the last digits of the log-likelihood |

The relationship matrix (`-gk`) is GEMMA's bytes in both modes. Until the held-out review
the default mode had a third speed-up there (`kin_sym`), which changed the tenth digit of a
few elements; the multivariate model amplifies such a matrix (three traits, `-lmm 2`: a
`p_lrt` of 6.7e-4 against 1.1e-3, a `beta` of the other sign, p-values across 0.05), so it
was removed. What is left of it gives the same bytes and is in both modes.

What was measured, the bounds and the reasons, and the rule by which a SNP goes GEMMA's own
route: [docs/IMPROVED_MODE.md](docs/IMPROVED_MODE.md).

</details>

<details>
<summary><b>Commands and options</b></summary>

| GEMMA | Here |
|---|---|
| `-gk 1`, `-gk 2` (centred and standardised relationship matrix) | yes |
| `-eigen` | yes |
| `-lmm 1`, `2`, `3`, `4` (Wald, likelihood ratio, score, all), one trait | yes |
| `-lmm 1` to `4` with `-n` naming several traits (the multivariate model) | yes |
| `-lm 1`, `2`, `3`, `4` | yes |
| Input: `-bfile`, `-g`, `-p`, `-a`, `-k`, `-d`, `-u`, `-c`, `-n`, `-snps`, `-km` | yes |
| Filters and settings: `-miss`, `-maf`, `-hwe`, `-r2`, `-notsnp`, `-loco`, `-lmin`, `-lmax`, `-region`, `-pace`, `-emi`, `-nri`, `-emp`, `-nrp`, `-crt`, `-outdir`, `-o`, `-silence` | yes |
| `-h`, `-h N`, `-license` | yes |
| `-bslmm`, `-predict`, `-vc`, `-ci`, `-gxe`, `-gene`, `-calccor`, `-mbfile`, `-mg`, `-mk` and every other option of GEMMA's analyses that are not listed above | refused with a `gemma_fast:` message and status 2 |
| `-debug`, `-check`, `-strict`, `-legacy`, `-noconstrain`, `-debug-data`, `-issue` | refused the same way |

The full list, the exit statuses and the things that go wrong: [AGENTS.md](AGENTS.md).

</details>

<details>
<summary><b>How it was validated</b></summary>

The bundled key is 137 command lines on five synthetic sets, run by the pinned binary of
GEMMA 0.98.5 and stored with its exit status, standard output, standard error and every file
it wrote. `cargo test --release` runs them with gemma_fast three times (the plain path, one
thread, four threads) and compares every byte (about eight minutes; the largest files by
size and SHA-256). Twelve of the cases are command lines on
which GEMMA stops, with status 1 or, where a check of GEMMA kills the program, 130. Eleven
more (`refused_*`) are command lines on which GEMMA dies of a division by zero (`-pace 0`)
or computes from memory it has not written: of those only GEMMA's exit status is kept, and
gemma_fast must end with status 2, a line that starts with `gemma_fast:`, and no file.

The public campaign for 0.1.0 used 99 command lines on public data, 54 on GEMMA's example of 1,940
mice and 12,226 SNPs, 45 on 449 people of GEUVADIS with genotypes of the 1000 Genomes 30x
panel (up to 6,671,528 SNPs, 102 expression traits). GEMMA ran 98 of them (one is over an
hour); two of those are refused by gemma_fast because GEMMA has no defined result on
them, and of the other 96 all 679 outputs are GEMMA's bytes with `-exact`. The 0.1.0 comparison
reported no discrete differences outside named corrections. It counted 634 identical
outputs on four threads and one thread. The review below explains a limitation in how
that comparison assigned corrections to batch jobs. The
campaign found four things, all repaired, among them an input on which GEMMA reads memory
it has not written ([docs/VALIDATION.md](docs/VALIDATION.md#what-the-campaign-found)).

The [first held-out review](docs/VALIDATION.md#the-held-out-review) found one
failure per mode in 551 checks. All passed after the repairs, including refusal checks.
The [independent review of 0.1.0](docs/VALIDATION.md#independent-review-of-010)
found 10 exact differences in 1,202 single calls and verified the batch, input
and validation errors addressed in 0.1.1.

A sweep of odd option values after the first review (2,540 command lines against GEMMA) left one difference of the exact mode that
is not repaired: in a run whose results are all NaN (the multivariate model with `-lmax` of
1e11 or more, `nan` or `inf`; also `-eigen` with a matrix file that holds `nan` or `inf`,
which the sweep does not hold) the exact mode gives NaN wherever GEMMA gives NaN and can
differ in its sign (`nan` against `-nan`). No number is affected
([docs/GEMMA_NOTES.md](docs/GEMMA_NOTES.md), 5.8).

</details>

<details>
<summary><b>Time and memory as the problem grows</b></summary>

On the public data the cost of every analysis grows in proportion to the SNPs, in both
programs: from 183,388 SNPs to 6.7 million at 449 people, GEMMA's `-lmm 1` needs 112 and
104 CPU seconds per million SNPs and gemma_fast's 31 and 28. The public data have 449 and
1,940 people; more people were simulated ([docs/BENCHMARKS.md](docs/BENCHMARKS.md#scaling);
the numbers of this paragraph from here on are from simulated data, one run each). With
20,000 simulated SNPs the tests of one trait need 7.0 times less CPU time than GEMMA at 500
people, 6.7 times at 1,000, 5.4 times at 2,000, 4.1 times at 4,000 and 1.9 times at 8,000
(`-exact`: 2.1 to 1.3 times): the gain is in the per-SNP optimisation, and the
eigendecomposition of the relationship matrix, which both programs do alike, takes a
growing share. The relationship matrix costs about GEMMA's CPU time (0.85 to 1.2 times
GEMMA's, the most at 4,000 and 8,000 people), and two traits together 1.1 to 1.3 times
GEMMA's at every size. Peak
memory of the tests of one trait is 0.17 to 0.42 of GEMMA's (the genotypes are rotated in
pieces of at most 2,048 SNPs, not in blocks of 20,000): 1.4 against 3.4 GB at 8,000 people.
Nothing was run with more than 8,000 people. What GEMMA itself costs, and where a gain
could come from, was measured before the port began (fast-genetics/skills, issue 55).

The gain is worth having for the tests of one trait and for many traits in a batch; for the
relationship matrix, `-eigen` and the linear model it is small, and for the tests of several
traits on one thread GEMMA is the cheaper. The hard cases by name (a whole genome of 6.7
million SNPs, chromosome 6 with the MHC, 40 traits in one batch) are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#the-hard-cases-by-name).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/scaling-cpu-dark.svg">
  <img alt="Simulated cohorts: CPU seconds on one thread of GEMMA, gemma_fast -exact and gemma_fast in its default mode, against 500 to 8,000 simulated people at 20,000 SNPs and against 20,000 to 160,000 simulated SNPs at 1,000 people, for the tests of one trait, the relationship matrix, the tests of two traits and the linear model" src="docs/img/scaling-cpu-light.svg" width="760">
</picture>

<sub>Simulated data. CPU seconds (user plus system) on one thread, both axes on a log
scale; each point is one command, run once, and an open circle is a simulated cohort (all
are). Left column: 500 to 8,000 simulated people with 20,000 SNPs; right column: 20,000 to
160,000 simulated SNPs with 1,000 people; one row per analysis. Grey GEMMA 0.98.5, light
blue gemma_fast with `-exact`, blue gemma_fast in its default mode; the last value of each
line is written beside it. The cohorts are made by `validation/synthetic/make_bench_data.py`
from the seeds of `validation/synthetic/scaling_cohorts.tsv` (`validation/bench/scaling.sh`
runs them); the chart by `validation/bench/plot_bench.py` from
`docs/results/scaling/times.tsv`.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/scaling-memory-dark.svg">
  <img alt="Simulated cohorts: peak memory on one thread of GEMMA and of gemma_fast in its default mode, against simulated people and simulated SNPs, for the same four analyses; at 8,000 simulated people the tests of one trait need 3,408 MB in GEMMA and 1,442 MB in gemma_fast" src="docs/img/scaling-memory-light.svg" width="760">
</picture>

<sub>Simulated data, the same runs: peak resident memory in MB on one thread, both axes on
a log scale, each command run once. Grey GEMMA 0.98.5, blue gemma_fast in its default
mode. Seconds on the clock with four threads are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#scaling).</sub>

</details>

<details>
<summary><b>How it is fast without changing the result</b></summary>

Beside the plain port, which follows GEMMA step by step and stays as
the reference (`GEMMA_FAST_PLAIN=1` runs it), there is a fast path, and the tests hold the
two to the same bytes: the whole key on the plain path, on one thread and on four, and a
random cohort at every run of the tests.

- **Threads over the SNPs** (`GEMMA_FAST_THREADS`, default all cores) in the tests of one
  trait, of several traits and of the linear model. GEMMA's result for a SNP can depend on
  the SNP before it (a fit that fails leaves the earlier values in the table; an error of a
  library switches its own reporting off for the rest of the run), so a SNP is computed out
  of turn only as a guess: if it meets any such place, it is computed again in its turn.
- **Threads in the large matrix products**, cut into blocks of columns in the one way that
  gives the bits of the whole product.
- **Less work per SNP** in the tests of one trait: what depends on the trial value of the
  variance ratio and not on the SNP is computed once for a block of SNPs, and what GEMMA
  computes twice for one SNP, once. No operation on numbers is altered.
- **The matrix kernels of fast_core** (0.26.0) compute many elements of a
  product at once, as GEMMA's library does, with the bits of the one-at-a-time form.

What is not done: the tests of several traits spend their time in products of small
matrices per SNP, which the kernels do little for; on one thread they need 1.09 to 1.21
times GEMMA's CPU time on the public data.

</details>

<details>
<summary><b>Limitations</b></summary>

- The benchmark is one run of each command on one machine.
- Tested on Linux x86-64 only; a binary is released for that platform alone, and the others
  build from source.
- The tests of several traits need 1.09 to 1.21 times GEMMA's CPU time on one thread
  (public data); they finish sooner than GEMMA only with threads.
- `-gk` and `-lm` on a whole genome need more memory than GEMMA (2.0 against 1.5 GB, 3.5
  against 3.1 GB for 6.7 million SNPs and 449 people).
- Rests on fast_core 0.27.0 (`Cargo.toml` has the pin).
- GEMMA uses several threads in its matrix products; gemma_fast gives the bytes of GEMMA on
  one thread, whatever its own number of threads, which GEMMA on several threads does not
  always give.
- Out of scope so far: BSLMM, variance components, prediction, gene-environment tests, the
  expression input of `-gene`, several filesets in one run, the debug options.
- A panel of n people needs GEMMA's memory: the matrix of eigenvectors is 8 bytes per pair of
  people, and blocks of 20,000 SNPs are held as doubles.

</details>

## Upstream and licence

| | |
|---|---|
| Original | [GEMMA](https://github.com/genetics-statistics/GEMMA) 0.98.5 (25 August 2021), by Xiang Zhou and Matthew Stephens, maintained by Pjotr Prins and others (the source names Xiang Zhou, Peter Carbonetto and Pjotr Prins) |
| Licence of the original | GPL-3.0-or-later |
| What was ported | `gemma.cpp` (the command line, the run, the log), `param.cpp`, `gemma_io.cpp` (the readers, the relationship matrix), `lmm.cpp`, `mvlmm.cpp`, `lm.cpp`, `lapack.cpp`, `mathfunc.cpp`, `debug.cpp`, each operation for operation from the source of the tag `v0.98.5` |
| Other code followed | GSL 2.6 (GPL-3.0-or-later), OpenBLAS 0.3.9 and the LAPACK 3.9.0 it bundles (BSD-3-Clause), the GNU C Library 2.31 (LGPL-2.1-or-later), through fast_core; libstdc++'s number formatting as a rule (notices in [THIRD_PARTY.md](THIRD_PARTY.md)) |
| Licence of gemma_fast | GPL-3.0-or-later |

## More

- [AGENTS.md](AGENTS.md): every command and option, compact, for people, scripts and AI agents, and how to work on this repository
- [docs/VALIDATION.md](docs/VALIDATION.md): what was tested, how to repeat it, and what is not done
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): what was timed, on what machine, and where GEMMA is as good or better
- [docs/IMPROVED_MODE.md](docs/IMPROVED_MODE.md): what the default mode changes, by how much, and how that is held
- [docs/GEMMA_NOTES.md](docs/GEMMA_NOTES.md): what a result of GEMMA rests on, and the errors and oddities that are reproduced
- [CONTRIBUTING.md](CONTRIBUTING.md): how to report a result that differs from the original, and how to contribute

Written by Claude (Anthropic's AI model) under the direction of camwolford.

## How to cite

GEMMA is the work of Xiang Zhou, Matthew Stephens and their co-authors. Please cite their
papers, as GEMMA's own README asks:

* For the linear mixed model of one trait (`-lmm` with one phenotype), and for the software:
  Zhou X, Stephens M (2012). [Genome-wide efficient mixed-model analysis for association
  studies](https://doi.org/10.1038/ng.2310). *Nature Genetics* 44:821-824.
* For the multivariate linear mixed model (`-lmm` with several phenotypes):
  Zhou X, Stephens M (2014). [Efficient multivariate linear mixed model algorithms for
  genome-wide association studies](https://doi.org/10.1038/nmeth.2848). *Nature Methods*
  11:407-409.

* The relationship matrix (`-gk`), its eigendecomposition (`-eigen`) and the linear model
  (`-lm`) are parts of the same software: GEMMA's README asks for the first paper for any
  published work with GEMMA.

A sentence to copy if you have used gemma_fast; put the version you ran (`gemma_fast
selftest` prints it) where 0.1.1 stands, name the test you ran, and add the second paper
for several traits together.

**With `-exact`:**

> Association tests were performed with the linear mixed model of GEMMA ([Zhou and Stephens, 2012](https://doi.org/10.1038/ng.2310)) using gemma_fast v0.1.1, a reimplementation of GEMMA 0.98.5 that, run with `-exact` as here, reproduces its output files exactly.

**Without `-exact` (the default mode):**

> Association tests were performed with the linear mixed model of GEMMA ([Zhou and Stephens, 2012](https://doi.org/10.1038/ng.2310)) using gemma_fast v0.1.1, a reimplementation of GEMMA 0.98.5 that, in the default mode used here, gives the results of GEMMA apart from the last digits of the statistics of the tests of one trait, which it computes with sums in another order, and eight [documented corrections](#errors-that-are-fixed) to failed fits, negative square roots, GSL error handling, input parsing, empty final blocks and incomplete output writes.
