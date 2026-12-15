<h1 align="center">gemma_fast</h1>

<p align="center"><b>Mixed-model association tests, the relationship matrix and its eigendecomposition.<br>GEMMA 0.98.5's output files, byte for byte with <code>-exact</code>, to the last digits by default. Not released. In a timing on simulated data, faster than GEMMA except for the tests of several traits on one thread.</b></p>

<p align="center">
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-GPL--3.0-2a78d6"></a>
  <a href="#install"><img alt="platform" src="https://img.shields.io/badge/platform-Linux%20x86--64%20tested-59636e"></a>
  <a href="docs/VALIDATION.md"><img alt="validated" src="https://img.shields.io/badge/bundled%20key-107%20runs%20identical-1baf7a"></a>
</p>

| 1.8 to 18 times faster | 0 of 107 | 1 file |
|:---:|:---:|:---:|
| on the clock, four threads against GEMMA's one, in one timing on simulated data (one run each); on one thread the tests of two traits need 1.04 to 1.27 times GEMMA's CPU time | bundled runs differ from GEMMA 0.98.5 with `-exact` | no dependencies; tested on Linux x86-64 only |

**State: version 0.0.0, nothing released.** gemma_fast is a rewrite in Rust of the parts of
[GEMMA](https://github.com/genetics-statistics/GEMMA) 0.98.5 that most analyses use: the
relationship matrix (`-gk 1`, `-gk 2`), its eigendecomposition (`-eigen`), the linear mixed
model for one trait and for several traits together (`-lmm 1` to `4`), and the linear model
(`-lm 1` to `4`), from PLINK or BIMBAM files, with GEMMA's own command line. The method is
unchanged: every sum is formed in the order in which GEMMA's binary forms it (OpenBLAS 0.3.9
with its Haswell kernels on one thread, LAPACK, GSL 2.6, glibc 2.31), so in the exact mode
(`-exact`) the files are the same bytes. What exists so far is the exact port, a first fast
path beside it (threads over the SNPs, and less work in the tests of one trait), which writes
the same bytes, and a default mode that forms some sums of the tests of one trait in another
order (the last digits can differ; [the default mode](#default-mode)) and corrects seven
errors of GEMMA ([errors that are fixed](#errors-that-are-fixed)). The
other steps that make a port worth using are not done: no validation on public data, no
review by an independent agent, no benchmark. **Until they are, use GEMMA itself for results
you will publish.**

It covers these parts, not all of GEMMA:
[what is here and what is not](AGENTS.md#what-of-the-original-is-here-and-what-is-not).

No chart: there is no benchmark to draw. There is a measurement, on simulated data on one
machine with four cores, one run each ([docs/BENCHMARKS.md](docs/BENCHMARKS.md), the third
measurement), against GEMMA on one thread, which is the GEMMA whose bytes these are. Seconds
on the clock, for 200,000 SNPs and 500 people:

| | GEMMA, one thread | gemma_fast, one thread | gemma_fast, four threads | four threads, `-exact` |
|---|---:|---:|---:|---:|
| `-lmm 4`, one trait | 134 s | 17 s | 7.3 s (19 CPU s) | 20 s (68 CPU s) |
| `-lmm 4`, two traits, 40,000 of the SNPs | 42 s | 43 s | 13 s (47 CPU s) | 12 s (46 CPU s) |
| `-gk 1` | 4.7 s | 3.9 s | 2.5 s (3.9 CPU s) | 2.7 s (4.6 CPU s) |
| `-lm 4` | 4.3 s | 2.2 s | 1.5 s (2.2 CPU s) | 1.4 s (2.2 CPU s) |

The one-thread and four-thread columns are the default mode. With 2,000 people and 50,000
SNPs: one trait 11.6 s on four threads against GEMMA's 153 s (25 s with `-exact`), two
traits 14.8 s against 36 s, the relationship matrix 5.8 s against 12.6 s, the linear model
1.1 s against 2.5 s. Where it is not faster: the tests of two traits on one thread need 1.04
and 1.27 times GEMMA's CPU time. These numbers rest on the matrix kernels of fast_core 0.24.0,
which is not released yet (`Cargo.toml` pins its pull request).

## Install

No binary and no container image is released. Build from source, which needs a Rust
toolchain (1.89 or newer):

```bash
git clone https://github.com/fast-genetics/gemma_fast && cd gemma_fast
cargo build --release && target/release/gemma_fast selftest
```

`selftest` runs nine cases of the bundled key with the program itself and compares every
byte with what GEMMA 0.98.5 wrote; it prints one line and exits 0, or prints
`selftest FAILED:` with the first line that differs and exits 1.

| System | Results |
|---|---|
| Linux, x86-64 | the reference platform: identical to GEMMA 0.98.5 on the bundled key |
| Linux, arm64 | not run; the code compiles for it (`cargo check`) |
| macOS on Apple silicon | not run; the code compiles for it (`cargo check`) |
| Windows, x86-64 | not run; the code compiles for it (`cargo check`) |

The program has no code that only one architecture can run (the AVX2 sums of the default
mode have a portable form beside them that gives the same bits), and takes every other sum
and every maths function from [fast_core](https://github.com/fast-genetics/fast_core), which
is tested on all four platforms. That the other three give the same bytes is expected, not measured:
run `selftest` there. The recipes of the container images are in `container/`; none has
been built.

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
far less in the statistics; see "The default mode" below). It also corrects seven errors of
GEMMA, each under a name of its own; when one of them changed the result of a run, the log
and a line on standard error that starts with `gemma_fast: <name>:` say so ("Errors of GEMMA
that are fixed here" below). `-exact` on the command line, or `GEMMA_FAST_EXACT=1`, gives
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
message, and the others go on. Inputs, outputs and exit status:
[AGENTS.md](AGENTS.md#batch-many-traits).

## Is it really the same?

| What was compared with GEMMA 0.98.5 (the static binary of its release) | How much | Different |
|---|---:|---:|
| Bundled key, exact mode: exit status, standard output, standard error and every output file, on four synthetic sets (12 to 600 people, 40 to 21,000 SNPs) | 107 runs, 516 outputs | **0** |
| The default mode against the exact mode: the key with 17 digits, and three simulated cohorts (up to 2,000 people and 200,000 SNPs) | 107 runs, 3 cohorts | last digits, and 1 run of the key changed by a correction (`sqrt_negative`); no other discrete difference. Also none on 150 random cohorts with the filters off, where a SNP that equals a covariate stops GEMMA in some runs and not in others: 13,800 runs per mode end alike, since such a SNP is computed by GEMMA's own route ([docs/IMPROVED_MODE.md](docs/IMPROVED_MODE.md#where-a-test-is-ill-posed)) |
| Public data | not done | |
| Simulated cohorts of realistic size | not done | |
| Held-out review by an independent agent | not done | |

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

The default mode corrects seven errors of GEMMA 0.98.5. Each has a name, is listed by
`gemma_fast changes` as a correction, and can be switched off alone
(`GEMMA_FAST_OFF=name[,name]`); `-exact` switches all of them off. When a correction changed
what a run wrote, the log has a line `## gemma_fast <name> = ...` and standard error a line
`gemma_fast: <name>: ...`, with a count where there is one. No public data have been run
yet, so "how often" is the bundled key (107 runs on synthetic data) and nothing more. The
long form of each, with the place in GEMMA's source, is in
[docs/GEMMA_NOTES.md](docs/GEMMA_NOTES.md).

**`failed_fit`: a SNP whose search for lambda failed.** With PLINK files GEMMA keeps `beta`,
`se` and `p_wald` in variables that outlive a SNP and skips the Wald test when the
likelihood of a SNP is not a number: with `-lmm 1` the row then holds the `beta` and `se` of
the SNP before it, with `-lmm 4` its `p_wald`. gemma_fast writes `nan` for what the SNP did
not compute. In the key: 0 of 107 runs (it needs a fit that fails, which was met with two
people and the filters off).

**`sqrt_negative`: the root of a negative variance.** GEMMA's `safe_sqrt` has a bracket in
the wrong place and returns the root of the absolute value for every negative number, so a
standard error whose variance came out negative is printed as an ordinary number.
gemma_fast returns `nan` for a variance of -0.001 or less, as the function's own last
branch says. In the key: 1 of 107 runs (`lmm4_tiny_n2`, 2 people: `se(pve)` of the null model is
`nan` where GEMMA prints 0.442274).

**`gsl_handler`: errors of GSL ignored after a search ran out of steps.** When Brent's
search for lambda has not converged after 100 steps, GEMMA leaves its loop without switching
GSL's error handler back on, and for the rest of the run an error of GSL no longer stops the
program. gemma_fast stops at such an error, as GEMMA does before that point, and says that
GEMMA would have gone on. In the key: 0 of 107 runs. No input is known on which Brent's
search runs out of steps; the test reaches the place with a switch that shortens the search.

**`bed_truncated`: a `.bed` file of the wrong size.** GEMMA never tests its reads of a `.bed`
file and does not compare the three bytes at its start: a file that was cut short gives
results for every SNP, those behind the cut decoded from the last byte read, with status 0.
gemma_fast stops with status 2 and a message that names the size expected and the size
found, also for a file that is longer than expected or does not start with `6c 1b 01` (PLINK
refuses these too). In the key: 0 of 107 runs.

**`last_line`: a genotype file without a final newline.** The pass of GEMMA that filters and
counts the SNPs of a BIMBAM genotype file drops a last line that does not end in a newline,
and the SNP is lost without a word. gemma_fast reads it. The other readers of GEMMA
(phenotypes, covariates, annotation, PLINK's text files) read such a line. In the key: 0 of
107 runs.

**`na_cr`: Windows line ends.** Some readers of GEMMA keep the carriage return of a line as
part of its last field. In a BIMBAM genotype file a missing genotype `NA` of the last person
is then not missing but the genotype 0, in the SNP filter and in the linear model; in a
`.bim` file the second allele, and in a `-snps` file every name, ends in a carriage return,
so that no SNP of a `-snps` list is found. gemma_fast reads these lines without the carriage
return and counts them. In the key: 0 of 107 runs.

**`lmm_multiple_20000`: an empty last block.** The mixed model for one trait on BIMBAM files
works in blocks of 20,000 SNPs and ends with a product over the rest; when the number of
analysed SNPs is a multiple of 20,000, or 0, the rest is empty, GEMMA's own check of that
product fails, and the run stops with status 130 and no table of results. gemma_fast skips
the empty block and writes the table (with no SNP: its header, as GEMMA does with PLINK
files). In the key: 0 of 107 runs (the key has no such run, because GEMMA writes nothing
there).

Not corrected, and the same in both modes: with PLINK files `-loco` leaves no chromosome
out, neither in the relationship matrix nor in the tests. Correcting it would change which
SNPs an analysis uses, which is more than a slip to repair; it is a decision of the
maintainers.

</details>

<a name="default-mode"></a>
<details>
<summary><b>The default mode: faster routes to GEMMA's answer</b></summary>

Each change is named; `gemma_fast changes` lists them, `GEMMA_FAST_OFF=name[,name]` turns
some off, and `-exact` (or `GEMMA_FAST_EXACT=1`) turns them all off. The three below are
speed-ups; the corrections are in the section above. The log of a run in the default mode
names the mode in one line.

| Change | Where | What GEMMA does | What the default mode does | Difference from GEMMA |
|---|---|---|---|---|
| `lmm_sums` | `-lmm` with one trait | forms every sum over people of the search for lambda with its own dot product over a table stored by rows, again at every evaluation | all sums of a lambda in one pass over columns stored person after person, in four lanes; the sums at the grid's lambdas without the SNP once per block. A SNP whose test is ill-posed (a pivot below 1e-8 of its sum of squares, a value that is not finite, a decision of the search within rounding, an error of GSL) is computed by GEMMA's own route instead | last digits; lambda within the search's tolerance (1e-5 relative), the statistics by less than 1e-9 relative in the key. No exit status, warning, row or `nan` |
| `lmm_logdet` | with `lmm_sums` | n logarithms per likelihood | the logarithm of a product kept in range | the last digits of the log-likelihood |
| `kin_sym` | `-gk 1`, `-gk 2` | the whole product `X X'` of each block, over all 20,000 columns | the tiles on and above the diagonal, over the columns that hold a SNP, and their mirror | none where every block of 20,000 SNPs is full; else the last printed digit of a few elements (16 of 4 million in a cohort of 2,000 people) |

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

The bundled key is 107 command lines on four synthetic sets, run by the pinned binary of
GEMMA 0.98.5 and stored with its exit status, standard output, standard error and every file
it wrote. `cargo test --release` runs them with gemma_fast three times (the plain path, one
thread, four threads) and compares every byte (about eight minutes; the largest files by
size and SHA-256). Thirteen of the cases are command lines on
which GEMMA stops, with status 1 or, where a check of GEMMA kills the program, 130.

No held-out review has been made, and no campaign on public data. Both are required before
a release ([docs/VALIDATION.md](docs/VALIDATION.md), "Not done yet").

</details>

<details>
<summary><b>Time and memory as the problem grows</b></summary>

Not measured as a benchmark. The third measurement ([docs/BENCHMARKS.md](docs/BENCHMARKS.md))
has two sizes, 500 and 2,000 people. The cost of the matrix products grows with the square
of the number of people times the number of SNPs; with fast_core's kernels gemma_fast needs
0.8 times GEMMA's CPU time for them on one thread at both sizes. The gain of the tests of one
trait was 18 times on the clock (four threads) at 500 people and 13 times at 2,000. Peak
memory was 0.2 to 0.4 times GEMMA's for the tests of one trait (the genotypes are rotated in
pieces of at most 2,048 SNPs, not in blocks of 20,000), and 0.7 to 1.7 times for the rest.
Ten traits in one `gemma_fast batch` needed 0.56 and 0.65 times GEMMA's CPU time per trait
on the two sets in the second measurement, made before fast_core's new kernels, because the
genotypes are read and rotated once for all; it was not timed again. What GEMMA itself costs, and where a gain could come from, was measured
before the port began (fast-genetics/skills, issue 55).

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
- **The matrix kernels of fast_core** (0.24.0, not yet released) compute many elements of a
  product at once, as GEMMA's library does, with the bits of the one-at-a-time form.

What is not done: the tests of several traits spend their time in products of small
matrices per SNP, which the kernels do little for; on one thread they are not faster than
GEMMA.

</details>

<details>
<summary><b>Limitations</b></summary>

- Not released, not benchmarked, not validated on public data, not reviewed.
- Tested on Linux x86-64 only.
- Timed once, on simulated data, on one machine (above). There, the tests of several traits
  on one thread needed 1.04 to 1.27 times GEMMA's CPU time; everything else needed less.
- Rests on fast_core 0.24.0, which is not released yet.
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

gemma_fast has no released version to name in a paper. Once it has, the sentence will be:

> Association tests were performed with the linear mixed model of GEMMA ([Zhou and Stephens, 2012](https://doi.org/10.1038/ng.2310)) using gemma_fast vX.Y.Z, a reimplementation of GEMMA 0.98.5 that reproduces its results exactly (with `-exact`) or to the last digits (the default mode).
