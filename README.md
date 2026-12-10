<h1 align="center">gemma_fast</h1>

<p align="center"><b>Mixed-model association tests, the relationship matrix and its eigendecomposition.<br>GEMMA 0.98.5's output files, byte for byte. Not released, and not faster yet.</b></p>

<p align="center">
  <a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-GPL--3.0-2a78d6"></a>
  <a href="#install"><img alt="platform" src="https://img.shields.io/badge/platform-Linux%20x86--64%20tested-59636e"></a>
  <a href="docs/VALIDATION.md"><img alt="validated" src="https://img.shields.io/badge/bundled%20key-107%20runs%20identical-1baf7a"></a>
</p>

| not measured | 0 of 107 | 1 file |
|:---:|:---:|:---:|
| no benchmark has been run; the one timing that exists is slower than GEMMA | bundled runs differ from GEMMA 0.98.5 | no dependencies; tested on Linux x86-64 only |

**State: version 0.0.0, nothing released.** gemma_fast is a rewrite in Rust of the parts of
[GEMMA](https://github.com/genetics-statistics/GEMMA) 0.98.5 that most analyses use: the
relationship matrix (`-gk 1`, `-gk 2`), its eigendecomposition (`-eigen`), the linear mixed
model for one trait and for several traits together (`-lmm 1` to `4`), and the linear model
(`-lm 1` to `4`), from PLINK or BIMBAM files, with GEMMA's own command line. The method is
unchanged: every sum is formed in the order in which GEMMA's binary forms it (OpenBLAS 0.3.9
with its Haswell kernels on one thread, LAPACK, GSL 2.6, glibc 2.31), so the files are the
same bytes. What exists so far is this first step, the exact port. The steps that make a
port worth using are not done: no speed-up, no validation on public data, no review by an
independent agent, no benchmark. **Until they are, use GEMMA itself.**

It covers these parts, not all of GEMMA:
[what is here and what is not](AGENTS.md#what-of-the-original-is-here-and-what-is-not).

No chart: there is no benchmark to draw. The one timing taken so far, on one thread: the
multivariate test of two traits on 21,000 SNPs and 60 people (the set `wide` of the bundled
key) took 4.2 minutes in gemma_fast and 3.5 minutes in GEMMA.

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

The program has no code that only one architecture can run, and takes every sum and every
maths function from [fast_core](https://github.com/fast-genetics/fast_core), which is tested
on all four platforms. That the other three give the same bytes is expected, not measured:
run `selftest` there. The recipes of the container images are in `container/`; none has
been built.

## Quick start

```bash
gemma_fast -bfile mydata -gk 1 -o mydata                               # output/mydata.cXX.txt
gemma_fast -bfile mydata -k output/mydata.cXX.txt -lmm 4 -o mydata     # output/mydata.assoc.txt
gemma_fast -bfile mydata -k output/mydata.cXX.txt -lmm 4 -n 1 2 -o mv  # two traits together
```

The command line is GEMMA's: put `gemma_fast` where `gemma` stood. In: a PLINK fileset
(`-bfile`) or BIMBAM files (`-g`, `-p`, `-a`), and for the mixed model a relationship matrix
(`-k`) or its eigendecomposition (`-d`, `-u`). Out: GEMMA's files under `output/` (or
`-outdir`), with GEMMA's names. A runnable example on synthetic data, compared with GEMMA's
stored output: `./examples/run.sh`.

There is one mode: GEMMA's result, with its errors and oddities
([docs/GEMMA_NOTES.md](docs/GEMMA_NOTES.md)). There is no `--exact` switch because nothing
else exists, and no batch mode for many traits yet.

## Is it really the same?

| What was compared with GEMMA 0.98.5 (the static binary of its release) | How much | Different |
|---|---:|---:|
| Bundled key: exit status, standard output, standard error and every output file, on four synthetic sets (12 to 600 people, 40 to 21,000 SNPs) | 107 runs, 516 outputs | **0** |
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

None is fixed. There is one mode, GEMMA's result, and the errors found so far are reproduced:
with PLINK files `-loco` leaves no chromosome out; a mixed-model run on BIMBAM files stops
when the number of analysed SNPs is a multiple of 20,000; a genotype file without a final
newline loses its last SNP; `-lmm 1` on PLINK files prints the previous SNP's effect where a
fit fails. Each is described in [docs/GEMMA_NOTES.md](docs/GEMMA_NOTES.md) with its place in
GEMMA's source. A default mode that corrects them is a later step and a decision of the
maintainers.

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
it wrote. `cargo test --release` runs them with gemma_fast and compares every byte (about six
minutes; the largest files by size and SHA-256). Thirteen of the cases are command lines on
which GEMMA stops, with status 1 or, where a check of GEMMA kills the program, 130.

No held-out review has been made, and no campaign on public data. Both are required before
a release ([docs/VALIDATION.md](docs/VALIDATION.md), "Not done yet").

</details>

<details>
<summary><b>Time and memory as the problem grows</b></summary>

Not measured. No benchmark exists. The port follows GEMMA's operations one by one on one
thread and has no shortcut of its own; the one timing taken (above) is 20 % slower than
GEMMA. What GEMMA itself costs, and where a gain could come from, was measured before the
port began (fast-genetics/skills, issue 55).

</details>

<details>
<summary><b>How it is fast without changing the result</b></summary>

It is not fast yet. Nothing has been made faster: this is the plain port, the reference that
any later shortcut will be tested against.

</details>

<details>
<summary><b>Limitations</b></summary>

- Not released, not benchmarked, not validated on public data, not reviewed.
- Tested on Linux x86-64 only.
- One thread. GEMMA uses several threads in its matrix products; gemma_fast gives the bytes
  of GEMMA on one thread, which GEMMA on several threads does not always give.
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
| Other code followed | GSL 2.6 (GPL-3.0-or-later), OpenBLAS 0.3.9 and the LAPACK 3.9.0 it bundles (BSD-3-Clause), the GNU C Library 2.31 (LGPL-2.1-or-later), through fast_core; LAPACK's `dsyev` also in `src/dsyev.rs`; libstdc++'s number formatting as a rule (notices in [THIRD_PARTY.md](THIRD_PARTY.md)) |
| Licence of gemma_fast | GPL-3.0-or-later |

## More

- [AGENTS.md](AGENTS.md): every command and option, compact, for people, scripts and AI agents, and how to work on this repository
- [docs/VALIDATION.md](docs/VALIDATION.md): what was tested, how to repeat it, and what is not done
- [docs/GEMMA_NOTES.md](docs/GEMMA_NOTES.md): what a result of GEMMA rests on, and the errors and oddities that are reproduced
- [CONTRIBUTING.md](CONTRIBUTING.md): how to report a result that differs from the original, and how to contribute

Written by an AI coding agent under the direction of the maintainers of fast-genetics.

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

> Association tests were performed with the linear mixed model of GEMMA ([Zhou and Stephens, 2012](https://doi.org/10.1038/ng.2310)) using gemma_fast vX.Y.Z, a reimplementation of GEMMA 0.98.5 that reproduces its results exactly.
