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
cargo test --release            # 107 runs, 516 outputs, every byte; about six minutes on four cores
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
was run on any of them. The program has no architecture-specific code of its own, and the
shared routines are tested on all four platforms in fast_core, so the same bytes are
expected there; that is not a measurement.

## Not done yet

Each of these is required by the organisation's method before a release
([port-tool](https://github.com/fast-genetics/skills/blob/main/plugins/fast-genetics/skills/port-tool/SKILL.md)).

* **A public campaign.** No comparison on public data has been run. (GEMMA's own example,
  the mouse data of its repository, and a chromosome of the 1000 Genomes panel were used to
  measure GEMMA's cost before the port began; gemma_fast was not run on them.)
* **Simulated cohorts of realistic size.** Not run. The largest set of the key has 600
  people; the largest number of SNPs is 21,000.
* **A held-out review** by an agent that did not write the port. Not made.
* **A benchmark.** None. One timing exists: the multivariate test of two traits on the set
  `wide` (60 people, 21,000 SNPs), one thread: 4.2 minutes in gemma_fast, 3.5 in GEMMA.
* **Any speed-up.** None exists; there is one path, the plain one.
* **A second mode.** None; the errors of GEMMA in `docs/GEMMA_NOTES.md` are reproduced.
* **The other platforms.** Not run.
* **The container images.** Recipes only; none was built.
* **CI.** The workflows are written and have not run.
* **Gaps of the key that are known:** no case with a truncated or malformed fileset, with
  Windows line ends, with a file that lacks its final newline, with exactly 20,000 analysed
  SNPs, with gzip-compressed input, or with a SNP whose fit fails; the text of GSL's error
  messages is reproduced for the errors the key meets, not for all GSL can raise.
