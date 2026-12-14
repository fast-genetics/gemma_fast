# A first measurement of gemma_fast

**This is not the benchmark.** It is the first timing of the program beside GEMMA, taken on
14 December 2026 while the fast path was written: simulated data, one machine, one run of
each command, nothing repeated. The benchmark the method asks for (public data, cohorts of
realistic size, runs repeated, CPU and memory sampled, charts) is not made. Read the numbers
as an order of magnitude.

A second measurement, of memory and of the batch command, is at the end
([Memory, and many traits in one run](#memory-and-many-traits-in-one-run)): the tests of one
trait now need a fifth to two fifths of GEMMA's memory, and ten traits in one `batch` need
less CPU time per trait than GEMMA.

In short: on one thread gemma_fast needs more CPU time than GEMMA in everything but the
linear model, between 2.4 and 49 times as much. On four threads, with 500 people, the tests
of one trait finish in half of the time GEMMA needs on its one thread, and those of two
traits a little sooner than GEMMA; with 2,000 people both are behind GEMMA (about 1.3 and
2.4 times its time). The relationship matrix is 7 to 11 times slower on four threads.

## What was run

* **The original:** the static binary of GEMMA 0.98.5, run as the key runs it, on one thread
  with the Haswell kernels (`env --default-signal=INT OPENBLAS_CORETYPE=Haswell
  OPENBLAS_NUM_THREADS=1`). That is the GEMMA whose bytes gemma_fast gives. GEMMA on several
  threads was not timed: it uses them in its matrix products only, and its last digits then
  differ from its own on one thread.
* **gemma_fast** as of the commit that added the fast path, built with `cargo build
  --release`: on the plain path (`GEMMA_FAST_PLAIN=1`), and on the fast path with one
  thread, with four, and with the default (all cores: four on this machine, so the last two
  are the same setting run twice, and their difference shows the noise of one run). One more
  row is a second build, with `RUSTFLAGS="-C target-feature=+fma"` (see below).
* **The machine:** four cores of an Intel Xeon at 2.3 GHz (AVX2, FMA, AVX-512), 15 GB, Linux,
  Rust 1.97. One command was timed at a time. During some of the one-thread rows of `tall` a
  short build and a profile ran on another core; nothing ran beside the rows of four threads.
* **The data:** two cohorts from `validation/bench/make_bench_data.py` (relatives, two
  populations, three traits, three covariates, 0.5 % of the genotypes missing), as PLINK
  filesets: `wide`, 500 people and 200,000 SNPs (seed 12), and `tall`, 2,000 people and
  50,000 SNPs (seed 11). Every SNP passes GEMMA's filters; 492 and 1,981 people have the
  first trait and are analysed.
* **The commands:** `-gk 1`; `-lmm 4` with one trait and the covariates; `-lmm 4 -n 1 2`
  with the covariates, on every fifth SNP (`-snps`); `-lm 4` with the covariates. The tests
  read the matrix GEMMA wrote.
* **Measured:** seconds on the clock, CPU seconds (user and system) and the peak resident
  memory of the process, from `getrusage` (`validation/bench/timed.py`).
* **Compared:** every `.cXX.txt` and `.assoc.txt` of every row of gemma_fast with GEMMA's,
  with `cmp`. All 40 are GEMMA's bytes.

## The numbers

Each cell: seconds on the clock / CPU seconds / peak memory in MB. The table as a file:
[`validation/bench/first_measurement.tsv`](../validation/bench/first_measurement.tsv).

**`wide`: 500 people, 200,000 SNPs** (two traits: 40,000 of them)

| | `-gk 1` | `-lmm 4`, one trait | `-lmm 4`, two traits | `-lm 4` |
|---|---:|---:|---:|---:|
| GEMMA 0.98.5, one thread | 5.0 / 5.0 / 121 | 132 / 131 / 263 | 34.7 / 34.5 / 247 | 3.2 / 3.1 / 107 |
| gemma_fast, plain path | 111 / 110 / 161 | 404 / 401 / 305 | 118 / 117 / 307 | 3.0 / 3.0 / 151 |
| gemma_fast, 1 thread | 116 / 115 / 161 | 321 / 319 / 306 | 123 / 123 / 311 | 3.1 / 3.0 / 166 |
| gemma_fast, 4 threads | 36.8 / 124 / 163 | 66.1 / 230 / 310 | 30.4 / 109 / 310 | 2.1 / 3.5 / 181 |
| gemma_fast, all cores (4) | 33.6 / 117 / 163 | 59.8 / 213 / 316 | 29.2 / 105 / 311 | 1.9 / 3.1 / 181 |
| gemma_fast built with `+fma`, 4 threads | 16.0 / 53.8 / 163 | 44.0 / 156 / 311 | 17.7 / 64.7 / 310 | 1.5 / 2.3 / 181 |

**`tall`: 2,000 people, 50,000 SNPs** (two traits: 10,000 of them)

| | `-gk 1` | `-lmm 4`, one trait | `-lmm 4`, two traits | `-lm 4` |
|---|---:|---:|---:|---:|
| GEMMA 0.98.5, one thread | 13.6 / 13.5 / 354 | 166 / 165 / 700 | 36.7 / 36.6 / 547 | 2.8 / 2.8 / 30 |
| gemma_fast, plain path | 650 / 646 / 377 | 1106 / 1102 / 723 | 232 / 230 / 418 | 2.4 / 2.4 / 59 |
| gemma_fast, 1 thread | 662 / 657 / 377 | 1031 / 1025 / 729 | 232 / 230 / 420 | 2.5 / 2.4 / 62 |
| gemma_fast, 4 threads | 142 / 530 / 393 | 212 / 680 / 741 | 83.2 / 217 / 433 | 1.5 / 2.5 / 66 |
| gemma_fast, all cores (4) | 152 / 553 / 393 | 225 / 720 / 741 | 91.0 / 235 / 433 | 1.8 / 3.0 / 66 |
| gemma_fast built with `+fma`, 4 threads | 71.5 / 256 / 393 | 126 / 434 / 740 | 43.6 / 126 / 433 | 1.4 / 2.2 / 66 |

## Where the time goes

Profiles with callgrind (instruction counts, which stand in for time only roughly) on a
smaller cohort of the same generator (200 people, 3,000 SNPs), one thread:

* **`-lmm 4`, one trait, plain path:** 78 % in the search for the two lambdas of each SNP.
  Nearly all of that is dot products of a vector of n numbers with a column of the n by 6
  (or more) table of products GEMMA calls `Uab` (68 % of the run), called from the routines
  that build `Pab` and `PPab` for a lambda. 12 % is the rotation of the genotypes by the
  eigenvectors (one `dgemm` per block of SNPs), 6 % the eigendecomposition.
* **The same on the fast path:** the search is 70 % of a run that is a third shorter; the dot
  products are 60 %, the rotation 24 %.
* **`-lmm 4`, two traits:** 56 % in `dgemm` on matrices of a few rows (the products with the
  2 by 2 and 6 by 6 matrices of the model, per SNP and per step of the two iterations), 14 %
  in the function that stands for the fused multiply-add instruction (see below), 12 % in
  allocating and freeing the small matrices.
* **`-gk 1`:** the one `dgemm` per block of 20,000 SNPs.

Two things explain why the plain path costs several times GEMMA's CPU time:

* **The kernels are scalar.** `fast_core` follows OpenBLAS's Haswell kernels operation by
  operation, so that the bits are the same on every processor; its `dgemm` forms each element
  of the product as one chain of fused multiply-adds, where OpenBLAS's kernel runs many such
  chains side by side in vector registers. For the relationship matrix that is the whole
  cost: 22 times GEMMA's on `wide`, 48 times on `tall`. It is also what the tests of
  `tall` wait for: the rotation of 50,000 SNPs by a 2,000 by 2,000 matrix.
* **The fused multiply-add is a function call** in a default build. Rust compiles `mul_add`
  to the processor's instruction only when the build may assume the instruction exists; a
  portable build calls a function that looks the processor up and then uses the instruction.
  The result is the same bits. A build with `RUSTFLAGS="-C target-feature=+fma"` uses the
  instruction directly: it wrote the same bytes here, and needed about half the CPU time in
  the matrix product and two thirds in the tests (last row of each table). With it and four
  threads the tests of one trait of `tall` end before GEMMA's (126 s against 166 s). Such a binary does
  not start on an x86-64 processor without FMA, which is why it is not the default; which of
  the two a release should be is not decided.

## What the fast path does

All of it leaves every byte as it was (`tests/key.rs`, `tests/fast.rs`, `tests/par.rs`), and
`GEMMA_FAST_PLAIN=1` turns all of it off.

* **Threads over the SNPs** of a block, in the tests of one trait, of several traits and of
  the linear model (PLINK input). A SNP is computed out of turn as a guess: if its
  computation meets anything the original carries from one SNP to the next, or would write a
  warning or end the program, it is dropped and computed again in its turn on the plain path.
* **Threads in the three large matrix products**, cut into blocks of columns in a way that
  gives the bits of the one call.
* **Less work in the tests of one trait**, on one thread too: the search evaluates the
  derivative of the likelihood at the same grid of lambdas for every SNP, and at a few
  lambdas twice or three times within one SNP. What depends on the lambda and not on the SNP
  is now computed once per block, and what the original computes twice for one SNP and one
  lambda, once. That is the gain from the plain path to one thread in the tables (20 % of
  the CPU time on `wide`, 7 % on `tall`, where the rotation of the genotypes is most of the
  run).

## What was left as it is

* **The kernels.** A `dgemm` and a `ddot` that run several chains at once, each chain with
  the operations of the scalar one, would give the same bits and most of the distance to
  GEMMA on one thread. They belong in fast_core, with their own keys, and are not written
  here.
* **The default build** (above).
* **The multivariate model on one thread:** nothing was saved there; its small matrices are
  still allocated per step.
* **Reading the files, the eigendecomposition and the null model:** one thread.
* **Memory:** in this first measurement, as the plain path, plus one copy of the per-SNP
  work arrays per thread and one block of a product while it is copied: 0.8 to 2.2 times
  GEMMA's peak. The second measurement (next section) has less.

## Memory, and many traits in one run

A second measurement, taken on the same day after the changes for memory and the batch
command, on the same two sets and the same machine, with four threads. It is a first
measurement too: simulated data, one machine, and while it ran other programs were built
and tested on the same four cores, so the seconds on the clock are not to be trusted (the
same command took 61 s and 117 s). The CPU seconds and the peak memory were the same within
3 % in the repeated runs. Every row was run twice or three times; the table has the median.
The file: [`validation/bench/second_measurement.tsv`](../validation/bench/second_measurement.tsv).
Every output file was compared with GEMMA's with `cmp`: all are GEMMA's bytes.

**Peak memory, in MB** (four threads; GEMMA on one thread)

| | `-gk 1` | `-lmm 4`, one trait | `-lmm 4`, two traits | `-lm 4` |
|---|---:|---:|---:|---:|
| `wide`: GEMMA 0.98.5 | 121 | 263 | 247 | 107 |
| `wide`: gemma_fast, before | 163 | 310 | 310 | 181 |
| `wide`: gemma_fast, now | 140 | 100 | 236 | 131 |
| `tall`: GEMMA 0.98.5 | 354 | 700 | 547 | 30 |
| `tall`: gemma_fast, before | 393 | 741 | 433 | 66 |
| `tall`: gemma_fast, now | 370 | 143 | 367 | 55 |

What changed, every byte written left as it was:

* **The tests of one trait** read and rotate the genotypes in pieces of up to 2,048 SNPs
  (`src/lmm_stream.rs`), where GEMMA holds two blocks of 20,000 SNPs as doubles (160 MB at
  500 people, 640 MB at 2,000). A piece is a multiple of four SNPs wide, which gives the
  bits of GEMMA's product of the whole block (`tests/par.rs`). This is most of the gain.
* **The relationship matrix is dropped** once it is decomposed (GEMMA keeps it to the end),
  and the analyses take the table of SNPs instead of copying it.
* **The `.bed` file** is read through a window of 1 MB, and BIMBAM files, plain or gzip, are
  read as a stream, where both were read whole into memory.
* Left: `-lm` with a PLINK fileset still reads the `.bed` file whole (25 MB here), which is
  most of what it needs beyond GEMMA; `-gk` holds GEMMA's block of 20,000 SNPs as doubles
  and a little more.

**CPU time.** Two changes on the serial side: the product of the last block of the
relationship matrix leaves out the columns that are zero where that gives the same bits
(the chunks of 256 of OpenBLAS's inner dimension stay where they were; `kin::inner_columns`,
compared with the full product in `tests/par.rs`): on `tall`, whose last block has 10,000 of
its 20,000 columns, `-gk 1` took 475 CPU seconds against 530 to 553 before. And `-lm` with
BIMBAM files runs on threads (not timed here: the sets are PLINK filesets).

**Many traits: `gemma_fast batch`.** Ten traits that share their missing values (the first
trait of each set and nine copies of it shuffled among the same people,
`validation/bench/many_traits.py`), `-lmm 4` with the covariates, four threads, against the
run of one of them:

| | one trait, its own run | ten traits, `batch` | per trait in `batch` | GEMMA, one trait |
|---|---:|---:|---:|---:|
| `wide` (500 people, 200,000 SNPs): CPU seconds | 220 | 726 | 73 | 131 |
| `wide`: peak memory, MB | 100 | 120 | | 263 |
| `tall` (2,000 people, 50,000 SNPs): CPU seconds | 724 | 1,079 | 108 | 165 |
| `tall`: peak memory, MB | 143 | 146 | | 700 |

On the clock the ten traits of `tall` took 304 and 314 s, against 216 and 221 s for one
trait alone; those of `wide` 189 and 328 s, against 61 to 117 s for one. Per trait,
`batch` needs less CPU time than GEMMA (0.56 times on `wide`, 0.65 on `tall`), which no run
of one trait does: the rotation of the genotypes, most of the cost at 2,000 people, is made
once for all ten, and what is left per trait is its tests. The files of the two traits
that were also run alone were those runs' bytes (`tests/batch.rs` compares every job with
its own run). GEMMA itself has no such mode: ten traits are ten runs.

## The exact mode against the default mode

The tables above are of the exact port (all of them were taken before the default mode
existed, and are GEMMA's bytes). The default mode ([IMPROVED_MODE.md](IMPROVED_MODE.md))
was timed against the exact mode on 14 December 2026, on the same machine, while other builds
and tests ran on it (a load of 6 to 12 on its four cores): the times on the clock of those
runs say little, and the CPU seconds and the time GEMMA's log gives to the search for lambda
are compared. Indicative, not a benchmark.

| Run | Exact mode | Default mode |
|---|---:|---:|
| `-lmm 4`, 1,000 people, 20,000 SNPs, one thread, two runs each: CPU seconds | 115.0, 113.7 | 100.8, 100.6 |
| the same: "time on optimization" of the log | 16.1 s, 16.1 s | 2.28 s, 2.25 s |
| `-lmm 4`, `wide`, four threads: CPU seconds | 231 | 175 |
| the same: "time on optimization" | 86.0 s | 13.2 s |
| `-lmm 4`, `tall`, four threads: CPU seconds | 716 | 661 |
| the same: "time on optimization" | 65.4 s | 12.7 s |
| `-gk 1`, `wide`, four threads: CPU seconds | 124 | 79 |
| `-gk 1`, `tall`, four threads: CPU seconds | 616 | 269 |

The search for lambda and the tests are 5 to 7 times faster in the default mode; the run of
one trait as a whole gains 8 % to 24 % of its CPU time, because the rotation of the
genotypes, the same in both modes, is most of it. The relationship matrix needs 36 % to 56 %
less CPU time. The default mode's results differ from the exact mode's in the last digits
only (IMPROVED_MODE.md has every comparison).

## Running it again

```bash
python3 validation/bench/make_bench_data.py DATA wide 500 200000 12
python3 validation/bench/make_bench_data.py DATA tall 2000 50000 11
GEMMA=/path/to/gemma-0.98.5 GEMMA_FAST=target/release/gemma_fast \
    bash validation/bench/run_bench.sh DATA wide WORK_wide      # writes WORK_wide/times.tsv and compare.txt
```

The data are made outside the repository and are not committed (0.2 GB). `PROGRAMS` and
`ANALYSES` choose a part; `PROGRAMS="... fma"` with `GEMMA_FAST_FMA=<the second build>` adds
the last row. The whole of it took about two hours here, most of it the plain path.
