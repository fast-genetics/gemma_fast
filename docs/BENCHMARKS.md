# Benchmarks of gemma_fast

**State on 16 December 2026.** The benchmark on public data is made (the sections up to
"Where GEMMA is as good or better"), and was made again, whole, after the repairs that
followed the held-out review. Each command was run once, the charts are drawn from those
single runs (`validation/bench/plot_bench.py`, from the tables of `docs/results`); these
are the numbers of the first release, 0.1.0 (the held-out review: [VALIDATION.md](VALIDATION.md#the-held-out-review)). The three earlier timings on simulated data, taken while the program
was written, follow and are kept for the record: where they and the benchmark disagree,
the benchmark holds.

In short, on one thread against GEMMA on one thread, in CPU time: the 96 cases of the
public campaign that both programs ran took GEMMA 8,239 CPU seconds, `gemma_fast -exact`
3,336 (2.5 times less) and `gemma_fast` in its default mode 1,916 (4.3 times less). Most of
that is the tests of one trait (5.1 times less on the human data, 2.7 times on the mice)
and many traits in one `gemma_fast batch` (9.6 and 3.4 times less). The relationship
matrix, the eigendecomposition and the linear model need 1.1 to 1.9 times less, the same
in both modes. The tests of several traits need more CPU time than GEMMA's on one thread
(GEMMA's is 0.82 and 0.92 of gemma_fast's), and finish sooner only with threads. On four
threads the campaign took 1,157 seconds on the clock against GEMMA's 8,366.

## The benchmark on public data

The runs are those of the public campaign ([VALIDATION.md](VALIDATION.md#the-public-campaign)):
99 command lines on GEMMA's own example of 1,940 mice and 12,226 SNPs and on 449 people of
GEUVADIS with genotypes of the 1000 Genomes 30x panel (up to 6.7 million SNPs, 102
expression traits), each run by GEMMA 0.98.5, by `gemma_fast -exact` and by `gemma_fast`
in its default mode. Every run that is timed here is also compared there: the exact mode
wrote GEMMA's bytes in every output of every case that both ran.

**The machine.** A virtual machine with 4 cores of an Intel Xeon at 2.1 GHz (AVX2, FMA and
AVX-512 present; one thread per core), 15 GB of memory, a local disk. It is a virtual
machine: times vary by a few percent between runs, and each command was run once.

**How a run is timed.** `validation/public/03_campaign.py` starts the command, waits for it
and takes from the kernel's accounting of the process (`wait4`) its CPU time, user plus
system, and its peak resident memory; the clock is read before and after. GEMMA runs as the
bundled key runs it: one thread, the Haswell kernels (`OPENBLAS_NUM_THREADS=1
OPENBLAS_CORETYPE=Haswell`); that is the GEMMA whose bytes gemma_fast writes. GEMMA's
static binary can use several threads in its matrix products; that was not measured, and
its results then have other last digits.

**What ran at once.** The three programs on one thread ran side by side, one lane each, on
the four cores, so up to three commands at a time. The CPU times are from those runs. A
lane that shared a core for a while has a longer time on the clock than the command has
alone, so for one thread read the CPU seconds. The runs of gemma_fast on four threads were
made afterwards, one command at a time with nothing else running; of those read the
seconds on the clock.

**What was not even.** The virtual machine was restarted during the campaign (15 to 16
December 2026). The default mode's lane on one thread and all but the last two cases of
the other two lanes were run before the restart; the two batches of the 449 people
(`g22_batch40`, `gb_batch20`) of GEMMA and of the exact mode, and every run on four
threads, were made after it. While those batches ran, other one-thread work of the
validation ran on the free cores. `g22_batch40` took GEMMA 4,175 CPU seconds here and
3,795 in the campaign of the day before, on the same data (the exact mode 1,228 and
1,153), so GEMMA's total, half of which is that case, is uncertain by about 5%, and the
default mode's gain in the two batches, whose own times are from before the restart, is
overstated by up to 10%. The four-thread runs took 12%
more time on the clock in total than the day before (1,157 against 1,037 seconds), with
the same program for everything but the tests of one trait. Differences of that size
between the two days are the machine, not the program.

**What is counted.** A case counts if all three programs ran it and ended with the same
status: 96 of the 99. Not counted: `gg_lmm4_c`, which GEMMA was not given (below), and
`g6_mv2_mhc` and `m_mv4_n1356`, which gemma_fast refuses because GEMMA has no defined
result there ([VALIDATION.md](VALIDATION.md#what-the-campaign-found)). A case of
`gemma_fast batch` is one command for gemma_fast and one run per trait for GEMMA, whose
times are added.

### Totals

**The whole campaign** (96 cases, 164 runs of GEMMA)

| | CPU seconds | GEMMA's CPU time over it | seconds on the clock | GEMMA's over it | largest peak memory, MB |
|---|---:|---:|---:|---:|---:|
| GEMMA 0.98.5, one thread | 8,239 | | 8,366 | | 3,204 |
| gemma_fast `-exact`, one thread | 3,336 | 2.47 | 3,435 | 2.44 | 3,498 |
| gemma_fast, one thread | 1,916 | 4.30 | 2,005 | 4.17 | 3,498 |
| gemma_fast, four threads | 2,440 | 3.38 | 1,157 | 7.23 | 3,607 |

**The 449 people** (43 cases, 101 runs of GEMMA): GEMMA 7,712 CPU seconds, `-exact` 2,954
(2.61 times less), the default mode 1,609 (4.79 times less). **The mice** (53 cases, 63
runs of GEMMA): GEMMA 527, `-exact` 381 (1.38), the default mode 307 (1.72).

More than half of GEMMA's total is one case, the 40 traits of `g22_batch40`. Without the
four batch cases: GEMMA 3,621 CPU seconds, `-exact` 1,943 (1.86 times less), the default
mode 1,412 (2.56 times less).

### By analysis

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/cpu-public-all-dark.svg">
  <img alt="CPU seconds on one thread on public data for the whole campaign and each of its twelve groups of cases, GEMMA against gemma_fast with -exact and in its default mode; the numbers are those of the table below" src="img/cpu-public-all-light.svg" width="760">
</picture>

<sub>Public data. Each group of three bars is the whole campaign or one row of the table
below, with its number of cases: CPU seconds (user plus system, summed over the cases) of
GEMMA 0.98.5 (grey), of gemma_fast with `-exact` (light blue) and of gemma_fast in its
default mode (blue, its label in bold), each on one thread. Within a group the bars are
drawn as a share of GEMMA's (linear scale), so a bar longer than GEMMA's is a group in
which gemma_fast needs more CPU time; the labels give the seconds. Each command was run
once.</sub>

| Data | Analysis | Cases | GEMMA: CPU s | `-exact`: CPU s | default: CPU s | GEMMA's CPU over default's | default, four threads: on the clock, s | GEMMA's clock over it | peak MB: GEMMA, default (largest) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mice | `-gk` | 11 | 64.5 | 38.3 | 40.5 | 1.59 | 28.4 | 2.3 | 980, 220 |
| mice | `-eigen` | 3 | 19.7 | 17.9 | 17.8 | 1.11 | 18.4 | 1.1 | 65, 90 |
| mice | `-lmm`, one trait | 23 | 221.3 | 134.9 | 82.9 | 2.67 | 65.0 | 4.6 | 434, 226 |
| mice | `-lmm`, several traits | 7 | 107.6 | 133.2 | 130.5 | 0.82 | 47.4 | 2.4 | 328, 304 |
| mice | `-lm` | 7 | 4.9 | 3.1 | 3.7 | 1.33 | 2.3 | 2.2 | 37, 86 |
| mice | `batch`, 6 traits | 2 | 109.4 | 53.7 | 31.9 | 3.43 | 24.1 | 4.6 | 434, 238 |
| 449 people | `-gk` | 8 | 184.3 | 145.5 | 140.9 | 1.31 | 89.5 | 2.1 | 1,540, 2,047 |
| 449 people | `-eigen` | 2 | 37.8 | 19.4 | 19.8 | 1.91 | 19.5 | 1.9 | 1,540, 2,047 |
| 449 people | `-lmm`, one trait | 18 | 2,496.9 | 969.5 | 491.1 | 5.08 | 326.5 | 7.7 | 3,204, 2,695 |
| 449 people | `-lmm`, several traits | 5 | 375.1 | 402.9 | 407.8 | 0.92 | 155.2 | 2.4 | 304, 291 |
| 449 people | `-lm` | 8 | 109.0 | 78.3 | 77.4 | 1.41 | 60.8 | 1.8 | 3,062, 3,498 |
| 449 people | `batch`, 40 and 20 traits | 2 | 4,508.5 | 1,338.8 | 471.8 | 9.56 | 320.3 | 14.2 | 243, 140 |

`-gk`, `-eigen`, `-lm` and the tests of several traits are the same code in both modes
since the default mode's own relationship matrix was removed; where their two columns
differ, by up to 8% on the mice, that is the machine.

Every case, with its seconds on the clock, CPU seconds and peak memory for each program:
`python3 validation/public/05_tables.py docs/results/public/times.tsv cases`.

### The hard cases, by name

Seconds on the clock / CPU seconds / peak memory in MB.

| Case | What | GEMMA | `-exact` | default | default, four threads |
|---|---|---:|---:|---:|---:|
| `gg_gk1` | the whole genome, 6,671,528 SNPs: the relationship matrix | 142 / 141 / 1,540 | 114 / 113 / 2,047 | 114 / 110 / 2,047 | 68 / 117 / 2,047 |
| `gg_lmm1` | the whole genome, `-lmm 1` | 693 / 692 / 3,204 | 295 / 295 / 2,680 | 186 / 186 / 2,695 | 134 / 259 / 2,695 |
| `gg_lmm4_c` | the whole genome, `-lmm 4` with six covariates | not run: about 6,860 CPU s, **an estimate** | 2,053 / 2,047 / 2,680 | 570 / 568 / 2,681 | 274 / 705 / 2,698 |
| `gg_lm1_c` | the whole genome, `-lm 1` with covariates | 87 / 87 / 3,062 | 63 / 62 / 3,498 | 63 / 62 / 3,498 | 49 / 77 / 3,607 |
| `g6_lmm4_c` | chromosome 6 with the MHC, 786,418 SNPs, a trait of the MHC, `-lmm 4` with covariates | 796 / 793 / 537 | 259 / 258 / 357 | 97 / 96 / 357 | 47 / 101 / 372 |
| `g6_lmm1_n102` | the same SNPs, the other trait of the MHC, `-lmm 1` | 120 / 120 / 537 | 68 / 68 / 357 | 54 / 53 / 357 | 45 / 73 / 371 |
| `g6_lm1_mhc` | all 786,418 SNPs of chromosome 6, an MHC trait, `-lm 1` with covariates | 9.5 / 9.4 / 395 | 6.9 / 6.9 / 433 | 6.9 / 6.9 / 433 | 4.8 / 7.7 / 494 |
| `g22_lmm4_c` | chromosome 22, 183,388 SNPs, `-lmm 4` with covariates | 190 / 189 / 243 | 72 / 72 / 88 | 19 / 19 / 88 | 7.8 / 21 / 101 |
| `g22_batch40` | 40 traits on chromosome 22, `-lmm 1` with covariates | 4,208 / 4,175 / 243 (40 runs) | 1,242 / 1,228 / 118 | 424 / 423 / 117 | 276 / 510 / 118 |
| `gb_batch20` | 20 traits, 47,601 SNPs from BIMBAM files, `-lmm 4` | 336 / 334 / 184 (20 runs) | 113 / 111 / 140 | 48 / 48 / 140 | 44 / 92 / 149 |
| `gt_mv4_n12` | two traits together, 254,822 SNPs, `-lmm 4` | 156 / 156 / 304 | 146 / 146 / 291 | 157 / 156 / 291 | 62 / 232 / 312 |
| `g22_mv1_n123_c` | three traits together with covariates, chromosome 22 | 37 / 37 / 226 | 54 / 54 / 210 | 55 / 55 / 210 | 16 / 62 / 222 |
| `m_mv1_n146_c` | three traits of the mice together with covariates | 45 / 44 / 172 | 102 / 67 / 122 | 92 / 64 / 122 | 20 / 76 / 130 |
| `m_batch6` | the six traits of the mice, each with its own missing values | 54 / 54 / 431 (6 runs) | 25 / 24 / 106 | 19 / 13 / 106 | 9.2 / 18 / 129 |

GEMMA was not given `gg_lmm4_c`: no run of the original over about an hour was made. The
estimate is its 188.7 CPU seconds for the same command on chromosome 22 (`g22_lmm4_c`)
times 36.4, the ratio of the SNPs. GEMMA's CPU time per SNP for this analysis was 1.03 ms
on chromosome 22 and 1.01 ms on chromosome 6 (`g6_lmm4_c`, another trait). It is an
estimate, not a measurement, and it is in no total.

### Threads

The four-thread runs are the default mode. Over the 96 cases they took 1,157 seconds on the
clock, against 2,005 for the default mode on one thread and 8,366 for GEMMA, with 27% more
CPU time than on one thread (the one-thread lane was run before the restart of the
machine and the four-thread runs after it, see "What was not even"; the day before, on
one machine state, it was 12% more). Where threads help little:

* **The whole genome.** `gg_lmm1` takes 134 seconds with four threads and 186 with one:
  reading 6.7 million SNPs from the fileset and writing as many rows run on one thread.
* **Batches.** `g22_batch40` 276 seconds against 424; `gb_batch20` 44 against 48, with
  nearly twice the CPU time (92 against 48 CPU seconds). In that case the genotypes are
  read from a gzip file on one thread, and many SNPs go GEMMA's own route, in their turn
  ([IMPROVED_MODE.md](IMPROVED_MODE.md#where-a-test-is-ill-posed)). Four threads are not
  worth their CPU time there.
* **`-eigen`** runs on one thread.

The exact mode on four threads was not run on the public data; it was on the simulated
cohorts below.

### Scaling

**On the public data: more SNPs, 449 people.** The cost of every analysis grows in
proportion to the number of SNPs, in both programs. CPU seconds on one thread:

| Analysis | SNPs | GEMMA | `-exact` | default | per million SNPs: GEMMA, default |
|---|---:|---:|---:|---:|---:|
| `-gk 1` | 183,388 | 4.2 | 3.2 | 3.0 | 23, 16 |
| `-gk 1` | 786,418 | 18.3 | 13.3 | 12.8 | 23, 16 |
| `-gk 1` | 6,671,528 | 141 | 113 | 110 | 21, 16 |
| `-lmm 1` | 183,388 | 20.6 | 11.5 | 5.6 | 112, 31 |
| `-lmm 1` | 6,671,528 | 692 | 295 | 186 | 104, 28 |
| `-lmm 4`, six covariates | 183,388 | 189 | 72.1 | 18.6 | 1,029, 102 |
| `-lmm 4`, six covariates | 6,671,528 | about 6,860, **an estimate** | 2,047 | 568 | (GEMMA's is the estimate), 85 |

The cases are `g22_gk1`, `g6_gk1`, `gg_gk1`, `g22_lmm1`, `gg_lmm1`, `g22_lmm4_c` and
`gg_lmm4_c`. Peak memory on the whole genome is in "The hard cases": it grows with the
SNPs in both programs, and for `-lm` and `-gk` gemma_fast's is above GEMMA's.

**More people.** The public data have two sizes, 449 people and 1,940 mice, on different
SNPs, which is no ladder. What follows is therefore from simulated cohorts, made by the
committed script from the seeds of `validation/synthetic/scaling_cohorts.tsv` (two populations
and families, three traits, two covariates and an intercept; `make_bench_data.py`, whose
header says what it does not simulate). The two ladders vary the people and the SNPs and
nothing else: the share of missing genotypes, the frequencies and the share of relatives
are those of the script in every cohort. **Every
number from here to the end of this section is from simulated data.** Each command was run
once; the one-thread runs of the three programs ran side by side on a machine that did
nothing else, the four-thread runs one at a time. Every run was also compared
([VALIDATION.md](VALIDATION.md#simulated-cohorts)): the exact mode wrote GEMMA's bytes in
all 32 cases, on one thread and on four.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/scaling-cpu-dark.svg">
  <img alt="Simulated cohorts: CPU seconds on one thread of GEMMA, gemma_fast -exact and gemma_fast in its default mode against simulated people and simulated SNPs, for four analyses; the numbers are those of the tables below" src="img/scaling-cpu-light.svg" width="760">
</picture>

<sub>Simulated data. CPU seconds (user plus system) on one thread; both axes on a log
scale; each point is one command, run once, and an open circle is a simulated cohort (all
are). Left column: 500 to 8,000 simulated people with 20,000 SNPs; right column: 20,000 to
160,000 simulated SNPs with 1,000 people; one row per analysis. Grey GEMMA 0.98.5, light
blue gemma_fast with `-exact`, blue gemma_fast in its default mode; the last value of each
line is written beside it.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/scaling-wall4-dark.svg">
  <img alt="Simulated cohorts: seconds on the clock of GEMMA on one thread and of gemma_fast on four threads, with -exact and in its default mode, against simulated people and simulated SNPs, for four analyses; the numbers are those of the tables below" src="img/scaling-wall4-light.svg" width="760">
</picture>

<sub>Simulated data. Seconds on the clock; both axes on a log scale; each point is one
command, run once. Grey GEMMA 0.98.5 on one thread (the GEMMA whose bytes these
are; GEMMA with several threads was not measured), light blue gemma_fast with `-exact`
on four threads, blue gemma_fast in its default mode on four threads. The
four-thread runs were made one at a time; GEMMA's ran beside two other one-thread runs.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/scaling-memory-dark.svg">
  <img alt="Simulated cohorts: peak memory in MB on one thread of GEMMA and of gemma_fast in its default mode against simulated people and simulated SNPs, for four analyses; the numbers are those of the tables below" src="img/scaling-memory-light.svg" width="760">
</picture>

<sub>Simulated data. Peak resident memory in MB on one thread; both axes on a log scale;
each point is one command, run once. Grey GEMMA 0.98.5, blue gemma_fast in its default
mode. A panel spans at least a factor of ten, so that a small difference is not drawn
large.</sub>

The charts are drawn by `validation/bench/plot_bench.py`, the reference chart script of the
port-tool skill, from the tables that `validation/bench/chart_tables.py` writes to
`docs/results/charts` out of `docs/results/public/times.tsv` and
`docs/results/scaling/times.tsv`; nothing is run for them
([how to draw them again](#running-it-again)).

#### Simulated cohorts: more people

All numbers of this subsection are from simulated data: 20,000 SNPs, 500 to 8,000 people.

**Simulated: `-lmm 4`, one trait, two covariates**

| People (simulated) | GEMMA: CPU s | `-exact`: CPU s | default: CPU s | GEMMA's CPU over default's | default, four threads: clock s (CPU s) | `-exact`, four threads: clock s (CPU s) | peak MB: GEMMA, default |
|---|---:|---:|---:|---:|---:|---:|---:|
| 500 | 17.1 | 8.6 | 2.5 | 6.98 | 1.1 (2.7) | 2.5 (8.2) | 173, 37 |
| 1,000 | 40.3 | 19.0 | 6.0 | 6.65 | 2.5 (5.8) | 5.8 (18.8) | 335, 58 |
| 2,000 | 83.7 | 50.4 | 15.6 | 5.38 | 8.1 (17.2) | 14.6 (43.6) | 686, 118 |
| 4,000 | 215 | 110 | 52.1 | 4.13 | 32.8 (56.4) | 42.2 (99.2) | 1,474, 368 |
| 8,000 | 454 | 343 | 246 | 1.85 | 175 (255) | 199 (344) | 3,408, 1,442 |

**Simulated: `-gk 1`**

| People (simulated) | GEMMA: CPU s | `-exact`: CPU s | default: CPU s | GEMMA's CPU over default's | default, four threads: clock s (CPU s) | `-exact`, four threads: clock s (CPU s) | peak MB: GEMMA, default |
|---|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.7 | 0.6 | 0.6 | 1.15 | 0.4 (0.6) | 0.4 (0.6) | 88, 90 |
| 1,000 | 2.0 | 2.2 | 2.0 | 1.02 | 1.3 (2.0) | 1.4 (2.0) | 172, 175 |
| 2,000 | 8.1 | 7.9 | 6.9 | 1.18 | 4.4 (7.1) | 4.1 (6.5) | 349, 363 |
| 4,000 | 25.3 | 27.4 | 28.0 | 0.90 | 15.5 (25.2) | 14.7 (23.0) | 751, 807 |
| 8,000 | 86.9 | 97.2 | 101 | 0.86 | 58.7 (92.0) | 57.0 (89.7) | 1,736, 1,970 |

**Simulated: `-lmm 4`, two traits, every fifth SNP**

| People (simulated) | GEMMA: CPU s | `-exact`: CPU s | default: CPU s | GEMMA's CPU over default's | default, four threads: clock s (CPU s) | `-exact`, four threads: clock s (CPU s) | peak MB: GEMMA, default |
|---|---:|---:|---:|---:|---:|---:|---:|
| 500 | 6.5 | 8.2 | 8.1 | 0.80 | 2.4 (8.2) | 2.3 (7.9) | 111, 45 |
| 1,000 | 10.3 | 12.1 | 11.6 | 0.89 | 3.8 (12.2) | 3.6 (11.6) | 215, 82 |
| 2,000 | 22.5 | 24.7 | 26.8 | 0.84 | 9.4 (26.4) | 9.0 (25.2) | 445, 167 |
| 4,000 | 47.3 | 61.0 | 63.1 | 0.75 | 30.2 (60.4) | 29.4 (58.6) | 993, 376 |
| 8,000 | 165 | 192 | 206 | 0.80 | 159 (207) | 151 (195) | 2,434, 1,431 |

**Simulated: `-lm 4`**

| People (simulated) | GEMMA: CPU s | `-exact`: CPU s | default: CPU s | GEMMA's CPU over default's | default, four threads: clock s (CPU s) | `-exact`, four threads: clock s (CPU s) | peak MB: GEMMA, default |
|---|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.4 | 0.3 | 0.3 | 1.36 | 0.2 (0.3) | 0.2 (0.3) | 37, 37 |
| 1,000 | 0.6 | 0.6 | 0.4 | 1.45 | 0.3 (0.5) | 0.3 (0.4) | 37, 37 |
| 2,000 | 1.1 | 0.8 | 1.2 | 0.95 | 0.5 (0.8) | 0.5 (0.8) | 37, 37 |
| 4,000 | 2.0 | 1.6 | 1.5 | 1.31 | 0.9 (1.4) | 0.9 (1.4) | 37, 37 |
| 8,000 | 3.7 | 2.9 | 3.2 | 1.17 | 1.9 (2.8) | 1.8 (2.8) | 37, 54 |

#### Simulated cohorts: more SNPs

All numbers of this subsection are from simulated data: 1,000 people, 20,000 to 160,000 SNPs (the first row is the cohort of 1,000 people above).

**Simulated: `-lmm 4`, one trait, two covariates**

| SNPs (simulated) | GEMMA: CPU s | `-exact`: CPU s | default: CPU s | GEMMA's CPU over default's | default, four threads: clock s (CPU s) | `-exact`, four threads: clock s (CPU s) | peak MB: GEMMA, default |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20,000 | 40.3 | 19.0 | 6.0 | 6.65 | 2.5 (5.8) | 5.8 (18.8) | 335, 58 |
| 40,000 | 71.5 | 35.6 | 8.5 | 8.39 | 4.2 (10.3) | 10.3 (34.3) | 347, 67 |
| 80,000 | 153 | 75.8 | 19.2 | 7.98 | 8.9 (23.6) | 21.6 (74.4) | 369, 81 |
| 160,000 | 323 | 160 | 42.3 | 7.64 | 17.6 (49.0) | 45.9 (161) | 411, 114 |

**Simulated: `-gk 1`**

| SNPs (simulated) | GEMMA: CPU s | `-exact`: CPU s | default: CPU s | GEMMA's CPU over default's | default, four threads: clock s (CPU s) | `-exact`, four threads: clock s (CPU s) | peak MB: GEMMA, default |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20,000 | 2.0 | 2.2 | 2.0 | 1.02 | 1.3 (2.0) | 1.4 (2.0) | 172, 175 |
| 40,000 | 3.6 | 2.9 | 3.2 | 1.10 | 1.9 (3.1) | 1.7 (2.9) | 176, 181 |
| 80,000 | 6.3 | 5.5 | 5.3 | 1.20 | 3.4 (5.9) | 3.1 (5.4) | 183, 192 |
| 160,000 | 14.4 | 11.4 | 10.9 | 1.32 | 5.8 (10.7) | 5.6 (10.0) | 199, 214 |

**Simulated: `-lmm 4`, two traits, every fifth SNP**

| SNPs (simulated) | GEMMA: CPU s | `-exact`: CPU s | default: CPU s | GEMMA's CPU over default's | default, four threads: clock s (CPU s) | `-exact`, four threads: clock s (CPU s) | peak MB: GEMMA, default |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20,000 | 10.3 | 12.1 | 11.6 | 0.89 | 3.8 (12.2) | 3.6 (11.6) | 215, 82 |
| 40,000 | 21.8 | 26.9 | 26.3 | 0.83 | 8.5 (30.7) | 8.2 (29.5) | 254, 150 |
| 80,000 | 36.0 | 39.3 | 40.3 | 0.89 | 13.2 (44.6) | 11.8 (40.1) | 333, 286 |
| 160,000 | 95.3 | 126 | 120 | 0.80 | 36.1 (137) | 32.7 (124) | 393, 373 |

**Simulated: `-lm 4`**

| SNPs (simulated) | GEMMA: CPU s | `-exact`: CPU s | default: CPU s | GEMMA's CPU over default's | default, four threads: clock s (CPU s) | `-exact`, four threads: clock s (CPU s) | peak MB: GEMMA, default |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20,000 | 0.6 | 0.6 | 0.4 | 1.45 | 0.3 (0.5) | 0.3 (0.4) | 37, 37 |
| 40,000 | 1.1 | 0.9 | 0.8 | 1.41 | 0.6 (0.9) | 0.6 (0.9) | 37, 37 |
| 80,000 | 2.7 | 1.5 | 1.9 | 1.43 | 1.1 (1.8) | 1.1 (1.7) | 48, 58 |
| 160,000 | 4.8 | 3.7 | 3.4 | 1.42 | 2.4 (3.6) | 2.3 (3.6) | 90, 112 |

What the simulated cohorts show (run again on 16 December 2026, after the default mode's
own relationship matrix was removed; the machine was slower that day than on the day of
the first run, for GEMMA as for gemma_fast, by 10 to 20%):

* **The tests of one trait: the gain shrinks with the people.** At 20,000 simulated SNPs
  the default mode needs 7.0 times less CPU time than GEMMA with 500 people, 6.7 times
  with 1,000, 5.4 times with 2,000, 4.1 times with 4,000 and 1.9 times with 8,000
  (`-exact`: 2.0, 2.1, 1.7, 2.0, 1.3). The gain is in the per-SNP optimisation. The
  eigendecomposition of the relationship matrix, whose cost grows with the cube of the
  people and not with the SNPs, is the same work in both programs, and with 20,000 SNPs it
  takes a growing share of the run (where the time goes was not profiled at these sizes).
  With more SNPs at the same people the gain holds: 6.7 to 8.4 times from 20,000 to
  160,000 simulated SNPs at 1,000 people.
* **The relationship matrix** is the same code in both modes, and costs about what GEMMA's
  costs: GEMMA's CPU time is 0.86 to 1.18 of gemma_fast's over the ladder of people (0.86
  and 0.90 at 8,000 and 4,000 simulated people, where GEMMA is the cheaper), and 1.02 to
  1.32 with more SNPs at 1,000 people. The two columns of gemma_fast differ by up to 15%
  in single rows, which is one run each on a virtual machine. Four threads against GEMMA's
  one bring 1.5 to 1.6 times on the clock at 4,000 and 8,000 simulated people.
* **Two traits together** need more CPU time than GEMMA at every simulated size: GEMMA's
  is 0.75 to 0.89 of the default mode's. Four threads finish 1.6 to 2.7 times sooner than
  GEMMA's one, except at 8,000 simulated people, where 159 seconds on the clock stand
  against GEMMA's 167; the eigendecomposition runs on one thread.
* **Memory.** In the tests of one trait the peak is 0.17 to 0.42 of GEMMA's on the simulated
  cohorts (1,442 against 3,408 MB with 8,000 people), because the genotypes are rotated in
  pieces. For `-gk 1` it is GEMMA's up to 2,000 simulated people and 1.07 to 1.13 times
  GEMMA's at 4,000 and 8,000.
* **Threads at 8,000 simulated people** bring little for the tests of one trait as well
  (175 seconds on the clock against 246 CPU seconds on one thread).

Nothing was run with more than 8,000 people. From these numbers no gain over GEMMA can be
promised there for a run of few SNPs; for a genome of SNPs the per-SNP part dominates
again, and that was not measured at such a size.

## Where GEMMA is as good or better

GEMMA here is GEMMA 0.98.5 on one thread with the Haswell kernels. Its static binary can use
several threads in its matrix products; that was not measured.

* **The tests of several traits on one thread.** On the public data GEMMA needs 0.82 (mice)
  and 0.92 (people) of gemma_fast's CPU time; in single cases 0.68 to 0.72 (`g22_mv1_n123_c`,
  `m_mv1_n146_c`, `gb_mv4_n1to4_snps22`: three and four traits). On the simulated cohorts of two traits
  0.75 to 0.89. gemma_fast finishes sooner only with threads, at their cost in CPU time.
* **A multivariate run that gemma_fast refuses.** On `g6_mv2_mhc` GEMMA stops with status
  130 after 193 CPU seconds; gemma_fast stops with status 2 after 1,008, at the SNP on which
  GEMMA has no defined result. GEMMA is sooner at saying no, for another reason.
* **The score test alone on the mice.** `m_lmm3` (`-lmm 3`, 12,226 SNPs): GEMMA 2.5 CPU
  seconds, the default mode 3.0, the exact mode 3.1. The test needs no search for lambda,
  which is where the gain of the other tests is.
* **Peak memory on a whole genome.** `-gk` and `-eigen`: GEMMA 1,540 MB, gemma_fast 2,047.
  `-lm`: 3,062 against 3,498 (3,607 on four threads). In small runs of `-lm` and `-eigen`
  gemma_fast's peak is also above GEMMA's (86 against 37 MB, 89 against 64 MB on the mice),
  and for `-gk` on 4,000 and 8,000 simulated people 1.07 to 1.13 times GEMMA's.
* **The relationship matrix with thousands of people.** On simulated cohorts of 4,000 and
  8,000 people GEMMA's CPU time is 0.86 to 0.92 of gemma_fast's, in either mode
  (simulated).
* **The tests of one trait with many people and few SNPs.** The gain shrinks from 7.0 times
  at 500 simulated people to 1.9 times at 8,000 (simulated, 20,000 SNPs).
* **A trait of which the relationship matrix explains nothing.** In `g22_lmm4_s_n50` a
  quarter of the SNPs go GEMMA's own route after the trial, and the default mode needs 23.4
  CPU seconds where the exact mode needs 21.5 (GEMMA: 45.4). The same holds for
  `gb_lmm2_snps22` (2.7 against 2.3; GEMMA 4.2) and for any run with `-region 1` or `2`,
  where most SNPs go GEMMA's route. The default mode is not always
  the cheaper of the two.
* **Threads where the time is not in the tests.** `gb_batch20` on four threads: 44 seconds
  on the clock for 92 CPU seconds, against 48 for 48 on one. The whole genome: 134 seconds
  against 186 (`gg_lmm1`). `-eigen` not at all.
* **One run each.** A difference of a few percent in any row of this document is not
  established.

## Earlier measurements

Three timings of the program beside GEMMA, all taken on 14 December 2026 while the program
was written: simulated data, one machine, one run of each command (the second: two or
three). They came before the benchmark above and are kept for the record; where they and
the benchmark disagree, the benchmark holds. Every number from here on is from simulated
data.

* **The third measurement** ([next section](#a-third-measurement-with-fast_cores-kernels))
  is the current one: gemma_fast with fast_core's new matrix kernels.
* **The first measurement** ([What was run](#what-was-run) to
  [What was left as it is](#what-was-left-as-it-is)) was made before those kernels, with
  the exact port only. Its numbers of gemma_fast no longer hold; it is kept for the record.
* **The second measurement** ([Memory, and many traits in one run](#memory-and-many-traits-in-one-run)),
  of memory and of the batch command, was also made before the new kernels. Its memory
  figures are close to the third's; its CPU times of gemma_fast no longer hold.

In short (third measurement): on one thread gemma_fast needs less CPU time than GEMMA for the
relationship matrix (0.8 times), the tests of one trait (0.13 to 0.16 times in the default
mode) and the linear model (0.5 to 0.7 times), and about as much or more for the tests of two
traits (1.04 and 1.27 times). On four threads against GEMMA's one, every analysis finishes
sooner: the relationship matrix 1.8 and 2.2 times, the tests of one trait 18 and 13 times
(the exact mode 6.8 and 6.1 times), the tests of two traits 3.3 and 2.4 times, the linear
model 2.9 and 2.2 times.

## A third measurement, with fast_core's kernels

Taken after gemma_fast took its matrix products and LAPACK's `dsyev` from fast_core 0.26.0
(fast-genetics/fast_core#33; measured at the commit of that pull request, before its
release). The machine was quiet: one command at a time, nothing else running.

* **What changed against the first measurement.** The first measurement's slowness came
  from fast_core's matrix products, which formed one element of a product at a time (one
  chain of fused multiply-adds per element). fast_core 0.26.0 computes many elements at
  once, with a copy for AVX2 and FMA chosen at run time and a portable one, with the same
  bits as before (its test `tests/v039_fast.rs` holds the new forms to the released ones on
  fresh random input). The rotation of the genotypes and the relationship matrix, which
  were most of the cost, are now cheaper than GEMMA's. The bundled key in the exact mode,
  run three ways (`tests/key.rs`), took 198 s instead of 321 s.
* **The original:** the static binary of GEMMA 0.98.5 on one thread with the Haswell kernels,
  as in the first measurement.
* **gemma_fast:** with `GEMMA_FAST_THREADS=1` (`t1`) and `GEMMA_FAST_THREADS=4` (`t4`), in the
  default mode; and with `t4` in the exact mode (`GEMMA_FAST_EXACT=1`). The exact mode on one
  thread was not timed.
* **The machine:** four cores of an Intel Xeon at 2.30 GHz, as before.
* **The data and the commands:** the two sets and four commands of the first measurement
  (`wide`: 500 people and 200,000 SNPs; `tall`: 2,000 people and 50,000 SNPs; `-gk 1`;
  `-lmm 4` with one trait and the covariates; `-lmm 4 -n 1 2` on the SNPs of `snps_mv`;
  `-lm 4`). The tests, in every program and mode, read the matrix GEMMA wrote
  (`out_gemma/gk.cXX.txt`).
* **How:** `PROGRAMS="gemma t1 t4" bash validation/bench/run_bench.sh ...` for GEMMA and the
  default mode, then `GEMMA_FAST_EXACT=1 PROGRAMS="t4"` for the exact mode (see
  [Running it again](#running-it-again)). One run of each.
* **Compared:** every `.cXX.txt` and `.assoc.txt` with GEMMA's, with `cmp`. The exact mode:
  all GEMMA's bytes. The default mode: GEMMA's bytes for two traits, the linear model and the
  relationship matrix of `wide`; the tests of one trait differ in the last digits, as the
  default mode does by design ([IMPROVED_MODE.md](IMPROVED_MODE.md)), and so does the
  relationship matrix of `tall`, whose last block of 20,000 SNPs is not full (`kin_sym`).
* **What no longer holds.** `kin_sym`, the default mode's own product for the relationship
  matrix, was removed on 16 December 2026 ([IMPROVED_MODE.md](IMPROVED_MODE.md#the-relationship-matrix-is-not-changed)):
  the rows "default mode" of the column `-gk 1` below, the row "bytes of the default mode"
  for it, and the 16 % and 29 % further down are of that change and are not what the
  program does now. `-gk` is now the same code in both modes, GEMMA's bytes; its current
  cost is in the benchmark above.

The table as a file: [`validation/bench/third_measurement.tsv`](../validation/bench/third_measurement.tsv).
Each cell: seconds on the clock / CPU seconds / peak memory in MB.

**`wide`: 500 people, 200,000 SNPs** (two traits: 40,000 of them)

| | `-gk 1` | `-lmm 4`, one trait | `-lmm 4`, two traits | `-lm 4` |
|---|---:|---:|---:|---:|
| GEMMA 0.98.5, one thread | 4.67 / 4.67 / 123 | 133.6 / 133.0 / 265 | 41.8 / 41.7 / 249 | 4.27 / 4.27 / 108 |
| gemma_fast, default mode, 1 thread | 3.92 / 3.91 / 140 | 17.3 / 17.2 / 96 | 43.4 / 43.2 / 232 | 2.23 / 2.22 / 116 |
| gemma_fast, default mode, 4 threads | 2.53 / 3.85 / 143 | 7.33 / 18.9 / 105 | 12.7 / 47.2 / 243 | 1.45 / 2.21 / 131 |
| gemma_fast, exact mode, 4 threads | 2.66 / 4.58 / 145 | 19.6 / 67.7 / 104 | 12.4 / 45.6 / 243 | 1.44 / 2.21 / 131 |
| bytes of the default mode | GEMMA's | last digits | GEMMA's | GEMMA's |

**`tall`: 2,000 people, 50,000 SNPs** (two traits: 10,000 of them)

| | `-gk 1` | `-lmm 4`, one trait | `-lmm 4`, two traits | `-lm 4` |
|---|---:|---:|---:|---:|
| GEMMA 0.98.5, one thread | 12.6 / 12.6 / 356 | 153.3 / 152.8 / 702 | 35.9 / 35.7 / 549 | 2.48 / 2.46 / 32 |
| gemma_fast, default mode, 1 thread | 10.3 / 10.3 / 371 | 24.5 / 24.5 / 131 | 45.7 / 45.5 / 357 | 1.70 / 1.69 / 51 |
| gemma_fast, default mode, 4 threads | 5.78 / 10.6 / 374 | 11.6 / 27.5 / 159 | 14.8 / 48.7 / 384 | 1.13 / 1.70 / 55 |
| gemma_fast, exact mode, 4 threads | 6.95 / 14.9 / 384 | 25.1 / 81.9 / 159 | 14.6 / 48.6 / 384 | 1.09 / 1.68 / 55 |
| bytes of the default mode | last digits | last digits | GEMMA's | GEMMA's |

Against GEMMA on its one thread:

| | `wide` | `tall` |
|---|---:|---:|
| `-gk 1`: CPU time, 1 thread | 0.84 times GEMMA's | 0.82 times |
| `-gk 1`: on the clock, 4 threads | 1.8 times faster | 2.2 times faster |
| `-lmm 4`, one trait: CPU time, default mode, 1 thread | 0.13 times (7.7 times less) | 0.16 times (6.3 times less) |
| `-lmm 4`, one trait: on the clock, default mode, 4 threads | 18 times faster | 13 times faster |
| `-lmm 4`, one trait: CPU time, exact mode, 4 threads | 0.51 times | 0.54 times |
| `-lmm 4`, one trait: on the clock, exact mode, 4 threads | 6.8 times faster | 6.1 times faster |
| `-lmm 4`, two traits: CPU time, 1 thread | 1.04 times | 1.27 times |
| `-lmm 4`, two traits: on the clock, 4 threads | 3.3 times faster | 2.4 times faster |
| `-lm 4`: CPU time, 1 thread | 0.52 times | 0.69 times |
| `-lm 4`: on the clock, 4 threads | 2.9 times faster | 2.2 times faster |
| peak memory, 4 threads: `-gk 1`, one trait, two traits, `-lm 4` | 1.16, 0.40, 0.98, 1.21 | 1.05, 0.23, 0.70, 1.72 |

What these say, and what they do not:

* **The tests of one trait** are where the gain is: the rotation of the genotypes no longer
  dominates, and what is left is the search for lambda and the tests, which the default
  mode makes 5 to 7 times cheaper ([IMPROVED_MODE.md](IMPROVED_MODE.md)). In the exact mode
  on four threads the same run needs about half of GEMMA's CPU time and 3.6 and 3.0 times
  the default mode's (67.7 against 18.9 CPU s on `wide`, 81.9 against 27.5 on `tall`).
* **The tests of two traits on one thread are not faster than GEMMA's** (1.04 and 1.27 times
  its CPU time). Their time is in `mph_em`, products of small matrices per SNP and per
  step; the new kernels do little for those. Threads make the run 2.4 to 3.3 times faster
  on the clock. Both modes give GEMMA's bytes there.
* **The relationship matrix** needs a little less CPU time than GEMMA's on one thread, and
  threads give 1.8 and 2.2 times on the clock; the default mode saves 16 % (`wide`) and
  29 % (`tall`) of the exact mode's CPU time on four threads.
* **Memory:** the tests of one trait need a quarter to two fifths of GEMMA's peak; the
  relationship matrix and the linear model a little more than GEMMA's (the linear model
  reads the `.bed` file whole).
* One run of each, on one machine, on simulated data: a difference of a few per cent is
  within the noise.

## What was run

*The first measurement, superseded by the third for the numbers of gemma_fast: it was
taken before fast_core's new kernels, with the exact port only. Kept for the record.*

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
* **The data:** two cohorts from `validation/synthetic/make_bench_data.py` (relatives, two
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

*Of the first measurement: before fast_core's new kernels. The rotation of the genotypes
and the relationship matrix no longer cost what is described here.*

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
  the two a release should be is not settled by a measurement; the released binary is
  built without that flag (`release.yml`), so that it starts on every x86-64 processor.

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
  here. (Done since: fast_core 0.26.0 has them, and the third measurement uses them.)
* **The default build** (above). Not measured again with the new kernels, which choose
  their AVX2 and FMA copy at run time.
* **The multivariate model on one thread:** nothing was saved there; its small matrices are
  still allocated per step.
* **Reading the files, the eigendecomposition and the null model:** one thread.
* **Memory:** in this first measurement, as the plain path, plus one copy of the per-SNP
  work arrays per thread and one block of a product while it is copied: 0.8 to 2.2 times
  GEMMA's peak. The second measurement (next section) has less.

## Memory, and many traits in one run

*The second measurement: before fast_core's new kernels. Its peak memory is close to the
third measurement's; its CPU times of gemma_fast, of one trait and of `batch`, no longer
hold, and `batch` was not timed again.*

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

The tables of the first and second measurements are of the exact port (they were taken
before the default mode existed, and are GEMMA's bytes); the third has both modes. The
comparison below was made before fast_core's new kernels. The default mode ([IMPROVED_MODE.md](IMPROVED_MODE.md))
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
| `-gk 1`, `wide`, four threads: CPU seconds | 124 | 79 (with `kin_sym`, removed since) |
| `-gk 1`, `tall`, four threads: CPU seconds | 616 | 269 (with `kin_sym`, removed since) |

The search for lambda and the tests are 5 to 7 times faster in the default mode. Before the
new kernels the run of one trait as a whole gained only 8 % to 24 % of its CPU time, because
the rotation of the genotypes, the same in both modes, was most of it. With them the
rotation no longer dominates: in the third measurement, on four threads, the default mode
needed 18.9 CPU s where the exact mode needed 67.7 (`wide`), and 27.5 where it needed 81.9
(`tall`). The relationship matrix needed 36 % to 56 %
less CPU time with `kin_sym`, which is removed: `-gk` now costs the same in both modes. The default mode's results differ from the exact mode's in the last digits
only (IMPROVED_MODE.md has every comparison).

## Running it again

The benchmark on public data is the public campaign; its commands, from the downloads on,
are in [VALIDATION.md](VALIDATION.md#running-the-campaign). The tables of this document
are made from its `times.tsv`:

```bash
python3 validation/public/05_tables.py docs/results/public/times.tsv totals
python3 validation/public/05_tables.py docs/results/public/times.tsv cases
```

The charts of this document and of the README are made from the same tables (matplotlib is
needed; nothing is run):

```bash
python3 validation/bench/chart_tables.py                          # docs/results/charts/*.tsv, from the two tables of times
python3 validation/bench/plot_bench.py validation/bench/charts.json   # docs/img/*-light.svg and *-dark.svg
```

The simulated cohorts of "Scaling" (about 1.5 hours here; the data, 0.2 GB, are made in the work
directory and are not committed; with the outputs of five lanes it grows to 7 GB):

```bash
GEMMA=/path/to/gemma-0.98.5 OUT=docs/results/scaling bash validation/bench/scaling.sh WORK gemma,exact,default,default4,exact4
```

The earlier measurements:

```bash
python3 validation/synthetic/make_bench_data.py DATA wide 500 200000 12
python3 validation/synthetic/make_bench_data.py DATA tall 2000 50000 11
GEMMA=/path/to/gemma-0.98.5 GEMMA_FAST=target/release/gemma_fast \
    bash validation/bench/run_bench.sh DATA wide WORK_wide      # writes WORK_wide/times.tsv and compare.txt
```

The third measurement is `PROGRAMS="gemma t1 t4"` (GEMMA and the default mode), then, in a
work directory that holds GEMMA's `out_gemma/gk.cXX.txt` (the tests read it),
`GEMMA_FAST_EXACT=1 PROGRAMS="t4"` (the exact mode). The columns `mode` and `bytes` of
`third_measurement.tsv` come from those settings and from `compare.txt`.

The data are made outside the repository and are not committed (0.2 GB). `PROGRAMS` and
`ANALYSES` choose a part; `PROGRAMS="... fma"` with `GEMMA_FAST_FMA=<the second build>` adds
the last row of the first measurement. The whole of the first measurement took about two
hours here, most of it the plain path.
