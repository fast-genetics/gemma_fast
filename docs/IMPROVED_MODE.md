# The default mode of gemma_fast

gemma_fast has two modes.

* **The default mode** reaches GEMMA's answer by faster routes. The method is GEMMA's: the
  same grid of lambdas, the same solvers with the same tolerances, the same tests, the same
  places where GEMMA warns, stops, or carries a value from one SNP to the next. What changes
  is the order in which some sums are formed, so the last digits of some numbers can differ
  from GEMMA's. No test, count, filter, row, `nan`, exit status or chosen optimum differs
  for that reason: where such an outcome hangs on the last bits of GEMMA's sums, the default
  mode computes that SNP by GEMMA's own route ("Where a test is ill-posed"). The default
  mode also corrects seven errors of GEMMA ("The corrections").
* **The exact mode** is GEMMA 0.98.5's bytes, as before: `-exact` anywhere on the command
  line (not an option of GEMMA 0.98.5, which answers it with "unrecognized option"), or the
  environment variable `GEMMA_FAST_EXACT=1` (set, and neither empty nor `0`) for scripts
  that build GEMMA's command lines. Use it to reproduce an analysis made with GEMMA.

Each change has a name; `gemma_fast changes` lists them, and `GEMMA_FAST_OFF=name[,name]`
turns some off (a name that is not a change stops the program with status 2). The log of a
run in the default mode has one more line, after the lines on the build:

```
## gemma_fast mode  = default, GEMMA's method by faster routes (changes on: lmm_sums, lmm_logdet, kin_sym; -exact or GEMMA_FAST_EXACT=1 gives GEMMA's numbers)
```

(The line names every change that is on, the corrections too.) Every other line of the log,
standard output, standard error and the exit status are those of the exact mode, unless a
correction acted in the run: then the log and standard error say so (see "The corrections").

The order of every new sum is fixed by the program, not by the processor or the threads: the
default mode writes the same bytes on the plain path (`GEMMA_FAST_PLAIN=1`), on one thread
and on four, with and without the vector instructions, and on every run.

## The changes

### `lmm_sums`: the sums of the tests of one trait

**Where:** `-lmm 1` to `4` with one trait, PLINK and BIMBAM input (`src/improved/lmm1.rs`).

**What GEMMA does.** For every SNP, GEMMA searches lambda on a grid of 10 intervals on a log
scale between `l_min` and `l_max`, with Brent's method and Newton's method in the intervals
where the first derivative changes sign. Every evaluation of the likelihood or of a
derivative at a lambda builds `Pab`, `PPab` and `PPPab` from the table `Uab` (the products
`u_a u_b` of the rotated covariates, SNP and phenotype, one row per person). Their first
rows are sums over people, `sum_i h_i^k u_a,i u_b,i` with `h_i = 1 / (1 + lambda e_i)`; GEMMA
forms each with a `ddot` over a column of `Uab`, which is stored by rows, so each term is a
load from another cache line, and it forms them again at every evaluation, also where the
same lambda was met before (the ends of the grid's intervals are met by every SNP).

**What the default mode does.** The same quantities, summed in another order:

* the columns `u_a u_b` (the same products, with GEMMA's bits) are stored person after
  person, and all sums one lambda needs are formed in one pass over them, in four lanes with
  fused multiply-adds (element `i` in lane `i % 4`, the lanes folded as
  `(l0 + l1) + (l2 + l3)`; an AVX2 form and a portable form with the same operations);
* at the lambdas every SNP meets (the 11 points of the grid, `l_min`, `l_max`, the null
  model's lambda), `h`, `h^2`, their sums, the log-determinant and the sums over the columns
  without the SNP are computed once per block of SNPs; per SNP only the `c + 2` columns with
  the SNP are summed;
* the sums at the last few lambdas a SNP's search met are kept, so that the likelihood and
  its derivatives at one lambda are formed from one pass.

From these sums the recursion to `PPPab` and every formula after it are GEMMA's, operation
for operation.

**Why the numbers stay close.** Each sum is the same sum of the same terms, rounded in
another order: the two differ by a few units in the last place of the largest term. lambda
is the result of a search that stops when Newton's step is below a relative 1e-5 (GSL's
`test_delta`), so a difference in the last bits of a derivative can make the search stop one
step sooner or later; lambda then moves within that tolerance, and the likelihood, which is
flat at its maximum, by far less. beta, its standard error and the p-values follow lambda.

### `lmm_logdet`: the log-determinant as one logarithm

**Where:** with `lmm_sums` (it has no effect without it).

**What GEMMA does.** `sum_i log|1 + lambda e_i|`, n logarithms per evaluation of the
likelihood.

**What the default mode does.** The logarithm of the product of the `|1 + lambda e_i|`,
kept in range by moving the binary exponent into an integer after every factor (four lanes):
one logarithm per evaluation. Where a factor is 0, not finite or subnormal, the sum of
logarithms is taken instead, so that infinities and NaN come out as in GEMMA. The product is
exact but for one rounding per factor; the sum rounds once per term: the two differ in the
last digits of the log-likelihood (below 1e-12 relative in every run measured).

### `kin_sym`: the relationship matrix by its upper triangle

**Where:** `-gk 1` and `-gk 2`, PLINK and BIMBAM input (`src/improved/kin.rs`).

**What GEMMA does.** For each block of up to 20,000 SNPs, one product `X X'` of the whole
block: all n x n elements, and over all 20,000 columns, the empty ones of the last block
included.

**What the default mode does.** Only the 128 x 128 tiles on and above the diagonal, over the
columns of the block that hold a SNP; the rest of the matrix is their mirror (an element and
its mirror are the same sum of the same products, so the mirror is what GEMMA's product has
there). Each element is a sum of the same terms as in GEMMA's product. Where a block is full
(20,000 SNPs) the sums are also grouped as GEMMA's, and the files are GEMMA's bytes. Where the
last block holds fewer SNPs, GEMMA's product still runs over all 20,000 columns (the empty
ones add zeros), and the matrix kernel splits the inner dimension into blocks whose last ones
depend on its length: over the filled columns only, the terms are grouped into other partial
sums, and the last bits of an element can differ. In a cohort of 2,000 people and 50,000 SNPs
(the last block of 10,000) 16 of the 4 million printed elements differ, each in its tenth
significant digit (at most 1.0e-10, 1.9e-10 of the largest element); the bound in
`tests/modes.rs` is 2e-9 of the largest element. In the key, in a cohort of 500 people and
200,000 SNPs and in one of 1,000 people and 20,000 SNPs, no element differs.

A mixed model run on a matrix made in the default mode gives the numbers of that matrix: use
a matrix made with `-exact` to reproduce GEMMA's tests to the last digit.

## The corrections

Seven changes of the default mode are not speed-ups: each puts right an error of GEMMA, at
the one place where GEMMA slips, and leaves every run in which the error does not occur as
it was. `gemma_fast changes` marks them as corrections. Each is described in
[GEMMA_NOTES.md](GEMMA_NOTES.md) under the number given, with GEMMA's source lines, an
example and the test that shows it.

| Name | What GEMMA does | What the default mode does | Runs of the key it changes (of 107) |
|---|---|---|---:|
| `failed_fit` (5.3) | PLINK files: a SNP whose restricted likelihood is not a number keeps the `beta` and `se` (`-lmm 1`) or the `p_wald` (`-lmm 4`) of the SNP before | `nan` in those fields | 0 |
| `sqrt_negative` (5.4) | the root of the absolute value of a negative variance | `nan` for a variance of -0.001 or less | 1: `lmm4_tiny_n2`, `se(pve)` of the null model in the log and on standard output |
| `gsl_handler` (5.5) | after a search of Brent's that ran out of steps, errors of GSL are ignored for the rest of the run | such an error stops the run, as it does before | 0 |
| `bed_truncated` (3.1) | a `.bed` file that was cut short is read as far as it goes, the rest decoded from its last byte | the run stops with status 2 and the two sizes | 0 |
| `last_line` (3.4) | the last SNP of a BIMBAM genotype file without a final newline is left out | it is read | 0 |
| `na_cr` (3.2) | a carriage return stays in the last field of a line: `NA` there is the genotype 0, a name another name | the line is read without it | 0 |
| `lmm_multiple_20000` (5.2) | the mixed model on BIMBAM files stops when the number of analysed SNPs is a multiple of 20,000 or 0 | the empty last block is skipped and the table is written | 0 |

A run in which a correction changed what is written has one line per correction in its log
(`## gemma_fast <name> = <text>`, after the line of the mode) and on standard error
(`gemma_fast: <name>: <text>`), with a count where there is one. A run that a correction
stops has the line on standard error (`bed_truncated`: no log, as for every stop with status
2; `gsl_handler`: after GSL's message). In `gemma_fast batch` the lines are in the log of the
job; a job that stops has no log, and its message in the table of jobs is GEMMA's (or the
`bed_truncated` line).

The counts are those of `tests/modes.rs` on the key, which is synthetic and holds no file
with Windows line ends, no cut `.bed` file and no BIMBAM run of 20,000 SNPs (GEMMA writes
nothing there, so there was nothing to store). They say that the corrections leave ordinary
runs alone, not how often real data meet them: no public data have been run.

## What was measured

### The bundled key, both modes

`tests/modes.rs` runs all 107 cases of the key in both modes, with every number of
`.assoc.txt` written with 17 digits after the point (`GEMMA_FAST_TEST_DIGITS=17`, a switch
for this comparison only; the numbers below are with the rule of "Where a test is
ill-posed", which sends 20 of the key's tests of a SNP GEMMA's own route), and requires: the same exit status, standard output, standard
error and every other file byte for byte, but for the lines of a correction that acted and
the fields it names (`CORRECTED` in the test: one case, `lmm4_tiny_n2`, where
`sqrt_negative` makes `se(pve)` of the null model `nan`; a case that a correction changes
and that is not listed there fails the test); the same log but for the line of the mode; in
`.assoc.txt` the same header, rows, non-numeric fields, `nan` and infinite values, every
p-value on the same side of 5e-8 and of 0.05, and every number within the bound of its
column. Result (all three changes on):

| Column | Numbers | Differ at 17 digits | Largest relative difference | Bound in the test |
|---|---:|---:|---:|---:|
| `beta` (relative to `se`) | 94,103 | 67,584 | 3.0e-11 | 1e-5 |
| `se` | 94,103 | 54,935 | 1.7e-11 | 1e-5 |
| `logl_H1` | 70,646 | 19,828 | 9.3e-13 | 1e-9 |
| `l_remle` | 70,300 | 21,454 | 3.3e-6 | 1e-4 |
| `l_mle` | 49,396 | 19,946 | 1.1e-6 | 1e-4 |
| `p_wald` | 117,213 | 29,631 | 1.9e-11 | 1e-4 |
| `p_lrt` | 95,856 | 15,069 | 3.6e-10 | 1e-4 |
| `p_score` | 95,510 | 43,440 | 2.8e-11 | 1e-4 |
| every other column, the relationship matrices, the eigendecompositions, the multivariate model, the linear model | | 0 | 0 | 0 |

37 of the 107 cases have an `.assoc.txt` that differs at 17 digits. With GEMMA's six digits
3 cases differ, and only in lambda: 18 values of `l_mle` and 15 of `l_remle`. No discrete
difference: no p-value crosses 5e-8 or 0.05, no row, SNP,
`nan` or status differs, and no lambda differs by more than the search's tolerance (a
different optimum would show as a difference of order 1 there). The largest differences of
lambda are at values near `l_min` (1e-5), where the likelihood is nearly flat in lambda.

Each change alone (`GEMMA_FAST_MODES_OFF`): `lmm_sums` without `lmm_logdet` gives the same
counts but for `logl_H1` (19,925 numbers differ, largest 9.2e-13) and `p_lrt` (15,169,
largest 4.8e-10); `lmm_logdet` on top of it moves those two columns within the same bounds.
`kin_sym` changes nothing in the key: every relationship matrix of the key, and the
eigendecompositions and tests that read them, are the same bytes in both modes.

### Simulated cohorts

Cohorts from `validation/bench/make_bench_data.py` (relatives, two populations, three
traits, three covariates, 0.5 % of the genotypes missing; generated, not stored): `-lmm 4`
with the first trait and the covariates on the matrix GEMMA wrote, both modes, 17 digits.
Largest relative difference per column (here relative to the value itself, `beta` too):

| Cohort | SNPs | Differ at 6 digits | `beta` | `se` | `logl_H1` | `l_remle` | `l_mle` | `p_wald` | `p_lrt` | `p_score` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 people (`wide`, seed 12) | 200,000 | 5 rows: `l_remle` 4, `p_lrt` 1 | 8.2e-9 | 3.0e-11 | 2.6e-15 | 1.6e-6 | 2.6e-8 | 1.0e-9 | 6.7e-9 | 8.3e-13 |
| 2,000 people (`tall`, seed 11) | 50,000 | 9 rows: `beta` 1, `p_wald` 1, `p_lrt` 7 | 1.2e-8 | 1.2e-13 | 3.8e-15 | 5.5e-13 | 5.3e-13 | 2.0e-11 | 2.7e-8 | 3.9e-12 |
| 1,000 people (seed 7) | 20,000 | 1 row: `p_lrt` | | | | | | | | |

(The third cohort was compared at six digits only. The first two were measured before the
rule of "Where a test is ill-posed"; the third again with it: the same one row, and none of
its 20,000 SNPs goes GEMMA's route.) No discrete difference in any of them: the
same rows, no `nan` on one side only, no p-value across 5e-8 or 0.05, no lambda that moved
by more than the search's tolerance. The largest relative differences of `beta` and `p_lrt`
are where the value itself is near 0 (`beta`) or the likelihood ratio is near 0 (`p_lrt`
near 1), where a difference of 1e-12 in the log-likelihood is a relative difference of
1e-8 in the p-value.

The relationship matrices of `-gk 1`: the same bytes for 500 people (10 full blocks) and
for 1,000 people (one full block); 16 elements of 4 million differ in the tenth digit for
2,000 people (two full blocks and one of 10,000 SNPs), see `kin_sym`.

## Speed

Indicative only: one machine with four cores, while other builds and tests ran on it (the
load was 6 to 12 on four cores), so the times on the clock say little; CPU seconds and the
time GEMMA's log gives to the search are what is compared. Every run gave the files above.

| Run | Exact mode | Default mode |
|---|---:|---:|
| `-lmm 4`, 1,000 people, 20,000 SNPs, one thread, two runs each: CPU seconds | 115.0, 113.7 | 100.8, 100.6 |
| the same, the search for lambda and the tests (GEMMA's "time on optimization") | 16.1 s, 16.1 s | 2.28 s, 2.25 s |
| the same with `lmm_logdet` off | | 2.39 s |
| `-lmm 4`, 500 people, 200,000 SNPs, four threads: CPU seconds | 231 | 175 |
| the same, "time on optimization" | 86.0 s | 13.2 s |
| `-lmm 4`, 2,000 people, 50,000 SNPs, four threads: CPU seconds | 716 | 661 |
| the same, "time on optimization" | 65.4 s | 12.7 s |
| `-gk 1`, 500 people, 200,000 SNPs, four threads: CPU seconds | 124 | 79 |
| `-gk 1`, 2,000 people, 50,000 SNPs, four threads: CPU seconds | 616 | 269 |

The search for lambda and the tests take 5 to 7 times less time. In this table, made before
fast_core's new matrix kernels, the whole run of one trait gained less (12 % of the CPU time
at 1,000 people, 24 % at 500, 8 % at 2,000), because most of it went to the rotation of the
genotypes (`U' X`), which both modes compute alike. With those kernels (fast_core 0.24.0,
the same bits) the rotation no longer dominates, and the gain of the whole run is close to
that of the search: in the third measurement ([BENCHMARKS.md](BENCHMARKS.md)), on four
threads, the default mode needed 18.9 CPU s where the exact mode needed 67.7 (500 people,
200,000 SNPs), and 27.5 where it needed 81.9 (2,000 people, 50,000 SNPs).
The relationship matrix needed 36 % to 56 % less CPU time before the new kernels (16 % and
29 % in the third measurement, on four threads): half the tiles, and no product over
the empty columns of the last block (which for 50,000 SNPs is half of the last block).
`lmm_logdet` is worth about 5 % of the search.

## Where a test is ill-posed

**What was found.** With `-r2 1 -maf 0 -miss 1 -notsnp` GEMMA tests a SNP that is a linear
combination of the covariates (a SNP without variation beside the intercept, a SNP that is
itself a column of the covariate file). Its test is 0/0: sums that should cancel leave a few
last bits, and what follows hangs on them. In some runs GSL meets a value that is not finite
and GEMMA stops with status 130; in others the row is written, with `nan`, with numbers
without meaning, or (PLINK input) with the values of the SNP before. `lmm_sums` forms the
same sums in another order, so its last bits are others, and until the rule below the two
modes ended differently on such input. Measured before the rule, on the cohorts of
`tests/common/cohort.rs` with the seeds 1000 to 1029 (83 people, 700 SNPs, 23 traits each,
`-lmm 1` and `-lmm 4` with the covariate file and these filters, PLINK and BIMBAM input:
2,760 runs per mode, the exact mode against the default mode with the corrections off): both
modes ended with status 0 in 2,084 runs and both with 130 in 220, the exact mode alone with
130 in 264, the default mode alone with 130 in 192; in all, 919 runs differed in something
discrete (the status, standard error, a `nan`, a row). An earlier count on 30 other cohorts
(PLINK input only, 1,380 runs) gave 84 and 102 runs with one mode alone at 130.

An exit status, a warning and whether a table is written are discrete results, and a
speed-up may not change one. So the speed-up no longer computes such a SNP.

**The rule.** In the tests of one trait every SNP is first computed by the default mode's
route as a trial, which writes nothing and changes nothing. The trial's result is the SNP's
only if all of this holds:

1. **Pivots.** `Pab` at a lambda is built by eliminating the covariates, then the SNP, then
   the phenotype, one after the other. For each of them, what is left of its weighted sum of
   squares after the ones before it (its pivot, `Pab[a-1][(a,a)]`) is above 1e-8 times that
   sum itself (`Pab[0][(a,a)]`), and both are finite. This is tested at every lambda at
   which the tests of the SNP form `Pab`: every point of the grid, every iterate of the
   searches, the null model's lambda. A SNP, a covariate or a phenotype that is a
   combination of the ones before it leaves a pivot of the order of 1e-16 of its sum.
2. **Finite values.** Every value of a likelihood and of a first or second derivative, and
   every result (`beta`, `se`, the lambdas, `logl_H1`, the p-values) is finite.
3. **The sign at the grid.** At each of the 11 points of the grid, the first derivative of
   the likelihood, the difference of two terms, is above 1e-8 times the sum of their
   absolute values: its sign chooses the intervals that are searched.
4. **The ends of the range.** Every iterate of Newton's method is inside
   `l_min (1 + 1e-6)` to `l_max (1 - 1e-6)`: GEMMA's search gives `nan` when an iterate
   leaves the range.
5. **Ties.** Where two candidates for the optimum are compared (the roots of two intervals,
   a root and an end of the range, the two ends), their likelihoods differ by more than
   1e-11 relative, or their lambdas are within 1e-3 relative of each other.
6. **Nothing carried, written or stopped.** The trial meets no place where GEMMA warns,
   stops, or reads or changes what it carries from one SNP to the next: an error of GSL
   (asked of the state of GSL's handler), a search of Brent's that fails or runs out of
   steps, a correction that acts.

A SNP whose trial ends at one of these is computed in its turn by GEMMA's own route, the
code of the exact mode (`Lmm::plink_snp`, `Lmm::bimbam_snp` on GEMMA's table `Uab`, with
GEMMA's dot products), with the results of the SNP before and the state of GSL's handler as
they are at that SNP. There the sums have GEMMA's bits, so what hangs on them is GEMMA's:
the stop, its message, the warning, the `nan`, the row. The corrections act on that route
as they do with the speed-ups off.

The trial is a function of the SNP's rotated genotypes and of the null model alone, with
sums in an order the program fixes, so the rule decides alike on the plain path, with any
number of threads, with the AVX2 and the portable kernels, in a run of its own and as a job
of `gemma_fast batch` (`tests/fast.rs`, `tests/batch.rs`). The code is `well_posed` and
`run` of `src/improved/lmm1.rs`; the thresholds are the constants `PIVOT_MIN`, `DEV1_MIN`,
`EDGE_MIN`, `TIE_MIN` and `TIE_APART` there.

**The evidence.** The exact mode against the default mode with every correction off
(`GEMMA_FAST_OFF=failed_fit,sqrt_negative,gsl_handler,bed_truncated,last_line,na_cr,lmm_multiple_20000`;
the corrections change such rows on purpose and have their own tests), numbers written with
17 digits. Compared: the exit status, standard output and standard error byte for byte,
whether a table is written, its rows, every field that is not a number, every `nan` and
infinity, every p-value on its side of 5e-8 and of 0.05, and every number within the bound
of its column.

| Cohorts | Runs per mode | Both 0 | Both 130 | Exact alone 130 | Default alone 130 | Runs with any difference |
|---|---:|---:|---:|---:|---:|---:|
| seeds 1000 to 1029, before the rule | 2,760 | 2,084 | 220 | 264 | 192 | 919 |
| the same, with the rule | 2,760 | 2,276 | 484 | 0 | 0 | 0 |
| 120 fresh cohorts (seeds 104833416 to 104833535; 40 to 129 people, 300 to 799 SNPs), with the rule | 11,040 | 9,572 | 1,468 | 0 | 0 | 0 |

In the 120 fresh cohorts 5,801 of the runs that wrote a table have a row with `nan`: the
ill-posed SNPs are met in most runs, and end alike. `tests/modes.rs`
(`the_modes_end_alike_where_a_test_is_ill_posed`) repeats this at every run of the tests on
four cohorts that parted before the rule (seeds 1000, 1001, 1005, 208564395) and on two
fresh ones, whose seeds it prints (`GEMMA_FAST_PARTING_COHORTS=N` runs N fresh ones,
`GEMMA_FAST_SEED` sets the first seed). `tests/fast.rs` holds the tests of one trait of its
random cohort to the same, on the plain path and on four threads, also with Brent's search
held to one step, where nearly every SNP alternates between the two routes.

**The cost.** A SNP sent GEMMA's route costs what it costs in the exact mode.
`GEMMA_FAST_TEST_ROUTES=1` (for measurements) counts them:

| Data | Tests of SNPs | By GEMMA's route | Why |
|---|---:|---:|---|
| the bundled key, every run of the tests of one trait | 71,338 | 20 | ties: a likelihood that is flat between `l_min` and a root near it (set `wide`) |
| simulated cohort, 1,000 people, 20,000 SNPs (`make_bench_data.py`, seed 7), `-lmm 4` | 20,000 | 0 | |
| simulated cohort, 3,000 people, 4,000 SNPs (seed 5), `-lmm 4` | 4,000 | 0 | |

`-lmm 4` on the cohort of 1,000 people, one thread, two runs each on one machine: 4.92 and
4.61 CPU seconds before the rule, 4.95 and 4.53 with it (the search and the tests: 2.80 and
2.58 s before, 2.84 and 2.56 s with it); the two tables are the same bytes. The checks of
the rule are a few comparisons per lambda.

The 20 SNPs of the key that now go GEMMA's route were those with the largest differences of
lambda between the modes: the largest relative difference of `l_mle` in the key fell from
1.0e-5 to 1.1e-6, of `l_remle` from 5.8e-6 to 3.3e-6 ("What was measured").

**What it costs where the data are ill-posed throughout.** If the covariates themselves are
collinear to within 1e-8 (a covariate with a spread of less than a ten-thousandth of its
mean beside the intercept, say), or the phenotype is fitted by the covariates to that
precision, every SNP fails the first check and the whole run goes GEMMA's route: GEMMA's
outcome at the exact mode's speed.

**What remains.** The rule is a set of margins, not a proof. The two routes take the same
decisions as long as differences of a few last bits do not grow past the margins (1e-8 of a
pivot, 1e-8 of a derivative, 1e-6 of the range, 1e-11 of a likelihood). Decisions inside
Brent's and Newton's iterations (which point comes next, whether one more step is taken)
are not guarded one by one: they end in the same root within the tolerance of the search,
which is the difference of the last digits that the bounds allow. No run with a discrete
difference was found after the rule (13,800 runs per mode above, the key, the simulated
cohorts); none is known. The rule covers the tests of one trait, the only place where a
speed-up of the default mode forms sums that a test of GEMMA branches on; `kin_sym` changes
no discrete result by itself, but a relationship matrix that differs in a tenth digit is
another input to whatever reads it.

## What the changes do not do

`-loco` with PLINK files leaves no chromosome out in the default mode either (`kin_sym`
changes the product of a block, not which SNPs are in it); see
[GEMMA_NOTES.md](GEMMA_NOTES.md), 4.2. What gemma_fast refuses with status 2 it refuses in
both modes. `BimbamKin`'s reading of every field that starts with `NA` as missing (3.3 there)
is kept.

## Ideas that were not taken

* **Single precision for the rotation of the genotypes** (`U' X`, most of the time of a run
  of one trait before fast_core's new kernels): it would change every statistic in the sixth digit and some p-values near
  5e-8 across it.
* **A table of `U'` times the genotype codes 0, 1, 2** (the rotation as sums of columns of
  `U'`): the same multiplications fewer, but no faster than a good matrix product, which the
  shared library now has (fast_core 0.24.0).
* **Fewer evaluations in the search for lambda** (a coarser grid, or Newton's method from
  the null model's lambda): faster, but the optimum can be another one where the likelihood
  has two maxima, which the grid is there to find; a change of the optimum is a discrete
  difference.
* **The multivariate model** (`-lmm` with several traits): its time goes to products of
  small matrices through the general `dgemm`, to calls of `fma` (the default build has no
  FMA instruction) and to allocations, all of which can be made faster with GEMMA's bits;
  that is work on the exact path, not a change of the default mode.

## Testing

* `cargo test --release` runs `tests/modes.rs` (above), one test per correction (the error
  in the exact mode on input the test makes, the corrected result, the correction switched
  off alone, and the line exactly when it acted), the switches (`-exact` gives the
  numbers of `GEMMA_FAST_EXACT=1`, every change off gives them too, `GEMMA_FAST_EXACT=0` is
  the default mode, an unknown name in `GEMMA_FAST_OFF` stops with status 2, the list), the
  default mode on the plain path, one thread and four threads with speculation dropped on
  purpose, the two modes on cohorts with a SNP whose test is ill-posed ("Where a test is
  ill-posed"), and the kernels (the AVX2 form against the portable form, every bit, on random
  input).
* `tests/fast.rs` compares the fast path with the plain path in both modes on a random
  cohort at every run, and the tests of one trait in the default mode without the
  corrections with the exact mode (status, output, rows, `nan`); `tests/key.rs` runs the key in the exact mode, three ways.
* `GEMMA_FAST_MODES_OFF=name[,name] cargo test --release --test modes -- --nocapture` measures
  the default mode with some changes off.
