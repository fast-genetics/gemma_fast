# The default mode of gemma_fast

gemma_fast has two modes.

* **The default mode** uses GEMMA's grid of lambdas, solvers, tolerances and
  tests. It forms some sums in a different order, which can affect the last
  digits. If the checks below indicate that rounding might change a decision,
  the program evaluates that SNP using GEMMA's operation order
  ([Where a test is ill-posed](#where-a-test-is-ill-posed)). The default mode
  also [corrects eight errors of GEMMA](#the-corrections).
* **The exact mode** follows GEMMA 0.98.5's operation order. Use `-exact` anywhere on
  the command line or set `GEMMA_FAST_EXACT=1`. Both modes stop on a gzip read
  error or invalid UTF-8 in identifiers or alleles. See
  [Known and open](VALIDATION.md#known-and-open) for limitations of exact reproduction.

Each change has a name; `gemma_fast changes` lists them, and `GEMMA_FAST_OFF=name[,name]`
turns some off (a name that is not a change stops the program with status 2). The log of a
run in the default mode has one more line, after the lines on the build:

```
## gemma_fast mode  = default, GEMMA's method by faster routes and with corrections (changes on: lmm_sums, lmm_logdet, failed_fit, sqrt_negative, gsl_handler, bed_truncated, last_line, na_cr, lmm_multiple_20000, output_truncated; -exact or GEMMA_FAST_EXACT=1 gives GEMMA's numbers)
```

The line lists all enabled changes. The [corrections](#the-corrections) can
change results, messages or exit status. The program fixes the order of its
sums across processors and thread counts. The tests compare the plain path
(`GEMMA_FAST_PLAIN=1`), one and four threads, and the two implementations of
the vector sums. See [validation](VALIDATION.md#the-default-mode-against-the-exact-mode)
for the scope of these comparisons.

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

**Why the numbers stay close, and by how much.** Each sum is the same sum of the same
terms, rounded in another order: the two differ by a few units in the last place of the
largest term. lambda is the result of a search that stops when Newton's step is below a
relative 1e-5 (GSL's `test_delta`), so a difference in the last bits of a derivative could
make the search stop one step sooner or later, and lambda would then move by up to that
tolerance, which is far more than last digits. That is not allowed to happen: a SNP for
which the step at which the search ends, or the point it starts from, could fall
otherwise by rounding is computed by GEMMA's own route ("Where a test is ill-posed",
items 5 and 9). With the same steps taken, lambda moves by the rounding of Newton's last
step, and `beta`, its standard error and the p-values follow lambda.

The bounds, each relative, each enforced by `tests/modes.rs` (`bound`, `lrt_bound`) on the
key and on random option sets at every run of the tests:

| Column | Bound | Why this much |
|---|---:|---|
| `l_remle`, `l_mle` | 1e-7 | what the rule lets the point of Brent's method move the returned iterate by (`START_CLEAR`), and a hundredth of the 1e-5 that ends Newton's method (`NEWTON_CLEAR`) |
| `beta` | 1e-6 of its `se` | follows lambda; where a pivot is small (down to `PIVOT_MIN`, 1e-8) the cancellation in it multiplies the rounding of the sums |
| `se`, `p_wald`, `p_score` | 1e-6 | the same |
| `logl_H1` | 1e-8 | flat at its maximum; the rounding of a sum of n terms |
| `p_lrt` | by the likelihoods: with d twice the difference of the two `logl_H1`, 1.5 d p for a p up to 0.5 and sqrt(2 d / pi) above | the statistic is twice the difference of two likelihoods; near p = 1 they nearly cancel and the p-value moves like the root of d: a `p_lrt` of 0.99988 moved by 8.8e-6 for a change of about 1e-10 in the statistic |

The largest differences seen are in "What was measured".
A p-value that is within its bound of a threshold (1e-6 relative: 0.05 against 0.04999995)
can be on the other side of it in the default mode. No run made shows that (none in the
key, in 1,800 random command lines per mode, or on the public data), but nothing in the
rule excludes it, and a rule that did would have to send every SNP near a threshold
GEMMA's route. The same holds between GEMMA and a GEMMA built against another BLAS.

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

### The relationship matrix is not changed

Until 15 December 2026 the default mode had a third speed-up, `kin_sym`: the product
`X X'` of a block of SNPs by its tiles on and above the diagonal, over the columns of the
block that hold a SNP. Where the last block was not full, the terms of an element were
grouped into other partial sums than in GEMMA's product over all 20,000 columns, and a few
elements differed in their tenth significant digit (16 of 4 million in a cohort of 2,000
people and 50,000 SNPs). The matrix is an input to whatever reads it, and the multivariate
model amplifies it: on the public data a matrix that differed in the last printed digit of
10 of 3.8 million elements moved a `p_wald` of three traits by 2e-3 relative, and the
held-out review found, on a set of its own with three traits and `-lmm 2`, a `p_lrt` of
6.7e-4 against 1.1e-3, a `beta` of the other sign, and p-values on the other side of 0.05
(3 in one run, 12 in another). That is a discrete difference, so the change was removed:
`-gk` writes GEMMA's bytes in both modes.

What is kept of it gives the bytes of GEMMA's product and is therefore a speed-up of both
modes (`src/kin.rs`, `add_xxt_by_blocks`): the product by its 128 x 128 blocks on and above
the diagonal and their mirror, over all columns, or over fewer where the kernel's chunks
of the inner dimension stay the same (`inner_columns`). An element and its mirror are the
same chain of sums of the same products; the one exception, the last row of an odd number
of people, is computed and not mirrored. `tests/par.rs`
(`the_symmetric_product_by_blocks_gives_the_bits_of_the_one_call`) compares it with the one
call on random matrices, every bit, and the key holds every matrix three ways.

## The corrections

Eight changes of the default mode are not speed-ups: each puts right an error of GEMMA, at
the one place where GEMMA slips, and leaves every run in which the error does not occur as
it was. `gemma_fast changes` marks them as corrections. Each is described in
[GEMMA_NOTES.md](GEMMA_NOTES.md) under the number given, with GEMMA's source lines, an
example and the test that shows it.

| Name | What GEMMA does | What the default mode does | Runs of the key it changes (of 137) |
|---|---|---|---:|
| `failed_fit` (5.3) | PLINK files: a SNP whose restricted likelihood is not a number keeps the `beta` and `se` (`-lmm 1`) or the `p_wald` (`-lmm 4`) of the SNP before | `nan` in those fields | 0 |
| `sqrt_negative` (5.4) | the root of the absolute value of a negative variance | `nan` for a variance of -0.001 or less | 3: `lmm4_tiny_n2`, `lmm4_flat_n3` and `lmm4_flat_n3_region1`, `se(pve)` of the null model in the log and on standard output |
| `gsl_handler` (5.5) | after a search of Brent's that ran out of steps, errors of GSL are ignored for the rest of the run | such an error stops the run, as it does before | 0 |
| `bed_truncated` (3.1) | a `.bed` file that was cut short is read as far as it goes, the rest decoded from its last byte | the run stops with status 2 and the two sizes | 0 |
| `last_line` (3.4) | the last SNP of a BIMBAM genotype file without a final newline is left out | it is read | 0 |
| `na_cr` (3.2) | a carriage return stays in the last field of a line: `NA` there is the genotype 0, a name another name | the line is read without it | 0 |
| `lmm_multiple_20000` (5.2) | the mixed model on BIMBAM files stops when the number of analysed SNPs is a multiple of 20,000, or 0 (no SNP is left to test after the filters or of a `-snps` list) | the empty last block is skipped and the table is written; with no SNP it is the header alone, as GEMMA writes it from a fileset | 0 |
| `output_truncated` (2.8) | an output file that cannot be written whole (a full disk, a quota) is left cut short where the first write failed, without a word, and the run ends with status 0 | the part that was written is removed and the run stops with status 2 and the name of the file | 0 |

In multivariate tests with `-crt`, `sqrt_negative` can also turn a Wald p-value
into `nan`, even when GEMMA prints a very small finite value. The independent
review of 0.1.0 saw eight such changes in six simulated cases. Two of GEMMA's
p-values were below 5e-8. A missing p-value gives no evidence for or against
association.

For a completed single run, each correction that changed the result is named
in the log (`## gemma_fast <name> = <text>`) and on standard error
(`gemma_fast: <name>: <text>`), with a count where there is one. On a stop, check
standard error. As of 0.1.1 it also names corrections that acted before a later
error stopped the run, even when no log was written. In `gemma_fast batch`, check
the status of each job in the jobs table. Look in the job's log for notices on
success and in the table for the message on failure. Earlier files may remain if
a job stops before writing.

The counts are those of `tests/modes.rs` on the key, which is synthetic and holds no file
with Windows line ends, no cut `.bed` file, no run on a full disk and no BIMBAM run of
20,000 SNPs (GEMMA writes nothing there, so there was nothing to store). The counts in a test set cannot estimate how often a
correction acts in other data. In the 0.1.0 public campaign two corrections acted,
`failed_fit` and `sqrt_negative` ([the recorded counts](VALIDATION.md#the-corrections-on-public-data)).

## What was measured

### The bundled key, both modes

`tests/modes.rs` runs all 137 cases of the key in both modes, with every number of
`.assoc.txt` written with 17 digits after the point (`GEMMA_FAST_TEST_DIGITS=17`, a switch
for this comparison only), and requires: the same exit status, standard output, standard
error and every other file byte for byte, the relationship matrices included, but for the
lines of a correction that acted and
the fields it names (`CORRECTED` in the test: three cases, `lmm4_tiny_n2`, `lmm4_flat_n3` and
`lmm4_flat_n3_region1`, where
`sqrt_negative` makes `se(pve)` of the null model `nan`; a case that a correction changes
and that is not listed there fails the test); the same log but for the line of the mode; in
`.assoc.txt` the same header, rows, non-numeric fields, `nan` and infinite values, every
p-value on the same side of 5e-8 and of 0.05, and every number within the bound of its
column. Result (16 December 2026; the rule of "Where a test is ill-posed" sends 9,519 of the key's 94,635 tests of a SNP GEMMA's own route):

| Column | Numbers | Differ at 17 digits | Differ at 6 digits | Largest relative difference | Bound in the test |
|---|---:|---:|---:|---:|---:|
| `beta` (relative to `se`) | 117,400 | 80,054 | 0 | 1.6e-11 | 1e-6 |
| `se` | 117,400 | 63,735 | 0 | 1.5e-11 | 1e-6 |
| `logl_H1` | 93,942 | 19,720 | 0 | 3.9e-11 | 1e-8 |
| `l_remle` | 93,251 | 20,250 | 0 | 1.2e-10 | 1e-7 |
| `l_mle` | 72,000 | 17,950 | 0 | 4.3e-11 | 1e-7 |
| `p_wald` | 141,201 | 31,125 | 0 | 1.7e-11 | 1e-6 |
| `p_lrt` | 119,152 | 15,103 | 12 | 5.8e-8 | by the likelihoods; 0 of 71,654 beyond it |
| `p_score` | 118,461 | 55,599 | 0 | 5.6e-9 | 1e-6 |
| every other column, the relationship matrices, the eigendecompositions, the multivariate model, the linear model | | 0 | 0 | 0 | the same bytes |

48 of the 137 cases have an `.assoc.txt` that differs at 17 digits. With GEMMA's six digits
2 cases differ (`lmm4_flat_n3` and `lmm4_flat_n3_region1`: six values of `p_lrt` near 1
each, which is a difference of two
likelihoods that nearly cancel). No discrete
difference: no p-value crosses 5e-8 or 0.05, no row, SNP,
`nan` or status differs, and no lambda differs by more than 1.2e-10 relative. Before the
rule on Newton's steps ("Where a test is ill-posed", item 5) the lambdas of the set `wide`
differed by up to 1e-5, the tolerance of GEMMA's search, at values near `l_min` where the
likelihood is nearly flat in lambda, and before the rule on Brent's point (item 9) those
of the cases with `-region 1` did; those SNPs now go GEMMA's route.

Each change alone (`GEMMA_FAST_MODES_OFF`; measured before the rule on Newton's steps, on
107 cases): `lmm_sums` without `lmm_logdet` gives the same
counts but for `logl_H1` (19,925 numbers differ, largest 9.2e-13) and `p_lrt` (15,169,
largest 4.8e-10); `lmm_logdet` on top of it moves those two columns within the same bounds.

### Random option sets

The key's command lines were written by the developers, and the held-out review found the
largest differences where the key had no case: `-region 1`. So `tests/modes.rs`
(`the_speed_ups_stay_within_the_bounds_under_random_options`) also draws command lines: on
six random cohorts (`tests/common/cohort.rs`, seeds 52301 to 52306: 83 people or so, 700
SNPs, 23 traits, relatives, missing values) 60 sets of options each, from `-lmm 1` to `4`,
PLINK or BIMBAM input, the centred or the standardised matrix, a trait, `-region` 1, 2, 3,
5, 20, 50 or 200, `-lmin` and `-lmax` narrower and wider than GEMMA's, covariates, `-maf`,
`-miss`, `-r2`, `-hwe`, `-notsnp`. Every one is run in both modes with 17 digits and held
to the same requirements as the key. `GEMMA_FAST_OPTION_SETS=N` draws N sets per cohort,
`GEMMA_FAST_OPTION_SEED` other sets.

| Column | The 360 command lines of every run of the tests (263 write a table) | 1,800 command lines (300 per cohort; 1,339 write a table) | Bound |
|---|---:|---:|---:|
| `beta` (relative to `se`) | 1.1e-8 | 4.4e-8 | 1e-6 |
| `se` | 6.0e-9 | 2.2e-8 | 1e-6 |
| `logl_H1` | 1.5e-9 | 1.5e-9 | 1e-8 |
| `l_remle` | 5.5e-10 | 7.5e-10 | 1e-7 |
| `l_mle` | 4.8e-11 | 5.6e-11 | 1e-7 |
| `p_wald` | 8.9e-9 | 3.3e-8 | 1e-6 |
| `p_score` | 8.9e-9 | 4.3e-8 | 1e-6 |
| `p_lrt` | 8.8e-6 (a p of 0.99988) | 2.2e-5 (a p near 1) | by the likelihoods; none beyond it |

No discrete difference in either: the same statuses, rows, `nan`, and no p-value across
5e-8 or 0.05. The command lines without a table are those GEMMA stops on (a trait with too
few people, a range of lambda that is empty) or refuses, the same way in both modes. Before
item 9 of the rule, the set `wide` with `-region 1` had lambdas 8.9e-6 apart; the review
had found a `beta` 5.4e-5 of its `se` apart and a `p_wald` 1.35e-5 apart.

### Public data, with every digit

The [public campaign](VALIDATION.md#the-public-campaign) compares the association
tables at GEMMA's usual precision, six digits after the decimal point in scientific
notation. The largest printed relative difference in `p_lrt` was 9.3e-4 for a p-value
near 1. Rounding can hide smaller differences or shift a value by one printed unit.
The [bundled key](#the-bundled-key-both-modes) and [random option sets](#random-option-sets)
test the numerical bounds at 17 digits after the point.

**Correction to the 0.1.0 account.** The 17-digit maxima previously reported here for
11,948,154 rows cannot be verified from the repository. The campaign runner
`validation/public/03_campaign.py` clears `GEMMA_FAST_TEST_DIGITS` in its child processes,
and no separate script or full-precision output was saved here. The 66 cases in
[the printed results](results/public/default_vs_exact.tsv) of kind `gk`, `eigen`, `lmm`
or `batch` whose names do not start with `gg_` total 12,397,132 rows, a difference of
448,978. The reason for the gap is unknown. The public campaign therefore gives no
full-precision bound for that set.

To inspect a single public case at 17 digits, run the executable directly. This
example uses `m_gk1` and `m_lmm4` from [cases.tsv](../validation/public/cases.tsv) after
[preparing the data](VALIDATION.md#running-the-campaign). It writes to a fresh directory
outside the campaign results.

```bash
(
  set -eu
  out=$(mktemp -d)
  echo "$out"
  unset GEMMA_FAST_OFF GEMMA_FAST_PLAIN
  export GEMMA_FAST_TEST_DIGITS=17 GEMMA_FAST_THREADS=1
  for mode in exact default; do
    if [ "$mode" = exact ]; then export GEMMA_FAST_EXACT=1; else export GEMMA_FAST_EXACT=0; fi
    target/release/gemma_fast -bfile "$W/data/mouse_hs1940" -gk 1 -outdir "$out" -o "$mode-gk"
    target/release/gemma_fast -bfile "$W/data/mouse_hs1940" -k "$out/$mode-gk.cXX.txt" \
      -lmm 4 -outdir "$out" -o "$mode"
    head -n 2 "$out/$mode.assoc.txt"
  done
  cmp "$out/exact-gk.cXX.txt" "$out/default-gk.cXX.txt"
  wc -l "$out/"*.assoc.txt
)
```

For this check, the two relationship matrices were identical and each association
file had 10,768 data rows plus a header. You can see differences below the sixth
decimal place in the first row. This example covers only one mouse analysis.

### Simulated cohorts

These measurements predate the final search rule. They do not test the bounds of
the released version. The three cohorts from `validation/synthetic/make_bench_data.py`
include relatives, two populations, three traits, three covariates and 0.5% missing
genotypes. Each analysis used `-lmm 4`, the first trait, the covariates and GEMMA's
relationship matrix. The first two cohorts were compared at 17 digits and the third
only at six. The largest relative differences below use each column's own value as
the denominator, including `beta`.

| Cohort | SNPs | Differ at 6 digits | `beta` | `se` | `logl_H1` | `l_remle` | `l_mle` | `p_wald` | `p_lrt` | `p_score` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 people (`wide`, seed 12) | 200,000 | 5 rows: `l_remle` 4, `p_lrt` 1 | 8.2e-9 | 3.0e-11 | 2.6e-15 | 1.6e-6 | 2.6e-8 | 1.0e-9 | 6.7e-9 | 8.3e-13 |
| 2,000 people (`tall`, seed 11) | 50,000 | 9 rows: `beta` 1, `p_wald` 1, `p_lrt` 7 | 1.2e-8 | 1.2e-13 | 3.8e-15 | 5.5e-13 | 5.3e-13 | 2.0e-11 | 2.7e-8 | 3.9e-12 |
| 1,000 people (seed 7) | 20,000 | 1 row: `p_lrt` | | | | | | | | |

The first two cohorts predate the rule in "Where a test is ill-posed". The
`l_remle` difference of 1.6e-6 for the first exceeds today's 1e-7 bound. The third
cohort was also measured with items 1 to 8 of the rule, with the same one row
differing and no SNP taking GEMMA's route. None was measured again with item 9.
All three comparisons gave the same rows and the same pattern of `nan`. No
p-value crossed 5e-8 or 0.05 and no lambda moved
by more than the search's tolerance. The largest relative differences of `beta` and `p_lrt`
are where the value itself is near 0 (`beta`) or the likelihood ratio is near 0 (`p_lrt`
near 1), where a difference of 1e-12 in the log-likelihood is a relative difference of
1e-8 in the p-value.

The relationship matrices of `-gk 1` are the same bytes in both modes (see "The
relationship matrix is not changed").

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

The search for lambda and the tests take 5 to 7 times less time. In this table, made before
fast_core's new matrix kernels, the whole run of one trait gained less (12 % of the CPU time
at 1,000 people, 24 % at 500, 8 % at 2,000), because most of it went to the rotation of the
genotypes (`U' X`), which both modes compute alike. With those kernels (fast_core 0.26.0,
the same bits) the rotation no longer dominates, and the gain of the whole run is close to
that of the search: in the third measurement ([BENCHMARKS.md](BENCHMARKS.md)), on four
threads, the default mode needed 18.9 CPU s where the exact mode needed 67.7 (500 people,
200,000 SNPs), and 27.5 where it needed 81.9 (2,000 people, 50,000 SNPs).
`lmm_logdet` is worth about 5 % of the search. (The table had two rows for `-gk 1` in the
default mode with `kin_sym`; that change is removed, and `-gk` now costs the same in both
modes: [BENCHMARKS.md](BENCHMARKS.md).)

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
5. **The steps of Newton's method.** GEMMA's search ends when two iterates of Newton's
   method are within 1e-5 (relative) of each other, and gives `nan` when they are not after
   100 steps. The first derivative of the likelihood is a difference of sums divided by
   lambda, so near its root it is known to about 1e-12 n / lambda (n the people analysed);
   divided by the second derivative, that is what rounding moves a step by. It must be at
   most a hundredth of the 1e-5 that ends the search, and no step may be within it of that
   end. Where the likelihood is flat in lambda (a trait of which the relationship matrix
   explains nothing, a root near `l_min`) it is not: the iterates wander by rounding, and
   whether two of them happen to come within 1e-5 before the hundredth step is chance.
   This check was added after the public campaign found such SNPs (below).
6. **The sign inside an interval.** At every point Brent's method asks for inside an
   interval, the first derivative is above 1e-10 times the sum of the absolute values of
   its two terms (its rounding is near 1e-14 of that sum): the sign there chooses the half
   of the interval in which the search goes on. Brent's method ends when its interval is
   within a tenth of the root, and until then it can land on a root to the last digit, where
   the sign is chance. With one root in the interval that changes nothing that is written;
   with three it does. This check was added after the public campaign found such SNPs
   (below): a derivative that crossed 0 at lambda 0.1023, 0.1060 and 0.3865, all inside one
   interval of the grid, with likelihoods 1e-5 (relative) apart; GEMMA's search
   took a rounded derivative at the first root for negative and ended there, the default
   mode's took it for positive and went on to the third, which has the higher likelihood.
7. **Ties.** Where two candidates for the optimum are compared (the roots of two intervals,
   a root and an end of the range, the two ends), their likelihoods differ by more than
   1e-11 relative, or their lambdas are within 1e-3 relative of each other.
8. **Nothing carried, written or stopped.** The trial meets no place where GEMMA warns,
   stops, or reads or changes what it carries from one SNP to the next: an error of GSL
   (asked of the state of GSL's handler), a search of Brent's that fails or runs out of
   steps, a correction that acts.
9. **The point Brent's method hands on.** In an interval of the grid GEMMA runs Brent's
   method until the interval is within a tenth of its nearer end, and starts Newton's
   method from Brent's last point. A step of Brent's method chooses between bisection and
   interpolation by comparing the values of the derivative at its three points and the
   sizes of its last steps, and an interpolated point is a quotient of differences of those
   values. Where two of the values are nearly equal the choice or the point is decided by
   rounding: with one interval over the whole range (`-region 1`: 1e-5 to 1e5) the
   derivative at the far end is flat, two values agreed to 3e-8, and the first point was
   65,540 by GEMMA's sums and 65,860 by the default mode's. Newton's method then ends a
   step sooner or later, and the lambda that is returned (the iterate before the last)
   differs by up to the 1e-5 of the search. So the trial reckons, at every step of
   Brent's method, the step again from its state (`brent_point`, which must give the
   library's point to the bit), and again with each of the eight numbers of the state
   moved up and down by what rounding can move it (`brent_moves`): a value of the
   derivative by 1e-13 n / lambda + 5e-13 (`BRENT_NOISE`, `BRENT_FLOOR`; between the two
   routes it was measured as at most 1.8e-14 n / lambda, and 6e-14 above a lambda of 100),
   a point by what was reckoned for it when it was made. If a decision of the step falls
   otherwise for any of them, or the test that ends Brent's method is within 1.2 times
   what its two ends can move by, the SNP goes GEMMA's route. Otherwise the sum of the
   movements is what the new point can move by. Newton's method carries it on: each step
   multiplies it by twice the relative change of the second derivative over the step, it
   is added to the margin of item 5, and where the search ends, what is left of it must be
   at most 1e-7 of the iterate that is returned (`START_CLEAR`). This check was added after
   the held-out review (below).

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
`EDGE_MIN`, `BRENT_MIN`, `NEWTON_NOISE`, `NEWTON_CLEAR`, `BRENT_NOISE`, `BRENT_FLOOR`,
`START_CLEAR`, `TIE_MIN` and `TIE_APART` there; two unit tests beside them hold the
reckoning of item 9 to the library's steps and show that it sees an ill-conditioned one.

**The evidence.** The exact mode against the default mode with every correction off
(`GEMMA_FAST_OFF=failed_fit,sqrt_negative,gsl_handler,bed_truncated,last_line,na_cr,lmm_multiple_20000,output_truncated`;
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

**What the public campaign found.** The rule first had no items 5 and 6. On public data
([VALIDATION.md](VALIDATION.md#what-the-campaign-found)) the modes then differed discretely,
with the corrections off, in two cases.

* `g22_lmm1_own` (449 people, 183,388 SNPs of chromosome 22, the relationship matrix of
  those same SNPs, a trait of which that matrix explains nothing). In 4 rows GEMMA and the
  exact mode write `nan` for `logl_H1`, `l_remle` and `p_wald`, because Newton's iterates
  wander near a lambda of 3e-5 and do not come within 1e-5 of each other in 100 steps; the
  default mode's iterates, with sums in another order, met the test by chance after 10
  steps, and it wrote a fit. A search over synthetic cohorts of unrelated people (seeds
  100 to 499 of `validation/key/make_data.py`, 100 people, 3,000 SNPs, 8 traits, `-lmm 1`
  and `4`) found the same in one more SNP, which is now the key's case `lmm4_flat_n3` (set
  `flat`). Item 5 is the check for it.
* `gb_batch20` (449 people, 47,601 SNPs, 20 traits): 2 rows of one trait had another
  optimum of lambda, as item 6 tells. The comparison of the campaign did not count a
  lambda that is far off as discrete at first; it does now (two values more than 1e-3
  apart). Searches over about 650 synthetic cohorts (40 to 200 people, unrelated and in
  families) found no such row, so the key has no case of it.

With both items in place the 0.1.0 public comparison reported no unexplained
discrete differences in 25.7 million tests of a SNP. Its correction checks were
at the [case level](VALIDATION.md#the-public-campaign). The key and the repeated
synthetic searches also found no discrete difference from the changed sums.

**What the held-out review found.** The rule then had no item 9, and the documents gave
the largest differences of the public campaign as if they were bounds (`beta`, `se` and
the p-values "by at most 2e-6", one trait's `p_wald` 1.0e-6). An agent that had not
written the port ran `-lmm` with `-region 1` on data of its own: `p_wald` differed from
GEMMA's by 1.35e-5 relative, `beta` by 5.4e-5 of its `se`, and a `p_lrt` near 1 by 1.4e-4.
Nothing discrete differed, but the statement was wrong, and no test enforced it (the
bounds of `tests/modes.rs` were 1e-5 and 1e-4, far above what the documents said). The
cause is item 9. Since then the bounds in the documents are the bounds in the test, the
key has nine cases with `-region` on all its sets, and the test draws option sets at
random ("Random option sets").

**The cost.** A SNP sent GEMMA's route costs what it costs in the exact mode, and the trial
before it is lost. `GEMMA_FAST_TEST_ROUTES=1` (for measurements) counts them:

| Data | Tests of SNPs | By GEMMA's route | Why |
|---|---:|---:|---|
| the bundled key, every run of the tests of one trait | 94,635 | 9,519 | Brent's point (item 9) 5,325, the sign in Brent's search 2,974, Newton's steps 1,220: the cases with `-region 1` or `2` (every SNP of the small sets with `-region 1`) and the set `wide` (60 people) |
| public campaign, 1,940 mice, 25 cases | 353,247 | 0 | |
| public campaign, 449 people, 21 cases | 25,386,941 | 552,161 (2.2%) | the grid 230,548, Newton's steps 170,746, the sign in Brent's search 146,521, Brent's point (item 9) 4,346 |
| of those: the whole genome, `-lmm 4` with covariates (`gg_lmm4_c`) | 6,671,528 | 180 | |
| of those: the whole genome, `-lmm 1` without covariates (`gg_lmm1`) | 6,671,528 | 31,335 (0.5%) | |
| of those: a trait of the MHC on chromosome 6, `-lmm 1` (`g6_lmm1_n102`) | 786,418 | 117,544 (15%) | the grid 110,006 |
| of those: chromosome 22 with the matrix of its own SNPs (`g22_lmm1_own`) | 183,388 | 23,240 (13%) | Brent's point 1,081 |
| of those: chromosome 22, a trait without heritability, standardised matrix (`g22_lmm4_s_n50`) | 183,388 | 45,171 (25%) | the sign in Brent's search 34,029, Brent's point 519 |
| simulated cohort, 1,000 people, 20,000 SNPs (`make_bench_data.py`, seed 7), `-lmm 4`, before items 5 and 6 | 20,000 | 0 | |
| simulated cohort, 3,000 people, 4,000 SNPs (seed 5), `-lmm 4`, before items 5 and 6 | 4,000 | 0 | |

Where the relationship matrix explains something of the trait (the mice, the simulated
cohorts) no SNP or nearly none goes GEMMA's route. Where it explains nothing (many of the
expression traits of the 449 people) the likelihood is flat in lambda for many SNPs, and
those go GEMMA's route: the default mode then gains less over the exact mode, and in the
worst case of the campaign (`g22_lmm4_s_n50`, a quarter of the SNPs) it needed 23.4 CPU
seconds where the exact mode needed 21.5 and GEMMA 45.4
([BENCHMARKS.md](BENCHMARKS.md#where-gemma-is-as-good-or-better)). It writes what GEMMA
writes for those SNPs.

Item 6 sends a SNP GEMMA's route whenever Brent's method lands on a root to the last
digit, also where the interval holds that root alone and the outcome would have been the
same; telling the two apart would need the roots, which is what the search is for. On the
simulated cohorts of the benchmark the CPU time of the tests of one trait was the same
with and without item 6 (eight cohorts, within 6% either way).

`-lmm 4` on the simulated cohort of 1,000 people, one thread, two runs each on one machine,
measured when the rule had its items 1 to 4, 7 and 8: 4.92 and 4.61 CPU seconds before the
rule, 4.95 and 4.53 with it; the two tables are the same bytes. The checks of the rule are
a few comparisons per lambda.

**What it costs where the data are ill-posed throughout.** If the covariates themselves are
collinear to within 1e-8 (a covariate with a spread of less than a ten-thousandth of its
mean beside the intercept, say), or the phenotype is fitted by the covariates to that
precision, every SNP fails the first check and the whole run goes GEMMA's route: GEMMA's
outcome at the exact mode's speed.

**What remains.** The rule is a set of margins, not a proof, and the public campaign showed
it twice: two decisions that were not guarded (whether Newton's hundredth step is reached,
which half of an interval Brent's method goes on in) parted the modes in 6 rows of 25
million, and the second had been named here as one that could not. The two routes take the
same decisions as long as differences of a few last bits do not grow past the margins
(1e-8 of a pivot, 1e-8 of a derivative at the grid and 1e-10 inside an interval, 1e-6 of
the range, 1e-11 of a likelihood, a hundredth of the tolerance of Newton's steps, where
the estimate of what rounding moves a step by, 1e-12 n / lambda over the second
derivative, is itself a margin: `NEWTON_NOISE`, `NEWTON_CLEAR`). Since item 9 the
size of a step of Brent's method and the test that ends it are guarded too, by a reckoning
whose noise (`BRENT_NOISE`, `BRENT_FLOOR`) is a measured figure times six to eight, not a
proven one. No run with a
discrete difference is known with the rule as it is: the public campaign, the key, the
random option sets, the synthetic searches; the 13,800 runs per mode of
the random cohorts above were made before items 5, 6 and 9, which only send more SNPs
GEMMA's route. A campaign on other data could find another decision: the held-out review
found the third, though not as a discrete difference. And where the same decisions are
taken, the numbers still differ within the bounds of "The changes", so a p-value within
its bound of a threshold can fall on the other side. The rule covers the tests of
one trait, the only place where a speed-up of the default mode forms sums that a test of
GEMMA branches on; every other analysis is the exact mode's code.

## What the changes do not do

`-loco` with PLINK files leaves no chromosome out in the default mode either; see
[GEMMA_NOTES.md](GEMMA_NOTES.md), 4.2. What gemma_fast refuses with status 2 it refuses in
both modes. `BimbamKin`'s reading of every field that starts with `NA` as missing (3.3 there)
is kept.

## Ideas that were not taken

* **Single precision for the rotation of the genotypes** (`U' X`, most of the time of a run
  of one trait before fast_core's new kernels): it would change every statistic in the sixth digit and some p-values near
  5e-8 across it.
* **A table of `U'` times the genotype codes 0, 1, 2** (the rotation as sums of columns of
  `U'`): the same multiplications fewer, but no faster than a good matrix product, which the
  shared library now has (fast_core 0.26.0).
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
