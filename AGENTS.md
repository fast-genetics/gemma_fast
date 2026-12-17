# gemma_fast (notes for people, scripts and AI agents)

gemma_fast computes what GEMMA 0.98.5 computes for an association study with a linear mixed
model (the relationship matrix, its eigendecomposition, the mixed model for one trait and for
several traits together, the linear model) and writes GEMMA's files, byte for byte with
`-exact` (by default some last digits can differ and eight errors of GEMMA are corrected, see
"The two modes"). Part 1
is how to use it, part 2 how to work on this repository.

**State: version 0.1.1** (the Linux x86-64 binary, the Apptainer image
and the Docker image; the other platforms build from source). The exact port passes its bundled answer key
(137 runs of GEMMA's binary on synthetic data: 126 compared in every byte, and 11 on which
GEMMA dies or has no defined result, which must be refused) and the 0.1.0 public campaign (99 command
lines on GEMMA's example of 1,940 mice and on 449 people with up to 6.7 million SNPs:
every output of the 96 cases that GEMMA ran and gemma_fast does not refuse is GEMMA's bytes), on Linux x86-64. Beside it
there is a fast path (threads over the SNPs and in the matrix products, less work in the
tests of one trait) that writes the same bytes, a default mode, and a batch mode for many
traits (`gemma_fast batch`) that writes each trait's files as its own run does. The
0.1.0 benchmark on those public data ([docs/BENCHMARKS.md](docs/BENCHMARKS.md), one run of each
command): over the campaign one thread needs 2.5 times less CPU time than GEMMA with
`-exact` and 4.3 times less in the default mode; the tests of one trait 2.7 and 5.1 times
less (mice, people), many traits in a batch 3.4 and 9.6 times less, the relationship
matrix, `-eigen` and `-lm` 1.1 to 1.9 times less, and the tests of several traits 1.09 to
1.21 times more than GEMMA. The first held-out review passed 551 checks after repairs,
including refusals. The [independent review of 0.1.0](docs/VALIDATION.md#independent-review-of-010)
led to the [fixes in 0.1.1](docs/releases/v0.1.1.md). Known and open: the benchmark
is one run of each command (its charts are made from those); no test was run on another
platform than Linux x86-64 (the code is compile-checked for the other three); and the exact
mode can differ from GEMMA in the sign of NaN in runs whose results are all NaN ("The two modes"). The matrix
kernels are those fast_core has from 0.26.0 on (the pin, in `Cargo.toml`, is 0.27.0). The
proposal and the measurements of GEMMA's cost are in [fast-genetics/skills, issue 55](https://github.com/fast-genetics/skills/issues/55).

# Part 1: using the tool

## What of the original is here, and what is not

gemma_fast is not all of GEMMA 0.98.5. It covers the association tests and what they need.

| Here | As |
|---|---|
| The relationship matrix, centred and standardised: `-gk 1`, `-gk 2` | GEMMA's own command line |
| The eigendecomposition of a relationship matrix: `-eigen` | the same |
| The linear mixed model for one trait: `-lmm 1` (Wald), `2` (likelihood ratio), `3` (score), `4` (all), with covariates (`-c`), from a matrix (`-k`) or its eigendecomposition (`-d`, `-u`) | the same |
| The multivariate linear mixed model: `-lmm 1` to `4` with several traits in `-n`, with `-crt` | the same |
| The linear model: `-lm 1` to `4` | the same |
| Input as a PLINK 1 binary fileset (`-bfile`) or as BIMBAM mean genotypes (`-g` and `-p` plain or gzip-compressed, `-a` plain text) | the same |
| The SNP filters `-miss`, `-maf`, `-hwe`, `-r2`, `-notsnp`, `-snps`, and `-loco` | the same |
| The help texts `-h`, `-h 1` to `-h 14`, `-license` | the same |
| The tests of one trait (`-lmm 1` to `4`) for many phenotype columns at once, each written as its own run of GEMMA writes it | `gemma_fast batch` (not GEMMA's command) |

| Not here | Why |
|---|---|
| BSLMM (`-bslmm`) and prediction (`-predict`) | another method (an MCMC sampler), with an answer key of its own to build |
| Variance components (`-vc`, `-ci`) and their summary-statistics options | other methods, not ported so far |
| Gene-environment tests (`-gxe`), expression input (`-gene`), `-calccor`, several filesets (`-mbfile`, `-mg`, `-mk`) | not ported so far |
| `-debug`, `-check`, `-strict`, `-legacy`, `-noconstrain`, `-debug-data`, `-issue` | they change what GEMMA checks and where it stops; each would need its own cases |
| `batch` for the multivariate model, the linear model or `-gk` | the tests of one trait are where many columns share most; the others are run one command per trait |
| Speed on one thread for several traits | the multivariate model spends its time in products of small matrices per SNP; on one thread it needs about GEMMA's CPU time or more |
| `-loco` that leaves a chromosome out with PLINK files | GEMMA's `-loco` does nothing there and no mode changes that: it would be a feature to add, not a slip to repair; the maintainers decide |

An option of the right-hand table stops the program with a line `gemma_fast: the option
-NAME of GEMMA is not ported` and status 2.

To have a part added, look first whether it is listed here, then propose it in an issue of
[fast-genetics/skills](https://github.com/fast-genetics/skills/issues) that names this tool: a part
of GEMMA is added to this tool, not made as a new one. The method is the
[`extend-tool` skill](https://github.com/fast-genetics/skills/blob/main/plugins/fast-genetics/skills/extend-tool/SKILL.md).

## When to use it, and when GEMMA is fine

* **To reproduce or continue an analysis made with GEMMA:** `-exact`, which writes GEMMA's
  bytes. Everything else: the default mode, and say which mode and version gave the numbers
  (README, "How to cite").
* **What was measured.** The first held-out review passed on its second run, after repairs
  ([docs/VALIDATION.md](docs/VALIDATION.md#the-held-out-review)). On public data (one machine, one run of each command;
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md)) it needs less CPU time than GEMMA on one thread
  in everything but the tests of several traits: the tests of one trait 2.7 times less on
  1,940 mice and 5.1 times less on 449 people (1.6 and 2.6 times with `-exact`), the
  relationship matrix 1.3 to 1.6 times less, the linear model 1.3 to 1.4 times less, 40
  traits in one `gemma_fast batch` 9 to 10 times less than GEMMA's 40 runs. The tests of
  several traits need 1.09 to 1.21 times GEMMA's CPU time on one thread and finish 2.4
  times sooner on four threads. The tests of one trait need a fifth to two thirds of GEMMA's
  memory (0.84 of it on the whole genome); `-gk` and `-lm` on a whole genome need a seventh
  to a third more than GEMMA.
* What it gives beside speed: GEMMA's bytes from one file without dependencies, with any
  number of threads, whatever the processor. GEMMA's own numbers
  depend on the kernels its OpenBLAS picks for the processor and on its threads; gemma_fast
  always gives those of the Haswell kernels on one thread, with any number of threads of its
  own.
* What it is for: many traits (`batch`), and a genome of SNPs at a few thousand people,
  where GEMMA spends its time in a per-SNP optimisation on one thread. For a single small
  run GEMMA is fine, and for the tests of several traits on one thread GEMMA needs less CPU
  time (tracked in fast-genetics/skills, issue 55).

## Get it

```bash
curl -L -o gemma_fast https://github.com/fast-genetics/gemma_fast/releases/latest/download/gemma_fast-x86_64-linux
chmod +x gemma_fast && ./gemma_fast selftest     # Linux x86-64, glibc 2.17 or newer, nothing else needed
```

Other platforms (Linux arm64, macOS on Apple silicon, Windows x86-64): no binary is released.
Build from source, which needs a Rust toolchain (1.89 or newer), and run `selftest`:

```bash
git clone https://github.com/fast-genetics/gemma_fast && cd gemma_fast
cargo build --release && target/release/gemma_fast selftest
```

`selftest` runs nine bundled cases (both matrices' inputs, `-eigen`, the mixed model from
PLINK and from BIMBAM files, two traits together, the linear model, and one run on which
GEMMA dies with status 130) with the program itself and compares exit status, standard
output, standard error and every file with GEMMA's. It prints
`gemma_fast X.Y.Z selftest: 9 runs, 44 outputs (...), every byte as GEMMA 0.98.5 wrote it: ok`
and exits 0, or prints `selftest FAILED:` with the outputs and first lines that differ and
exits 1. It is this program's word only as the whole command line (`gemma_fast selftest`).

Linux x86-64 is the only platform the tests were run on. The code compiles for Linux arm64,
macOS on Apple silicon and Windows x86-64 (`cargo check`); run `selftest` there before use.
Containers: `ghcr.io/fast-genetics/gemma_fast:X.Y.Z` (Docker; `apptainer pull docker://...`
works too) and `gemma_fast-X.Y.Z-x86_64.sif` on the release page; both are built from source
by the release workflow, which runs `selftest` in each.

## The two modes

* **Default:** GEMMA's method by faster routes. Some sums of the tests of one trait (`-lmm`
  with one trait) are formed in another order, so the last digits of `beta`, `se`,
  `logl_H1`, `l_remle`, `l_mle` and the p-values can differ from GEMMA's. The bounds, each
  relative and each enforced by `tests/modes.rs` on the key and on random option sets
  (`-region`, `-lmin`, `-lmax`, the filters, covariates, PLINK and BIMBAM): lambda 1e-7;
  `beta` 1e-6 of its `se`; `se`, `p_wald` and `p_score` 1e-6; `logl_H1` 1e-8; `p_lrt` what
  the difference of the two `logl_H1` allows (for a p up to 0.5, 1.5 times p times twice
  that difference; a `p_lrt` near 1 is the difference of two likelihoods that nearly
  cancel, and moved by up to 2.2e-5 relative in 1,800 random command lines). The public campaign
  compared the printed files at six digits after the decimal point. See
  [the limits of that evidence](docs/IMPROVED_MODE.md#public-data-with-every-digit).
  No test, row, `nan`, warning, exit status or chosen
  optimum differs for that reason: a SNP
  whose test is ill-posed, so that its outcome hangs on the last bits of GEMMA's sums, is
  computed by GEMMA's own route (the rule is in
  [docs/IMPROVED_MODE.md](docs/IMPROVED_MODE.md#where-a-test-is-ill-posed)). No p-value
  crossed 5e-8 or 0.05 in the key, in the random option sets or on the public data. That
  cannot be excluded in general: a p-value within about 1e-6 (relative) of a threshold can
  land on its other side, as it can between two builds of GEMMA. Every other output
  (the relationship matrix of `-gk`, `-eigen`, several traits, `-lm`, standard output,
  standard error, the exit status) is GEMMA's bytes unless a correction acted. The log has one more line, `## gemma_fast mode
  = default, ...`.
* **The default mode corrects eight errors of GEMMA**, each under a name: `failed_fit` (a SNP
  whose fit failed has `nan`, not the previous SNP's `beta`, `se` or `p_wald`),
  `sqrt_negative` (the root of a negative variance is `nan`), `gsl_handler` (an error of GSL
  stops the run also after a search ran out of steps), `bed_truncated` (a `.bed` file of the
  wrong size stops the run with status 2), `last_line` (a last line of a genotype file
  without its newline is read), `na_cr` (a carriage return is not part of a line's last
  field), `lmm_multiple_20000` (the mixed model on BIMBAM files no longer stops at a
  multiple of 20,000 SNPs; this includes 0: where no SNP is left to test, GEMMA stops with
  status 130 and no table, and the default mode writes a table with its header and no row),
  `output_truncated` (an output file that could not be written whole, on a full disk or over a
  quota, stops the run with status 2; GEMMA leaves the file cut short and ends with status
  0). When one of them changed what a run writes, the log has a line
  `## gemma_fast <name> = <text>` and standard error a line `gemma_fast: <name>: <text>`,
  with a count where there is one. Check standard error when a single run stops.
  It names earlier corrections even when no log was written. For a batch, check each
  successful job's log and the failed jobs' messages in the table. Tell the user when a run has such a line. In the bundled key three runs of 137
  have one (`sqrt_negative`). "Things that go wrong" says what each mode does.
* **Exact:** `-exact` anywhere on the command line (it is not an option of GEMMA 0.98.5), or
  `GEMMA_FAST_EXACT=1` (set, not empty, not `0`). GEMMA 0.98.5's result byte for byte,
  errors included. Use it to reproduce an analysis made with GEMMA, and to compare with
  GEMMA. "GEMMA" here means the static Linux binary of GEMMA's release 0.98.5, run with
  `OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell`. One exception is known and not
  repaired: in a run whose results are all NaN (the multivariate model with `-lmax` of 1e11
  or more, `nan` or `inf`; `-eigen` with a matrix file that holds `nan` or `inf`) the exact
  mode gives NaN wherever GEMMA gives NaN and can differ in its sign (`nan` against
  `-nan`). No number is affected (`docs/GEMMA_NOTES.md`, 5.8).
* The changes of the default mode have names: `gemma_fast changes` lists them, the
  speed-ups (`lmm_sums`, `lmm_logdet`) and the corrections, each marked as what it
  is; `GEMMA_FAST_OFF=name[,name]` turns some off (an unknown name: status 2). What each
  does, what it changes and by how much: [docs/IMPROVED_MODE.md](docs/IMPROVED_MODE.md), and
  for the corrections [docs/GEMMA_NOTES.md](docs/GEMMA_NOTES.md).
* Both modes write the same bytes with any number of threads and on the plain path.

## Threads, and the plain path

The command line is GEMMA's, so the two switches of the program are environment variables
(the switches of the modes are in "The two modes"). Nothing that is written depends on them: not a byte of a file, of standard output or of
standard error, and not the exit status.

* `GEMMA_FAST_THREADS=N`: the number of threads (default: all cores). They are used for the
  tests of the SNPs (`-lmm` with one trait or several, `-lm`, `batch`) and for
  the three large matrix products (the relationship matrix of `-gk`, and the rotation of
  each block of genotypes in `-lmm`). A value that is not a whole number of at least 1 stops
  the program with status 2. Reading the files, `-eigen` and the null model run on one
  thread.
* `GEMMA_FAST_PLAIN=1`: the plain path, the original's steps one after the other on one
  thread with no shortcut. It is what the fast path is tested against; use it when a result
  of the fast path is in doubt, and report a difference as an error of the program.

The default is the number of cores the system gives the process (on Linux its affinity mask
and the limit of its control group). On a batch system that sets neither, give
`GEMMA_FAST_THREADS` the cores of the job.

## The usual run

```bash
gemma_fast -bfile mydata -gk 1 -o mydata                               # output/mydata.cXX.txt
gemma_fast -bfile mydata -k output/mydata.cXX.txt -lmm 4 -o mydata     # output/mydata.assoc.txt
gemma_fast -bfile mydata -k output/mydata.cXX.txt -lmm 4 -n 1 2 -o mv  # traits 1 and 2 together
gemma_fast -bfile mydata -lm 4 -o lm                                   # the linear model
gemma_fast -bfile mydata -k output/mydata.cXX.txt -eigen -o mydata     # output/mydata.eigenD.txt, .eigenU.txt
gemma_fast -bfile mydata -d output/mydata.eigenD.txt -u output/mydata.eigenU.txt -lmm 1 -o again
```

A runnable copy on synthetic data, compared with GEMMA's stored output: `./examples/run.sh`.

Inputs (GEMMA's, read as GEMMA reads them)

* `-bfile P`: the PLINK fileset `P.bed`, `P.bim`, `P.fam`. The phenotype is column 6 of the
  `.fam` file; further columns are further traits, chosen with `-n`. `-9` and `NA` are
  missing. People with a missing phenotype or covariate are left out of the analysis.
* `-g FILE -p FILE [-a FILE]`: BIMBAM mean genotypes (a row per SNP: name, two alleles, a
  value per person; `NA` is missing), a phenotype file (a row per person, a column per
  trait), and an annotation file (name, position, chromosome), without which the columns
  `chr` and `ps` are `-9`.
* `-k FILE`: a relationship matrix as `-gk` writes it (`-km 2` for the three-column form).
  `-d FILE -u FILE`: eigenvalues and eigenvectors as `-eigen` writes them, in place of `-k`.
* `-c FILE`: covariates, a row per person; give a column of 1 for the intercept.
* `-n 1 2 ...`: which phenotype columns; more than one with `-lmm` is the multivariate model.
* `-snps FILE`: test only these SNPs. `-miss 0.05`, `-maf 0.01`, `-r2 0.9999`, `-hwe 0` are
  GEMMA's defaults for the SNP filters; `-notsnp` switches the frequency filter off.

Outputs: under `output/` in the working directory, or `-outdir DIR`; the names start with
the value of `-o` (default `result`).

* `-gk 1`: `PREFIX.cXX.txt`; `-gk 2`: `PREFIX.sXX.txt` (n by n, tab-separated, 10 digits).
* `-eigen`: `PREFIX.eigenD.txt`, `PREFIX.eigenU.txt`.
* `-lmm`, `-lm`: `PREFIX.assoc.txt`: `chr rs ps n_miss allele1 allele0 af`, then for one trait
  `beta se logl_H1 l_remle l_mle p_wald p_lrt p_score` (the columns of the tests asked for),
  for several traits `beta_1 ... Vbeta_1_1 ...` and the p-values, for `-lm`
  `chr rs ps n_mis n_obs allele1 allele0 af beta se` and the p-values. `beta` is the effect
  of `allele1`.
* Every run: `PREFIX.log.txt`. It is GEMMA's log except for the lines that describe the
  program and the machine (`## Build profile`, `## GCC version`, `## OpenBlas` and the lines
  on its kernel and threads, which here name gemma_fast and the kernels it follows), the
  date (UTC here, local time in GEMMA) and the computation times.
* Standard output and standard error are GEMMA's, progress bar included. After the first
  progress bar GEMMA prints every number on standard output without decimals (`pve estimate
  =0` and the like); the log has the full values.

No p-value is read by any command: the tests take genotypes and phenotypes. P-values are
written as GEMMA writes them (`%e` of a double); nothing here treats one that underflows to
0 differently from GEMMA, and no case of the key has one.

## `batch`: many traits

```bash
gemma_fast batch -bfile mydata -k output/mydata.cXX.txt -c covar.txt -lmm 4 --traits 1-200 -o run1
gemma_fast batch -bfile mydata -k output/mydata.cXX.txt -lmm 1 --jobs jobs.tsv -outdir res -o run2
```

The tests of one trait for many phenotype columns of one data set, in one process. Not a
command of GEMMA.

* **A job** is the run `gemma_fast <options> -n <column> -o <job>`, and its files
  `<outdir>/<job>.assoc.txt` and `<outdir>/<job>.log.txt` are that run's, byte for byte (the
  log names the job's own command line). The options are those of one such run without
  `-n`: `-bfile` or `-g -p [-a]`, `-k` or `-d -u`, `-c`, `-lmm 1` to `4`, the SNP filters,
  `-outdir`. Another analysis (`-gk`, `-lm`, `-eigen`, several traits in one job) is refused
  with status 2.
* **The jobs:** `--traits 1-100,105` takes these phenotype columns, the job of column `c`
  named `<prefix>_<c>`; or `--jobs FILE`, a tab-separated table with a header and the
  columns `job_id` and `n` (a column number), one row per job. `-o PREFIX` (default `result`)
  names the table of jobs and the jobs of `--traits`. A job name cannot start with
  `-` or contain whitespace or a path separator. `-n` is refused.
* **What is shared.** The people of a job are those with its phenotype and every covariate.
  Jobs with the same people form a group. A group reads the genotype file once for the SNP
  filters, reads and decomposes the relationship matrix once, and reads and rotates each
  block of genotypes once for all its jobs; each job has its own null model and tests, and
  the tests of all jobs of a group run on the threads together. A trait whose pattern of
  missing values is its own is a group of one: it costs what its own run costs. Groups run
  one after the other.
* **The table of jobs**, `<outdir>/<prefix>.jobs.tsv`, a row per job in the order given:
  `job_id`, `n`, `status` (`ok` or `error`), `exit` (the exit status of the job's own run),
  `group` and `group_size` (0 for a job that stopped before its people were known), `ni_test`
  (people analysed), `n_cvt` (covariates), `ns_test` (association rows after any chromosome selection, even when the GEMMA
  log counts SNPs before selection), `warnings` (lines its run
  would write to standard error that are warnings), `message` (for an error: the line of
  GEMMA, such as `ERROR: Enforce failed ...` or `GSL ERROR: ...`).
* **A job that stops** leaves the other jobs running. In either mode an error
  creating or replacing an output makes the job fail with exit 2. A default-mode
  write error after opening also fails the job. On these errors the batch removes
  regular association and log files for that job, including any earlier result
  at the same name. If a job fails before writing, files from an earlier run can
  still exist. Use a fresh output directory and check the status of every job.
  A stop in what a group shares (a relationship
  matrix that cannot be read, say) stops every job of the group. The standard output and
  standard error of the jobs are not written; the program writes a line of progress per group
  and one at the end on standard error (`-silence` turns them off).
* **Exit status:** 0 every job ended as its run ends with 0; 1 some job did not (see the
  table), or the options themselves stop every run as GEMMA's command line does (then with
  that run's status and message, and no table); 2 a wrong command line or table of jobs, or
  an analysis batch does not run.
* **Memory:** one group at a time: what one run needs, plus per job of the group its
  phenotype, its rotated phenotype and the rows of its results of one block of SNPs.
* `GEMMA_FAST_PLAIN=1` runs every job as its own run, one after the other: the reference the
  shared path is tested against (`tests/batch.rs`).

## Exit status, messages, files

* 0: done.
* 1: GEMMA's own `error!` stops: an unrecognised option (`error! unrecognized option: -x`),
  a value out of range, a file of the fileset that cannot be opened, `-eigen` with two
  traits. The message is GEMMA's, on standard output.
* 130: a check of GEMMA failed. GEMMA then raises SIGINT against itself and dies, which a
  shell reports as 130; gemma_fast ends with status 130 and the same output. The line is
  GEMMA's: `ERROR: Enforce failed for ... in src/FILE.cpp at line N in FUNCTION` on standard
  output, `**** FAILED: ...` on standard error, or `GSL ERROR: ...`. Seen for: a relationship
  matrix, covariate, annotation or `-snps` file that cannot be opened (a fileset, genotype or
  phenotype file that cannot be opened is status 1), a matrix of the wrong size, `-loco`
  without `-a`, a phenotype
  column that is not there, eigenvector files of other people, a singular matrix in the
  multivariate model. What standard output had not yet flushed is lost, as in GEMMA. A
  script that calls GEMMA and treats 130 as "interrupted by the user" must not do so here
  or there.
* 2: the message starts with `gemma_fast:`. Both modes stop on a gzip read error
  or invalid UTF-8 in an identifier or allele. Replace damaged input files and
  convert names consistently to UTF-8 before running again. Other causes include
  the following. Either the text of `selftest`,
  `changes` or `batch -h` could not be written to standard output (`gemma_fast: cannot
  write to standard output: ...`), or the option or analysis is
  not ported (the table above; also `-lmm 9` with several traits), or GEMMA dies without a
  result (`-pace 0`, or a value read as 0 such as `-pace abc`: GEMMA divides by the display
  pace at the first SNP of `-gk`, `-lm`, the multivariate model, `-lmm` on a fileset, and
  `-lmm` on BIMBAM files with fewer than 50 SNPs, and dies of SIGFPE with status 136;
  `-eigen` and `-lmm` on BIMBAM files with 50 SNPs or more do not divide by it and run), or GEMMA reads
  outside its arrays on this input and has no defined result (`-loco` as the last word of
  the command line, a covariate file with fewer rows than there are people or with rows of
  unequal length), or GEMMA reads memory it has not written (the multivariate null model
  or test of a SNP whose first `V_g` or `V_e` is not positive definite, and the
  multivariate null model with `-nri 0` or a value read as 0, see "Things that go wrong"), or, in
  the default mode, the `.bed` file has not the size or the first
  three bytes of these `.bim` and `.fam` files (`gemma_fast: bed_truncated: ...`), or an
  output file could not be written whole (`gemma_fast: output_truncated: ...`).
* A run that stops may leave no log and no output file; a file of an earlier run under the
  same prefix is not removed.

## Things that go wrong

All of these are GEMMA's behaviour. The exact mode reproduces every one; where the default
mode does something else, the entry says so. `docs/GEMMA_NOTES.md` has each with its place
in GEMMA's source.

* **`-loco` with PLINK files leaves no chromosome out**, in both modes. `-gk 1 -loco 2` on a
  fileset writes the matrix of all SNPs, and `-lmm ... -loco 2` tests all SNPs: the same
  files as without `-loco` (but `-a` is still demanded). Only with BIMBAM files does `-loco`
  work. For leave-one-chromosome-out on PLINK data, split the fileset by chromosome yourself.
* **A mixed-model run on BIMBAM files, when the number of analysed SNPs is a multiple of
  20,000** (20,000, 40,000, ...; also when it is 0, that is when the filters or a `-snps` list
  leave no SNP to test: the correction acts there too). GEMMA and `-exact`: status 130 after the
  last SNP, and no `.assoc.txt`. Default mode (`lmm_multiple_20000`): the table is written
  (with 0 SNPs its header alone, as GEMMA does with PLINK files), status 0, and a line says
  so. This is `-lmm` with one trait; the multivariate model, `-lm`, `-gk` and PLINK input
  are not affected in GEMMA either.
* **A genotype file without a final newline** (BIMBAM input). GEMMA and `-exact`: the last
  SNP is lost, the count of SNPs is one less, without a message. Default mode (`last_line`):
  the SNP is read, and a line says so.
* **Windows line ends.** GEMMA and `-exact`: in a BIMBAM genotype file an `NA` in the last
  column, followed by a carriage return, is read as the genotype 0 by the pass that filters
  and counts the SNPs and by the linear model; in a `.bim` file the second allele ends in a
  carriage return; with a `-snps` file no SNP is found. Default mode (`na_cr`): the files
  are those of the same input with Unix line ends, and a line says how many lines were
  affected. Line ends that change nothing in GEMMA give no line.
* **A `.bed` file that was cut short.** GEMMA and `-exact`: not detected. The SNPs beyond the
  cut are read as copies of the last byte that was there; they are filtered or tested like
  any other, and the run ends with status 0. The first three bytes of the file are not
  checked either. Default mode (`bed_truncated`): the run stops before any analysis with
  status 2 and `gemma_fast: bed_truncated: FILE has N bytes; 3 + SNPs x ceil(people / 4) = M
  bytes are expected`; so it does for a file that is too long or does not start with
  `6c 1b 01`. In `batch` every job of that fileset is an `error` with this message.
* **The mixed model on PLINK files, where the fit of a SNP fails** (the likelihood is not a
  number). GEMMA and `-exact`: with `-lmm 1` the row has `beta` and `se` of the SNP before
  it, and `nan` as p-value; with `-lmm 4` it can have the `p_wald` of the SNP before it.
  Default mode (`failed_fit`): these fields are `nan`, and a line says in how many rows.
  With `-exact`, do not read `beta` in a row whose p-value or likelihood is `nan`.
* **A negative variance.** GEMMA and `-exact`: the square root takes the absolute value of a
  negative number, so `se` and the standard errors in the log can be the root of a variance
  estimate that was negative. Default mode (`sqrt_negative`): `nan` for a variance of -0.001
  or less, and a line says how many.
* **An error of GSL after a search for lambda ran out of its 100 steps.** GEMMA and `-exact`:
  ignored for the rest of the run, which goes on with `nan` in the rows concerned. Default
  mode (`gsl_handler`): the run stops with GSL's error and status 130, as it does when the
  same error comes earlier, and a line says that GEMMA would have gone on. No input is known
  that reaches this.
* **A SNP that equals a covariate, tested with the filters off** (`-r2 1 -maf 0 -miss 1
  -notsnp`): its fit is 0/0, and whether GSL meets a value that is not finite there, and
  stops the run with status 130, or the row is written with `nan` or with numbers without
  meaning, depends on the last bits of GEMMA's sums. Both modes do what GEMMA does on that
  input: the default mode computes such a SNP with GEMMA's sums (and then applies its
  corrections: `failed_fit` for the row, and so on). Leave `-r2` on; a stop there says
  nothing about the other SNPs.
* **The multivariate model on traits whose fit runs away** (seen on public data with two
  expression traits with standard deviations near 180 and 449 people): where the EM steps
  of a SNP leave a `V_g` or `V_e` that is not positive definite, GEMMA's Newton step reads
  memory it has not written, and the row it writes depends on the SNPs tested before it
  (the same SNP had two different `beta` in two runs of the pinned binary). Both modes stop
  there with status 2 and `gemma_fast: the multivariate test of a SNP whose first V_g or
  V_e is not positive definite (MphNR): GEMMA reads memory it has not written here, and has
  no defined result`. Tell the user that GEMMA's own rows of such a run are not to be
  trusted, and that the same traits scaled to unit variance ran without it on those data
  (the first 2,000 SNPs of the region; `docs/GEMMA_NOTES.md`, 5.7). The same lines are
  reached in the fit of the null model (a first `V_g` of 0 with `-lmin 0`, two traits of
  six people), where GEMMA stops with `matrix is singular` in some runs and writes
  standard errors near 7e22 or two different tables in others: both modes stop with
  status 2 and `gemma_fast: the multivariate null model with a first V_g or V_e that is
  not positive definite (MphNR): ...`. With `-nri 0` (or `-nri abc`, `-nri 0.5`) GEMMA
  prints `se(Vg)` and `se(Ve)` of the null model from memory it has not written (two runs
  gave 7.33e-158 and 2.27e-158 for one number): status 2 too.
* **The multivariate model amplifies the last digits of the relationship matrix.** With
  three traits, a matrix that differs in the last printed digit of 10 of its 3.8 million
  elements moved `p_wald` by up to 2e-3 relative and a `Vbeta` by 2e-2 on public data.
  That is why `-gk` writes GEMMA's bytes in both modes (a default mode of `-gk` with other
  last digits existed until the held-out review and was removed), and why a matrix from
  another build of GEMMA gives other multivariate results than the pinned binary's.
* **A stream or a disk that cannot be written to.** The program never ends with a panic
  there (`tests/streams.rs`). `gemma_fast changes | head -3`, or `selftest` or `batch -h`
  into a pipe that closed or onto a full disk: one line, `gemma_fast: cannot write to
  standard output: ...`, and status 2, because the text is the whole result. A run of
  GEMMA's command line whose standard output or standard error cannot be written goes on
  without it and writes its files, with its usual status; GEMMA does the same with a full
  disk under a stream, and dies of SIGPIPE (a shell reports 141) when the reader of its
  standard output has gone.
* **An output file that cannot be written whole** (a full disk, a quota, a limit on the
  size of a file). GEMMA and `-exact`: GEMMA tests an output file only when it opens it. A
  write that fails later is not noticed: the file (the matrix, the eigenvectors, the table
  of results, the log) holds what fitted, cut where the first write failed, nothing is
  printed, and the run ends with status 0; the files after it are empty or missing their
  end. Default mode (`output_truncated`): the run stops at the first file that could not be
  written whole, with status 2 and `gemma_fast: output_truncated: FILE could not be written
  whole (the system's reason); the part that was written is removed. ...`; the files
  written before it stay, and no log is written. In `batch` such a job is an `error` with
  this message and has no files, and the other jobs go on. Outside batch mode, a file that cannot be opened at
  all (a directory that does not allow it) is GEMMA's line `error writing file: NAME` on
  standard output and status 0, in both modes. With `-exact`, check the free space before a
  large run, and the rows of `.assoc.txt` against the number of analysed SNPs that standard
  output reports. With `-loco`, count the selected rows separately.
  What the system reports only when the file is closed (some network file
  systems) is not seen by either mode.
* **An option that needs a value and has none** (the last word, or followed by a word that
  starts with `-`) is skipped without a message. `-maf` after `-notsnp` is ignored.
  `-ksnps` is in GEMMA's help and is not an option.
* **`-eigen` and `-lmm -k` use two different eigensolvers** (LAPACK's `dsyev` and `dsyevr`),
  and `-eigen` writes 10 digits: `-lmm -d -u` gives other last digits than `-lmm -k` on the
  same matrix. Both are GEMMA's.
* **Other last digits than your own GEMMA.** A GEMMA built against another BLAS, run on
  several threads, or left to pick the kernels of the processor gives other last digits than
  the pinned binary on one thread with the Haswell kernels, and so than gemma_fast.
* **Speed and memory.** On public data (one run each; [docs/BENCHMARKS.md](docs/BENCHMARKS.md))
  one thread needs 0.63 to 0.76 times GEMMA's CPU time for the relationship matrix and the
  linear model, 0.20 to 0.37 times for the tests of one trait in the default mode (0.39 to
  0.61 with `-exact`), and 1.09 to 1.21 times for the tests of several traits, whose time
  is in products of small matrices per SNP. Threads help where the time is in the tests:
  little on a whole genome of SNPs with few people (reading and writing run on one thread)
  and for `batch` on BIMBAM files. Where the relationship matrix explains nothing of a
  trait, many SNPs go GEMMA's route and the default mode gains less over `-exact`; with
  `-region 1` or `2` (few, wide intervals for the search) most do, and it gains nearly nothing. Memory: 8 bytes per
  pair of people for each matrix held (the relationship matrix until it is decomposed, its
  eigenvectors), and for the tests of one trait pieces of at most 2,048 SNPs as doubles where GEMMA holds blocks of 20,000; the
  multivariate model and `-gk` hold GEMMA's blocks, and `-lm` with a PLINK fileset reads
  the `.bed` file whole. On public data the peak was 0.2 to 0.8 times GEMMA's for the tests
  of one trait, about GEMMA's for several traits, and on the whole genome (6.7 million
  SNPs, 449 people) 1.3 times GEMMA's for `-gk` (2.0 GB) and 1.14 times for `-lm` (3.5 GB).
* **A build with the fused multiply-add instruction:**
  `RUSTFLAGS="-C target-feature=+fma" cargo build --release` lets the compiler use the
  processor's fused multiply-add where the default build calls a function for it. The bytes
  written are the same (the key passes with such a binary). Before fast_core's new kernels it
  needed half the CPU time in the matrix products; those kernels now choose their AVX2 and
  FMA copy at run time, and the gain of such a build was not measured again. It does not
  start on an x86-64 processor without FMA, so it is not the default.

## Do not

* Do not report numbers of the default mode as GEMMA's without saying so: name gemma_fast,
  its version and the mode (README, "How to cite").
* Do not expect BSLMM, variance components, prediction or the debug options.
* Do not expect `-loco` to do anything with PLINK files.
* Do not pass a VCF, BGEN or PGEN file: GEMMA reads none, and neither does this.
* Do not compare with GEMMA on several threads or with other kernels and call a difference
  in the last digits an error of the port: compare with the pinned binary run as above, and
  give gemma_fast `-exact`. A default-mode run differs from GEMMA in the last digits of the
  tests of one trait by design.
* Do not claim it is faster than GEMMA without saying where: on public data, one run each,
  it needs less CPU time on one thread in all but the tests of several traits, where it
  needs 1.09 to 1.21 times GEMMA's; GEMMA needs less memory for `-gk` and `-lm` on a whole
  genome; on simulated cohorts of 4,000 and 8,000 people the gain of the tests of one trait
  shrinks, and GEMMA with several threads was not measured
  ([docs/BENCHMARKS.md](docs/BENCHMARKS.md#where-gemma-is-as-good-or-better)).
* Do not give it more threads than the job has cores: set `GEMMA_FAST_THREADS`.

# Part 2: improving this repository

## Build and test

```bash
./build.sh                      # cargo build --release, copies bin/gemma_fast, runs selftest
cargo test --release            # the bundled answer key (tests/key): 137 runs, every byte, three ways; with the other tests about eight minutes on four cores
cargo test --release --test batch   # gemma_fast batch against the run of each trait, in four ways
cargo test --release --test streams # closed pipes and a full disk under the streams: a message and a status, never a panic
cargo test --release --test modes output_truncated   # an output file that cannot be written whole, in both modes
GEMMA_FAST_ONLY=lmm4_ cargo test --release --test key     # compare only the cases whose name starts so (all are still run)
GEMMA_FAST_SEED=5 cargo test --release --test fast        # the fast path against the plain path on one random cohort again
./examples/run.sh               # the example, compared with GEMMA's stored output
```

`tests/key.rs` runs the whole key three times, on the plain path (`GEMMA_FAST_PLAIN=1`), on
the fast path with one thread and with four (`GEMMA_FAST_THREADS`): each must give GEMMA's
bytes. `tests/fast.rs` draws a cohort at random at every run (the seed is printed when it
fails) and compares every output of the fast path, with 1, 3 and 4 threads and with
speculative results dropped on purpose (`GEMMA_FAST_TEST_BAIL`), with the plain path's; for
the tests of one trait it also holds the default mode without its corrections to the exact
mode's exit status, output, rows and `nan`.
`tests/par.rs` compares the product in column blocks with the one call, every bit.
`tests/batch.rs` runs `gemma_fast batch` on the bundled sets and on a random set of 24 traits
with missing values in many patterns (some shared, some of one trait, one trait missing
everywhere, one constant), on the plain path, with 1, 4 and 3 threads, the last with pieces
of 8 SNPs (`GEMMA_FAST_TEST_PIECE`, which sets the number of SNPs rotated and tested
together; a multiple of 4) and speculative results dropped: every job's files, exit status
and count of warnings must be those of its own run.

No GEMMA is needed for the tests. The key is rebuilt with the pinned binary
(`container/original/gemma_original.def` says where it comes from and checks its SHA-256):
`GEMMA=/path/to/gemma-0.98.5 bash validation/key/make_key.sh`. Nothing in `tests/key/data`,
`tests/key/expected` or `tests/key/manifest.tsv` is edited by hand. A new case is a line in
`tests/key/cases.tsv` (the cases run in order in one directory, so a later one may read
`output/<earlier name>.*`), a new input a function of `validation/key/make_data.py`.

The original must be run as `make_key.sh` runs it: `env --default-signal=INT`, one thread,
Haswell kernels. Without the first, a shell script that runs GEMMA in the background or
under some harnesses hands it an ignored SIGINT, GEMMA's `raise(SIGINT)` does nothing, and
GEMMA runs on past its failed check: other output, another status.

## Which file holds what

| File | Holds |
|---|---|
| `src/gemma.rs`, `src/main.rs` | `gemma.cpp`: the command line (`Assign`), the run of an analysis (`BatchRun`), the log; the refusals of what is not ported; `main`, with `selftest` before it |
| `src/param.rs` | `param.cpp`: the options, reading the files, the checks (`CheckParam`, `CheckData`), the filters, `CalcKin`, writing matrices |
| `src/io.rs`, `src/text.rs`, `src/cstr.rs` | `gemma_io.cpp`: the readers, each with the line function and delimiters of the original; glibc's `atof`, `atoi`, `strtok`; the gzip input |
| `src/kin.rs` | `PlinkKin`, `BimbamKin`: the relationship matrix in blocks of 20,000 SNPs, one `dgemm` per block; on the fast path the same product by its blocks on and above the diagonal and their mirror, the same bits (`add_xxt_by_blocks`) |
| `src/eigenlib.rs` | `lapack.cpp`: the eigendecomposition (fast_core's `dsyev` for `-eigen`, `dsyevr` for the tests), LU through GSL |
| `src/lmm.rs` | `lmm.cpp`: the null model and the tests of one trait (the plain path, and the loop that hands the SNPs of a block to the fast one) |
| `src/lmm_fast.rs` | the fast path of the tests of one trait: the quantities of a block that do not depend on the SNP, computed once; what the original computes twice for one lambda, computed once |
| `src/lmm_stream.rs` | not GEMMA's: the genotypes of the tests of one trait read, rotated and tested in pieces of 64 to 2,048 SNPs (fewer the more people; a multiple of 4, so that the product gives the bits of GEMMA's block of 20,000), for one trait or for the many jobs of a batch at once |
| `src/batch.rs` | not GEMMA's: `gemma_fast batch`, the jobs, their groups by the people analysed, the table of jobs; GEMMA's stops of a job caught (`debug::set_trap`) and its output taken aside (`out::capture`) |
| `src/mvlmm.rs` | `mvlmm.cpp`: the multivariate model |
| `src/lm.rs` | `lm.cpp`: the linear model |
| `src/changes.rs` | not GEMMA's: the two modes (`-exact`, `GEMMA_FAST_EXACT`), the named changes of the default mode, `GEMMA_FAST_OFF`, the line of the log, `gemma_fast changes` |
| `src/improved/` | the routes of the default mode: `lmm1.rs` the tests of one trait (`lmm_sums`, `lmm_logdet`; and the rule by which a SNP whose test is ill-posed goes GEMMA's own route), `kernels.rs` the sums in four lanes (AVX2 and portable, the same bits) and the logarithm of a product |
| `src/par.rs` | not GEMMA's: the switches `GEMMA_FAST_PLAIN` and `GEMMA_FAST_THREADS`, the threads, the rule of speculation (a SNP computed out of turn is kept only if it met nothing the original carries between SNPs), the trial of the default mode (`trial`, `bail`), the product in column blocks |
| `src/mathfunc.rs`, `src/types.rs` | `mathfunc.cpp`; a matrix as GSL holds one |
| `src/debug.rs` | `debug.cpp`: what happens when a check fails (the statuses 130 and 2) |
| `src/out.rs`, `src/fmt.rs` | `std::cout` with its buffer and format state; `%e`, `%f`, `%g` |
| `src/outfile.rs` | an output file as GEMMA's `ofstream` writes one (tested when it is opened, never after: what a failed write leaves), and the stop of the correction `output_truncated` |
| `src/help/` | GEMMA's help texts and licence text, as its binary prints them |
| `src/selftest.rs` | `selftest`: nine cases of the key compiled into the program |
| `tests/key.rs`, `tests/key/` | the answer key and its comparison, on the plain path, one thread and four; `tests/selftest.rs` |
| `tests/fast.rs`, `tests/par.rs` | the fast path against the plain path on fresh random input, in both modes; the product in column blocks against the one call |
| `tests/batch.rs` | `gemma_fast batch` against the run of each job |
| `tests/streams.rs` | standard output and standard error that cannot be written (a closed pipe, `/dev/full`): the program's own commands end with a message and status 2, a run goes on and writes its files, nothing panics |
| `tests/modes.rs` | the whole key in the default mode against the exact mode: what may differ, by how much, that nothing discrete does but where a named correction acted (`CORRECTED` lists the cases); the switches of the modes; one test per correction on input it makes itself; random cohorts with a SNP whose test is ill-posed, on which the two modes must end alike |
| `tests/common/cohort.rs` | the random cohort that `tests/batch.rs` and `tests/modes.rs` share |
| `validation/synthetic/` | the simulated cohorts: `make_bench_data.py` (the generator, seeded, no library; its header says why it stands beside the skill's reference simulator), `scaling_cohorts.tsv` (the cohorts of the benchmark with their seeds), `scaling_cohorts.sha256` (the hashes of their filesets). No data is committed |
| `validation/bench/` | timings on simulated data: `run_bench.sh`, `timed.py`, `many_traits.py`, and the tables `first_measurement.tsv`, `second_measurement.tsv`, `third_measurement.tsv`; `plot_bench.py`, the reference chart script of the port-tool skill, copied unchanged, which draws the charts of `docs/img` (it needs matplotlib and runs no benchmark); `charts.json`, its config (the charts, their titles, the names and roles of the programs); `chart_tables.py`, which writes the tables it draws (`docs/results/charts`) from the two tables of times in `docs/results` |
| `validation/public/` | the public campaign, in the order it is run: `01_download.sh` (the mouse example of GEMMA, the GEUVADIS expression table, the 1000 Genomes 30x panel; `downloads.sha256`), `02_prepare.sh` (the files of the cases; `prepared.sha256`), `cases.tsv`, `03_campaign.py` (GEMMA, `-exact` and the default mode over the cases, timed), `04_compare.py` (the comparison, and `--plant` to show that it finds a difference), `05_tables.py` (the tables of the benchmark) |
| `validation/bench/scaling.sh`, `scaling_cases.tsv` | the simulated cohorts of `validation/synthetic/` made, checked against their hashes, and run through the same campaign and comparison |
| `docs/results/` | the result tables of the public campaign (`public/`) and of the simulated cohorts (`scaling/`): times, counts, no per-variant result; `charts/`, the tables of the charts, written from those by `validation/bench/chart_tables.py` |
| `validation/key/` | what makes the key: `make_data.py` (the synthetic sets), `extra_inputs.py`, `log_filter.py`, `make_key.sh` |
| `examples/` | a runnable example with GEMMA's output |
| `container/` | `Dockerfile` and `gemma_fast.def`, the recipes of the tool's images, built from source by `release.yml` at a release and by nobody by hand; `container/original/` the recipe of the original, which is not built |
| `docs/` | VALIDATION (the bundled key, the public campaign), BENCHMARKS (the benchmark on public data and simulated cohorts; three earlier measurements), IMPROVED_MODE, GEMMA_NOTES; `img/` the charts of the README and of BENCHMARKS, each in a light and a dark version, never edited by hand; `releases/vX.Y.Z.md` the notes of each version |

From [fast_core](https://github.com/fast-genetics/fast_core), pinned by tag in `Cargo.toml`:
`fast_openblas::v039` (OpenBLAS 0.3.9's kernels and the LAPACK it bundles), `fast_gsl::v26`
(GSL 2.6: the tails, the root solvers, LU, `gsl_blas`), `fast_libm` (glibc's functions, and
`v231` for `log1p` and `hypot` of the glibc inside GEMMA's binary).

## Rules for a change

* **A change to a code path that affects results comes with the key rerun:** `cargo test
  --release`, and, for a file under `src/` other than `src/help/` and `src/selftest.rs`,
  the public campaign ([docs/VALIDATION.md](docs/VALIDATION.md#running-the-campaign)): its
  comparison must end with status 0. The output must stay GEMMA's in every byte; do not loosen a comparison, and do not change
  `tests/key` to fit the program.
* **Raising the tag of a shared crate** (`fast_core`) is not a change to a code path that affects
  results: a released routine there never changes a bit, and that repository's CI holds it
  to that. It comes with the bundled key (`cargo test --release`), which CI runs on the pull request, and
  with nothing more; the public campaign is for changes to the code of this repository.
  The pull request is opened by the crate's release, and says whether a routine used here
  was rewritten: then see [CONTRIBUTING.md, "Raising a pin"](https://github.com/fast-genetics/skills/blob/main/CONTRIBUTING.md#raising-a-pin).
* **The order of floating-point operations is part of the result.** Do not reorder a sum,
  replace a division by a multiplication, let the compiler fuse a multiply and an add, or
  link a BLAS.
* **Never call a function of the system's maths library in code that produces results**
  (`f64::exp`, `ln`, `powf` and the like; `sqrt` is exact and allowed). Use fast_core's; a
  routine of GSL, OpenBLAS, LAPACK or glibc that is missing is added there with its own
  answer key, not written here.
* **A speed-up** goes beside the plain path, never in its place, behind a switch that turns
  it off (`GEMMA_FAST_PLAIN=1`; `par::plain()`), and is tested against the plain path
  (`tests/fast.rs`) and the key (`tests/key.rs` runs it three ways). One that changes a byte
  is not a speed-up. The ones that exist are in `src/par.rs` and `src/lmm_fast.rs`.
* **What a SNP's test takes from the SNP before it** is part of the result: the state of
  GSL's error handler, the values a failed fit leaves in place, the work arrays of the
  multivariate model, a warning on standard error, the end of the program. Code that reads
  or changes any of it, writes to standard output or standard error, or ends the program,
  calls `par::check()` first (`debug.rs` and `out.rs` do it for everything that goes through
  them), so that a thread that computes a SNP out of turn drops it and the SNP is computed
  in its turn on the plain path. New carried state without that call is an error the key
  may not find: add a case to `tests/fast.rs` that meets it.
* **The three large products** (`par::dgemm`) are cut into column blocks of a multiple of
  four columns, which gives the bits of the one call (`tests/par.rs`). Do not cut them
  another way, and not by rows, without that test on the new cut. The product `X X'` of the
  relationship matrix is made by its 128 x 128 blocks on and above the diagonal and their
  mirror, over all columns of GEMMA's product or over fewer where the chunks of the kernel
  stay the same (`kin::inner_columns`), with the last row of an odd number of people
  computed, not mirrored: the bits of the one call, in both modes
  (`the_symmetric_product_by_blocks_gives_the_bits_of_the_one_call` in `tests/par.rs`, and
  the key three ways). A form that sums over the filled columns only was the default
  mode's `kin_sym` until the held-out review: it changed the tenth digit of a few elements,
  and the multivariate model amplified that to a p-value on the other side of 0.05, so it
  was removed. Do not bring it back.
* **The exact mode is GEMMA's bytes**, and every test of it stays as it is: `tests/key.rs`,
  `tests/selftest.rs`, `selftest` and `examples/run.sh` run with `GEMMA_FAST_EXACT=1`.
* **A change of the default mode** (a route to GEMMA's answer that gives other last digits)
  is a named entry of `CHANGES` in `src/changes.rs`, checked with `changes::on(name)` (false
  in the exact mode and when named in `GEMMA_FAST_OFF`), with its code in `src/improved/`
  and a small hook in GEMMA's file. Its sums are in an order the program fixes: the same on
  every processor and number of threads, explicit `mul_add` where a fused operation is
  meant, no function of the system's maths library. It comes with its bound in
  `tests/modes.rs` (which must also show that nothing discrete differs: a test, a row, a
  `nan`, a p-value across 5e-8 or 0.05, the optimum of lambda; the bound a document
  states is the bound the test enforces, and the test of random option sets,
  `the_speed_ups_stay_within_the_bounds_under_random_options`, holds it away from the
  default options too), its section in
  `docs/IMPROVED_MODE.md` with what was measured on the key and on simulated cohorts, and a
  row of the README's folded section. A route that changes a discrete result is not taken.
  `GEMMA_FAST_TEST_DIGITS=N` (for this measurement only) writes `.assoc.txt` with N digits.
* **Where an outcome hangs on the last bits of GEMMA's sums, the sums are GEMMA's.** The
  tests of one trait compute a SNP by the default mode's route only as a trial
  (`well_posed` in `src/improved/lmm1.rs`, inside `par::trial`), whose result is taken if
  every pivot of `Pab` is above 1e-8 of its diagonal element at every lambda met, every
  value is finite, no decision of the search is within rounding (the sign of the derivative
  at the grid and at every point of Brent's search, an iterate at an end of the range, a
  step of Newton's method against the tolerance that ends it, the point that Brent's method
  hands to Newton's method and the test that ends Brent's, two optima that tie) and no place was met
  that calls `par::check`. Every other SNP is computed in its turn by `Lmm::plink_snp` or
  `Lmm::bimbam_snp`, as in the exact mode. The trial must stay a function of the SNP and
  the null model alone (nothing read from the SNPs before, nothing written), and a new
  place in that route where a stop, a warning, a `nan` or a choice could fall on the other
  side by rounding gets a check that ends the trial. The test is
  `the_modes_end_alike_where_a_test_is_ill_posed` (`tests/modes.rs`: the exact mode against
  the default mode with the corrections off, on cohorts that parted before the rule and on
  fresh ones; `GEMMA_FAST_PARTING_COHORTS=N` for more), and `alike` in `tests/fast.rs`.
  `GEMMA_FAST_TEST_ROUTES=1` (for measurements) counts the SNPs that went GEMMA's route and
  why. Where the relationship matrix explains something of the trait it is about none (none
  of 353,247 tests on the mice of the public campaign); where it explains nothing it is
  many (2.2% of 25 million tests on the 449 people, up to a quarter in one case; 9,519 of
  94,635 in the key, including the cases with `-region 1`).
* **A correction** of an error of GEMMA is a named entry of `CHANGES` too, whose text starts
  with `correction. ` (a speed-up's with `speed-up. `) and whose name is in `CORRECTIONS`;
  eight exist. It is checked with `changes::on(name)` at the one place where GEMMA slips,
  and it acts in the default mode only: the exact mode does not change by a byte. When it
  changes what a run writes it calls `changes::note(name, count)`, which gives the line of
  the log and of standard error (the text is in `changes::note_lines`); it does not call it
  when it changed nothing, so that a line means a changed result. `note` calls
  `par::check()`, so a SNP computed out of turn that meets a correction is computed again in
  its turn; state a correction carries from SNP to SNP follows the rule above, with a case in
  `tests/fast.rs` (the cases `*_brent1` and `lm4_short_bed` are there for the corrections).
  In `batch` the notes of a job go to that job's log (`tests/batch.rs` holds a job to its own
  run). A stop of a correction is `debug::stop` (status 2, `gemma_fast: <name>: ...`). It
  comes with a test of its name in `tests/modes.rs` that makes its input and shows the error
  in the exact mode, the corrected result by a route that does not rest on the correction
  where there is one (the same input without the fault), `GEMMA_FAST_OFF=<name>` giving the
  exact mode's files, and the line exactly when the correction acted; with its row in
  `CORRECTED` of that file for every case of the key it changes (the bound test fails on a
  case that a correction changes and that is not named there); with its long form and its
  `**Upstream:**` mark in `docs/GEMMA_NOTES.md`, its count in section 7 there, and its
  paragraph in the README's folded section. Only a slip is corrected, where the right
  outcome follows from GEMMA's own text; what would be a choice of method (`-loco` with
  PLINK files) is the maintainers' decision. `selftest` has no case for the corrections: it
  is the exact mode's check against GEMMA's bytes. `GEMMA_FAST_TEST_BRENT_STEPS=N` (for the
  tests only) holds Brent's search for lambda to N steps, which is the only known way to
  reach `gsl_handler`.
* **What GEMMA leaves undefined is refused, not guessed** (`debug::undefined`: status 2), and
  what is not ported is refused by name (`debug::not_ported`).
* **No code that only one architecture can run** without a portable path beside it: the
  AVX2 sums of `src/improved/kernels.rs` have their portable form, with the same operations,
  and a test that compares the two. Check the other targets before pushing: `cargo check
  --release --tests --target aarch64-apple-darwin` (and `x86_64-pc-windows-msvc`, `aarch64-unknown-linux-gnu`), after
  `rustup target add`. That is weaker than running the tests there.
* **CI:** `ci.yml` runs the secret scan, the build, `selftest` and the key on Linux x86-64,
  once per pull request and on main (about eleven minutes a run). `release.yml` checks on
  every pull request and push to main that a new version has its notes, and when a new
  version reaches main it builds and tests the Linux x86-64 binary (in manylinux2014, the
  bundled key included) and the Apptainer image, tags the commit, publishes the release and
  pushes the Docker image. Started by hand (the command is at the top of the file) it
  builds and tests both and publishes nothing: do that once when `container/gemma_fast.def`,
  `container/Dockerfile` or the build changes. No workflow runs on macOS, Windows or Linux
  arm64. Both files are the templates of the port-tool skill; where `release.yml` differs
  (the toolchain of the build, its time limit) its header says so. Count the billed minutes
  at a release with `ci_minutes.sh` of the port-tool skill and report the number.
* **Benchmark charts:** they follow the organisation's one style (the port-tool skill,
  "The charts"): `validation/bench/plot_bench.py` is the skill's reference script, copied
  and not edited; take a new copy when the skill's changes. What is this tool's is in
  `validation/bench/charts.json` (titles, subtitles, names and roles) and
  `validation/bench/chart_tables.py` (which numbers). After a new run of the public campaign
  or of the simulated cohorts has replaced the tables of `docs/results`, run
  `python3 validation/bench/chart_tables.py` and
  `python3 validation/bench/plot_bench.py validation/bench/charts.json`, and commit
  `docs/results/charts` and `docs/img` with the tables; the numbers in the alternative
  texts and captions of the README and of `docs/BENCHMARKS.md` are then to be read again.
  Grey is GEMMA, light blue `-exact`, blue the default mode, in every chart; a subtitle says
  the unit, the threads, how often each command was run and whether the data are public or
  simulated. No chart is edited by hand.
* **Releasing:** a release is made by merging a pull request: raise `version` in
  `Cargo.toml` (and in the `gemma_fast` entry of `Cargo.lock`), write
  `docs/releases/vX.Y.Z.md` (what changed, and any result that changes), and put the new
  version into the state line of this file and into the sentences of the README's "How to
  cite". A new version without its notes fails the pull request. When it is merged,
  `release.yml` does the rest; nobody makes a tag or an image by hand, and no binary is
  released for the other platforms. What is known and open at a release is listed in
  `docs/VALIDATION.md` under "Known and open". See [CONTRIBUTING.md](CONTRIBUTING.md) and
  the organisation's rules linked there.

## What must never be written here

This repository is public, with its whole history: every
commit of every branch, commit messages, branch names, release files, container images, CI
logs, and the text of issues, pull requests and their comments. A session that has worked on
a cluster or with private data knows things that must not arrive here. Before every commit,
push, issue, pull request and comment, read what you are about to write and look for:

* **Restricted data and what is derived from it:** genotypes, per-variant statistics, LD
  matrices, per-locus or per-sample results. Aggregate counts and timings of a private run
  may be reported, marked as private, if its data access agreement allows it; if you do not
  know that it does, ask.
* **What identifies an unpublished analysis:** the names of its cohorts, datasets, traits or
  studies, its dates, its design, the names of its pipeline stages, its file layout. Write
  "a private production run", not what it was.
* **Where the work ran:** the names of clusters, partitions, queues, accounts and projects,
  host names, user names, home and scratch paths, job logs and job ids.
* **Credentials:** tokens, keys, passwords, and the contents of environment variables.
* **Links into private places:** private documents, internal chats, private repositories.

Test data and examples are synthetic or public and downloadable, never a piece of private
data cut small. Validation scripts that are committed run on public data only; a script
written for a private run stays out of the repository.

If you are not sure whether something may be said, do not write it: describe it in general
terms and ask the person who directs the work. If you find that something of this kind is
already in the repository, in an issue or in a pull request, say so to that person at once,
without repeating it in a new public text, and do not rewrite history on your own.

## Contributing, and where the work is tracked

The organisation's rules are written in one place and hold here:
[CONTRIBUTING.md of fast-genetics/skills](https://github.com/fast-genetics/skills/blob/main/CONTRIBUTING.md).
Read it before starting work: where issues are filed and how work is tracked, who merges a
pull request (the rule differs for members of the organisation and for contributors from
outside), and the bar a tool must meet. The method for making a tool is the
[`port-tool` skill](https://github.com/fast-genetics/skills/blob/main/plugins/fast-genetics/skills/port-tool/SKILL.md).
