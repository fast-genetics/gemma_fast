# Notes on GEMMA 0.98.5

What a result of GEMMA rests on, and the errors and oddities of the original that gemma_fast
reproduces. There is one mode: nothing listed here is corrected. Source places are those of
the tag `v0.98.5` of https://github.com/genetics-statistics/GEMMA (`src/`). Each note says
how it is known: **run** (seen in the pinned binary and in gemma_fast, same output), **key**
(a case of the bundled key shows it), or **source** (read in the source and followed in the
port; no run of the binary shows it yet).

## 1. What a result rests on

**1.1 The BLAS kernel and the threads.** The static binary holds OpenBLAS 0.3.9 with every
kernel and picks one for the processor at start. The sums of `dgemm`, `dgemv`, `ddot` and of
the LAPACK routines above them are formed in an order that depends on the kernel and on the
number of threads, so the last digits of the relationship matrix, of the eigenvectors and
of everything after them do too. The pinned original is the binary with
`OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1`; gemma_fast follows that order
(`fast_openblas::v039`). [source: the binary's log lines `## OpenBlas`, `##   arch`,
`##   threads`; measured before the port, fast-genetics/skills issue 55]

**1.2 Two eigensolvers.** `lapack_eigen_symmv` (`lapack.cpp`) calls LAPACK's `dsyev` when
its argument `flag_largematrix` is 1 and `dsyevr` (all eigenvalues, `ABSTOL` 1e-7) otherwise.
`-eigen` passes 1, the association tests pass 0. The eigenvectors that `-eigen` writes are
therefore not the ones `-lmm -k` computes for itself, and they are written with 10
significant digits: `-lmm -d -u` gives other last digits than `-lmm -k`. `EigenDecomp_Zeroed`
sets eigenvalues below 1e-10 to 0 and warns when more than one is negative. [key:
`lmm4_small_du` against `lmm4_small`]

**1.3 The numbers of the input.** Text is read with `strtok` and the C library's `atof`,
`atoi`, `atol`: a field that is not a number reads as 0, a number followed by other
characters reads as the number. Which line function a reader uses differs from reader to
reader (see 3.2). [source: `gemma_io.cpp`]

**1.4 The numbers of the output.** `.assoc.txt` is written with `scientific` and 6 digits,
matrices and eigenvectors with 10 significant digits (`PARAM::WriteMatrix`), the log with
the default 6. [key]

**1.5 Standard output loses its decimals after the first progress bar.** `ProgressBar`
(`gemma_io.cpp`, line 69) writes `cout << setprecision(0) << fixed` and never sets the
stream back, so every double printed to standard output later in the run has no decimals
(`pve estimate =0`, `se(pve) =0`). The log file has its own stream and the full values.
[key: the standard output of every `lmm*` case]

## 2. Where GEMMA stops

**2.1 A failed check kills the program with SIGINT.** `enforce`, `enforce_msg`, `fail_msg`
and `fail_at_msg` (`debug.h`) and GEMMA's handler of GSL errors (`debug.cpp`) print a line
and call `std::raise(SIGINT)`, "keep stack trace for gdb". From a shell the status is 130.
What `cout` had buffered is not written. A parent that started GEMMA with SIGINT ignored
gets a GEMMA that runs on past the failed check (see `docs/VALIDATION.md`, "Making it").
gemma_fast prints the same line, drops its unflushed standard output and exits with 130.
[key: the seven `err_*` cases with status 130]

**2.2 Three ways to report a missing file.** A fileset, a genotype file or a phenotype file
that cannot be opened: `error! fail to open ...` on standard output, status 1 (the readers
of `gemma_io.cpp`). A relationship matrix, covariate, annotation or `-snps` file: `ERROR:
Enforce failed for file_kin NAME: open file in src/param.cpp at line 934 in CheckParam`,
status 130 (`PARAM::CheckParam`). [key: `err_no_bed`, `err_no_k`; run for the others]

**2.3 `-loco` as the last word of the command line.** `GEMMA::Assign` (`gemma.cpp`, line
1119) has `assert(argv[i + 1])`, which the release build does not compile in, and then reads
the string behind the end of the arguments: the binary dies with a segmentation fault
(status 139). gemma_fast refuses the command line with status 2. [run]

**2.4 An option without its value is skipped.** `Assign` tests `argv[i + 1] == NULL ||
argv[i + 1][0] == '-'` for nearly every option and then `continue`s: no message, the default
stays. So `-maf -0.1` is no option at all. `-maf` after `-notsnp` is ignored (`maf_level` is
-1 by then). [source: `gemma.cpp`, `GEMMA::Assign`]

**2.5 `-ksnps` is in the help and is not an option.** `PrintHelp` lists it (`gemma.cpp`,
line 468); `Assign` has no branch for it, so it is an "unrecognized option", status 1. [key: `err_ksnps_unrecognised`]

**2.6 `-lmm 9` is taken.** The number after `-lmm` is added to 0 without a check of its
range; 9 is the mode `M_LMM9` (the score and likelihood ratio tests, no file columns of its
own for one trait) and runs to the end with status 0. [key: `err_bad_lmm`] With several
traits the multivariate writer prints variables that were never set; gemma_fast refuses
that with status 2. [source: `mvlmm.cpp`]

## 3. Reading the input

**3.1 A truncated `.bed` file is not detected.** `ReadFile_bed` and the passes of the
analyses (`gemma_io.cpp`, `lmm.cpp`, `lm.cpp`, `mvlmm.cpp`) read one byte at a time with
`infile.read(ch, 1)` and never test the stream. After the end of the file the read fails and
leaves the last byte in `ch`; every later genotype is decoded from that byte. The three
magic bytes are read and not compared with anything. A `.bed` file of the set `tiny` cut
from 123 to 100 bytes gives 20 analysed SNPs instead of 24, results for all of them, and
status 0. [run]

**3.2 Three line functions, and what a carriage return does.** `safe_get_line`
(`gemma_io.cpp`) is `std::getline` unless `-legacy` is given; `safeGetline` is GEMMA's own
and takes `\n`, `\r\n` and `\r` as line ends. The first pass over a BIMBAM genotype file
(`ReadFile_geno`, which filters and counts the SNPs) and the linear model (`lm.cpp`) use
`std::getline`; `BimbamKin`, the mixed model (`LMM::Analyze`) and the multivariate model use
`safeGetline`. With Windows line ends the carriage return therefore stays in the last field
of a line in the first group. There the test for a missing value is `strcmp(ch_ptr, "NA")`,
which `"NA\r"` fails, and `atof("NA\r")` is 0: a missing genotype of the last person becomes
the genotype 0, in the filter and in the linear model. On the set `tiny` with an `NA` in the
last column of one SNP, the Unix file gives 23 analysed SNPs (the SNP is filtered for its
missing values) and the same file with Windows line ends 24. [run]

**3.3 `BimbamKin` takes every field that starts with `NA` as missing**
(`strncmp(field, "NA", 2)`, `gemma_io.cpp`, line 1479), the other readers only the exact
`NA`. [source]

**3.4 A genotype file without a final newline loses its last SNP.** `ReadFile_geno` loops
`while (!safe_get_line(infile, line).eof())`: the last line, read up to the end of the file
without a newline, sets `eof` and is dropped. The set `tiny` without its last line's newline
gives 38 SNPs in total instead of 39, and one row less in the results. [run]

**3.5 Phenotypes of a fileset.** `ReadFile_fam` takes `-9` and `NA` as missing. With
`-bfile` and `-p` together the phenotype file replaces column 6. [key: `gk1_small_pfile`,
`lmm4_small_pfile`]

**3.6 Covariates.** `PARAM::CheckCvt` clears `indicator_cvt` and then reads it
(`param.cpp`, line 1972); a covariate file with fewer rows than there are people, or with
rows of unequal length, is read outside its vectors. gemma_fast refuses these inputs with
status 2. [source]

## 4. The relationship matrix

**4.1 Blocks of 20,000 SNPs, one product per block.** `PlinkKin` and `BimbamKin` fill a
matrix of people by 20,000 columns (`K_BATCH_SIZE`, `param.h`) and add its product with its
transpose to the result when the columns are used up and once at the end, always over all
20,000 columns (the unused ones are zero). The order of the sum inside `dgemm` over 20,000
columns is part of the result. [key: `gk1_wide`, 21,000 SNPs]

**4.2 `-loco` does nothing to a matrix from a fileset.** `PARAM::CalcKin` (`param.cpp`,
line 1300) calls `PlinkKin(file_str, indicator_snp, a_mode - 20, d_pace, matrix_kin)`, which
takes no set of SNPs (the comment beside it: "FIXME: LOCO nyi"), and
`BimbamKin(..., setKSnps, ...)`, which does. With `-bfile ... -gk 1 -loco 2` the matrix is
that of all chromosomes. `CheckParam` still demands `-a` (line 929); the check "LOCO does
not work with PLink (yet)" is commented out (line 926). [key: `gk1_small_loco` and
`gk1_small_loco3` write the bytes of `gk1_small`; `gk1_small_loco_bimbam` does not]

## 5. The association tests

**5.1 `-loco` does nothing to the tests on a fileset either.** `PARAM::ReadFiles` reads the
annotation into `mapRS2chr` only in its BIMBAM branches, so with a fileset
`LOCO_set_Snps(setKSnps, setGWASnps, mapRS2chr, loco)` (line 499) leaves both sets empty,
and `LMM::AnalyzePlink` does not look at `setGWASnps`. All SNPs are tested. [key:
`lmm4_small_loco` and `lmm4_small_loco3` write the bytes of `lmm4_small`]

**5.2 The mixed model on BIMBAM files stops at a multiple of 20,000 SNPs.** `LMM::Analyze`
(`lmm.cpp`) collects the SNPs in blocks of `LMM_BATCH_SIZE` (20,000) and ends with
`batch_compute(c % msize)` (line 1639) for the rest. When the number of analysed SNPs is a
multiple of 20,000, or 0, the rest is 0 columns, and the product over them fails GEMMA's
own check: `ERROR: Enforce failed for N>0 in src/fastblas.cpp at line 194 in
fast_cblas_dgemm`, status 130. The rows already computed are not written: there is no
`.assoc.txt`. With 20,000 analysed SNPs of the set `wide` the run stops so; with 19,999 it
finishes. The multivariate model, the linear model and the relationship matrix on the same
20,000 SNPs finish. [run]

**5.3 `-lmm 1` on a fileset keeps the previous SNP's effect where a fit fails.**
`LMM::AnalyzePlink` declares `beta`, `se`, `p_wald` and the others before its loop over the
SNPs, and has `if (!isnan(logl_H1)) CalcRLWald(...)` (line 1865). When the likelihood of a
SNP is not a number, `beta` and `se` are not set for it and the row is written with the
values of the SNP before (with `-lmm 4`: with those of the score test, which ran first, "3
is before 1, for beta"), and with the p-value left from before as well or `nan`. [source;
no input that makes a fit fail has been found, so no run shows it]

**5.4 The square root of a negative number.** `safe_sqrt` (`mathfunc.cpp`, line 122) begins
`if (fabs(d < 0.001)) d1 = fabs(d);`: the comparison is inside `fabs`, so the test is true
for every `d` below 0.001 and the root is that of the absolute value. The branch that
returns `nan` for a negative number cannot be reached. Standard errors (`se` of the mixed
model, the standard errors of the null model in the log) are roots of the absolute value of
their variance. [source]

**5.5 GSL's error handler can stay off.** `CalcLambda` (`lmm.cpp`, line 1940) switches GSL's
handler off around its root search (line 2033) and on again after it (line 2075). When
Brent's method has not converged after its 100 steps, the function leaves the loop over the
intervals with `break` before the handler is restored: for the rest of the run GSL errors
return a code instead of stopping the program. gemma_fast keeps the same state. [source]

**5.6 The linear model without a genotype file**, and the log of a multivariate analysis
that left no estimates, read outside GEMMA's arrays; gemma_fast refuses both with status 2.
[source]

## 6. The log

`GEMMA::WriteLog` writes the version, the build, the command line, the date in local time
and the counts and estimates of the run. gemma_fast writes `## Build profile = gemma_fast
VERSION`, describes the kernels it follows in `## OpenBlas`, and writes the date in UTC;
these lines, and the computation times, are not compared. The multivariate model's time for
`UtX` is written as 0. A run with `-p` and a fileset reads the phenotype file twice, as the
original does. [key, for the lines that are compared]

## 7. Errors that could be corrected

None is. The default mode that exists ([IMPROVED_MODE.md](IMPROVED_MODE.md)) changes only
the order of some sums and keeps every one of these. A later change of that mode could
correct, each behind a named switch: `-loco` with a
fileset (4.2, 5.1), the stop at a multiple of 20,000 SNPs (5.2), the lost last SNP (3.4),
the carriage return (3.2), the truncated `.bed` file (3.1), the effect of the previous SNP
(5.3), `safe_sqrt` (5.4). Whether to have such a mode is the maintainers' decision.
