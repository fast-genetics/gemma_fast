# Notes on GEMMA 0.98.5

What a result of GEMMA rests on, and the errors and oddities of the original. The exact mode
(`-exact`) reproduces every one of them. The default mode corrects eight (2.8, 3.1, 3.2, 3.4,
5.2, 5.3, 5.4, 5.5; section 7 lists them with their names) and reproduces the rest. Source places
are those of the tag `v0.98.5` of https://github.com/genetics-statistics/GEMMA (`src/`). Each
note says how it is known: **run** (seen in the pinned binary and in gemma_fast's exact mode,
same output), **key** (a case of the bundled key shows it), **test** (a test of
`tests/modes.rs` makes the input and shows it in the exact mode), or **source** (read in the
source and followed in the port; no run of the binary shows it yet).

**The marks `Upstream:`.** Every error has a line that says whether it is to be reported to
GEMMA's maintainers, by the rule of the port-tool skill (step 7, "Reporting an error to the
original"): `report` where GEMMA gives a wrong number or a wrong selection without a stop and
without a warning on input reachable through documented options, or where a documented
feature cannot run at all. The maintainer of this repository read the drafts and approved
four, which were filed on 16 December 2026 (3.2, 3.4, 5.3, 5.4); the others were judged
again by the rule and are marked `not reported` with the reason. For the marks, the source of GEMMA's
default branch was read at commit `ce5e778` (10 December 2025, 38 commits after `v0.98.5`,
the head on 16 December 2026, read from a full clone of that day): every error below is
unchanged there, the lines of 5.7 included; where a line number has moved, the note gives
the one of the tag. Two things that are not errors differ at that commit: `-eigen` goes
through `EigenDecomp_Zeroed` (1.2), and the rule that sets a small `P_yy` to a floor was
changed. No release was made after 0.98.5. GEMMA's issues and pull requests, open and
closed, were searched on 15 and 16 December 2026 through GitHub's search, which returns
the text of each issue; the comments under an issue could not be read from the session
that wrote this (issue 280 and its one comment were read when the reports were filed), and
GEMMA's mailing list was not searched. GEMMA's README says that
development moved to PanGEMMA in December 2024; its source was read at commit `c1a4e32`
(18 November 2026): the lines of 2.5, 2.8, 3.1, 3.2, 3.4, 5.3, 5.4 and 5.7 are there as in
GEMMA, and `-loco` with a fileset (4.2, 5.1) stops there with a message. The suggested
changes of the reports were tried on a build of the tag `v0.98.5` (g++ 13, GSL 2.7.1,
OpenBLAS 0.3.26), not on the pinned binary.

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
`lmm4_small_du` against `lmm4_small`] (At `ce5e778` `-eigen` calls `EigenDecomp_Zeroed` with
the flag 0, so the two are one there; this note is about 0.98.5.)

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
**Upstream:** not reported: cosmetic output.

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
**Upstream:** not reported: a stop on malformed input.

**2.4 An option without its value is skipped.** `Assign` tests `argv[i + 1] == NULL ||
argv[i + 1][0] == '-'` for nearly every option and then `continue`s: no message, the default
stays. So `-maf -0.1` is no option at all. `-maf` after `-notsnp` is ignored (`maf_level` is
-1 by then). [source: `gemma.cpp`, `GEMMA::Assign`]
**Upstream:** not reported: malformed input (a command line with a value missing; it is
skipped without a stop, and no run of ours shows a wrong result that follows from it).

**2.5 `-ksnps` is in the help and is not an option.** `PrintHelp` lists it (`gemma.cpp`,
line 468); `Assign` has no branch for it, so it is an "unrecognized option", status 1. [key: `err_ksnps_unrecognised`]
**Upstream:** not reported: the manual does not name the option, so it is a slip of the
help text and not a documented feature that cannot run, and the rule reports only the most
severe errors. It is not only a line of the help: the code that would serve it is there (`param.cpp`, line 158,
reads `file_ksnps` into the set that `BimbamKin` filters by) and nothing sets
`file_ksnps`. The manual does not name the option. No issue on it was found (searched:
`ksnps`; the hits, issue 202 and pull request 63, are about other things).

**2.6 `-lmm 9` is taken.** The number after `-lmm` is added to 0 without a check of its
range; 9 is the mode `M_LMM9` (the score and likelihood ratio tests, no file columns of its
own for one trait) and runs to the end with status 0. [key: `err_bad_lmm`] With several
traits the multivariate writer prints variables that were never set; gemma_fast refuses
that with status 2. [source: `mvlmm.cpp`]
**Upstream:** not reported: `-lmm 9` is not a documented option (GEMMA's own commit
`145fa09` added it as a test mode), so neither kind of the rule holds.

**2.7 `-pace 0` is a division by zero.** The display pace is the number of SNPs between two
updates of the progress bar, and GEMMA tests `t % d_pace == 0` for every SNP (`PlinkKin`,
`BimbamKin`, `lm.cpp`, `lmm.cpp`, `mvlmm.cpp`). With `-pace 0`, or a value `atoi` reads as 0
(`-pace abc`, `-pace 0.5`), the processor raises SIGFPE at the first SNP and the program
dies with status 136, without a message and without a file. Two analyses do not divide by
it: `-eigen`, which counts no SNP, and `-lmm` with one trait from a BIMBAM file, whose
tests take `max(SNPs / 50, d_pace)` as their step (`LMM::Analyze`), so that with 50 SNPs or
more the run ends as with any other pace, and with fewer it dies as the others.
gemma_fast refuses the runs that would divide by it, with status 2, in both modes
(`gemma_fast: -pace 0: GEMMA divides by the display pace here and dies of a division by
zero (SIGFPE), and has no result`), and runs the two that do not, with GEMMA's bytes.
[runs; the key's eight `refused_pace0_*`, `pace0_eigen_small` and `pace0_lmm4_small_bimbam`;
test `pace_0_is_refused_wherever_gemma_divides_by_it`]
**Upstream:** not reported: the value has no meaning, and the death is at once.

**2.8 An output file that cannot be written whole is left cut short, with status 0.** Every
writer of GEMMA opens its file and tests the stream once, there: `ofstream outfile(...); if
(!outfile) { cout << "error writing file: " << ... << endl; return; }` (`lmm.cpp`, line 106,
`LMM::WriteFiles`; the same in `lm.cpp`, line 88, `mvlmm.cpp`, line 122, `param.cpp`, lines
1822, 1852 and 1893 for the matrices and vectors, and `gemma.cpp`, line 3141, for the log).
After that the stream is written to and closed (`outfile.close(); outfile.clear();`) and
never tested again. A write that fails (a full disk, a quota, a limit on the size of a
file) sets the stream's error state, every later `<<` does nothing, and the run ends with
status 0 and without a word: the file holds what fitted. With the output directory on a
file system of 16 kB, `-lmm 4` on the set `small` (346 rows, 45,722 bytes) left a table of
16,384 bytes and an empty log; `-gk 1` on 64 kB left 65,536 of the matrix's 332,353 bytes;
`-eigen` left the eigenvectors cut and the file of eigenvalues, written after them, empty.
The same was seen with a limit on the size of a file (`ulimit -f` with SIGXFSZ ignored) and
with the output file as a link to `/dev/full`. Only a file that cannot be opened gives the
line `error writing file:`, and then too the status is 0. [runs of 16 December 2026; test
`output_truncated_a_file_that_cannot_be_written_whole_stops_the_run`]
**Upstream:** not reported: a full disk is not an input that a user reaches through
documented options, which the rule asks for. What GEMMA writes is a table of results or a
matrix that lacks its last rows, beside status 0 and no warning. No issue on it was found (searched:
`disk full`, `no space left`, `truncated output`, `incomplete output`, `ofstream`,
`truncated`).
**Default mode (`output_truncated`).** A write that fails is remembered. When the file is
closed, the part that was written is removed (if it is a regular file) and the run stops
with status 2: `gemma_fast: output_truncated: FILE could not be written whole (No space
left on device (os error 28)); the part that was written is removed. ...`. In a single
run, earlier complete files stay. An open failure keeps GEMMA's diagnostic and
status 0 in either mode.

In a batch, failure to create or replace a job's output gives that job status 2
in either mode. A short write after opening gives status 2 in the default mode
and can leave a partial file with status 0 in exact mode. On a detected output
error, gemma_fast tries to remove both regular files for that job (the table and
the log) and continues with other jobs. Both modes can miss errors reported
only at close.

## 3. Reading the input

**3.1 A truncated `.bed` file is not detected.** `ReadFile_bed` and the passes of the
analyses (`gemma_io.cpp`, `lmm.cpp`, `lm.cpp`, `mvlmm.cpp`) read one byte at a time with
`infile.read(ch, 1)` and never test the stream. After the end of the file the read fails and
leaves the last byte in `ch`; every later genotype is decoded from that byte. The three
magic bytes are read and not compared with anything. A `.bed` file of the set `tiny` cut
from 123 to 100 bytes gives 20 analysed SNPs instead of 24, results for all of them, and
status 0. [run; test `bed_truncated_a_bed_file_of_the_wrong_size_stops_the_run`]
**Upstream:** not reported: it needs a file that GEMMA's own route does not produce and
that no user writes on purpose (a copy that was interrupted), and it was not met on public
data. What GEMMA writes is wrong numbers for every SNP behind the cut, status 0, no warning. No issue names the
cause (searched: `truncated bed`, `bed file size`, `truncated`). The open issue 280
("Identical P-Values at end of run", a fileset, `-lmm 4`) describes what such a file would
give; whether this is its cause is not known.
**Default mode (`bed_truncated`).** Before the first pass over a fileset the size of the
`.bed` file is compared with 3 + SNPs x ceil(people / 4) bytes (the lines of the `.bim` and
`.fam` files) and its first three bytes with `6c 1b 01`. If either is wrong the run stops
with status 2 before any analysis and writes no file:
`gemma_fast: bed_truncated: tiny.bed has 100 bytes; 3 + 40 SNPs x 3 bytes (12 people) = 123
bytes are expected. ...`. A file that is longer than expected is refused in the same way:
it does not belong to these `.bim` and `.fam` files, and PLINK refuses it too. In `gemma_fast
batch` every job of such a fileset is marked `error` with this message.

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
missing values) and the same file with Windows line ends 24. The other readers that use
`std::getline` keep the carriage return too: `ReadFile_bim` (line 531; the second allele of
every SNP ends in a carriage return, in the table of results as well), `ReadFile_snps`
(line 165; every name of a `-snps` list ends in one, so no SNP of the list is found and the
analysis has 0 SNPs), and the readers of a relationship matrix and of an eigendecomposition
(lines 1190, 1242, 1323, 1372), where the carriage return is harmless unless a line ends in
a separator before it (then it is one more field, read as 0). The readers of phenotypes,
covariates, the annotation and the `.fam` file use `safeGetline` and are not affected.
[run; test `na_cr_a_carriage_return_is_not_part_of_the_last_field`]
**Upstream:** reported: https://github.com/genetics-statistics/GEMMA/issues/311 (16 December 2026).
A missing genotype is read as the genotype 0, and a `-snps` list
selects nothing, without a stop or a warning, on a file with Windows line ends (the first
kind of the rule). No issue on it was found (searched: `carriage return`, `CRLF`, `windows
line endings`, `line endings`, `dos2unix`; the one hit, issue 49, is about GEMMA's own source
files).
**Default mode (`na_cr`).** A carriage return at the end of a line is not part of its last
field, in every reader named above. The files written are the bytes of the run on the same
file with Unix line ends. The run says how many lines GEMMA would have read otherwise: the
lines of a genotype file that end in `NA` and a carriage return, every line of a `.bim` or
`-snps` file with one, the lines of a matrix where it would be a field of its own. Windows
line ends that change nothing in GEMMA (a genotype file whose lines end in a number) are not
counted and give no line.

**3.3 `BimbamKin` takes every field that starts with `NA` as missing**
(`strncmp(field, "NA", 2)`, `gemma_io.cpp`, line 1479), the other readers only the exact
`NA`. [source]
**Upstream:** not reported: malformed input (a field such as `NAN` or `NA1` is no genotype).
The default mode does not change it either: it is not the carriage return's error, and what
a field `NAx` should mean is not defined.

**3.4 A genotype file without a final newline loses its last SNP.** `ReadFile_geno` loops
`while (!safe_get_line(infile, line).eof())`: the last line, read up to the end of the file
without a newline, sets `eof` and is dropped. The set `tiny` without its last line's newline
gives 38 SNPs in total instead of 39, and one row less in the results. Only this reader has
the slip: the readers of phenotypes, covariates, the annotation and PLINK's text files loop
on `safeGetline(...).eof()` or on `getline` and read a last line without its newline, and
so do the later passes over the genotype file (which read as many SNPs as the first pass
counted). [run; test `last_line_a_last_line_without_its_newline_is_read`]
**Upstream:** reported: https://github.com/genetics-statistics/GEMMA/issues/310 (16 December 2026).
The last SNP is left out of the analysis without a stop or a warning
(a wrong selection, the first kind of the rule). No issue on it was found (searched: `last
line newline`, `newline`, `last SNP missing`).
**Default mode (`last_line`).** The line is read. The files are the bytes of the run on the
same file with the newline, and the run says `gemma_fast: last_line: ...`.

**3.5 Phenotypes of a fileset.** `ReadFile_fam` takes `-9` and `NA` as missing. With
`-bfile` and `-p` together the phenotype file replaces column 6. [key: `gk1_small_pfile`,
`lmm4_small_pfile`]

**3.6 Covariates.** `PARAM::CheckCvt` clears `indicator_cvt` and then reads it
(`param.cpp`, line 1972); a covariate file with fewer rows than there are people, or with
rows of unequal length, is read outside its vectors. gemma_fast refuses these inputs with
status 2. [source]
**Upstream:** not reported: malformed input, and no run of ours shows what GEMMA writes
there (it is known from the source only).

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
**Upstream:** not reported: the maintainers know it, and PanGEMMA, where development moved,
stops here with a message, so a report tells them nothing new. One cause with 5.1. The help says `-loco [chr] leave one chromosome
out (LOCO) by name (requires -a annotation file)`; with a fileset the option is taken, no
chromosome is left out, and nothing says so (the first kind of the rule). Issue 46 ("Add
LOCO support for Plink format") was closed in 2020 and pull request 63 says that LOCO is
implemented for BIMBAM; neither reports that the option is silently without effect
(searched: `loco plink`, `loco bfile`, `LOCO nyi`). The maintainers know it: PanGEMMA
(`c1a4e32`) has the check `LOCO does not work with PLINK (-bfile)` with a comment that
`-loco` is "ignored without a word" in GEMMA. GEMMA's own default branch still has the
check commented out (`param.cpp`, line 926).
**Default mode:** not corrected. Leaving a chromosome out with a fileset would change which
SNPs the matrix and the tests use, through code GEMMA does not have: that is a feature to
add, not a slip to repair, and it is the maintainers' decision.

## 5. The association tests

**5.1 `-loco` does nothing to the tests on a fileset either.** `PARAM::ReadFiles` reads the
annotation into `mapRS2chr` only in its BIMBAM branches, so with a fileset
`LOCO_set_Snps(setKSnps, setGWASnps, mapRS2chr, loco)` (line 499) leaves both sets empty,
and `LMM::AnalyzePlink` does not look at `setGWASnps`. All SNPs are tested. [key:
`lmm4_small_loco` and `lmm4_small_loco3` write the bytes of `lmm4_small`]
**Upstream:** not reported, see 4.2 (one cause for the user: `-loco` with a fileset).
**Default mode:** not corrected, see 4.2.

**5.2 The mixed model on BIMBAM files stops at a multiple of 20,000 SNPs.** `LMM::Analyze`
(`lmm.cpp`) collects the SNPs in blocks of `LMM_BATCH_SIZE` (20,000) and ends with
`batch_compute(c % msize)` (line 1639) for the rest. When the number of analysed SNPs is a
multiple of 20,000, or 0, the rest is 0 columns, and the product over them fails GEMMA's
own check: `ERROR: Enforce failed for N>0 in src/fastblas.cpp at line 194 in
fast_cblas_dgemm`, status 130. The rows already computed are not written: there is no
`.assoc.txt`. With 20,000 analysed SNPs of the set `wide` the run stops so; with 19,999 it
finishes. The multivariate model, the linear model and the relationship matrix on the same
20,000 SNPs finish. With 0 analysed SNPs (a `-snps` list of which no SNP is in the file) the
same stop; with a fileset, whose tests do not work in blocks, GEMMA writes a table with its
header and no row, status 0. [run; test `lmm_multiple_20000_the_empty_last_block_is_skipped`]
**Upstream:** not reported: it is a stop with a message, on some inputs, so neither kind of
the rule holds. The same check stopped GEMMA 0.98 on a fileset of 1,000,000 SNPs, which was
reported in 2018 (https://github.com/genetics-statistics/GEMMA/issues/182 and 183, both
closed); the cause is still in the default branch for BIMBAM files (`lmm.cpp`, line 1644
there).
**Default mode (`lmm_multiple_20000`).** The empty last block is skipped and the table is
written: for the first 20,000 analysed SNPs of the set `wide` (chosen with `-snps`) the
rows of the run on the first 20,001 without its last, and for 0 SNPs the header alone with
status 0, as GEMMA does with a fileset. The run says how many SNPs were analysed.

**5.3 The mixed model on a fileset keeps the previous SNP's results where a fit fails.**
`LMM::AnalyzePlink` declares `beta`, `se`, `p_wald` and the others before its loop over the
SNPs, and has `if (!isnan(logl_H1)) CalcRLWald(...)` (`lmm.cpp`, line 1865). When the
restricted likelihood of a SNP is not a number, the Wald test is skipped and `beta`, `se`
and `p_wald` keep what they held. Before the row is stored, `if (isnan(logl_H1)) p_wald =
p_lrt = logl_H1` (line 1877) sets the p-values to `nan`, but `logl_H1` is by then that of
the last search made:

* `-lmm 1`: `logl_H1` is the failed one, so `p_wald` is `nan`, and `beta` and `se` are those
  of the SNP before;
* `-lmm 4`: the score test ran first ("3 is before 1, for beta") and set `beta` and `se` for
  this SNP; the maximum-likelihood search ran after the failed one, and where it succeeds
  `logl_H1` is a number and `p_wald` is the p-value of the SNP before;
* `-lmm 2` and `-lmm 3` carry nothing. `LMM::Analyze` (BIMBAM files) sets its variables to 0
  for every SNP and always runs the Wald test, so nothing is carried there either.

An input that makes a fit fail: two people, three traits and a matrix from the same file
(the random cohort of `tests/common/cohort.rs`, seed 208564395, 2 people, 400 SNPs), with
`-maf 0 -miss 1 -r2 1 -notsnp`. At the SNP `rs351` GEMMA writes, with `-lmm 1`, `beta` and
`se` 5.727206e-02 and 1.910108e-01, which are the values of `rs350` in the row above, beside
`-nan` for the likelihood and the p-value; with `-lmm 4`, `p_wald` 7.650892e-01, which is
that of `rs350`, beside `-nan inf` for `beta` and `se` and 1.000000e+00 for `p_lrt`.
[run; test `failed_fit_what_a_snp_did_not_compute_is_nan`]
**Upstream:** reported: https://github.com/genetics-statistics/GEMMA/issues/308 (16 December 2026).
A row holds the effect or the p-value of another SNP, without a stop
or a warning (the first kind of the rule). The trigger is realistic: in the public
campaign (1000 Genomes genotypes, GEUVADIS expression traits, the default filters) it
changed 506 rows in 4 of 99 command lines. The small example above needs two people and
the filters off, which the report must say beside that count. No issue on it was found
(searched: `same beta`, `identical`, `nan p_wald`, `previous SNP`; the open issue 280 on
identical p-values at the end of a run uses `-lmm 4` on a fileset, and whether this is its
cause is not known; the open issue 273 shows a row with `nan` from `-lmm 2`, which carries
nothing).
**Default mode (`failed_fit`).** What the SNP did not compute is `nan`: `beta` and `se` with
`-lmm 1`, `p_wald` with `-lmm 4`. Every other field of the row, and every other row, is the
exact mode's. The run says in how many rows this changed what is written (a SNP after
another failed SNP, whose carried values are `nan` already, is not counted).

**5.4 The square root of a negative number.** `safe_sqrt` (`mathfunc.cpp`, line 122) begins
`if (fabs(d < 0.001)) d1 = fabs(d);`: the comparison is inside `fabs`, so the test is true
for every `d` below 0.001 and the root is that of the absolute value. The branch that
returns `nan` for a negative number cannot be reached. Standard errors (`se` of the mixed
model, the standard errors of the null model in the log) are roots of the absolute value of
their variance. On two people of the set `tiny` (the case `lmm4_tiny_n2` of the key) the
second derivative of the null model's likelihood is positive, the variance of `pve` is
negative, and GEMMA's log has `se(pve) in the null model = 0.442274`.
[key: `lmm4_tiny_n2`; test `sqrt_negative_the_root_of_a_negative_variance_is_nan`]
**Upstream:** reported: https://github.com/genetics-statistics/GEMMA/issues/309 (16 December 2026).
A standard error is printed as an ordinary number where its variance
is negative, without a warning (the first kind of the rule). The fix is one bracket. No
issue on it was found (searched: `safe_sqrt`, `sqrt`, `negative variance`, `se(pve)`;
issue 26, of 2016, shows an older GEMMA printing `se(pve) =-nan` on such data). It is met
often: a null model whose lambda lies at its lower bound (50 people, 400 random SNPs, a
random trait) prints `se(pve) in the null model = 3.52934` for a `pve` of 3.9e-06.
**Default mode (`sqrt_negative`).** `safe_sqrt` is what its text means: a number within 0.001
of zero has the root of its absolute value, and one of -0.001 or less gives `nan`. In the
key this changes three runs of 137, `lmm4_tiny_n2`, `lmm4_flat_n3` and `lmm4_flat_n3_region1`; in `lmm4_tiny_n2`: `se(pve)` in the log and on standard output
is `nan`. The run says how many roots were affected.

**5.5 GSL's error handler can stay off.** `CalcLambda` (`lmm.cpp`, line 1940) switches GSL's
handler off around its root search (line 2033) and on again after it (line 2075). When
Brent's method has not converged after its 100 steps, the function leaves the loop over the
intervals with `break` before the handler is restored: for the rest of the run GSL errors
return a code instead of stopping the program. The exact mode keeps the same state. Only
`CalcLambda` of `lmm.cpp` switches the handler; the multivariate model does not. No input is
known on which Brent's method runs out of its 100 steps (it halves the interval at worst,
and the interval is a tenth of the grid), so no run of the pinned binary shows the state.
The test reaches it with a switch for tests, `GEMMA_FAST_TEST_BRENT_STEPS=1`, which holds
Brent's search to one step: a run that stops on an error of GSL without the switch then
runs to the end in the exact mode, with `nan` in the rows where GSL's errors were ignored.
[source; test `gsl_handler_an_error_of_gsl_stops_the_run_after_brent_ran_out_of_steps`]
**Upstream:** not reported: no input is known that reaches it, so there is no example that
runs on GEMMA alone, and a report without one is not made.
**Default mode (`gsl_handler`).** The handler is put back when the search leaves its loop. A
later error of GSL then stops the run with GEMMA's message and status 130, as it would have
before the search that ran out of steps, and the line `gemma_fast: gsl_handler: ...` says
that GEMMA would have gone on. A run in which no error of GSL follows is unchanged and has
no line.

**5.6 The linear model without a genotype file**, and the log of a multivariate analysis
that left no estimates, read outside GEMMA's arrays; gemma_fast refuses both with status 2.
[source]
**Upstream:** not reported: malformed input for the first, and for both no run of ours
shows what GEMMA writes (they are known from the source only).

**5.7 The multivariate fit can read memory that was never written.** `MphNR`
(`mvlmm.cpp`, line 2608) allocates `Qi` and `QixHiy` with `gsl_matrix_alloc` and
`gsl_vector_alloc` (lines 2634 and 2635), which do not clear them, and fills them in its
first step only if `V_g` and `V_e` are positive definite (line 2696). When the first `V_g`
or `V_e` is not (for the test of a SNP they come from the EM steps before it), the first
step goes on to `CalcDev` (line 2738) with what the heap held in their place, and with
`Hi_all`, `xHi_all` and `Hiy_all` as the SNP before left them. The row of that SNP then
depends on which SNPs were tested before it: on the public data (chromosome 6 of 449
people, two expression traits of the HLA region with standard deviations near 180, `-lmm
2`) the pinned binary wrote `beta` 43.45 and 90.41 for a SNP tested first and 47.78 and
93.66 for the same SNP after others, and later stopped with `GSL ERROR: matrix is singular
in lu.c` and status 130. With zeros in their place the run stops at the first such SNP. The same two
traits scaled to unit variance ran through the first 2,000 SNPs of the region without
reaching these lines, with estimates of an ordinary size.
gemma_fast refuses the run there with status 2, in both modes (`gemma_fast: the
multivariate test of a SNP whose first V_g or V_e is not positive definite (MphNR): GEMMA
reads memory it has not written here, and has no defined result`). [public campaign, case
`g6_mv2_mhc`; source. No bundled case: no synthetic input was found that reaches it in the
test of a SNP]

In the fit of the null model the same lines are reached too, and there as well the result
is what the heap held. With `-lmm 4` and two traits of the six people of the set `tiny`
GEMMA stopped as it does with zeros (`GSL ERROR: matrix is singular in lu.c`, status 130) in
every run seen. With `-lmin 0` on the 150 people of the set `small` (the first `V_g` is then
0) it ended with status 0 and wrote standard errors near 7e22. gemma_fast refuses the
null model too, with status 2, in both modes (`gemma_fast: the multivariate null model with
a first V_g or V_e that is not positive definite (MphNR): ...`); up to 15 December 2026 it
went on with zeros there, which gave GEMMA's stop on the first input and not GEMMA's output
on the others. [runs; the key's `refused_mv4_tiny_null` and `refused_mv4_small_lmin0`; the
public campaign's `m_mv4_n1356`; found by `validation/sweep/odd_values.py`]

`-nri 0` reaches unwritten memory by another way: the loop of `MphNR` then makes no step,
the inverse Hessian it was to fill stays as allocated (`mvlmm.cpp`: the caller's
`gsl_matrix_alloc`), and line 2744 scales it by -1; for the null model its diagonal is
printed as `se(Vg)` and `se(Ve)` and written to the log. Two runs of the pinned binary
printed 7.33e-158 and 2.27e-158 for the same number; the table of results was the same.
gemma_fast refuses the run with status 2 (`gemma_fast: the multivariate null model without
a Newton-Raphson step (-nri 0): ...`). A value of `-nri` from 1 to 9 gives the tests of the
SNPs no step (GEMMA divides it by 10 there), which reads nothing unwritten, and runs as
GEMMA. [runs; the key's `refused_mv1_small_nri0`]
**Upstream:** not reported: every example that runs on GEMMA alone ends in a stop or in
`nan` in every row, output that shows its own failure, which the rule excludes; the silent
form (a row or a standard error that depends on what the heap held, met on public data in
the case `g6_mv2_mhc`) was not reproduced for a report. At `ce5e778` the lines 2608 to 2760 of `mvlmm.cpp` are those of the tag.
No issue names the cause (searched: `uninitialized`, `valgrind`, `MphNR`, `positive
definite`, `not reproducible`, `matrix is singular`, `lu.c`; the open issues 249 and 252
show `GSL ERROR: matrix is singular` for the multivariate model and not for one trait,
and the closed issues 45, 58 and 61 are about NaN and a singular `V_e` there; they may be
the same thing seen from outside, and none names the cause). An example that needs GEMMA
alone: 60 people, 300 random SNPs and two correlated random traits (seed 7 of the script
in the draft of the report) stop with the GSL error, and with `MALLOC_PERTURB_=1` in the
environment the same command ends with status 0 and a table of `nan`; Valgrind on a build
of the tag reports the read in `CalcDev` under `MphNR`. In both of these the failure
shows (a stop, or `nan` in every row); numbers that depend on the heap without a stop were
seen in the public run above only.

**5.8 The sign of NaN in a run whose results are all NaN.** Two routes are known to give
such a run with status 0. The first is the multivariate model (`-n` with two traits or
more, `-lmm 1`, `2` or `4`) with `-lmax` of 1e11 or more, `nan` or `inf`: the variance
components of the one-trait start are NaN (`CalcLambda`), and from there every number of
the null model and of the table. The second is `-eigen` with a matrix file that holds
`nan` or `inf`: every eigenvalue and every element of the eigenvectors is NaN. GEMMA
prints some of these as `-nan` and some as `nan`, the same way in every run seen. In the
exact mode gemma_fast gives NaN wherever GEMMA gives NaN, in the same lines and columns,
and can differ in its sign: `nan` where GEMMA has `-nan`, and `-nan` where GEMMA has
`nan`. No number is affected: a run reaches this only when its results are NaN already,
and the status and every other byte are GEMMA's. On the set `small` (16 December 2026):
`-lmm 4 -n 1 2 -lmax 1e11` has 2,076 `-nan` and 692 `nan` in GEMMA's table and 2,768 `nan`
in the exact mode's; `-eigen` with one `nan` in the matrix has 76 `-nan` and 65 `nan` in
GEMMA's eigenvalues and 67 and 74 in the exact mode's.

The cause is in more than one place. A NaN's sign on x86-64 follows the place of each
operand in each instruction, which a port that keeps the order of the operations does not
keep. In the multivariate model: `EigenProc` hands LAPACK's `dsyevr` a 2 x 2 matrix of NaN.
Since fast_core 0.27.0 the shared routine (`dsyevr_lower_v2` of
`fast_openblas::v039::syevr`) returns the library's NaNs for it, signs included, and an
error on the matrices on which the library never returns, where gemma_fast refuses the run
with status 2 (GEMMA does not end there; no command line that reaches it is known). The
six command lines of the sweep still differ: above that call the arithmetic of the EM
steps on NaNs of both signs differs (the `V_e` that enters the fourth eigen-decomposition is all NaN with
the sign clear here and all NaN with the sign set in GEMMA). Under `-eigen` it is `dsyev`
(`fast_openblas::v039::syev`) for a matrix of order 3 or more that holds NaN or an
infinity. The key of `dsyev` holds finite matrices. This is the one kind of run
known in which the exact mode does not write GEMMA's bytes, and it is not repaired. An
earlier form of this note said that the difference had been followed to the one call of
`dsyevr`; that was incomplete.
[`validation/sweep/odd_values.py`, which lists the multivariate command lines apart as
"identical but for the sign of NaN"; runs of 16 December 2026 for `-eigen`, which the
sweep does not hold; no bundled case, because the key compares every byte]

## 6. The log

`GEMMA::WriteLog` writes the version, the build, the command line, the date in local time
and the counts and estimates of the run. gemma_fast writes `## Build profile = gemma_fast
VERSION`, describes the kernels it follows in `## OpenBlas`, and writes the date in UTC;
these lines, and the computation times, are not compared. The multivariate model's time for
`UtX` is written as 0. A run with `-p` and a fileset reads the phenotype file twice, as the
original does. [key, for the lines that are compared]

## 7. What the default mode corrects

Eight errors, each a named change of `src/changes.rs` that `gemma_fast changes` lists as a
correction, `GEMMA_FAST_OFF=<name>` switches off alone and `-exact` switches off with all
the others. A correction that changes the output is reported on standard
error as `gemma_fast: <name>: <text>`. A completed run also records the change
as `## gemma_fast <name> = <text>` in its log. A single run that stops before
writing a log still reports earlier corrections on standard error
([IMPROVED_MODE.md](IMPROVED_MODE.md)). Each has a test of its name in `tests/modes.rs`.

| Name | Note | What changes | Runs of the key it changes (of 137) |
|---|---|---|---:|
| `failed_fit` | 5.3 | `nan` in place of the previous SNP's `beta`, `se` (`-lmm 1`) or `p_wald` (`-lmm 4`), filesets | 0 |
| `sqrt_negative` | 5.4 | `nan` in place of the root of the absolute value of a negative variance | 3 (`lmm4_tiny_n2`, `lmm4_flat_n3`, `lmm4_flat_n3_region1`) |
| `gsl_handler` | 5.5 | an error of GSL stops the run also after a search ran out of steps | 0 |
| `bed_truncated` | 3.1 | a `.bed` file of the wrong size or start stops the run, status 2 | 0 |
| `last_line` | 3.4 | the last line of a genotype file is read without its newline | 0 |
| `na_cr` | 3.2 | a carriage return is not part of the last field of a line | 0 |
| `lmm_multiple_20000` | 5.2 | the empty last block of the mixed model on BIMBAM files is skipped | 0 |
| `output_truncated` | 2.8 | an output file that could not be written whole stops the run, status 2, and its part is removed | 0 |

The key is synthetic and was written to be read by GEMMA without trouble, so these counts
say little about real data. On the public campaign `failed_fit` acted in 4 of 99 command
lines (506 rows) and `sqrt_negative` in 15; the others in none
([VALIDATION.md](VALIDATION.md#the-corrections-on-public-data)).

Not corrected: `-loco` with a fileset (4.2, 5.1), the `NA` prefix of `BimbamKin` (3.3), and
everything that gemma_fast refuses with status 2 (2.3, 2.6, 2.7, 3.6, 5.6, 5.7), which stays refused
in both modes.

Reported to GEMMA's maintainers on 16 December 2026 (the mark `reported` above): 5.3
(issue 308), 5.4 (issue 309), 3.4 (issue 310) and 3.2 (issue 311). Judged by the rule and
not reported, each with its reason at its mark: 5.7, 3.1, 4.2 with 5.1, 2.8 and 2.5.
