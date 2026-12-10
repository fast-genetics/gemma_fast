# Third-party work this tool is built on

gemma_fast is distributed under the GNU General Public License, version 3 or (at your
option) any later version (see `LICENSE`). It follows the code of the original operation for
operation. This file lists, per source file, what was followed.

## GEMMA 0.98.5 (GPL-3.0-or-later)

https://github.com/genetics-statistics/GEMMA, the tag `v0.98.5` (25 August 2021). By Xiang
Zhou and Matthew Stephens; maintained by Pjotr Prins and others. The methods:

* Zhou X, Stephens M. Genome-wide efficient mixed-model analysis for association studies.
  Nature Genetics 44: 821-824 (2012). doi:10.1038/ng.2310
* Zhou X, Stephens M. Efficient multivariate linear mixed model algorithms for genome-wide
  association studies. Nature Methods 11: 407-409 (2014). doi:10.1038/nmeth.2848

The notice of GEMMA's source files:

    Genome-wide Efficient Mixed Model Association (GEMMA)
    Copyright © 2011-2017, Xiang Zhou
    Copyright © 2017, Peter Carbonetto
    Copyright © 2017-2018 Pjotr Prins

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program. If not, see <http://www.gnu.org/licenses/>.

(The years and names differ a little from file to file; the program prints "GEMMA 0.98.5
(2021-08-25) by Xiang Zhou, Pjotr Prins and team (C) 2012-2021".)

What follows which file of GEMMA's `src/`:

* `src/gemma.rs`, `src/main.rs`: `gemma.cpp` (`GEMMA::Assign`, `GEMMA::BatchRun`,
  `GEMMA::WriteLog`, `GEMMA::PrintHeader`), `main.cpp`, `version.h`.
* `src/help/h*.txt`, `src/help/license.txt`: the texts `GEMMA::PrintHelp` and
  `GEMMA::PrintLicense` print (`gemma.cpp`), as the program writes them.
* `src/param.rs`: `param.cpp`, `param.h` (`PARAM::ReadFiles`, `CheckParam`, `CheckData`,
  `PrintSummary`, `CalcKin`, `CheckCvt`, `ProcessCvtPhen`, `CopyCvtPhen`, `WriteMatrix`,
  `WriteVector` and the others the ported analyses call).
* `src/io.rs`, `src/text.rs`, `src/cstr.rs`: `gemma_io.cpp`, `gemma_io.h` (the readers of
  the fileset, of the BIMBAM files, of the phenotype, covariate, annotation, SNP-list and
  relationship files; `safeGetline`; `ProgressBar`).
* `src/kin.rs`: `PlinkKin` and `BimbamKin` of `gemma_io.cpp`; `fast_cblas_dgemm` of
  `fastblas.cpp`.
* `src/eigenlib.rs`: `lapack.cpp` (`EigenDecomp`, `EigenDecomp_Zeroed`, `lapack_eigen_symmv`,
  `LUDecomp`, `LUInvert`, `LULndet`, `LUSolve`).
* `src/lmm.rs`: `lmm.cpp`, `lmm.h` (`CalcPab`, `CalcPPab`, `CalcPPPab`, the likelihood
  functions and their derivatives, `CalcLambda`, `CalcRLWald`, `CalcRLScore`,
  `CalcLmmVgVeBeta`, `CalcPve`, `LMM::Analyze`, `AnalyzeBimbam`, `AnalyzePlink`,
  `WriteFiles`).
* `src/mvlmm.rs`: `mvlmm.cpp`, `mvlmm.h` (the EM and Newton-Raphson fits of the null model,
  the tests, `MVLMM::AnalyzeBimbam`, `AnalyzePlink`, `WriteFiles`).
* `src/lm.rs`: `lm.cpp`, `lm.h` (`LM::AnalyzeBimbam`, `AnalyzePlink`, `LmCalcP`,
  `WriteFiles`).
* `src/mathfunc.rs`: `mathfunc.cpp`, `mathfunc.h` (`safe_sqrt`, `CenterMatrix`, `CalcUtX`,
  `CalcHWE`, the checks of a matrix).
* `src/debug.rs`: `debug.cpp`, `debug.h` (`enforce`, `fail_msg`, `warning_msg`, the handler
  of GSL errors).
* `tests/key/expected`, `examples/expected`: output of GEMMA 0.98.5 on synthetic data.

## gzstream (LGPL-2.1-or-later, Deepak Bandyopadhyay and Lutz Kettner)

GEMMA reads its input through `gzstream.h` (bundled in its source: "gzstream, C++ iostream
classes wrapping the zlib compression library. Copyright (C) 2001 Deepak Bandyopadhyay, Lutz
Kettner"). None of its code is followed; `src/io.rs` gives the same behaviour (a file is
read through zlib's `gzread`, so plain and gzip-compressed files both work) with the crate
`flate2` (MIT or Apache-2.0) and its pure Rust backend.

## LAPACK 3.9.0, as OpenBLAS 0.3.9 bundles it (BSD-3-Clause)

`src/dsyev.rs` follows `dsyev.f` and, of the routines under it, `dorgtr.f`, `dorgqr.f`,
`dorg2r.f`, `dsteqr.f`, `dlartg.f` and `dlasr.f`, for `-eigen` (the reduction to
tridiagonal form, `dsytrd`, is fast_core's). Copyright (c) 1992-2013 The University of
Tennessee and The University of Tennessee Research Foundation; (c) 2000-2013 The University
of California Berkeley; (c) 2006-2013 The University of Colorado Denver. All rights
reserved. Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the conditions of the modified BSD licence are met (the full
text is in fast_core's `THIRD_PARTY.md`). This file is to move to fast_core.

## The GNU C++ library and the GNU C Library

`src/fmt.rs` and `src/out.rs` give the text that libstdc++'s `std::ostream` gives for a
double (which is `printf`'s `%e`, `%f`, `%g` of glibc), and `src/text.rs` the numbers that
glibc 2.31's `strtod`, `atoi` and `atol` give for a text. They were written from the rules
of the C standard and checked against GEMMA's output; no code of either library is copied.

## What comes through fast_core

The numerical routines are those of [fast_core](https://github.com/fast-genetics/fast_core)
(GPL-3.0-or-later), pinned by tag in `Cargo.toml`. Its `THIRD_PARTY.md` holds the notices of
what it follows:

* `fast_gsl::v26`: the GNU Scientific Library 2.6 (GPL-3.0-or-later; M. Galassi and others):
  the tails and quantiles of the chi-square, F and normal distributions, the root solvers
  `brent` and `newton`, the LU and Cholesky decompositions, `gsl_eigen_symm`, `gsl_blas`.
* `fast_openblas::v039`: OpenBLAS 0.3.9 (BSD-3-Clause; the OpenBLAS project, Zhang Xianyi
  and others), its Haswell kernels on one thread, and of the LAPACK 3.9.0 it bundles
  (BSD-3-Clause) `dsyevr` with the routines under it.
* `fast_libm`: the maths functions of the GNU C Library (LGPL-2.1-or-later), 2.39 and, for
  `log1p` and `hypot`, 2.31, the version inside GEMMA's binary.
