// SPDX-License-Identifier: GPL-3.0-or-later
//! gemma_fast: GEMMA 0.98.5's relationship matrix, eigendecomposition and association tests
//! (univariate and multivariate mixed model, linear model), with GEMMA's own numbers.
pub mod batch;
pub mod changes;
pub mod cstr;
pub mod debug;
pub mod eigenlib;
pub mod fmt;
pub mod gemma;
pub mod improved;
pub mod io;
pub mod kin;
pub mod lm;
pub mod lmm;
pub mod lmm_fast;
pub mod lmm_stream;
pub mod mathfunc;
pub mod mvlmm;
pub mod out;
pub mod outfile;
pub mod par;
pub mod param;
pub mod selftest;
pub mod text;
pub mod types;
