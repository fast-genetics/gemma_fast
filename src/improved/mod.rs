// SPDX-License-Identifier: GPL-3.0-or-later
//! The routes of the default mode (see `changes.rs`): the same method as GEMMA's, other
//! orders of operations. The exact mode never enters this module.
pub mod kernels;
pub mod kin;
pub(crate) mod lmm1;
