// SPDX-License-Identifier: GPL-3.0-or-later
//! What the modules share: a matrix as GSL holds one, and GEMMA's record of a SNP.

/// A matrix as `gsl_matrix_alloc` makes it: `size1` rows of `size2` numbers, by rows, with no
/// gap between rows (`tda == size2`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mat { pub size1: usize, pub size2: usize, pub data: Vec<f64> }

impl Mat {
    /// `gsl_matrix_calloc`: all zero.
    pub fn zeros(size1: usize, size2: usize) -> Mat { Mat { size1, size2, data: vec![0.0; size1 * size2] } }
    #[inline] pub fn get(&self, i: usize, j: usize) -> f64 { self.data[i * self.size2 + j] }
    #[inline] pub fn set(&mut self, i: usize, j: usize, x: f64) { self.data[i * self.size2 + j] = x; }
    /// The step from one row to the next in `data` (GSL's `tda`).
    #[inline] pub fn tda(&self) -> usize { self.size2 }
    pub fn row(&self, i: usize) -> &[f64] { &self.data[i * self.size2..(i + 1) * self.size2] }
    pub fn row_mut(&mut self, i: usize) -> &mut [f64] { let n = self.size2; &mut self.data[i * n..(i + 1) * n] }
    /// A column as a new vector (GSL would hand out a view with the step `tda`).
    pub fn col(&self, j: usize) -> Vec<f64> { (0..self.size1).map(|i| self.get(i, j)).collect() }
    pub fn set_col(&mut self, j: usize, v: &[f64]) { for i in 0..self.size1 { self.set(i, j, v[i]); } }
}

/// `SNPINFO` of param.h.
#[derive(Clone, Debug, Default)]
pub struct SnpInfo {
    pub chr: String,
    pub rs_number: String,
    pub c_m: f64,
    pub base_position: i64,
    pub a_minor: String,
    pub a_major: String,
    pub n_miss: usize,
    pub missingness: f64,
    pub maf: f64,
    /// Number of non-missing individuals.
    pub n_idv: usize,
    /// Number of neighbours on the right hand side.
    pub n_nb: usize,
    /// SNP location in file.
    pub file_position: usize,
}
