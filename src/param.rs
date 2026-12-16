// SPDX-License-Identifier: GPL-3.0-or-later
//! `PARAM` of param.h and param.cpp (GEMMA 0.98.5): the options, what was read from the
//! files, and what the analyses hand back for the log. The fields carry the names of the
//! original in snake case (the vectors `Vg_remle_null` and their like keep their capital,
//! as lower case is taken by the scalars `vg_remle_null`); the modules of the analyses copy
//! from here as `CopyFromParam` does and write back as `CopyToParam` does.
use crate::debug::{enforce_fail, info_msg};
use crate::io;
use crate::kin;
use crate::out;
use crate::types::{Mat, SnpInfo};
use std::collections::{BTreeMap, BTreeSet};

/// `DEFAULT_PACE` of param.h.
pub const DEFAULT_PACE: usize = 1000;

// `enum M_MODE` of gemma.h
pub const M_LMM1: u32 = 1;
pub const M_LMM2: u32 = 2;
pub const M_LMM3: u32 = 3;
pub const M_LMM4: u32 = 4;
pub const M_LMM5: u32 = 5;
pub const M_LMM9: u32 = 9;
pub const M_BSLMM5: u32 = 15;
pub const M_KIN: u32 = 21;
pub const M_KIN2: u32 = 22;
pub const M_EIGEN: u32 = 31;

const FILE: &str = "src/param.cpp";

#[allow(non_snake_case)]
#[derive(Clone, Debug)]
pub struct Param {
    // IO-related parameters
    /// Analysis mode: 1 to 4 (and 9) the tests of the mixed model, 21 and 22 the
    /// relationship matrix, 31 the eigendecomposition, 51 to 54 the linear model.
    pub a_mode: u32,
    /// How the relationship matrix is read: 1 a square matrix, 2 lines `id id value`.
    pub k_mode: i32,
    /// Which phenotype columns are analysed, counted from 1.
    pub p_column: Vec<usize>,
    /// Display pace (`-pace`).
    pub d_pace: usize,

    pub file_bfile: String,
    pub file_geno: String,
    pub file_pheno: String,
    pub file_anno: String,
    pub file_gxe: String,
    pub file_cvt: String,
    pub file_kin: String,
    pub file_ku: String,
    pub file_kd: String,
    pub file_weight: String,
    pub file_out: String,
    pub path_out: String,
    pub file_snps: String,
    /// Never set by an option of 0.98.5; kept because `CheckParam` and LOCO name them.
    pub file_ksnps: String,
    pub file_gwasnps: String,

    // QC-related parameters
    pub miss_level: f64,
    pub maf_level: f64,
    pub hwe_level: f64,
    pub r2_level: f64,

    // LMM-related parameters
    pub loco: String,
    pub l_min: f64,
    pub l_max: f64,
    pub n_region: usize,
    pub l_mle_null: f64,
    pub l_remle_null: f64,
    pub logl_mle_H0: f64,
    pub logl_remle_H0: f64,
    pub pve_null: f64,
    pub pve_se_null: f64,
    pub pve_total: f64,
    pub se_pve_total: f64,
    pub vg_remle_null: f64,
    pub ve_remle_null: f64,
    pub vg_mle_null: f64,
    pub ve_mle_null: f64,
    pub Vg_remle_null: Vec<f64>,
    pub Ve_remle_null: Vec<f64>,
    pub Vg_mle_null: Vec<f64>,
    pub Ve_mle_null: Vec<f64>,
    pub VVg_remle_null: Vec<f64>,
    pub VVe_remle_null: Vec<f64>,
    pub VVg_mle_null: Vec<f64>,
    pub VVe_mle_null: Vec<f64>,
    pub beta_remle_null: Vec<f64>,
    pub se_beta_remle_null: Vec<f64>,
    pub beta_mle_null: Vec<f64>,
    pub se_beta_mle_null: Vec<f64>,
    pub p_nr: f64,
    pub em_prec: f64,
    pub nr_prec: f64,
    pub em_iter: usize,
    pub nr_iter: usize,
    pub crt: usize,

    /// `-seed`; no analysis of this port draws random numbers.
    pub randseed: i64,
    pub trace_G: f64,

    pub error: bool,

    // Numbers of individuals, SNPs, covariates and phenotypes
    pub ni_total: usize,
    pub ni_test: usize,
    pub ni_cvt: usize,
    pub np_obs: usize,
    pub np_miss: usize,
    pub ns_total: usize,
    pub ns_test: usize,
    pub n_cvt: usize,
    pub n_ph: usize,

    // Times, in minutes
    pub time_total: f64,
    pub time_G: f64,
    pub time_eigen: f64,
    pub time_UtX: f64,
    pub time_opt: f64,

    // Data
    pub pheno: Vec<Vec<f64>>,
    pub cvt: Vec<Vec<f64>>,
    pub gxe: Vec<f64>,
    pub weight: Vec<f64>,
    pub indicator_pheno: Vec<Vec<i32>>,
    /// 1 for an individual that is analysed, one entry per individual of the files.
    pub indicator_idv: Vec<i32>,
    /// 1 for a SNP that is analysed, one entry per SNP of the files.
    pub indicator_snp: Vec<i32>,
    pub indicator_cvt: Vec<i32>,
    /// What `indicator_cvt` held when `CheckCvt` cleared it. The original goes on reading
    /// the cleared vector through its old storage (`CopyCvt`, `CopyCvtPhen`); this is that
    /// storage. See [`Param::cvt_ind`].
    pub indicator_cvt_ghost: Vec<i32>,
    pub indicator_gxe: Vec<i32>,
    pub indicator_weight: Vec<i32>,

    /// The individual's id of the `.fam` file to its place, from 0.
    pub mapID2num: BTreeMap<String, i32>,
    pub mapRS2chr: BTreeMap<String, String>,
    pub mapRS2bp: BTreeMap<String, i64>,
    pub mapRS2cM: BTreeMap<String, f64>,

    pub snpInfo: Vec<SnpInfo>,
    /// The SNPs of `-snps`.
    pub setSnps: BTreeSet<String>,
    /// The SNPs for the relationship matrix (LOCO).
    pub setKSnps: BTreeSet<String>,
    /// The SNPs for the association tests (LOCO).
    pub setGWASnps: BTreeSet<String>,
}

impl Default for Param {
    fn default() -> Self { Param::new() }
}

/// How [`Param::read_files_with`] makes its pass over the genotype file. Not GEMMA's: for
/// `gemma_fast batch`, where the traits whose individuals and covariates are the same share
/// it. The pass depends on nothing else that differs between them (the file, the SNP list
/// and the filters are the same options for all).
pub enum GenoPass {
    /// The pass, as in a run of GEMMA.
    Read,
    /// No pass: what it would be given (the individuals and the covariates' bits) is kept,
    /// and it is taken to have succeeded. For finding the traits that share it.
    Skip { seen: Option<(Vec<i32>, Vec<u64>)> },
    /// The pass once, kept with what it was given; for the same input again its result.
    Shared { kept: Option<SharedPass> },
}

/// A pass over the genotype file, kept by [`GenoPass::Shared`].
pub struct SharedPass {
    pub idv: Vec<i32>,
    pub w: Vec<u64>,
    pub ok: bool,
    pub indicator_snp: Vec<i32>,
    pub snp_info: Vec<SnpInfo>,
    pub ns_test: usize,
    /// What the corrections of the default mode did in the pass (`changes::note`): every
    /// trait that takes the pass from here has them in its log, as its own run has.
    pub notes: crate::changes::Notes,
}

impl GenoPass {
    fn run(&mut self, w: &Mat, p: &mut Param, real: impl FnOnce(&mut Param, &Mat) -> bool) -> bool {
        let wbits = || w.data.iter().map(|x| x.to_bits()).chain([w.size1 as u64, w.size2 as u64]).collect::<Vec<u64>>();
        match self {
            GenoPass::Read => real(p, w),
            GenoPass::Skip { seen } => { *seen = Some((p.indicator_idv.clone(), wbits())); true }
            GenoPass::Shared { kept } => {
                let wb = wbits();
                if let Some(k) = kept {
                    if k.idv == p.indicator_idv && k.w == wb {
                        p.indicator_snp = k.indicator_snp.clone();
                        p.ns_test = k.ns_test;
                        crate::changes::note_all(&k.notes);
                        // the list of SNPs stays with the pass; the trait keeps the `.bim`'s
                        return k.ok;
                    }
                }
                let outer = crate::changes::notes_swap(Vec::new());
                let ok = real(p, w);
                let notes = crate::changes::notes_swap(outer);
                crate::changes::note_all(&notes);
                *kept = Some(SharedPass { idv: p.indicator_idv.clone(), w: wb, ok, indicator_snp: p.indicator_snp.clone(), snp_info: std::mem::take(&mut p.snpInfo), ns_test: p.ns_test, notes });
                ok
            }
        }
    }
}

/// `LOCO_set_Snps`: from the annotation, the SNPs off the chromosome `loco` (for the
/// relationship matrix) and those on it (for the tests).
fn loco_set_snps(ksnps: &mut BTreeSet<String>, gwasnps: &mut BTreeSet<String>, mapchr: &BTreeMap<String, String>, loco: &str) {
    if !ksnps.is_empty() { enforce_fail("make sure knsps is not initialized twice", FILE, 54, "LOCO_set_Snps"); }
    if !gwasnps.is_empty() { enforce_fail("make sure gwasnps is not initialized twice", FILE, 56, "LOCO_set_Snps"); }
    for (snp, chr) in mapchr {
        if chr != loco { ksnps.insert(snp.clone()); } else { gwasnps.insert(snp.clone()); }
    }
}

fn stat_ok(path: &str) -> bool { std::fs::metadata(path).is_ok() }

impl Param {
    /// `PARAM::PARAM`
    pub fn new() -> Param {
        Param {
            a_mode: 0, k_mode: 1, p_column: Vec::new(), d_pace: DEFAULT_PACE,
            file_bfile: String::new(), file_geno: String::new(), file_pheno: String::new(), file_anno: String::new(),
            file_gxe: String::new(), file_cvt: String::new(), file_kin: String::new(), file_ku: String::new(),
            file_kd: String::new(), file_weight: String::new(), file_out: "result".into(), path_out: "./output/".into(),
            file_snps: String::new(), file_ksnps: String::new(), file_gwasnps: String::new(),
            miss_level: 0.05, maf_level: 0.01, hwe_level: 0.0, r2_level: 0.9999,
            loco: String::new(), l_min: 1e-5, l_max: 1e5, n_region: 10,
            l_mle_null: 0.0, l_remle_null: 0.0, logl_mle_H0: 0.0, logl_remle_H0: 0.0,
            pve_null: 0.0, pve_se_null: 0.0, pve_total: 0.0, se_pve_total: 0.0,
            vg_remle_null: 0.0, ve_remle_null: 0.0, vg_mle_null: 0.0, ve_mle_null: 0.0,
            Vg_remle_null: Vec::new(), Ve_remle_null: Vec::new(), Vg_mle_null: Vec::new(), Ve_mle_null: Vec::new(),
            VVg_remle_null: Vec::new(), VVe_remle_null: Vec::new(), VVg_mle_null: Vec::new(), VVe_mle_null: Vec::new(),
            beta_remle_null: Vec::new(), se_beta_remle_null: Vec::new(), beta_mle_null: Vec::new(), se_beta_mle_null: Vec::new(),
            p_nr: 0.001, em_prec: 0.0001, nr_prec: 0.0001, em_iter: 10000, nr_iter: 100, crt: 0,
            randseed: -1, trace_G: 0.0, error: false,
            ni_total: 0, ni_test: 0, ni_cvt: 0, np_obs: 0, np_miss: 0, ns_total: 0, ns_test: 0, n_cvt: 1, n_ph: 0,
            time_total: 0.0, time_G: 0.0, time_eigen: 0.0, time_UtX: 0.0, time_opt: 0.0,
            pheno: Vec::new(), cvt: Vec::new(), gxe: Vec::new(), weight: Vec::new(),
            indicator_pheno: Vec::new(), indicator_idv: Vec::new(), indicator_snp: Vec::new(),
            indicator_cvt: Vec::new(), indicator_cvt_ghost: Vec::new(), indicator_gxe: Vec::new(), indicator_weight: Vec::new(),
            mapID2num: BTreeMap::new(), mapRS2chr: BTreeMap::new(), mapRS2bp: BTreeMap::new(), mapRS2cM: BTreeMap::new(),
            snpInfo: Vec::new(), setSnps: BTreeSet::new(), setKSnps: BTreeSet::new(), setGWASnps: BTreeSet::new(),
        }
    }

    /// `indicator_cvt[i]` as the original reads it. After `CheckCvt` has cleared the vector
    /// (every covariate is constant), `CopyCvt` and `CopyCvtPhen` still read its elements,
    /// which are past its end and, the storage being kept, hold what they held.
    pub fn cvt_ind(&self, i: usize) -> i32 {
        if let Some(&x) = self.indicator_cvt.get(i) { return x; }
        match self.indicator_cvt_ghost.get(i) {
            Some(&x) => x,
            None => crate::debug::undefined("the covariates of an individual beyond the rows of the covariate file"),
        }
    }

    /// `PARAM::ReadFiles`: the SNP list, covariates, weights, then the genotype files with
    /// their phenotypes; it leaves `ns_total`, `ns_test`, `ni_test`.
    pub fn read_files(&mut self) { self.read_files_with(&mut GenoPass::Read) }

    /// [`Param::read_files`] with the pass over the genotype file (`ReadFile_bed`,
    /// `ReadFile_geno`) done as `pass` says (`gemma_fast batch`, not GEMMA's).
    pub fn read_files_with(&mut self, pass: &mut GenoPass) {
        // Read SNP set.
        if !self.file_snps.is_empty() {
            if !io::read_file_snps(&self.file_snps, &mut self.setSnps) { self.error = true; }
        } else {
            self.setSnps.clear();
        }
        // Read KSNP set.
        if !self.file_ksnps.is_empty() {
            if !io::read_file_snps(&self.file_ksnps, &mut self.setKSnps) { self.error = true; }
        } else {
            self.setKSnps.clear();
        }
        // Read covariates before the genotype files.
        if !self.file_cvt.is_empty() {
            if !io::read_file_cvt(&self.file_cvt, &mut self.indicator_cvt, &mut self.cvt, &mut self.n_cvt) { self.error = true; }
            if self.indicator_cvt.is_empty() { self.n_cvt = 1; }
        } else {
            self.n_cvt = 1;
        }
        if !self.file_gxe.is_empty() && !io::read_file_column(&self.file_gxe, &mut self.indicator_gxe, &mut self.gxe, 1) { self.error = true; }
        if !self.file_weight.is_empty() && !io::read_file_column(&self.file_weight, &mut self.indicator_weight, &mut self.weight, 1) { self.error = true; }

        // Read genotype and phenotype file for PLINK format.
        if !self.file_bfile.is_empty() {
            let file_str = format!("{}.bim", self.file_bfile);
            self.snpInfo.clear();
            if !io::read_file_bim(&file_str, &mut self.snpInfo) { self.error = true; }
            // If both fam file and pheno files are used, use phenotypes inside the pheno file.
            if !self.file_pheno.is_empty() {
                if !io::read_file_pheno(&self.file_pheno, &mut self.indicator_pheno, &mut self.pheno, &self.p_column) { self.error = true; }
            } else {
                let file_str = format!("{}.fam", self.file_bfile);
                if !io::read_file_fam(&file_str, &mut self.indicator_pheno, &mut self.pheno, &mut self.mapID2num, &self.p_column) { self.error = true; }
            }
            self.process_cvt_phen();
            let mut w1 = Mat::zeros(self.ni_test, self.n_cvt);
            self.copy_cvt(&mut w1);
            let file_str = format!("{}.bed", self.file_bfile);
            // not GEMMA's: the correction `bed_truncated` of the default mode
            if !self.error { io::check_bed(&file_str, self.indicator_idv.len(), self.snpInfo.len()); }
            let ok = pass.run(&w1, self, |p, w| io::read_file_bed(&file_str, &p.setSnps, w, &p.indicator_idv, &mut p.indicator_snp, &mut p.snpInfo,
                                  p.maf_level, p.miss_level, p.hwe_level, p.r2_level, &mut p.ns_test));
            if !ok { self.error = true; }
            self.ns_total = self.indicator_snp.len();
        }

        // Read genotype and phenotype file for BIMBAM format.
        if !self.file_geno.is_empty() {
            // Annotation file before genotype file.
            if !self.file_anno.is_empty() && !io::read_file_anno(&self.file_anno, &mut self.mapRS2chr, &mut self.mapRS2bp, &mut self.mapRS2cM) { self.error = true; }
            // Phenotype file before genotype file.
            if !io::read_file_pheno(&self.file_pheno, &mut self.indicator_pheno, &mut self.pheno, &self.p_column) { self.error = true; }
            self.process_cvt_phen();
            let mut w2 = Mat::zeros(self.ni_test, self.n_cvt);
            self.copy_cvt(&mut w2);
            let file_geno = self.file_geno.clone();
            let ok = pass.run(&w2, self, |p, w| io::read_file_geno(&file_geno, &p.setSnps, w, &p.indicator_idv, &mut p.indicator_snp,
                                   p.maf_level, p.miss_level, p.hwe_level, p.r2_level,
                                   &p.mapRS2chr, &p.mapRS2bp, &p.mapRS2cM, &mut p.snpInfo, &mut p.ns_test));
            if !ok {
                self.error = true;
                return;
            }
            self.ns_total = self.indicator_snp.len();
        }

        // "For ridge prediction, read phenotype only": the test of the original also holds
        // for a PLINK fileset given together with a phenotype file, which is then read, and
        // the covariates processed, a second time.
        if self.file_geno.is_empty() && !self.file_pheno.is_empty() {
            if !io::read_file_pheno(&self.file_pheno, &mut self.indicator_pheno, &mut self.pheno, &self.p_column) { self.error = true; }
            self.process_cvt_phen();
        }

        // Compute setKSnps when -loco is passed in. Only a BIMBAM file has had its
        // annotation read at this point: with a PLINK fileset both sets stay empty.
        if !self.loco.is_empty() {
            loco_set_snps(&mut self.setKSnps, &mut self.setGWASnps, &self.mapRS2chr, &self.loco);
        }
    }

    /// `PARAM::CheckParam`: the options against each other, and the files that must exist.
    pub fn check_param(&mut self) {
        const F: &str = "CheckParam";
        let o = |s: String| out::line(&s);
        let n = |x: f64| out::fmt_f64(x);
        if self.k_mode != 1 && self.k_mode != 2 {
            o(format!("error! unknown kinship/relatedness input mode: {}", self.k_mode));
            self.error = true;
        }
        let a = self.a_mode;
        if ![1, 2, 3, 4, 5, M_LMM9, 11, 12, 13, 14, 15, 21, 22, 25, 26, 27, 28, 31, 41, 42, 43, 51, 52, 53, 54, 61, 62, 63, 66, 67, 71].contains(&a) {
            o(format!("error! unknown analysis mode: {a}. make sure -gk or -eigen or -lmm or -bslmm -predict or -calccov is specified correctly."));
            self.error = true;
        }
        if self.miss_level > 1.0 {
            o(format!("error! missing level needs to be between 0 and 1. current value = {}", n(self.miss_level)));
            self.error = true;
        }
        if self.maf_level > 0.5 {
            o(format!("error! maf level needs to be between 0 and 0.5. current value = {}", n(self.maf_level)));
            self.error = true;
        }
        if self.hwe_level > 1.0 {
            o(format!("error! hwe level needs to be between 0 and 1. current value = {}", n(self.hwe_level)));
            self.error = true;
        }
        if self.r2_level > 1.0 {
            o(format!("error! r2 level needs to be between 0 and 1. current value = {}", n(self.r2_level)));
            self.error = true;
        }
        if self.l_max < self.l_min {
            o(format!("error! maximum lambda value must be larger than the minimal value. current values = {} and {}", n(self.l_max), n(self.l_min)));
            self.error = true;
        }
        // The tests of the priors of the Bayesian model (h, s, rho, logp and their scales)
        // stand here in the original; its options are not ported and the defaults pass.
        if self.l_max < self.l_min {
            o(format!("error! maximum lambda value must be larger than the minimal value. current values = {} and {}", n(self.l_max), n(self.l_min)));
            self.error = true;
        }
        if self.p_column.is_empty() {
            self.p_column.push(1);
        } else {
            for i in 0..self.p_column.len() {
                for j in 0..i {
                    if self.p_column[i] == self.p_column[j] {
                        o(format!("error! identical phenotype columns: {}", self.p_column[i]));
                        self.error = true;
                    }
                }
            }
        }
        self.n_ph = self.p_column.len();
        if self.n_ph > 1 && ![1, 2, 3, 4, 9, 43].contains(&a) {
            o(format!("error! the current analysis mode {a} can not deal with multiple phenotypes."));
            self.error = true;
        }
        if self.p_nr > 1.0 {
            o(format!("error! pnr value must be between 0 and 1. current value = {}", n(self.p_nr)));
            self.error = true;
        }
        if !self.file_bfile.is_empty() {
            for (ext, name) in [(".bim", ".bim"), (".bed", ".bed"), (".fam", ".fam")] {
                let s = format!("{}{}", self.file_bfile, ext);
                if !stat_ok(&s) {
                    o(format!("error! fail to open {name} file: {s}"));
                    self.error = true;
                }
            }
        }
        if !self.file_geno.is_empty() && !stat_ok(&self.file_pheno) {
            o(format!("error! fail to open phenotype file: {}", self.file_pheno));
            self.error = true;
        }
        if !self.file_geno.is_empty() && !stat_ok(&self.file_geno) {
            o(format!("error! fail to open mean genotype file: {}", self.file_geno));
            self.error = true;
        }
        let mut flag = 0;
        if !self.file_bfile.is_empty() { flag += 1; }
        if !self.file_geno.is_empty() { flag += 1; }
        if flag != 1 && ![15, 27, 28, 43, 5, 61, 62, 63, 66, 67].contains(&a) {
            o("error! either plink binary files, or bimbam meangenotype files, or gene expression files are required.".to_string());
            self.error = true;
        }
        let fexists = |name: &str, file: &str, line: u32| {
            if !file.is_empty() && !stat_ok(file) { enforce_fail(&format!("{name} {file}: open file"), FILE, line, F); }
        };
        fexists("file_snps", &self.file_snps, 918);
        fexists("file_ksnps", &self.file_ksnps, 919);
        fexists("file_gwasnps", &self.file_gwasnps, 920);
        fexists("file_anno", &self.file_anno, 921);
        if !self.loco.is_empty() {
            if !((1..=4).contains(&a) || a == 9 || a == 21 || a == 22) { enforce_fail("LOCO only works with LMM and K", FILE, 925, F); }
            if !self.file_gxe.is_empty() { enforce_fail("LOCO does not support GXE (yet)", FILE, 927, F); }
            if self.file_anno.is_empty() { enforce_fail("LOCO requires annotation file (-a switch)", FILE, 929, F); }
            if !self.file_ksnps.is_empty() { enforce_fail("LOCO does not allow -ksnps switch", FILE, 930, F); }
            if !self.file_gwasnps.is_empty() { enforce_fail("LOCO does not allow -gwasnps switch", FILE, 931, F); }
        }
        fexists("file_kin", &self.file_kin, 934);
        fexists("file_cvt", &self.file_cvt, 936);
        fexists("file_gxe", &self.file_gxe, 937);
        fexists("file_weight", &self.file_weight, 939);
        if self.k_mode == 2 && !self.file_geno.is_empty() {
            o("error! use \"-km 1\" when using bimbam mean genotype file. ".to_string());
            self.error = true;
        }
        if [1, 2, 3, 4, 5, 9, 31].contains(&a) && (self.file_kin.is_empty() && (self.file_ku.is_empty() || self.file_kd.is_empty())) {
            o("error! missing relatedness file. ".to_string());
            self.error = true;
        }
    }

    /// `PARAM::CheckData`: the tables against each other, the counts, and their lines on
    /// standard output.
    pub fn check_data(&mut self) {
        let o = |s: String| out::line(&s);
        if !self.indicator_cvt.is_empty() && self.indicator_cvt.len() != self.indicator_idv.len() {
            self.error = true;
            o(format!("error! number of rows in the covariates file do not match the number of individuals. {}", self.indicator_cvt.len()));
            return;
        }
        if !self.indicator_gxe.is_empty() && self.indicator_gxe.len() != self.indicator_idv.len() {
            self.error = true;
            o("error! number of rows in the gxe file do not match the number of individuals. ".to_string());
            return;
        }
        if !self.indicator_weight.is_empty() && self.indicator_weight.len() != self.indicator_idv.len() {
            self.error = true;
            o("error! number of rows in the weight file do not match the number of individuals. ".to_string());
            return;
        }
        self.ni_total = self.indicator_idv.len();
        self.ni_test = self.indicator_idv.iter().filter(|&&x| x != 0).count();
        self.ni_cvt = self.indicator_cvt.iter().filter(|&&x| x != 0).count();
        self.np_obs = 0;
        self.np_miss = 0;
        for i in 0..self.indicator_pheno.len() {
            if !self.indicator_cvt.is_empty() && self.indicator_cvt[i] == 0 { continue; }
            if !self.indicator_gxe.is_empty() && self.indicator_gxe[i] == 0 { continue; }
            if !self.indicator_weight.is_empty() && self.indicator_weight[i] == 0 { continue; }
            for &x in &self.indicator_pheno[i] {
                if x == 0 { self.np_miss += 1; } else { self.np_obs += 1; }
            }
        }
        if self.ni_test == 0 { enforce_fail("number of analyzed individuals equals 0.", FILE, 1081, "CheckData"); }
        o(format!("## number of total individuals = {}", self.ni_total));
        o(format!("## number of analyzed individuals = {}", self.ni_test));
        o(format!("## number of covariates = {}", self.n_cvt));
        o(format!("## number of phenotypes = {}", self.n_ph));
        if self.a_mode != 5 {
            if !self.loco.is_empty() { o(format!("## leave one chromosome out (LOCO) = {:>8}", self.loco)); }
            o(format!("## number of total SNPs/var        = {:>8}", self.ns_total));
            if !self.setSnps.is_empty() { o(format!("## number of considered SNPS       = {:>8}", self.setSnps.len())); }
            if !self.setKSnps.is_empty() { o(format!("## number of SNPS for K            = {:>8}", self.setKSnps.len())); }
            if !self.setGWASnps.is_empty() { o(format!("## number of SNPS for GWAS         = {:>8}", self.setGWASnps.len())); }
            o(format!("## number of analyzed SNPs         = {:>8}", self.ns_test));
        }
    }

    /// `PARAM::PrintSummary`
    pub fn print_summary(&self) {
        if self.n_ph == 1 {
            out::line(&format!("pve estimate ={}", out::fmt_f64(self.pve_null)));
            out::line(&format!("se(pve) ={}", out::fmt_f64(self.pve_se_null)));
        }
    }

    /// `PARAM::CalcKin`: the relationship matrix of all individuals.
    pub fn calc_kin(&mut self, matrix_kin: &mut Mat) {
        for v in matrix_kin.data.iter_mut() { *v = 0.0; }
        let k_mode = self.a_mode as i32 - 20;
        if !self.file_bfile.is_empty() {
            let file_str = format!("{}.bed", self.file_bfile);
            if !kin::plink_kin(&file_str, &self.indicator_snp, k_mode, self.d_pace as i32, matrix_kin) { self.error = true; }
        } else if !kin::bimbam_kin(&self.file_geno, &self.setKSnps, &self.indicator_snp, k_mode, self.d_pace as i32, matrix_kin, true) {
            self.error = true;
        }
    }

    fn out_path(&self, suffix: &str) -> String { format!("{}/{}.{}.txt", self.path_out, self.file_out, suffix) }

    /// `PARAM::WriteMatrix`: a matrix as text, ten significant digits, tabs between.
    pub fn write_matrix(&self, matrix_u: &Mat, suffix: &str) {
        let file_str = self.out_path(suffix);
        let mut s = String::with_capacity(matrix_u.data.len() * 14);
        for i in 0..matrix_u.size1 {
            for j in 0..matrix_u.size2 {
                if j != 0 { s.push('\t'); }
                s.push_str(&crate::fmt::general(matrix_u.get(i, j), 10));
            }
            s.push('\n');
        }
        if !crate::outfile::write(&file_str, s.as_bytes()) { out::line(&format!("error writing file: {file_str}")); }
    }

    /// `PARAM::WriteVector(vector_D, suffix)`: a vector as text, a number per line.
    pub fn write_vector(&self, vector_d: &[f64], suffix: &str) {
        let file_str = self.out_path(suffix);
        let mut s = String::new();
        for &x in vector_d {
            s.push_str(&crate::fmt::general(x, 10));
            s.push('\n');
        }
        if !crate::outfile::write(&file_str, s.as_bytes()) { out::line(&format!("error writing file: {file_str}")); }
    }

    /// `PARAM::CheckCvt`: a covariate table without a constant column gets a column of ones.
    fn check_cvt(&mut self) {
        if self.indicator_cvt.is_empty() { return; }
        let mut w = Mat::zeros(self.ni_test, self.n_cvt);
        let mut ci_test = 0usize;
        for i in 0..self.indicator_idv.len() {
            if self.indicator_idv[i] == 0 || self.indicator_cvt[i] == 0 { continue; }
            for j in 0..self.n_cvt { crate::debug::gsl_matrix_set(&mut w, ci_test, j, self.cvt_value(i, j)); }
            ci_test += 1;
        }
        let mut flag_ipt = 0;
        let mut n_remove = 0usize;
        for j in 0..w.size2 {
            // gsl_vector_minmax: a NaN is both
            let (mut v_min, mut v_max) = (w.get(0, j), w.get(0, j));
            for i in 0..w.size1 {
                let x = w.get(i, j);
                if x < v_min { v_min = x; }
                if x > v_max { v_max = x; }
                if x.is_nan() { v_min = x; v_max = x; break; }
            }
            if v_min == v_max { flag_ipt = 1; n_remove += 1; }
        }
        if self.n_cvt == n_remove {
            self.indicator_cvt_ghost = std::mem::take(&mut self.indicator_cvt);
            self.n_cvt = 1;
        } else if flag_ipt == 0 {
            info_msg("no intercept term is found in the cvt file: a column of 1s is added");
            for i in 0..self.indicator_idv.len() {
                if self.indicator_idv[i] == 0 || self.indicator_cvt[i] == 0 { continue; }
                self.cvt[i].push(1.0);
            }
            self.n_cvt += 1;
        }
    }

    /// `cvt[i][j]`; a row that is too short has no defined value in the original.
    fn cvt_value(&self, i: usize, j: usize) -> f64 {
        match self.cvt.get(i).and_then(|r| r.get(j)) {
            Some(&x) => x,
            None => crate::debug::undefined("a row of the covariate file with fewer columns than the others"),
        }
    }

    /// `PARAM::ProcessCvtPhen`: which individuals are analysed (every phenotype asked for,
    /// every covariate, and the weight are there), their number, and the covariates.
    pub fn process_cvt_phen(&mut self) {
        self.indicator_idv.clear();
        for row in &self.indicator_pheno {
            let mut k = 1;
            for &x in row { if x == 0 { k = 0; } }
            self.indicator_idv.push(k);
        }
        let short = || -> ! { crate::debug::undefined("a covariate, gxe or weight file with fewer rows than there are individuals") };
        if !self.indicator_cvt.is_empty() {
            for i in 0..self.indicator_idv.len() {
                match self.indicator_cvt.get(i) { Some(&x) => self.indicator_idv[i] *= x, None => short() }
            }
        }
        if !self.indicator_gxe.is_empty() {
            for i in 0..self.indicator_idv.len() {
                match self.indicator_gxe.get(i) { Some(&x) => self.indicator_idv[i] *= x, None => short() }
            }
        }
        if !self.indicator_weight.is_empty() {
            for i in 0..self.indicator_idv.len() {
                match self.indicator_weight.get(i) { Some(&x) => self.indicator_idv[i] *= x, None => short() }
            }
        }
        self.ni_test = self.indicator_idv.iter().filter(|&&x| x != 0).count();
        if self.ni_test == 0 { enforce_fail("number of analyzed individuals equals 0.", FILE, 2075, "ProcessCvtPhen"); }
        if !self.indicator_cvt.is_empty() {
            self.check_cvt();
        } else {
            // pushed into the storage the cleared vector left, where there is one
            self.indicator_cvt_ghost.clear();
            for _ in 0..self.indicator_idv.len() {
                self.indicator_cvt.push(1);
                self.cvt.push(vec![1.0]);
            }
        }
    }

    /// `PARAM::CopyCvt`: the covariates of the analysed individuals.
    pub fn copy_cvt(&self, w: &mut Mat) {
        let mut ci_test = 0usize;
        for i in 0..self.indicator_idv.len() {
            if self.indicator_idv[i] == 0 || self.cvt_ind(i) == 0 { continue; }
            for j in 0..self.n_cvt { crate::debug::gsl_matrix_set(w, ci_test, j, self.cvt_value(i, j)); }
            ci_test += 1;
        }
    }

    /// `PARAM::CopyGxe`
    pub fn copy_gxe(&self, env: &mut [f64]) {
        let mut ci_test = 0usize;
        for i in 0..self.indicator_idv.len() {
            if self.indicator_idv[i] == 0 || self.indicator_gxe[i] == 0 { continue; }
            crate::debug::gsl_vector_set(env, ci_test, self.gxe[i]);
            ci_test += 1;
        }
    }

    /// `PARAM::CopyWeight`
    pub fn copy_weight(&self, w: &mut [f64]) {
        let mut ci_test = 0usize;
        for i in 0..self.indicator_idv.len() {
            if self.indicator_idv[i] == 0 || self.indicator_weight[i] == 0 { continue; }
            crate::debug::gsl_vector_set(w, ci_test, self.weight[i]);
            ci_test += 1;
        }
    }

    /// `PARAM::CopyCvtPhen(W, Y, flag)` for a matrix of phenotypes: the covariates and the
    /// phenotypes of the analysed individuals (`flag` 0), a row each.
    pub fn copy_cvt_phen(&self, w: &mut Mat, y: &mut Mat, flag: usize) {
        let mut ci_test = 0usize;
        for i in 0..self.indicator_idv.len() {
            if flag == 0 {
                if self.indicator_idv[i] == 0 { continue; }
            } else if self.cvt_ind(i) == 0 {
                continue;
            }
            for j in 0..self.n_ph { crate::debug::gsl_matrix_set(y, ci_test, j, self.pheno[i][j]); }
            for j in 0..self.n_cvt { crate::debug::gsl_matrix_set(w, ci_test, j, self.cvt_value(i, j)); }
            ci_test += 1;
        }
    }
}
