// SPDX-License-Identifier: GPL-3.0-or-later
//! The linear model of GEMMA 0.98.5 (`-lm 1` to `4`, the modes 51 to 54): lm.cpp and lm.h,
//! operation for operation.
//!
//! Not here: `LM::AnalyzeGene` (`-gene`) and `MatrixCalcLmLR` (BSLMM).
//!
//! Where the original ends the program (a field missing in a genotype line, a matrix of
//! covariates that cannot be inverted, an error raised inside GSL: each raises SIGINT after
//! a line on standard error, so the process ends with status 130), this code calls
//! [`gemma_stop`] with that line. Where the original goes on with a stream that failed (a
//! `.bed` file that is too short), so does this code, with the same values.
//!
//! The source followed is the tag v0.98.5. Without `-check` (the default) no floating-point
//! trap is set and `LUInvert` does not call `LULndet`; that is what is reproduced. With
//! `-check` the release traps on the first NaN, infinity or underflow of the LM analysis.

use crate::fmt::{fixed, sci};
use crate::io::{at_pace, progress_bar};
use crate::out;
use crate::text::{atof, Strtok};
use crate::types::{Mat, SnpInfo};
use fast_gsl::v26::{blas, cdf, linalg, Status};
use fast_libm::Glibc;

/// Why an analysis did not finish.
#[derive(Clone, Debug, PartialEq)]
pub enum LmError {
    /// A file could not be opened or written. For a genotype file the original prints
    /// `error reading ... file:` and returns from the analysis; `WriteFiles` then reads
    /// summary statistics that were never stored, which has no defined result.
    Io(String),
}

/// Where GEMMA ends the program: `fail_at_msg`, `__enforce_fail` and the handler it gives
/// GSL each write one line and raise SIGINT, which ends the process with status 130.
/// `line` is that line (it goes to standard error for the stops met here).
///
pub fn gemma_stop(line: &str) -> ! {
    crate::par::check();
    crate::out::eline(line);
    crate::debug::raise_sigint()
}

/// The line of GEMMA's handler for an error inside a distribution function. GSL names the
/// source file and line of the first `GSL_ERROR`; the library under this port hands on its
/// code only. The one case seen in the pinned binary (no residual degree of freedom:
/// "domain error in beta.c at line 56") is given as the binary gives it, any other with
/// GSL's text for the code and without the place.
fn gsl_cdf_stop(what: &str, code: i32) -> ! {
    if what == "gsl_cdf_fdist_Q" && code == 1 { gemma_stop("GSL ERROR: domain error in beta.c at line 56 errno 1") }
    let reason = match code { 1 => "domain error", 2 => "range error", 11 => "max iterations exceeded", 15 => "underflow", 16 => "overflow", 17 => "loss of accuracy", 18 => "roundoff error", _ => "error" };
    gemma_stop(&format!("GSL ERROR: {reason} in {what} errno {code}"))
}

impl std::fmt::Display for LmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LmError::Io(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for LmError {}

/// `SUMSTAT` of param.h: what is stored for one SNP.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SumStat {
    pub beta: f64,
    pub se: f64,
    pub lambda_remle: f64,
    pub lambda_mle: f64,
    pub p_wald: f64,
    pub p_lrt: f64,
    pub p_score: f64,
    pub logl_h1: f64,
}

/// Class `LM` of lm.h, with its public fields under their names.
#[derive(Clone, Debug, Default)]
pub struct Lm {
    /// Analysis mode: 50 + 1, 2, 3 or 4.
    pub a_mode: i32,
    /// Display pace of the progress bar.
    pub d_pace: usize,
    pub file_bfile: String,
    pub file_geno: String,
    pub file_out: String,
    pub path_out: String,
    pub file_gene: String,
    pub ni_total: usize,
    pub ni_test: usize,
    pub ns_total: usize,
    pub ns_test: usize,
    pub ng_total: usize,
    pub ng_test: usize,
    pub n_cvt: usize,
    /// Time spent on the tests, in minutes (a clock reading, not a result).
    pub time_opt: f64,
    /// 0 missing, 1 available for analysis.
    pub indicator_idv: Vec<i32>,
    /// 0 ignored, 1 available for analysis.
    pub indicator_snp: Vec<i32>,
    pub snp_info: Vec<SnpInfo>,
    /// One entry per analysed SNP, in the order of the file.
    pub sum_stat: Vec<SumStat>,
}

// ---------------------------------------------------------------------------------------
// The statistics (lm.cpp)

/// `CalcvPv(WtWi, Wty, Wtx, y, x, xPwy, xPwx)`: x'Py and x'Px for P = I - W (W'W)^-1 W'.
pub fn calc_vpv_xy(wtwi: &Mat, wty: &[f64], wtx: &[f64], y: &[f64], x: &[f64]) -> (f64, f64) {
    let c_size = wty.len();
    let mut wtwiwtx = vec![0.0; c_size];
    let mut xpwx = blas::ddot(x.len(), x, 1, x, 1);
    let mut xpwy = blas::ddot(x.len(), x, 1, y, 1);
    blas::dgemv(b'N', wtwi.size1, wtwi.size2, 1.0, &wtwi.data, wtwi.tda(), wtx, 1, 0.0, &mut wtwiwtx, 1);
    let d = blas::ddot(c_size, &wtwiwtx, 1, wtx, 1);
    xpwx -= d;
    let d = blas::ddot(c_size, &wtwiwtx, 1, wty, 1);
    xpwy -= d;
    (xpwy, xpwx)
}

/// `CalcvPv(WtWi, Wty, y, yPwy)`: y'Py.
pub fn calc_vpv_y(wtwi: &Mat, wty: &[f64], y: &[f64]) -> f64 {
    let c_size = wty.len();
    let mut wtwiwty = vec![0.0; c_size];
    let mut ypwy = blas::ddot(y.len(), y, 1, y, 1);
    blas::dgemv(b'N', wtwi.size1, wtwi.size2, 1.0, &wtwi.data, wtwi.tda(), wty, 1, 0.0, &mut wtwiwty, 1);
    let d = blas::ddot(c_size, &wtwiwty, 1, wty, 1);
    ypwy -= d;
    ypwy
}

/// What `LmCalcP` returns through its references.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LmP { pub beta: f64, pub se: f64, pub p_wald: f64, pub p_lrt: f64, pub p_score: f64 }

/// `LmCalcP`: the estimate, its standard error (that of the score test for `test_mode` 3,
/// of the Wald test otherwise) and the p-values of the three tests, all computed whatever
/// the mode. An error inside GSL ends the program ([`gemma_stop`]), as in the original.
pub fn lm_calc_p(test_mode: usize, ypwy: f64, xpwy: f64, xpwx: f64, df: f64, n_size: usize) -> LmP {
    let ypxy = ypwy - xpwy * xpwy / xpwx;
    let beta = xpwy / xpwx;
    let se_wald = (ypxy / (df * xpwx)).sqrt();
    let se_score = (ypwy / (n_size as f64 * xpwx)).sqrt();

    let gsl = |what: &'static str, (v, e): (f64, fast_gsl::v26::Errors)| -> f64 {
        match e.first { Some(s) if e.calls > 0 => gsl_cdf_stop(what, s.code()), _ => v }
    };
    let p_wald = gsl("gsl_cdf_fdist_Q", cdf::fdist_q_e(beta * beta / (se_wald * se_wald), 1.0, df));
    let p_score = gsl("gsl_cdf_fdist_Q", cdf::fdist_q_e(beta * beta / (se_score * se_score), 1.0, df));
    let p_lrt = gsl("gsl_cdf_chisq_Q", cdf::chisq_q_e(n_size as f64 * (ypwy.glibc_ln() - ypxy.glibc_ln()), 1.0));

    let se = if test_mode == 3 { se_score } else { se_wald };
    LmP { beta, se, p_wald, p_lrt, p_score }
}

/// What both analyses compute before the first SNP: (W'W)^-1, W'y and y'Py.
struct Basics { wtwi: Mat, wty: Vec<f64>, ypwy: f64, df: f64 }

fn basics(w: &Mat, y: &[f64]) -> Basics {
    let (n, c) = (w.size1, w.size2);
    let df = n as f64 - c as f64 - 1.0;
    let mut wtw = Mat::zeros(c, c);
    let mut wtwi = Mat::zeros(c, c);
    let mut wty = vec![0.0; c];
    let mut pmt = vec![0usize; c];
    blas::dgemm(b'T', b'N', c, c, n, 1.0, &w.data, w.tda(), &w.data, w.tda(), 0.0, &mut wtw.data, c);
    // LUDecomp, LUInvert of lapack.cpp (without `-check`, LULndet is not called).
    let _sig = linalg::lu_decomp(&mut wtw.data, c, c, &mut pmt);
    let st = linalg::lu_invert(&wtw.data, c, c, &pmt, &mut wtwi.data, c);
    // GSL_ERROR ("matrix is singular", GSL_EDOM) of gsl_linalg_LU_invx, through GEMMA's handler.
    if st != Status::Success { gemma_stop(&format!("GSL ERROR: matrix is singular in lu.c at line 449 errno {}", st.code())); }
    blas::dgemv(b'T', n, c, 1.0, &w.data, w.tda(), y, 1, 0.0, &mut wty, 1);
    let ypwy = calc_vpv_y(&wtwi, &wty, y);
    Basics { wtwi, wty, ypwy, df }
}

/// A `.bed` file read as `std::ifstream` reads it one byte at a time: the first read past
/// the end of the file fails, and from then on no seek and no read does anything, so the
/// byte read last is what the caller keeps seeing.
#[derive(Clone, Debug)]
pub struct BedStream<'a> { data: &'a [u8], pos: usize, failed: bool, ch: u8 }

impl<'a> BedStream<'a> {
    /// The stream at the start of the file. (`ch` of the original is not initialised; a
    /// file without a single byte gives 0 here.)
    pub fn new(data: &'a [u8]) -> BedStream<'a> { BedStream { data, pos: 0, failed: false, ch: 0 } }
    /// `infile.seekg(pos)`.
    #[inline]
    pub fn seekg(&mut self, pos: usize) { if !self.failed { self.pos = pos; } }
    /// `infile.read(ch, 1); b = ch[0];`
    #[inline]
    pub fn read(&mut self) -> u8 {
        if !self.failed {
            if self.pos < self.data.len() { self.ch = self.data[self.pos]; self.pos += 1; } else { self.failed = true; }
        }
        self.ch
    }
    /// Whether a read has failed.
    pub fn failed(&self) -> bool { self.failed }
}

impl Lm {
    /// `LM::AnalyzePlink(W, y)`: opens `file_bfile + ".bed"`.
    pub fn analyze_plink(&mut self, w: &Mat, y: &[f64]) -> Result<(), LmError> {
        let file_bed = format!("{}.bed", self.file_bfile);
        let bed = crate::io::open_ifstream(&file_bed).ok_or_else(|| LmError::Io(format!("error reading bed file:{file_bed}")))?;
        self.analyze_plink_bed(&bed, w, y)
    }

    /// `LM::AnalyzePlink(W, y)` on the bytes of the `.bed` file. For every SNP with
    /// `indicator_snp` 1: the genotypes of the individuals with `indicator_idv` 1 (2 for
    /// the bits 00, 1 for 01 read as bit 0 then bit 1 of a pair, 0 for 11, missing for
    /// 10), missing ones replaced by the mean of the others, then the statistics.
    pub fn analyze_plink_bed(&mut self, bed: &[u8], w: &Mat, y: &[f64]) -> Result<(), LmError> {
        let b = basics(w, y);
        let mut x = vec![0.0f64; w.size1];
        let mut wtx = vec![0.0f64; w.size2];
        let mut infile = BedStream::new(bed);

        // The number of bytes of a SNP (an `int` in the original).
        let n_bit: i32 = if self.ni_total % 4 == 0 { (self.ni_total / 4) as i32 } else { (self.ni_total / 4 + 1) as i32 };

        // The three magic numbers.
        for _ in 0..3 { infile.read(); }

        // The fast path: the SNPs on several threads, each from a stream of its own, when no
        // read can fail (a failed read is carried by the stream to every later SNP, which
        // the plain path follows). A SNP that would end the program is left to the loop
        // below, which meets it in its turn, after the progress bars before it.
        let whole = n_bit >= 0 && (n_bit as usize).checked_mul(self.snp_info.len()).and_then(|v| v.checked_add(3)).is_some_and(|v| v <= bed.len());
        let mut fast: Option<Vec<Option<(SumStat, f64)>>> = if !crate::par::plain() && whole {
            let this: &Lm = self;
            let b = &b;
            Some(crate::par::map(this.snp_info.len(), || (vec![0.0f64; w.size1], vec![0.0f64; w.size2]), |s, t| {
                if this.indicator_snp[t] == 0 { return None; }
                crate::par::speculate(|| {
                    let mut stream = BedStream::new(bed);
                    this.plink_snp(&mut stream, t, n_bit, w, y, b, &mut s.0, &mut s.1)
                })
            }))
        } else { None };

        for t in 0..self.snp_info.len() {
            if at_pace(t, self.d_pace) || t == self.snp_info.len() - 1 {
                progress_bar(t as f64, (self.snp_info.len() - 1) as f64);
            }
            if self.indicator_snp[t] == 0 { continue; }

            let (st, minutes) = match fast.as_mut().and_then(|f| f[t].take()) {
                Some(r) => r,
                None => self.plink_snp(&mut infile, t, n_bit, w, y, &b, &mut x, &mut wtx),
            };
            self.time_opt += minutes;
            self.sum_stat.push(st);
        }
        out::endl();
        Ok(())
    }

    /// One SNP of [`Lm::analyze_plink_bed`]: its genotypes from the stream and its statistics,
    /// with the minutes the original counts as time of the tests.
    #[allow(clippy::too_many_arguments)]
    fn plink_snp(&self, infile: &mut BedStream, t: usize, n_bit: i32, w: &Mat, y: &[f64], b: &Basics, x: &mut [f64], wtx: &mut [f64]) -> (SumStat, f64) {
        infile.seekg(t.wrapping_mul(n_bit as usize).wrapping_add(3));

        let mut x_mean = 0.0f64;
        let mut n_miss: i32 = 0;
        let mut ci_total: i32 = 0;
        let mut ci_test: i32 = 0;
        for i in 0..n_bit {
            let b = infile.read();
            for j in 0..4usize {
                if i == n_bit - 1 && ci_total == self.ni_total as i32 { break; }
                if self.indicator_idv[ci_total as usize] == 0 { ci_total += 1; continue; }

                if (b >> (2 * j)) & 1 == 0 {
                    if (b >> (2 * j + 1)) & 1 == 0 {
                        x[ci_test as usize] = 2.0;
                        x_mean += 2.0;
                    } else {
                        x[ci_test as usize] = 1.0;
                        x_mean += 1.0;
                    }
                } else if (b >> (2 * j + 1)) & 1 == 1 {
                    x[ci_test as usize] = 0.0;
                } else {
                    x[ci_test as usize] = -9.0;
                    n_miss += 1;
                }

                ci_total += 1;
                ci_test += 1;
            }
        }

        // `ni_test - n_miss` is computed in `size_t`.
        x_mean /= self.ni_test.wrapping_sub(n_miss as usize) as f64;

        for xi in x.iter_mut().take(self.ni_test) {
            if *xi == -9.0 { *xi = x_mean; }
        }

        blas::dgemv(b'T', w.size1, w.size2, 1.0, &w.data, w.tda(), x, 1, 0.0, wtx, 1);
        let (xpwy, xpwx) = calc_vpv_xy(&b.wtwi, &b.wty, wtx, y, x);
        let time_start = std::time::Instant::now();
        let r = lm_calc_p((self.a_mode - 50) as usize, b.ypwy, xpwy, xpwx, b.df, w.size1);
        let minutes = time_start.elapsed().as_secs_f64() / 60.0;

        (SumStat { beta: r.beta, se: r.se, lambda_remle: 0.0, lambda_mle: 0.0, p_wald: r.p_wald, p_lrt: r.p_lrt, p_score: r.p_score, logl_h1: -0.0 }, minutes)
    }

    /// `LM::AnalyzeBimbam(W, y)`: opens `file_geno`.
    pub fn analyze_bimbam(&mut self, w: &Mat, y: &[f64]) -> Result<(), LmError> {
        // an `igzstream`: a file that is not there reads as an empty one
        let geno = crate::io::open_igzstream(&self.file_geno);
        self.analyze_bimbam_text(&geno, w, y)
    }

    /// `LM::AnalyzeBimbam(W, y)` on the text of the mean genotype file. One line is read
    /// (with `std::getline`: up to `\n`, a `\r` stays in the line) for every entry of
    /// `indicator_snp`; the lines of SNPs with indicator 0 are not looked at. Fields are
    /// split by `strtok` at spaces, commas and tabs; three fields are skipped, then one
    /// field is taken for each of the `ni_total` individuals. A field that is exactly `NA`
    /// is a missing genotype, replaced by the mean of the others; any other field goes
    /// through `atof`.
    pub fn analyze_bimbam_text(&mut self, geno_text: &[u8], w: &Mat, y: &[f64]) -> Result<(), LmError> {
        let b = basics(w, y);
        let mut x = vec![0.0f64; w.size1];
        let mut x_miss = vec![0.0f64; w.size1];
        let mut wtx = vec![0.0f64; w.size2];

        // std::getline and the state of the stream: after the end of the text the line
        // keeps what the call that met the end left in it (nothing).
        let mut pos = 0usize;
        let mut stream_ok = true;
        let mut line: &[u8] = &[];
        let mut lines: Vec<&[u8]> = Vec::with_capacity(self.indicator_snp.len());
        for _ in 0..self.indicator_snp.len() {
            if stream_ok {
                match geno_text[pos..].iter().position(|&c| c == b'\n') {
                    Some(n) => { line = &geno_text[pos..pos + n]; pos += n + 1; }
                    None => { line = &geno_text[pos..]; pos = geno_text.len(); stream_ok = false; }
                }
            }
            // the correction `na_cr` of the default mode (counted by the first pass, `read_file_geno`)
            lines.push(crate::io::cr_off(line).0);
        }

        // The fast path (not GEMMA's): the SNPs on several threads, speculatively; a SNP
        // that would end the program is left to the loop below, which meets it in its turn.
        let mut fast: Option<Vec<Option<(SumStat, f64)>>> = if !crate::par::plain() {
            let this: &Lm = self;
            let (b, lines) = (&b, &lines);
            Some(crate::par::map(lines.len(), || (vec![0.0f64; w.size1], vec![0.0f64; w.size1], vec![0.0f64; w.size2]), |s, t| {
                if this.indicator_snp[t] == 0 { return None; }
                crate::par::speculate(|| this.bimbam_snp(lines[t], w, y, b, &mut s.0, &mut s.1, &mut s.2))
            }))
        } else { None };

        for (t, line) in lines.iter().enumerate() {
            if at_pace(t, self.d_pace) || t == self.ns_total.wrapping_sub(1) {
                progress_bar(t as f64, self.ns_total.wrapping_sub(1) as f64);
            }
            if self.indicator_snp[t] == 0 { continue; }
            let (st, minutes) = match fast.as_mut().and_then(|f| f[t].take()) {
                Some(r) => r,
                None => self.bimbam_snp(line, w, y, &b, &mut x, &mut x_miss, &mut wtx),
            };
            self.time_opt += minutes;
            self.sum_stat.push(st);
        }
        out::endl();
        Ok(())
    }

    /// One SNP of [`Lm::analyze_bimbam_text`], from its line: its statistics, with the minutes
    /// the original counts as time of the tests.
    #[allow(clippy::too_many_arguments)]
    fn bimbam_snp(&self, line: &[u8], w: &Mat, y: &[f64], b: &Basics, x: &mut [f64], x_miss: &mut [f64], wtx: &mut [f64]) -> (SumStat, f64) {
        const DELIMS: &[u8] = b" , \t";
        let mut tok = Strtok::new(line);
        // strtok_safe: the lines of lm.cpp (v0.98.5) that hold the four calls.
        let missing = |src_line: u32| -> ! {
            gemma_stop(&format!("**** FAILED: Parsing input file failed in function AnalyzeBimbam in src/lm.cpp at line {src_line}"))
        };
        if tok.next(DELIMS).is_none() { missing(430) }
        if tok.next(DELIMS).is_none() { missing(431) }
        if tok.next(DELIMS).is_none() { missing(432) }

        let mut x_mean = 0.0f64;
        let mut c_phen: i32 = 0;
        let mut n_miss: i32 = 0;
        for v in x_miss.iter_mut() { *v = 0.0; }
        for i in 0..self.ni_total {
            let Some(ch_ptr) = tok.next(DELIMS) else { missing(439) };
            if self.indicator_idv[i] == 0 { continue; }

            if ch_ptr == b"NA" {
                x_miss[c_phen as usize] = 0.0;
                n_miss += 1;
            } else {
                let geno = atof(ch_ptr);
                x[c_phen as usize] = geno;
                x_miss[c_phen as usize] = 1.0;
                x_mean += geno;
            }
            c_phen += 1;
        }

        x_mean /= self.ni_test.wrapping_sub(n_miss as usize) as f64;

        for i in 0..self.ni_test {
            if x_miss[i] == 0.0 { x[i] = x_mean; }
        }

        blas::dgemv(b'T', w.size1, w.size2, 1.0, &w.data, w.tda(), x, 1, 0.0, wtx, 1);
        let (xpwy, xpwx) = calc_vpv_xy(&b.wtwi, &b.wty, wtx, y, x);
        let time_start = std::time::Instant::now();
        let r = lm_calc_p((self.a_mode - 50) as usize, b.ypwy, xpwy, xpwx, b.df, w.size1);
        let minutes = time_start.elapsed().as_secs_f64() / 60.0;

        (SumStat { beta: r.beta, se: r.se, lambda_remle: 0.0, lambda_mle: 0.0, p_wald: r.p_wald, p_lrt: r.p_lrt, p_score: r.p_score, logl_h1: -0.0 }, minutes)
    }

    /// The bytes `LM::WriteFiles` writes to `path_out/file_out.assoc.txt`.
    ///
    /// Without a gene file: a header and one line per SNP with `indicator_snp` 1 (chr, rs,
    /// ps, n_mis, n_obs, allele1, allele0, af with three decimals, then the columns of the
    /// mode in `%e` form). In a mode other than 51 to 54 the original writes the leading
    /// columns and never ends a line; so does this.
    ///
    /// # Panics
    /// If there are fewer summary statistics than analysed SNPs (the original reads past
    /// the end of its vector).
    pub fn assoc_txt(&self) -> Vec<u8> {
        let mut o = String::new();
        let e = |x: f64| sci(x, 6);
        let header = |o: &mut String, a_mode: i32| match a_mode {
            51 => o.push_str("beta\tse\tp_wald\n"),
            52 => o.push_str("p_lrt\n"),
            53 => o.push_str("beta\tse\tp_score\n"),
            54 => o.push_str("beta\tse\tp_wald\tp_lrt\tp_score\n"),
            _ => {}
        };
        if !self.file_gene.is_empty() {
            o.push_str("geneID\t");
            header(&mut o, self.a_mode);
            for (t, s) in self.sum_stat.iter().enumerate() {
                o.push_str(&self.snp_info[t].rs_number);
                o.push('\t');
                match self.a_mode {
                    51 => o.push_str(&format!("{}\t{}\t{}\n", e(s.beta), e(s.se), e(s.p_wald))),
                    // The original writes a second tab here.
                    52 => o.push_str(&format!("\t{}\n", e(s.p_lrt))),
                    53 => o.push_str(&format!("{}\t{}\t{}\n", e(s.beta), e(s.se), e(s.p_score))),
                    54 => o.push_str(&format!("{}\t{}\t{}\t{}\t{}\n", e(s.beta), e(s.se), e(s.p_wald), e(s.p_lrt), e(s.p_score))),
                    _ => {}
                }
            }
        } else {
            o.push_str("chr\trs\tps\tn_mis\tn_obs\tallele1\tallele0\taf\t");
            header(&mut o, self.a_mode);
            let mut t = 0usize;
            for (i, info) in self.snp_info.iter().enumerate() {
                if self.indicator_snp[i] == 0 { continue; }
                o.push_str(&format!(
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t",
                    info.chr, info.rs_number, info.base_position, info.n_miss,
                    self.ni_test.wrapping_sub(info.n_miss), info.a_minor, info.a_major, fixed(info.maf, 3)
                ));
                let s = &self.sum_stat[t];
                match self.a_mode {
                    51 => o.push_str(&format!("{}\t{}\t{}\n", e(s.beta), e(s.se), e(s.p_wald))),
                    52 => o.push_str(&format!("{}\n", e(s.p_lrt))),
                    53 => o.push_str(&format!("{}\t{}\t{}\n", e(s.beta), e(s.se), e(s.p_score))),
                    54 => o.push_str(&format!("{}\t{}\t{}\t{}\t{}\n", e(s.beta), e(s.se), e(s.p_wald), e(s.p_lrt), e(s.p_score))),
                    _ => {}
                }
                t += 1;
            }
        }
        o.into_bytes()
    }

    /// `LM::WriteFiles`: [`Lm::assoc_txt`] written to `path_out + "/" + file_out +
    /// ".assoc.txt"`. (The original prints `error writing file:` and goes on when the file
    /// cannot be opened; a write that fails it does not notice, see [`crate::outfile`].)
    pub fn write_files(&self) -> Result<(), LmError> {
        let file_str = format!("{}/{}.assoc.txt", self.path_out, self.file_out);
        if crate::outfile::write(&file_str, &self.assoc_txt()) { Ok(()) } else { Err(LmError::Io(format!("error writing file: {file_str}"))) }
    }
}
