// SPDX-License-Identifier: GPL-3.0-or-later
//! The readers of gemma_io.cpp (GEMMA 0.98.5), each as the original reads: which function
//! takes the lines apart, which delimiters, what a short line does. The line numbers in the
//! messages are those of gemma_io.cpp, which the original prints.
use crate::cstr::{atof, atol, text_in, Tok, SCT, ST};
use crate::debug::{enforce_fail, fail_at_msg, fail_msg, gsl_matrix_get, gsl_matrix_set, gsl_vector_set};
use crate::eigenlib::{lu_decomp, lu_invert};
use crate::mathfunc::calc_hwe;
use crate::out;
use crate::types::{Mat, SnpInfo};
use fast_gsl::v26::blas;
use std::collections::{BTreeMap, BTreeSet};

const FILE: &str = "src/gemma_io.cpp";

// ---- files and lines

/// A file as an `ifstream` opens it: `None` where the stream would test false.
pub fn open_ifstream(path: &str) -> Option<Vec<u8>> {
    if path.is_empty() { return None; }
    std::fs::read(path).ok()
}

/// A file as GEMMA's `igzstream` reads it. Such a stream never tests false in the original
/// (the base class is set up again after the open has failed), so a file that is not there
/// reads as an empty one, without a message. The stream reads through zlib's `gzread`: a
/// file that starts with the two bytes of gzip is decompressed (every member of it), any
/// other file is handed on as it is. Both modes refuse a damaged gzip stream.
pub fn open_igzstream(path: &str) -> Vec<u8> {
    use std::io::Read;
    let mut bytes = Vec::new();
    open_igz_reader(path).read_to_end(&mut bytes).unwrap_or_else(|e| {
        crate::debug::stop(&format!("cannot read {path}: {e}"))
    });
    bytes
}

/// Read concatenated gzip members. GEMMA and gzip allow a file to end in
/// zero padding. Check it only after the decoder has verified the CRC and
/// length of a complete member, never inside the compressed bytes.
struct Gzip<R>(Option<flate2::bufread::GzDecoder<R>>);

impl<R: std::io::BufRead> std::io::Read for Gzip<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() { return Ok(0); }
        while let Some(decoder) = &mut self.0 {
            let n = decoder.read(buf)?;
            if n != 0 { return Ok(n); }
            let mut input = self.0.take().unwrap().into_inner();
            if input.fill_buf()?.starts_with(&[0]) {
                loop {
                    let bytes = input.fill_buf()?;
                    if bytes.is_empty() { return Ok(0); }
                    if bytes.iter().any(|&b| b != 0) {
                        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "nonzero bytes after gzip padding"));
                    }
                    let n = bytes.len();
                    input.consume(n);
                }
            }
            if !input.fill_buf()?.is_empty() {
                self.0 = Some(flate2::bufread::GzDecoder::new(input));
            }
        }
        Ok(0)
    }
}

/// [`open_igzstream`] as a stream. Check reads here, before the individual line
/// readers can mistake an error for EOF. In particular the gzip CRC is checked
/// after the last row, and may fail even when the row itself was read in full.
pub fn open_igz_reader(path: &str) -> Box<dyn std::io::BufRead> {
    use std::io::{BufReader, Cursor, Read};
    struct Checked<R> { inner: R, path: String, kind: &'static str }
    impl<R: Read> Read for Checked<R> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            loop {
                match self.inner.read(buf) {
                    Ok(k) => return Ok(k),
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(e) => crate::debug::stop(&format!("cannot read {} {}: {e}", self.kind, self.path)),
                }
            }
        }
    }
    let Ok(file) = std::fs::File::open(path) else { return Box::new(&[][..]) };
    if file.metadata().map(|m| m.is_dir()).unwrap_or(true) { return Box::new(&[][..]); }
    let mut r = BufReader::with_capacity(1 << 16, Checked { inner: file, path: path.into(), kind: "input" });
    // A stream can deliver the two magic bytes in separate reads.
    let mut head = Vec::with_capacity(2);
    r.by_ref().take(2).read_to_end(&mut head).unwrap_or_else(|e| {
        crate::debug::stop(&format!("cannot read {path}: {e}"))
    });
    let gzip = head == [0x1f, 0x8b];
    let r = Cursor::new(head).chain(r);
    if gzip {
        let decoder = Gzip(Some(flate2::bufread::GzDecoder::new(r)));
        Box::new(BufReader::with_capacity(1 << 16, Checked { inner: decoder, path: path.into(), kind: "gzip input" }))
    } else {
        Box::new(r)
    }
}

/// How a loop of the original takes lines from a stream.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Lines {
    /// `while (getline(infile, line))`: lines end at `\n`; a last line without one counts.
    Getline,
    /// `while (!safeGetline(infile, line).eof())`: lines end at `\n`, `\r\n` or `\r`; a last
    /// line without an end counts.
    Safe,
    /// `while (!safe_get_line(infile, line).eof())`, which is `std::getline` and then the
    /// test of `eof()`: a last line without `\n` is dropped.
    GetlineEof,
}

/// The lines of a file, as one of the loops of the original sees them.
pub struct LineReader<'a> { buf: &'a [u8], pos: usize, how: Lines }

impl<'a> LineReader<'a> {
    pub fn new(buf: &'a [u8], how: Lines) -> Self { LineReader { buf, pos: 0, how } }
    /// One call of `safeGetline` outside a loop: the line (empty at the end of the file).
    pub fn safe_getline(&mut self) -> &'a [u8] {
        let b = self.buf;
        let start = self.pos;
        let mut i = start;
        while i < b.len() && b[i] != b'\n' && b[i] != b'\r' { i += 1; }
        let line = &b[start..i];
        if i < b.len() {
            if b[i] == b'\r' && i + 1 < b.len() && b[i + 1] == b'\n' { i += 1; }
            i += 1;
        }
        self.pos = i;
        line
    }
}

impl<'a> Iterator for LineReader<'a> {
    type Item = &'a [u8];
    fn next(&mut self) -> Option<&'a [u8]> {
        let b = self.buf;
        match self.how {
            Lines::Safe => {
                if self.pos >= b.len() { return None; }
                Some(self.safe_getline())
            }
            Lines::Getline | Lines::GetlineEof => {
                if self.pos >= b.len() { return None; }
                let start = self.pos;
                match b[start..].iter().position(|&c| c == b'\n') {
                    Some(k) => { self.pos = start + k + 1; Some(&b[start..start + k]) }
                    None => {
                        self.pos = b.len();
                        if self.how == Lines::GetlineEof { None } else { Some(&b[start..]) }
                    }
                }
            }
        }
    }
}

/// [`LineReader`] on a stream ([`open_igz_reader`]): the same lines, one held at a time.
pub struct StreamLines { r: Box<dyn std::io::BufRead>, line: Vec<u8>, how: Lines }

impl StreamLines {
    pub fn new(r: Box<dyn std::io::BufRead>, how: Lines) -> Self { StreamLines { r, line: Vec::new(), how } }
    /// The next line of the loop ([`LineReader`]'s `next`).
    pub fn next_line(&mut self) -> Option<&[u8]> {
        if self.how == Lines::Safe {
            if self.r.fill_buf().map(|b| b.is_empty()).unwrap_or(true) { return None; }
            return Some(self.safe_getline());
        }
        self.line.clear();
        let k = self.r.read_until(b'\n', &mut self.line).unwrap_or(0);
        if k == 0 { return None; }
        if self.line.last() == Some(&b'\n') {
            self.line.pop();
            Some(&self.line)
        } else if self.how == Lines::GetlineEof {
            // the correction `last_line` of the default mode: the line is read
            if crate::changes::on("last_line") { crate::changes::note("last_line", 1); Some(&self.line) } else { None }
        } else {
            Some(&self.line)
        }
    }
    /// [`LineReader::safe_getline`]
    pub fn safe_getline(&mut self) -> &[u8] {
        self.line.clear();
        loop {
            let (end, used, cr) = {
                let b = match self.r.fill_buf() { Ok(b) => b, Err(_) => &[][..] };
                if b.is_empty() { break; }
                match b.iter().position(|&c| c == b'\n' || c == b'\r') {
                    Some(k) => { self.line.extend_from_slice(&b[..k]); (true, k + 1, b[k] == b'\r') }
                    None => { self.line.extend_from_slice(b); (false, b.len(), false) }
                }
            };
            self.r.consume(used);
            if end {
                if cr && matches!(self.r.fill_buf(), Ok(b) if !b.is_empty() && b[0] == b'\n') { self.r.consume(1); }
                break;
            }
        }
        &self.line
    }
}

/// The correction `na_cr` of the default mode, for the loops that take lines with
/// `std::getline`: a carriage return at the end of the line is not part of its last field.
/// The line without it, and whether it had one.
pub fn cr_off(line: &[u8]) -> (&[u8], bool) {
    match line.split_last() {
        Some((b'\r', rest)) if crate::changes::on("na_cr") => (rest, true),
        _ => (line, false),
    }
}

/// Whether the last field of `line` (fields as `strtok` cuts them at `delims`) is the last
/// byte of the line too, so that a carriage return after it was part of the field.
fn ends_in_field(line: &[u8], delims: &[u8]) -> bool { line.last().is_some_and(|c| !delims.contains(c)) }

/// For the readers of numbers (a relationship matrix, eigenvalues, eigenvectors), where a
/// carriage return after a number changes nothing (`atof` stops at it): the line without its
/// carriage return, counted in `cr_lines` when the carriage return would have been a field of
/// its own (the line is empty without it, or ends in a delimiter) and so one number more.
fn cr_off_numbers<'a>(line: &'a [u8], delims: &[u8], cr_lines: &mut u64) -> &'a [u8] {
    let (line, cr) = cr_off(line);
    if cr && !ends_in_field(line, delims) { *cr_lines += 1; }
    line
}

/// `strtok_safe2(..., infile)`: the token, or GEMMA's failure with the place of the call.
fn safe2<'a>(t: Option<&'a [u8]>, infile: &str, function: &str, line: u32) -> &'a [u8] {
    match t {
        Some(t) => t,
        None => fail_at_msg(FILE, line, &format!("Parsing input file '{infile}' failed in function {function}")),
    }
}

/// `enforce_msg(ch_ptr, msg)`
fn need<'a>(t: Option<&'a [u8]>, msg: &str, line: u32, function: &str) -> &'a [u8] {
    match t { Some(t) => t, None => enforce_fail(msg, FILE, line, function) }
}

/// A `.bed` file as the original's `ifstream` gives it: `read(ch, 1)` leaves the byte as it
/// was once the stream has failed (a file that is too short), and `seekg` does nothing on a
/// failed stream.
///
/// Not the original's way of holding it: the file is read through a window of
/// [`BED_WINDOW`] bytes at the place of the last read, not into memory as a whole. A read at
/// or past the end of the file fails the stream, as before; so does a read the system
/// refuses, where the original's stream fails too.
pub struct BedStream { file: std::fs::File, len: usize, window: Vec<u8>, wstart: usize, pos: usize, fail: bool, pub ch: u8 }

/// The bytes of a `.bed` file that [`BedStream`] holds at a time.
pub const BED_WINDOW: usize = 1 << 20;

impl BedStream {
    /// `None` where the stream would test false (as [`open_ifstream`]: also a directory).
    pub fn open(path: &str) -> Option<BedStream> {
        if path.is_empty() { return None; }
        let file = std::fs::File::open(path).ok()?;
        let meta = file.metadata().ok()?;
        if meta.is_dir() { return None; }
        Some(BedStream { file, len: meta.len() as usize, window: Vec::new(), wstart: 0, pos: 0, fail: false, ch: 0 })
    }
    /// The window from `pos` on; `false` where the system refuses the read.
    #[cold]
    fn fill(&mut self, pos: usize) -> bool {
        use std::io::{Read, Seek, SeekFrom};
        let want = BED_WINDOW.min(self.len - pos);
        self.window.resize(want, 0);
        self.wstart = pos;
        if self.file.seek(SeekFrom::Start(pos as u64)).is_err() { self.window.clear(); return false; }
        let mut got = 0;
        while got < want {
            match self.file.read(&mut self.window[got..]) {
                Ok(0) => break,
                Ok(k) => got += k,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
        // a file that became shorter: what is there
        self.window.truncate(got);
        got > 0
    }
    /// `infile.read(ch, 1); b = ch[0];`
    #[inline]
    pub fn read(&mut self) -> u8 {
        if !self.fail {
            if self.pos >= self.len {
                self.fail = true;
            } else {
                let off = self.pos.wrapping_sub(self.wstart);
                if off < self.window.len() {
                    self.ch = self.window[off];
                    self.pos += 1;
                } else if self.fill(self.pos) {
                    self.ch = self.window[0];
                    self.pos += 1;
                } else {
                    self.fail = true;
                }
            }
        }
        self.ch
    }
    /// `infile.seekg(pos)`
    #[inline]
    pub fn seekg(&mut self, pos: usize) { if !self.fail { self.pos = pos; } }
}

// ---- the small tables

/// `ReadFile_snps`: one SNP name per line.
pub fn read_file_snps(file_snps: &str, set_snps: &mut BTreeSet<String>) -> bool {
    set_snps.clear();
    let buf = open_igzstream(file_snps);
    let mut cr_lines = 0u64;
    for line in LineReader::new(&buf, Lines::Getline) {
        let (line, cr) = cr_off(line);
        // the name is the first field: the carriage return was part of it when it is the only one
        if cr && ends_in_field(line, SCT) && Tok::new(line).next(SCT).is_some_and(|f| f.len() == line.len()) { cr_lines += 1; }
        let mut t = Tok::new(line);
        let rs = need(t.next(SCT), "Problem reading SNP file", 167, "ReadFile_snps");
        set_snps.insert(text_in(rs, file_snps));
    }
    if cr_lines > 0 { crate::changes::note("na_cr", cr_lines); }
    true
}

/// `ReadFile_anno`: rs, base position, chromosome, cM.
pub fn read_file_anno(file_anno: &str, map_rs2chr: &mut BTreeMap<String, String>, map_rs2bp: &mut BTreeMap<String, i64>, map_rs2cm: &mut BTreeMap<String, f64>) -> bool {
    const F: &str = "ReadFile_anno";
    map_rs2chr.clear();
    map_rs2bp.clear();
    let Some(buf) = open_ifstream(file_anno) else {
        out::line(&format!("error opening annotation file: {file_anno}"));
        return false;
    };
    for line in LineReader::new(&buf, Lines::Safe) {
        let mut t = Tok::new(line);
        let rs = t.next(SCT);
        // GEMMA's strtok overwrites the delimiter following the first token
        // with NUL. Its diagnostic prints the resulting C string, even when
        // the malformed line is binary.
        let bad = |reason: &[u8], number| -> ! {
            let mut msg = line.to_vec();
            if let Some(id) = rs {
                let start = line.iter().take_while(|c| SCT.contains(c)).count();
                if let Some(c) = msg.get_mut(start + id.len()) { *c = 0; }
            }
            msg.extend_from_slice(reason);
            crate::debug::enforce_fail_bytes(crate::text::c_str(&msg), FILE, number, F);
        };
        let Some(rs) = rs else { bad(b" Bad RS format", 296) };
        let Some(tok) = t.next(SCT) else { bad(b" Bad format", 301) };
        let b_pos: i64 = if tok == b"NA" { -9 } else { atol(tok) };
        if b_pos == 0 { bad(b" Bad pos format (is zero)", 308); }
        let rs = text_in(rs, file_anno);
        let chr = match t.next(SCT) { None => "-9".to_string(), Some(x) if x == b"NA" => "-9".to_string(), Some(x) => text_in(x, file_anno) };
        let cm = match t.next(SCT) { None => -9.0, Some(x) if x == b"NA" => -9.0, Some(x) => atof(x) };
        map_rs2chr.insert(rs.clone(), chr);
        map_rs2bp.insert(rs.clone(), b_pos);
        map_rs2cm.insert(rs, cm);
    }
    true
}

/// `ReadFile_column`: one column of a table of numbers, `NA` for a missing one.
pub fn read_file_column(file_pheno: &str, indicator_idv: &mut Vec<i32>, pheno: &mut Vec<f64>, p_column: i32) -> bool {
    const F: &str = "ReadFile_column";
    indicator_idv.clear();
    pheno.clear();
    let buf = open_igzstream(file_pheno);
    for line in LineReader::new(&buf, Lines::Safe) {
        let mut t = Tok::new(line);
        let mut tok = Some(safe2(t.next(SCT), file_pheno, F, 359));
        for _ in 0..(p_column - 1).max(0) { tok = t.next(SCT); }
        let tok = need(tok, "Problem reading PHENO column", 363, F);
        if tok == b"NA" { indicator_idv.push(0); pheno.push(-9.0); } else { indicator_idv.push(1); pheno.push(atof(tok)); }
    }
    true
}

/// The columns asked for (`p_column`, counted from 1) and where each goes.
fn pheno_columns(p_column: &[usize]) -> (usize, BTreeMap<usize, usize>) {
    let p_max = p_column.iter().copied().max().unwrap_or(0);
    let mut map = BTreeMap::new();
    for (i, &p) in p_column.iter().enumerate() { map.insert(p, i); }
    (p_max, map)
}

/// `ReadFile_pheno`: the phenotype file, one row per individual.
pub fn read_file_pheno(file_pheno: &str, indicator_pheno: &mut Vec<Vec<i32>>, pheno: &mut Vec<Vec<f64>>, p_column: &[usize]) -> bool {
    indicator_pheno.clear();
    pheno.clear();
    let buf = open_igzstream(file_pheno);
    let (p_max, map_p2c) = pheno_columns(p_column);
    let mut pheno_row = vec![-9.0f64; p_column.len()];
    let mut ind_pheno_row = vec![0i32; p_column.len()];
    for line in LineReader::new(&buf, Lines::Safe) {
        let mut t = Tok::new(line);
        let mut tok = t.next(SCT);
        let mut i = 0;
        while i < p_max {
            let x = need(tok, "Number of phenotypes in pheno file do not match phenotypes in geno file", 417, "ReadFile_pheno");
            if let Some(&c) = map_p2c.get(&(i + 1)) {
                if x == b"NA" { ind_pheno_row[c] = 0; pheno_row[c] = -9.0; } else { ind_pheno_row[c] = 1; pheno_row[c] = atof(x); }
            }
            i += 1;
            tok = t.next(SCT);
        }
        indicator_pheno.push(ind_pheno_row.clone());
        pheno.push(pheno_row.clone());
    }
    true
}

/// `ReadFile_cvt`: the covariates, one row per individual; a row with `NA` is left out.
pub fn read_file_cvt(file_cvt: &str, indicator_cvt: &mut Vec<i32>, cvt: &mut Vec<Vec<f64>>, n_cvt: &mut usize) -> bool {
    indicator_cvt.clear();
    let Some(buf) = open_ifstream(file_cvt) else {
        out::line(&format!("error! fail to open covariates file: {file_cvt}"));
        return false;
    };
    for line in LineReader::new(&buf, Lines::Safe) {
        let mut v_d = Vec::new();
        let mut flag_na = false;
        let mut t = Tok::new(line);
        while let Some(x) = t.next(SCT) {
            if x == b"NA" { flag_na = true; v_d.push(-9.0); } else { v_d.push(atof(x)); }
        }
        indicator_cvt.push(if flag_na { 0 } else { 1 });
        cvt.push(v_d);
    }
    if indicator_cvt.is_empty() {
        *n_cvt = 0;
    } else {
        let mut first = true;
        for i in 0..indicator_cvt.len() {
            if indicator_cvt[i] == 0 { continue; }
            if first { first = false; *n_cvt = cvt[i].len(); }
            if *n_cvt != cvt[i].len() {
                out::line(&format!("error! number of covariates in row {i} do not match other rows."));
                return false;
            }
        }
    }
    true
}

/// `ReadFile_bim`
pub fn read_file_bim(file_bim: &str, snp_info: &mut Vec<SnpInfo>) -> bool {
    const F: &str = "ReadFile_bim";
    snp_info.clear();
    let Some(buf) = open_ifstream(file_bim) else {
        out::line(&format!("error opening .bim file: {file_bim}"));
        return false;
    };
    let mut cr_lines = 0u64;
    for line in LineReader::new(&buf, Lines::Getline) {
        let (line, cr) = cr_off(line);
        // the second allele is the sixth field: the carriage return was part of it when it is the last
        if cr && ends_in_field(line, ST) && { let mut t = Tok::new(line); (0..6).all(|_| t.next(ST).is_some()) && t.next(ST).is_none() } { cr_lines += 1; }
        let mut t = Tok::new(line);
        let chr = text_in(safe2(t.next(ST), file_bim, F, 532), file_bim);
        let rs = text_in(safe2(t.next(ST), file_bim, F, 534), file_bim);
        let cm = atof(safe2(t.next(ST), file_bim, F, 536));
        let b_pos = atol(safe2(t.next(ST), file_bim, F, 538));
        let minor = text_in(safe2(t.next(ST), file_bim, F, 540), file_bim);
        let major = text_in(safe2(t.next(ST), file_bim, F, 542), file_bim);
        snp_info.push(SnpInfo { chr, rs_number: rs, c_m: cm, base_position: b_pos, a_minor: minor, a_major: major, n_miss: 0, missingness: -9.0, maf: -9.0, n_idv: 0, n_nb: 0, file_position: 0 });
    }
    if cr_lines > 0 { crate::changes::note("na_cr", cr_lines); }
    true
}

/// `ReadFile_fam`: the phenotypes of a PLINK fileset, from the sixth column on.
pub fn read_file_fam(file_fam: &str, indicator_pheno: &mut Vec<Vec<i32>>, pheno: &mut Vec<Vec<f64>>, map_id2num: &mut BTreeMap<String, i32>, p_column: &[usize]) -> bool {
    const F: &str = "ReadFile_fam";
    indicator_pheno.clear();
    pheno.clear();
    map_id2num.clear();
    let buf = open_igzstream(file_fam);
    let (p_max, map_p2c) = pheno_columns(p_column);
    let mut pheno_row = vec![-9.0f64; p_column.len()];
    let mut ind_pheno_row = vec![0i32; p_column.len()];
    let mut c = 0i32;
    for line in LineReader::new(&buf, Lines::Safe) {
        let mut t = Tok::new(line);
        safe2(t.next(ST), file_fam, F, 589);
        let id = text_in(safe2(t.next(ST), file_fam, F, 590), file_fam);
        safe2(t.next(ST), file_fam, F, 592);
        safe2(t.next(ST), file_fam, F, 593);
        safe2(t.next(ST), file_fam, F, 594);
        let mut tok = Some(safe2(t.next(ST), file_fam, F, 595));
        let mut i = 0;
        while i < p_max {
            if let Some(&col) = map_p2c.get(&(i + 1)) {
                let x = need(tok, "Problem reading FAM file (phenotypes do not match geno file)", 600, F);
                if x == b"NA" {
                    ind_pheno_row[col] = 0; pheno_row[col] = -9.0;
                } else {
                    let p = atof(x);
                    if p == -9.0 { ind_pheno_row[col] = 0; pheno_row[col] = -9.0; } else { ind_pheno_row[col] = 1; pheno_row[col] = p; }
                }
            }
            i += 1;
            tok = t.next(SCT);
        }
        indicator_pheno.push(ind_pheno_row.clone());
        pheno.push(pheno_row.clone());
        map_id2num.insert(id, c);
        c += 1;
    }
    true
}

// ---- the first pass over the genotypes: which SNPs are analysed

/// The part of the two first passes that is the same: `(W'W)^-1`, and for a SNP the test of
/// its correlation with the covariates.
struct CvtFilter<'a> { w: &'a Mat, wtwi: Mat, wtx: Vec<f64>, wtwiwtx: Vec<f64> }

impl<'a> CvtFilter<'a> {
    fn new(w: &'a Mat) -> Self {
        let c = w.size2;
        let mut wtw = Mat::zeros(c, c);
        let mut wtwi = Mat::zeros(c, c);
        blas::dgemm(b'T', b'N', c, c, w.size1, 1.0, &w.data, w.tda(), &w.data, w.tda(), 0.0, &mut wtw.data, c);
        let mut pmt = vec![0usize; c];
        lu_decomp(&mut wtw, &mut pmt);
        lu_invert(&wtw, &pmt, &mut wtwi);
        CvtFilter { w, wtwi, wtx: vec![0.0; c], wtwiwtx: vec![0.0; c] }
    }
    /// Whether the SNP is left out: `W->size2 != 1 && v_w / v_x > r2_level`.
    fn too_close(&mut self, genotype: &[f64], r2_level: f64) -> bool {
        let w = self.w;
        let c = w.size2;
        blas::dgemv(b'T', w.size1, c, 1.0, &w.data, w.tda(), genotype, 1, 0.0, &mut self.wtx, 1);
        blas::dgemv(b'N', c, c, 1.0, &self.wtwi.data, c, &self.wtx, 1, 0.0, &mut self.wtwiwtx, 1);
        let v_x = blas::ddot(genotype.len(), genotype, 1, genotype, 1);
        let v_w = blas::ddot(c, &self.wtx, 1, &self.wtwiwtx, 1);
        c != 1 && v_w / v_x > r2_level
    }
}

/// `ReadFile_geno` (the first of the two of that name): the first pass over a BIMBAM mean
/// genotype file, which fills `snpInfo` and decides which SNPs are analysed.
#[allow(clippy::too_many_arguments)]
pub fn read_file_geno(file_geno: &str, set_snps: &BTreeSet<String>, w: &Mat, indicator_idv: &[i32], indicator_snp: &mut Vec<i32>,
                      maf_level: f64, miss_level: f64, hwe_level: f64, r2_level: f64,
                      map_rs2chr: &BTreeMap<String, String>, map_rs2bp: &BTreeMap<String, i64>, map_rs2cm: &BTreeMap<String, f64>,
                      snp_info: &mut Vec<SnpInfo>, ns_test: &mut usize) -> bool {
    const F: &str = "ReadFile_geno";
    indicator_snp.clear();
    snp_info.clear();
    let mut lines = StreamLines::new(open_igz_reader(file_geno), Lines::GetlineEof);
    let mut genotype = vec![0.0f64; w.size1];
    let mut genotype_miss = vec![0.0f64; w.size1];
    let mut filter = CvtFilter::new(w);
    let ni_total = indicator_idv.len();
    let ni_test: i32 = indicator_idv.iter().sum();
    *ns_test = 0;
    let mut file_pos = 0usize;
    let mut cr_lines = 0u64;
    while let Some(line) = lines.next_line() {
        let (line, cr) = cr_off(line);
        let mut t = Tok::new(line);
        let rs = text_in(safe2(t.next(SCT), file_geno, F, 697), file_geno);
        let minor = text_in(safe2(t.next(SCT), file_geno, F, 699), file_geno);
        let major = text_in(safe2(t.next(SCT), file_geno, F, 701), file_geno);
        if !set_snps.is_empty() && !set_snps.contains(&rs) {
            snp_info.push(SnpInfo { chr: "-9".into(), rs_number: rs, c_m: -9.0, base_position: -9, a_minor: minor, a_major: major,
                                    n_miss: 0, missingness: -9.0, maf: -9.0, n_idv: 0, n_nb: 0, file_position: file_pos });
            indicator_snp.push(0);
            file_pos += 1;
            continue;
        }
        let (chr, b_pos, cm) = match map_rs2bp.get(&rs) {
            None => ("-9".to_string(), -9i64, -9.0f64),
            // `mapRS2chr[rs]` and `mapRS2cM[rs]`: the three maps are filled together
            Some(&bp) => (map_rs2chr.get(&rs).cloned().unwrap_or_default(), bp, map_rs2cm.get(&rs).copied().unwrap_or(0.0)),
        };
        let mut maf = 0.0f64;
        let mut n_miss = 0usize;
        let mut flag_poly = 0;
        let mut geno_old = -9.0f64;
        let (mut n_0, mut n_1, mut n_2) = (0usize, 0usize, 0usize);
        let mut c_idv = 0usize;
        for v in genotype_miss.iter_mut() { *v = 0.0; }
        for (i, &ind) in indicator_idv.iter().enumerate().take(ni_total) {
            let tok = safe2(t.next(SCT), file_geno, F, 744);
            if ind == 0 { continue; }
            if tok == b"NA" {
                // `NA` and the carriage return were the last field of the line: GEMMA reads the genotype 0
                if cr && i + 1 == ni_total && line.ends_with(b"NA") { cr_lines += 1; }
                gsl_vector_set(&mut genotype_miss, c_idv, 1.0);
                n_miss += 1;
                c_idv += 1;
                continue;
            }
            let geno = atof(tok);
            if (0.0..=0.5).contains(&geno) { n_0 += 1; }
            if geno > 0.5 && geno < 1.5 { n_1 += 1; }
            if (1.5..=2.0).contains(&geno) { n_2 += 1; }
            gsl_vector_set(&mut genotype, c_idv, geno);
            if flag_poly == 0 { geno_old = geno; flag_poly = 2; }
            if flag_poly == 2 && geno != geno_old { flag_poly = 1; }
            maf += geno;
            c_idv += 1;
        }
        // `ni_test - n_miss` is unsigned arithmetic in the original
        let n_obs = (ni_test as i64 as usize).wrapping_sub(n_miss);
        maf /= 2.0 * n_obs as f64;
        let missingness = n_miss as f64 / ni_test as f64;
        snp_info.push(SnpInfo { chr, rs_number: rs, c_m: cm, base_position: b_pos, a_minor: minor, a_major: major,
                                n_miss, missingness, maf, n_idv: n_obs, n_nb: 0, file_position: file_pos });
        file_pos += 1;
        if missingness > miss_level { indicator_snp.push(0); continue; }
        if (maf < maf_level || maf > (1.0 - maf_level)) && maf_level != -1.0 { indicator_snp.push(0); continue; }
        if flag_poly != 1 { indicator_snp.push(0); continue; }
        if hwe_level != 0.0 && maf_level != -1.0 && calc_hwe(n_0, n_2, n_1) < hwe_level { indicator_snp.push(0); continue; }
        for i in 0..genotype.len() {
            if genotype_miss[i] == 1.0 { genotype[i] = maf * 2.0; }
        }
        if filter.too_close(&genotype, r2_level) { indicator_snp.push(0); continue; }
        indicator_snp.push(1);
        *ns_test += 1;
    }
    if cr_lines > 0 { crate::changes::note("na_cr", cr_lines); }
    true
}

/// The number of bytes of a SNP in a `.bed` file.
pub fn bed_n_bit(ni_total: usize) -> usize { if ni_total % 4 == 0 { ni_total / 4 } else { ni_total / 4 + 1 } }

/// The correction `bed_truncated` of the default mode. GEMMA reads a `.bed` file a byte at
/// a time and never tests the stream or the three bytes at its start: after the end of a
/// file that is too short every genotype is decoded from the byte read last. Here a file
/// that is there and does not start with the bytes of a SNP-major PLINK file, or whose size
/// is not 3 + SNPs x ceil(people / 4), stops the run before any analysis (status 2). A file
/// that is too long is refused as well, as PLINK refuses it: it holds more SNPs or more
/// people than the `.bim` and `.fam` files name, so they are not of this file. A file that
/// cannot be opened is left to GEMMA's own message.
pub fn check_bed(file_bed: &str, ni_total: usize, ns_total: usize) {
    if !crate::changes::on("bed_truncated") { return; }
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(file_bed) else { return };
    let Ok(meta) = f.metadata() else { return };
    if !meta.is_file() { return; }
    let found = meta.len();
    let mut magic = [0u8; 3];
    let n = { let mut got = 0; while got < 3 { match f.read(&mut magic[got..]) { Ok(0) | Err(_) => break, Ok(k) => got += k } } got };
    let back = "GEMMA reads such a file without a word (-exact or GEMMA_FAST_OFF=bed_truncated does the same)";
    if n < 3 || magic != [0x6c, 0x1b, 0x01] {
        let hex: Vec<String> = magic[..n].iter().map(|b| format!("{b:02x}")).collect();
        crate::debug::stop(&format!("bed_truncated: {file_bed} does not start with the three bytes 6c 1b 01 of a PLINK .bed file with the SNPs in rows: it starts with {} and has {found} bytes. {back}",
            if n == 0 { "nothing".to_string() } else { hex.join(" ") }));
    }
    let n_bit = bed_n_bit(ni_total) as u64;
    let expected = 3 + ns_total as u64 * n_bit;
    if found != expected {
        crate::debug::stop(&format!("bed_truncated: {file_bed} has {found} bytes; 3 + {ns_total} SNPs x {n_bit} bytes ({ni_total} people) = {expected} bytes are expected. {back}"));
    }
}

/// `ReadFile_bed` (the first of that name): the first pass over a PLINK `.bed` file, which
/// completes `snpInfo` and decides which SNPs are analysed.
#[allow(clippy::too_many_arguments)]
pub fn read_file_bed(file_bed: &str, set_snps: &BTreeSet<String>, w: &Mat, indicator_idv: &[i32], indicator_snp: &mut Vec<i32>,
                     snp_info: &mut [SnpInfo], maf_level: f64, miss_level: f64, hwe_level: f64, r2_level: f64, ns_test: &mut usize) -> bool {
    indicator_snp.clear();
    let ns_total = snp_info.len();
    let Some(mut infile) = BedStream::open(file_bed) else {
        out::line(&format!("error reading bed file:{file_bed}"));
        return false;
    };
    let mut genotype = vec![0.0f64; w.size1];
    let mut genotype_miss = vec![0.0f64; w.size1];
    let mut filter = CvtFilter::new(w);
    let ni_total = indicator_idv.len();
    let ni_test: usize = indicator_idv.iter().map(|&x| x as i64 as usize).fold(0usize, |a, b| a.wrapping_add(b));
    *ns_test = 0;
    let n_bit = bed_n_bit(ni_total);
    for _ in 0..3 { infile.read(); }
    for t in 0..ns_total {
        infile.seekg(t * n_bit + 3);
        if !set_snps.is_empty() && !set_snps.contains(&snp_info[t].rs_number) {
            snp_info[t].n_miss = (-9i64) as usize;
            snp_info[t].missingness = -9.0;
            snp_info[t].maf = -9.0;
            snp_info[t].file_position = t;
            indicator_snp.push(0);
            continue;
        }
        let mut c = 0usize;
        let mut maf = 0.0f64;
        let mut n_miss = 0usize;
        let (mut n_0, mut n_1, mut n_2) = (0usize, 0usize, 0usize);
        let mut c_idv = 0usize;
        for v in genotype_miss.iter_mut() { *v = 0.0; }
        for i in 0..n_bit {
            let b = infile.read();
            for j in 0..4 {
                if i == n_bit - 1 && c == ni_total { break; }
                if indicator_idv[c] == 0 { c += 1; continue; }
                c += 1;
                let (lo, hi) = ((b >> (2 * j)) & 1, (b >> (2 * j + 1)) & 1);
                if lo == 0 {
                    if hi == 0 { gsl_vector_set(&mut genotype, c_idv, 2.0); maf += 2.0; n_2 += 1; }
                    else { gsl_vector_set(&mut genotype, c_idv, 1.0); maf += 1.0; n_1 += 1; }
                } else if hi == 1 {
                    gsl_vector_set(&mut genotype, c_idv, 0.0); maf += 0.0; n_0 += 1;
                } else {
                    gsl_vector_set(&mut genotype_miss, c_idv, 1.0); n_miss += 1;
                }
                c_idv += 1;
            }
        }
        let n_obs = ni_test.wrapping_sub(n_miss);
        maf /= 2.0 * n_obs as f64;
        let missingness = n_miss as f64 / ni_test as f64;
        let s = &mut snp_info[t];
        s.n_miss = n_miss;
        s.missingness = missingness;
        s.maf = maf;
        s.n_idv = n_obs;
        s.n_nb = 0;
        s.file_position = t;
        if missingness > miss_level { indicator_snp.push(0); continue; }
        if (maf < maf_level || maf > (1.0 - maf_level)) && maf_level != -1.0 { indicator_snp.push(0); continue; }
        if (n_0 + n_1) == 0 || (n_1 + n_2) == 0 || (n_2 + n_0) == 0 { indicator_snp.push(0); continue; }
        if hwe_level != 0.0 && maf_level != -1.0 && calc_hwe(n_0, n_2, n_1) < hwe_level { indicator_snp.push(0); continue; }
        for i in 0..genotype.len() {
            if genotype_miss[i] == 1.0 { genotype[i] = maf * 2.0; }
        }
        if filter.too_close(&genotype, r2_level) { indicator_snp.push(0); continue; }
        indicator_snp.push(1);
        *ns_test += 1;
    }
    true
}

// ---- the relationship matrix and its decomposition from files

/// `ReadFile_kin`: the relationship matrix of the analysed individuals, from a square matrix
/// of all individuals (`k_mode` 1) or from lines `id1 id2 value` (`k_mode` 2).
pub fn read_file_kin(file_kin: &str, indicator_idv: &[i32], map_id2num: &BTreeMap<String, i32>, k_mode: usize, g: &mut Mat) {
    const F: &str = "ReadFile_kin";
    let buf = open_igzstream(file_kin);
    let ni_total = indicator_idv.len();
    for v in g.data.iter_mut() { *v = 0.0; }
    if k_mode == 1 {
        let (mut i_test, mut i_total) = (0usize, 0usize);
        let mut cr_lines = 0u64;
        for line in LineReader::new(&buf, Lines::Getline) {
            let line = cr_off_numbers(line, SCT, &mut cr_lines);
            if i_total == ni_total { fail_msg("number of rows in the kinship file is larger than the number of phenotypes"); }
            if indicator_idv[i_total] == 0 { i_total += 1; continue; }
            let (mut j_total, mut j_test) = (0usize, 0usize);
            let mut t = Tok::new(line);
            while let Some(x) = t.next(SCT) {
                if j_total == ni_total {
                    fail_msg(&format!("number of columns in the kinship file is larger than the number of individuals for row = {i_total}"));
                }
                let d = atof(x);
                if indicator_idv[j_total] == 1 { gsl_matrix_set(g, i_test, j_test, d); j_test += 1; }
                j_total += 1;
            }
            if j_total != ni_total {
                fail_msg(&format!("number of columns in the kinship file does not match the number of individuals for row = {i_total}"));
            }
            i_total += 1;
            i_test += 1;
        }
        if i_total != ni_total { fail_msg("number of rows in the kinship file does not match the number of individuals."); }
        if cr_lines > 0 { crate::changes::note("na_cr", cr_lines); }
    } else {
        let mut map_id2id: BTreeMap<usize, usize> = BTreeMap::new();
        let mut c = 0usize;
        for (i, &ind) in indicator_idv.iter().enumerate() {
            if ind == 1 { map_id2id.insert(i, c); c += 1; }
        }
        for line in LineReader::new(&buf, Lines::Getline) {
            let line = cr_off(line).0;
            let mut t = Tok::new(line);
            let id1 = text_in(safe2(t.next(SCT), file_kin, F, 1243), file_kin);
            let id2 = text_in(safe2(t.next(SCT), file_kin, F, 1245), file_kin);
            let d = atof(safe2(t.next(SCT), file_kin, F, 1247));
            let (Some(&n1), Some(&n2)) = (map_id2num.get(&id1), map_id2num.get(&id2)) else { continue; };
            let (n1, n2) = (n1 as usize, n2 as usize);
            if indicator_idv[n1] == 0 || indicator_idv[n2] == 0 { continue; }
            // `mapID2ID[...]`: an individual that is analysed is in the map
            let (n_id1, n_id2) = (map_id2id[&n1], map_id2id[&n2]);
            let cov_d = gsl_matrix_get(g, n_id1, n_id2);
            if cov_d != 0.0 && cov_d != d {
                out::eline(&format!("error! redundant and unequal terms in the kinship file, for id1 = {id1} and id2 = {id2}"));
                fail_msg("");
            } else {
                gsl_matrix_set(g, n_id1, n_id2, d);
                gsl_matrix_set(g, n_id2, n_id1, d);
            }
        }
    }
}

/// `ReadFile_eigenU`: the eigenvectors, a matrix of text. A row or a column too many is
/// said on standard output, and then GSL's range check ends the program.
pub fn read_file_eigen_u(file_ku: &str, error: &mut bool, u: &mut Mat) {
    let buf = open_igzstream(file_ku);
    let (n_row, n_col) = (u.size1, u.size2);
    for v in u.data.iter_mut() { *v = 0.0; }
    let mut i_row = 0usize;
    let mut cr_lines = 0u64;
    for line in LineReader::new(&buf, Lines::Getline) {
        let line = cr_off_numbers(line, SCT, &mut cr_lines);
        if i_row == n_row {
            out::line("error! number of rows in the U file is larger than expected.");
            *error = true;
        }
        let mut i_col = 0usize;
        let mut t = Tok::new(line);
        while let Some(x) = t.next(SCT) {
            if i_col == n_col {
                out::line(&format!("error! number of columns in the U file is larger than expected, for row = {i_row}"));
                *error = true;
            }
            gsl_matrix_set(u, i_row, i_col, atof(x));
            i_col += 1;
        }
        i_row += 1;
    }
    if cr_lines > 0 { crate::changes::note("na_cr", cr_lines); }
}

/// `ReadFile_eigenD`: the eigenvalues, one per line.
pub fn read_file_eigen_d(file_kd: &str, error: &mut bool, eval: &mut [f64]) {
    let buf = open_igzstream(file_kd);
    let n_row = eval.len();
    for v in eval.iter_mut() { *v = 0.0; }
    let mut i_row = 0usize;
    let mut cr_lines = 0u64;
    for line in LineReader::new(&buf, Lines::Getline) {
        let line = cr_off_numbers(line, SCT, &mut cr_lines);
        if i_row == n_row {
            out::line("error! number of rows in the D file is larger than expected.");
            *error = true;
        }
        let mut t = Tok::new(line);
        let d = atof(safe2(t.next(SCT), file_kd, "ReadFile_eigenD", 1379));
        if t.next(SCT).is_some() {
            out::line(&format!("error! number of columns in the D file is larger than expected, for row = {i_row}"));
            *error = true;
        }
        gsl_vector_set(eval, i_row, d);
        i_row += 1;
    }
    if cr_lines > 0 { crate::changes::note("na_cr", cr_lines); }
}

/// `t % pace == 0` of the loops over SNPs, which decides when the progress bar is drawn. The
/// one place where the display pace (`-pace`, or the larger step the tests of a BIMBAM file
/// take) is divided by: with a pace of 0 the original divides by zero and dies of SIGFPE
/// (status 136 in a shell) at the first SNP it meets, which has no result to follow, so the
/// run is refused here, at the same SNP, with status 2. An analysis that never asks (`-eigen`,
/// or the tests of a BIMBAM file of 50 SNPs or more) runs as GEMMA's does.
pub fn at_pace(t: usize, pace: usize) -> bool {
    if pace == 0 {
        crate::debug::not_ported("-pace 0: GEMMA divides by the display pace here and dies of a division by zero (SIGFPE), and has no result");
    }
    t % pace == 0
}

/// `ProgressBar(str, p, total, ratio)` with `ratio` left at its default of -1. It leaves
/// standard output in fixed notation with no decimals.
pub fn progress_bar(p: f64, total: f64) {
    if total <= 0.0 { return; }
    let progress = 100.0 * p / total;
    let barsize = (progress / 2.0) as i32 as u32 as usize;
    if barsize > 0 { out::put(&"=".repeat(barsize)); }
    // `std::string(50 - barsize, ' ')`: a bar longer than 50 has no defined result
    if barsize > 50 { crate::debug::undefined("a progress bar beyond 100%"); }
    out::put(&" ".repeat(50 - barsize));
    out::set_precision(0);
    out::set_fixed();
    out::put(" ");
    out::num(progress);
    out::put("%");
    out::put("\r");
    out::flush();
}
