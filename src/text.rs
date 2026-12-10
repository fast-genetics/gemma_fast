// SPDX-License-Identifier: GPL-3.0-or-later
//! How GEMMA 0.98.5 turns the text of its input files into lines, fields and numbers
//! (gemma_io.cpp): the C library's `atof`, `atoi`, `atol` (glibc 2.31, the "C" locale),
//! `strtok`, the two ways a line is fetched (`std::getline` and GEMMA's own `safeGetline`),
//! and the stream states that decide where a reading loop ends.
//!
//! Text is bytes: nothing here assumes UTF-8. A C string ends at its first NUL byte, so a
//! line that holds one is cut there for `strtok` and the conversions, as in the original
//! (which hands `line.c_str()` to them).

// ---------------------------------------------------------------------------------------
// Numbers: strtod, atof, strtol, atol, atoi

/// `isspace` in the "C" locale: space, `\t`, `\n`, `\v`, `\f`, `\r`.
#[inline]
pub fn is_space(c: u8) -> bool { c == b' ' || (9..=13).contains(&c) }

#[inline]
fn at(s: &[u8], i: usize) -> u8 { if i < s.len() { s[i] } else { 0 } }

#[inline]
fn hexval(c: u8) -> Option<u32> { (c as char).to_digit(16) }

/// A C string: the bytes before the first NUL.
#[inline]
pub fn c_str(s: &[u8]) -> &[u8] { match s.iter().position(|&c| c == 0) { Some(n) => &s[..n], None => s } }

/// `strtod(s, &end)` of glibc 2.31 in the "C" locale, rounding to nearest: the value and
/// the number of bytes used (0 when no number stands at the start, and the value is then 0).
///
/// Leading white space is skipped; then an optional sign and one of: a decimal number
/// (digits with an optional point, at least one digit, an optional exponent `e` or `E`
/// with an optional sign and at least one digit); a hexadecimal number (`0x` or `0X`,
/// hexadecimal digits with an optional point, at least one digit, an optional binary
/// exponent `p` or `P`); `inf` or `infinity`; `nan` or `nan(` letters, digits, underscores
/// `)`, all without regard to case. The longest such start of the string is converted,
/// correctly rounded (ties to even); a value too large gives infinity, one too small a
/// subnormal number or zero. `0x` without a hexadecimal digit after it is the number 0
/// (one byte used). The sign of a NaN is that of the text; the number in the parentheses
/// of `nan(...)`, if it is one for `strtoull` with base 0, becomes the low 51 bits.
pub fn strtod(s: &[u8]) -> (f64, usize) {
    let s = c_str(s);
    let mut i = 0;
    while is_space(at(s, i)) { i += 1; }
    let mut neg = false;
    if at(s, i) == b'-' { neg = true; i += 1; } else if at(s, i) == b'+' { i += 1; }
    let sign = |x: f64| if neg { -x } else { x };
    let lower = |k: usize| at(s, k).to_ascii_lowercase();
    let c = at(s, i);
    // inf, infinity, nan, nan(...)
    if !(c.is_ascii_digit() || (c == b'.' && at(s, i + 1).is_ascii_digit())) {
        let word = |k: usize, w: &[u8]| w.iter().enumerate().all(|(j, &b)| lower(k + j) == b);
        if word(i, b"inf") {
            let end = if word(i + 3, b"inity") { i + 8 } else { i + 3 };
            return (sign(f64::INFINITY), end);
        }
        if word(i, b"nan") {
            let mut end = i + 3;
            let mut bits: u64 = 0x7ff8_0000_0000_0000;
            if at(s, end) == b'(' {
                let start = end + 1;
                let mut k = start;
                while at(s, k).is_ascii_alphanumeric() || at(s, k) == b'_' { k += 1; }
                if at(s, k) == b')' {
                    let (mant, used) = strtoull0(&s[start..k]);
                    if used == k - start { bits |= mant & 0x0007_ffff_ffff_ffff; }
                    end = k + 1;
                }
            }
            if neg { bits |= 0x8000_0000_0000_0000; }
            return (f64::from_bits(bits), end);
        }
        return (0.0, 0);
    }
    // A hexadecimal number.
    if c == b'0' && lower(i + 1) == b'x'
        && (hexval(at(s, i + 2)).is_some() || (at(s, i + 2) == b'.' && hexval(at(s, i + 3)).is_some()))
    {
        let mut k = i + 2;
        let mut mant: u64 = 0;       // the first 16 significant digits
        let mut nd = 0;              // how many of them
        let mut sticky = false;      // a non-zero digit beyond them
        let mut exp: i64 = 0;        // the value is mant * 2^exp (and the sticky rest)
        let mut seen_point = false;
        loop {
            let ch = at(s, k);
            if ch == b'.' && !seen_point { seen_point = true; k += 1; continue; }
            let Some(d) = hexval(ch) else { break };
            if nd < 16 {
                if mant != 0 || d != 0 { mant = (mant << 4) | d as u64; nd += 1; }
                if seen_point { exp -= 4; }
            } else {
                if d != 0 { sticky = true; }
                if !seen_point { exp += 4; }
            }
            k += 1;
        }
        if lower(k) == b'p' {
            let mut j = k + 1;
            let mut eneg = false;
            if at(s, j) == b'-' { eneg = true; j += 1; } else if at(s, j) == b'+' { j += 1; }
            if at(s, j).is_ascii_digit() {
                let mut e: i64 = 0;
                while at(s, j).is_ascii_digit() { e = (e * 10 + (at(s, j) - b'0') as i64).min(1 << 40); j += 1; }
                exp += if eneg { -e } else { e };
                k = j;
            }
        }
        return (sign(bin_to_f64(mant, exp, sticky)), k);
    }
    // A decimal number.
    let start = i;
    let mut k = i;
    while at(s, k).is_ascii_digit() { k += 1; }
    if at(s, k) == b'.' { k += 1; while at(s, k).is_ascii_digit() { k += 1; } }
    let mant_end = k;
    let mut exp: i64 = 0;
    if lower(k) == b'e' {
        let mut j = k + 1;
        let mut eneg = false;
        if at(s, j) == b'-' { eneg = true; j += 1; } else if at(s, j) == b'+' { j += 1; }
        if at(s, j).is_ascii_digit() {
            while at(s, j).is_ascii_digit() { exp = (exp * 10 + (at(s, j) - b'0') as i64).min(1 << 40); j += 1; }
            if eneg { exp = -exp; }
            k = j;
        }
    }
    // Rust's conversion of a decimal string is correctly rounded for any number of digits,
    // as glibc's is; it is given the digits and the exponent in its own grammar.
    let mut t = String::with_capacity(mant_end - start + 24);
    for &b in &s[start..mant_end] { t.push(b as char); }
    if t.ends_with('.') { t.push('0'); }
    if t.starts_with('.') { t.insert(0, '0'); }
    if s[start..mant_end].iter().all(|&b| b == b'0' || b == b'.') { return (sign(0.0), k); }
    t.push('e');
    t.push_str(&exp.to_string());
    let v: f64 = t.parse().expect("a decimal number");
    (sign(v), k)
}

/// `mant * 2^exp`, plus something below the last bit of `mant` if `sticky`, as the nearest
/// double (ties to even).
fn bin_to_f64(mant: u64, exp: i64, sticky: bool) -> f64 {
    if mant == 0 { return 0.0; }
    let lz = mant.leading_zeros() as i64;
    let m = mant << lz;                       // bit 63 set
    let e = exp - lz + 63;                    // the value is in [2^e, 2^(e+1))
    if e > 1023 { return f64::INFINITY; }
    // Bits kept: 53 for a normal number, fewer for a subnormal one.
    let keep: i64 = if e >= -1022 { 53 } else { 53 - (-1022 - e) };
    if keep < 0 { return 0.0; }
    let drop = (64 - keep) as u32;            // 11 ..= 64
    let (q, rest) = if drop == 64 { (0u64, m) } else { (m >> drop, m << (64 - drop)) };
    let half = 1u64 << 63;
    let up = rest > half || (rest == half && (sticky || q & 1 == 1));
    let q = q + up as u64;
    // The result is q * 2^p with q at most 2^53, and it is a double: build it from its bits.
    let p = e - keep + 1;
    if q == 0 { return 0.0; }
    let top = 63 - q.leading_zeros() as i64;  // q is in [2^top, 2^(top+1)), top <= 53
    let ex = top + p;
    if ex > 1023 { return f64::INFINITY; }
    if ex >= -1022 {
        let frac = if top <= 52 { q << (52 - top) } else { q >> (top - 52) };
        f64::from_bits((((ex + 1023) as u64) << 52) | (frac & ((1u64 << 52) - 1)))
    } else {
        f64::from_bits(q << (p + 1074))
    }
}

/// `strtoull(s, &end, 0)`: the value and the bytes used (the sign and white space allowed
/// by C are not, here: the caller hands over letters, digits and underscores only).
fn strtoull0(s: &[u8]) -> (u64, usize) {
    let (base, mut k) = if at(s, 0) == b'0' && at(s, 1).to_ascii_lowercase() == b'x' && hexval(at(s, 2)).is_some() { (16u64, 2) }
        else if at(s, 0) == b'0' { (8, 0) } else { (10, 0) };
    let mut v: u64 = 0;
    let mut over = false;
    let start = k;
    while let Some(d) = (at(s, k) as char).to_digit(base as u32) {
        let (a, o1) = v.overflowing_mul(base);
        let (b, o2) = a.overflowing_add(d as u64);
        over |= o1 | o2;
        v = b;
        k += 1;
    }
    if k == start { return (0, 0); }
    (if over { u64::MAX } else { v }, k)
}

/// `atof(s)`: `strtod(s, NULL)`. Text that does not start with a number gives 0: so do
/// `NA` and the empty string, and `1.5abc` gives 1.5.
#[inline]
pub fn atof(s: &[u8]) -> f64 { strtod(s).0 }

/// `strtol(s, &end, 10)` on x86-64 Linux (`long` has 64 bits): leading white space, an
/// optional sign, decimal digits; a value out of range is `LONG_MAX` or `LONG_MIN`.
/// The value and the bytes used (0 without a digit).
pub fn strtol10(s: &[u8]) -> (i64, usize) {
    let s = c_str(s);
    let mut i = 0;
    while is_space(at(s, i)) { i += 1; }
    let mut neg = false;
    if at(s, i) == b'-' { neg = true; i += 1; } else if at(s, i) == b'+' { i += 1; }
    if !at(s, i).is_ascii_digit() { return (0, 0); }
    let mut v: i128 = 0;
    while at(s, i).is_ascii_digit() {
        v = (v * 10 + (at(s, i) - b'0') as i128).min(1 << 100);
        i += 1;
    }
    if neg { v = -v; }
    (v.clamp(i64::MIN as i128, i64::MAX as i128) as i64, i)
}

/// `atol(s)`: `strtol(s, NULL, 10)`.
#[inline]
pub fn atol(s: &[u8]) -> i64 { strtol10(s).0 }

/// `atoi(s)` of glibc: `(int) strtol(s, NULL, 10)`, the low 32 bits of the `long` (so a
/// number above `LONG_MAX` gives -1, and 4294967297 gives 1).
#[inline]
pub fn atoi(s: &[u8]) -> i32 { strtol10(s).0 as i32 }

// ---------------------------------------------------------------------------------------
// Fields: strtok

/// `strtok` over one line: `Strtok::new(line)` stands for the first call
/// `strtok(line, delims)` together with the calls `strtok(NULL, delims)` after it, each
/// made by [`Strtok::next`] with its own set of delimiters, as C allows.
///
/// A token is a longest run of bytes that are not delimiters; runs of delimiters between
/// tokens count as one, so an empty field cannot be expressed (`a,,b` has two tokens, and
/// so has `a, b`). The line ends at its first NUL byte. After the last token every call
/// gives `None`, as the C function gives `NULL`.
#[derive(Clone, Debug)]
pub struct Strtok<'a> { s: &'a [u8], pos: usize }

impl<'a> Strtok<'a> {
    pub fn new(line: &'a [u8]) -> Strtok<'a> { Strtok { s: c_str(line), pos: 0 } }
    /// The next token, or `None` when only delimiters are left.
    pub fn next(&mut self, delims: &[u8]) -> Option<&'a [u8]> {
        let s = self.s;
        let mut i = self.pos;
        while i < s.len() && delims.contains(&s[i]) { i += 1; }
        if i == s.len() { self.pos = i; return None; }
        let start = i;
        while i < s.len() && !delims.contains(&s[i]) { i += 1; }
        // The C function writes a NUL over the delimiter and goes on behind it.
        self.pos = if i < s.len() { i + 1 } else { i };
        Some(&s[start..i])
    }
}

/// The delimiters of most of GEMMA's readers: `" ,\t"` (LM's `" , \t"` is the same set).
pub const DELIM_SCT: &[u8] = b" ,\t";
/// The delimiters of the readers of PLINK's `.bim` and `.fam` files: `" \t"`.
pub const DELIM_ST: &[u8] = b" \t";

// ---------------------------------------------------------------------------------------
// Lines: std::getline, safeGetline, and the state of the stream

/// An input stream over the bytes of a file (already decompressed, if it was compressed
/// with gzip: GEMMA's `igzstream` reads both kinds), with the two state bits of a C++
/// stream that GEMMA's loops look at.
#[derive(Clone, Debug)]
pub struct Stream<'a> { pub data: &'a [u8], pub pos: usize, pub eofbit: bool, pub failbit: bool }

impl<'a> Stream<'a> {
    pub fn new(data: &'a [u8]) -> Stream<'a> { Stream { data, pos: 0, eofbit: false, failbit: false } }

    /// `stream.eof()`.
    pub fn eof(&self) -> bool { self.eofbit }
    /// `(bool) stream`, as in `while (getline(infile, line))`: true unless `failbit` is set.
    pub fn ok(&self) -> bool { !self.failbit }

    /// `std::getline(stream, line)`: the bytes up to the next `\n`, which is consumed and
    /// not stored; a `\r` before it stays in the line. At the end of the data: a last line
    /// without `\n` is delivered and `eofbit` is set; a call that finds no byte at all
    /// clears `line` and sets `eofbit` and `failbit`; and once the stream is in one of
    /// these states a call changes nothing, `line` keeps what it held (`failbit` is set).
    ///
    /// So of GEMMA's two loops, `while (getline(f, line))` works on a last line without
    /// `\n`, and `while (!safe_get_line(f, line).eof())` (which is `std::getline` unless
    /// `-legacy` is given) does not: it ends before it.
    pub fn getline(&mut self, line: &mut Vec<u8>) -> &mut Self {
        if self.eofbit || self.failbit { self.failbit = true; return self; }
        line.clear();
        match self.data[self.pos..].iter().position(|&c| c == b'\n') {
            Some(n) => { line.extend_from_slice(&self.data[self.pos..self.pos + n]); self.pos += n + 1; }
            None => {
                line.extend_from_slice(&self.data[self.pos..]);
                self.pos = self.data.len();
                self.eofbit = true;
                if line.is_empty() { self.failbit = true; }
            }
        }
        self
    }

    /// GEMMA's `safeGetline(stream, t)` (gemma_io.cpp): the bytes up to the next `\n`,
    /// `\r\n` or lone `\r`, which is consumed and not stored. At the end of the data a
    /// last line without an end is delivered with no state bit set; `eofbit` is set only
    /// by a call that finds no byte at all (`t` is then empty). The function reads the
    /// buffer whatever the state of the stream, so a call after the end gives the same
    /// again.
    pub fn safe_getline(&mut self, t: &mut Vec<u8>) -> &mut Self {
        t.clear();
        // The sentry: on a stream that is not good it sets failbit, and the function reads on.
        if self.eofbit || self.failbit { self.failbit = true; }
        loop {
            if self.pos >= self.data.len() {
                if t.is_empty() { self.eofbit = true; }
                return self;
            }
            let c = self.data[self.pos];
            self.pos += 1;
            match c {
                b'\n' => return self,
                b'\r' => { if self.pos < self.data.len() && self.data[self.pos] == b'\n' { self.pos += 1; } return self; }
                _ => t.push(c),
            }
        }
    }

    /// `CountFileLines`: the number of `\n` bytes in the whole file (a last line without
    /// one is not counted).
    pub fn count_file_lines(data: &[u8]) -> usize { data.iter().filter(|&&c| c == b'\n').count() }
}

/// `isBlankLine` of gemma_io.cpp: every byte of the C string is white space for `isspace`
/// (true for an empty line).
pub fn is_blank_line(line: &[u8]) -> bool { c_str(line).iter().all(|&c| is_space(c)) }

#[cfg(test)]
mod tests {
    use super::*;

    // Each of these was observed in the pinned binary (validation/atof_oracle.py).
    #[test]
    fn atof_as_glibc() {
        let b = |s: &[u8]| atof(s).to_bits();
        assert_eq!(atof(b"1.5abc"), 1.5);
        assert_eq!(atof(b"NA"), 0.0);
        assert_eq!(atof(b""), 0.0);
        assert_eq!(atof(b"\x0b\x0c\r-1.25"), -1.25);
        assert_eq!(atof(b"1e"), 1.0);
        assert_eq!(atof(b"1e+05x"), 1e5);
        assert_eq!(atof(b".5e-1"), 0.05);
        assert_eq!(atof(b"."), 0.0);
        assert_eq!(atof(b"0x"), 0.0);
        assert_eq!(atof(b"0x.8"), 0.5);
        assert_eq!(atof(b"0X1P3"), 8.0);
        assert_eq!(atof(b"0x1p"), 1.0);
        assert_eq!(b(b"0x1.fffffffffffff8p0"), 2.0f64.to_bits());
        assert_eq!(b(b"0x1.fffffffffffff7p0"), 0x3fff_ffff_ffff_ffff);
        assert_eq!(b(b"0x1.00000000000008p0"), 1.0f64.to_bits());
        assert_eq!(b(b"0x1.000000000000080001p0"), 0x3ff0_0000_0000_0001);
        assert_eq!(b(b"0x1p-1074"), 1);
        assert_eq!(b(b"0x1p-1075"), 0);
        assert_eq!(b(b"0x1.000001p-1075"), 1);
        assert_eq!(atof(b"0x1p1024"), f64::INFINITY);
        assert_eq!(atof(b"infinityx"), f64::INFINITY);
        assert_eq!(atof(b"-INF"), f64::NEG_INFINITY);
        assert_eq!(atof(b"in"), 0.0);
        assert!(atof(b"nan(123)").is_nan() && atof(b"NaNx").is_nan());
        assert!(atof(b"-nan").is_sign_negative());
        assert_eq!(atof(b"9007199254740993"), 9007199254740992.0);
        assert_eq!(atof(b"9007199254740993.0000000000000000000000001"), 9007199254740994.0);
        assert_eq!(atof(b"1.7976931348623159e308"), f64::INFINITY);
        assert_eq!(atof(b"1.7976931348623158e308"), f64::MAX);
        assert_eq!(b(b"2.4703282292062327e-324"), 0);
        assert_eq!(b(b"2.4703282292062328e-324"), 1);
        assert_eq!(atof(b"1e99999999999999999999"), f64::INFINITY);
        assert_eq!(atof(b"0e99999999999999999999"), 0.0);
        assert_eq!(atof(b"1.5\0junk"), 1.5);
    }

    #[test]
    fn integers() {
        assert_eq!(atol(b"12abc"), 12);
        assert_eq!(atol(b"1e5"), 1);
        assert_eq!(atol(b"017"), 17);
        assert_eq!(atol(b"0x1f"), 0);
        assert_eq!(atol(b"\x0b\x0c89"), 89);
        assert_eq!(atol(b"99999999999999999999999999"), i64::MAX);
        assert_eq!(atol(b"-9223372036854775809"), i64::MIN);
        assert_eq!(atoi(b"4294967297"), 1);
        assert_eq!(atoi(b"9223372036854775808"), -1);
        assert_eq!(atoi(b"+2"), 2);
    }

    #[test]
    fn fields_and_lines() {
        let mut t = Strtok::new(b" ,a,, b\tc\0d");
        assert_eq!(t.next(DELIM_SCT), Some(&b"a"[..]));
        assert_eq!(t.next(DELIM_ST), Some(&b","[..]));
        assert_eq!(t.next(DELIM_SCT), Some(&b"b"[..]));
        assert_eq!(t.next(DELIM_SCT), Some(&b"c"[..]));
        assert_eq!(t.next(DELIM_SCT), None);
        assert_eq!(t.next(DELIM_SCT), None);

        let mut line = Vec::new();
        let mut s = Stream::new(b"a\r\nb\rc\n\nd");
        let mut got = Vec::new();
        while !s.safe_getline(&mut line).eof() { got.push(line.clone()); }
        assert_eq!(got, [&b"a"[..], b"b", b"c", b"", b"d"]);

        // `while (!getline(f, line).eof())` loses a last line without `\n`; `while (getline(f, line))` does not.
        let mut s = Stream::new(b"a\r\nb");
        let mut got = Vec::new();
        while !s.getline(&mut line).eof() { got.push(line.clone()); }
        assert_eq!(got, [&b"a\r"[..]]);
        let mut s = Stream::new(b"a\nb");
        let mut n = 0;
        while s.getline(&mut line).ok() { n += 1; }
        assert_eq!((n, &line[..]), (2, &b"b"[..]));
        assert_eq!(Stream::count_file_lines(b"a\nb"), 1);
    }
}
