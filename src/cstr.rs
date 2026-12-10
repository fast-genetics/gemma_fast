// SPDX-License-Identifier: GPL-3.0-or-later
//! The C library's text functions as GEMMA's readers use them: `strtok`, `atof` (`strtod`),
//! `atoi` and `atol` (`strtol`), in the "C" locale.

/// `strtok` over one line. Each call may name its own delimiters, as GEMMA's readers do.
/// A line ends at its first NUL byte, as a C string does.
pub struct Tok<'a> { s: &'a [u8], pos: usize }

impl<'a> Tok<'a> {
    pub fn new(line: &'a [u8]) -> Tok<'a> {
        let end = line.iter().position(|&b| b == 0).unwrap_or(line.len());
        Tok { s: &line[..end], pos: 0 }
    }
    /// `strtok(line or NULL, delims)`: the next token, or `None` for a null pointer.
    pub fn next(&mut self, delims: &[u8]) -> Option<&'a [u8]> {
        let s = self.s;
        let mut i = self.pos;
        while i < s.len() && delims.contains(&s[i]) { i += 1; }
        if i >= s.len() { self.pos = s.len(); return None; }
        let start = i;
        while i < s.len() && !delims.contains(&s[i]) { i += 1; }
        self.pos = if i < s.len() { i + 1 } else { i };
        Some(&s[start..i])
    }
}

/// The delimiters of most readers.
pub const SCT: &[u8] = b" ,\t";
/// The delimiters of the .bim and .fam readers.
pub const ST: &[u8] = b" \t";

fn is_space(b: u8) -> bool { matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') }

/// `atof`: `strtod(s, NULL)`. The longest prefix that is a number, 0 for none; correctly
/// rounded, as glibc's is.
pub fn atof(s: &[u8]) -> f64 {
    let mut i = 0;
    while i < s.len() && is_space(s[i]) { i += 1; }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') { neg = s[i] == b'-'; i += 1; }
    let rest = &s[i..];
    let lower = |n: usize| -> Vec<u8> { rest.iter().take(n).map(|b| b.to_ascii_lowercase()).collect() };
    let sign = |x: f64| if neg { -x } else { x };
    if lower(3) == b"inf" { return sign(f64::INFINITY); }
    if lower(3) == b"nan" { return sign(f64::NAN.copysign(1.0)); }
    if rest.len() >= 2 && rest[0] == b'0' && (rest[1] == b'x' || rest[1] == b'X') {
        if let Some(x) = hex_float(&rest[2..]) { return sign(x); }
        return sign(0.0); // "0x" without digits: the "0" is the number
    }
    // decimal: digits [. digits] [e [sign] digits], with a digit before or after the point
    let mut j = 0;
    let int_start = j;
    while j < rest.len() && rest[j].is_ascii_digit() { j += 1; }
    let int_part = &rest[int_start..j];
    let mut frac_part: &[u8] = b"";
    if j < rest.len() && rest[j] == b'.' {
        let k = j + 1;
        let mut m = k;
        while m < rest.len() && rest[m].is_ascii_digit() { m += 1; }
        if !int_part.is_empty() || m > k { frac_part = &rest[k..m]; j = m; }
    }
    if int_part.is_empty() && frac_part.is_empty() { return 0.0; }
    let mut exp: &[u8] = b"0";
    if j < rest.len() && (rest[j] == b'e' || rest[j] == b'E') {
        let mut k = j + 1;
        if k < rest.len() && (rest[k] == b'+' || rest[k] == b'-') { k += 1; }
        let d = k;
        while k < rest.len() && rest[k].is_ascii_digit() { k += 1; }
        if k > d { exp = &rest[j + 1..k]; }
    }
    let text = format!("{}.{}e{}",
        if int_part.is_empty() { "0" } else { std::str::from_utf8(int_part).unwrap() },
        if frac_part.is_empty() { "0" } else { std::str::from_utf8(frac_part).unwrap() },
        clamp_exp(exp));
    sign(text.parse::<f64>().unwrap_or(0.0))
}

/// An exponent of any length as one that a parser of `i32` takes: beyond +-99999 every
/// number is 0 or infinite whatever its digits (a line is far shorter than 99999 digits).
fn clamp_exp(e: &[u8]) -> String {
    let (neg, digits) = match e.first() { Some(b'-') => (true, &e[1..]), Some(b'+') => (false, &e[1..]), _ => (false, e) };
    let digits: &[u8] = { let z = digits.iter().take_while(|&&b| b == b'0').count(); &digits[z..] };
    let v = if digits.len() > 5 { 99999 } else { std::str::from_utf8(digits).unwrap().parse::<i32>().unwrap_or(0) };
    format!("{}{}", if neg { "-" } else { "" }, v)
}

/// A hexadecimal floating constant after its "0x": hex digits with an optional point and an
/// optional binary exponent `p`. `None` when there is no digit.
fn hex_float(s: &[u8]) -> Option<f64> {
    let hexval = |b: u8| -> Option<u64> { (b as char).to_digit(16).map(|d| d as u64) };
    let (mut mant, mut sticky, mut exp, mut any, mut seen_point) = (0u64, false, 0i64, false, false);
    let mut i = 0;
    while i < s.len() {
        if s[i] == b'.' && !seen_point { seen_point = true; i += 1; continue; }
        let Some(d) = hexval(s[i]) else { break };
        any = true;
        if mant >> 60 == 0 { mant = mant << 4 | d; if seen_point { exp -= 4; } }
        else { sticky |= d != 0; if !seen_point { exp += 4; } }
        i += 1;
    }
    if !any { return None; }
    if i < s.len() && (s[i] == b'p' || s[i] == b'P') {
        let mut k = i + 1;
        let mut eneg = false;
        if k < s.len() && (s[k] == b'+' || s[k] == b'-') { eneg = s[k] == b'-'; k += 1; }
        let d = k;
        let mut e = 0i64;
        while k < s.len() && s[k].is_ascii_digit() { e = (e * 10 + (s[k] - b'0') as i64).min(1 << 40); k += 1; }
        if k > d { exp += if eneg { -e } else { e }; }
    }
    if mant == 0 { return Some(0.0); }
    // normalise to 64 bits, then round to 53 (or fewer for a subnormal), ties to even
    let lz = mant.leading_zeros() as i64;
    let m = mant << lz;
    let e = exp - lz; // value = m * 2^e, m in [2^63, 2^64)
    let top = e + 63; // exponent of the leading bit
    if top > 1023 { return Some(f64::INFINITY); }
    let keep: i64 = if top >= -1022 { 53 } else { 53 - (-1022 - top) };
    if keep < 0 { return Some(0.0); }
    if keep == 0 { return Some(if m > 1u64 << 63 || sticky { f64::from_bits(1) } else { 0.0 }); }
    let drop = (64 - keep) as u32; // 11..=63
    let (q, r) = (m >> drop, m & ((1u64 << drop) - 1));
    let half = 1u64 << (drop - 1);
    let up = r > half || (r == half && (sticky || q & 1 == 1));
    let q = q + up as u64;
    // q * 2^(e + drop): every step exact
    let pow2 = |k: i64| f64::from_bits(((k + 1023) as u64) << 52);
    let mut x = q as f64;
    let mut sh = e + drop as i64;
    if sh > 1023 { x *= pow2(1000); sh -= 1000; }
    if sh < -1000 { x *= pow2(-1000); sh += 1000; }
    if sh > 1023 { return Some(f64::INFINITY); }
    Some(x * pow2(sh))
}

/// `strtol(s, NULL, 10)`: the value, held to the range of a C long of 64 bits.
pub fn atol(s: &[u8]) -> i64 {
    let mut i = 0;
    while i < s.len() && is_space(s[i]) { i += 1; }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') { neg = s[i] == b'-'; i += 1; }
    let mut v: i128 = 0;
    while i < s.len() && s[i].is_ascii_digit() {
        v = v * 10 + (s[i] - b'0') as i128;
        if v > 1 << 70 { v = 1 << 70; }
        i += 1;
    }
    if neg { v = -v; }
    v.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

/// `atoi`: `(int) strtol(s, NULL, 10)`.
pub fn atoi(s: &[u8]) -> i32 { atol(s) as i32 }

/// A token as a string (names are kept as text; a byte that is not UTF-8 is replaced).
pub fn text(t: &[u8]) -> String { String::from_utf8_lossy(t).into_owned() }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn numbers() {
        assert_eq!(atof(b"1.5abc"), 1.5);
        assert_eq!(atof(b"abc"), 0.0);
        assert_eq!(atof(b"  -2e3x"), -2000.0);
        assert_eq!(atof(b".5"), 0.5);
        assert_eq!(atof(b"5."), 5.0);
        assert_eq!(atof(b"1e"), 1.0);
        assert_eq!(atof(b"1e+"), 1.0);
        assert_eq!(atof(b"."), 0.0);
        assert_eq!(atof(b"0x1p-1"), 0.5);
        assert_eq!(atof(b"0x1.8p1"), 3.0);
        assert_eq!(atof(b"0x"), 0.0);
        assert_eq!(atof(b"0x.8"), 0.5);
        assert_eq!(atof(b"0x1.fffffffffffff8p0"), 2.0);
        assert_eq!(atof(b"0x1p-1074"), 5e-324);
        assert!(atof(b"NAN").is_nan());
        assert_eq!(atof(b"-inf"), f64::NEG_INFINITY);
        assert_eq!(atof(b"1e999"), f64::INFINITY);
        assert_eq!(atof(b"0.1"), 0.1);
        assert_eq!(atoi(b" 42x"), 42);
        assert_eq!(atoi(b"-7"), -7);
        assert_eq!(atoi(b"x"), 0);
        assert_eq!(atol(b"99999999999999999999"), i64::MAX);
        assert_eq!(atoi(b"4294967297"), 1);
    }
    #[test]
    fn tokens() {
        let mut t = Tok::new(b"a, b\t\tc");
        assert_eq!(t.next(SCT), Some(&b"a"[..]));
        assert_eq!(t.next(SCT), Some(&b"b"[..]));
        assert_eq!(t.next(SCT), Some(&b"c"[..]));
        assert_eq!(t.next(SCT), None);
        let mut t = Tok::new(b"a,b c");
        assert_eq!(t.next(ST), Some(&b"a,b"[..]));
        assert_eq!(t.next(SCT), Some(&b"c"[..]));
    }
}
