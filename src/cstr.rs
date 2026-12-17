// SPDX-License-Identifier: GPL-3.0-or-later
//! The C library's text functions under the names the readers use. The functions are those
//! of `text.rs` (`strtok`, `atof`, `atoi`, `atol` of glibc in the "C" locale): one
//! implementation for the whole program.
pub use crate::text::{atof, atoi, atol, Strtok as Tok};

/// The delimiters of most readers.
pub const SCT: &[u8] = crate::text::DELIM_SCT;
/// The delimiters of the .bim and .fam readers.
pub const ST: &[u8] = crate::text::DELIM_ST;

/// A token used for matching or writing names. Replacing invalid bytes would turn
/// distinct marker or sample IDs into the same key.
pub fn text_in(t: &[u8], path: &str) -> String {
    std::str::from_utf8(t).unwrap_or_else(|_| {
        crate::debug::not_ported(&format!("{path}: invalid UTF-8 in an identifier or allele. Convert the input names to UTF-8 before running"))
    }).to_owned()
}

pub fn text(t: &[u8]) -> String { text_in(t, "BIMBAM input") }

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
