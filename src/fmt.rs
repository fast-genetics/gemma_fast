// SPDX-License-Identifier: GPL-3.0-or-later
//! Doubles as a C++ output stream writes them, which is as C's `printf` does: `%e`, `%f` and
//! `%g`. The digits are those of the exact decimal value rounded to nearest, ties to even
//! (glibc's rule, and Rust's).

fn special(x: f64) -> Option<String> {
    if x.is_nan() { Some(if x.is_sign_negative() { "-nan".into() } else { "nan".into() }) }
    else if x.is_infinite() { Some(if x < 0.0 { "-inf".into() } else { "inf".into() }) }
    else { None }
}

/// `printf("%.<prec>e", x)`: what `out << scientific << setprecision(prec) << x` writes.
pub fn sci(x: f64, prec: usize) -> String {
    if let Some(s) = special(x) { return s; }
    let s = format!("{:.*e}", prec, x);
    let (m, e) = s.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
}

/// `printf("%.<prec>f", x)`: what `out << fixed << setprecision(prec) << x` writes.
pub fn fixed(x: f64, prec: usize) -> String {
    if let Some(s) = special(x) { return s; }
    format!("{:.*}", prec, x)
}

/// `printf("%.<prec>g", x)`: what a stream writes by default (`prec` 6 unless
/// `setprecision` was called). A precision of 0 counts as 1.
pub fn general(x: f64, prec: usize) -> String {
    if let Some(s) = special(x) { return s; }
    let p = prec.max(1);
    if x == 0.0 { return if x.is_sign_negative() { "-0".into() } else { "0".into() }; }
    let e_form = format!("{:.*e}", p - 1, x);
    let (m, e) = e_form.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    let strip = |s: &str| -> String {
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s.to_string() }
    };
    if e < -4 || e >= p as i32 {
        format!("{}e{}{:02}", strip(m), if e < 0 { '-' } else { '+' }, e.abs())
    } else {
        strip(&format!("{:.*}", (p as i32 - 1 - e) as usize, x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn as_printf() {
        assert_eq!(sci(-0.171186, 6), "-1.711860e-01");
        assert_eq!(sci(0.0, 6), "0.000000e+00");
        assert_eq!(sci(1.5e300, 6), "1.500000e+300");
        assert_eq!(sci(9.9999995e-5, 6), "9.999999e-05");
        assert_eq!(fixed(0.0905, 3), "0.090");   // 0.0905 is just below the tie as a double
        assert_eq!(fixed(0.5, 0), "0");
        assert_eq!(general(0.480966123, 6), "0.480966");
        assert_eq!(general(-244.4091, 6), "-244.409");
        assert_eq!(general(2.9279000001, 6), "2.9279");
        assert_eq!(general(1e-5, 6), "1e-05");
        assert_eq!(general(123456789.0, 6), "1.23457e+08");
        assert_eq!(general(100000.0, 6), "100000");
        assert_eq!(general(1000000.0, 6), "1e+06");
        assert_eq!(general(0.0001, 6), "0.0001");
        assert_eq!(general(f64::NAN, 6), "nan");
        assert_eq!(general(-f64::INFINITY, 6), "-inf");
        assert_eq!(general(4.16285, 6), "4.16285");
    }
}
