// SPDX-License-Identifier: GPL-3.0-or-later
//! `std::cout` as GEMMA uses it: one stream for the whole program, with its buffer and its
//! format state.
//!
//! The state matters: `ProgressBar` (gemma_io.cpp) writes its percentage with
//! `setprecision(0) << fixed` and never sets the stream back, so every double that any part
//! of the program sends to standard output after the first progress bar is written in fixed
//! notation without decimals (with two decimals after a bar that showed a ratio). Every
//! module writes through here so that this is one state.
//!
//! The buffer matters where the program dies: text sent without `endl` or `flush` is lost
//! when the process is killed ([`discard`]).
use crate::fmt;
use std::io::Write;
use std::sync::Mutex;

/// `ios_base::floatfield`
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FloatField { General, Fixed, Scientific }

struct Cout { buf: Vec<u8>, floatfield: FloatField, precision: usize, silenced: bool }

static COUT: Mutex<Cout> = Mutex::new(Cout { buf: Vec::new(), floatfield: FloatField::General, precision: 6, silenced: false });

/// `cout << text`
pub fn put(s: &str) {
    crate::par::check();
    let mut c = COUT.lock().unwrap();
    if c.silenced { return; }
    c.buf.extend_from_slice(s.as_bytes());
    if c.buf.len() > 1 << 16 { write_out(&mut c); }
}

fn write_out(c: &mut Cout) {
    let o = std::io::stdout();
    let mut o = o.lock();
    let _ = o.write_all(&c.buf);
    let _ = o.flush();
    c.buf.clear();
}

/// `cout << flush`
pub fn flush() { crate::par::check(); let mut c = COUT.lock().unwrap(); write_out(&mut c); }

/// `cout << endl`
pub fn endl() { put("\n"); flush(); }

/// `cout << text << endl`
pub fn line(s: &str) { put(s); endl(); }

/// `cout << x` for a double, in the stream's present format.
pub fn num(x: f64) { let s = fmt_f64(x); put(&s); }

/// What `cout << x` writes for a double in the stream's present format.
pub fn fmt_f64(x: f64) -> String {
    crate::par::check();
    let (ff, p) = { let c = COUT.lock().unwrap(); (c.floatfield, c.precision) };
    match ff {
        FloatField::General => fmt::general(x, p),
        FloatField::Fixed => fmt::fixed(x, p),
        FloatField::Scientific => fmt::sci(x, p),
    }
}

/// `cout << fixed`
pub fn set_fixed() { crate::par::check(); COUT.lock().unwrap().floatfield = FloatField::Fixed; }
/// `cout << scientific`
pub fn set_scientific() { crate::par::check(); COUT.lock().unwrap().floatfield = FloatField::Scientific; }
/// `cout << setprecision(p)`, `cout.precision(p)`
pub fn set_precision(p: usize) { crate::par::check(); COUT.lock().unwrap().precision = p; }
/// The stream's format: float field and precision.
pub fn format() -> (FloatField, usize) { let c = COUT.lock().unwrap(); (c.floatfield, c.precision) }

/// What the stream holds and has not written is dropped: the process is about to die as one
/// killed by a signal does.
pub fn discard() { crate::par::check(); COUT.lock().unwrap().buf.clear(); }

/// `-silence`: main.cpp gives `cout` a buffer that is never written.
pub fn silence() { crate::par::check(); let mut c = COUT.lock().unwrap(); write_out(&mut c); c.silenced = true; }
