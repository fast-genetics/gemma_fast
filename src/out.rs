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

/// Not GEMMA's: in `gemma_fast batch` what a job writes to standard output and standard error
/// is kept here instead (see [`capture`]).
struct Captured { on: bool, stdout: Vec<u8>, stderr: Vec<u8> }
static CAPTURED: Mutex<Captured> = Mutex::new(Captured { on: false, stdout: Vec::new(), stderr: Vec::new() });

/// `cout << text`
pub fn put(s: &str) { put_bytes(s.as_bytes()); }

/// A diagnostic may include bytes from a malformed input file.
pub(crate) fn put_bytes(bytes: &[u8]) {
    crate::par::check();
    let mut c = COUT.lock().unwrap();
    if c.silenced { return; }
    c.buf.extend_from_slice(bytes);
    if c.buf.len() > 1 << 16 { write_out(&mut c); }
}

fn write_out(c: &mut Cout) {
    {
        let mut k = CAPTURED.lock().unwrap();
        if k.on { k.stdout.extend_from_slice(&c.buf); c.buf.clear(); return; }
    }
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

/// A line on standard error (`cerr << text << endl`, `fprintf(stderr, ...)`): on the stream,
/// or kept while [`capture`] is on.
pub fn eline(s: &str) {
    crate::par::check();
    let mut k = CAPTURED.lock().unwrap();
    if k.on { k.stderr.extend_from_slice(s.as_bytes()); k.stderr.push(b'\n'); return; }
    drop(k);
    err_line(s);
}

/// Text on standard error without a line end (`cerr << text`), or kept while [`capture`] is on.
pub fn eput(s: &str) {
    crate::par::check();
    let mut k = CAPTURED.lock().unwrap();
    if k.on { k.stderr.extend_from_slice(s.as_bytes()); return; }
    drop(k);
    err_text(s);
}

/// A line on standard error, always on the stream. A write that fails is ignored, as `cerr`
/// ignores it (GEMMA runs on with a standard error it cannot write to): `eprintln!` would
/// end the program with a panic there.
pub fn err_line(s: &str) {
    let e = std::io::stderr();
    let mut e = e.lock();
    let _ = e.write_all(s.as_bytes());
    let _ = e.write_all(b"\n");
}

/// Text on standard error without a line end; a write that fails is ignored ([`err_line`]).
pub fn err_text(s: &str) {
    let _ = std::io::stderr().lock().write_all(s.as_bytes());
}

/// Not GEMMA's: the text of one of this program's own commands (`selftest`, `changes`, the
/// help of `batch`) on standard output, whole. If it cannot be written (a pipe whose reader
/// has gone, a full disk), the program says so on standard error and ends with status 2:
/// `println!` would end it with a panic, and a text that was not written must not end with
/// status 0.
pub fn own(text: &str) {
    let o = std::io::stdout();
    let mut o = o.lock();
    if let Err(e) = o.write_all(text.as_bytes()).and_then(|_| o.flush()) {
        drop(o);
        err_line(&format!("gemma_fast: cannot write to standard output: {e}"));
        std::process::exit(2);
    }
}

/// Not GEMMA's (for `gemma_fast batch`): from here on what is written to standard output and
/// standard error is kept, not shown, until [`capture_take`]; `false` ends that.
pub fn capture(on: bool) {
    let mut k = CAPTURED.lock().unwrap();
    k.on = on;
    k.stdout.clear();
    k.stderr.clear();
}

/// Whether [`capture`] is on.
pub fn capturing() -> bool { CAPTURED.lock().unwrap().on }

/// What was kept since the last call (standard output, standard error); the stream's own
/// buffer is written into it first.
pub fn capture_take() -> (Vec<u8>, Vec<u8>) {
    { let mut c = COUT.lock().unwrap(); write_out(&mut c); }
    let mut k = CAPTURED.lock().unwrap();
    (std::mem::take(&mut k.stdout), std::mem::take(&mut k.stderr))
}

/// Not GEMMA's (for `gemma_fast batch`): the stream as a fresh program has it, empty, in its
/// first format, not silenced.
pub fn reset() {
    let mut c = COUT.lock().unwrap();
    c.buf.clear();
    c.floatfield = FloatField::General;
    c.precision = 6;
    c.silenced = false;
}
