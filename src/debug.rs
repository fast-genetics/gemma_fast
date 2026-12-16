// SPDX-License-Identifier: GPL-3.0-or-later
//! debug.h and debug.cpp of GEMMA: the mode switches, and what the program does when a check
//! fails.
//!
//! `enforce`, `fail_msg` and GEMMA's handler of GSL errors print a line and then
//! `raise(SIGINT)`: the program dies there, and a shell reports the status 130. Here the
//! line is printed and the process ends with the status 130, and what standard output had
//! not flushed is dropped, as for a killed process.
use crate::out;
use crate::types::Mat;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

static QUIET: AtomicBool = AtomicBool::new(false);
static CHECK: AtomicBool = AtomicBool::new(false);
static FPE_CHECK: AtomicBool = AtomicBool::new(true);

/// `debug_set_quiet_mode`
pub fn set_quiet_mode(b: bool) { QUIET.store(b, Relaxed) }
/// `is_quiet_mode`
pub fn is_quiet_mode() -> bool { QUIET.load(Relaxed) }
/// `debug_set_no_check_mode(true)`: `debug_check = false`, which it is from the start.
pub fn set_no_check_mode(b: bool) { CHECK.store(!b, Relaxed) }
/// `is_check_mode`: false unless `-check` was given, which this port refuses.
pub fn is_check_mode() -> bool { CHECK.load(Relaxed) }
/// `debug_set_no_fpe_check_mode`: read only in check mode.
pub fn set_no_fpe_check_mode(b: bool) { FPE_CHECK.store(!b, Relaxed) }
/// `is_debug_mode`: `-debug` is refused, so never.
pub fn is_debug_mode() -> bool { false }
/// `is_strict_mode`: `-strict` is refused, so never.
pub fn is_strict_mode() -> bool { false }
/// `is_legacy_mode`: `-legacy` is refused, so never.
pub fn is_legacy_mode() -> bool { false }

/// Not GEMMA's: how a run ends where the process would end. In `gemma_fast batch` a job that
/// ends must not end the others, so there the places below unwind with a [`Stop`] (caught by
/// the batch) instead of ending the process; see [`set_trap`].
static TRAP: AtomicBool = AtomicBool::new(false);

/// The end of one run inside `gemma_fast batch`: the exit status the run alone has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stop { pub status: i32 }

/// `true`: the places that end the process unwind with a [`Stop`] instead (batch only).
pub fn set_trap(on: bool) { TRAP.store(on, Relaxed) }
/// Whether a stop unwinds with [`Stop`] (see [`set_trap`]).
pub fn trapping() -> bool { TRAP.load(Relaxed) }

fn end(status: i32) -> ! {
    if TRAP.load(Relaxed) { std::panic::resume_unwind(Box::new(Stop { status })); }
    // Even a run that stops can already have printed a corrected result or
    // tried to parse a line GEMMA would skip. There may be no log to explain it.
    crate::changes::notes_to_stderr();
    std::process::exit(status);
}

/// `std::raise(SIGINT)`: the end of the process with the status a shell gives for it, 130.
pub fn raise_sigint() -> ! {
    crate::par::check();
    out::discard();
    end(130);
}

/// Where the original reads through a null pointer after a check it did not stop at: the
/// status a shell gives for SIGSEGV, 139, and what standard output had not flushed is lost.
pub fn segfault() -> ! {
    crate::par::check();
    out::discard();
    end(139);
}

/// Where the original goes on into behaviour the language does not define (it reads or
/// writes outside an array after a failed check that did not stop it): no result to follow.
pub fn undefined(what: &str) -> ! {
    crate::par::check();
    out::flush();
    out::eline(&format!("gemma_fast: {what}: GEMMA goes on outside its arrays here, and has no defined result"));
    end(2);
}

/// Where the original reads memory it allocated and has not written: what it computes from
/// there depends on what the heap held, so there is no result to follow.
pub fn unwritten(what: &str) -> ! {
    crate::par::check();
    out::flush();
    out::eline(&format!("gemma_fast: {what}: GEMMA reads memory it has not written here, and has no defined result"));
    end(2);
}

/// What this port does not hold: a message and the status 2.
pub fn not_ported(what: &str) -> ! {
    crate::par::check();
    out::flush();
    out::eline(&format!("gemma_fast: {what}"));
    end(2);
}

/// A stop of this program's own, where the default mode does not go on as GEMMA does (the
/// correction named at the start of `what`): the message and the status 2.
pub fn stop(what: &str) -> ! {
    crate::par::check();
    out::flush();
    out::eline(&format!("gemma_fast: {what}"));
    end(2);
}

/// `__enforce_fail`: the line on standard output, then SIGINT.
pub fn enforce_fail(assertion: &str, file: &str, line: u32, function: &str) -> ! {
    enforce_fail_bytes(assertion.as_bytes(), file, line, function);
}

pub(crate) fn enforce_fail_bytes(assertion: &[u8], file: &str, line: u32, function: &str) -> ! {
    crate::par::check();
    out::put("ERROR: Enforce failed for ");
    out::put_bytes(assertion);
    out::put(&format!(" in {file} at line {line} in {function}"));
    out::endl();
    raise_sigint();
}

/// `enforce_msg(cond, msg)` and `enforce(expr)` (with the text of the expression as `msg`).
#[inline]
pub fn enforce_msg(cond: bool, msg: &str, file: &str, line: u32, function: &str) {
    if !cond { enforce_fail(msg, file, line, function); }
}

/// `fail_msg`
pub fn fail_msg(msg: &str) -> ! {
    crate::par::check();
    out::eline(&format!("**** FAILED: {msg}"));
    raise_sigint();
}

/// `fail_at_msg`
pub fn fail_at_msg(file: &str, line: u32, msg: &str) -> ! {
    crate::par::check();
    out::eline(&format!("**** FAILED: {msg} in {file} at line {line}"));
    raise_sigint();
}

/// `warning_msg` as the released binary has it (built with NDEBUG: no place is named).
pub fn warning_msg(msg: &str) { crate::par::check(); out::eline(&format!("**** WARNING: {msg}")); }

/// `info_msg`
pub fn info_msg(msg: &str) { crate::par::check(); if !is_quiet_mode() { out::eline(&format!("**** INFO: {msg}.")); } }

/// `gemma_gsl_error_handler`: GSL calls it where it reports an error.
pub fn gsl_error(reason: &str, file: &str, line: u32, gsl_errno: i32) -> ! {
    crate::par::check();
    out::eline(&format!("GSL ERROR: {reason} in {file} at line {line} errno {gsl_errno}"));
    raise_sigint();
}

/// GSL's text for a status (`gsl_strerror`), for the codes the ported routines return.
pub fn gsl_strerror(errno: i32) -> &'static str {
    match errno {
        0 => "success",
        -1 => "failure",
        -2 => "the iteration has not converged yet",
        1 => "input domain error",
        2 => "output range error",
        3 => "invalid pointer",
        4 => "invalid argument supplied by user",
        5 => "generic failure",
        6 => "factorization failed",
        7 => "sanity check failed - shouldn't happen",
        8 => "out of memory",
        9 => "problem with user-supplied function",
        10 => "iterative process is out of control",
        11 => "exceeded max number of iterations",
        12 => "tried to divide by zero",
        13 => "specified tolerance is invalid or theoretically unattainable",
        14 => "failed to reach the specified tolerance",
        15 => "underflow",
        16 => "overflow",
        17 => "loss of accuracy",
        18 => "roundoff error",
        19 => "matrix/vector sizes are not conformant",
        20 => "matrix not square",
        21 => "singularity or extremely bad function behavior detected",
        22 => "integral or series is divergent",
        23 => "the required feature is not supported by this hardware platform",
        24 => "the requested feature is not (yet) implemented",
        25 => "cache limit exceeded",
        26 => "table limit exceeded",
        27 => "iteration is not making progress towards solution",
        28 => "jacobian evaluations are not improving the solution",
        29 => "cannot reach the specified tolerance in F",
        30 => "cannot reach the specified tolerance in X",
        31 => "cannot reach the specified tolerance in gradient",
        32 => "end of file",
        _ => "unknown error code",
    }
}

/// The header the binary's GSL was compiled from: its range checks name it.
const GSL_INC: &str = "/gnu/store/8rvid272yb53bgascf5c468z0jhsyflj-profile/include/gsl";

/// `gsl_matrix_set` with GSL's range check, which the binary has: an index outside the
/// matrix is reported to the handler.
pub fn gsl_matrix_set(m: &mut Mat, i: usize, j: usize, x: f64) {
    if i >= m.size1 { gsl_error("first index out of range", &format!("{GSL_INC}/gsl_matrix_double.h"), 298, 4); }
    if j >= m.size2 { gsl_error("second index out of range", &format!("{GSL_INC}/gsl_matrix_double.h"), 302, 4); }
    m.set(i, j, x);
}

/// `gsl_matrix_get` with GSL's range check.
pub fn gsl_matrix_get(m: &Mat, i: usize, j: usize) -> f64 {
    if i >= m.size1 { gsl_error("first index out of range", &format!("{GSL_INC}/gsl_matrix_double.h"), 277, 4); }
    if j >= m.size2 { gsl_error("second index out of range", &format!("{GSL_INC}/gsl_matrix_double.h"), 281, 4); }
    m.get(i, j)
}

/// `gsl_vector_set` with GSL's range check.
pub fn gsl_vector_set(v: &mut [f64], i: usize, x: f64) {
    if i >= v.len() { gsl_error("index out of range", &format!("{GSL_INC}/gsl_vector_double.h"), 194, 4); }
    v[i] = x;
}

/// `gsl_vector_get` with GSL's range check.
pub fn gsl_vector_get(v: &[f64], i: usize) -> f64 {
    if i >= v.len() { gsl_error("index out of range", &format!("{GSL_INC}/gsl_vector_double.h"), 181, 4); }
    v[i]
}
