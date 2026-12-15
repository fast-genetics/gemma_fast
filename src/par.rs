// SPDX-License-Identifier: GPL-3.0-or-later
//! What is not GEMMA's: the switches of the speed-ups, the threads, and the rule by which a
//! SNP computed out of turn is known to be the SNP the original computes in its turn.
//!
//! * `GEMMA_FAST_PLAIN=1`: the plain path. The tests of the SNPs run one after the other on
//!   the calling thread, operation for operation as in the original, with no shortcut.
//! * `GEMMA_FAST_THREADS=N`: the number of threads of the fast path (default: all cores).
//!   With 1 the fast path runs on the calling thread.
//!
//! * `GEMMA_FAST_TEST_BAIL=N`: for the tests, see [`speculate`].
//!
//! The switches are environment variables because the command line is GEMMA's, and every
//! word of it is parsed as GEMMA parses it. Nothing that is written depends on them.
//!
//! **Speculation.** On the fast path the tests of the SNPs of a batch are computed by
//! several threads, each inside [`speculate`]. A SNP's test is a function of its genotypes
//! and of the null model, except for what the original carries from one SNP to the next
//! (the state of GSL's error handler, values a failed fit leaves in place, work arrays of
//! the multivariate model that a step can read before it writes them) and for what it does
//! besides computing (a warning on standard error, the end of the program). Every such
//! place calls [`check`], which ends the speculative computation of that SNP: its result is
//! dropped, and the calling thread, which goes through the SNPs in their order, computes it
//! again on the plain path with the state the original has at that SNP. A result that
//! speculation returns has met none of these places, so it is the plain path's.
use std::any::Any;
use std::cell::Cell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Once, OnceLock};

/// Whether `GEMMA_FAST_PLAIN` asks for the plain path (set, and neither empty nor `0`).
pub fn plain() -> bool {
    static PLAIN: OnceLock<bool> = OnceLock::new();
    *PLAIN.get_or_init(|| matches!(std::env::var("GEMMA_FAST_PLAIN"), Ok(v) if !v.is_empty() && v != "0"))
}

/// What `GEMMA_FAST_THREADS` holds: `Ok(None)` when it is not set or empty, the number, or
/// the text that is not a whole number of at least 1.
pub fn threads_setting() -> Result<Option<usize>, String> {
    match std::env::var("GEMMA_FAST_THREADS") {
        Err(_) => Ok(None),
        Ok(v) if v.is_empty() => Ok(None),
        Ok(v) => match v.trim().parse::<usize>() { Ok(n) if n >= 1 => Ok(Some(n)), _ => Err(v) },
    }
}

/// The number of threads of the fast path: `GEMMA_FAST_THREADS`, else all cores. (A value
/// that is not a number is refused at the start of the program, see `main`.)
pub fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| match threads_setting() {
        Ok(Some(n)) => n,
        _ => std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
    })
}

thread_local! { static SPECULATING: Cell<bool> = const { Cell::new(false) }; }
thread_local! { static TRIAL: Cell<bool> = const { Cell::new(false) }; }

/// What [`check`] unwinds with.
struct Bail;

/// Called where a computation reads or changes state that the original carries between
/// SNPs, writes to standard output or standard error, or ends the program. Inside
/// [`speculate`] it ends the speculative computation; elsewhere it does nothing.
#[inline]
pub fn check() {
    if SPECULATING.with(|s| s.get()) { resume_unwind(Box::new(Bail)); }
}

/// Ends the speculative computation at hand, whose result its caller does not want (a test
/// that is ill-posed, in the default mode: `improved::lmm1`). Only inside [`speculate`] or
/// [`trial`].
pub fn bail() -> ! {
    assert!(SPECULATING.with(|s| s.get()), "par::bail outside a speculative computation");
    resume_unwind(Box::new(Bail))
}

/// Whether this thread is inside [`speculate`].
#[inline]
pub fn speculating() -> bool { SPECULATING.with(|s| s.get()) }

/// A panic inside a speculative computation says nothing: the SNP is computed again on the
/// plain path, where the same panic, if it is one of the program, is reported.
fn quiet_hook() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let before = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| { if !speculating() || TRIAL.with(|t| t.get()) { before(info); } }));
    });
}

/// `GEMMA_FAST_TEST_BAIL=N` (for the tests; 0 or unset: off): every Nth speculative
/// computation is dropped unseen, as if it had met a place that calls [`check`], so that the
/// way back to the plain path is run on data that never takes it by itself.
pub(crate) fn test_bail() -> bool {
    static EVERY: OnceLock<usize> = OnceLock::new();
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let every = *EVERY.get_or_init(|| std::env::var("GEMMA_FAST_TEST_BAIL").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    every > 0 && COUNT.fetch_add(1, Ordering::Relaxed) % every == every - 1
}

/// `f()`, or `None` when it met a place that calls [`check`] (or panicked).
pub fn speculate<R>(f: impl FnOnce() -> R) -> Option<R> {
    if test_bail() { return None; }
    quiet_hook();
    SPECULATING.with(|s| s.set(true));
    let r: Result<R, Box<dyn Any + Send>> = catch_unwind(AssertUnwindSafe(f));
    SPECULATING.with(|s| s.set(false));
    r.ok()
}

/// [`speculate`] without the switch of the tests, for a computation whose result is taken
/// only if it met no place that calls [`check`] or [`bail`], on any path and in its turn
/// too (the tests of a SNP in the default mode, `improved::lmm1`). `None` when it met one. A
/// panic that is not one of these two is an error of the program, and goes on.
pub fn trial<R>(f: impl FnOnce() -> R) -> Option<R> {
    quiet_hook();
    let before = (SPECULATING.with(|s| s.replace(true)), TRIAL.with(|t| t.replace(true)));
    let r: Result<R, Box<dyn Any + Send>> = catch_unwind(AssertUnwindSafe(f));
    SPECULATING.with(|s| s.set(before.0));
    TRIAL.with(|t| t.set(before.1));
    match r {
        Ok(v) => Some(v),
        Err(e) if e.is::<Bail>() => None,
        Err(e) => resume_unwind(e),
    }
}

/// `f(state, i)` for every `i` below `n`, on [`threads`] threads, each with a state of its
/// own from `init`; the results in the order of `i`. Which thread computes which `i` is not
/// fixed, so `f` must not depend on it.
pub fn map<S, R: Send>(n: usize, init: impl Fn() -> S + Sync, f: impl Fn(&mut S, usize) -> R + Sync) -> Vec<R> {
    let threads = threads().min(n.max(1));
    if threads <= 1 {
        let mut s = init();
        return (0..n).map(|i| f(&mut s, i)).collect();
    }
    let chunk = (n / (threads * 16)).clamp(1, 64);
    let next = AtomicUsize::new(0);
    let mut parts: Vec<Vec<(usize, Vec<R>)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads).map(|_| scope.spawn(|| {
            let mut s = init();
            let mut mine: Vec<(usize, Vec<R>)> = Vec::new();
            loop {
                let start = next.fetch_add(chunk, Ordering::Relaxed);
                if start >= n { break; }
                let end = (start + chunk).min(n);
                mine.push((start, (start..end).map(|i| f(&mut s, i)).collect()));
            }
            mine
        })).collect();
        handles.into_iter().map(|h| match h.join() { Ok(v) => v, Err(e) => resume_unwind(e) }).collect()
    });
    let mut all: Vec<(usize, Vec<R>)> = parts.drain(..).flatten().collect();
    all.sort_by_key(|p| p.0);
    let mut out = Vec::with_capacity(n);
    for (_, v) in all { out.extend(v); }
    out
}

/// `gsl_blas_dgemm` (`fast_gsl::v26::blas::dgemm`: `C = alpha op(A) op(B) + beta C`, row-major,
/// `C` of `m` rows and `n` columns) for the three large products of the program: the columns
/// of `C` in blocks, one call of the same routine per block, the blocks on several threads.
/// On the plain path, with one thread, or for fewer than eight columns: one call.
///
/// Why the blocks give the bits of the one call. In OpenBLAS's `dgemm` on one thread (as
/// `fast_openblas` follows it) an element of the product is a sum over the inner dimension
/// that depends on its row of `op(A)`, its column of `op(B)` and the chunks of the inner
/// dimension, and on nothing else, with one exception: in the last row of an odd number of
/// rows, the columns before `n - n % 4` are summed in four accumulators. Every block here
/// starts at a multiple of four and has a multiple of four columns, and the last `n % 4`
/// columns are a block of their own, so each column is on the same side of that line in its
/// block as in the whole. `tests/par.rs` compares the two on random matrices of many shapes,
/// every bit.
#[allow(clippy::too_many_arguments)]
pub fn dgemm(transa: u8, transb: u8, m: usize, n: usize, k: usize, alpha: f64, a: &[f64], tda_a: usize, b: &[f64], tda_b: usize, beta: f64, c: &mut [f64], tda_c: usize) {
    let t = if plain() { 1 } else { threads() };
    dgemm_blocks(t, transa, transb, m, n, k, alpha, a, tda_a, b, tda_b, beta, c, tda_c)
}

/// [`dgemm`] with the number of threads given (1: the one call).
#[allow(clippy::too_many_arguments)]
pub fn dgemm_blocks(threads: usize, transa: u8, transb: u8, m: usize, n: usize, k: usize, alpha: f64, a: &[f64], tda_a: usize, b: &[f64], tda_b: usize, beta: f64, c: &mut [f64], tda_c: usize) {
    use fast_gsl::v26::blas;
    let n4 = n & !3;
    if threads <= 1 || n4 < 8 || m == 0 || k == 0 {
        return blas::dgemm(transa, transb, m, n, k, alpha, a, tda_a, b, tda_b, beta, c, tda_c);
    }
    // the blocks: (first column, columns)
    let width = (n4.div_ceil(threads).div_ceil(4) * 4).clamp(4, 256);
    let mut blocks: Vec<(usize, usize)> = (0..n4).step_by(width).map(|q| (q, width.min(n4 - q))).collect();
    if n > n4 { blocks.push((n4, n - n4)); }
    // a block's columns of op(B): columns of B, or rows of B when it is transposed
    let b_from = |q: usize| if transb == b'N' { &b[q..] } else { &b[q * tda_b..] };
    for wave in blocks.chunks(threads) {
        let c_now: &[f64] = c;
        let done: Vec<Vec<f64>> = std::thread::scope(|scope| {
            let handles: Vec<_> = wave.iter().map(|&(q, w)| scope.spawn(move || {
                let mut part = vec![0.0f64; m * w];
                if beta != 0.0 { for r in 0..m { part[r * w..(r + 1) * w].copy_from_slice(&c_now[r * tda_c + q..r * tda_c + q + w]); } }
                blas::dgemm(transa, transb, m, w, k, alpha, a, tda_a, b_from(q), tda_b, beta, &mut part, w);
                part
            })).collect();
            handles.into_iter().map(|h| match h.join() { Ok(v) => v, Err(e) => resume_unwind(e) }).collect()
        });
        for (&(q, w), part) in wave.iter().zip(done.iter()) {
            for r in 0..m { c[r * tda_c + q..r * tda_c + q + w].copy_from_slice(&part[r * w..(r + 1) * w]); }
        }
    }
}
