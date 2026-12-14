// SPDX-License-Identifier: GPL-3.0-or-later
//! The two modes, and the named changes of the default one.
//!
//! * **The default mode** (improved) reaches GEMMA's answer by other routes where that is
//!   faster: the same method, the same points of evaluation and the same tests, but sums
//!   formed in another order, so that the last digits can differ. Each route is a named
//!   change ([`CHANGES`]); `gemma_fast changes` lists them.
//! * **The exact mode** is GEMMA 0.98.5's bytes: every change off. It is asked for with the
//!   word `-exact` on the command line (not an option of GEMMA, which would answer it with
//!   "unrecognized option") or with the environment variable `GEMMA_FAST_EXACT=1` (set, and
//!   neither empty nor `0`), for scripts that build GEMMA's command lines.
//! * `GEMMA_FAST_OFF=name[,name]` turns single changes off, so that each can be tested alone.
//!
//! Nothing in this round corrects an error of GEMMA: every change is a logical speed-up,
//! and where GEMMA stops, warns, or carries a value from one SNP to the next, the default
//! mode does the same.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// The changes of the default mode: name, and what it does.
pub const CHANGES: &[(&str, &str)] = &[
    ("lmm_sums", "tests of one trait (-lmm 1 to 4): the sums over people that the search for lambda and the tests need are formed in one pass per lambda, over columns stored person after person, in four lanes with fused multiply-adds; GEMMA forms each with a separate dot product over a column of a table stored by rows"),
    ("lmm_logdet", "tests of one trait: the log-determinant of H in the likelihood is the logarithm of a product (kept in range by its exponent) instead of a sum of n logarithms; only with lmm_sums"),
    ("kin_sym", "relationship matrix (-gk 1, -gk 2): only the blocks on and above the diagonal of X X' are computed, over the SNPs of the block that are there, and the rest is their mirror; GEMMA computes the whole product over all 20,000 columns of a block, the empty ones included. Each element is a sum of the same terms; where the last block holds fewer than 20,000 SNPs the matrix kernel groups them into other partial sums, and the last of the ten printed digits of a few elements can differ"),
];

static EXACT_ARG: AtomicBool = AtomicBool::new(false);

/// `-exact` was given on the command line.
pub fn set_exact_from_command_line() { EXACT_ARG.store(true, Ordering::Relaxed); }

fn env_exact() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| matches!(std::env::var("GEMMA_FAST_EXACT"), Ok(v) if !v.is_empty() && v != "0"))
}

/// Whether the exact mode runs: GEMMA's bytes.
pub fn exact() -> bool { env_exact() || EXACT_ARG.load(Ordering::Relaxed) }

/// The names in `GEMMA_FAST_OFF`, or the first one that is not a change.
pub fn off_setting() -> Result<Vec<String>, String> {
    let v = std::env::var("GEMMA_FAST_OFF").unwrap_or_default();
    let mut names = Vec::new();
    for n in v.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        if !CHANGES.iter().any(|c| c.0 == n) { return Err(n.to_string()); }
        names.push(n.to_string());
    }
    Ok(names)
}

/// Whether the change `name` is on: not the exact mode, and not named in `GEMMA_FAST_OFF`.
pub fn on(name: &str) -> bool {
    static OFF: OnceLock<Vec<String>> = OnceLock::new();
    debug_assert!(CHANGES.iter().any(|c| c.0 == name), "unknown change {name}");
    if exact() { return false; }
    !OFF.get_or_init(|| off_setting().unwrap_or_default()).iter().any(|n| n == name)
}

/// The line of the log of a run in the default mode (none in the exact mode).
pub fn log_line() -> Option<String> {
    if exact() { return None; }
    let on: Vec<&str> = CHANGES.iter().map(|c| c.0).filter(|n| on(n)).collect();
    Some(format!("## gemma_fast mode  = default, GEMMA's method by faster routes (changes on: {}; -exact or GEMMA_FAST_EXACT=1 gives GEMMA's numbers)",
                 if on.is_empty() { "none".to_string() } else { on.join(", ") }))
}

/// The digits after the point of the numbers of `.assoc.txt`: GEMMA's 6, or (for the
/// validation of the default mode against the exact one, not for use) `GEMMA_FAST_TEST_DIGITS`,
/// so that differences below GEMMA's printed digits can be measured. 16 shows every bit.
pub fn assoc_digits() -> usize {
    static D: OnceLock<usize> = OnceLock::new();
    *D.get_or_init(|| std::env::var("GEMMA_FAST_TEST_DIGITS").ok().and_then(|v| v.parse().ok()).filter(|&d| (1..=30).contains(&d)).unwrap_or(6))
}

/// `gemma_fast changes`: the list.
pub fn print_list() {
    println!("The changes of the default mode of gemma_fast. Each is a speed-up that reaches GEMMA's");
    println!("answer by another route: the last digits can differ, no test, count or chosen value does.");
    println!("-exact (or GEMMA_FAST_EXACT=1) turns them all off; GEMMA_FAST_OFF=name[,name] turns some off.");
    println!();
    for (name, what) in CHANGES {
        println!("{name}");
        // wrap the description at about 90 columns
        let mut line = String::from("   ");
        for w in what.split(' ') {
            if line.len() + w.len() > 92 { println!("{line}"); line = String::from("   "); }
            line.push(' ');
            line.push_str(w);
        }
        println!("{line}");
    }
}
