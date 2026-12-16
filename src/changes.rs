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
//! A change is a speed-up (another route to GEMMA's answer) or a correction of an error of
//! GEMMA ([`CORRECTIONS`]). A correction that changed what a run writes says so: it calls
//! [`note`], and the run ends with a line per correction in its log and on standard error
//! ([`note_lines`]). Errors of GEMMA that are not in the list are reproduced in both modes.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// The changes of the default mode: name, and what it does.
pub const CHANGES: &[(&str, &str)] = &[
    ("lmm_sums", "speed-up. Tests of one trait (-lmm 1 to 4): the sums over people that the search for lambda and the tests need are formed in one pass per lambda, over columns stored person after person, in four lanes with fused multiply-adds; GEMMA forms each with a separate dot product over a column of a table stored by rows. A SNP whose test is ill-posed, so that its outcome (a stop, a warning, nan, the step at which the search for lambda ends) hangs on the last bits of the sums, is computed with GEMMA's sums"),
    ("lmm_logdet", "speed-up. Tests of one trait: the log-determinant of H in the likelihood is the logarithm of a product (kept in range by its exponent) instead of a sum of n logarithms; only with lmm_sums"),
    ("failed_fit", "correction. Tests of one trait on a PLINK fileset: when the search for lambda of a SNP ends with a likelihood that is not a number, GEMMA leaves the results of the SNP before in place and writes them for this SNP (beta and se with -lmm 1, p_wald with -lmm 4). Here a column the SNP did not compute is nan"),
    ("sqrt_negative", "correction. GEMMA's safe_sqrt has a bracket in the wrong place, fabs(d < 0.001), and returns the root of the absolute value of every negative number. Here a number within 0.001 of zero has the root of its absolute value, as the function was meant, and one at or below -0.001 gives nan"),
    ("gsl_handler", "correction. Tests of one trait: when Brent's search for lambda runs out of steps, GEMMA leaves the loop without putting its handler of GSL's errors back, and GSL's errors are ignored for the rest of the run. Here the handler is put back, so a later error of GSL stops the run as it does before"),
    ("bed_truncated", "correction. A .bed file that does not start with the three bytes of a SNP-major PLINK file, or whose size is not 3 + SNPs x ceil(people / 4), is read by GEMMA as far as it goes, the rest as genotypes of its own making, without a word. Here the run stops before any analysis, with the size expected and the size found (status 2)"),
    ("last_line", "correction. A BIMBAM genotype file whose last line has no line end: GEMMA's first pass does not count that SNP, so it is in no analysis. Here it is read"),
    ("na_cr", "correction. Files with Windows line ends: where GEMMA reads lines with getline, the carriage return stays in the last field, so NA there is not taken as missing and a name there is another name. Here a carriage return at the end of a line is not part of the last field, in every reader"),
    ("lmm_multiple_20000", "correction. Tests of one trait on a BIMBAM file: when the number of SNPs analysed is a multiple of 20,000 (or 0), GEMMA stops in its last, empty block and writes no results. Here the empty block is skipped and the results are written"),
    ("output_truncated", "correction. An output file that cannot be written whole (a full disk, a quota): GEMMA tests an output file only when it opens it, so the file is cut short where the first write failed, nothing says so and the run ends with status 0. Here the part that was written is removed and the run stops with the name of the file (status 2); in a batch the job is an error"),
];

/// The changes that correct an error of GEMMA; the others are speed-ups.
pub const CORRECTIONS: &[&str] = &["failed_fit", "sqrt_negative", "gsl_handler", "bed_truncated", "last_line", "na_cr", "lmm_multiple_20000", "output_truncated"];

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
    Some(format!("## gemma_fast mode  = default, GEMMA's method by faster routes and with corrections (changes on: {}; -exact or GEMMA_FAST_EXACT=1 gives GEMMA's numbers)",
                 if on.is_empty() { "none".to_string() } else { on.join(", ") }))
}

/// The digits after the point of the numbers of `.assoc.txt`: GEMMA's 6, or (for the
/// validation of the default mode against the exact one, not for use) `GEMMA_FAST_TEST_DIGITS`,
/// so that differences below GEMMA's printed digits can be measured. 16 shows every bit.
pub fn assoc_digits() -> usize {
    static D: OnceLock<usize> = OnceLock::new();
    *D.get_or_init(|| std::env::var("GEMMA_FAST_TEST_DIGITS").ok().and_then(|v| v.parse().ok()).filter(|&d| (1..=30).contains(&d)).unwrap_or(6))
}

/// What the corrections did in the run at hand: how often each acted (for `bed_truncated`
/// and `output_truncated` nothing, they stop the run; for `lmm_multiple_20000` the number of SNPs).
pub type Notes = Vec<(&'static str, u64)>;

static NOTES: Mutex<Notes> = Mutex::new(Vec::new());

/// The correction `name` changed a result of this run, `n` times. It is state of the run, so
/// a computation out of turn ends here ([`crate::par::check`]) and is made again in its turn.
pub fn note(name: &'static str, n: u64) {
    crate::par::check();
    debug_assert!(CORRECTIONS.contains(&name), "{name} is not a correction");
    let mut notes = NOTES.lock().unwrap();
    match notes.iter_mut().find(|x| x.0 == name) {
        Some(x) => x.1 += n,
        None => notes.push((name, n)),
    }
}

/// Adds `more` to the notes of the run at hand.
pub fn note_all(more: &Notes) { for &(name, n) in more { note(name, n); } }

/// Adds `more` to `notes` (for a caller that keeps the notes of several runs).
pub fn merge(notes: &mut Notes, more: &Notes) {
    for &(name, n) in more {
        match notes.iter_mut().find(|x| x.0 == name) {
            Some(x) => x.1 += n,
            None => notes.push((name, n)),
        }
    }
}

/// The notes of the run at hand, which then has none.
pub fn notes_take() -> Notes { std::mem::take(&mut *NOTES.lock().unwrap()) }

/// Puts `notes` in the place of the notes of the run at hand, which are returned (for a
/// caller that holds several runs in one process, `gemma_fast batch`).
pub fn notes_swap(notes: Notes) -> Notes { std::mem::replace(&mut *NOTES.lock().unwrap(), notes) }

/// What a run says about the corrections that acted, in the order of [`CHANGES`]: the name
/// and the sentence. The log has them as `## gemma_fast <name> = <sentence>`, standard error
/// as `gemma_fast: <name>: <sentence>`.
pub fn note_lines() -> Vec<(&'static str, String)> {
    let notes = NOTES.lock().unwrap().clone();
    let mut lines = Vec::new();
    for (name, _) in CHANGES {
        let Some(&(name, n)) = notes.iter().find(|x| x.0 == *name) else { continue };
        let text = match name {
            "failed_fit" => format!("{n} SNP{} with a search for lambda that failed: what such a SNP did not compute is nan (beta and se with -lmm 1, p_wald with -lmm 4), where GEMMA writes the values of the SNP before", if n == 1 { "" } else { "s" }),
            "sqrt_negative" => format!("{n} square root{} of a number at or below -0.001 {} nan, where GEMMA takes the root of the absolute value", if n == 1 { "" } else { "s" }, if n == 1 { "is" } else { "are" }),
            "gsl_handler" => "an error of GSL stopped the run. Brent's search for lambda had run out of steps before; GEMMA ignores GSL's errors from there on and goes on".to_string(),
            "last_line" => "the last line of the genotype file has no line end: its SNP was read, where GEMMA leaves it out".to_string(),
            "na_cr" => format!("{n} line{} of the input ended in a carriage return that GEMMA takes as part of the last field (an NA there is then not missing, a name another name): read without it", if n == 1 { "" } else { "s" }),
            "lmm_multiple_20000" if n == 0 => "no SNP was analysed: the empty block of the tests was skipped and the table has its header only, as with a PLINK fileset, where GEMMA stops there and writes no results".to_string(),
            "lmm_multiple_20000" => format!("{n} SNPs were analysed, a multiple of 20,000: the empty last block was skipped, where GEMMA stops there and writes no results"),
            _ => continue,
        };
        lines.push((name, text));
    }
    lines
}

/// The lines of [`note_lines`] on standard error (at the end of a run, or where it stops).
pub fn notes_to_stderr() {
    for (name, text) in note_lines() { crate::out::eline(&format!("gemma_fast: {name}: {text}")); }
}

/// Where a run stops: the line of the correction that is the reason (`gsl_handler`), if it is
/// one. `bed_truncated` and `output_truncated` write their own messages.
pub fn stop_notes_to_stderr() {
    for (name, text) in note_lines() { if name == "gsl_handler" { crate::out::eline(&format!("gemma_fast: {name}: {text}")); } }
}

/// `gemma_fast changes`: the list.
pub fn print_list() {
    let mut t = String::new();
    t.push_str("The changes of the default mode of gemma_fast, in two kinds. A speed-up reaches GEMMA's\n");
    t.push_str("answer by another route: the last digits can differ, no test, count or chosen value does.\n");
    t.push_str("A correction (marked so) puts right an error of GEMMA; a run in which one acted says so in\n");
    t.push_str("its log and on standard error. -exact (or GEMMA_FAST_EXACT=1) turns them all off;\n");
    t.push_str("GEMMA_FAST_OFF=name[,name] turns some off.\n");
    t.push('\n');
    for (name, what) in CHANGES {
        t.push_str(name);
        t.push('\n');
        // wrap the description at about 90 columns
        let mut line = String::from("   ");
        for w in what.split(' ') {
            if line.len() + w.len() > 92 { t.push_str(&line); t.push('\n'); line = String::from("   "); }
            line.push(' ');
            line.push_str(w);
        }
        t.push_str(&line);
        t.push('\n');
    }
    crate::out::own(&t);
}
