// SPDX-License-Identifier: GPL-3.0-or-later
//! An output file as GEMMA's `ofstream` writes one, and the correction `output_truncated`.
//!
//! GEMMA tests an output stream once, after it is opened (`error writing file: NAME` on
//! standard output, and the run goes on). It never tests it again: a write that fails (a
//! full disk, a quota) sets the stream's error state, every later write to it does nothing,
//! and the run ends with status 0 beside a file that holds what fitted. The exact mode does
//! the same: the bytes up to the first write that failed, no message. In the default mode
//! (`output_truncated`) the part that was written is removed and the run stops with a
//! message and status 2.
use std::io::Write;

/// An output file that is open. A write that fails is remembered, and nothing is written
/// after it, as with a C++ stream in its error state.
pub struct OutFile {
    name: String,
    w: Option<std::io::BufWriter<std::fs::File>>,
    err: Option<std::io::Error>,
}

/// `ofstream outfile(name, ofstream::out)`: `None` where the file cannot be opened (the
/// caller prints GEMMA's line for it).
pub fn create(name: &str) -> Option<OutFile> {
    let f = match std::fs::File::create(name) {
        Ok(f) => f,
        // A batch captures the job's stdout. GEMMA's line and status 0 would
        // disappear and the job table would report success without a file.
        Err(e) if crate::debug::trapping() => crate::batch::output_error(name, &e),
        Err(_) => return None,
    };
    Some(OutFile { name: name.to_string(), w: Some(std::io::BufWriter::with_capacity(1 << 16, f)), err: None })
}

impl OutFile {
    /// `outfile << ...`
    pub fn write(&mut self, b: &[u8]) {
        let Some(w) = self.w.as_mut() else { return };
        if let Err(e) = w.write_all(b) { self.fail(e); }
    }

    fn fail(&mut self, e: std::io::Error) {
        // what the buffer still holds is not written later, at the drop
        if let Some(w) = self.w.take() { let _ = w.into_parts(); }
        if self.err.is_none() { self.err = Some(e); }
    }

    /// Whether every write so far was taken.
    pub fn whole(&self) -> bool { self.err.is_none() }

    /// `outfile.close()`. Where a write failed: nothing more in the exact mode, as in GEMMA;
    /// in the default mode the end of the run ([`stop`]).
    pub fn close(mut self) {
        if let Some(mut w) = self.w.take() {
            if let Err(e) = w.flush() { let _ = w.into_parts(); self.err = Some(e); }
        }
        if let Some(e) = self.err.take() {
            if crate::changes::on("output_truncated") { stop(&self.name, &e, &self.name); }
        }
    }
}

/// For the writers that take any sink: every write is taken, as `ostream <<` returns.
impl Write for OutFile {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> { OutFile::write(self, b); Ok(b.len()) }
    fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
}

/// The correction `output_truncated`: the file `name` could not be written whole. The part
/// that was written (`written`, the file itself or the one it was to be renamed from) is
/// removed if it is a regular file, and the run ends with status 2.
pub fn stop(name: &str, e: &std::io::Error, written: &str) -> ! {
    if std::fs::metadata(written).map(|m| m.is_file()).unwrap_or(false) { let _ = std::fs::remove_file(written); }
    if crate::debug::trapping() { crate::batch::discard_outputs(name); }
    crate::debug::stop(&format!("output_truncated: {name} could not be written whole ({e}); the part that was written is removed. GEMMA goes on without a word, leaves the file cut short and ends with status 0 (-exact or GEMMA_FAST_OFF=output_truncated does the same)"));
}

/// A whole file at once: `false` where it cannot be opened.
pub fn write(name: &str, bytes: &[u8]) -> bool {
    let Some(mut f) = create(name) else { return false };
    f.write(bytes);
    f.close();
    true
}
