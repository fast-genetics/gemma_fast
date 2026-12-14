// SPDX-License-Identifier: GPL-3.0-or-later
//! `main` of GEMMA 0.98.5 (main.cpp), and before it the one command that is not GEMMA's:
//! `gemma_fast selftest` (that word alone; GEMMA itself answers it with
//! "error! unrecognized option: selftest"), and `gemma_fast batch ...` (src/batch.rs).
fn main() {
    let argv: Vec<String> = std::env::args_os().map(|a| a.to_string_lossy().into_owned()).collect();
    if argv.len() == 2 && argv[1] == "selftest" {
        let exe = std::env::current_exe().unwrap_or_else(|_| std::path::PathBuf::from(&argv[0]));
        match gemma_fast::selftest::run(&exe) {
            Ok(line) => { println!("{line}"); std::process::exit(0); }
            Err(lines) => { println!("{lines}"); std::process::exit(1); }
        }
    }
    // not GEMMA's: the switches of the fast path are environment variables (src/par.rs)
    if let Err(v) = gemma_fast::par::threads_setting() {
        eprintln!("gemma_fast: GEMMA_FAST_THREADS must be a whole number of at least 1, and is '{v}'");
        std::process::exit(2);
    }
    // not GEMMA's: `gemma_fast batch ...`, many phenotype columns in one run (src/batch.rs)
    if argv.len() >= 2 && argv[1] == "batch" {
        let status = gemma_fast::batch::main(&argv);
        std::process::exit(status);
    }
    let status = gemma_fast::gemma::run(&argv);
    gemma_fast::out::flush();
    std::process::exit(status);
}
