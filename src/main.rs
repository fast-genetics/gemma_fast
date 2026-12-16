// SPDX-License-Identifier: GPL-3.0-or-later
//! `main` of GEMMA 0.98.5 (main.cpp), and before it the one command that is not GEMMA's:
//! `gemma_fast selftest` and `gemma_fast changes` (each word alone; GEMMA itself answers them
//! with "error! unrecognized option: ..."), and `gemma_fast batch ...` (src/batch.rs).
fn main() {
    let argv: Vec<String> = std::env::args_os().map(|a| a.to_string_lossy().into_owned()).collect();
    if argv.len() == 2 && argv[1] == "selftest" {
        let exe = std::env::current_exe().unwrap_or_else(|_| std::path::PathBuf::from(&argv[0]));
        match gemma_fast::selftest::run(&exe) {
            Ok(line) => { gemma_fast::out::own(&format!("{line}\n")); std::process::exit(0); }
            Err(lines) => { gemma_fast::out::own(&format!("{lines}\n")); std::process::exit(1); }
        }
    }
    // not GEMMA's: the list of the changes of the default mode (src/changes.rs)
    if argv.len() == 2 && argv[1] == "changes" {
        gemma_fast::changes::print_list();
        std::process::exit(0);
    }
    if let Err(n) = gemma_fast::changes::off_setting() {
        gemma_fast::out::err_line(&format!("gemma_fast: GEMMA_FAST_OFF names '{n}', which is not a change of the default mode (gemma_fast changes lists them)"));
        std::process::exit(2);
    }
    // not GEMMA's: the switches of the fast path are environment variables (src/par.rs)
    if let Err(v) = gemma_fast::par::threads_setting() {
        gemma_fast::out::err_line(&format!("gemma_fast: GEMMA_FAST_THREADS must be a whole number of at least 1, and is '{v}'"));
        std::process::exit(2);
    }
    // not GEMMA's: `gemma_fast batch ...`, many phenotype columns in one run (src/batch.rs)
    if argv.len() >= 2 && argv[1] == "batch" {
        let status = gemma_fast::batch::main(&argv);
        std::process::exit(status);
    }
    let status = gemma_fast::gemma::run(&argv);
    // not GEMMA's: what the corrections of the default mode did in this run (also in its log)
    gemma_fast::changes::notes_to_stderr();
    gemma_fast::out::flush();
    std::process::exit(status);
}
