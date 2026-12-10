// SPDX-License-Identifier: GPL-3.0-or-later
//! `main` of GEMMA 0.98.5 (main.cpp).
fn main() {
    let argv: Vec<String> = std::env::args_os().map(|a| a.to_string_lossy().into_owned()).collect();
    let status = gemma_fast::gemma::run(&argv);
    gemma_fast::out::flush();
    std::process::exit(status);
}
