//! Minimal native inventory harness, without inference dependencies.
use usage_rs::Cli;

// `info` reads the instruction sets through `mdma::backend::cpu::isa`, a
// std-only module this harness builds and re-exports at that path.
extern crate self as mdma;

#[allow(dead_code, unused_imports, unused_macros)] // Only `isa()` serves `info`.
#[path = "../../src/backend/cpu/isa.rs"]
mod isa;

mod backend {
    pub mod cpu {
        pub use crate::isa::isa;
    }
}

#[path = "../../src/bin/mdma/info.rs"]
mod info;

#[derive(Debug, Cli)]
#[usage(bin = "mdma", version = env!("CARGO_PKG_VERSION"))]
struct Args {
    #[usage(subcommand)]
    command: Command,
}

#[derive(Debug, usage_rs::Subcommands)]
enum Command {
    Info(info::Args),
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    match Args::parse().command {
        Command::Info(args) => info::run(&args),
    }
}
