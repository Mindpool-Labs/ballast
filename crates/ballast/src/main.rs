// SPDX-License-Identifier: Apache-2.0

//! Ballast CLI entrypoint.

use ballast_core::{AssuranceTier, BackendKind};
use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "ballast",
    version,
    about = "Hardware-agnostic Rust confidential inference plane for vLLM, SGLang, MLX, and llama.cpp"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Print supported backends and honest assurance tiers.
    Info,
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Info => {
            let backends = [
                BackendKind::Vllm,
                BackendKind::Sglang,
                BackendKind::Mlx,
                BackendKind::LlamaCpp,
            ];
            let tiers = [
                AssuranceTier::SovereignLocal,
                AssuranceTier::ConfidentialCpu,
                AssuranceTier::ConfidentialGpu,
            ];
            println!(
                "ballast {} | backends: {backends:?} | assurance tiers: {tiers:?}",
                env!("CARGO_PKG_VERSION")
            );
        }
    }
}
