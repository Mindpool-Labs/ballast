// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

//! Ballast CLI entrypoint.

mod attest_client;
mod client_proxy;
mod commands;
mod config_file;
mod request_client;
#[cfg(unix)]
mod supervisor;

use clap::{Parser, Subcommand};
use commands::{
    run_attest, run_chat, run_client_proxy, run_export_evidence, run_hash_weights, run_info,
    run_keygen, run_request, run_seal_weights, run_serve, run_verify_evidence, run_verify_ledger,
    run_verify_receipt, run_verify_weights, AttestArgs, ChatArgs, CliError, ClientProxyArgs,
    ExportEvidenceArgs, HashWeightsArgs, KeygenArgs, RequestArgs, SealWeightsArgs, ServeArgs,
    VerifyEvidenceArgs, VerifyLedgerArgs, VerifyReceiptArgs, VerifyWeightsArgs,
};
use std::process::ExitCode;
use tracing_subscriber::EnvFilter;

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
    /// Print version, supported backends, and honest assurance tiers.
    Info,
    /// Generate an Ed25519 keypair and write PKCS#8 bytes (0o600 on Unix).
    Keygen(KeygenArgs),
    /// Measure local model weights and optionally verify against a pinned SHA-256 digest.
    VerifyWeights(VerifyWeightsArgs),
    /// Generate a deterministic per-file SHA-256 weight manifest (`ballast.weight-manifest.v1`).
    HashWeights(HashWeightsArgs),
    /// Seal local model weights into an authenticated AES-256-GCM archive (`BLSTW01`).
    SealWeights(SealWeightsArgs),
    /// Verify a signed OAGS inference receipt strictly against --pubkey.
    VerifyReceipt(VerifyReceiptArgs),
    /// Verify a full durable JSONL receipt ledger (boot attestation, hash chain, and all Ed25519 signatures).
    VerifyLedger(VerifyLedgerArgs),
    /// Verify a durable receipt ledger and export a content-free compliance evidence bundle (`ballast.evidence-bundle.v1`).
    ExportEvidence(ExportEvidenceArgs),
    /// Verify a compliance evidence bundle (`ballast.evidence-bundle.v1`) strictly against --pubkey.
    VerifyEvidence(VerifyEvidenceArgs),
    /// Fetch and verify a remote attestation bundle over TLS 1.3-only HTTPS.
    Attest(Box<AttestArgs>),
    /// Send a verified, optionally HPKE-encrypted inference request over TLS 1.3.
    Request(Box<RequestArgs>),
    /// Convenience alias for `ballast request --endpoint chat`.
    Chat(Box<ChatArgs>),
    /// Run a loopback-only OpenAI-compatible HTTP sidecar backed by attested TLS 1.3 and HPKE.
    ClientProxy(Box<ClientProxyArgs>),
    /// Validate startup posture and run the Ballast TLS 1.3 inference proxy.
    Serve(Box<ServeArgs>),
}

#[tokio::main]
async fn main() -> ExitCode {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();

    let cli = config_file::parse(std::env::args_os().collect()).unwrap_or_else(|e| e.exit());
    match Box::pin(dispatch(cli.command)).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

async fn dispatch(command: Commands) -> Result<(), CliError> {
    match command {
        Commands::Info => {
            run_info();
            Ok(())
        }
        Commands::Keygen(args) => run_keygen(&args),
        Commands::VerifyWeights(args) => run_verify_weights(&args),
        Commands::HashWeights(args) => run_hash_weights(&args),
        Commands::SealWeights(args) => run_seal_weights(&args),
        Commands::VerifyReceipt(args) => run_verify_receipt(&args),
        Commands::VerifyLedger(args) => run_verify_ledger(&args),
        Commands::ExportEvidence(args) => run_export_evidence(&args),
        Commands::VerifyEvidence(args) => run_verify_evidence(&args),
        Commands::Attest(args) => run_attest(&args).await,
        Commands::Request(args) => run_request(&args).await,
        Commands::Chat(args) => run_chat(&args).await,
        Commands::ClientProxy(args) => Box::pin(run_client_proxy(&args)).await,
        Commands::Serve(args) => Box::pin(run_serve(&args)).await,
    }
}
