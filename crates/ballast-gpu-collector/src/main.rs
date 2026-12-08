// SPDX-License-Identifier: Apache-2.0

//! `ballast-gpu-collector` CLI entrypoint.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use ballast_gpu_collector::{serve_uds, CollectorError, CommandBridgeTransport};
use clap::Parser;

/// Serves GPU SPDM attestation batches over a `0o600` Unix domain socket.
#[derive(Debug, Parser)]
#[command(name = "ballast-gpu-collector", version, about)]
struct Cli {
    /// Directory that holds `gpu-attest.sock`. Must be mode `0o700` and owned by this user.
    #[arg(long)]
    socket_dir: PathBuf,
    /// Absolute path to the pinned helper executable.
    #[arg(long)]
    helper_bin: PathBuf,
    /// Lowercase hex SHA-256 digest that the helper executable must match.
    #[arg(long)]
    helper_sha256: String,
    /// Extra argument passed to the helper. Repeat for more arguments.
    #[arg(long = "helper-arg", value_name = "ARG", allow_hyphen_values = true)]
    helper_arg: Vec<String>,
    /// Environment variable name the helper may inherit. Repeat for more names.
    #[arg(long = "helper-env", value_name = "NAME")]
    helper_env: Vec<String>,
    /// Helper timeout in milliseconds, between 100 and 4000.
    #[arg(
        long = "helper-timeout-ms",
        value_name = "MS",
        default_value_t = 3500,
        value_parser = clap::value_parser!(u64).range(100..=4000)
    )]
    helper_timeout_ms: u64,
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .init();
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(err) => match err.kind() {
            // Help and version exit 0 through clap. Every other parse error gets a fixed code.
            clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion => {
                err.exit()
            }
            _ => {
                tracing::error!(code = "cli_arguments_invalid", "invalid command line");
                return ExitCode::from(2);
            }
        },
    };
    match run(cli).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            tracing::error!(error = %err, "gpu collector stopped");
            ExitCode::FAILURE
        }
    }
}

async fn run(cli: Cli) -> Result<(), CollectorError> {
    if !cfg!(target_os = "linux") {
        return Err(CollectorError::HardwareTeeUnavailable);
    }
    let transport = CommandBridgeTransport::new(
        cli.helper_bin,
        cli.helper_sha256,
        cli.helper_arg,
        cli.helper_env,
        Duration::from_millis(cli.helper_timeout_ms),
    )?;
    serve_uds(&cli.socket_dir, Arc::new(transport)).await
}
