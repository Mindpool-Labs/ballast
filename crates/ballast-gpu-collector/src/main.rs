// SPDX-License-Identifier: Apache-2.0

//! `ballast-gpu-collector` CLI entrypoint.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use ballast_gpu_collector::{
    inspect_nvidia_cc_host, serve_uds, CollectorError, CommandBridgeTransport, GpuSpdmTransport,
    NvidiaCcAdapterTransport,
};
use clap::{Parser, ValueEnum};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum AdapterKind {
    #[value(name = "raw-bridge")]
    RawBridge,
    #[value(name = "nvidia-cc")]
    NvidiaCc,
}

/// Serves GPU SPDM attestation batches over a `0o600` Unix domain socket.
#[derive(Debug, Parser)]
#[command(name = "ballast-gpu-collector", version, about)]
struct Cli {
    /// Inspect host NVIDIA Confidential Computing readiness, print JSON, and exit.
    #[arg(long)]
    check_host: bool,
    /// Adapter mode for invoking the pinned GPU attestation helper.
    #[arg(long, value_enum, default_value_t = AdapterKind::RawBridge)]
    adapter: AdapterKind,
    /// Directory that holds `gpu-attest.sock`. Must be mode `0o700` and owned by this user.
    #[arg(long, required_unless_present = "check_host")]
    socket_dir: Option<PathBuf>,
    /// Absolute path to the pinned helper executable.
    #[arg(long, required_unless_present = "check_host")]
    helper_bin: Option<PathBuf>,
    /// Lowercase hex SHA-256 digest that the helper executable must match.
    #[arg(long, required_unless_present = "check_host")]
    helper_sha256: Option<String>,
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
    if cli.check_host {
        use std::io::Write as _;
        let status = inspect_nvidia_cc_host();
        if let Ok(json) = serde_json::to_string_pretty(&status) {
            let mut stdout = std::io::stdout().lock();
            if writeln!(stdout, "{json}").is_err() {
                return ExitCode::FAILURE;
            }
            return if status.cc_ready {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            };
        }
        tracing::error!(
            code = "host_status_encode",
            "failed to serialize host status"
        );
        return ExitCode::FAILURE;
    }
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
    let (Some(socket_dir), Some(helper_bin), Some(helper_sha256)) =
        (cli.socket_dir, cli.helper_bin, cli.helper_sha256)
    else {
        return Err(CollectorError::Config("missing_required_args"));
    };
    let timeout = Duration::from_millis(cli.helper_timeout_ms);
    let transport: Arc<dyn GpuSpdmTransport> = match cli.adapter {
        AdapterKind::RawBridge => Arc::new(CommandBridgeTransport::new(
            helper_bin,
            helper_sha256,
            cli.helper_arg,
            cli.helper_env,
            timeout,
        )?),
        AdapterKind::NvidiaCc => Arc::new(NvidiaCcAdapterTransport::new(
            helper_bin,
            helper_sha256,
            cli.helper_arg,
            cli.helper_env,
            timeout,
        )?),
    };
    serve_uds(&socket_dir, transport).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_check_host_without_daemon_flags() {
        let cli = Cli::try_parse_from(["ballast-gpu-collector", "--check-host"]);
        assert!(cli.is_ok());
        if let Ok(parsed) = cli {
            assert!(parsed.check_host);
            assert_eq!(parsed.adapter, AdapterKind::RawBridge);
            assert_eq!(parsed.socket_dir, None);
            assert_eq!(parsed.helper_bin, None);
            assert_eq!(parsed.helper_sha256, None);
        }
    }

    #[test]
    fn cli_requires_daemon_flags_without_check_host() {
        let missing = Cli::try_parse_from(["ballast-gpu-collector"]);
        assert!(missing.is_err());
    }

    #[test]
    fn cli_preserves_existing_flags_and_supports_nvidia_cc_adapter() {
        let legacy = Cli::try_parse_from([
            "ballast-gpu-collector",
            "--socket-dir",
            "/tmp/sock",
            "--helper-bin",
            "/usr/bin/helper",
            "--helper-sha256",
            &"a".repeat(64),
            "--helper-arg",
            "--flag",
            "--helper-env",
            "NVIDIA_VISIBLE_DEVICES",
            "--helper-timeout-ms",
            "2000",
        ]);
        assert!(legacy.is_ok());
        if let Ok(parsed) = legacy {
            assert!(!parsed.check_host);
            assert_eq!(parsed.adapter, AdapterKind::RawBridge);
            assert_eq!(parsed.helper_timeout_ms, 2000);
        }

        let nvidia_cc = Cli::try_parse_from([
            "ballast-gpu-collector",
            "--adapter",
            "nvidia-cc",
            "--socket-dir",
            "/tmp/sock",
            "--helper-bin",
            "/usr/bin/helper",
            "--helper-sha256",
            &"b".repeat(64),
        ]);
        assert!(nvidia_cc.is_ok());
        if let Ok(parsed) = nvidia_cc {
            assert_eq!(parsed.adapter, AdapterKind::NvidiaCc);
        }
    }
}
