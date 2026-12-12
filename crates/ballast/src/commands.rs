// SPDX-License-Identifier: Apache-2.0

//! Subcommand implementations and pre-flight validation for the `ballast` CLI.

use crate::attest_client::{
    fetch_and_verify_attestation_with_options, load_offline_pki_config, read_file_capped,
    AttestClientError, AttestVerifyOptions, PkiCliInputs, MAX_CLI_FILE_BYTES,
};
use crate::client_proxy::{ClientProxyConfig, ClientProxyError};
use crate::request_client::{
    execute_request, AttestCollateralBytes, CliEndpoint, RequestClientError, RequestConfig,
};
#[cfg(unix)]
use crate::supervisor::{self, ShutdownSignals, SpawnPlan};
use ballast_attest::{
    AttestError, OfflinePkiConfig, PcsInputs, PemInputs, RevocationPolicy, TcbCollateralPolicy,
    TeePolicy, DEFAULT_MAX_CONCURRENCY,
};
use ballast_core::endpoint::{BackendEndpoint, EndpointError};
use ballast_core::schema::{
    parse_json_no_duplicate_keys, validate_adapter_id, InferenceReceiptV1, ReceiptOutcome,
    SchemaError, WeightVerificationMode, MAX_LORA_ADAPTERS,
};
use ballast_core::secrets::SecretBytes;
use ballast_core::{is_valid_sha256_hex, AssuranceTier, BackendKind};
use ballast_crypto::evidence::{
    compute_weight_manifest, export_evidence_bundle_segments, verify_evidence_bundle_segments,
};
use ballast_crypto::ledger::{verify_receipt_ledger_segments_with_checkpoint, LedgerCheckpoint};
use ballast_crypto::receipt::{verify_receipt, Ed25519Keypair};
use ballast_crypto::weights::verify_weights_path;
use ballast_crypto::{
    parse_strict_ed25519_verifying_key_base64, read_private_0600_file_zeroizing,
    read_regular_file_zeroizing, CryptoError, MAX_TLS_PEM_BYTES,
};
use ballast_proxy::{
    serve_tls, verify_upstream_model, HpkeMode, IssuerKeyring, KmsConfig, ProxyConfig, ProxyError,
    ProxyState, RevocationSet, SinkConfig, WeightSource,
};
use clap::{Args, ValueEnum};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(unix)]
use std::time::Duration;
use thiserror::Error;
use tokio::net::TcpListener;

/// Non-Unix shutdown source: Ctrl-C only. Backend supervision is Unix-only.
#[cfg(not(unix))]
#[derive(Debug)]
pub struct ShutdownSignals;

#[cfg(not(unix))]
impl ShutdownSignals {
    fn register() -> std::io::Result<Self> {
        Ok(Self)
    }

    async fn recv(&mut self) {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// CLI-parsed inference backend selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliBackendKind {
    Vllm,
    Sglang,
    Mlx,
    LlamaCpp,
}

impl From<CliBackendKind> for BackendKind {
    fn from(value: CliBackendKind) -> Self {
        match value {
            CliBackendKind::Vllm => Self::Vllm,
            CliBackendKind::Sglang => Self::Sglang,
            CliBackendKind::Mlx => Self::Mlx,
            CliBackendKind::LlamaCpp => Self::LlamaCpp,
        }
    }
}

/// CLI-parsed honest assurance tier selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliAssuranceTier {
    SovereignLocal,
    ConfidentialCpu,
    ConfidentialGpu,
}

impl From<CliAssuranceTier> for AssuranceTier {
    fn from(value: CliAssuranceTier) -> Self {
        match value {
            CliAssuranceTier::SovereignLocal => Self::SovereignLocal,
            CliAssuranceTier::ConfidentialCpu => Self::ConfidentialCpu,
            CliAssuranceTier::ConfidentialGpu => Self::ConfidentialGpu,
        }
    }
}

/// Arguments for `ballast keygen`.
#[derive(Debug, Args)]
pub struct KeygenArgs {
    /// Output path for the `Ed25519` PKCS#8 private key (created with mode `0o600` on Unix).
    #[arg(long)]
    pub out_pkcs8: PathBuf,
    /// Optional output path for the standard base64 verifying key.
    #[arg(long)]
    pub out_pubkey: Option<PathBuf>,
}

/// Arguments for `ballast verify-weights`.
#[derive(Debug, Args)]
pub struct VerifyWeightsArgs {
    /// Path to local model weights directory.
    #[arg(long)]
    pub path: PathBuf,
    /// Optional expected 64-character lowercase hex SHA-256 manifest digest.
    #[arg(long)]
    pub expected_sha256: Option<String>,
}

/// Arguments for `ballast hash-weights`.
#[derive(Debug, Args)]
pub struct HashWeightsArgs {
    /// Path to local model weights directory.
    #[arg(long)]
    pub path: PathBuf,
}

/// Arguments for `ballast seal-weights`.
#[derive(Debug, Args)]
pub struct SealWeightsArgs {
    /// Path to local model weights directory to seal.
    #[arg(long)]
    pub source_dir: PathBuf,
    /// Output path for the sealed weights archive (must not already exist).
    #[arg(long)]
    pub out_archive: PathBuf,
    /// Path to `0o600` 32-byte data-encryption key file.
    #[arg(long)]
    pub dek_file: PathBuf,
}

/// Arguments for `ballast verify-receipt`.
#[derive(Debug, Args)]
pub struct VerifyReceiptArgs {
    #[arg(long)]
    pub boot_bundle: Option<PathBuf>,
    /// Path to JSON-encoded `InferenceReceiptV1` file.
    #[arg(long)]
    pub receipt: PathBuf,
    /// Standard base64-encoded 32-byte `Ed25519` verifying key.
    #[arg(long)]
    pub pubkey: String,
}

/// Signature and transport requirements for attestation verification.
#[derive(Debug, Args)]
pub struct PqVerificationFlags {
    #[arg(long)]
    pub require_hybrid: bool,
    /// SHA-256 of the raw ML-DSA-87 public key. Requires both signatures.
    #[arg(long,value_parser=parse_pq_pin)]
    pub pin_mldsa87_key_sha256: Option<String>,
    #[arg(long,default_value="prefer-pq",value_parser=["prefer-pq","require-pq","require-pq-l5"])]
    pub pq_tls_policy: String,
}
fn parse_pq_pin(s: &str) -> Result<String, &'static str> {
    if s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(s.to_ascii_lowercase())
    } else {
        Err("expected 64 hexadecimal digits")
    }
}
fn tls_policy(s: &str) -> ballast_crypto::tls::PqTlsPolicy {
    use ballast_crypto::tls::PqTlsPolicy;
    match s {
        "require-pq-l5" => PqTlsPolicy::RequirePqL5,
        "require-pq" => PqTlsPolicy::RequirePq,
        _ => PqTlsPolicy::PreferPq,
    }
}
impl PqVerificationFlags {
    fn policy(&self) -> ballast_crypto::receipt::VerificationPolicy {
        ballast_crypto::receipt::VerificationPolicy {
            require_hybrid: self.require_hybrid,
            pin: self.pin_mldsa87_key_sha256.clone(),
            tls: tls_policy(&self.pq_tls_policy),
        }
    }
}
#[derive(Debug, Args)]
pub struct VerifyLedgerArgs {
    #[command(flatten)]
    pub pq: PqVerificationFlags,
    /// Ordered path(s) to durable JSONL receipt ledger segment(s) (`segment 0`, `segment 1`, ...).
    /// Repeat `--ledger` for rotated segments. Without `--expected-min-seq` or
    /// `--expected-head-sha256`, verification proves a valid prefix only.
    #[arg(long = "ledger", required = true)]
    pub ledger: Vec<PathBuf>,
    /// Standard base64-encoded 32-byte `Ed25519` verifying key.
    #[arg(long)]
    pub pubkey: String,
    /// Optional minimum expected sequence number (defeats trailing-receipt deletion).
    #[arg(long)]
    pub expected_min_seq: Option<u64>,
    /// Optional expected 64-character lowercase hex SHA-256 digest of the final receipt line.
    #[arg(long)]
    pub expected_head_sha256: Option<String>,
}

/// Arguments for `ballast export-evidence`.
#[derive(Debug, Args)]
pub struct ExportEvidenceArgs {
    #[command(flatten)]
    pub pq: PqVerificationFlags,
    /// Ordered path(s) to durable JSONL receipt ledger segment(s) (`segment 0`, `segment 1`, ...).
    /// Repeat `--ledger` for rotated segments. Without `--expected-min-seq` or
    /// `--expected-head-sha256`, verification proves a valid prefix only.
    #[arg(long = "ledger", required = true)]
    pub ledger: Vec<PathBuf>,
    /// Standard base64-encoded 32-byte `Ed25519` verifying key.
    #[arg(long)]
    pub pubkey: String,
    /// Output path for the `0o600` compliance evidence bundle JSON (must not already exist).
    #[arg(long)]
    pub out: PathBuf,
    /// Optional minimum expected sequence number (defeats trailing-receipt deletion).
    #[arg(long)]
    pub expected_min_seq: Option<u64>,
    /// Optional expected 64-character lowercase hex SHA-256 digest of the final receipt line.
    #[arg(long)]
    pub expected_head_sha256: Option<String>,
}

/// Arguments for `ballast verify-evidence`.
#[derive(Debug, Args)]
pub struct VerifyEvidenceArgs {
    #[command(flatten)]
    pub pq: PqVerificationFlags,
    /// Path to compliance evidence bundle JSON (`ballast.evidence-bundle.v1`).
    #[arg(long)]
    pub bundle: PathBuf,
    /// Ordered path(s) to the original durable JSONL receipt ledger segment(s) to re-verify.
    /// Repeat `--ledger` for rotated segments. Without `--expected-min-seq` or
    /// `--expected-head-sha256`, verification proves a valid prefix only.
    #[arg(long = "ledger", required = true)]
    pub ledger: Vec<PathBuf>,
    /// Standard base64-encoded 32-byte `Ed25519` verifying key.
    #[arg(long)]
    pub pubkey: String,
    /// Optional minimum expected sequence number (defeats trailing-receipt deletion).
    #[arg(long)]
    pub expected_min_seq: Option<u64>,
    /// Optional expected 64-character lowercase hex SHA-256 digest of the final receipt line.
    #[arg(long)]
    pub expected_head_sha256: Option<String>,
}

/// Shared attestation verification flags for all live clients.
#[derive(Debug, Args)]
#[allow(clippy::struct_excessive_bools)]
pub struct AttestVerificationFlags {
    #[command(flatten)]
    pub pq: PqVerificationFlags,
    /// Optional 32-128 character lowercase hex nonce (generated randomly if omitted).
    #[arg(long)]
    pub nonce: Option<String>,
    /// Path to PEM-encoded CA certificate(s) used to verify the server TLS chain.
    #[arg(long)]
    pub ca_cert: Option<PathBuf>,
    /// Optional expected 64-character lowercase hex leaf SPKI SHA-256 digest.
    #[arg(long)]
    pub pin_spki: Option<String>,
    /// Require the attestation bundle to carry a valid 32-byte X25519 HPKE public key.
    #[arg(long, default_value_t = false)]
    pub require_hpke: bool,
    /// Path to PEM-encoded AMD ARK root certificate (`sev-snp` / `confidential-gpu`).
    #[arg(long)]
    pub amd_ark_pem: Option<PathBuf>,
    /// Path to PEM-encoded AMD CPU leaf-first certificate chain (VCEK then ASK).
    #[arg(long)]
    pub cpu_cert_chain_pem: Option<PathBuf>,
    /// Path to PEM-encoded Intel SGX/TDX root certificate.
    #[arg(long)]
    pub intel_root_pem: Option<PathBuf>,
    /// Path to PEM-encoded NVIDIA GPU root certificate.
    #[arg(long)]
    pub gpu_root_pem: Option<PathBuf>,
    /// Path to PEM-encoded X.509 CRL(s) covering the verified chain(s).
    #[arg(long)]
    pub crl_pem: Option<PathBuf>,
    /// Path to signed Intel PCS `TCBInfo` v3 JSON (`tdx` / `confidential-gpu` on TDX).
    #[arg(long)]
    pub intel_tcb_info_json: Option<PathBuf>,
    /// Path to signed Intel PCS `enclaveIdentity` v2 JSON for `TD_QE`.
    #[arg(long)]
    pub intel_qe_identity_json: Option<PathBuf>,
    /// Path to PEM-encoded Intel TCB Signing certificate.
    #[arg(long)]
    pub intel_tcb_signing_chain_pem: Option<PathBuf>,
    /// Path to fail-closed JSON `TeePolicy` file.
    #[arg(long)]
    pub policy_file: Option<PathBuf>,
    /// Require offline vendor PKI + `TeePolicy` verification even on `confidential-cpu`.
    #[arg(long, default_value_t = false)]
    pub require_pki: bool,
    /// Explicitly accept verification without CRL evaluation (prints `revocation: unevaluated`).
    #[arg(long, default_value_t = false)]
    pub accept_unevaluated_revocation: bool,
    /// Explicitly accept TDX verification without Intel PCS TCB evaluation (prints `tcb: unevaluated`).
    #[arg(long, default_value_t = false)]
    pub accept_unevaluated_tcb: bool,
    /// Minimum accepted assurance tier.
    #[arg(long, value_enum)]
    pub min_tier: Option<CliAssuranceTier>,
}

/// Arguments for `ballast attest`.
#[derive(Debug, Args)]
pub struct AttestArgs {
    /// HTTPS URL of the Ballast attestation endpoint.
    #[arg(long)]
    pub url: String,
    #[command(flatten)]
    pub verify: AttestVerificationFlags,
}

/// Shared arguments for `ballast request` and `ballast chat`.
#[derive(Debug, Args)]
#[allow(clippy::struct_excessive_bools)]
pub struct RequestCommonArgs {
    /// Base HTTPS URL of the Ballast proxy (e.g., `https://localhost:8443`).
    #[arg(long)]
    pub url: String,
    /// Target model identifier (required unless `--body-file` supplies `"model"`).
    #[arg(long)]
    pub model: Option<String>,
    /// Path to UTF-8 prompt text file (mutually exclusive with `--prompt-stdin` and `--body-file`).
    #[arg(long)]
    pub prompt_file: Option<PathBuf>,
    /// Optional path to UTF-8 system prompt file (`--endpoint chat` only).
    #[arg(long)]
    pub system_file: Option<PathBuf>,
    /// Read bounded UTF-8 prompt text from stdin (mutually exclusive with `--prompt-file` and `--body-file`).
    #[arg(long, default_value_t = false)]
    pub prompt_stdin: bool,
    /// Path to raw `OpenAI` JSON request body file (mutually exclusive with `--prompt-file` and `--prompt-stdin`).
    #[arg(long)]
    pub body_file: Option<PathBuf>,
    /// Maximum output tokens to request (`chat` and `completions` only).
    #[arg(long)]
    pub max_tokens: Option<u32>,
    /// Request SSE streaming response (`chat` and `completions` only; rejected for `embeddings`).
    #[arg(long, default_value_t = false)]
    pub stream: bool,
    /// Path to file containing the `X-OAGS-Grant` envelope (or set `BALLAST_OAGS_GRANT`).
    #[arg(long)]
    pub grant_file: Option<PathBuf>,
    /// Explicitly opt into plaintext HTTP body mode (permitted ONLY on `sovereign-local`).
    #[arg(long, default_value_t = false)]
    pub plaintext: bool,
    /// Skip OAGS inference receipt verification (not recommended).
    #[arg(long, default_value_t = false)]
    pub no_verify_receipt: bool,
    /// Network I/O timeout in seconds for attestation and inference requests.
    #[arg(long, default_value_t = 120)]
    pub timeout_secs: u64,
    #[command(flatten)]
    pub verify: AttestVerificationFlags,
}

/// Arguments for `ballast request`.
#[derive(Debug, Args)]
pub struct RequestArgs {
    /// Target inference endpoint (`chat`, `completions`, or `embeddings`).
    #[arg(long, value_enum, default_value_t = CliEndpoint::Chat)]
    pub endpoint: CliEndpoint,
    #[command(flatten)]
    pub common: RequestCommonArgs,
}

/// Arguments for `ballast chat` (convenience alias for `ballast request --endpoint chat`).
#[derive(Debug, Args)]
pub struct ChatArgs {
    #[command(flatten)]
    pub common: RequestCommonArgs,
}

/// Arguments for `ballast client-proxy`.
#[derive(Debug, Args)]
pub struct ClientProxyArgs {
    /// Progressive mode releases tool-free deltas before receipt verification.
    #[arg(long,default_value="buffered",value_parser=["buffered","progressive"])]
    pub stream_mode: String,
    #[arg(long, default_value_t = crate::client_proxy::MAX_CLIENT_REQUEST_BYTES)]
    pub max_request_bytes: usize,
    /// Loopback socket address for the local HTTP proxy (`127.0.0.1:<port>` or `[::1]:<port>`).
    #[arg(long)]
    pub listen: SocketAddr,
    /// Base `https://` origin of the remote Ballast server (no userinfo, query, fragment, or subpath).
    #[arg(long)]
    pub upstream_url: String,
    /// Path to a `0o600` regular file owned by effective UID containing the 32-256 byte local bearer token.
    #[arg(long)]
    pub client_auth_token_file: PathBuf,
    /// Optional path to a `0o600` regular file containing the `X-OAGS-Grant` envelope (falls back to `BALLAST_OAGS_GRANT`).
    #[arg(long)]
    pub grant_file: Option<PathBuf>,
    /// Explicitly opt into plaintext HTTP body mode (permitted ONLY on `sovereign-local`).
    #[arg(long, default_value_t = false)]
    pub plaintext: bool,
    /// Request and response timeout in seconds (1..=3600, default 600).
    #[arg(long, default_value_t = 600, value_parser = clap::value_parser!(u64).range(1..=3600))]
    pub timeout_secs: u64,
    /// Attestation cache refresh interval in seconds (30..=900, default 300).
    #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u64).range(30..=900))]
    pub attest_refresh_secs: u64,
    /// Maximum concurrent in-flight inference requests (1..=256, default 32).
    #[arg(long, default_value_t = 32)]
    pub max_concurrency: usize,
    #[command(flatten)]
    pub verify: AttestVerificationFlags,
}

/// Arguments for `ballast serve`.
#[derive(Debug, Args)]
#[allow(clippy::struct_excessive_bools)]
#[command(group(
    clap::ArgGroup::new("upstream")
        .required(true)
        .args(["upstream_uds", "upstream_loopback"])
))]
#[command(group(
    clap::ArgGroup::new("oags_issuer")
        .required(true)
        .args(["oags_issuer_id", "oags_issuer_keys_file"])
))]
pub struct ServeArgs {
    /// Sign bundles and receipts with both keys. Required for the level 5 profile.
    #[arg(long)]
    pub hybrid_signing: bool,
    #[arg(long)]
    pub allow_plaintext: bool,
    #[arg(long, default_value_t = 1_048_576)]
    pub max_request_bytes: usize,
    #[arg(long,default_value="prefer-pq",value_parser=["prefer-pq","require-pq","require-pq-l5"])]
    pub pq_tls_policy: String,
    /// Detached Ed25519 approval for clearing restrictions from earlier snapshots.
    #[arg(long,requires_all=["restriction_snapshot_file","restriction_clearance_key"])]
    pub restriction_clearance_file: Option<PathBuf>,
    /// Local policy owner's pinned base64 Ed25519 public key.
    #[arg(long, requires = "restriction_clearance_file")]
    pub restriction_clearance_key: Option<String>,
    /// `ID=ARCHIVE:RAM_DIR:ARCHIVE_SHA256:WEIGHTS_SHA256:TEE_POLICY_SHA256`
    #[arg(long = "sealed-lora-adapter")]
    pub sealed_lora_adapters: Vec<String>,
    #[arg(long,requires_all=["lora_kms_ca_cert","lora_kms_pin_spki","sealed_lora_adapters"])]
    pub lora_kms_url: Option<String>,
    #[arg(long, requires = "lora_kms_url")]
    pub lora_kms_ca_cert: Option<PathBuf>,
    #[arg(long, requires = "lora_kms_url")]
    pub lora_kms_pin_spki: Option<String>,
    #[arg(long)]
    pub probe_listen: Option<SocketAddr>,
    #[arg(long)]
    pub client_ca_file: Option<PathBuf>,
    #[arg(long)]
    pub client_crl_file: Option<PathBuf>,
    #[arg(long)]
    pub restriction_snapshot_file: Option<PathBuf>,
    #[arg(long,value_parser=["prefer-pq","require-pq"])]
    pub hpke_policy: Option<String>,
    #[arg(long,default_value_t=60,value_parser=clap::value_parser!(u64).range(1..=600))]
    pub shutdown_drain_secs: u64,
    #[arg(long,default_value_t=15,value_parser=clap::value_parser!(u64).range(1..=120))]
    pub upstream_health_grace_secs: u64,
    /// Read serve options from a TOML file. Explicit flags take precedence.
    #[arg(long)]
    pub config: Option<PathBuf>,
    /// Enable HTTP/2 over TLS with HTTP/1.1 fallback.
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, require_equals=true,
        default_missing_value="true", default_value_t=false)]
    pub http2: bool,
    /// Consecutive failed health probes that open the circuit (0 disables it).
    #[arg(long, default_value_t = 0)]
    pub upstream_cb_failures: u32,
    /// Seconds before the monitor can probe an open circuit.
    #[arg(long, default_value_t = 15, value_parser=clap::value_parser!(u64).range(1..=3600))]
    pub upstream_cb_cooldown_secs: u64,
    /// Requests per minute per verified issuer and tenant (0 disables the limit).
    #[arg(long, default_value_t = 0)]
    pub tenant_rpm: u32,
    /// Tokens per minute per verified issuer and tenant (0 disables the limit).
    #[arg(long, default_value_t = 0)]
    pub tenant_tpm: u64,
    /// Concurrent requests per verified issuer and tenant (0 disables the cap).
    #[arg(long, default_value_t = 0)]
    pub tenant_max_concurrency: usize,

    /// TLS listener socket address.
    #[arg(long)]
    pub listen: SocketAddr,
    /// Path to PEM-encoded TLS server certificate chain.
    #[arg(long)]
    pub tls_cert: PathBuf,
    /// Path to PEM-encoded TLS server private key.
    #[arg(long)]
    pub tls_key: PathBuf,
    /// Upstream inference backend kind.
    #[arg(long, value_enum)]
    pub backend: CliBackendKind,
    /// Path to upstream `0o600` Unix domain socket (inside `0o700` directory).
    #[arg(long, group = "upstream")]
    pub upstream_uds: Option<PathBuf>,
    /// Loopback TCP address (`127.0.0.1` or `::1`) for upstream backend.
    #[arg(long, group = "upstream")]
    pub upstream_loopback: Option<SocketAddr>,
    /// Explicit opt-in required to connect to a loopback TCP upstream (`sovereign-local` only).
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, require_equals=true,
        default_missing_value="true", default_value_t=false)]
    pub allow_loopback_upstream: bool,
    /// Configured model identifier served by the upstream backend.
    #[arg(long)]
    pub model_id: String,
    /// Path to local model weights directory.
    #[arg(long)]
    pub weights_path: Option<PathBuf>,
    /// Optional expected 64-character lowercase hex SHA-256 weight manifest pin.
    #[arg(long)]
    pub expected_weight_sha256: Option<String>,
    /// Statically bound `LoRA` adapter (`<adapter_id>=<weights_dir>:<expected_sha256>`, repeatable, max 32).
    #[arg(long = "lora-adapter")]
    pub lora_adapters: Vec<String>,
    /// Honest assurance tier to declare and enforce.
    #[arg(long, value_enum, default_value_t = CliAssuranceTier::SovereignLocal)]
    pub assurance_tier: CliAssuranceTier,
    /// Fail closed unless rustls reports active FIPS 140-3 mode.
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, require_equals=true,
        default_missing_value="true", default_value_t=false)]
    pub require_fips: bool,
    /// Enable optional live HPKE request/response encryption on `/v1/chat/completions`.
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, require_equals=true,
        default_missing_value="true", default_value_t=false)]
    pub enable_hpke: bool,
    /// Require live HPKE request/response encryption on `/v1/chat/completions` (forced on `confidential-cpu`).
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, require_equals=true,
        default_missing_value="true", default_value_t=false)]
    pub require_hpke: bool,
    /// Path to a sealed weights archive (`BLSTW01`) for RAM-only unsealing.
    #[arg(long)]
    pub sealed_weights_archive: Option<PathBuf>,
    /// Path to an empty `0o700` `ramfs` directory for unsealing weights into RAM.
    #[arg(long)]
    pub ram_weights_dir: Option<PathBuf>,
    /// Path to a `0o600` 32-byte DEK file used to unseal `--sealed-weights-archive`.
    #[arg(long)]
    pub weight_dek_file: Option<PathBuf>,
    /// Base `https://` URL for two-step attested KMS weight key release (confidential tiers only).
    #[arg(long)]
    pub weight_kms_url: Option<String>,
    /// Path to PEM-encoded CA certificate(s) for `--weight-kms-url`.
    #[arg(long)]
    pub weight_kms_ca_cert: Option<PathBuf>,
    /// Mandatory 64-character lowercase hex SPKI SHA-256 pin for `--weight-kms-url`.
    #[arg(long)]
    pub weight_kms_pin_spki: Option<String>,
    /// Trusted OAGS grant issuer identifier (mutually exclusive with `--oags-issuer-keys-file`).
    #[arg(long, group = "oags_issuer", requires = "oags_issuer_pubkey")]
    pub oags_issuer_id: Option<String>,
    /// Standard base64-encoded 32-byte `Ed25519` verifying key for OAGS grants (mutually exclusive with `--oags-issuer-keys-file`).
    #[arg(long, requires = "oags_issuer_id")]
    pub oags_issuer_pubkey: Option<String>,
    /// Path to a `0o600` JSON multi-key OAGS issuer keyring file (mutually exclusive with `--oags-issuer-id` and `--oags-issuer-pubkey`).
    #[arg(long, group = "oags_issuer", conflicts_with_all = ["oags_issuer_id", "oags_issuer_pubkey"])]
    pub oags_issuer_keys_file: Option<PathBuf>,
    /// Optional path to a `0o600` JSON local OAGS grant revocation list file.
    #[arg(long)]
    pub revoked_grants_file: Option<PathBuf>,
    /// Pause new OAGS grant admissions (`503`) if a `SIGHUP` configuration reload fails.
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, require_equals=true,
        default_missing_value="true", default_value_t=false)]
    pub fail_closed_on_reload_error: bool,
    /// Maximum concurrent requests allowed.
    #[arg(long, default_value_t = DEFAULT_MAX_CONCURRENCY)]
    pub max_concurrency: usize,
    /// Optional directory for durable fsynced JSONL receipt logs.
    #[arg(long)]
    pub receipt_log_dir: Option<PathBuf>,
    /// Maximum byte size per receipt ledger segment before atomic rollover (`1 MiB..=60 MiB`).
    #[arg(long, default_value_t = ProxyConfig::DEFAULT_RECEIPT_SEGMENT_MAX_BYTES)]
    pub receipt_segment_max_bytes: u64,
    /// Optional `https://` URL for content-free OIPS locality signal export.
    #[arg(long)]
    pub oips_export_url: Option<String>,
    /// Path to PEM-encoded CA certificate(s) for `--oips-export-url`.
    #[arg(long)]
    pub oips_ca_cert: Option<PathBuf>,
    /// Optional 64-character lowercase hex SPKI SHA-256 pin for `--oips-export-url`.
    #[arg(long)]
    pub oips_pin_spki: Option<String>,
    /// Optional `https://` URL for signed OAGS inference receipt export (requires `--receipt-log-dir`).
    #[arg(long)]
    pub oags_receipt_export_url: Option<String>,
    /// Path to PEM-encoded CA certificate(s) for `--oags-receipt-export-url`.
    #[arg(long)]
    pub oags_receipt_ca_cert: Option<PathBuf>,
    /// Optional 64-character lowercase hex SPKI SHA-256 pin for `--oags-receipt-export-url`.
    #[arg(long)]
    pub oags_receipt_pin_spki: Option<String>,
    /// Path to the `0o700` directory containing the `0o600` `gpu-attest.sock` UDS (`confidential-gpu`).
    #[arg(long)]
    pub gpu_attest_socket: Option<PathBuf>,
    /// Path to PEM-encoded NVIDIA GPU root certificate (`confidential-gpu`).
    #[arg(long)]
    pub gpu_root_pem: Option<PathBuf>,
    /// Path to PEM-encoded AMD ARK root certificate (`confidential-gpu` on SEV-SNP).
    #[arg(long)]
    pub amd_ark_pem: Option<PathBuf>,
    /// Path to PEM-encoded AMD CPU leaf-first certificate chain (`confidential-gpu` on SEV-SNP).
    #[arg(long)]
    pub cpu_cert_chain_pem: Option<PathBuf>,
    /// Path to PEM-encoded Intel SGX/TDX root certificate (`confidential-gpu` on TDX).
    #[arg(long)]
    pub intel_root_pem: Option<PathBuf>,
    /// Path to PEM-encoded X.509 CRL(s) covering the verified chains (`confidential-gpu`).
    #[arg(long)]
    pub crl_pem: Option<PathBuf>,
    /// Path to signed Intel PCS `TCBInfo` v3 JSON (`confidential-gpu` on TDX).
    #[arg(long)]
    pub intel_tcb_info_json: Option<PathBuf>,
    /// Path to signed Intel PCS `enclaveIdentity` v2 JSON for `TD_QE` (`confidential-gpu` on TDX).
    #[arg(long)]
    pub intel_qe_identity_json: Option<PathBuf>,
    /// Path to PEM-encoded Intel TCB Signing certificate (`confidential-gpu` on TDX).
    #[arg(long)]
    pub intel_tcb_signing_chain_pem: Option<PathBuf>,
    /// Path to fail-closed JSON `TeePolicy` file (`confidential-gpu`).
    #[arg(long)]
    pub policy_file: Option<PathBuf>,
    /// Explicitly allow `confidential-gpu` startup without CRL evaluation (`revocation: unevaluated`).
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, require_equals=true,
        default_missing_value="true", default_value_t=false)]
    pub accept_unevaluated_revocation: bool,
    /// Explicitly allow `confidential-gpu` TDX startup without Intel PCS TCB evaluation (`tcb: unevaluated`).
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, require_equals=true,
        default_missing_value="true", default_value_t=false)]
    pub accept_unevaluated_tcb: bool,
    /// Enable `POST /v1/embeddings` (disabled by default; returns 501 unless explicitly enabled).
    #[arg(long, action=clap::ArgAction::Set, num_args=0..=1, require_equals=true,
        default_missing_value="true", default_value_t=false)]
    pub enable_embeddings: bool,
    /// Path to a `0o600` regular file containing the 32-256 byte operator bearer token for
    /// content-free Prometheus `GET /metrics` (disabled when omitted).
    #[arg(long)]
    pub metrics_token_file: Option<PathBuf>,
    /// Absolute path to a local backend executable to supervise (`sovereign-local` only).
    #[arg(long)]
    pub spawn_bin: Option<PathBuf>,
    /// Argument for `--spawn-bin` (repeatable). Supports `{BALLAST_UPSTREAM_UDS}`, `{BALLAST_UPSTREAM_LOOPBACK}`, `{BALLAST_WEIGHTS_DIR}`, and `{BALLAST_LORA_MODULES}`.
    #[arg(long, allow_hyphen_values = true)]
    pub spawn_arg: Vec<String>,
    /// Parent environment variable name the supervised backend may inherit (repeatable).
    #[arg(long)]
    pub spawn_env: Vec<String>,
    /// Seconds to wait for the supervised backend to become ready (1..=600, default 120).
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..=600))]
    pub spawn_ready_timeout_secs: Option<u64>,
}

/// Errors returned by CLI subcommands.
#[derive(Debug, Error)]
pub enum CliError {
    #[error("invalid argument: {0}")]
    InvalidArgument(&'static str),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("schema error: {0}")]
    Schema(#[from] SchemaError),
    #[error("cryptographic error: {0}")]
    Crypto(#[from] CryptoError),
    #[error("endpoint validation error: {0}")]
    Endpoint(#[from] EndpointError),
    #[error("attestation startup error: {0}")]
    Attest(#[from] AttestError),
    #[error("attestation client error: {0}")]
    AttestClient(#[from] AttestClientError),
    #[error("request client error: {0}")]
    RequestClient(#[from] RequestClientError),
    #[error("client-proxy error: {0}")]
    ClientProxy(#[from] ClientProxyError),
    #[error("proxy error: {0}")]
    Proxy(#[from] ProxyError),
    #[cfg(unix)]
    #[error("backend supervision error: {0}")]
    Supervisor(#[from] supervisor::SupervisorError),
}

#[derive(Debug, Serialize)]
struct KeygenOutput {
    verifying_key_base64: String,
    audience_sha256: String,
}

#[derive(Debug, Serialize)]
struct VerifyWeightsOutput {
    manifest_sha256: String,
    weight_verification: WeightVerificationMode,
}

#[cfg(unix)]
#[derive(Debug, Serialize)]
struct SealWeightsOutput {
    manifest_sha256: String,
    archive_path: String,
}

#[derive(Debug, Serialize)]
struct VerifyReceiptOutput {
    verified: bool,
    receipt_id: String,
    seq: u64,
    grant_id: String,
    model_id: String,
    outcome: ReceiptOutcome,
}

/// Prints version, supported backends, and honest assurance tiers.
pub fn run_info() {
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

/// Generates an `Ed25519` keypair, writes PKCS#8 (`0o600` on Unix), and prints JSON summary.
///
/// # Errors
/// Returns [`CliError`] if key generation, secure file creation, or serialization fails.
pub fn run_keygen(args: &KeygenArgs) -> Result<(), CliError> {
    let keypair = Ed25519Keypair::generate()?;
    write_secret_file(&args.out_pkcs8, keypair.pkcs8_bytes())?;

    let pubkey_b64 = keypair.verifying_key_base64();
    if let Some(ref pub_path) = args.out_pubkey {
        reject_existing_symlink(pub_path)?;
        std::fs::write(pub_path, pubkey_b64.as_bytes())?;
    }

    let out = KeygenOutput {
        verifying_key_base64: pubkey_b64,
        audience_sha256: keypair.verifying_key_sha256_hex(),
    };
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

/// Verifies local model weights and prints JSON `{ "manifest_sha256", "weight_verification" }`.
///
/// # Errors
/// Returns [`CliError`] when weight scanning or expected pin verification fails.
pub fn run_verify_weights(args: &VerifyWeightsArgs) -> Result<(), CliError> {
    let verified = verify_weights_path(&args.path, args.expected_sha256.as_deref())?;
    let out = VerifyWeightsOutput {
        manifest_sha256: verified.manifest_sha256().to_owned(),
        weight_verification: verified.verification_mode(),
    };
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

/// Generates a deterministic per-file SHA-256 weight manifest (`ballast.weight-manifest.v1`).
///
/// # Errors
/// Returns [`CliError`] when weight scanning or JSON serialization fails.
pub fn run_hash_weights(args: &HashWeightsArgs) -> Result<(), CliError> {
    let manifest = compute_weight_manifest(&args.path)?;
    println!("{}", serde_json::to_string_pretty(&manifest)?);
    Ok(())
}

/// Seals local model weights into an authenticated AES-256-GCM archive (`BLSTW01`).
///
/// # Errors
/// Returns [`CliError`] on non-Unix platforms, invalid DEK files, invalid source trees,
/// existing output archives, or I/O failures.
#[cfg(unix)]
pub fn run_seal_weights(args: &SealWeightsArgs) -> Result<(), CliError> {
    use ballast_crypto::sealed_weights::{seal_weights_dir, FileWeightKeyProvider};

    let provider = FileWeightKeyProvider::new(&args.dek_file);
    let manifest_sha256 = seal_weights_dir(&args.source_dir, &args.out_archive, &provider)?;
    let out = SealWeightsOutput {
        manifest_sha256,
        archive_path: args.out_archive.display().to_string(),
    };
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

/// Returns an error because sealed weight archives require a Unix platform.
///
/// # Errors
/// Always returns [`CliError::InvalidArgument`].
#[cfg(not(unix))]
pub fn run_seal_weights(_args: &SealWeightsArgs) -> Result<(), CliError> {
    Err(CliError::InvalidArgument(
        "seal-weights requires a Unix platform",
    ))
}

/// Verifies a signed `InferenceReceiptV1` JSON file strictly against `--pubkey`.
///
/// # Errors
/// Returns [`CliError`] on file I/O, duplicate JSON keys, bad public key, or invalid signature.
pub fn run_verify_receipt(args: &VerifyReceiptArgs) -> Result<(), CliError> {
    let bytes = read_file_capped(&args.receipt, MAX_CLI_FILE_BYTES)?;
    let receipt: InferenceReceiptV1 = parse_json_no_duplicate_keys(&bytes)?;
    let verifying_key = ballast_crypto::receipt::parse_verifying_key_base64(args.pubkey.trim())?;
    if let Some(path) = &args.boot_bundle {
        let bundle: ballast_core::schema::AttestationBundleV1 =
            parse_json_no_duplicate_keys(&read_file_capped(path, MAX_CLI_FILE_BYTES)?)?;
        if bundle.receipt_verifying_key_base64 != args.pubkey.trim() {
            return Err(CliError::InvalidArgument("boot key mismatch"));
        }
        ballast_crypto::receipt::verify_attestation(&verifying_key, &bundle)?;
        ballast_crypto::receipt::verify_bound_receipt(
            &verifying_key,
            &receipt,
            bundle.mldsa87_verifying_key_base64.as_deref(),
        )?;
        ballast_crypto::ledger::verify_receipt_against_boot_bundle(&receipt, &bundle)?;
    } else {
        verify_receipt(&verifying_key, &receipt)?;
    }

    let out = VerifyReceiptOutput {
        verified: true,
        receipt_id: receipt.receipt_id,
        seq: receipt.seq,
        grant_id: receipt.grant_id,
        model_id: receipt.model_id,
        outcome: receipt.outcome,
    };
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

/// Verifies a full durable JSONL receipt ledger (boot attestation bundle, `seq` monotonicity,
/// `prev_receipt_sha256` hash chain, and every Ed25519 signature) strictly against `--pubkey`.
///
/// # Errors
/// Returns [`CliError`] on file I/O, symlink/non-regular path, duplicate JSON keys,
/// bad public key, broken hash chain, or invalid signature.
pub fn run_verify_ledger(args: &VerifyLedgerArgs) -> Result<(), CliError> {
    let checkpoint = LedgerCheckpoint {
        policy: args.pq.policy(),
        expected_min_seq: args.expected_min_seq,
        expected_head_sha256: args.expected_head_sha256.clone(),
    };
    let ledger_paths: Vec<&Path> = args.ledger.iter().map(PathBuf::as_path).collect();
    let summary = verify_receipt_ledger_segments_with_checkpoint(
        &ledger_paths,
        args.pubkey.trim(),
        &checkpoint,
    )?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

/// Verifies a durable JSONL receipt ledger and writes a content-free `ballast.evidence-bundle.v1`
/// compliance archive atomically with mode `0o600`.
///
/// # Errors
/// Returns [`CliError`] on any ledger verification, checkpoint, or output file error.
pub fn run_export_evidence(args: &ExportEvidenceArgs) -> Result<(), CliError> {
    let checkpoint = LedgerCheckpoint {
        policy: args.pq.policy(),
        expected_min_seq: args.expected_min_seq,
        expected_head_sha256: args.expected_head_sha256.clone(),
    };
    let ledger_paths: Vec<&Path> = args.ledger.iter().map(PathBuf::as_path).collect();
    let bundle =
        export_evidence_bundle_segments(&ledger_paths, args.pubkey.trim(), &checkpoint, &args.out)?;
    println!("{}", serde_json::to_string_pretty(&bundle)?);
    Ok(())
}

/// Verifies a `ballast.evidence-bundle.v1` compliance archive against `--ledger`, `--pubkey`,
/// and optional external checkpoint assertions.
///
/// # Errors
/// Returns [`CliError`] on any bundle integrity, schema, ledger mismatch, checkpoint, or signature failure.
pub fn run_verify_evidence(args: &VerifyEvidenceArgs) -> Result<(), CliError> {
    let checkpoint = LedgerCheckpoint {
        policy: args.pq.policy(),
        expected_min_seq: args.expected_min_seq,
        expected_head_sha256: args.expected_head_sha256.clone(),
    };
    let ledger_paths: Vec<&Path> = args.ledger.iter().map(PathBuf::as_path).collect();
    let bundle = verify_evidence_bundle_segments(
        &args.bundle,
        &ledger_paths,
        args.pubkey.trim(),
        &checkpoint,
    )?;
    println!("{}", serde_json::to_string_pretty(&bundle)?);
    Ok(())
}

fn read_metrics_token_file(path: &Path) -> Result<SecretBytes, CliError> {
    let meta = std::fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(CliError::InvalidArgument(
            "--metrics-token-file must be a regular non-symlink file",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            return Err(CliError::InvalidArgument(
                "--metrics-token-file must have mode 0o600 or stricter",
            ));
        }
    }
    let mut raw = read_file_capped(path, 512)?;
    if raw.ends_with(b"\n") {
        let _ = raw.pop();
    }
    if raw.ends_with(b"\r") {
        let _ = raw.pop();
    }
    Ok(SecretBytes::new(raw))
}

fn build_attest_verify_options(
    flags: &AttestVerificationFlags,
    require_hpke: bool,
) -> Result<(AttestVerifyOptions, bool, bool), CliError> {
    let pki_config = load_offline_pki_config(&PkiCliInputs {
        amd_ark_pem: flags.amd_ark_pem.as_deref(),
        cpu_cert_chain_pem: flags.cpu_cert_chain_pem.as_deref(),
        intel_root_pem: flags.intel_root_pem.as_deref(),
        gpu_root_pem: flags.gpu_root_pem.as_deref(),
        crl_pem: flags.crl_pem.as_deref(),
        intel_tcb_info_json: flags.intel_tcb_info_json.as_deref(),
        intel_qe_identity_json: flags.intel_qe_identity_json.as_deref(),
        intel_tcb_signing_chain_pem: flags.intel_tcb_signing_chain_pem.as_deref(),
        policy_file: flags.policy_file.as_deref(),
        accept_unevaluated_revocation: flags.accept_unevaluated_revocation,
        accept_unevaluated_tcb: flags.accept_unevaluated_tcb,
    })?;
    let revocation_unevaluated = matches!(
        pki_config.as_ref().map(OfflinePkiConfig::revocation),
        Some(RevocationPolicy::Unevaluated)
    );
    let tcb_unevaluated = matches!(
        pki_config.as_ref().and_then(OfflinePkiConfig::tcb),
        Some(TcbCollateralPolicy::AcceptUnevaluated)
    );
    let options = AttestVerifyOptions {
        policy: flags.pq.policy(),
        require_hpke,
        require_pki: flags.require_pki,
        min_tier: flags.min_tier.map(Into::into),
        pki_config,
    };
    Ok((options, revocation_unevaluated, tcb_unevaluated))
}

/// Fetches and verifies a remote attestation bundle over TLS 1.3-only `HTTPS`.
///
/// # Errors
/// Returns [`CliError`] if any URL, TLS, SPKI, nonce, schema, tier, freshness, PKI, or `Ed25519` check fails.
pub async fn run_attest(args: &AttestArgs) -> Result<(), CliError> {
    let (options, revocation_unevaluated, tcb_unevaluated) =
        build_attest_verify_options(&args.verify, args.verify.require_hpke)?;
    let bundle = fetch_and_verify_attestation_with_options(
        &args.url,
        args.verify.nonce.as_deref(),
        args.verify.ca_cert.as_deref(),
        args.verify.pin_spki.as_deref(),
        &options,
    )
    .await?;
    if revocation_unevaluated {
        eprintln!("revocation: unevaluated");
    }
    if tcb_unevaluated {
        eprintln!("tcb: unevaluated");
    }
    println!("{}", serde_json::to_string_pretty(&bundle)?);
    Ok(())
}

/// Executes `ballast request`: verifies attestation, sends a pinned TLS 1.3 inference request,
/// verifies the OAGS receipt, and prints verified output to stdout.
///
/// # Errors
/// Returns [`CliError`] if any argument, attestation, TLS, HPKE, streaming, or receipt check fails.
pub async fn run_request(args: &RequestArgs) -> Result<(), CliError> {
    run_request_common(args.endpoint, &args.common).await
}

/// Executes `ballast chat` (`ballast request --endpoint chat`).
///
/// # Errors
/// Returns [`CliError`] if any argument, attestation, TLS, HPKE, streaming, or receipt check fails.
pub async fn run_chat(args: &ChatArgs) -> Result<(), CliError> {
    run_request_common(CliEndpoint::Chat, &args.common).await
}

async fn run_request_common(
    endpoint: CliEndpoint,
    args: &RequestCommonArgs,
) -> Result<(), CliError> {
    let (attest_options, revocation_unevaluated, tcb_unevaluated) =
        build_attest_verify_options(&args.verify, !args.plaintext)?;
    if revocation_unevaluated {
        eprintln!("revocation: unevaluated");
    }
    if tcb_unevaluated {
        eprintln!("tcb: unevaluated");
    }
    let cfg = RequestConfig {
        url: &args.url,
        endpoint,
        model: args.model.as_deref(),
        prompt_file: args.prompt_file.as_deref(),
        system_file: args.system_file.as_deref(),
        prompt_stdin: args.prompt_stdin,
        body_file: args.body_file.as_deref(),
        max_tokens: args.max_tokens,
        stream: args.stream,
        grant_file: args.grant_file.as_deref(),
        plaintext: args.plaintext,
        verify_receipt: !args.no_verify_receipt,
        timeout_secs: args.timeout_secs,
        nonce: args.verify.nonce.as_deref(),
        ca_cert: args.verify.ca_cert.as_deref(),
        pin_spki: args.verify.pin_spki.as_deref(),
        require_hpke_flag: args.verify.require_hpke,
        attest_options,
    };
    execute_request(&cfg).await?;
    Ok(())
}

/// Runs `ballast client-proxy`: attests the remote Ballast server, binds a loopback-only
/// OpenAI-compatible HTTP sidecar, and serves until Ctrl-C (SIGINT) or SIGTERM.
///
/// # Errors
/// Returns [`CliError`] if startup validation, initial attestation, listener bind, or runtime fails.
pub async fn run_client_proxy(args: &ClientProxyArgs) -> Result<(), CliError> {
    let mut signals = ShutdownSignals::register()?;
    let (attest_options, collateral, revocation_unevaluated, tcb_unevaluated) =
        load_client_proxy_attest_inputs(&args.verify, !args.plaintext)?;
    if revocation_unevaluated {
        tracing::warn!("revocation: unevaluated");
        eprintln!("revocation: unevaluated");
    }
    if tcb_unevaluated {
        tracing::warn!("tcb: unevaluated");
        eprintln!("tcb: unevaluated");
    }
    if !(1..=11_534_336).contains(&args.max_request_bytes)
        || (args.plaintext
            && attest_options.policy.tls == ballast_crypto::tls::PqTlsPolicy::RequirePqL5)
    {
        return Err(CliError::InvalidArgument(
            "invalid request limit or plaintext policy",
        ));
    }
    let cfg = ClientProxyConfig {
        progressive: args.stream_mode == "progressive",
        max_bytes: args.max_request_bytes,
        listen: args.listen,
        upstream_url: args.upstream_url.clone(),
        client_auth_token_file: args.client_auth_token_file.clone(),
        grant_file: args.grant_file.clone(),
        grant_env_override: None,
        plaintext: args.plaintext,
        timeout_secs: args.timeout_secs,
        attest_refresh_secs: args.attest_refresh_secs,
        max_concurrency: args.max_concurrency,
        nonce: args.verify.nonce.clone(),
        pin_spki: args.verify.pin_spki.clone(),
        require_hpke_flag: args.verify.require_hpke,
        attest_options,
        collateral,
    };
    crate::client_proxy::run_client_proxy(cfg, async move { signals.recv().await }).await?;
    Ok(())
}

fn read_optional_attest_bytes(path: Option<&Path>) -> Result<Option<Vec<u8>>, CliError> {
    match path {
        Some(p) => read_file_capped(p, MAX_CLI_FILE_BYTES)
            .map(Some)
            .map_err(|err| AttestClientError::PkiInputIo(err.to_string()).into()),
        None => Ok(None),
    }
}

fn validate_pki_flag_conflicts(flags: &AttestVerificationFlags) -> Result<bool, CliError> {
    if flags.crl_pem.is_some() && flags.accept_unevaluated_revocation {
        return Err(AttestError::InvalidConfig(
            "--accept-unevaluated-revocation conflicts with --crl-pem".to_owned(),
        )
        .into());
    }
    let pcs_count = [
        flags.intel_tcb_info_json.is_some(),
        flags.intel_qe_identity_json.is_some(),
        flags.intel_tcb_signing_chain_pem.is_some(),
    ]
    .into_iter()
    .filter(|set| *set)
    .count();
    if pcs_count > 0 && flags.accept_unevaluated_tcb {
        return Err(AttestError::InvalidConfig(
            "--accept-unevaluated-tcb conflicts with the Intel PCS collateral files".to_owned(),
        )
        .into());
    }
    if pcs_count == 1 || pcs_count == 2 {
        return Err(AttestError::InvalidConfig(
            "Intel PCS collateral is partial: provide all three of --intel-tcb-info-json, --intel-qe-identity-json, and --intel-tcb-signing-chain-pem".to_owned(),
        )
        .into());
    }
    Ok(flags.amd_ark_pem.is_some()
        || flags.cpu_cert_chain_pem.is_some()
        || flags.intel_root_pem.is_some()
        || flags.gpu_root_pem.is_some()
        || flags.crl_pem.is_some()
        || pcs_count > 0
        || flags.policy_file.is_some()
        || flags.accept_unevaluated_revocation
        || flags.accept_unevaluated_tcb)
}

fn load_client_proxy_attest_inputs(
    flags: &AttestVerificationFlags,
    require_hpke: bool,
) -> Result<(AttestVerifyOptions, AttestCollateralBytes, bool, bool), CliError> {
    let ca_path = flags
        .ca_cert
        .as_deref()
        .ok_or(AttestClientError::MissingCaCert)?;
    let ca_cert_pem = read_file_capped(ca_path, MAX_CLI_FILE_BYTES)
        .map_err(|err| AttestClientError::CaCertIo(err.to_string()))?;
    let any_pki = validate_pki_flag_conflicts(flags)?;

    let (pki_config, pki_cert_pems, tcb_info, qe_identity) = if any_pki {
        let policy_path = flags.policy_file.as_deref().ok_or_else(|| {
            AttestError::InvalidConfig(
                "--policy-file is required when PKI verification is enabled".to_owned(),
            )
        })?;
        let policy_bytes = read_file_capped(policy_path, MAX_CLI_FILE_BYTES)
            .map_err(|err| AttestClientError::PkiInputIo(err.to_string()))?;
        let policy: TeePolicy = parse_json_no_duplicate_keys(&policy_bytes)?;
        let amd_ark = read_optional_attest_bytes(flags.amd_ark_pem.as_deref())?;
        let cpu_chain = read_optional_attest_bytes(flags.cpu_cert_chain_pem.as_deref())?;
        let intel_root = read_optional_attest_bytes(flags.intel_root_pem.as_deref())?;
        let gpu_root = read_optional_attest_bytes(flags.gpu_root_pem.as_deref())?;
        let crl = read_optional_attest_bytes(flags.crl_pem.as_deref())?;
        let tcb_info = read_optional_attest_bytes(flags.intel_tcb_info_json.as_deref())?;
        let qe_identity = read_optional_attest_bytes(flags.intel_qe_identity_json.as_deref())?;
        let tcb_signing_chain =
            read_optional_attest_bytes(flags.intel_tcb_signing_chain_pem.as_deref())?;

        let pki = OfflinePkiConfig::from_pem_with_pcs(
            PemInputs {
                amd_ark_pem: amd_ark.as_deref(),
                amd_cpu_chain_pem: cpu_chain.as_deref(),
                intel_root_pem: intel_root.as_deref(),
                gpu_root_pem: gpu_root.as_deref(),
                crl_pem: crl.as_deref(),
                accept_unevaluated_revocation: flags.accept_unevaluated_revocation,
            },
            PcsInputs {
                tcb_info_json: tcb_info.as_deref(),
                qe_identity_json: qe_identity.as_deref(),
                tcb_signing_chain_pem: tcb_signing_chain.as_deref(),
                accept_unevaluated_tcb: flags.accept_unevaluated_tcb,
            },
            policy,
        )?;
        let cert_pems = [amd_ark, cpu_chain, intel_root, gpu_root, tcb_signing_chain]
            .into_iter()
            .flatten()
            .collect();
        (Some(pki), cert_pems, tcb_info, qe_identity)
    } else {
        (None, Vec::new(), None, None)
    };

    let revocation_unevaluated = matches!(
        pki_config.as_ref().map(OfflinePkiConfig::revocation),
        Some(RevocationPolicy::Unevaluated)
    );
    let tcb_unevaluated = matches!(
        pki_config.as_ref().and_then(OfflinePkiConfig::tcb),
        Some(TcbCollateralPolicy::AcceptUnevaluated)
    );
    let options = AttestVerifyOptions {
        policy: flags.pq.policy(),
        require_hpke,
        require_pki: flags.require_pki,
        min_tier: flags.min_tier.map(Into::into),
        pki_config,
    };
    let collateral = AttestCollateralBytes {
        ca_cert_pem,
        pki_cert_pems,
        intel_tcb_info_json: tcb_info,
        intel_qe_identity_json: qe_identity,
    };
    Ok((options, collateral, revocation_unevaluated, tcb_unevaluated))
}

fn build_weight_source(
    args: &ServeArgs,
    tier: AssuranceTier,
    require_fips: bool,
) -> Result<WeightSource, CliError> {
    let any_kms = args.weight_kms_url.is_some()
        || args.weight_kms_ca_cert.is_some()
        || args.weight_kms_pin_spki.is_some();

    if any_kms {
        if tier == AssuranceTier::SovereignLocal {
            return Err(CliError::InvalidArgument(
                "--weight-kms-url is rejected on sovereign-local",
            ));
        }
        if args.weight_dek_file.is_some() {
            return Err(CliError::InvalidArgument(
                "--weight-kms-url and --weight-dek-file are mutually exclusive",
            ));
        }
        let (
            Some(kms_url),
            Some(kms_ca_path),
            Some(kms_pin),
            Some(archive_path),
            Some(ram_dir),
            Some(expected_sha256),
        ) = (
            args.weight_kms_url.as_ref(),
            args.weight_kms_ca_cert.as_ref(),
            args.weight_kms_pin_spki.as_ref(),
            args.sealed_weights_archive.as_ref(),
            args.ram_weights_dir.as_ref(),
            args.expected_weight_sha256.as_ref(),
        )
        else {
            return Err(CliError::InvalidArgument(
                "--weight-kms-url requires --weight-kms-ca-cert, --weight-kms-pin-spki, --sealed-weights-archive, --ram-weights-dir, and --expected-weight-sha256",
            ));
        };
        if args.weights_path.is_some() {
            return Err(CliError::InvalidArgument(
                "--weights-path cannot be combined with KMS sealed-weights flags",
            ));
        }
        let ca_cert_pem = read_file_capped(kms_ca_path, MAX_CLI_FILE_BYTES)?;
        let kms = KmsConfig::new(kms_url.clone(), ca_cert_pem, kms_pin.clone(), require_fips);
        kms.validate()?;
        return Ok(WeightSource::KmsSealedRamArchive {
            archive_path: archive_path.clone(),
            ram_dir: ram_dir.clone(),
            expected_sha256: expected_sha256.clone(),
            kms,
        });
    }

    let any_sealed = args.sealed_weights_archive.is_some()
        || args.ram_weights_dir.is_some()
        || args.weight_dek_file.is_some();

    if any_sealed {
        let (Some(archive_path), Some(ram_dir), Some(dek_path)) = (
            args.sealed_weights_archive.as_ref(),
            args.ram_weights_dir.as_ref(),
            args.weight_dek_file.as_ref(),
        ) else {
            return Err(CliError::InvalidArgument(
                "--sealed-weights-archive, --ram-weights-dir, and --weight-dek-file must all be set together",
            ));
        };
        let Some(expected_sha256) = args.expected_weight_sha256.as_ref() else {
            return Err(CliError::InvalidArgument(
                "--expected-weight-sha256 is required with sealed weights",
            ));
        };
        if args.weights_path.is_some() {
            return Err(CliError::InvalidArgument(
                "--weights-path cannot be combined with sealed-weights flags",
            ));
        }
        return Ok(WeightSource::SealedRamArchive {
            archive_path: archive_path.clone(),
            ram_dir: ram_dir.clone(),
            dek_path: dek_path.clone(),
            expected_sha256: expected_sha256.clone(),
        });
    }

    let path = args.weights_path.clone().ok_or(CliError::InvalidArgument(
        "specify --weights-path or all sealed-weights flags",
    ))?;
    Ok(WeightSource::LocalDir {
        path,
        expected_sha256: args.expected_weight_sha256.clone(),
    })
}

fn build_sink_config(
    url: Option<&str>,
    ca_cert: Option<&PathBuf>,
    pin_spki: Option<&str>,
    require_fips: bool,
    missing_url_msg: &'static str,
    missing_ca_msg: &'static str,
) -> Result<Option<SinkConfig>, CliError> {
    match url {
        None => {
            if ca_cert.is_some() || pin_spki.is_some() {
                return Err(CliError::InvalidArgument(missing_url_msg));
            }
            Ok(None)
        }
        Some(url) => {
            let ca_path = ca_cert.ok_or(CliError::InvalidArgument(missing_ca_msg))?;
            let ca_cert_pem = read_file_capped(ca_path, MAX_CLI_FILE_BYTES)?;
            let cfg = SinkConfig::new(
                url.to_owned(),
                ca_cert_pem,
                pin_spki.map(str::to_owned),
                require_fips,
            );
            cfg.validate()?;
            Ok(Some(cfg))
        }
    }
}

fn build_trusted_issuers_and_validate_reload_files(
    args: &ServeArgs,
) -> Result<HashMap<String, [u8; 32]>, CliError> {
    let mut trusted_issuers = HashMap::new();
    if let Some(keys_path) = args.oags_issuer_keys_file.as_deref() {
        if args.oags_issuer_id.is_some() || args.oags_issuer_pubkey.is_some() {
            return Err(CliError::InvalidArgument(
                "--oags-issuer-keys-file cannot be combined with --oags-issuer-id or --oags-issuer-pubkey",
            ));
        }
        let _ = IssuerKeyring::load_from_file(keys_path).map_err(ProxyError::from)?;
    } else {
        let (Some(issuer_id), Some(issuer_pubkey_b64)) = (
            args.oags_issuer_id.as_deref(),
            args.oags_issuer_pubkey.as_deref(),
        ) else {
            return Err(CliError::InvalidArgument(
                "specify either --oags-issuer-keys-file or both --oags-issuer-id and --oags-issuer-pubkey",
            ));
        };
        if issuer_id.trim().is_empty() {
            return Err(CliError::InvalidArgument(
                "--oags-issuer-id must not be empty",
            ));
        }
        let issuer_pubkey = parse_strict_ed25519_verifying_key_base64(issuer_pubkey_b64.trim())?;
        trusted_issuers.insert(issuer_id.to_owned(), issuer_pubkey);
    }
    if let Some(revoked_path) = args.revoked_grants_file.as_deref() {
        let _ = RevocationSet::load_from_file(revoked_path).map_err(ProxyError::from)?;
    }
    Ok(trusted_issuers)
}

/// Parses `--lora-adapter <adapter_id>=<weights_dir>:<expected_sha256>`.
///
/// Splits on the first `=` into `(adapter_id, rhs)` and on the last `:` of `rhs` into
/// `(weights_dir, expected_sha256)`.
pub(crate) fn parse_lora_adapter_spec(
    spec: &str,
    base_model_id: &str,
) -> Result<(String, PathBuf, String), CliError> {
    let Some((adapter_id, rhs)) = spec.split_once('=') else {
        return Err(CliError::InvalidArgument(
            "--lora-adapter must have form <adapter_id>=<weights_dir>:<expected_sha256>",
        ));
    };
    let Some((weights_dir, expected_sha256)) = rhs.rsplit_once(':') else {
        return Err(CliError::InvalidArgument(
            "--lora-adapter must have form <adapter_id>=<weights_dir>:<expected_sha256>",
        ));
    };
    if adapter_id.is_empty() || weights_dir.is_empty() || expected_sha256.is_empty() {
        return Err(CliError::InvalidArgument(
            "--lora-adapter components must not be empty",
        ));
    }
    validate_adapter_id(adapter_id)?;
    if adapter_id == base_model_id {
        return Err(CliError::InvalidArgument(
            "--lora-adapter adapter_id must not equal --model-id",
        ));
    }
    if !is_valid_sha256_hex(expected_sha256) {
        return Err(CliError::InvalidArgument(
            "--lora-adapter expected_sha256 must be 64 lowercase hex characters",
        ));
    }
    Ok((
        adapter_id.to_owned(),
        PathBuf::from(weights_dir),
        expected_sha256.to_owned(),
    ))
}

fn parse_lora_adapters(
    specs: &[String],
    base_model_id: &str,
) -> Result<Vec<(String, PathBuf, String)>, CliError> {
    if specs.len() > MAX_LORA_ADAPTERS {
        return Err(CliError::InvalidArgument(
            "at most 32 --lora-adapter flags are permitted",
        ));
    }
    let mut parsed = Vec::with_capacity(specs.len());
    let mut seen = HashSet::with_capacity(specs.len());
    for spec in specs {
        let (adapter_id, weights_dir, expected_sha256) =
            parse_lora_adapter_spec(spec, base_model_id)?;
        if !seen.insert(adapter_id.clone()) {
            return Err(CliError::InvalidArgument(
                "duplicate adapter_id in --lora-adapter flags",
            ));
        }
        parsed.push((adapter_id, weights_dir, expected_sha256));
    }
    Ok(parsed)
}

fn configure_sealed_lora(args: &ServeArgs, cfg: &mut ProxyConfig) -> Result<(), CliError> {
    if args.sealed_lora_adapters.is_empty() {
        return Ok(());
    }
    if cfg.assurance_tier == AssuranceTier::SovereignLocal
        || args.hpke_policy.as_deref() == Some("require-pq")
    {
        return Err(CliError::InvalidArgument(
            "sealed adapters require a confidential tier and classical KMS wrapping",
        ));
    }
    let (Some(url), Some(ca), Some(pin)) = (
        &args.lora_kms_url,
        &args.lora_kms_ca_cert,
        &args.lora_kms_pin_spki,
    ) else {
        return Err(CliError::InvalidArgument(
            "sealed adapters require --lora-kms-url, --lora-kms-ca-cert and --lora-kms-pin-spki",
        ));
    };
    cfg.lora_kms = Some(KmsConfig::new(
        url.clone(),
        read_file_capped(ca, MAX_CLI_FILE_BYTES)?,
        pin.clone(),
        true,
    ));
    for spec in &args.sealed_lora_adapters {
        let invalid = || CliError::InvalidArgument("invalid --sealed-lora-adapter");
        let (id, fields) = spec.split_once('=').ok_or_else(invalid)?;
        let parts = fields.split(':').collect::<Vec<_>>();
        let [archive, ram, archive_hash, weights, policy] = parts.as_slice() else {
            return Err(invalid());
        };
        if parts.contains(&"") {
            return Err(invalid());
        }
        cfg.sealed_lora_adapters
            .push(ballast_proxy::SealedLoraAdapter {
                adapter_id: id.into(),
                archive_path: archive.into(),
                ram_dir: ram.into(),
                archive_sha256: (*archive_hash).into(),
                expected_sha256: (*weights).into(),
                tee_policy_sha256: (*policy).into(),
            });
    }
    Ok(())
}
fn configure_listener(args: &ServeArgs, proxy_cfg: &mut ProxyConfig) -> Result<(), CliError> {
    if args.allow_plaintext && args.pq_tls_policy == "require-pq-l5" {
        return Err(CliError::InvalidArgument(
            "plaintext conflicts with require-pq-l5",
        ));
    }
    proxy_cfg.tls_policy = tls_policy(&args.pq_tls_policy);
    proxy_cfg.hybrid_signing = args.hybrid_signing;
    proxy_cfg.max_request_body_bytes = args.max_request_bytes;
    proxy_cfg.hpke_policy = args.hpke_policy.as_deref().map(|p| {
        if p == "require-pq" {
            ballast_crypto::hpke_pq::HpkePolicy::RequirePq
        } else {
            ballast_crypto::hpke_pq::HpkePolicy::PreferPq
        }
    });
    proxy_cfg.probe_listen = args.probe_listen;
    proxy_cfg.shutdown_drain_secs = args.shutdown_drain_secs;
    proxy_cfg.upstream_health_grace_secs = args.upstream_health_grace_secs;
    proxy_cfg.http2 = args.http2;
    proxy_cfg.upstream_cb_failures = args.upstream_cb_failures;
    proxy_cfg.upstream_cb_cooldown_secs = args.upstream_cb_cooldown_secs;
    proxy_cfg.tenant_rpm = args.tenant_rpm;
    proxy_cfg.tenant_tpm = args.tenant_tpm;
    proxy_cfg.tenant_max_concurrency = args.tenant_max_concurrency;
    proxy_cfg.client_ca_file.clone_from(&args.client_ca_file);
    proxy_cfg.client_crl_file.clone_from(&args.client_crl_file);
    proxy_cfg
        .restriction_snapshot_file
        .clone_from(&args.restriction_snapshot_file);
    if let (Some(path), Some(key)) = (
        &args.restriction_clearance_file,
        &args.restriction_clearance_key,
    ) {
        proxy_cfg.restriction_clearance = Some((
            path.clone(),
            ballast_crypto::parse_strict_ed25519_verifying_key_base64(key)?,
        ));
    }
    Ok(())
}
pub(crate) fn build_proxy_config(args: &ServeArgs) -> Result<ProxyConfig, CliError> {
    let tier: AssuranceTier = args.assurance_tier.into();
    let backend: BackendKind = args.backend.into();
    let require_fips = args.require_fips || tier != AssuranceTier::SovereignLocal;
    let weight_source = build_weight_source(args, tier, require_fips)?;
    let parsed_adapters = parse_lora_adapters(&args.lora_adapters, &args.model_id)?;

    let hpke_mode = if tier != AssuranceTier::SovereignLocal || args.require_hpke {
        HpkeMode::Required
    } else if args.enable_hpke {
        HpkeMode::Optional
    } else {
        HpkeMode::Disabled
    };

    let trusted_issuers = build_trusted_issuers_and_validate_reload_files(args)?;

    let endpoint = match (&args.upstream_uds, args.upstream_loopback) {
        (Some(path), None) => BackendEndpoint::UnixSocket(path.clone()),
        (None, Some(addr)) => BackendEndpoint::LoopbackTcp(addr),
        _ => {
            return Err(CliError::InvalidArgument(
                "specify exactly one of --upstream-uds or --upstream-loopback",
            ))
        }
    };

    let oips_export = build_sink_config(
        args.oips_export_url.as_deref(),
        args.oips_ca_cert.as_ref(),
        args.oips_pin_spki.as_deref(),
        require_fips,
        "--oips-ca-cert and --oips-pin-spki require --oips-export-url",
        "--oips-export-url requires --oips-ca-cert",
    )?;
    if args.oags_receipt_export_url.is_some() && args.receipt_log_dir.is_none() {
        return Err(CliError::InvalidArgument(
            "--oags-receipt-export-url requires --receipt-log-dir",
        ));
    }
    let oags_receipt_export = build_sink_config(
        args.oags_receipt_export_url.as_deref(),
        args.oags_receipt_ca_cert.as_ref(),
        args.oags_receipt_pin_spki.as_deref(),
        require_fips,
        "--oags-receipt-ca-cert and --oags-receipt-pin-spki require --oags-receipt-export-url",
        "--oags-receipt-export-url requires --oags-receipt-ca-cert",
    )?;

    reject_non_gpu_pki_flags(args, tier)?;
    let cert_pem = read_regular_file_zeroizing(&args.tls_cert, MAX_TLS_PEM_BYTES)?.to_vec();
    let key_pem = SecretBytes::new(
        read_private_0600_file_zeroizing(&args.tls_key, MAX_TLS_PEM_BYTES)?.to_vec(),
    );

    let fallback_weights_dir = args.weights_path.clone().unwrap_or_default();
    let mut proxy_cfg = ProxyConfig::sovereign_local(
        backend,
        endpoint,
        args.model_id.clone(),
        trusted_issuers,
        fallback_weights_dir,
        cert_pem,
        key_pem,
    );
    proxy_cfg.tls_cert_path = Some(args.tls_cert.clone());
    proxy_cfg.tls_key_path = Some(args.tls_key.clone());
    proxy_cfg
        .oags_issuer_keys_file
        .clone_from(&args.oags_issuer_keys_file);
    proxy_cfg
        .revoked_grants_file
        .clone_from(&args.revoked_grants_file);
    proxy_cfg.fail_closed_on_reload_error = args.fail_closed_on_reload_error;
    proxy_cfg.assurance_tier = tier;
    proxy_cfg.allow_loopback_upstream = args.allow_loopback_upstream;
    proxy_cfg.weight_source = Some(weight_source);
    configure_sealed_lora(args, &mut proxy_cfg)?;
    proxy_cfg.hpke_mode = hpke_mode;
    configure_listener(args, &mut proxy_cfg)?;
    proxy_cfg
        .expected_weights_sha256
        .clone_from(&args.expected_weight_sha256);
    proxy_cfg.require_fips = require_fips;
    proxy_cfg.max_concurrency = args.max_concurrency;
    proxy_cfg.receipt_log_dir.clone_from(&args.receipt_log_dir);
    proxy_cfg.receipt_segment_max_bytes = args.receipt_segment_max_bytes;
    proxy_cfg.oips_export = oips_export;
    proxy_cfg.oags_receipt_export = oags_receipt_export;
    proxy_cfg.embeddings_enabled = args.enable_embeddings;
    if let Some(token_path) = args.metrics_token_file.as_deref() {
        proxy_cfg.metrics_bearer_token = Some(read_metrics_token_file(token_path)?);
    }
    proxy_cfg
        .gpu_attest_socket
        .clone_from(&args.gpu_attest_socket);
    proxy_cfg.gpu_pki_config = load_gpu_pki_if_needed(args, tier)?;
    for (adapter_id, weights_dir, expected_sha256) in parsed_adapters {
        proxy_cfg.add_lora_adapter(adapter_id, weights_dir, expected_sha256);
    }

    Ok(proxy_cfg)
}

fn load_gpu_pki_if_needed(
    args: &ServeArgs,
    tier: AssuranceTier,
) -> Result<Option<OfflinePkiConfig>, CliError> {
    if tier != AssuranceTier::ConfidentialGpu {
        return Ok(None);
    }
    Ok(load_offline_pki_config(&PkiCliInputs {
        amd_ark_pem: args.amd_ark_pem.as_deref(),
        cpu_cert_chain_pem: args.cpu_cert_chain_pem.as_deref(),
        intel_root_pem: args.intel_root_pem.as_deref(),
        gpu_root_pem: args.gpu_root_pem.as_deref(),
        crl_pem: args.crl_pem.as_deref(),
        intel_tcb_info_json: args.intel_tcb_info_json.as_deref(),
        intel_qe_identity_json: args.intel_qe_identity_json.as_deref(),
        intel_tcb_signing_chain_pem: args.intel_tcb_signing_chain_pem.as_deref(),
        policy_file: args.policy_file.as_deref(),
        accept_unevaluated_revocation: args.accept_unevaluated_revocation,
        accept_unevaluated_tcb: args.accept_unevaluated_tcb,
    })?)
}

fn reject_non_gpu_pki_flags(args: &ServeArgs, tier: AssuranceTier) -> Result<(), CliError> {
    if tier == AssuranceTier::ConfidentialGpu {
        return Ok(());
    }
    for (present, flag) in [
        (args.gpu_attest_socket.is_some(), "--gpu-attest-socket"),
        (args.gpu_root_pem.is_some(), "--gpu-root-pem"),
        (args.amd_ark_pem.is_some(), "--amd-ark-pem"),
        (args.cpu_cert_chain_pem.is_some(), "--cpu-cert-chain-pem"),
        (args.intel_root_pem.is_some(), "--intel-root-pem"),
        (args.crl_pem.is_some(), "--crl-pem"),
        (args.intel_tcb_info_json.is_some(), "--intel-tcb-info-json"),
        (
            args.intel_qe_identity_json.is_some(),
            "--intel-qe-identity-json",
        ),
        (
            args.intel_tcb_signing_chain_pem.is_some(),
            "--intel-tcb-signing-chain-pem",
        ),
        (args.policy_file.is_some(), "--policy-file"),
        (
            args.accept_unevaluated_revocation,
            "--accept-unevaluated-revocation",
        ),
        (args.accept_unevaluated_tcb, "--accept-unevaluated-tcb"),
    ] {
        if present {
            return Err(CliError::Attest(AttestError::InvalidConfig(format!(
                "{flag} is only valid with --assurance-tier confidential-gpu (selected tier: {:?})",
                args.assurance_tier
            ))));
        }
    }
    Ok(())
}

/// Builds and validates [`ProxyState`] fail-closed from [`ServeArgs`].
///
/// # Errors
/// Returns [`CliError`] if any argument, endpoint, TLS/FIPS check, weight digest,
/// or assurance-tier startup check fails.
#[cfg(test)]
pub fn build_proxy_state(args: &ServeArgs) -> Result<Arc<ProxyState>, CliError> {
    let proxy_cfg = build_proxy_config(args)?;
    Ok(Arc::new(ProxyState::new(proxy_cfg)?))
}

/// Runs `ballast serve`: validates posture, verifies the upstream model, binds TLS 1.3,
/// and serves until Ctrl-C (SIGINT).
///
/// # Errors
/// Returns [`CliError`] on startup validation, upstream model verification, listener bind, or
/// server runtime failure.
pub async fn run_serve(args: &ServeArgs) -> Result<(), CliError> {
    let mut signals = ShutdownSignals::register()?;

    #[cfg(unix)]
    if let Some(plan) = build_spawn_plan(args)? {
        let proxy_cfg = build_proxy_config(args)?;
        let env_lookup = |name: &str| std::env::var_os(name);
        Box::pin(supervisor::run_supervised_serve(
            proxy_cfg,
            &plan,
            args.listen,
            &mut signals,
            &env_lookup,
        ))
        .await?;
        return Ok(());
    }
    #[cfg(not(unix))]
    reject_spawn_flags(args)?;

    #[cfg(unix)]
    let sighup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())?;

    let proxy_cfg = build_proxy_config(args)?;
    let mut state = ProxyState::new(proxy_cfg)?;
    state.spawn_configured_exporters()?;
    let state = Arc::new(state);
    if args.assurance_tier == CliAssuranceTier::ConfidentialGpu
        && args.accept_unevaluated_revocation
    {
        tracing::warn!("revocation: unevaluated");
        eprintln!("revocation: unevaluated");
    }
    if args.assurance_tier == CliAssuranceTier::ConfidentialGpu && args.accept_unevaluated_tcb {
        tracing::warn!("tcb: unevaluated");
        eprintln!("tcb: unevaluated");
    }
    let verified = tokio::select! {
        biased;
        () = signals.recv() => return Ok(()),
        result = verify_upstream_model(&state) => result,
    };
    verified?;

    let listener = TcpListener::bind(args.listen).await?;
    let bound_addr = listener.local_addr()?;
    tracing::info!(
        listen = %bound_addr,
        audience = %state.audience(),
        "ballast TLS 1.3 inference perimeter listening"
    );

    #[cfg(unix)]
    let reload_handle = supervisor::spawn_sighup_reloader(Arc::clone(&state), sighup);
    let serve_result = serve_tls(listener, state, async move { signals.recv().await }).await;
    #[cfg(unix)]
    reload_handle.abort();
    serve_result?;
    Ok(())
}

/// Validates the `--spawn-*` flags. Returns `None` when no backend supervision was requested.
///
/// # Errors
/// Returns [`CliError::InvalidArgument`] when supervision is requested on a confidential tier,
/// when a dependent flag is given without `--spawn-bin`, when an environment name is denied, when a
/// placeholder has no configured endpoint, or when the readiness timeout is out of range.
#[cfg(unix)]
pub(crate) fn build_spawn_plan(args: &ServeArgs) -> Result<Option<SpawnPlan>, CliError> {
    let dependent_flag = !args.spawn_arg.is_empty()
        || !args.spawn_env.is_empty()
        || args.spawn_ready_timeout_secs.is_some();
    if args.spawn_bin.is_none() && !dependent_flag {
        return Ok(None);
    }
    if args.assurance_tier != CliAssuranceTier::SovereignLocal {
        return Err(CliError::InvalidArgument(
            "--spawn-* flags are only permitted with --assurance-tier sovereign-local",
        ));
    }
    let bin = args.spawn_bin.clone().ok_or(CliError::InvalidArgument(
        "--spawn-arg, --spawn-env, and --spawn-ready-timeout-secs require --spawn-bin",
    ))?;
    for name in &args.spawn_env {
        supervisor::validate_env_name(name)?;
    }
    supervisor::validate_placeholder_availability_with_lora(
        &args.spawn_arg,
        args.upstream_uds.is_some(),
        args.upstream_loopback.is_some(),
        !args.lora_adapters.is_empty(),
    )?;
    let secs = args
        .spawn_ready_timeout_secs
        .unwrap_or(supervisor::DEFAULT_READY_TIMEOUT_SECS);
    if !(1..=supervisor::MAX_READY_TIMEOUT_SECS).contains(&secs) {
        return Err(CliError::InvalidArgument(
            "--spawn-ready-timeout-secs must be between 1 and 600",
        ));
    }
    Ok(Some(SpawnPlan {
        bin,
        args: args.spawn_arg.clone(),
        env_names: args.spawn_env.clone(),
        ready_timeout: Duration::from_secs(secs),
    }))
}

#[cfg(not(unix))]
fn reject_spawn_flags(args: &ServeArgs) -> Result<(), CliError> {
    if args.spawn_bin.is_some()
        || !args.spawn_arg.is_empty()
        || !args.spawn_env.is_empty()
        || args.spawn_ready_timeout_secs.is_some()
    {
        return Err(CliError::InvalidArgument(
            "--spawn-* flags require a Unix platform",
        ));
    }
    Ok(())
}

fn reject_existing_symlink(path: &Path) -> Result<(), CliError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Err(CliError::InvalidArgument("refusing to write to a symlink"))
        }
        Ok(_) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err.into()),
    }
}

fn write_secret_file(path: &Path, bytes: &[u8]) -> Result<(), CliError> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);

    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }

    let mut file = options.open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

/// Builds `sovereign-local` serve arguments with the shared test certificate and a fresh issuer.
#[cfg(test)]
pub(crate) fn sovereign_local_test_args(
    listen: SocketAddr,
    upstream_uds: Option<PathBuf>,
    upstream_loopback: Option<SocketAddr>,
    weights_path: PathBuf,
    model_id: &str,
) -> Result<ServeArgs, Box<dyn std::error::Error>> {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../ballast-crypto/tests/fixtures");
    let tls_key = if let Some(parent) = weights_path.parent() {
        let key_copy = parent.join("test-leaf-key.pem");
        if !key_copy.exists() {
            std::fs::copy(fixtures.join("test-leaf-key.pem"), &key_copy)?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&key_copy, std::fs::Permissions::from_mode(0o600))?;
        }
        key_copy
    } else {
        fixtures.join("test-leaf-key.pem")
    };
    let issuer = Ed25519Keypair::generate()?;
    Ok(ServeArgs {
        listen,
        tls_cert: fixtures.join("test-leaf-cert.pem"),
        tls_key,
        backend: CliBackendKind::Vllm,
        allow_loopback_upstream: upstream_loopback.is_some(),
        upstream_uds,
        upstream_loopback,
        model_id: model_id.to_owned(),
        weights_path: Some(weights_path),
        expected_weight_sha256: None,
        probe_listen: None,
        client_ca_file: None,
        client_crl_file: None,
        restriction_snapshot_file: None,
        restriction_clearance_file: None,
        restriction_clearance_key: None,
        hybrid_signing: false,
        allow_plaintext: false,
        max_request_bytes: 1_048_576,
        pq_tls_policy: "prefer-pq".into(),
        hpke_policy: None,
        shutdown_drain_secs: 60,
        upstream_health_grace_secs: 15,
        config: None,
        http2: false,
        upstream_cb_failures: 0,
        upstream_cb_cooldown_secs: 15,
        tenant_rpm: 0,
        tenant_tpm: 0,
        tenant_max_concurrency: 0,
        lora_adapters: Vec::new(),
        sealed_lora_adapters: Vec::new(),
        lora_kms_url: None,
        lora_kms_ca_cert: None,
        lora_kms_pin_spki: None,
        assurance_tier: CliAssuranceTier::SovereignLocal,
        require_fips: false,
        enable_hpke: false,
        require_hpke: false,
        sealed_weights_archive: None,
        ram_weights_dir: None,
        weight_dek_file: None,
        weight_kms_url: None,
        weight_kms_ca_cert: None,
        weight_kms_pin_spki: None,
        oags_issuer_id: Some("oags-issuer-1".to_owned()),
        oags_issuer_pubkey: Some(issuer.verifying_key_base64()),
        oags_issuer_keys_file: None,
        revoked_grants_file: None,
        fail_closed_on_reload_error: false,
        max_concurrency: DEFAULT_MAX_CONCURRENCY,
        receipt_log_dir: None,
        receipt_segment_max_bytes: ProxyConfig::DEFAULT_RECEIPT_SEGMENT_MAX_BYTES,
        oips_export_url: None,
        oips_ca_cert: None,
        oips_pin_spki: None,
        oags_receipt_export_url: None,
        oags_receipt_ca_cert: None,
        oags_receipt_pin_spki: None,
        gpu_attest_socket: None,
        gpu_root_pem: None,
        amd_ark_pem: None,
        cpu_cert_chain_pem: None,
        intel_root_pem: None,
        crl_pem: None,
        intel_tcb_info_json: None,
        intel_qe_identity_json: None,
        intel_tcb_signing_chain_pem: None,
        policy_file: None,
        accept_unevaluated_revocation: false,
        accept_unevaluated_tcb: false,
        enable_embeddings: false,
        metrics_token_file: None,
        spawn_bin: None,
        spawn_arg: Vec::new(),
        spawn_env: Vec::new(),
        spawn_ready_timeout_secs: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ballast_core::schema::{InferenceReceiptPayloadV1, RECEIPT_SCHEMA_VERSION};
    use ballast_crypto::receipt::sign_receipt;
    use std::error::Error;
    use std::net::{IpAddr, Ipv4Addr};

    fn test_fixtures_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../ballast-crypto/tests/fixtures")
    }

    #[test]
    fn keygen_writes_0600_pkcs8_and_matching_verifying_key() -> Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let pkcs8_path = tmp.path().join("instance.pkcs8");
        let pubkey_path = tmp.path().join("instance.pub");

        let args = KeygenArgs {
            out_pkcs8: pkcs8_path.clone(),
            out_pubkey: Some(pubkey_path.clone()),
        };
        run_keygen(&args)?;

        let pkcs8_bytes = std::fs::read(&pkcs8_path)?;
        let loaded = Ed25519Keypair::from_pkcs8_bytes(&pkcs8_bytes)?;
        let pubkey_str = std::fs::read_to_string(&pubkey_path)?;
        assert_eq!(pubkey_str, loaded.verifying_key_base64());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&pkcs8_path)?.permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Re-running keygen against an existing --out-pkcs8 must fail closed and preserve original bytes.
        let overwrite_err = run_keygen(&args);
        assert!(matches!(
            overwrite_err,
            Err(CliError::Io(ref err)) if err.kind() == std::io::ErrorKind::AlreadyExists
        ));
        assert_eq!(std::fs::read(&pkcs8_path)?, pkcs8_bytes);
        Ok(())
    }

    #[test]
    fn verify_weights_supports_measured_pinned_and_rejects_mismatch() -> Result<(), Box<dyn Error>>
    {
        let tmp = tempfile::tempdir()?;
        std::fs::write(tmp.path().join("weights.bin"), b"deterministic-weights")?;

        run_verify_weights(&VerifyWeightsArgs {
            path: tmp.path().to_path_buf(),
            expected_sha256: None,
        })?;

        let measured = verify_weights_path(tmp.path(), None)?;
        run_verify_weights(&VerifyWeightsArgs {
            path: tmp.path().to_path_buf(),
            expected_sha256: Some(measured.manifest_sha256().to_owned()),
        })?;

        let bad_err = run_verify_weights(&VerifyWeightsArgs {
            path: tmp.path().to_path_buf(),
            expected_sha256: Some("0".repeat(64)),
        });
        assert!(matches!(
            bad_err,
            Err(CliError::Crypto(CryptoError::WeightsDigestMismatch))
        ));
        Ok(())
    }

    #[test]
    fn verify_receipt_accepts_valid_and_rejects_tamper_or_wrong_key() -> Result<(), Box<dyn Error>>
    {
        let tmp = tempfile::tempdir()?;
        let kp = Ed25519Keypair::generate()?;
        let other = Ed25519Keypair::generate()?;

        let payload = InferenceReceiptPayloadV1 {
            schema_version: RECEIPT_SCHEMA_VERSION.to_owned(),
            seq: 1,
            prev_receipt_sha256: None,
            receipt_id: "rcp_1".to_owned(),
            request_id: "req_1".to_owned(),
            grant_id: "grt_1".to_owned(),
            tenant_id_hmac: "a".repeat(64),
            model_id: "meta-llama-3-8b".to_owned(),
            weight_verification: WeightVerificationMode::PinnedLocalDir,
            model_manifest_sha256: "b".repeat(64),
            assurance_tier: AssuranceTier::SovereignLocal,
            fips_mode: false,
            reserved_tokens: 1024,
            prompt_tokens: Some(128),
            completion_tokens: Some(64),
            outcome: ReceiptOutcome::Succeeded,
            response_envelope_sha256: None,
            issued_at_unix: 1_765_200_000,
            adapter_manifest_sha256: None,
        };
        let sig = sign_receipt(&kp, &payload)?;
        let receipt = payload.into_signed(sig);

        let receipt_path = tmp.path().join("receipt.json");
        std::fs::write(&receipt_path, serde_json::to_vec_pretty(&receipt)?)?;

        run_verify_receipt(&VerifyReceiptArgs {
            boot_bundle: None,
            receipt: receipt_path.clone(),
            pubkey: kp.verifying_key_base64(),
        })?;

        let wrong_key_err = run_verify_receipt(&VerifyReceiptArgs {
            boot_bundle: None,
            receipt: receipt_path,
            pubkey: other.verifying_key_base64(),
        });
        assert!(matches!(
            wrong_key_err,
            Err(CliError::Crypto(CryptoError::SignatureInvalid))
        ));

        let mut tampered = receipt;
        tampered.reserved_tokens = 2048;
        let tampered_path = tmp.path().join("tampered.json");
        std::fs::write(&tampered_path, serde_json::to_vec_pretty(&tampered)?)?;
        let tamper_err = run_verify_receipt(&VerifyReceiptArgs {
            boot_bundle: None,
            receipt: tampered_path,
            pubkey: kp.verifying_key_base64(),
        });
        assert!(matches!(
            tamper_err,
            Err(CliError::Crypto(CryptoError::SignatureInvalid))
        ));

        let oversized_path = tmp.path().join("oversized.json");
        std::fs::write(&oversized_path, vec![b' '; 1_048_577])?;
        let oversized_err = run_verify_receipt(&VerifyReceiptArgs {
            boot_bundle: None,
            receipt: oversized_path,
            pubkey: kp.verifying_key_base64(),
        });
        assert!(matches!(
            oversized_err,
            Err(CliError::Io(ref err)) if err.kind() == std::io::ErrorKind::InvalidData
        ));

        Ok(())
    }

    #[cfg(unix)]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn serve_preflight_rejects_confidential_tiers_fail_closed_and_prepares_sovereign_local(
    ) -> Result<(), Box<dyn Error>> {
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::net::UnixListener;

        let tmp = tempfile::tempdir()?;
        let sock_dir = tmp.path().join("run");
        std::fs::create_dir(&sock_dir)?;
        std::fs::set_permissions(&sock_dir, std::fs::Permissions::from_mode(0o700))?;
        let sock_path = sock_dir.join("backend.sock");
        let _listener = UnixListener::bind(&sock_path)?;
        std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600))?;

        let weights_dir = tmp.path().join("weights");
        std::fs::create_dir(&weights_dir)?;
        std::fs::write(weights_dir.join("model.safetensors"), b"weights")?;

        let issuer = Ed25519Keypair::generate()?;
        let fixtures = test_fixtures_dir();
        let tls_key = tmp.path().join("leaf.key");
        std::fs::copy(fixtures.join("test-leaf-key.pem"), &tls_key)?;
        std::fs::set_permissions(&tls_key, std::fs::Permissions::from_mode(0o600))?;

        let make_args = |tier: CliAssuranceTier| ServeArgs {
            listen: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8443),
            tls_cert: fixtures.join("test-leaf-cert.pem"),
            tls_key: tls_key.clone(),
            backend: CliBackendKind::Vllm,
            upstream_uds: Some(sock_path.clone()),
            upstream_loopback: None,
            allow_loopback_upstream: false,
            model_id: "meta-llama-3-8b".to_owned(),
            weights_path: Some(weights_dir.clone()),
            expected_weight_sha256: None,
            probe_listen: None,
            client_ca_file: None,
            client_crl_file: None,
            restriction_snapshot_file: None,
            restriction_clearance_file: None,
            restriction_clearance_key: None,
            hybrid_signing: false,
            allow_plaintext: false,
            max_request_bytes: 1_048_576,
            pq_tls_policy: "prefer-pq".into(),
            hpke_policy: None,
            shutdown_drain_secs: 60,
            upstream_health_grace_secs: 15,
            config: None,
            http2: false,
            upstream_cb_failures: 0,
            upstream_cb_cooldown_secs: 15,
            tenant_rpm: 0,
            tenant_tpm: 0,
            tenant_max_concurrency: 0,
            lora_adapters: Vec::new(),
            sealed_lora_adapters: Vec::new(),
            lora_kms_url: None,
            lora_kms_ca_cert: None,
            lora_kms_pin_spki: None,
            assurance_tier: tier,
            require_fips: false,
            enable_hpke: false,
            require_hpke: false,
            sealed_weights_archive: None,
            ram_weights_dir: None,
            weight_dek_file: None,
            weight_kms_url: None,
            weight_kms_ca_cert: None,
            weight_kms_pin_spki: None,
            oags_issuer_id: Some("oags-issuer-1".to_owned()),
            oags_issuer_pubkey: Some(issuer.verifying_key_base64()),
            oags_issuer_keys_file: None,
            revoked_grants_file: None,
            fail_closed_on_reload_error: false,
            max_concurrency: DEFAULT_MAX_CONCURRENCY,
            receipt_log_dir: None,
            receipt_segment_max_bytes: ProxyConfig::DEFAULT_RECEIPT_SEGMENT_MAX_BYTES,
            oips_export_url: None,
            oips_ca_cert: None,
            oips_pin_spki: None,
            oags_receipt_export_url: None,
            oags_receipt_ca_cert: None,
            oags_receipt_pin_spki: None,
            gpu_attest_socket: None,
            gpu_root_pem: None,
            amd_ark_pem: None,
            cpu_cert_chain_pem: None,
            intel_root_pem: None,
            crl_pem: None,
            intel_tcb_info_json: None,
            intel_qe_identity_json: None,
            intel_tcb_signing_chain_pem: None,
            policy_file: None,
            accept_unevaluated_revocation: false,
            accept_unevaluated_tcb: false,
            enable_embeddings: false,
            metrics_token_file: None,
            spawn_bin: None,
            spawn_arg: Vec::new(),
            spawn_env: Vec::new(),
            spawn_ready_timeout_secs: None,
        };

        let cpu_res = build_proxy_state(&make_args(CliAssuranceTier::ConfidentialCpu));
        assert!(matches!(cpu_res, Err(CliError::Proxy(_))));

        let gpu_res = build_proxy_state(&make_args(CliAssuranceTier::ConfidentialGpu));
        assert!(matches!(gpu_res, Err(CliError::Proxy(_))));

        let local_res = build_proxy_state(&make_args(CliAssuranceTier::SovereignLocal));
        assert!(local_res.is_ok());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn seal_weights_matches_verify_weights_refuses_overwrite_and_rejects_0644_dek(
    ) -> Result<(), Box<dyn Error>> {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir()?;
        let src_dir = tmp.path().join("weights");
        std::fs::create_dir(&src_dir)?;
        std::fs::write(src_dir.join("model.safetensors"), b"sealed-weight-bytes")?;
        std::fs::write(src_dir.join("empty.bin"), b"")?;

        let dek_path = tmp.path().join("weights.dek");
        write_secret_file(&dek_path, &[0x42u8; 32])?;

        let archive_path = tmp.path().join("weights.blstw");
        let args = SealWeightsArgs {
            source_dir: src_dir.clone(),
            out_archive: archive_path.clone(),
            dek_file: dek_path.clone(),
        };
        run_seal_weights(&args)?;

        let expected = verify_weights_path(&src_dir, None)?;
        let provider = ballast_crypto::sealed_weights::FileWeightKeyProvider::new(&dek_path);
        let direct_digest = ballast_crypto::sealed_weights::seal_weights_dir(
            &src_dir,
            &tmp.path().join("weights2.blstw"),
            &provider,
        )?;
        assert_eq!(direct_digest, expected.manifest_sha256());

        let header = std::fs::read(&archive_path)?;
        assert!(header.starts_with(ballast_crypto::sealed_weights::ARCHIVE_MAGIC));

        let overwrite_err = run_seal_weights(&args);
        assert!(matches!(
            overwrite_err,
            Err(CliError::Crypto(CryptoError::SealedArchiveExists(_)))
        ));

        let loose_dek = tmp.path().join("loose.dek");
        std::fs::write(&loose_dek, [0x42u8; 32])?;
        std::fs::set_permissions(&loose_dek, std::fs::Permissions::from_mode(0o644))?;
        let loose_err = run_seal_weights(&SealWeightsArgs {
            source_dir: src_dir,
            out_archive: tmp.path().join("weights3.blstw"),
            dek_file: loose_dek,
        });
        assert!(matches!(
            loose_err,
            Err(CliError::Crypto(CryptoError::WeightKeyFile(_)))
        ));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn serve_validates_mutually_consistent_sealed_weights_flags() -> Result<(), Box<dyn Error>> {
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::net::UnixListener;

        let tmp = tempfile::tempdir()?;
        let sock_dir = tmp.path().join("run");
        std::fs::create_dir(&sock_dir)?;
        std::fs::set_permissions(&sock_dir, std::fs::Permissions::from_mode(0o700))?;
        let sock_path = sock_dir.join("backend.sock");
        let _listener = UnixListener::bind(&sock_path)?;
        std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600))?;

        let issuer = Ed25519Keypair::generate()?;
        let fixtures = test_fixtures_dir();
        let tls_key = tmp.path().join("leaf.key");
        std::fs::copy(fixtures.join("test-leaf-key.pem"), &tls_key)?;
        std::fs::set_permissions(&tls_key, std::fs::Permissions::from_mode(0o600))?;
        let base_args = || ServeArgs {
            listen: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8443),
            tls_cert: fixtures.join("test-leaf-cert.pem"),
            tls_key: tls_key.clone(),
            backend: CliBackendKind::Vllm,
            upstream_uds: Some(sock_path.clone()),
            upstream_loopback: None,
            allow_loopback_upstream: false,
            model_id: "meta-llama-3-8b".to_owned(),
            weights_path: None,
            expected_weight_sha256: None,
            probe_listen: None,
            client_ca_file: None,
            client_crl_file: None,
            restriction_snapshot_file: None,
            restriction_clearance_file: None,
            restriction_clearance_key: None,
            hybrid_signing: false,
            allow_plaintext: false,
            max_request_bytes: 1_048_576,
            pq_tls_policy: "prefer-pq".into(),
            hpke_policy: None,
            shutdown_drain_secs: 60,
            upstream_health_grace_secs: 15,
            config: None,
            http2: false,
            upstream_cb_failures: 0,
            upstream_cb_cooldown_secs: 15,
            tenant_rpm: 0,
            tenant_tpm: 0,
            tenant_max_concurrency: 0,
            lora_adapters: Vec::new(),
            sealed_lora_adapters: Vec::new(),
            lora_kms_url: None,
            lora_kms_ca_cert: None,
            lora_kms_pin_spki: None,
            assurance_tier: CliAssuranceTier::SovereignLocal,
            require_fips: false,
            enable_hpke: false,
            require_hpke: false,
            sealed_weights_archive: None,
            ram_weights_dir: None,
            weight_dek_file: None,
            weight_kms_url: None,
            weight_kms_ca_cert: None,
            weight_kms_pin_spki: None,
            oags_issuer_id: Some("oags-issuer-1".to_owned()),
            oags_issuer_pubkey: Some(issuer.verifying_key_base64()),
            oags_issuer_keys_file: None,
            revoked_grants_file: None,
            fail_closed_on_reload_error: false,
            max_concurrency: DEFAULT_MAX_CONCURRENCY,
            receipt_log_dir: None,
            receipt_segment_max_bytes: ProxyConfig::DEFAULT_RECEIPT_SEGMENT_MAX_BYTES,
            oips_export_url: None,
            oips_ca_cert: None,
            oips_pin_spki: None,
            oags_receipt_export_url: None,
            oags_receipt_ca_cert: None,
            oags_receipt_pin_spki: None,
            gpu_attest_socket: None,
            gpu_root_pem: None,
            amd_ark_pem: None,
            cpu_cert_chain_pem: None,
            intel_root_pem: None,
            crl_pem: None,
            intel_tcb_info_json: None,
            intel_qe_identity_json: None,
            intel_tcb_signing_chain_pem: None,
            policy_file: None,
            accept_unevaluated_revocation: false,
            accept_unevaluated_tcb: false,
            enable_embeddings: false,
            metrics_token_file: None,
            spawn_bin: None,
            spawn_arg: Vec::new(),
            spawn_env: Vec::new(),
            spawn_ready_timeout_secs: None,
        };

        // Neither --weights-path nor sealed-weights flags.
        assert!(matches!(
            build_proxy_state(&base_args()),
            Err(CliError::InvalidArgument(_))
        ));

        // Partial sealed-weights flags.
        let mut partial = base_args();
        partial.sealed_weights_archive = Some(tmp.path().join("weights.blstw"));
        assert!(matches!(
            build_proxy_state(&partial),
            Err(CliError::InvalidArgument(_))
        ));

        // Missing --expected-weight-sha256.
        let mut no_pin = base_args();
        no_pin.sealed_weights_archive = Some(tmp.path().join("weights.blstw"));
        no_pin.ram_weights_dir = Some(tmp.path().join("ram"));
        no_pin.weight_dek_file = Some(tmp.path().join("dek"));
        assert!(matches!(
            build_proxy_state(&no_pin),
            Err(CliError::InvalidArgument(_))
        ));

        // Conflicting --weights-path + sealed-weights flags.
        let mut conflict = no_pin;
        conflict.expected_weight_sha256 = Some("a".repeat(64));
        conflict.weights_path = Some(tmp.path().join("weights"));
        assert!(matches!(
            build_proxy_state(&conflict),
            Err(CliError::InvalidArgument(_))
        ));

        // KMS flags rejected on sovereign-local, mutually exclusive with --weight-dek-file,
        // and require mandatory pin + CA cert + archive + ram_dir + expected_sha256.
        Ok(())
    }

    #[cfg(unix)]
    fn make_test_serve_args(
        dir: &Path,
        sock_path: PathBuf,
        issuer_pubkey: String,
    ) -> Result<ServeArgs, Box<dyn Error>> {
        use std::os::unix::fs::PermissionsExt;

        let fixtures = test_fixtures_dir();
        let tls_key = dir.join("leaf.key");
        std::fs::copy(fixtures.join("test-leaf-key.pem"), &tls_key)?;
        std::fs::set_permissions(&tls_key, std::fs::Permissions::from_mode(0o600))?;
        Ok(ServeArgs {
            listen: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8443),
            tls_cert: fixtures.join("test-leaf-cert.pem"),
            tls_key,
            backend: CliBackendKind::Vllm,
            upstream_uds: Some(sock_path),
            upstream_loopback: None,
            allow_loopback_upstream: false,
            model_id: "meta-llama-3-8b".to_owned(),
            weights_path: None,
            expected_weight_sha256: None,
            probe_listen: None,
            client_ca_file: None,
            client_crl_file: None,
            restriction_snapshot_file: None,
            restriction_clearance_file: None,
            restriction_clearance_key: None,
            hybrid_signing: false,
            allow_plaintext: false,
            max_request_bytes: 1_048_576,
            pq_tls_policy: "prefer-pq".into(),
            hpke_policy: None,
            shutdown_drain_secs: 60,
            upstream_health_grace_secs: 15,
            config: None,
            http2: false,
            upstream_cb_failures: 0,
            upstream_cb_cooldown_secs: 15,
            tenant_rpm: 0,
            tenant_tpm: 0,
            tenant_max_concurrency: 0,
            lora_adapters: Vec::new(),
            sealed_lora_adapters: Vec::new(),
            lora_kms_url: None,
            lora_kms_ca_cert: None,
            lora_kms_pin_spki: None,
            assurance_tier: CliAssuranceTier::SovereignLocal,
            require_fips: false,
            enable_hpke: false,
            require_hpke: false,
            sealed_weights_archive: None,
            ram_weights_dir: None,
            weight_dek_file: None,
            weight_kms_url: None,
            weight_kms_ca_cert: None,
            weight_kms_pin_spki: None,
            oags_issuer_id: Some("oags-issuer-1".to_owned()),
            oags_issuer_pubkey: Some(issuer_pubkey),
            oags_issuer_keys_file: None,
            revoked_grants_file: None,
            fail_closed_on_reload_error: false,
            max_concurrency: DEFAULT_MAX_CONCURRENCY,
            receipt_log_dir: None,
            receipt_segment_max_bytes: ProxyConfig::DEFAULT_RECEIPT_SEGMENT_MAX_BYTES,
            oips_export_url: None,
            oips_ca_cert: None,
            oips_pin_spki: None,
            oags_receipt_export_url: None,
            oags_receipt_ca_cert: None,
            oags_receipt_pin_spki: None,
            gpu_attest_socket: None,
            gpu_root_pem: None,
            amd_ark_pem: None,
            cpu_cert_chain_pem: None,
            intel_root_pem: None,
            crl_pem: None,
            intel_tcb_info_json: None,
            intel_qe_identity_json: None,
            intel_tcb_signing_chain_pem: None,
            policy_file: None,
            accept_unevaluated_revocation: false,
            accept_unevaluated_tcb: false,
            enable_embeddings: false,
            metrics_token_file: None,
            spawn_bin: None,
            spawn_arg: Vec::new(),
            spawn_env: Vec::new(),
            spawn_ready_timeout_secs: None,
        })
    }

    #[cfg(unix)]
    #[test]
    fn serve_validates_kms_and_export_flags() -> Result<(), Box<dyn Error>> {
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::net::UnixListener;

        let tmp = tempfile::tempdir()?;
        let sock_dir = tmp.path().join("run");
        std::fs::create_dir(&sock_dir)?;
        std::fs::set_permissions(&sock_dir, std::fs::Permissions::from_mode(0o700))?;
        let sock_path = sock_dir.join("backend.sock");
        let _listener = UnixListener::bind(&sock_path)?;
        std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600))?;

        let issuer = Ed25519Keypair::generate()?;
        let base_args =
            || make_test_serve_args(tmp.path(), sock_path.clone(), issuer.verifying_key_base64());

        let ca_path = tmp.path().join("ca.pem");
        std::fs::write(
            &ca_path,
            std::fs::read(test_fixtures_dir().join("test-ca-cert.pem"))?,
        )?;
        let valid_pin =
            "8b3d82147e3072feb733bcf14273f6534b70d1a52e6ea17d8e27f7b7df52f52d".to_string();

        let mut kms_local = base_args()?;
        kms_local.weight_kms_url = Some("https://localhost:8443".to_string());
        kms_local.weight_kms_ca_cert = Some(ca_path.clone());
        kms_local.weight_kms_pin_spki = Some(valid_pin.clone());
        kms_local.sealed_weights_archive = Some(tmp.path().join("weights.blstw"));
        kms_local.ram_weights_dir = Some(tmp.path().join("ram"));
        kms_local.expected_weight_sha256 = Some("a".repeat(64));
        assert!(matches!(
            build_proxy_state(&kms_local),
            Err(CliError::InvalidArgument(_))
        ));

        let mut kms_with_dek = base_args()?;
        kms_with_dek.assurance_tier = CliAssuranceTier::ConfidentialCpu;
        kms_with_dek.weight_kms_url = Some("https://localhost:8443".to_string());
        kms_with_dek.weight_kms_ca_cert = Some(ca_path.clone());
        kms_with_dek.weight_kms_pin_spki = Some(valid_pin);
        kms_with_dek.sealed_weights_archive = Some(tmp.path().join("weights.blstw"));
        kms_with_dek.ram_weights_dir = Some(tmp.path().join("ram"));
        kms_with_dek.expected_weight_sha256 = Some("a".repeat(64));
        kms_with_dek.weight_dek_file = Some(tmp.path().join("dek"));
        assert!(matches!(
            build_proxy_state(&kms_with_dek),
            Err(CliError::InvalidArgument(_))
        ));

        let mut kms_no_pin = base_args()?;
        kms_no_pin.assurance_tier = CliAssuranceTier::ConfidentialCpu;
        kms_no_pin.weight_kms_url = Some("https://localhost:8443".to_string());
        kms_no_pin.weight_kms_ca_cert = Some(ca_path.clone());
        kms_no_pin.sealed_weights_archive = Some(tmp.path().join("weights.blstw"));
        kms_no_pin.ram_weights_dir = Some(tmp.path().join("ram"));
        kms_no_pin.expected_weight_sha256 = Some("a".repeat(64));
        assert!(matches!(
            build_proxy_state(&kms_no_pin),
            Err(CliError::InvalidArgument(_))
        ));

        // --oags-receipt-export-url requires --receipt-log-dir.
        let weights_dir = tmp.path().join("local-weights");
        std::fs::create_dir(&weights_dir)?;
        std::fs::write(weights_dir.join("w.bin"), b"weights")?;

        let mut oags_no_log = base_args()?;
        oags_no_log.weights_path = Some(weights_dir.clone());
        oags_no_log.oags_receipt_export_url = Some("https://localhost:8443/v1/oags".to_string());
        oags_no_log.oags_receipt_ca_cert = Some(ca_path.clone());
        assert!(matches!(
            build_proxy_state(&oags_no_log),
            Err(CliError::InvalidArgument(_))
        ));

        let log_dir = tmp.path().join("receipts");
        std::fs::create_dir(&log_dir)?;
        oags_no_log.receipt_log_dir = Some(log_dir);
        assert!(build_proxy_state(&oags_no_log).is_ok());

        // --oips-export-url requires --oips-ca-cert.
        let mut oips_no_ca = base_args()?;
        oips_no_ca.weights_path = Some(weights_dir);
        oips_no_ca.oips_export_url = Some("https://localhost:8443/v1/oips".to_string());
        assert!(matches!(
            build_proxy_state(&oips_no_ca),
            Err(CliError::InvalidArgument(_))
        ));

        Ok(())
    }

    #[test]
    fn serve_cli_validates_oags_issuer_keys_file_mutual_exclusivity() {
        use clap::Parser;

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            serve: ServeArgs,
        }

        let base = [
            "ballast",
            "--listen",
            "127.0.0.1:8443",
            "--tls-cert",
            "cert.pem",
            "--tls-key",
            "key.pem",
            "--backend",
            "vllm",
            "--upstream-uds",
            "/run/b.sock",
            "--model-id",
            "m",
        ];

        // Neither legacy pair nor --oags-issuer-keys-file -> rejected.
        assert!(Cli::try_parse_from(base).is_err());

        // --oags-issuer-keys-file without legacy pair -> accepted.
        let mut with_file = base.to_vec();
        with_file.extend([
            "--oags-issuer-keys-file",
            "/etc/ballast/keys.json",
            "--revoked-grants-file",
            "/etc/ballast/revoked.json",
            "--fail-closed-on-reload-error",
        ]);
        let parsed = Cli::try_parse_from(with_file);
        assert!(parsed.is_ok());
        if let Ok(cli) = parsed {
            assert_eq!(
                cli.serve.oags_issuer_keys_file,
                Some(PathBuf::from("/etc/ballast/keys.json"))
            );
            assert_eq!(
                cli.serve.revoked_grants_file,
                Some(PathBuf::from("/etc/ballast/revoked.json"))
            );
            assert!(cli.serve.fail_closed_on_reload_error);
        }

        // Combining --oags-issuer-keys-file with --oags-issuer-id -> rejected.
        let mut conflict = base.to_vec();
        conflict.extend([
            "--oags-issuer-keys-file",
            "/etc/ballast/keys.json",
            "--oags-issuer-id",
            "issuer-1",
            "--oags-issuer-pubkey",
            "key",
        ]);
        assert!(Cli::try_parse_from(conflict).is_err());

        // Partial legacy pair -> rejected.
        let mut partial = base.to_vec();
        partial.extend(["--oags-issuer-id", "issuer-1"]);
        assert!(Cli::try_parse_from(partial).is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sighup_reloader_rotates_issuer_keyring_on_unix_signal() -> Result<(), Box<dyn Error>> {
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::net::UnixListener;

        let tmp = tempfile::tempdir()?;
        let sock_dir = tmp.path().join("run");
        std::fs::create_dir(&sock_dir)?;
        std::fs::set_permissions(&sock_dir, std::fs::Permissions::from_mode(0o700))?;
        let sock_path = sock_dir.join("backend.sock");
        let _listener = UnixListener::bind(&sock_path)?;
        std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600))?;

        let weights_dir = tmp.path().join("weights");
        std::fs::create_dir(&weights_dir)?;
        std::fs::write(weights_dir.join("w.bin"), b"weights")?;

        let k1 = Ed25519Keypair::generate()?;
        let k2 = Ed25519Keypair::generate()?;
        let keys_path = tmp.path().join("keys.json");
        std::fs::write(
            &keys_path,
            serde_json::to_vec(&serde_json::json!({
                "schema_version": ballast_proxy::reload::ISSUER_KEYRING_SCHEMA_VERSION,
                "issuers": [{
                    "issuer_id": "issuer-1",
                    "verifying_keys_base64": [k1.verifying_key_base64()]
                }]
            }))?,
        )?;
        std::fs::set_permissions(&keys_path, std::fs::Permissions::from_mode(0o600))?;

        let mut args = make_test_serve_args(tmp.path(), sock_path, k1.verifying_key_base64())?;
        args.weights_path = Some(weights_dir);
        args.oags_issuer_id = None;
        args.oags_issuer_pubkey = None;
        args.oags_issuer_keys_file = Some(keys_path.clone());
        let state = build_proxy_state(&args)?;
        assert_eq!(state.policy_generation(), 0);

        // Loose TLS key permissions (0o644) are rejected at startup as well as on reload.
        let bad_key = tmp.path().join("bad-leaf.key");
        std::fs::copy(test_fixtures_dir().join("test-leaf-key.pem"), &bad_key)?;
        std::fs::set_permissions(&bad_key, std::fs::Permissions::from_mode(0o644))?;
        let mut bad_key_args = make_test_serve_args(
            tmp.path(),
            tmp.path().join("run/backend.sock"),
            k1.verifying_key_base64(),
        )?;
        bad_key_args.weights_path = Some(tmp.path().join("weights"));
        bad_key_args.tls_key = bad_key;
        assert!(matches!(
            build_proxy_config(&bad_key_args),
            Err(CliError::Crypto(CryptoError::PrivateFile(_)))
        ));

        let sighup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())?;
        let handle = supervisor::spawn_sighup_reloader(Arc::clone(&state), sighup);

        std::fs::write(
            &keys_path,
            serde_json::to_vec(&serde_json::json!({
                "schema_version": ballast_proxy::reload::ISSUER_KEYRING_SCHEMA_VERSION,
                "issuers": [{
                    "issuer_id": "issuer-1",
                    "verifying_keys_base64": [k1.verifying_key_base64(), k2.verifying_key_base64()]
                }]
            }))?,
        )?;
        std::fs::set_permissions(&keys_path, std::fs::Permissions::from_mode(0o600))?;

        rustix::process::kill_process(rustix::process::getpid(), rustix::process::Signal::HUP)?;

        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while state.policy_generation() == 0 && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        handle.abort();
        assert_eq!(state.policy_generation(), 1);
        Ok(())
    }

    #[test]
    fn lora_adapter_parser_handles_colons_and_rejects_invalid_specs() -> Result<(), Box<dyn Error>>
    {
        let sha = "a".repeat(64);
        let (id, dir, digest) =
            parse_lora_adapter_spec(&format!("lora_01=/tmp/dir:with:colons/a:{sha}"), "base-m")?;
        assert_eq!(id, "lora_01");
        assert_eq!(dir, PathBuf::from("/tmp/dir:with:colons/a"));
        assert_eq!(digest, sha);

        for bad in [
            "missing_equals",
            "lora_01=missing_colon",
            &format!("=/tmp/dir:{sha}"),
            &format!("lora_01=:{sha}"),
            "lora_01=/tmp/dir:",
            &format!("base-m=/tmp/dir:{sha}"),
            &format!("../bad=/tmp/dir:{sha}"),
            &format!("bad..id=/tmp/dir:{sha}"),
            &format!("bad/id=/tmp/dir:{sha}"),
            &format!("bad:id=/tmp/dir:{sha}"),
            &format!("{}=/tmp/dir:{sha}", "a".repeat(129)),
            &format!("lora_01=/tmp/dir:{}", "A".repeat(64)),
            &format!("lora_01=/tmp/dir:{}", "a".repeat(63)),
        ] {
            assert!(
                parse_lora_adapter_spec(bad, "base-m").is_err(),
                "expected rejection for {bad}"
            );
        }

        // Duplicate adapter_id and > 32 adapters fail in build_proxy_config.
        let tmp = tempfile::tempdir()?;
        let sock = tmp.path().join("backend.sock");
        let issuer = Ed25519Keypair::generate()?;
        let mut args = make_test_serve_args(tmp.path(), sock, issuer.verifying_key_base64())?;
        args.weights_path = Some(tmp.path().to_path_buf());
        args.lora_adapters = vec![
            format!("lora_01=/tmp/a:{sha}"),
            format!("lora_01=/tmp/b:{sha}"),
        ];
        assert!(matches!(
            build_proxy_config(&args),
            Err(CliError::InvalidArgument(_))
        ));

        args.lora_adapters = (0..=MAX_LORA_ADAPTERS)
            .map(|i| format!("lora_{i:02}=/tmp/a:{sha}"))
            .collect();
        assert!(matches!(
            build_proxy_config(&args),
            Err(CliError::InvalidArgument(_))
        ));
        Ok(())
    }
}
