// SPDX-License-Identifier: Apache-2.0

//! Operator-supplied proxy configuration and its fail-closed bounds check.

use crate::export::SinkConfig;
use crate::kms::KmsConfig;
use crate::ProxyError;
use ballast_attest::{AttestError, OfflinePkiConfig};
use ballast_core::endpoint::BackendEndpoint;
use ballast_core::schema::{validate_adapter_id, MAX_LORA_ADAPTERS};
use ballast_core::secrets::SecretBytes;
use ballast_core::{is_valid_sha256_hex, AssuranceTier, BackendKind, KvOffloadMode};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::Duration;
use tokio::sync::Semaphore;

/// Default cap on an inbound `POST /v1/chat/completions` body (1 MiB).
pub const DEFAULT_MAX_REQUEST_BODY_BYTES: usize = 1024 * 1024;
/// Default maximum grant lifetime in seconds (24 hours).
pub const DEFAULT_MAX_GRANT_TTL_SECS: u64 = 86_400;
/// Default conservative token overhead added per chat message.
pub const DEFAULT_TEMPLATE_OVERHEAD_PER_MESSAGE: u64 = 16;
/// Default conservative fixed token overhead added per chat request.
pub const DEFAULT_TEMPLATE_OVERHEAD_FIXED: u64 = 64;
/// Default number of concurrent inference requests.
pub const DEFAULT_MAX_CONCURRENCY: usize = 16;
/// Default deadline for one upstream exchange.
pub const DEFAULT_UPSTREAM_TIMEOUT: Duration = Duration::from_secs(300);
/// Default concurrency for `GET /.well-known/attestation`.
pub const DEFAULT_ATTESTATION_CONCURRENCY: usize = 16;
/// Default deadline for one attestation request.
pub const DEFAULT_ATTESTATION_TIMEOUT: Duration = Duration::from_secs(5);
/// Default maximum byte size of one durable receipt ledger segment (32 MiB).
pub const DEFAULT_RECEIPT_SEGMENT_MAX_BYTES: u64 = 33_554_432;
/// Minimum configurable durable receipt ledger segment size (1 MiB).
pub const MIN_RECEIPT_SEGMENT_MAX_BYTES: u64 = 1_048_576;
/// Maximum configurable durable receipt ledger segment size (60 MiB, strictly below 64 MiB).
pub const MAX_RECEIPT_SEGMENT_MAX_BYTES: u64 = 62_914_560;

pub(crate) const MAX_BODY_LIMIT_BYTES: usize = 16 * 1024 * 1024;
const MAX_MODEL_ID_BYTES: usize = 256;

/// Live HPKE envelope mode for `POST /v1/chat/completions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HpkeMode {
    /// Only plaintext JSON is accepted. HPKE media type is refused with `415`.
    #[default]
    Disabled,
    /// Plaintext JSON and HPKE envelopes are both accepted.
    Optional,
    /// Only HPKE envelopes are accepted. Plaintext JSON is refused with `415`.
    Required,
}

/// Where the proxy loads its model weights from at startup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightSource {
    /// A plain directory, measured by streaming SHA-256. `expected_sha256` pins the digest.
    LocalDir {
        path: PathBuf,
        expected_sha256: Option<String>,
    },
    /// An AES-256-GCM sealed archive unsealed into swap-free `ramfs` at startup.
    SealedRamArchive {
        archive_path: PathBuf,
        ram_dir: PathBuf,
        dek_path: PathBuf,
        expected_sha256: String,
    },
    /// An AES-256-GCM sealed archive unsealed into swap-free `ramfs` using a DEK
    /// retrieved from an attested TLS 1.3 KMS endpoint.
    KmsSealedRamArchive {
        archive_path: PathBuf,
        ram_dir: PathBuf,
        expected_sha256: String,
        kms: KmsConfig,
    },
}

/// Statically bound `LoRA` adapter configured on [`ProxyConfig`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoraAdapterConfig {
    /// Opaque, non-sensitive adapter identifier (`1..=128` ASCII `[a-zA-Z0-9._-]`, no `..`).
    pub adapter_id: String,
    /// Local directory holding adapter weights (must be on `ramfs` in confidential tiers).
    pub weights_dir: PathBuf,
    /// Mandatory pinned 64-character lowercase hex SHA-256 manifest digest.
    pub expected_sha256: String,
}

/// Full startup configuration for one proxy instance.
///
/// Build it with [`ProxyConfig::sovereign_local`], then adjust fields if needed.
#[derive(Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct ProxyConfig {
    pub sealed_lora_adapters: Vec<SealedLoraAdapter>,
    pub lora_kms: Option<KmsConfig>,
    pub probe_listen: Option<std::net::SocketAddr>,
    pub client_ca_file: Option<PathBuf>,
    pub client_crl_file: Option<PathBuf>,
    pub restriction_clearance: Option<(PathBuf, [u8; 32])>,
    pub restriction_snapshot_file: Option<PathBuf>,
    pub tls_policy: ballast_crypto::tls::PqTlsPolicy,
    pub hybrid_signing: bool,
    pub hpke_policy: Option<ballast_crypto::hpke_pq::HpkePolicy>,
    pub shutdown_drain_secs: u64,
    pub upstream_health_grace_secs: u64,
    /// Advertise HTTP/2 over TLS with HTTP/1.1 fallback.
    pub http2: bool,
    /// Consecutive failed monitor probes that open the circuit. Zero disables it.
    pub upstream_cb_failures: u32,
    /// Delay before the next recovery probe, in seconds.
    pub upstream_cb_cooldown_secs: u64,
    /// Per-tenant request bucket capacity per minute. Zero disables it.
    pub tenant_rpm: u32,
    /// Per-tenant token bucket capacity per minute. Zero disables it.
    pub tenant_tpm: u64,
    /// Concurrent inferences per verified tenant. Zero disables this cap.
    pub tenant_max_concurrency: usize,
    /// Declared assurance tier. Phase 1 accepts `sovereign-local` only.
    pub assurance_tier: AssuranceTier,
    /// Backend kind, which selects the cache isolation strategy.
    pub backend: BackendKind,
    /// Validated upstream endpoint (`0o600` Unix socket or opted-in loopback TCP).
    pub upstream: BackendEndpoint,
    /// Explicit opt-in for loopback TCP upstreams.
    pub allow_loopback_upstream: bool,
    /// The single model this proxy serves.
    pub model_id: String,
    /// Trusted OAGS issuer keys, indexed by `issuer_id`.
    pub trusted_issuers: HashMap<String, [u8; 32]>,
    /// Maximum concurrent inference requests.
    pub max_concurrency: usize,
    /// Maximum inbound chat request body size in bytes.
    pub max_request_body_bytes: usize,
    /// Maximum accepted grant lifetime in seconds.
    pub max_grant_ttl_secs: u64,
    /// Conservative token overhead per chat message.
    pub template_overhead_per_message: u64,
    /// Conservative fixed token overhead per chat request.
    pub template_overhead_fixed: u64,
    /// Deadline for one upstream exchange.
    pub upstream_timeout: Duration,
    /// Directory for the durable, fsynced receipt log. `None` disables it.
    pub receipt_log_dir: Option<PathBuf>,
    /// Maximum byte size per durable receipt ledger segment before atomic rollover.
    pub receipt_segment_max_bytes: u64,
    /// Local weight directory measured at startup. Used when `weight_source` is `None`.
    pub weights_dir: PathBuf,
    /// Optional expected weight manifest digest (64 lowercase hex). Used when `weight_source` is `None`.
    pub expected_weights_sha256: Option<String>,
    /// Weight source override. `None` means `LocalDir` built from `weights_dir` and
    /// `expected_weights_sha256`.
    pub weight_source: Option<WeightSource>,
    /// Live HPKE envelope mode for chat requests.
    pub hpke_mode: HpkeMode,
    /// KV-cache offload posture, validated at startup. Defaults to `Disabled`.
    pub kv_offload: KvOffloadMode,
    /// Require FIPS-active TLS. Fails closed when `ServerConfig::fips()` is false.
    pub require_fips: bool,
    /// PEM certificate chain for the listener.
    pub tls_cert_pem: Vec<u8>,
    /// PEM private key for the listener, held in a zeroizing buffer.
    pub tls_key_pem: SecretBytes,
    /// Optional path to the PEM TLS certificate chain for `SIGHUP` same-key renewal.
    pub tls_cert_path: Option<PathBuf>,
    /// Optional path to the PEM TLS private key for `SIGHUP` same-key renewal.
    pub tls_key_path: Option<PathBuf>,
    /// Optional path to a `0o600` JSON multi-key OAGS issuer keyring file.
    pub oags_issuer_keys_file: Option<PathBuf>,
    /// Optional path to a `0o600` JSON local grant revocation file.
    pub revoked_grants_file: Option<PathBuf>,
    /// Pause new OAGS grant admissions (`503`) if a `SIGHUP` reload fails.
    pub fail_closed_on_reload_error: bool,
    /// Concurrency bound for the attestation endpoint.
    pub attestation_max_concurrency: usize,
    /// Deadline for one attestation request.
    pub attestation_timeout: Duration,
    /// Path to the `0o700` directory containing `gpu-attest.sock` (`confidential-gpu`).
    pub gpu_attest_socket: Option<PathBuf>,
    /// Offline vendor PKI anchors, CRLs, and `TeePolicy` (`confidential-gpu`).
    pub gpu_pki_config: Option<OfflinePkiConfig>,
    /// Optional content-free OIPS locality signal export sink.
    pub oips_export: Option<SinkConfig>,
    /// Optional signed OAGS inference receipt export sink (requires `receipt_log_dir`).
    pub oags_receipt_export: Option<SinkConfig>,
    /// Serve `POST /v1/embeddings`. When `false` the route returns `501 Not Implemented`.
    pub embeddings_enabled: bool,
    /// Optional operator bearer token (32-256 bytes) enabling content-free Prometheus
    /// `GET /metrics` via `Authorization: Bearer <token>` (isolated from tenant OAGS grants).
    /// When `None`, `GET /metrics` returns `501 Not Implemented`.
    pub metrics_bearer_token: Option<SecretBytes>,
    /// Statically bound `LoRA` adapters verified at startup (`<= 32` entries).
    pub lora_adapters: Vec<LoraAdapterConfig>,
}

impl ProxyConfig {
    /// Default maximum byte size of one durable receipt ledger segment (32 MiB).
    pub const DEFAULT_RECEIPT_SEGMENT_MAX_BYTES: u64 = DEFAULT_RECEIPT_SEGMENT_MAX_BYTES;
    /// Minimum configurable durable receipt ledger segment size (1 MiB).
    pub const MIN_RECEIPT_SEGMENT_MAX_BYTES: u64 = MIN_RECEIPT_SEGMENT_MAX_BYTES;
    /// Maximum configurable durable receipt ledger segment size (60 MiB).
    pub const MAX_RECEIPT_SEGMENT_MAX_BYTES: u64 = MAX_RECEIPT_SEGMENT_MAX_BYTES;

    /// Builds a `sovereign-local` configuration with the documented defaults.
    #[must_use]
    pub fn sovereign_local(
        backend: BackendKind,
        upstream: BackendEndpoint,
        model_id: String,
        trusted_issuers: HashMap<String, [u8; 32]>,
        weights_dir: PathBuf,
        tls_cert_pem: Vec<u8>,
        tls_key_pem: SecretBytes,
    ) -> Self {
        Self {
            assurance_tier: AssuranceTier::SovereignLocal,
            backend,
            upstream,
            allow_loopback_upstream: false,
            model_id,
            trusted_issuers,
            max_concurrency: DEFAULT_MAX_CONCURRENCY,
            max_request_body_bytes: DEFAULT_MAX_REQUEST_BODY_BYTES,
            max_grant_ttl_secs: DEFAULT_MAX_GRANT_TTL_SECS,
            template_overhead_per_message: DEFAULT_TEMPLATE_OVERHEAD_PER_MESSAGE,
            template_overhead_fixed: DEFAULT_TEMPLATE_OVERHEAD_FIXED,
            upstream_timeout: DEFAULT_UPSTREAM_TIMEOUT,
            receipt_log_dir: None,
            receipt_segment_max_bytes: DEFAULT_RECEIPT_SEGMENT_MAX_BYTES,
            weights_dir,
            expected_weights_sha256: None,
            weight_source: None,
            probe_listen: None,
            client_ca_file: None,
            client_crl_file: None,
            restriction_snapshot_file: None,
            restriction_clearance: None,
            tls_policy: ballast_crypto::tls::PqTlsPolicy::PreferPq,
            hybrid_signing: false,
            hpke_policy: None,
            shutdown_drain_secs: 60,
            upstream_health_grace_secs: 15,
            http2: false,
            upstream_cb_failures: 0,
            upstream_cb_cooldown_secs: 15,
            tenant_rpm: 0,
            tenant_tpm: 0,
            tenant_max_concurrency: 0,
            hpke_mode: HpkeMode::Disabled,
            kv_offload: KvOffloadMode::Disabled,
            require_fips: false,
            tls_cert_pem,
            tls_key_pem,
            tls_cert_path: None,
            tls_key_path: None,
            oags_issuer_keys_file: None,
            revoked_grants_file: None,
            fail_closed_on_reload_error: false,
            attestation_max_concurrency: DEFAULT_ATTESTATION_CONCURRENCY,
            attestation_timeout: DEFAULT_ATTESTATION_TIMEOUT,
            gpu_attest_socket: None,
            gpu_pki_config: None,
            oips_export: None,
            oags_receipt_export: None,
            embeddings_enabled: false,
            metrics_bearer_token: None,
            lora_adapters: Vec::new(),
            sealed_lora_adapters: Vec::new(),
            lora_kms: None,
        }
    }

    /// Appends one statically bound `LoRA` adapter to this configuration.
    pub fn add_lora_adapter(
        &mut self,
        adapter_id: String,
        weights_dir: PathBuf,
        expected_sha256: String,
    ) {
        self.lora_adapters.push(LoraAdapterConfig {
            adapter_id,
            weights_dir,
            expected_sha256,
        });
    }

    /// Checks the bounds of every numeric and textual field.
    ///
    /// # Errors
    /// Returns [`ProxyError::Config`] naming the first out-of-bounds field.
    pub fn validate(&self) -> Result<(), ProxyError> {
        if !(1..=600).contains(&self.shutdown_drain_secs)
            || !(1..=120).contains(&self.upstream_health_grace_secs)
        {
            return Err(ProxyError::Config("invalid drain or health grace interval"));
        }
        if self.client_ca_file.is_some() && self.probe_listen.is_none() {
            return Err(ProxyError::Config(
                "--client-ca-file requires --probe-listen",
            ));
        }
        if self.client_crl_file.is_some() && self.client_ca_file.is_none() {
            return Err(ProxyError::Config(
                "--client-crl-file requires --client-ca-file",
            ));
        }

        if self.model_id.is_empty() || self.model_id.len() > MAX_MODEL_ID_BYTES {
            return Err(ProxyError::Config("model_id must be 1-256 bytes"));
        }
        if !(1..=3600).contains(&self.upstream_cb_cooldown_secs) {
            return Err(ProxyError::Config("invalid circuit cooldown"));
        }
        if self.tenant_max_concurrency > self.max_concurrency {
            return Err(ProxyError::Config(
                "tenant concurrency exceeds global concurrency",
            ));
        }
        if self.max_concurrency == 0 || self.max_concurrency > Semaphore::MAX_PERMITS {
            return Err(ProxyError::Config("max_concurrency is out of bounds"));
        }
        if self.max_request_body_bytes == 0 || self.max_request_body_bytes > MAX_BODY_LIMIT_BYTES {
            return Err(ProxyError::Config(
                "max_request_body_bytes is out of bounds",
            ));
        }
        if self.max_grant_ttl_secs == 0 {
            return Err(ProxyError::Config("max_grant_ttl_secs must be non-zero"));
        }
        if self.receipt_segment_max_bytes < MIN_RECEIPT_SEGMENT_MAX_BYTES
            || self.receipt_segment_max_bytes > MAX_RECEIPT_SEGMENT_MAX_BYTES
        {
            return Err(ProxyError::Config(
                "receipt_segment_max_bytes is out of bounds",
            ));
        }
        if let Some(token) = self.metrics_bearer_token.as_ref() {
            let bytes = token.as_slice();
            if bytes.len() < 32 || bytes.len() > 256 || !bytes.iter().all(u8::is_ascii_graphic) {
                return Err(ProxyError::Config(
                    "metrics_bearer_token must be 32-256 printable ASCII non-whitespace bytes",
                ));
            }
        }
        if self.upstream_timeout.is_zero() {
            return Err(ProxyError::Config("upstream_timeout must be non-zero"));
        }
        if self.tls_cert_path.is_some() != self.tls_key_path.is_some() {
            return Err(ProxyError::Config(
                "tls_cert_path and tls_key_path must both be set or both be omitted",
            ));
        }
        if self.oags_issuer_keys_file.is_some() && !self.trusted_issuers.is_empty() {
            return Err(ProxyError::Config(
                "oags_issuer_keys_file and trusted_issuers are mutually exclusive",
            ));
        }
        if self.oags_issuer_keys_file.is_none() && self.trusted_issuers.is_empty() {
            return Err(ProxyError::Config(
                "at least one trusted issuer is required",
            ));
        }
        if self.tls_cert_pem.is_empty() || self.tls_key_pem.is_empty() {
            return Err(ProxyError::Config("TLS certificate and key are required"));
        }
        self.validate_lora_adapters()?;
        self.validate_weight_source()?;
        self.validate_exports()?;
        self.validate_tier_posture()
    }

    fn validate_lora_adapters(&self) -> Result<(), ProxyError> {
        if self.sealed_lora_adapters.is_empty() != self.lora_kms.is_none() {
            return Err(ProxyError::Config("sealed adapters require one LoRA KMS"));
        }
        if let Some(kms) = &self.lora_kms {
            if self.assurance_tier == AssuranceTier::SovereignLocal
                || self.tls_policy == ballast_crypto::tls::PqTlsPolicy::RequirePqL5
                || self.hpke_policy == Some(ballast_crypto::hpke_pq::HpkePolicy::RequirePq)
            {
                return Err(ProxyError::Config(
                    "sealed adapters require a confidential tier and classical KMS wrapping",
                ));
            }
            kms.validate()?;
        }
        if self
            .lora_adapters
            .len()
            .saturating_add(self.sealed_lora_adapters.len())
            > MAX_LORA_ADAPTERS
        {
            return Err(ProxyError::Config("at most 32 LoRA adapters are permitted"));
        }
        let mut seen = HashSet::with_capacity(self.lora_adapters.len());
        for adapter in &self.lora_adapters {
            validate_adapter_id(&adapter.adapter_id)?;
            if adapter.adapter_id == self.model_id {
                return Err(ProxyError::Config(
                    "LoRA adapter_id must not equal base model_id",
                ));
            }
            if !is_valid_sha256_hex(&adapter.expected_sha256) {
                return Err(ProxyError::Config(
                    "LoRA adapter expected_sha256 must be 64 lowercase hex",
                ));
            }
            if !seen.insert(adapter.adapter_id.as_str()) {
                return Err(ProxyError::Config("duplicate LoRA adapter_id"));
            }
        }
        for a in &self.sealed_lora_adapters {
            validate_adapter_id(&a.adapter_id)?;
            if a.adapter_id == self.model_id
                || !seen.insert(&a.adapter_id)
                || ![&a.archive_sha256, &a.expected_sha256, &a.tee_policy_sha256]
                    .into_iter()
                    .all(|d| is_valid_sha256_hex(d))
            {
                return Err(ProxyError::Config("invalid sealed adapter or duplicate ID"));
            }
        }
        if !seen.is_empty()
            && matches!(
                self.assurance_tier,
                AssuranceTier::ConfidentialCpu | AssuranceTier::ConfidentialGpu
            )
            && matches!(self.backend, BackendKind::LlamaCpp | BackendKind::Mlx)
        {
            return Err(ProxyError::Config(
                "confidential multi-LoRA requires a backend with per-request adapter selection and KV isolation",
            ));
        }
        Ok(())
    }

    fn validate_weight_source(&self) -> Result<(), ProxyError> {
        match &self.weight_source {
            Some(WeightSource::SealedRamArchive {
                expected_sha256, ..
            }) => {
                if !is_valid_sha256_hex(expected_sha256) {
                    return Err(ProxyError::Config(
                        "sealed weight digest must be 64 lowercase hex",
                    ));
                }
            }
            Some(WeightSource::KmsSealedRamArchive {
                expected_sha256,
                kms,
                ..
            }) => {
                if self.assurance_tier == AssuranceTier::SovereignLocal {
                    return Err(ProxyError::Config(
                        "KmsSealedRamArchive is not permitted on sovereign-local",
                    ));
                }
                if !is_valid_sha256_hex(expected_sha256) {
                    return Err(ProxyError::Config(
                        "sealed weight digest must be 64 lowercase hex",
                    ));
                }
                if !kms.require_fips {
                    return Err(ProxyError::Config(
                        "confidential tiers require FIPS TLS on KMS weight key release",
                    ));
                }
                kms.validate()?;
            }
            Some(WeightSource::LocalDir { .. }) | None => {}
        }
        Ok(())
    }

    fn validate_exports(&self) -> Result<(), ProxyError> {
        let is_confidential = matches!(
            self.assurance_tier,
            AssuranceTier::ConfidentialCpu | AssuranceTier::ConfidentialGpu
        );
        if let Some(oips) = &self.oips_export {
            if is_confidential && !oips.require_fips {
                return Err(ProxyError::Config(
                    "confidential tiers require FIPS TLS on OIPS export",
                ));
            }
            oips.validate()?;
        }
        if let Some(oags) = &self.oags_receipt_export {
            if self.receipt_log_dir.is_none() {
                return Err(ProxyError::Config(
                    "oags_receipt_export requires receipt_log_dir",
                ));
            }
            if is_confidential && !oags.require_fips {
                return Err(ProxyError::Config(
                    "confidential tiers require FIPS TLS on OAGS receipt export",
                ));
            }
            oags.validate()?;
        }
        Ok(())
    }

    fn validate_tier_posture(&self) -> Result<(), ProxyError> {
        if matches!(
            self.assurance_tier,
            AssuranceTier::ConfidentialCpu | AssuranceTier::ConfidentialGpu
        ) {
            if self.hpke_mode != HpkeMode::Required {
                return Err(ProxyError::Config(
                    "confidential tiers require HPKE mode Required",
                ));
            }
            if !matches!(self.upstream, BackendEndpoint::UnixSocket(_)) {
                return Err(ProxyError::Config(
                    "confidential tiers require a Unix socket upstream",
                ));
            }
            if self.kv_offload != KvOffloadMode::Disabled {
                return Err(ProxyError::Config("confidential tiers forbid KV offload"));
            }
        }
        if self.assurance_tier == AssuranceTier::ConfidentialGpu {
            if self.gpu_attest_socket.is_none() {
                return Err(ProxyError::Attest(AttestError::InvalidConfig(
                    "confidential-gpu requires gpu_attest_socket".to_string(),
                )));
            }
            if self.gpu_pki_config.is_none() {
                return Err(ProxyError::Attest(AttestError::InvalidConfig(
                    "confidential-gpu requires gpu_pki_config".to_string(),
                )));
            }
        } else {
            if self.gpu_attest_socket.is_some() {
                return Err(ProxyError::Attest(AttestError::InvalidConfig(
                    "gpu_attest_socket is only valid for confidential-gpu".to_string(),
                )));
            }
            if self.gpu_pki_config.is_some() {
                return Err(ProxyError::Attest(AttestError::InvalidConfig(
                    "gpu_pki_config is only valid for confidential-gpu".to_string(),
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use super::*;
    use std::net::SocketAddr;

    fn config(tier: AssuranceTier, endpoint: BackendEndpoint) -> ProxyConfig {
        let mut trusted = HashMap::new();
        trusted.insert("issuer-1".to_string(), [7u8; 32]);
        let mut config = ProxyConfig::sovereign_local(
            BackendKind::Vllm,
            endpoint,
            "model".to_string(),
            trusted,
            PathBuf::from("/weights"),
            vec![1],
            SecretBytes::new(vec![1]),
        );
        config.assurance_tier = tier;
        config
    }

    fn uds() -> BackendEndpoint {
        BackendEndpoint::UnixSocket(PathBuf::from("/run/ballast/backend.sock"))
    }

    fn loopback() -> BackendEndpoint {
        BackendEndpoint::LoopbackTcp(SocketAddr::from(([127, 0, 0, 1], 8000)))
    }

    #[test]
    fn circuit_bounds_and_tenant_enforcement() {
        let mut cfg = config(AssuranceTier::SovereignLocal, uds());
        for secs in [0, 1, 3600, 3601] {
            cfg.upstream_cb_cooldown_secs = secs;
            assert_eq!(cfg.validate().is_ok(), (1..=3600).contains(&secs));
        }
        cfg.upstream_cb_cooldown_secs = 15;
        cfg.tenant_max_concurrency = cfg.max_concurrency.saturating_add(1);
        assert!(cfg.validate().is_err());
        cfg.tenant_max_concurrency = cfg.max_concurrency;
        assert!(cfg.validate().is_ok());
        cfg.trusted_issuers.clear();
        for (rpm, tpm, concurrency) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
            cfg.tenant_rpm = rpm;
            cfg.tenant_tpm = tpm;
            cfg.tenant_max_concurrency = concurrency;
            assert!(cfg.validate().is_err());
        }
    }

    #[test]
    fn listener_and_sealed_adapter_posture() {
        let mut cfg = config(AssuranceTier::SovereignLocal, loopback());
        assert_eq!(
            (cfg.shutdown_drain_secs, cfg.upstream_health_grace_secs),
            (60, 15)
        );
        cfg.shutdown_drain_secs = 601;
        assert!(cfg.validate().is_err());
        cfg.shutdown_drain_secs = 1;
        cfg.upstream_health_grace_secs = 0;
        assert!(cfg.validate().is_err());
        cfg.upstream_health_grace_secs = 120;
        cfg.client_ca_file = Some("ca".into());
        assert!(cfg.validate().is_err());
        cfg.probe_listen = Some(([127, 0, 0, 1], 0).into());
        assert!(cfg.validate().is_ok());
        cfg.sealed_lora_adapters.push(super::SealedLoraAdapter {
            adapter_id: "adapter".into(),
            archive_path: "archive".into(),
            ram_dir: "ram".into(),
            archive_sha256: "a".repeat(64),
            expected_sha256: "b".repeat(64),
            tee_policy_sha256: "c".repeat(64),
        });
        cfg.lora_kms = Some(KmsConfig::new(
            "https://localhost".into(),
            vec![],
            "d".repeat(64),
            true,
        ));
        for tier in [
            AssuranceTier::SovereignLocal,
            AssuranceTier::ConfidentialCpu,
        ] {
            cfg.assurance_tier = tier;
            if tier == AssuranceTier::ConfidentialCpu {
                cfg.hpke_policy = Some(ballast_crypto::hpke_pq::HpkePolicy::RequirePq);
            }
            assert!(matches!(
                cfg.validate_lora_adapters(),
                Err(ProxyError::Config(
                    "sealed adapters require a confidential tier and classical KMS wrapping"
                ))
            ));
        }
    }

    #[test]
    fn sovereign_local_defaults_are_hpke_disabled_local_dir_and_no_offload() {
        let cfg = config(AssuranceTier::SovereignLocal, loopback());
        assert_eq!(cfg.hpke_mode, HpkeMode::Disabled);
        assert_eq!(cfg.kv_offload, KvOffloadMode::Disabled);
        assert!(cfg.weight_source.is_none());
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn confidential_cpu_requires_hpke_required_and_a_unix_socket() {
        let mut optional = config(AssuranceTier::ConfidentialCpu, uds());
        optional.hpke_mode = HpkeMode::Optional;
        assert!(optional.validate().is_err());

        let mut tcp = config(AssuranceTier::ConfidentialCpu, loopback());
        tcp.hpke_mode = HpkeMode::Required;
        assert!(tcp.validate().is_err());

        let mut sound = config(AssuranceTier::ConfidentialCpu, uds());
        sound.hpke_mode = HpkeMode::Required;
        assert!(sound.validate().is_ok());
    }

    #[test]
    fn confidential_cpu_forbids_kv_offload() {
        let mut cfg = config(AssuranceTier::ConfidentialCpu, uds());
        cfg.hpke_mode = HpkeMode::Required;
        cfg.kv_offload = KvOffloadMode::DiskOrExternal;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn confidential_gpu_enforces_required_posture_socket_and_pki() {
        use ballast_attest::{PemInputs, TeePolicy};

        let mut cfg = config(AssuranceTier::ConfidentialGpu, uds());
        assert!(cfg.gpu_attest_socket.is_none());
        assert!(cfg.gpu_pki_config.is_none());
        assert!(matches!(cfg.validate(), Err(ProxyError::Config(_))));

        cfg.hpke_mode = HpkeMode::Required;
        assert!(matches!(
            cfg.validate(),
            Err(ProxyError::Attest(AttestError::InvalidConfig(_)))
        ));

        cfg.gpu_attest_socket = Some(PathBuf::from("/run/ballast/gpu"));
        assert!(matches!(
            cfg.validate(),
            Err(ProxyError::Attest(AttestError::InvalidConfig(_)))
        ));

        let policy = TeePolicy {
            max_bundle_age_secs: 300,
            snp: None,
            tdx: None,
            gpu: None,
        };
        let pki = OfflinePkiConfig::from_pem(
            PemInputs {
                accept_unevaluated_revocation: true,
                ..PemInputs::default()
            },
            policy,
        );
        assert!(pki.is_ok());
        cfg.gpu_pki_config = pki.ok();
        assert!(cfg.validate().is_ok());

        cfg.upstream = loopback();
        assert!(matches!(cfg.validate(), Err(ProxyError::Config(_))));

        cfg.upstream = uds();
        cfg.kv_offload = KvOffloadMode::DiskOrExternal;
        assert!(matches!(cfg.validate(), Err(ProxyError::Config(_))));
    }

    #[test]
    fn sealed_archive_digest_must_be_lowercase_hex() {
        let mut cfg = config(AssuranceTier::SovereignLocal, loopback());
        cfg.weight_source = Some(WeightSource::SealedRamArchive {
            archive_path: PathBuf::from("/w.bin"),
            ram_dir: PathBuf::from("/ram"),
            dek_path: PathBuf::from("/dek"),
            expected_sha256: "ABC".to_string(),
        });
        assert!(cfg.validate().is_err());
        cfg.weight_source = Some(WeightSource::SealedRamArchive {
            archive_path: PathBuf::from("/w.bin"),
            ram_dir: PathBuf::from("/ram"),
            dek_path: PathBuf::from("/dek"),
            expected_sha256: "a".repeat(64),
        });
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn kms_sealed_archive_rejects_sovereign_local_and_invalid_inputs() {
        let ca_pem = include_bytes!("../../ballast-crypto/tests/fixtures/test-ca-cert.pem");
        let valid_pin =
            "8b3d82147e3072feb733bcf14273f6534b70d1a52e6ea17d8e27f7b7df52f52d".to_string();

        let mut local = config(AssuranceTier::SovereignLocal, loopback());
        local.weight_source = Some(WeightSource::KmsSealedRamArchive {
            archive_path: PathBuf::from("/w.bin"),
            ram_dir: PathBuf::from("/ram"),
            expected_sha256: "a".repeat(64),
            kms: KmsConfig::new(
                "https://localhost:8443".to_string(),
                ca_pem.to_vec(),
                valid_pin.clone(),
                true,
            ),
        });
        assert!(local.validate().is_err());

        let mut bad_hex = config(AssuranceTier::ConfidentialCpu, uds());
        bad_hex.hpke_mode = HpkeMode::Required;
        bad_hex.weight_source = Some(WeightSource::KmsSealedRamArchive {
            archive_path: PathBuf::from("/w.bin"),
            ram_dir: PathBuf::from("/ram"),
            expected_sha256: "BAD".to_string(),
            kms: KmsConfig::new(
                "https://localhost:8443".to_string(),
                ca_pem.to_vec(),
                valid_pin.clone(),
                true,
            ),
        });
        assert!(bad_hex.validate().is_err());

        let mut no_fips = config(AssuranceTier::ConfidentialCpu, uds());
        no_fips.hpke_mode = HpkeMode::Required;
        no_fips.weight_source = Some(WeightSource::KmsSealedRamArchive {
            archive_path: PathBuf::from("/w.bin"),
            ram_dir: PathBuf::from("/ram"),
            expected_sha256: "a".repeat(64),
            kms: KmsConfig::new(
                "https://localhost:8443".to_string(),
                ca_pem.to_vec(),
                valid_pin,
                false,
            ),
        });
        assert!(no_fips.validate().is_err());
    }

    #[test]
    fn export_sinks_require_receipt_log_dir_and_confidential_fips() {
        let ca_pem = include_bytes!("../../ballast-crypto/tests/fixtures/test-ca-cert.pem");

        let mut oags_no_log = config(AssuranceTier::SovereignLocal, loopback());
        oags_no_log.oags_receipt_export = Some(SinkConfig::new(
            "https://localhost:8443/v1/oags".to_string(),
            ca_pem.to_vec(),
            None,
            false,
        ));
        assert!(oags_no_log.validate().is_err());

        oags_no_log.receipt_log_dir = Some(PathBuf::from("/tmp/receipts"));
        assert!(oags_no_log.validate().is_ok());

        let mut conf_oips_no_fips = config(AssuranceTier::ConfidentialCpu, uds());
        conf_oips_no_fips.hpke_mode = HpkeMode::Required;
        conf_oips_no_fips.oips_export = Some(SinkConfig::new(
            "https://localhost:8443/v1/oips".to_string(),
            ca_pem.to_vec(),
            None,
            false,
        ));
        assert!(conf_oips_no_fips.validate().is_err());

        let mut conf_oags_no_fips = config(AssuranceTier::ConfidentialCpu, uds());
        conf_oags_no_fips.hpke_mode = HpkeMode::Required;
        conf_oags_no_fips.receipt_log_dir = Some(PathBuf::from("/tmp/receipts"));
        conf_oags_no_fips.oags_receipt_export = Some(SinkConfig::new(
            "https://localhost:8443/v1/oags".to_string(),
            ca_pem.to_vec(),
            None,
            false,
        ));
        assert!(conf_oags_no_fips.validate().is_err());
    }

    #[test]
    fn receipt_segment_max_bytes_bounds_are_enforced() {
        let mut cfg = config(AssuranceTier::SovereignLocal, loopback());
        assert_eq!(
            cfg.receipt_segment_max_bytes,
            DEFAULT_RECEIPT_SEGMENT_MAX_BYTES
        );
        assert!(cfg.validate().is_ok());

        cfg.receipt_segment_max_bytes = MIN_RECEIPT_SEGMENT_MAX_BYTES;
        assert!(cfg.validate().is_ok());

        cfg.receipt_segment_max_bytes = MAX_RECEIPT_SEGMENT_MAX_BYTES;
        assert!(cfg.validate().is_ok());

        cfg.receipt_segment_max_bytes = MIN_RECEIPT_SEGMENT_MAX_BYTES.saturating_sub(1);
        assert!(matches!(cfg.validate(), Err(ProxyError::Config(_))));

        cfg.receipt_segment_max_bytes = MAX_RECEIPT_SEGMENT_MAX_BYTES.saturating_add(1);
        assert!(matches!(cfg.validate(), Err(ProxyError::Config(_))));
    }

    #[test]
    fn multi_lora_config_validates_bounds_and_rejects_confidential_non_isolating_backends() {
        let mut ok_cfg = config(AssuranceTier::SovereignLocal, loopback());
        ok_cfg.add_lora_adapter(
            "lora_01".to_string(),
            PathBuf::from("/adapters/lora_01"),
            "a".repeat(64),
        );
        assert!(ok_cfg.validate().is_ok());

        // Duplicate adapter_id rejected.
        let mut dup = config(AssuranceTier::SovereignLocal, loopback());
        dup.add_lora_adapter(
            "lora_01".to_string(),
            PathBuf::from("/adapters/lora_01"),
            "a".repeat(64),
        );
        dup.add_lora_adapter(
            "lora_01".to_string(),
            PathBuf::from("/adapters/lora_01b"),
            "b".repeat(64),
        );
        assert!(matches!(dup.validate(), Err(ProxyError::Config(_))));

        // Base model collision rejected.
        let mut collision = config(AssuranceTier::SovereignLocal, loopback());
        collision.add_lora_adapter(
            "model".to_string(),
            PathBuf::from("/adapters/base"),
            "a".repeat(64),
        );
        assert!(matches!(collision.validate(), Err(ProxyError::Config(_))));

        // > 32 adapters rejected.
        let mut too_many = config(AssuranceTier::SovereignLocal, loopback());
        for idx in 0..=32 {
            too_many.add_lora_adapter(
                format!("lora_{idx:02}"),
                PathBuf::from(format!("/adapters/lora_{idx:02}")),
                "a".repeat(64),
            );
        }
        assert!(matches!(too_many.validate(), Err(ProxyError::Config(_))));

        // Confidential tiers with multi-LoRA reject llama-cpp and mlx, allow vllm.
        for bad_backend in [BackendKind::LlamaCpp, BackendKind::Mlx] {
            let mut conf = config(AssuranceTier::ConfidentialCpu, uds());
            conf.backend = bad_backend;
            conf.hpke_mode = HpkeMode::Required;
            conf.add_lora_adapter(
                "lora_01".to_string(),
                PathBuf::from("/ram/lora_01"),
                "a".repeat(64),
            );
            assert!(matches!(conf.validate(), Err(ProxyError::Config(_))));
        }

        let mut conf_vllm = config(AssuranceTier::ConfidentialCpu, uds());
        conf_vllm.backend = BackendKind::Vllm;
        conf_vllm.hpke_mode = HpkeMode::Required;
        conf_vllm.add_lora_adapter(
            "lora_01".to_string(),
            PathBuf::from("/ram/lora_01"),
            "a".repeat(64),
        );
        assert!(conf_vllm.validate().is_ok());
    }
}

/// Pinned inputs for one sealed adapter and its private, empty ramfs directory.
#[derive(Debug, Clone)]
pub struct SealedLoraAdapter {
    pub adapter_id: String,
    pub archive_path: PathBuf,
    pub ram_dir: PathBuf,
    pub archive_sha256: String,
    pub expected_sha256: String,
    pub tee_policy_sha256: String,
}
