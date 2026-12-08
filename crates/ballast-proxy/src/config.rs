// SPDX-License-Identifier: Apache-2.0

//! Operator-supplied proxy configuration and its fail-closed bounds check.

use crate::ProxyError;
use ballast_core::endpoint::BackendEndpoint;
use ballast_core::secrets::SecretBytes;
use ballast_core::{AssuranceTier, BackendKind};
use std::collections::HashMap;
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

const MAX_BODY_LIMIT_BYTES: usize = 16 * 1024 * 1024;
const MAX_MODEL_ID_BYTES: usize = 256;

/// Full startup configuration for one proxy instance.
///
/// Build it with [`ProxyConfig::sovereign_local`], then adjust fields if needed.
#[derive(Debug)]
pub struct ProxyConfig {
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
    /// Local weight directory measured at startup.
    pub weights_dir: PathBuf,
    /// Optional expected weight manifest digest (64 lowercase hex).
    pub expected_weights_sha256: Option<String>,
    /// Require FIPS-active TLS. Fails closed when `ServerConfig::fips()` is false.
    pub require_fips: bool,
    /// PEM certificate chain for the listener.
    pub tls_cert_pem: Vec<u8>,
    /// PEM private key for the listener, held in a zeroizing buffer.
    pub tls_key_pem: SecretBytes,
    /// Concurrency bound for the attestation endpoint.
    pub attestation_max_concurrency: usize,
    /// Deadline for one attestation request.
    pub attestation_timeout: Duration,
}

impl ProxyConfig {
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
            weights_dir,
            expected_weights_sha256: None,
            require_fips: false,
            tls_cert_pem,
            tls_key_pem,
            attestation_max_concurrency: DEFAULT_ATTESTATION_CONCURRENCY,
            attestation_timeout: DEFAULT_ATTESTATION_TIMEOUT,
        }
    }

    /// Checks the bounds of every numeric and textual field.
    ///
    /// # Errors
    /// Returns [`ProxyError::Config`] naming the first out-of-bounds field.
    pub fn validate(&self) -> Result<(), ProxyError> {
        if self.model_id.is_empty() || self.model_id.len() > MAX_MODEL_ID_BYTES {
            return Err(ProxyError::Config("model_id must be 1-256 bytes"));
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
        if self.upstream_timeout.is_zero() {
            return Err(ProxyError::Config("upstream_timeout must be non-zero"));
        }
        if self.trusted_issuers.is_empty() {
            return Err(ProxyError::Config(
                "at least one trusted issuer is required",
            ));
        }
        if self.tls_cert_pem.is_empty() || self.tls_key_pem.is_empty() {
            return Err(ProxyError::Config("TLS certificate and key are required"));
        }
        Ok(())
    }
}
