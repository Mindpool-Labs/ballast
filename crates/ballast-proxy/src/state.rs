// SPDX-License-Identifier: Apache-2.0

//! Startup validation and shared per-boot state for the proxy perimeter.

use crate::chat::PromptLimits;
use crate::ledger::{OagsLedger, LEDGER_MAX_ENTRIES};
use crate::receipt::{ReceiptChain, ReceiptLog};
use crate::upstream::UpstreamClient;
use crate::{ProxyConfig, ProxyError};
use ballast_attest::{AttestationConfig, AttestationService, BundleSigner, SovereignLocalProvider};
use ballast_core::endpoint::validate_endpoint;
use ballast_core::schema::WeightVerificationMode;
use ballast_core::{
    backend_isolation_mode, validate_startup, AssuranceTier, BackendIsolationMode, BackendKind,
    GuardrailConfig, HardwareTeeState, KvOffloadMode,
};
use ballast_crypto::keys::BootSecret;
use ballast_crypto::receipt::Ed25519Keypair;
use ballast_crypto::tls::{build_tls_server_config, TlsServerConfig};
use ballast_crypto::weights::{verify_weights_path, VerifiedWeights};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::Semaphore;

/// Monotonic effective clock: `effective_now = max(system_now, max_seen)`.
#[derive(Debug)]
pub struct MonotonicClock {
    max_seen: AtomicU64,
}

impl MonotonicClock {
    /// Starts the clock at the boot time.
    #[must_use]
    pub const fn new(boot_unix: u64) -> Self {
        Self {
            max_seen: AtomicU64::new(boot_unix),
        }
    }

    /// Records `system_now` and returns the effective time. Never moves backwards.
    #[must_use]
    pub fn effective_now(&self, system_now: u64) -> u64 {
        let previous = self.max_seen.fetch_max(system_now, Ordering::SeqCst);
        previous.max(system_now)
    }
}

/// Shared, immutable-after-boot state plus the per-boot mutable ledgers.
#[derive(Debug)]
pub struct ProxyState {
    pub(crate) assurance_tier: AssuranceTier,
    pub(crate) backend: BackendKind,
    pub(crate) model_id: String,
    pub(crate) upstream: UpstreamClient,
    pub(crate) trusted_issuers: HashMap<String, [u8; 32]>,
    pub(crate) max_grant_ttl_secs: u64,
    pub(crate) max_request_body_bytes: usize,
    pub(crate) prompt_limits: PromptLimits,
    pub(crate) max_concurrency: usize,
    pub(crate) inflight: Arc<Semaphore>,
    pub(crate) clock: MonotonicClock,
    pub(crate) ledger: OagsLedger,
    pub(crate) boot_secret: BootSecret,
    pub(crate) instance_key: Arc<Ed25519Keypair>,
    pub(crate) audience: String,
    pub(crate) boot_unix: u64,
    pub(crate) request_seq: AtomicU64,
    pub(crate) tenant_lock: Mutex<Option<String>>,
    pub(crate) receipts: Mutex<ReceiptChain>,
    pub(crate) receipt_log_enabled: bool,
    pub(crate) attestation: Arc<AttestationService>,
    pub(crate) tls: TlsServerConfig,
    pub(crate) weights: VerifiedWeights,
}

impl ProxyState {
    /// Validates the configuration and builds the per-boot state.
    ///
    /// Checks, in order: field bounds, TLS 1.3 build (with FIPS when required), weight
    /// measurement, startup guardrails, the Phase 1 tier, upstream endpoint policy, the
    /// attestation service, and the optional durable receipt log.
    ///
    /// # Errors
    /// Returns [`ProxyError`] on the first failed startup invariant. No listener is bound here.
    pub fn new(config: ProxyConfig) -> Result<Self, ProxyError> {
        config.validate()?;
        let tls = build_tls_server_config(
            &config.tls_cert_pem,
            config.tls_key_pem.as_slice(),
            config.require_fips,
        )?;
        let weights = verify_weights_path(
            &config.weights_dir,
            config.expected_weights_sha256.as_deref(),
        )?;
        validate_startup(&GuardrailConfig {
            assurance_tier: config.assurance_tier,
            backend: config.backend,
            fips_tls_active: tls.fips_active(),
            kv_offload: KvOffloadMode::Disabled,
            hardware_tee: HardwareTeeState::None,
            weight_verification: weights.verification_mode(),
            verified_weight_sha256: Some(weights.manifest_sha256().to_string()),
        })?;
        if config.assurance_tier != AssuranceTier::SovereignLocal {
            return Err(ProxyError::ConfidentialTierUnavailable);
        }
        validate_endpoint(
            &config.upstream,
            config.assurance_tier,
            config.allow_loopback_upstream,
        )?;

        let boot_unix = now_unix()?;
        let boot_secret = BootSecret::generate()?;
        let instance_key = Arc::new(Ed25519Keypair::generate()?);
        let audience = instance_key.verifying_key_sha256_hex();

        let attest_cfg = AttestationConfig::from_verified(
            config.assurance_tier,
            config.model_id.clone(),
            &tls,
            &weights,
            config.attestation_max_concurrency,
            config.attestation_timeout,
        )?;
        let signer: Arc<dyn BundleSigner> = instance_key.clone();
        let attestation = Arc::new(AttestationService::new(
            attest_cfg,
            Arc::new(SovereignLocalProvider),
            signer,
        )?);

        tracing::info!(
            assurance_tier = "sovereign-local",
            backend = ?config.backend,
            "proxy state initialized"
        );
        let receipt_log = match &config.receipt_log_dir {
            Some(dir) => {
                // The boot record is bound to this instance key, so its nonce is the audience.
                let boot_bundle = attestation.build_bundle(&audience, boot_unix)?;
                let line = serde_json::to_vec(&boot_bundle)?;
                Some(ReceiptLog::create(dir, boot_unix, &audience, &line)?)
            }
            None => None,
        };

        Ok(Self {
            assurance_tier: config.assurance_tier,
            backend: config.backend,
            model_id: config.model_id,
            upstream: UpstreamClient::new(config.upstream, config.upstream_timeout),
            trusted_issuers: config.trusted_issuers,
            max_grant_ttl_secs: config.max_grant_ttl_secs,
            max_request_body_bytes: config.max_request_body_bytes,
            prompt_limits: PromptLimits {
                per_message: config.template_overhead_per_message,
                fixed: config.template_overhead_fixed,
            },
            max_concurrency: config.max_concurrency,
            inflight: Arc::new(Semaphore::new(config.max_concurrency)),
            clock: MonotonicClock::new(boot_unix),
            ledger: OagsLedger::new(LEDGER_MAX_ENTRIES),
            boot_secret,
            instance_key,
            audience,
            boot_unix,
            request_seq: AtomicU64::new(0),
            tenant_lock: Mutex::new(None),
            receipt_log_enabled: receipt_log.is_some(),
            receipts: Mutex::new(ReceiptChain::new(receipt_log)),
            attestation,
            tls,
            weights,
        })
    }

    /// Returns the lowercase hex SHA-256 of this boot's receipt verifying key (the grant audience).
    #[must_use]
    pub fn audience(&self) -> &str {
        &self.audience
    }

    /// Returns the shared rustls server configuration for the TLS listener.
    #[must_use]
    pub fn tls_config(&self) -> Arc<tokio_rustls::rustls::ServerConfig> {
        Arc::clone(self.tls.config())
    }

    /// Returns the attestation service mounted at `GET /.well-known/attestation`.
    #[must_use]
    pub fn attestation(&self) -> Arc<AttestationService> {
        Arc::clone(&self.attestation)
    }

    /// Returns the weight manifest mode recorded in receipts and attestation.
    #[must_use]
    pub const fn weight_verification(&self) -> WeightVerificationMode {
        self.weights.verification_mode()
    }

    /// Returns the Unix time recorded at boot.
    #[must_use]
    pub const fn boot_unix(&self) -> u64 {
        self.boot_unix
    }

    /// Returns the request ID the client supplied when valid, otherwise a generated ID.
    pub(crate) fn request_id(&self, supplied: Option<&str>) -> String {
        if let Some(value) = supplied.filter(|value| valid_request_id(value)) {
            return value.to_string();
        }
        let seq = self.request_seq.fetch_add(1, Ordering::Relaxed);
        format!("req_{:016x}{seq:016x}", self.boot_unix)
    }

    /// Returns `true` when the single-tenant lock would admit `tenant_id`. Claims nothing.
    ///
    /// Other backends always admit. Callers must still call [`Self::claim_tenant`] before use.
    pub(crate) fn tenant_admissible(&self, tenant_id: &str) -> bool {
        if backend_isolation_mode(self.backend) != BackendIsolationMode::SingleTenantProcessLock {
            return true;
        }
        let Ok(locked) = lock(&self.tenant_lock) else {
            return false;
        };
        locked.as_deref().is_none_or(|current| current == tenant_id)
    }

    /// Claims the single-tenant lock for `tenant_id` when it is free or already held by it.
    /// Other backends always admit. The check and the claim happen under one mutex.
    pub(crate) fn claim_tenant(&self, tenant_id: &str) -> bool {
        if backend_isolation_mode(self.backend) != BackendIsolationMode::SingleTenantProcessLock {
            return true;
        }
        let Ok(mut locked) = lock(&self.tenant_lock) else {
            return false;
        };
        match locked.as_deref() {
            None => {
                *locked = Some(tenant_id.to_string());
                true
            }
            Some(current) => current == tenant_id,
        }
    }

    /// Returns the number of in-flight inference requests.
    pub(crate) fn in_flight(&self) -> usize {
        self.max_concurrency
            .saturating_sub(self.inflight.available_permits())
    }
}

/// Locks a std mutex and maps poisoning to an internal error.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>, ProxyError> {
    mutex
        .lock()
        .map_err(|_| ProxyError::Internal("state lock poisoned"))
}

/// Returns the current Unix time in whole seconds.
pub(crate) fn now_unix() -> Result<u64, ProxyError> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .map_err(|_| ProxyError::Config("system clock is before the Unix epoch"))
}

/// Accepts 1-128 ASCII characters from `[A-Za-z0-9._-]`.
fn valid_request_id(value: &str) -> bool {
    (1..=128).contains(&value.len())
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::ProxyState;
    use crate::ProxyConfig;
    use ballast_core::endpoint::BackendEndpoint;
    use ballast_core::secrets::SecretBytes;
    use ballast_core::BackendKind;
    use ballast_crypto::receipt::Ed25519Keypair;
    use std::collections::HashMap;
    use std::error::Error;
    use std::net::SocketAddr;
    use std::path::Path;
    use std::sync::Arc;

    /// Builds a state with a loopback endpoint that is validated but never dialed.
    pub(crate) fn offline_state(
        backend: BackendKind,
        tweak: impl FnOnce(&mut ProxyConfig),
    ) -> Result<(Arc<ProxyState>, Ed25519Keypair, tempfile::TempDir), Box<dyn Error>> {
        let fixtures =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../ballast-crypto/tests/fixtures");
        let cert = std::fs::read(fixtures.join("test-leaf-cert.pem"))?;
        let key = std::fs::read(fixtures.join("test-leaf-key.pem"))?;
        let weights = tempfile::tempdir()?;
        std::fs::write(weights.path().join("w.bin"), b"weights")?;
        let issuer = Ed25519Keypair::generate()?;
        let mut trusted = HashMap::new();
        trusted.insert("issuer-1".to_string(), issuer.verifying_key_bytes());
        let endpoint = BackendEndpoint::LoopbackTcp(SocketAddr::from(([127, 0, 0, 1], 9)));
        let mut config = ProxyConfig::sovereign_local(
            backend,
            endpoint,
            "test-model".to_string(),
            trusted,
            weights.path().to_path_buf(),
            cert,
            SecretBytes::new(key),
        );
        config.allow_loopback_upstream = true;
        tweak(&mut config);
        Ok((Arc::new(ProxyState::new(config)?), issuer, weights))
    }
}
