// SPDX-License-Identifier: Apache-2.0

//! Startup validation and shared per-boot state for the proxy perimeter.

use crate::chat::PromptLimits;
use crate::config::{HpkeMode, LoraAdapterConfig, WeightSource};
use crate::export::ExportHandles;
use crate::kms::{BootstrapBundleBuilder, HttpAttestedKeyProvider};
use crate::ledger::{OagsLedger, LEDGER_MAX_ENTRIES};
use crate::metrics::ProxyMetrics;
use crate::receipt::{ReceiptChain, ReceiptLog};
use crate::reload::{
    record_worker_failure, reload_from_disk, IssuerKeyring, PolicySnapshot, ReloadError,
    ReloadSources, RevocationSet,
};
use crate::replay::HpkeReplayCache;
use crate::upstream::UpstreamClient;
use crate::{ProxyConfig, ProxyError};
use ballast_attest::verify::parse_hardware_tee;
use ballast_attest::{
    build_kms_bootstrap_bundle, AttestError, AttestationConfig, AttestationProvider,
    AttestationService, BundleSigner, ConfigfsTsmProvider, GpuCcProvider, NvidiaCcSocketCollector,
    OfflinePkiQuoteVerifier, SovereignLocalProvider,
};
use ballast_core::endpoint::{validate_endpoint, validate_endpoint_pre_spawn, BackendEndpoint};
use ballast_core::schema::{
    assurance_tier_str, validate_measured_adapters, MeasuredAdapterV1, WeightVerificationMode,
};
use ballast_core::{
    backend_isolation_mode, disable_core_dumps, validate_startup, AssuranceTier,
    BackendIsolationMode, BackendKind, GuardrailConfig,
};
use ballast_crypto::hpke::{RecipientKeypair, VerifiedHpkeKey};
use ballast_crypto::keys::BootSecret;
use ballast_crypto::receipt::Ed25519Keypair;
use ballast_crypto::sealed_weights::{
    unseal_weights_to_ram, FileWeightKeyProvider, RamWeightsGuard,
};
use ballast_crypto::tls::{build_tls_server_config_with_pq_policy, PqTlsPolicy, TlsServerConfig};
use ballast_crypto::weights::{verify_weights_path, VerifiedWeights};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{Notify, Semaphore};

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

/// RAII guard that tracks an in-flight receipt write on [`ProxyState`].
pub(crate) struct PendingReceiptGuard {
    pub(crate) state: Arc<ProxyState>,
}

impl Drop for PendingReceiptGuard {
    fn drop(&mut self) {
        if self.state.pending_receipts.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.state.receipts_drained.notify_waiters();
        }
    }
}

/// Result of resolving a requested model name against the instance's base model and `LoRA` adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ResolvedModel {
    Base,
    Adapter(String),
}

impl ResolvedModel {
    pub(crate) fn into_adapter_sha256(self) -> Option<String> {
        match self {
            Self::Base => None,
            Self::Adapter(digest) => Some(digest),
        }
    }
}

/// Shared, immutable-after-boot state plus the per-boot mutable ledgers.
#[derive(Debug)]
pub struct ProxyState {
    pub(crate) circuit: crate::circuit::Circuit,
    pub(crate) limits: Arc<crate::ratelimit::Limits>,
    pub(crate) shutdown: tokio::sync::watch::Sender<(u64, bool)>,
    pub(crate) restrictions: Box<crate::restrictions::Restrictions>,
    pub(crate) boot_probe: Option<crate::server::Probe>,
    pub(crate) probe_listen: Option<std::net::SocketAddr>,
    pub(crate) drain_timeout: Duration,
    pub(crate) health_grace: Duration,
    pub(crate) last_healthy: Mutex<Option<std::time::Instant>>,
    pub(crate) draining: std::sync::atomic::AtomicBool,
    pub(crate) interrupted: std::sync::atomic::AtomicBool,
    pub(crate) client_ca: Option<PathBuf>,
    pub(crate) client_crl: Option<PathBuf>,
    pub(crate) trust: std::sync::RwLock<(u64, Arc<tokio_rustls::rustls::ServerConfig>)>,
    pub(crate) require_pq: bool,

    pub(crate) assurance_tier: AssuranceTier,
    pub(crate) backend: BackendKind,
    pub(crate) model_id: String,
    pub(crate) lora_adapters: Vec<MeasuredAdapterV1>,
    ram_adapters: Mutex<Vec<RamWeightsGuard>>,
    pub(crate) upstream: UpstreamClient,
    pub(crate) reload_sources: ReloadSources,
    pub(crate) reload_lock: Mutex<()>,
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
    /// Unsealed RAM weights. Dropping the guard removes the unsealed files.
    #[cfg(unix)]
    pub(crate) ram_weights: Mutex<Option<RamWeightsGuard>>,
    pub(crate) pending_receipts: AtomicUsize,
    pub(crate) receipts_drained: Notify,
    pub(crate) embeddings_enabled: bool,
    pub(crate) metrics_bearer_token: Option<ballast_core::secrets::SecretBytes>,
    pub(crate) metrics: ProxyMetrics,
    pub(crate) hpke_mode: HpkeMode,
    pub(crate) hpke: Option<RecipientKeypair>,
    pub(crate) l5: Option<ballast_crypto::hpke_pq::MlKem1024Keypair>,
    pub(crate) pq: Option<Box<ballast_crypto::hpke_pq::PqRecipientKeypair>>,
    pub(crate) pq_replay_cap: usize,
    pub(crate) pq_replay: Mutex<std::collections::HashSet<[u8; 32]>>,
    pub(crate) hpke_replay: HpkeReplayCache,
    oips_export: Option<crate::export::SinkConfig>,
    oags_receipt_export: Option<crate::export::SinkConfig>,
    pub(crate) exporters: ExportHandles,
}

/// A validated `sovereign-local` proxy state whose supervised upstream socket has not yet been
/// bound by the spawned backend process.
///
/// This typestate cannot be passed to [`crate::serve_tls`] or [`crate::build_router`] until
/// [`Self::verify_and_finalize`] validates the bound upstream endpoint fail-closed.
#[derive(Debug)]
pub struct PendingProxyState {
    state: ProxyState,
    endpoint: BackendEndpoint,
    tier: AssuranceTier,
    allow_loopback_upstream: bool,
    effective_weights_dir: PathBuf,
    lora_modules: Vec<(String, PathBuf)>,
}

impl PendingProxyState {
    /// Returns the effective weights directory for `{BALLAST_WEIGHTS_DIR}` substitution
    /// (the unsealed `weights/` subdirectory when sealed RAM weights are active, else `--weights-path`).
    #[must_use]
    pub fn weights_dir(&self) -> &Path {
        &self.effective_weights_dir
    }

    /// Returns the sorted `(adapter_id, weights_dir)` pairs for `{BALLAST_LORA_MODULES}` substitution.
    #[must_use]
    pub fn lora_modules(&self) -> &[(String, PathBuf)] {
        &self.lora_modules
    }

    /// Deterministically wipes any unsealed RAM weights held by this pending state.
    pub fn wipe_ram_weights(&self) {
        self.state.wipe_ram_weights();
    }

    /// Runs full fail-closed [`validate_endpoint`] and transitions into a serve-ready [`ProxyState`].
    ///
    /// # Errors
    /// Returns [`ProxyError`] if the upstream endpoint fails validation.
    pub fn verify_and_finalize(self) -> Result<ProxyState, ProxyError> {
        validate_endpoint(&self.endpoint, self.tier, self.allow_loopback_upstream)?;
        Ok(self.state)
    }
}

impl ProxyState {
    /// Validates the configuration and builds the per-boot state without outbound exporters.
    ///
    /// Checks, in order: field bounds and tier rules, core dump policy, upstream endpoint policy,
    /// TLS 1.3 build (FIPS forced on for confidential tiers), hardware TEE probe, instance key
    /// generation, weight load (including staged KMS key release when configured), startup
    /// guardrails, serving HPKE keypair and attestation service, and optional durable receipt log.
    ///
    /// Call [`Self::spawn_configured_exporters`] inside an async runtime before serving to activate
    /// any validated OIPS/OAGS sinks declared in `config`.
    ///
    /// # Errors
    /// Returns [`ProxyError`] on the first failed startup invariant. No listener is bound here.
    pub fn new(config: ProxyConfig) -> Result<Self, ProxyError> {
        Self::new_inner(config, false)
    }

    /// Builds a `sovereign-local` [`PendingProxyState`] for supervised local backend startup.
    ///
    /// Validates the upstream parent directory (without requiring the socket file to exist yet),
    /// builds TLS/attestation/weights state, and returns a [`PendingProxyState`] that cannot be
    /// served until [`PendingProxyState::verify_and_finalize`] passes full endpoint validation.
    ///
    /// # Errors
    /// Returns [`ProxyError`] if `config.assurance_tier != AssuranceTier::SovereignLocal` or any
    /// startup invariant fails.
    pub fn new_pending_upstream(config: ProxyConfig) -> Result<PendingProxyState, ProxyError> {
        if config.assurance_tier != AssuranceTier::SovereignLocal {
            return Err(ProxyError::Config(
                "supervised pending-upstream startup is only permitted in sovereign-local tier",
            ));
        }
        let endpoint = config.upstream.clone();
        let tier = config.assurance_tier;
        let allow_loopback_upstream = config.allow_loopback_upstream;
        let fallback_weights_dir = match &config.weight_source {
            Some(WeightSource::LocalDir { path, .. }) => path.clone(),
            _ => config.weights_dir.clone(),
        };
        let mut lora_modules: Vec<(String, PathBuf)> = config
            .lora_adapters
            .iter()
            .map(|adapter| (adapter.adapter_id.clone(), adapter.weights_dir.clone()))
            .collect();
        lora_modules.sort_by(|a, b| a.0.cmp(&b.0));
        let state = Self::new_inner(config, true)?;
        #[cfg(unix)]
        let effective_weights_dir = state
            .unsealed_weights_path()
            .unwrap_or(fallback_weights_dir);
        #[cfg(not(unix))]
        let effective_weights_dir = fallback_weights_dir;
        Ok(PendingProxyState {
            state,
            endpoint,
            tier,
            allow_loopback_upstream,
            effective_weights_dir,
            lora_modules,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn new_inner(config: ProxyConfig, pre_spawn: bool) -> Result<Self, ProxyError> {
        config.validate()?;
        let boot_probe = if tokio::runtime::Handle::try_current().is_ok() {
            config
                .probe_listen
                .map(crate::server::Probe::start)
                .transpose()?
        } else {
            None
        };
        disable_core_dumps()?;
        let tier = config.assurance_tier;
        if pre_spawn {
            validate_endpoint_pre_spawn(&config.upstream, tier, config.allow_loopback_upstream)?;
        } else {
            validate_endpoint(&config.upstream, tier, config.allow_loopback_upstream)?;
        }

        let require_fips = config.require_fips || tier != AssuranceTier::SovereignLocal;
        let l5_mode = config.tls_policy == PqTlsPolicy::RequirePqL5;
        let require_pq =
            l5_mode || config.hpke_policy == Some(ballast_crypto::hpke_pq::HpkePolicy::RequirePq);
        let pq_policy = if require_pq && !l5_mode {
            PqTlsPolicy::RequirePq
        } else {
            config.tls_policy
        };
        let tls = build_tls_server_config_with_pq_policy(
            &config.tls_cert_pem,
            config.tls_key_pem.as_slice(),
            require_fips,
            pq_policy,
        )?;
        let tls = ballast_crypto::tls::server_config_with_client_trust(
            tls.resolver().clone(),
            require_fips,
            pq_policy,
            config.client_ca_file.as_deref(),
            config.client_crl_file.as_deref(),
        )?
        .with_http2(config.http2);
        let provider = select_provider(&config)?;
        let mut startup_challenge = [0u8; 64];
        ballast_crypto::fill_random(&mut startup_challenge)?;
        let tee = provider.collect_evidence_for_transcript(&startup_challenge)?;

        let boot_unix = now_unix()?;
        let boot_secret = BootSecret::generate()?;
        let mut instance_key = Ed25519Keypair::generate()?;
        if config.hybrid_signing || l5_mode {
            instance_key.hybrid = Some(ballast_crypto::receipt::MlDsa87Keypair::generate()?);
        }
        let instance_key = Arc::new(instance_key);
        let l5 = l5_mode
            .then(ballast_crypto::hpke_pq::MlKem1024Keypair::generate)
            .transpose()?;
        let audience = instance_key.verifying_key_sha256_hex();

        let (weights, ram_weights) = load_weights(&config, &tls, &provider, &instance_key)?;
        let mut lora_adapters =
            measure_lora_adapters(tier, &config.model_id, &config.lora_adapters)?;
        let ram_adapters =
            load_sealed_adapters(&config, &tls, &provider, &instance_key, &mut lora_adapters)?;
        validate_startup(&GuardrailConfig {
            assurance_tier: tier,
            backend: config.backend,
            fips_tls_active: tls.fips_active(),
            kv_offload: config.kv_offload,
            hardware_tee: tee.state(),
            weight_verification: weights.verification_mode(),
            verified_weight_sha256: Some(weights.manifest_sha256().to_string()),
        })?;

        let pq = config
            .hpke_policy
            .filter(|_| !l5_mode)
            .map(|_| ballast_crypto::hpke_pq::PqRecipientKeypair::generate().map(Box::new))
            .transpose()?;
        let hpke_mode = match (require_pq, pq.is_some(), config.hpke_mode) {
            (true, _, _) => HpkeMode::Required,
            (false, true, HpkeMode::Disabled) => HpkeMode::Optional,
            (_, _, mode) => mode,
        };
        let hpke = match hpke_mode {
            _ if require_pq => None,
            HpkeMode::Disabled => None,
            HpkeMode::Optional | HpkeMode::Required => Some(RecipientKeypair::generate()?),
        };

        let mut attest_cfg = AttestationConfig::from_verified(
            tier,
            config.model_id.clone(),
            &tls,
            &weights,
            config.attestation_max_concurrency,
            config.attestation_timeout,
        )?
        .with_runtime_posture(config.backend, config.kv_offload)
        .with_lora_adapters(lora_adapters.clone())?;
        if let Some(key) = &l5 {
            attest_cfg = attest_cfg.with_mlkem(key);
        }
        if let Some(keypair) = &pq {
            attest_cfg = attest_cfg.with_pq_key(keypair.public_key());
        }
        if let Some(keypair) = &hpke {
            attest_cfg = attest_cfg.with_hpke_public_key(keypair.public_key());
        }
        let signer: Arc<dyn BundleSigner> = instance_key.clone();
        let attestation = Arc::new(AttestationService::new(attest_cfg, provider, signer)?);

        tracing::info!(
            assurance_tier = assurance_tier_str(tier),
            backend = ?config.backend,
            hpke_mode = ?config.hpke_mode,
            "proxy state initialized"
        );
        let receipt_log = match &config.receipt_log_dir {
            Some(dir) => {
                // The boot record is bound to this instance key, so its nonce is the audience.
                let boot_bundle = attestation.build_bundle(&audience, boot_unix)?;
                let line = serde_json::to_vec(&boot_bundle)?;
                Some(ReceiptLog::create(
                    dir,
                    boot_unix,
                    &audience,
                    &line,
                    config.receipt_segment_max_bytes,
                )?)
            }
            None => None,
        };

        let initial_keyring = match config.oags_issuer_keys_file.as_deref() {
            Some(path) => IssuerKeyring::load_from_file(path)?,
            None => IssuerKeyring::from_legacy_map(&config.trusted_issuers)?,
        };
        let initial_revocations = match config.revoked_grants_file.as_deref() {
            Some(path) => RevocationSet::load_from_file(path)?,
            None => RevocationSet::default(),
        };
        let initial_policy = PolicySnapshot {
            generation: 0,
            issuer_keyring: initial_keyring,
            revoked_grants: initial_revocations,
            admission_paused: false,
        };
        let reload_sources = ReloadSources {
            tls_cert_path: config.tls_cert_path,
            tls_key_path: config.tls_key_path,
            oags_issuer_keys_file: config.oags_issuer_keys_file,
            revoked_grants_file: config.revoked_grants_file,
            fail_closed_on_reload_error: config.fail_closed_on_reload_error,
        };

        Ok(Self {
            circuit: crate::circuit::Circuit::new(
                config.upstream_cb_failures,
                config.upstream_cb_cooldown_secs,
            ),
            limits: Arc::new(crate::ratelimit::Limits::new(
                config.tenant_rpm,
                config.tenant_tpm,
                config.tenant_max_concurrency,
            )),
            shutdown: tokio::sync::watch::channel((0, false)).0,
            restrictions: Box::new(crate::restrictions::Restrictions::new(
                config.restriction_snapshot_file,
                config.restriction_clearance,
            )),
            boot_probe,
            probe_listen: config.probe_listen,
            drain_timeout: Duration::from_secs(config.shutdown_drain_secs),
            health_grace: Duration::from_secs(config.upstream_health_grace_secs),
            last_healthy: Mutex::new(None),
            draining: false.into(),
            interrupted: false.into(),
            client_ca: config.client_ca_file,
            client_crl: config.client_crl_file,
            trust: std::sync::RwLock::new((0, tls.config().clone())),
            require_pq,
            assurance_tier: tier,
            backend: config.backend,
            model_id: config.model_id,
            lora_adapters,
            ram_adapters: Mutex::new(ram_adapters),
            upstream: UpstreamClient::new(config.upstream, config.upstream_timeout),
            reload_sources,
            reload_lock: Mutex::new(()),
            max_grant_ttl_secs: config.max_grant_ttl_secs,
            max_request_body_bytes: config.max_request_body_bytes,
            prompt_limits: PromptLimits {
                per_message: config.template_overhead_per_message,
                fixed: config.template_overhead_fixed,
                max_prompt_bytes: config.max_request_body_bytes,
            },
            max_concurrency: config.max_concurrency,
            inflight: Arc::new(Semaphore::new(config.max_concurrency)),
            clock: MonotonicClock::new(boot_unix),
            ledger: OagsLedger::with_policy(LEDGER_MAX_ENTRIES, initial_policy),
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
            #[cfg(unix)]
            ram_weights: Mutex::new(ram_weights),
            pending_receipts: AtomicUsize::new(0),
            receipts_drained: Notify::new(),
            embeddings_enabled: config.embeddings_enabled,
            metrics_bearer_token: config.metrics_bearer_token,
            metrics: ProxyMetrics::default(),
            hpke_mode,
            l5,
            pq,
            pq_replay_cap: 1_048_576,
            pq_replay: Mutex::default(),
            hpke,
            hpke_replay: HpkeReplayCache::new(),
            oips_export: config.oips_export,
            oags_receipt_export: config.oags_receipt_export,
            exporters: ExportHandles::default(),
        })
    }

    /// Spawns background TLS 1.3 OIPS and OAGS export tasks strictly from the validated
    /// [`ProxyConfig`] held by this state.
    ///
    /// OAGS receipt export is only activated when the durable receipt log is enabled.
    ///
    /// # Errors
    /// Returns [`ProxyError`] if exporter TLS configuration fails.
    pub fn spawn_configured_exporters(&mut self) -> Result<(), ProxyError> {
        let oips = self.oips_export.take();
        let oags = if self.receipt_log_enabled {
            self.oags_receipt_export.take()
        } else {
            let _ = self.oags_receipt_export.take();
            None
        };
        self.exporters = crate::export::spawn_exporters(oips, oags)?;
        Ok(())
    }

    /// Test-only hook for injecting in-memory export channels.
    #[cfg(test)]
    pub(crate) fn set_exporters_for_test(&mut self, handles: ExportHandles) {
        self.exporters = handles;
    }

    /// Returns the non-blocking OIPS and OAGS export handles.
    #[must_use]
    pub const fn exporters(&self) -> &ExportHandles {
        &self.exporters
    }

    /// Returns the directory that holds unsealed weights in RAM, when the weights are sealed.
    #[cfg(unix)]
    #[must_use]
    pub fn unsealed_weights_path(&self) -> Option<std::path::PathBuf> {
        self.ram_weights
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(RamWeightsGuard::weights_path))
    }

    /// Deterministically wipes any unsealed RAM weights guard held by this state.
    pub fn wipe_ram_weights(&self) {
        #[cfg(unix)]
        if let Ok(mut adapters) = self.ram_adapters.lock() {
            adapters.clear();
        }
        if let Ok(mut guard) = self.ram_weights.lock() {
            let _ = guard.take();
        }
    }

    /// Waits up to `timeout` for all in-flight blocking receipt writes to complete.
    pub async fn wait_pending_receipts(&self, timeout: Duration) {
        let _ = tokio::time::timeout(timeout, self.flush_pending_receipts()).await;
    }

    pub(crate) async fn flush_pending_receipts(&self) {
        loop {
            let notified = self.receipts_drained.notified();
            if self.pending_receipts.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }

    pub(crate) fn begin_pending_receipt(self: &Arc<Self>) -> PendingReceiptGuard {
        self.pending_receipts.fetch_add(1, Ordering::AcqRel);
        PendingReceiptGuard {
            state: Arc::clone(self),
        }
    }

    /// Returns the raw X25519 public key clients seal requests to, when HPKE is enabled.
    #[must_use]
    pub fn hpke_public_key(&self) -> Option<[u8; 32]> {
        self.hpke
            .as_ref()
            .map(|keypair| keypair.public_key().public_key_bytes())
    }

    /// Returns the raw Ed25519 verifying key that signs receipts for this boot.
    #[must_use]
    pub fn receipt_verifying_key(&self) -> [u8; 32] {
        self.instance_key.verifying_key_bytes()
    }

    /// Returns the lowercase hex SHA-256 of this boot's receipt verifying key (the grant audience).
    #[must_use]
    pub fn audience(&self) -> &str {
        &self.audience
    }

    /// Returns the shared rustls server configuration for the TLS listener.
    #[must_use]
    pub fn tls_config(&self) -> Arc<tokio_rustls::rustls::ServerConfig> {
        self.trust
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .1
            .clone()
    }

    /// Returns the immutable lowercase hex SHA-256 of the boot TLS leaf SPKI.
    #[must_use]
    pub fn tls_spki_sha256(&self) -> &str {
        self.tls.spki_sha256()
    }

    /// Atomically validates and applies a `SIGHUP` reload of TLS certs, issuer keyring, and
    /// revocation list.
    ///
    /// # Errors
    /// Returns [`ReloadError`] if any configured input fails validation or file I/O.
    pub fn reload_policy_and_tls(&self) -> Result<u64, ReloadError> {
        reload_from_disk(self)
    }

    /// Records a `SIGHUP` reload worker failure (e.g., `spawn_blocking` panic or cancellation),
    /// updating reload error metrics and pausing admissions when `--fail-closed-on-reload-error`
    /// is enabled.
    pub fn record_reload_worker_failure(&self) {
        record_worker_failure(self);
    }

    /// Returns the active policy generation counter.
    #[must_use]
    pub fn policy_generation(&self) -> u64 {
        self.ledger.current_generation()
    }

    /// Returns `true` when new OAGS admissions are paused fail-closed after a reload error.
    #[must_use]
    pub fn is_admission_paused(&self) -> bool {
        self.ledger.is_admission_paused()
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

    /// Resolves a requested model against the base model and verified startup `LoRA` adapters.
    ///
    /// Returns [`ResolvedModel::Base`] for the base model, [`ResolvedModel::Adapter`] for a
    /// configured `LoRA` adapter, or `None` when `requested_model` is not served by this instance.
    pub(crate) fn resolve_served_model(&self, requested_model: &str) -> Option<ResolvedModel> {
        if requested_model == self.model_id {
            return Some(ResolvedModel::Base);
        }
        self.lora_adapters
            .iter()
            .find(|adapter| adapter.adapter_id == requested_model)
            .map(|adapter| ResolvedModel::Adapter(adapter.manifest_sha256.clone()))
    }

    /// Returns the number of in-flight inference requests.
    pub(crate) fn in_flight(&self) -> usize {
        self.max_concurrency
            .saturating_sub(self.inflight.available_permits())
    }
}

fn load_sealed_adapters(
    config: &ProxyConfig,
    tls: &TlsServerConfig,
    provider: &Arc<dyn AttestationProvider>,
    instance: &Arc<Ed25519Keypair>,
    measured: &mut Vec<MeasuredAdapterV1>,
) -> Result<Vec<RamWeightsGuard>, ProxyError> {
    let mut guards = Vec::new();
    for a in &config.sealed_lora_adapters {
        let mut kms = config
            .lora_kms
            .clone()
            .ok_or(ProxyError::Config("missing LoRA KMS"))?;
        kms.require_fips = true;
        let builder = build_kms_bundle_builder(
            config.assurance_tier,
            config.model_id.clone(),
            tls.clone(),
            a.expected_sha256.clone(),
            config.attestation_max_concurrency,
            config.attestation_timeout,
            config.backend,
            config.kv_offload,
            provider.clone(),
            instance.clone(),
        );
        let mut keys = HttpAttestedKeyProvider::new(kms, a.expected_sha256.clone(), builder)?;
        keys.lora = Some(crate::kms::LoraBinding {
            adapter_id: a.adapter_id.clone(),
            archive_sha256: a.archive_sha256.clone(),
            tee_policy_sha256: a.tee_policy_sha256.clone(),
        });
        let guard = ballast_crypto::sealed_weights::unseal_lora_to_ram(
            &a.archive_path,
            &a.ram_dir,
            &keys,
            &a.archive_sha256,
            &a.expected_sha256,
        )?;
        measured.push(MeasuredAdapterV1 {
            adapter_id: a.adapter_id.clone(),
            manifest_sha256: guard.verified().manifest_sha256().to_owned(),
        });
        guards.push(guard);
    }
    measured.sort_by(|a, b| a.adapter_id.cmp(&b.adapter_id));
    validate_measured_adapters(&config.model_id, measured)?;
    Ok(guards)
}

fn measure_lora_adapters(
    tier: AssuranceTier,
    model_id: &str,
    adapters: &[LoraAdapterConfig],
) -> Result<Vec<MeasuredAdapterV1>, ProxyError> {
    let mut measured = Vec::with_capacity(adapters.len());
    for adapter in adapters {
        let verified = if tier == AssuranceTier::SovereignLocal {
            verify_weights_path(&adapter.weights_dir, Some(&adapter.expected_sha256))?
        } else {
            ballast_crypto::weights::verify_weights_path_ramfs(
                &adapter.weights_dir,
                &adapter.expected_sha256,
            )?
        };
        measured.push(MeasuredAdapterV1 {
            adapter_id: adapter.adapter_id.clone(),
            manifest_sha256: verified.manifest_sha256().to_string(),
        });
    }
    measured.sort_by(|a, b| a.adapter_id.cmp(&b.adapter_id));
    validate_measured_adapters(model_id, &measured)?;
    Ok(measured)
}

/// Loads the weights named by the configuration and returns the RAM guard when unsealed.
fn load_weights(
    config: &ProxyConfig,
    tls: &TlsServerConfig,
    provider: &Arc<dyn AttestationProvider>,
    instance_key: &Arc<Ed25519Keypair>,
) -> Result<(VerifiedWeights, Option<RamWeightsGuard>), ProxyError> {
    match &config.weight_source {
        None => Ok((
            verify_weights_path(
                &config.weights_dir,
                config.expected_weights_sha256.as_deref(),
            )?,
            None,
        )),
        Some(WeightSource::LocalDir {
            path,
            expected_sha256,
        }) => Ok((verify_weights_path(path, expected_sha256.as_deref())?, None)),
        Some(WeightSource::SealedRamArchive {
            archive_path,
            ram_dir,
            dek_path,
            expected_sha256,
        }) => {
            let keys = FileWeightKeyProvider::new(dek_path.clone());
            let guard = unseal_weights_to_ram(archive_path, ram_dir, &keys, expected_sha256)?;
            let verified = guard.verified().clone();
            Ok((verified, Some(guard)))
        }
        Some(WeightSource::KmsSealedRamArchive {
            archive_path,
            ram_dir,
            expected_sha256,
            kms,
        }) => {
            let tier = config.assurance_tier;
            let mut kms_cfg = kms.clone();
            if tier != AssuranceTier::SovereignLocal {
                kms_cfg.require_fips = true;
            }
            let bundle_builder = build_kms_bundle_builder(
                tier,
                config.model_id.clone(),
                tls.clone(),
                expected_sha256.clone(),
                config.attestation_max_concurrency,
                config.attestation_timeout,
                config.backend,
                config.kv_offload,
                Arc::clone(provider),
                instance_key.clone(),
            );

            let keys =
                HttpAttestedKeyProvider::new(kms_cfg, expected_sha256.clone(), bundle_builder)?;
            let guard = unseal_weights_to_ram(archive_path, ram_dir, &keys, expected_sha256)?;
            let verified = guard.verified().clone();
            if verified.manifest_sha256() != expected_sha256 {
                return Err(ProxyError::Crypto(
                    ballast_crypto::CryptoError::WeightsDigestMismatch,
                ));
            }
            Ok((verified, Some(guard)))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_kms_bundle_builder(
    tier: AssuranceTier,
    model_id: String,
    tls: TlsServerConfig,
    expected_sha256: String,
    max_concurrency: usize,
    request_timeout: std::time::Duration,
    backend: BackendKind,
    kv_offload: ballast_core::KvOffloadMode,
    provider: Arc<dyn AttestationProvider>,
    signer: Arc<dyn BundleSigner>,
) -> BootstrapBundleBuilder {
    Box::new(move |nonce_hex: &str, kms_hpke_key: &VerifiedHpkeKey| {
        let attest_cfg = AttestationConfig::from_kms_bootstrap_pinned(
            tier,
            model_id.clone(),
            &tls,
            expected_sha256.clone(),
            kms_hpke_key.public_key_bytes(),
            max_concurrency,
            request_timeout,
        )
        .map_err(|err| err.to_string())?
        .with_runtime_posture(backend, kv_offload);
        let issued_at_unix = now_unix().map_err(|err| err.to_string())?;
        build_kms_bootstrap_bundle(
            &attest_cfg,
            provider.as_ref(),
            signer.as_ref(),
            nonce_hex,
            issued_at_unix,
        )
        .map_err(|err| err.to_string())
    })
}

/// Selects the attestation provider for the declared tier.
fn select_provider(config: &ProxyConfig) -> Result<Arc<dyn AttestationProvider>, ProxyError> {
    Ok(match config.assurance_tier {
        AssuranceTier::SovereignLocal => Arc::new(SovereignLocalProvider),
        AssuranceTier::ConfidentialCpu => Arc::new(ConfigfsTsmProvider::new()?),
        AssuranceTier::ConfidentialGpu => {
            let sock = config.gpu_attest_socket.as_deref().ok_or_else(|| {
                AttestError::InvalidConfig(
                    "confidential-gpu requires gpu_attest_socket".to_string(),
                )
            })?;
            let pki_cfg = config.gpu_pki_config.clone().ok_or_else(|| {
                AttestError::InvalidConfig("confidential-gpu requires gpu_pki_config".to_string())
            })?;
            let cpu = Arc::new(ConfigfsTsmProvider::new()?);
            let (cpu_family, _) = parse_hardware_tee(cpu.hardware_tee_label())?;
            let gpu = Arc::new(NvidiaCcSocketCollector::new(sock)?);
            let verifier = OfflinePkiQuoteVerifier::for_confidential_gpu(pki_cfg, cpu_family)?;
            Arc::new(GpuCcProvider::new(cpu, gpu, verifier)?)
        }
    })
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

#[cfg(test)]
mod tests {
    use super::*;
    use ballast_attest::{OfflinePkiConfig, PemInputs, TeePolicy};
    use ballast_core::endpoint::BackendEndpoint;
    use ballast_core::schema::parse_json_no_duplicate_keys;
    use ballast_core::secrets::SecretBytes;
    use std::collections::HashMap;
    use std::error::Error;
    use std::path::{Path, PathBuf};

    fn gpu_fixtures_pki() -> Result<OfflinePkiConfig, Box<dyn Error>> {
        let fixtures =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../ballast-attest/tests/fixtures");
        let amd_ark = std::fs::read(fixtures.join("amd-ark-cert.pem"))?;
        let amd_chain = [
            std::fs::read(fixtures.join("amd-vcek-cert.pem"))?,
            std::fs::read(fixtures.join("amd-ask-cert.pem"))?,
        ]
        .concat();
        let gpu_root = std::fs::read(fixtures.join("nvidia-root-cert.pem"))?;
        let crl = [
            std::fs::read(fixtures.join("amd-ark.crl.pem"))?,
            std::fs::read(fixtures.join("amd-ask.crl.pem"))?,
            std::fs::read(fixtures.join("nvidia-root.crl.pem"))?,
            std::fs::read(fixtures.join("nvidia-intermediate.crl.pem"))?,
        ]
        .concat();
        let policy_bytes = std::fs::read(fixtures.join("tee-policy-golden.json"))?;
        let policy: TeePolicy = parse_json_no_duplicate_keys(&policy_bytes)?;
        Ok(OfflinePkiConfig::from_pem(
            PemInputs {
                amd_ark_pem: Some(&amd_ark),
                amd_cpu_chain_pem: Some(&amd_chain),
                intel_root_pem: None,
                gpu_root_pem: Some(&gpu_root),
                crl_pem: Some(&crl),
                accept_unevaluated_revocation: false,
            },
            policy,
        )?)
    }

    fn base_gpu_config(
        weights_dir: PathBuf,
        sock_path: PathBuf,
    ) -> Result<ProxyConfig, Box<dyn Error>> {
        let fixtures =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../ballast-crypto/tests/fixtures");
        let cert = std::fs::read(fixtures.join("test-leaf-cert.pem"))?;
        let key = std::fs::read(fixtures.join("test-leaf-key.pem"))?;
        let issuer = Ed25519Keypair::generate()?;
        let mut trusted = HashMap::new();
        trusted.insert("issuer-1".to_string(), issuer.verifying_key_bytes());
        let mut cfg = ProxyConfig::sovereign_local(
            BackendKind::Vllm,
            BackendEndpoint::UnixSocket(sock_path),
            "test-model".to_string(),
            trusted,
            weights_dir,
            cert,
            SecretBytes::new(key),
        );
        cfg.assurance_tier = AssuranceTier::ConfidentialGpu;
        cfg.hpke_mode = HpkeMode::Required;
        Ok(cfg)
    }

    #[cfg(unix)]
    #[test]
    fn confidential_gpu_fails_closed_without_socket_or_pki_and_on_non_tee_host(
    ) -> Result<(), Box<dyn Error>> {
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::net::UnixListener;

        let tmp = tempfile::tempdir()?;
        let sock_dir = tmp.path().join("run");
        std::fs::create_dir(&sock_dir)?;
        std::fs::set_permissions(&sock_dir, std::fs::Permissions::from_mode(0o700))?;
        let backend_sock = sock_dir.join("backend.sock");
        let _backend_listener = UnixListener::bind(&backend_sock)?;
        std::fs::set_permissions(&backend_sock, std::fs::Permissions::from_mode(0o600))?;

        let weights_dir = tmp.path().join("weights");
        std::fs::create_dir(&weights_dir)?;
        std::fs::write(weights_dir.join("w.bin"), b"weights")?;

        let missing_both = base_gpu_config(weights_dir.clone(), backend_sock.clone())?;
        assert!(matches!(
            select_provider(&missing_both),
            Err(ProxyError::Attest(AttestError::InvalidConfig(_)))
        ));
        assert!(matches!(
            ProxyState::new(missing_both),
            Err(ProxyError::Attest(AttestError::InvalidConfig(_)))
        ));

        let mut missing_pki = base_gpu_config(weights_dir.clone(), backend_sock.clone())?;
        missing_pki.gpu_attest_socket = Some(sock_dir.clone());
        assert!(matches!(
            select_provider(&missing_pki),
            Err(ProxyError::Attest(AttestError::InvalidConfig(_)))
        ));
        assert!(matches!(
            ProxyState::new(missing_pki),
            Err(ProxyError::Attest(AttestError::InvalidConfig(_)))
        ));

        let mut complete = base_gpu_config(weights_dir, backend_sock)?;
        complete.gpu_attest_socket = Some(sock_dir);
        complete.gpu_pki_config = Some(gpu_fixtures_pki()?);
        assert!(matches!(
            select_provider(&complete),
            Err(ProxyError::Attest(AttestError::HardwareTeeUnavailable))
        ));
        assert!(matches!(
            ProxyState::new(complete),
            Err(ProxyError::Attest(AttestError::HardwareTeeUnavailable)
                | ProxyError::Crypto(_)
                | ProxyError::Guardrail(_))
        ));
        Ok(())
    }

    #[test]
    fn kms_bootstrap_bundle_builder_produces_signed_bootstrap_pinned_bundle(
    ) -> Result<(), Box<dyn Error>> {
        use ballast_core::KvOffloadMode;
        use ballast_crypto::receipt::verify_attestation;

        let fixtures =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../ballast-crypto/tests/fixtures");
        let cert = std::fs::read(fixtures.join("test-leaf-cert.pem"))?;
        let key = std::fs::read(fixtures.join("test-leaf-key.pem"))?;
        let tls = ballast_crypto::tls::build_tls_server_config(&cert, &key, false)?;
        let instance_key = Arc::new(Ed25519Keypair::generate()?);
        let kms_hpke = RecipientKeypair::generate()?;
        let expected_sha = "c".repeat(64);
        let nonce = "ab".repeat(32);

        let builder = build_kms_bundle_builder(
            AssuranceTier::SovereignLocal,
            "test-model".to_string(),
            tls.clone(),
            expected_sha.clone(),
            16,
            std::time::Duration::from_secs(5),
            BackendKind::Vllm,
            KvOffloadMode::Disabled,
            Arc::new(SovereignLocalProvider),
            instance_key.clone(),
        );
        let bundle = builder(&nonce, kms_hpke.public_key()).map_err(|e| format!("builder: {e}"))?;
        assert_eq!(
            bundle.weight_verification,
            WeightVerificationMode::KmsBootstrapPinned
        );
        assert_eq!(bundle.model_manifest_sha256, expected_sha);
        assert_eq!(bundle.nonce, nonce);
        assert_eq!(bundle.tls_spki_sha256, tls.spki_sha256());
        assert_eq!(
            bundle.hpke_public_key_base64.as_deref(),
            Some(kms_hpke.public_key().public_key_base64().as_str())
        );
        verify_attestation(&instance_key.verifying_key_bytes(), &bundle)?;
        Ok(())
    }

    #[test]
    fn startup_measures_sorts_adapters_and_enforces_ramfs_on_confidential_tiers(
    ) -> Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let beta_dir = tmp.path().join("adapter-b");
        let alpha_dir = tmp.path().join("adapter-a");
        std::fs::create_dir(&beta_dir)?;
        std::fs::create_dir(&alpha_dir)?;
        std::fs::write(beta_dir.join("adapter_model.safetensors"), b"beta")?;
        std::fs::write(alpha_dir.join("adapter_model.safetensors"), b"alpha")?;

        let sha_beta = verify_weights_path(&beta_dir, None)?
            .manifest_sha256()
            .to_string();
        let sha_alpha = verify_weights_path(&alpha_dir, None)?
            .manifest_sha256()
            .to_string();

        // Sovereign-local measures, verifies pin, sorts ascending, and binds into attestation.
        let (state, _issuer, _base_w) =
            crate::state::test_support::offline_state(BackendKind::Vllm, |cfg| {
                cfg.add_lora_adapter("lora-z".to_string(), beta_dir.clone(), sha_beta.clone());
                cfg.add_lora_adapter("lora-a".to_string(), alpha_dir.clone(), sha_alpha.clone());
            })?;
        assert_eq!(state.lora_adapters.len(), 2);
        let first = state.lora_adapters.first().ok_or("first adapter")?;
        let second = state.lora_adapters.get(1).ok_or("second adapter")?;
        assert_eq!(first.adapter_id, "lora-a");
        assert_eq!(first.manifest_sha256, sha_alpha);
        assert_eq!(second.adapter_id, "lora-z");
        assert_eq!(second.manifest_sha256, sha_beta);

        let bundle = state
            .attestation()
            .build_bundle(&"0".repeat(32), 1_765_200_000)?;
        assert_eq!(bundle.lora_adapters, state.lora_adapters);

        // Wrong expected digest fails closed.
        let bad_res = crate::state::test_support::offline_state(BackendKind::Vllm, |cfg| {
            cfg.add_lora_adapter("lora-a".to_string(), alpha_dir.clone(), "0".repeat(64));
        });
        assert!(bad_res.is_err());

        // Confidential tiers enforce ramfs on adapter weights directories.
        let ramfs_res = measure_lora_adapters(
            AssuranceTier::ConfidentialCpu,
            "test-model",
            &[LoraAdapterConfig {
                adapter_id: "lora-a".to_string(),
                weights_dir: alpha_dir,
                expected_sha256: sha_alpha,
            }],
        );
        assert!(matches!(
            ramfs_res,
            Err(ProxyError::Crypto(_) | ProxyError::Config(_))
        ));
        Ok(())
    }
}
