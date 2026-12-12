// SPDX-License-Identifier: Apache-2.0

//! Attestation bundle signing trait, immutable verified startup configuration, and bounded-concurrency service.

use crate::provider::{random_startup_challenge, AttestationProvider};
use crate::AttestError;
use ballast_core::schema::{
    build_report_data_v2_transcript, validate_measured_adapters, AttestationBundlePayloadV1,
    AttestationBundleV1, MeasuredAdapterV1, WeightVerificationMode, ATTESTATION_SCHEMA_VERSION,
};
use ballast_core::{
    is_valid_nonce_hex, is_valid_sha256_hex, validate_startup, AssuranceTier, BackendKind,
    GuardrailConfig, KvOffloadMode,
};
use ballast_crypto::hpke::VerifiedHpkeKey;
use ballast_crypto::receipt::{sha512_chunks, sign_attestation, Ed25519Keypair};
use ballast_crypto::tls::TlsServerConfig;
use ballast_crypto::weights::VerifiedWeights;
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Default maximum concurrent attestation requests served simultaneously.
pub const DEFAULT_MAX_CONCURRENCY: usize = 16;

/// Default timeout enforced on attestation HTTP requests.
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// Signing and SHA-512 hashing abstraction for [`AttestationService`].
pub trait BundleSigner: Send + Sync {
    fn hybrid(&self) -> Option<&ballast_crypto::receipt::MlDsa87Keypair> {
        None
    }
    /// Returns the standard base64-encoded 32-byte Ed25519 verifying key.
    fn verifying_key_base64(&self) -> String;

    /// Signs an [`AttestationBundlePayloadV1`] with the instance Ed25519 key and returns
    /// standard base64 of the 64-byte signature.
    ///
    /// # Errors
    /// Returns [`AttestError`] if payload validation or signing fails.
    fn sign_attestation(&self, payload: &AttestationBundlePayloadV1)
        -> Result<String, AttestError>;

    /// Computes SHA-512 over the ordered slice chunks without intermediate concatenation.
    fn sha512_chunks(&self, chunks: &[&[u8]]) -> [u8; 64];
}

impl BundleSigner for Ed25519Keypair {
    fn hybrid(&self) -> Option<&ballast_crypto::receipt::MlDsa87Keypair> {
        self.hybrid.as_ref()
    }
    fn verifying_key_base64(&self) -> String {
        Self::verifying_key_base64(self)
    }

    fn sign_attestation(
        &self,
        payload: &AttestationBundlePayloadV1,
    ) -> Result<String, AttestError> {
        sign_attestation(self, payload).map_err(|err| AttestError::Signing(err.to_string()))
    }

    fn sha512_chunks(&self, chunks: &[&[u8]]) -> [u8; 64] {
        sha512_chunks(chunks)
    }
}

/// Immutable startup measurements bound into every [`AttestationBundleV1`].
///
/// Constructible only from crate-sealed [`TlsServerConfig`] and [`VerifiedWeights`] tokens
/// so callers cannot forge FIPS mode, leaf SPKI digests, or weight verification state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttestationConfig {
    assurance_tier: AssuranceTier,
    backend: BackendKind,
    kv_offload: KvOffloadMode,
    fips_mode: bool,
    weight_verification: WeightVerificationMode,
    model_id: String,
    model_manifest_sha256: String,
    tls_spki_sha256: String,
    l5: Option<Vec<u8>>,
    pq: Option<(String, [u8; 32])>,
    hpke_public_key: Option<[u8; 32]>,
    lora_adapters: Vec<MeasuredAdapterV1>,
    max_concurrency: usize,
    request_timeout: Duration,
}

impl AttestationConfig {
    /// Constructs an [`AttestationConfig`] exclusively from verified TLS and weight measurements.
    ///
    /// # Errors
    /// Returns [`AttestError::InvalidConfig`] when any parameter or bound is invalid.
    pub fn from_verified(
        assurance_tier: AssuranceTier,
        model_id: String,
        tls: &TlsServerConfig,
        weights: &VerifiedWeights,
        max_concurrency: usize,
        request_timeout: Duration,
    ) -> Result<Self, AttestError> {
        let cfg = Self {
            assurance_tier,
            backend: BackendKind::Vllm,
            kv_offload: KvOffloadMode::Disabled,
            fips_mode: tls.fips_active(),
            weight_verification: weights.verification_mode(),
            model_id,
            model_manifest_sha256: weights.manifest_sha256().to_string(),
            tls_spki_sha256: tls.spki_sha256().to_string(),
            l5: None,
            pq: None,
            hpke_public_key: None,
            lora_adapters: Vec::new(),
            max_concurrency,
            request_timeout,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Constructs a bootstrap-only [`AttestationConfig`] for `KmsBootstrapPinned` key release.
    ///
    /// The result feeds [`build_kms_bootstrap_bundle`] only. [`AttestationService::new`] rejects it,
    /// so it can never serve `/.well-known/attestation`.
    ///
    /// # Errors
    /// Returns [`AttestError::InvalidConfig`] when any parameter or bound is invalid.
    pub fn from_kms_bootstrap_pinned(
        assurance_tier: AssuranceTier,
        model_id: String,
        tls: &TlsServerConfig,
        expected_weight_sha256: String,
        kms_hpke_public_key: [u8; 32],
        max_concurrency: usize,
        request_timeout: Duration,
    ) -> Result<Self, AttestError> {
        let cfg = Self {
            assurance_tier,
            backend: BackendKind::Vllm,
            kv_offload: KvOffloadMode::Disabled,
            fips_mode: tls.fips_active(),
            weight_verification: WeightVerificationMode::KmsBootstrapPinned,
            model_id,
            model_manifest_sha256: expected_weight_sha256,
            tls_spki_sha256: tls.spki_sha256().to_string(),
            l5: None,
            pq: None,
            hpke_public_key: Some(kms_hpke_public_key),
            lora_adapters: Vec::new(),
            max_concurrency,
            request_timeout,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Sets the active backend kind and KV-cache offload posture validated at startup.
    #[must_use]
    pub const fn with_runtime_posture(
        mut self,
        backend: BackendKind,
        kv_offload: KvOffloadMode,
    ) -> Self {
        self.backend = backend;
        self.kv_offload = kv_offload;
        self
    }

    #[must_use]
    pub fn with_mlkem(mut self, key: &ballast_crypto::hpke_pq::MlKem1024Keypair) -> Self {
        self.l5 = Some(key.public_key().to_vec());
        self
    }
    /// Binds a boot-generated X-Wing key into the quoted transcript.
    #[must_use]
    pub fn with_pq_key(mut self, key: &ballast_crypto::hpke_pq::VerifiedPqHpkeKey) -> Self {
        self.pq = Some((
            key.public_key_base64(),
            ballast_crypto::hpke_pq::pq_hpke_key_binding_digest(key),
        ));
        self
    }
    /// Binds a crate-sealed [`VerifiedHpkeKey`] into the attestation bundle and quote transcript.
    #[must_use]
    pub const fn with_hpke_public_key(mut self, key: &VerifiedHpkeKey) -> Self {
        self.hpke_public_key = Some(key.public_key_bytes());
        self
    }

    /// Binds startup-measured `LoRA` adapters into every signed [`AttestationBundleV1`].
    ///
    /// # Errors
    /// Returns [`AttestError::InvalidConfig`] if `adapters` violates ordering, bounds, or format rules.
    pub fn with_lora_adapters(
        mut self,
        adapters: Vec<MeasuredAdapterV1>,
    ) -> Result<Self, AttestError> {
        validate_measured_adapters(&self.model_id, &adapters)
            .map_err(|err| AttestError::InvalidConfig(err.to_string()))?;
        self.lora_adapters = adapters;
        Ok(self)
    }

    /// Returns the startup-measured `LoRA` adapters bound into this configuration.
    #[must_use]
    pub fn lora_adapters(&self) -> &[MeasuredAdapterV1] {
        &self.lora_adapters
    }

    /// Validates startup configuration invariants fail-closed.
    ///
    /// # Errors
    /// Returns [`AttestError::InvalidConfig`] when any required startup measurement or bound is invalid.
    pub fn validate(&self) -> Result<(), AttestError> {
        if self.model_id.is_empty() {
            return Err(AttestError::InvalidConfig(
                "model_id must not be empty".to_string(),
            ));
        }
        if !is_valid_sha256_hex(&self.model_manifest_sha256) {
            return Err(AttestError::InvalidConfig(
                "model_manifest_sha256 must be 64 lowercase hex characters".to_string(),
            ));
        }
        if !is_valid_sha256_hex(&self.tls_spki_sha256) {
            return Err(AttestError::InvalidConfig(
                "tls_spki_sha256 must be 64 lowercase hex characters".to_string(),
            ));
        }
        if self.max_concurrency == 0 || self.max_concurrency > Semaphore::MAX_PERMITS {
            return Err(AttestError::InvalidConfig(
                "max_concurrency must be between 1 and Semaphore::MAX_PERMITS".to_string(),
            ));
        }
        if self.request_timeout.is_zero() {
            return Err(AttestError::InvalidConfig(
                "request_timeout must be non-zero".to_string(),
            ));
        }
        validate_measured_adapters(&self.model_id, &self.lora_adapters)
            .map_err(|err| AttestError::InvalidConfig(err.to_string()))?;
        Ok(())
    }

    /// Returns the declared assurance tier.
    #[must_use]
    pub const fn assurance_tier(&self) -> AssuranceTier {
        self.assurance_tier
    }

    /// Returns `true` only when `rustls::ServerConfig::fips()` reported active FIPS mode.
    #[must_use]
    pub const fn fips_mode(&self) -> bool {
        self.fips_mode
    }

    /// Returns the verified weight verification mode.
    #[must_use]
    pub const fn weight_verification(&self) -> WeightVerificationMode {
        self.weight_verification
    }

    /// Returns the configured model identifier.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Returns the verified streaming SHA-256 weight manifest digest.
    #[must_use]
    pub fn model_manifest_sha256(&self) -> &str {
        &self.model_manifest_sha256
    }

    /// Returns the leaf TLS certificate `SubjectPublicKeyInfo` SHA-256 digest.
    #[must_use]
    pub fn tls_spki_sha256(&self) -> &str {
        &self.tls_spki_sha256
    }

    /// Returns the optional 32-byte X25519 HPKE public key bound into the attestation bundle.
    #[must_use]
    pub const fn hpke_public_key(&self) -> Option<[u8; 32]> {
        self.hpke_public_key
    }

    /// Returns the configured concurrency bound.
    #[must_use]
    pub const fn max_concurrency(&self) -> usize {
        self.max_concurrency
    }

    /// Returns the configured request timeout.
    #[must_use]
    pub const fn request_timeout(&self) -> Duration {
        self.request_timeout
    }
}

/// Bounded-concurrency attestation bundle builder bound to immutable startup measurements.
pub struct AttestationService {
    config: AttestationConfig,
    provider: Arc<dyn AttestationProvider>,
    signer: Arc<dyn BundleSigner>,
    semaphore: Arc<Semaphore>,
}

impl fmt::Debug for AttestationService {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AttestationService")
            .field("config", &self.config)
            .field("provider_tier", &self.provider.tier())
            .field("hardware_tee", &self.provider.hardware_tee_label())
            .finish_non_exhaustive()
    }
}

impl AttestationService {
    /// Creates a new [`AttestationService`] after validating configuration, provider tier alignment,
    /// startup hardware TEE probe, and fail-closed guardrail invariants.
    ///
    /// # Errors
    /// Returns [`AttestError::HardwareTeeUnavailable`] if the provider cannot produce evidence at
    /// startup (failing confidential tiers closed before binding any listener), or
    /// [`AttestError::InvalidConfig`] on invalid configuration or guardrail violation.
    pub fn new(
        config: AttestationConfig,
        provider: Arc<dyn AttestationProvider>,
        signer: Arc<dyn BundleSigner>,
    ) -> Result<Self, AttestError> {
        config.validate()?;
        if config.weight_verification == WeightVerificationMode::KmsBootstrapPinned {
            return Err(AttestError::InvalidConfig(
                "KmsBootstrapPinned is bootstrap-only and cannot serve attestation".to_string(),
            ));
        }
        if provider.tier() != config.assurance_tier {
            return Err(AttestError::InvalidConfig(
                "attestation provider tier does not match configured assurance_tier".to_string(),
            ));
        }

        // Probe provider with a fresh random challenge so confidential tiers fail closed before
        // serving any traffic.
        let challenge = random_startup_challenge()?;
        let startup_tee = provider.collect_evidence_for_transcript(&challenge)?;
        if startup_tee.tier() != config.assurance_tier
            || startup_tee.hardware_tee_label() != provider.hardware_tee_label()
        {
            return Err(AttestError::InvalidConfig(
                "provider returned mismatched VerifiedTee metadata at startup".to_string(),
            ));
        }

        let guardrail = GuardrailConfig {
            assurance_tier: config.assurance_tier,
            backend: config.backend,
            fips_tls_active: config.fips_mode,
            kv_offload: config.kv_offload,
            hardware_tee: startup_tee.state(),
            weight_verification: config.weight_verification,
            verified_weight_sha256: Some(config.model_manifest_sha256.clone()),
        };
        validate_startup(&guardrail).map_err(|err| AttestError::InvalidConfig(err.to_string()))?;

        let semaphore = Arc::new(Semaphore::new(config.max_concurrency));
        Ok(Self {
            config,
            provider,
            signer,
            semaphore,
        })
    }

    /// Returns the immutable startup attestation configuration.
    #[must_use]
    pub const fn config(&self) -> &AttestationConfig {
        &self.config
    }

    /// Acquires an owned concurrency permit immediately without blocking.
    ///
    /// # Errors
    /// Returns [`AttestError::Busy`] when the concurrency semaphore is saturated.
    pub fn try_acquire_owned(&self) -> Result<OwnedSemaphorePermit, AttestError> {
        Arc::clone(&self.semaphore)
            .try_acquire_owned()
            .map_err(|_| AttestError::Busy)
    }

    /// Builds and signs an [`AttestationBundleV1`] bound to `nonce_hex` and `issued_at_unix`.
    ///
    /// # Errors
    /// - [`AttestError::InvalidNonce`] if `nonce_hex` is not 32–128 lowercase hex chars (even length).
    /// - [`AttestError::Busy`] if the concurrency semaphore has no available permits.
    /// - [`AttestError::HardwareTeeUnavailable`] if the configured TEE provider fails closed.
    /// - [`AttestError::InvalidConfig`] if provider evidence mismatches configured tier/label.
    /// - [`AttestError::Schema`] or [`AttestError::Signing`] on payload validation or signing failure.
    pub fn build_bundle(
        &self,
        nonce_hex: &str,
        issued_at_unix: u64,
    ) -> Result<AttestationBundleV1, AttestError> {
        let permit = self.try_acquire_owned()?;
        self.build_bundle_with_permit(nonce_hex, issued_at_unix, permit)
    }

    /// Builds and signs an [`AttestationBundleV1`] while holding a pre-acquired concurrency permit.
    ///
    /// # Errors
    /// Returns [`AttestError`] on invalid nonce, provider failure, schema error, or signing failure.
    pub fn build_bundle_with_permit(
        &self,
        nonce_hex: &str,
        issued_at_unix: u64,
        _permit: OwnedSemaphorePermit,
    ) -> Result<AttestationBundleV1, AttestError> {
        build_signed_bundle(
            &self.config,
            self.provider.as_ref(),
            self.signer.as_ref(),
            nonce_hex,
            issued_at_unix,
        )
    }

    #[cfg(test)]
    pub(crate) fn semaphore(&self) -> &Semaphore {
        &self.semaphore
    }
}

/// Builds and signs a bundle from `config`, `provider`, and `signer` without a concurrency permit.
fn build_signed_bundle(
    config: &AttestationConfig,
    provider: &dyn AttestationProvider,
    signer: &dyn BundleSigner,
    nonce_hex: &str,
    issued_at_unix: u64,
) -> Result<AttestationBundleV1, AttestError> {
    if !is_valid_nonce_hex(nonce_hex) {
        return Err(AttestError::InvalidNonce);
    }
    let decoded_nonce = hex::decode(nonce_hex).map_err(|_| AttestError::InvalidNonce)?;

    let verifying_key_base64 = signer.verifying_key_base64();
    let verifying_key_bytes = STANDARD
        .decode(&verifying_key_base64)
        .map_err(|err| AttestError::Signing(format!("invalid verifying key base64: {err}")))?;
    let verifying_key_raw: [u8; 32] = verifying_key_bytes
        .try_into()
        .map_err(|_| AttestError::Signing("verifying key must be 32 bytes".to_string()))?;

    let transcript = build_report_data_v2_transcript(
        &decoded_nonce,
        &config.tls_spki_sha256,
        &config.model_manifest_sha256,
        &verifying_key_raw,
        config.hpke_public_key.as_ref(),
    )?;
    let transcript = match &config.pq {
        Some((_, digest)) => {
            ballast_core::schema::build_report_data_v4_transcript(&transcript, digest)?
        }
        None => transcript,
    };
    let transcript = if let Some(key) = signer.hybrid() {
        ballast_core::schema::build_report_data_v5_transcript(
            &transcript,
            key.public_key(),
            config.l5.as_deref().unwrap_or_default(),
        )?
    } else {
        transcript
    };
    let verified_tee = provider.collect_evidence_for_transcript(&transcript)?;
    if verified_tee.tier() != config.assurance_tier
        || verified_tee.hardware_tee_label() != provider.hardware_tee_label()
    {
        return Err(AttestError::InvalidConfig(
            "provider returned mismatched VerifiedTee metadata".to_string(),
        ));
    }

    let payload = AttestationBundlePayloadV1 {
        schema_version: ATTESTATION_SCHEMA_VERSION.to_string(),
        assurance_tier: verified_tee.tier(),
        hardware_tee: verified_tee.hardware_tee_label().to_string(),
        fips_mode: config.fips_mode,
        weight_verification: config.weight_verification,
        model_id: config.model_id.clone(),
        image_digest: None,
        model_manifest_sha256: config.model_manifest_sha256.clone(),
        tls_spki_sha256: config.tls_spki_sha256.clone(),
        mldsa87_verifying_key_base64: signer.hybrid().map(|k| STANDARD.encode(k.public_key())),
        mlkem1024_public_key_base64: config.l5.as_ref().map(|k| STANDARD.encode(k)),
        pq_hpke_public_key_base64: config.pq.as_ref().map(|(key, _)| key.clone()),
        hpke_public_key_base64: config.hpke_public_key.map(|k| STANDARD.encode(k)),
        receipt_verifying_key_base64: verifying_key_base64,
        nonce: nonce_hex.to_string(),
        issued_at_unix,
        tee_quote_base64: verified_tee.quote_base64().map(ToOwned::to_owned),
        gpu_attestation: verified_tee.gpu_attestation().cloned(),
        additional_gpu_attestations: verified_tee
            .additional_gpu_attestations()
            .map(<[_]>::to_vec),
        lora_adapters: config.lora_adapters.clone(),
    };

    let signature_base64 = signer.sign_attestation(&payload)?;
    let bytes = payload.signing_bytes()?;
    let mut bundle = payload.into_signed(signature_base64);
    bundle.mldsa87_signature_base64 = signer
        .hybrid()
        .map(|k| k.sign(&bytes, true))
        .transpose()
        .map_err(|e| AttestError::Signing(e.to_string()))?;
    Ok(bundle)
}

/// Builds the bootstrap-only bundle that `POST /v1/kms/release` requires.
///
/// The config must hold `WeightVerificationMode::KmsBootstrapPinned`. The bundle is never served
/// on `/.well-known/attestation`.
///
/// # Errors
/// Returns [`AttestError::InvalidConfig`] when the config is not a bootstrap config, and the
/// same errors as the serving bundle builder otherwise.
pub fn build_kms_bootstrap_bundle(
    config: &AttestationConfig,
    provider: &dyn AttestationProvider,
    signer: &dyn BundleSigner,
    nonce_hex: &str,
    issued_at_unix: u64,
) -> Result<AttestationBundleV1, AttestError> {
    if config.weight_verification != WeightVerificationMode::KmsBootstrapPinned {
        return Err(AttestError::InvalidConfig(
            "the bootstrap bundle requires KmsBootstrapPinned weight verification".to_string(),
        ));
    }
    build_signed_bundle(config, provider, signer, nonce_hex, issued_at_unix)
}
