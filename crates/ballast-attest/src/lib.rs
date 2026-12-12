// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

//! Attestation provider traits and bounded-concurrency `/.well-known/attestation` service.

#[cfg(test)]
mod adversarial_tests;
pub mod http;
pub mod pcs;
pub mod provider;
pub mod service;
pub mod spdm;
#[cfg(test)]
mod test_support;
pub mod verify;

pub use http::{router, MAX_ATTESTATION_QUERY_BYTES};
pub use provider::{
    verify_quote_report_data, AttestationProvider, ConfigfsTsmProvider, GpuCcProvider,
    GpuCcStubProvider, GpuEvidenceCollector, NvidiaCcSocketCollector, SovereignLocalProvider,
    VerifiedTee,
};
pub use service::{
    build_kms_bootstrap_bundle, AttestationConfig, AttestationService, BundleSigner,
    DEFAULT_MAX_CONCURRENCY, DEFAULT_REQUEST_TIMEOUT,
};
pub use verify::{
    check_bundle_freshness, CertRole, CpuFamily, GpuPolicy, IntelCollateral, OfflinePkiConfig,
    OfflinePkiQuoteVerifier, PcsInputs, PemInputs, RevocationPolicy, SnpPolicy, SnpTcbFloor,
    TcbCollateralPolicy, TdxPolicy, TeePolicy,
};

use ballast_core::schema::SchemaError;
use thiserror::Error;

/// Errors returned by attestation providers, bundle signing, and the attestation service.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum AttestError {
    #[error("hardware TEE attestation is unavailable")]
    HardwareTeeUnavailable,
    #[error("unsupported hardware TEE provider")]
    UnsupportedTeeProvider,
    #[error("invalid hardware TEE quote: {0}")]
    InvalidQuote(String),
    #[error("invalid attestation nonce")]
    InvalidNonce,
    #[error("invalid attestation configuration: {0}")]
    InvalidConfig(String),
    #[error("attestation service busy")]
    Busy,
    #[error("attestation request timed out")]
    Timeout,
    #[error("attestation signing failed: {0}")]
    Signing(String),
    #[error(transparent)]
    Schema(#[from] SchemaError),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::TsmTestReactor;
    use axum::body::Body;
    use axum::http::{header, Request, StatusCode};
    use ballast_core::schema::{
        build_report_data_v2_transcript, parse_json_no_duplicate_keys, AttestationBundleV1,
        WeightVerificationMode, ATTESTATION_SCHEMA_VERSION,
    };
    use ballast_core::{AssuranceTier, HardwareTeeState};
    use ballast_crypto::receipt::{sha512_chunks, verify_attestation, Ed25519Keypair};
    use ballast_crypto::tls::build_tls_server_config;
    use ballast_crypto::weights::verify_weights_path;
    use base64::engine::general_purpose::STANDARD;
    use base64::Engine as _;
    use http_body_util::BodyExt;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use tokio::sync::Semaphore;
    use tower::ServiceExt;

    #[derive(Clone, Copy)]
    enum MockFailureMode {
        None,
        NoIncrementAfterWrite,
        BumpDuringOutblobRead,
        MismatchProviderAfterStartup,
        EmptyOutblob,
        OversizedOutblob,
        ExactMaxOutblob,
        ShortQuote,
        WrongReportData,
    }

    struct MockTsmReactor {
        startup_provider: &'static str,
        collect_provider: &'static str,
        mode: MockFailureMode,
        generation: AtomicU64,
    }

    impl MockTsmReactor {
        fn new(
            startup_provider: &'static str,
            collect_provider: &'static str,
            mode: MockFailureMode,
        ) -> Self {
            Self {
                startup_provider,
                collect_provider,
                mode,
                generation: AtomicU64::new(1),
            }
        }

        fn build_quote(provider: &str, report_data: &[u8; 64], len: usize) -> Vec<u8> {
            let mut quote = vec![0xAAu8; len];
            match provider {
                "sev_guest" => {
                    if let Some(slot) = quote.get_mut(0x50..0x90) {
                        slot.copy_from_slice(report_data);
                    }
                }
                "tdx_guest" => {
                    if let Some(slot) = quote.get_mut(568..632) {
                        slot.copy_from_slice(report_data);
                    }
                }
                _ => {}
            }
            quote
        }
    }

    impl TsmTestReactor for MockTsmReactor {
        fn on_create_dir(&self, dir: &Path) -> std::io::Result<()> {
            let gen_val = self.generation.load(Ordering::SeqCst);
            std::fs::write(dir.join("generation"), format!("{gen_val}\n"))?;
            std::fs::write(dir.join("provider"), format!("{}\n", self.startup_provider))?;
            std::fs::write(dir.join("inblob"), b"")?;
            std::fs::write(dir.join("outblob"), b"")?;
            Ok(())
        }

        fn on_write_inblob(&self, dir: &Path, report_data: &[u8; 64]) -> std::io::Result<()> {
            let next_gen = if matches!(self.mode, MockFailureMode::NoIncrementAfterWrite) {
                self.generation.load(Ordering::SeqCst)
            } else {
                self.generation
                    .fetch_add(1, Ordering::SeqCst)
                    .saturating_add(1)
            };
            std::fs::write(dir.join("generation"), format!("{next_gen}\n"))?;

            let active_provider =
                if matches!(self.mode, MockFailureMode::MismatchProviderAfterStartup) {
                    self.collect_provider
                } else {
                    self.startup_provider
                };
            std::fs::write(dir.join("provider"), format!("{active_provider}\n"))?;

            let quote = match self.mode {
                MockFailureMode::EmptyOutblob => Vec::new(),
                MockFailureMode::OversizedOutblob => {
                    Self::build_quote(active_provider, report_data, 65_537)
                }
                MockFailureMode::ExactMaxOutblob => {
                    Self::build_quote(active_provider, report_data, 65_536)
                }
                MockFailureMode::ShortQuote => {
                    let short_len = if active_provider == "sev_guest" {
                        0x8F
                    } else {
                        631
                    };
                    vec![0xBBu8; short_len]
                }
                MockFailureMode::WrongReportData => {
                    let mut bad = *report_data;
                    if let Some(first) = bad.first_mut() {
                        *first ^= 0xFF;
                    }
                    let len = if active_provider == "sev_guest" {
                        1184
                    } else {
                        1024
                    };
                    Self::build_quote(active_provider, &bad, len)
                }
                _ => {
                    let len = if active_provider == "sev_guest" {
                        1184
                    } else {
                        1024
                    };
                    Self::build_quote(active_provider, report_data, len)
                }
            };
            std::fs::write(dir.join("outblob"), quote)?;
            Ok(())
        }

        fn on_before_gen_after_read(&self, dir: &Path) -> std::io::Result<()> {
            if matches!(self.mode, MockFailureMode::BumpDuringOutblobRead) {
                let bumped = self
                    .generation
                    .fetch_add(1, Ordering::SeqCst)
                    .saturating_add(1);
                std::fs::write(dir.join("generation"), format!("{bumped}\n"))?;
            }
            Ok(())
        }

        fn on_before_rmdir(&self, dir: &Path) -> std::io::Result<()> {
            for name in ["generation", "provider", "inblob", "outblob"] {
                let path = dir.join(name);
                if path.exists() {
                    std::fs::remove_file(path)?;
                }
            }
            Ok(())
        }
    }

    fn assert_no_subdirs_remain(root: &Path) -> Result<(), std::io::Error> {
        let entries: Vec<_> = std::fs::read_dir(root)?.collect::<Result<Vec<_>, _>>()?;
        assert!(
            entries.is_empty(),
            "expected rmdir cleanup to leave root empty, found {entries:?}"
        );
        Ok(())
    }

    fn test_tls_and_weights() -> Result<
        (
            ballast_crypto::tls::TlsServerConfig,
            ballast_crypto::weights::VerifiedWeights,
            tempfile::TempDir,
        ),
        Box<dyn std::error::Error>,
    > {
        let fixtures =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../ballast-crypto/tests/fixtures");
        let cert_pem = std::fs::read(fixtures.join("test-leaf-cert.pem"))?;
        let key_pem = std::fs::read(fixtures.join("test-leaf-key.pem"))?;
        let tls = build_tls_server_config(&cert_pem, &key_pem, false)?;

        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("model.safetensors"), b"test-weight-bytes")?;
        let measured = verify_weights_path(dir.path(), None)?;
        let pinned = verify_weights_path(dir.path(), Some(measured.manifest_sha256()))?;
        Ok((tls, pinned, dir))
    }

    fn valid_nonce() -> String {
        "0123456789abcdef".repeat(2)
    }

    #[test]
    fn sovereign_local_provider_produces_honest_verified_tee() -> Result<(), AttestError> {
        let provider = SovereignLocalProvider;
        assert_eq!(provider.tier(), AssuranceTier::SovereignLocal);
        assert_eq!(provider.hardware_tee_label(), "none");

        let tee = provider.collect_evidence(&[0u8; 64])?;
        assert_eq!(tee.tier(), AssuranceTier::SovereignLocal);
        assert_eq!(tee.hardware_tee_label(), "none");
        assert_eq!(tee.state(), HardwareTeeState::None);
        assert_eq!(tee.quote_base64(), None);
        Ok(())
    }

    #[test]
    fn configfs_tsm_provider_new_fails_closed_on_non_tee_host(
    ) -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(
            ConfigfsTsmProvider::new().err(),
            Some(AttestError::HardwareTeeUnavailable)
        );

        let empty_dir = tempfile::tempdir()?;
        assert_eq!(
            ConfigfsTsmProvider::new_for_test(empty_dir.path().to_path_buf()).err(),
            Some(AttestError::HardwareTeeUnavailable)
        );
        assert_no_subdirs_remain(empty_dir.path())?;

        let gpu_stub = GpuCcStubProvider;
        assert_eq!(gpu_stub.tier(), AssuranceTier::ConfidentialGpu);
        assert_eq!(gpu_stub.hardware_tee_label(), "gpu-cc");
        assert_eq!(
            gpu_stub.collect_evidence(&[0u8; 64]),
            Err(AttestError::HardwareTeeUnavailable)
        );
        Ok(())
    }

    #[test]
    fn configfs_tsm_mock_sev_and_tdx_succeed_and_clean_up_dir(
    ) -> Result<(), Box<dyn std::error::Error>> {
        for (kernel_name, expected_label) in [("sev_guest", "sev-snp"), ("tdx_guest", "tdx")] {
            let dir = tempfile::tempdir()?;
            let reactor = Arc::new(MockTsmReactor::new(
                kernel_name,
                kernel_name,
                MockFailureMode::None,
            ));
            let provider =
                ConfigfsTsmProvider::new_for_test_with_reactor(dir.path().to_path_buf(), reactor)?;
            assert_eq!(provider.tier(), AssuranceTier::ConfidentialCpu);
            assert_eq!(provider.hardware_tee_label(), expected_label);
            assert_no_subdirs_remain(dir.path())?;

            let report_data = [0x5Au8; 64];
            let tee = provider.collect_evidence(&report_data)?;
            assert_eq!(tee.tier(), AssuranceTier::ConfidentialCpu);
            assert_eq!(tee.hardware_tee_label(), expected_label);
            assert_eq!(tee.state(), HardwareTeeState::CpuOnly);

            let quote_b64 = tee.quote_base64().ok_or("missing quote_base64")?;
            let quote_bytes = STANDARD.decode(quote_b64)?;
            verify_quote_report_data(expected_label, &quote_bytes, &report_data)?;
            assert_no_subdirs_remain(dir.path())?;
        }
        Ok(())
    }

    #[test]
    fn configfs_tsm_rejects_unknown_and_mismatched_provider_and_cleans_up(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let unknown_reactor = Arc::new(MockTsmReactor::new(
            "coco_unknown",
            "coco_unknown",
            MockFailureMode::None,
        ));
        assert_eq!(
            ConfigfsTsmProvider::new_for_test_with_reactor(
                dir.path().to_path_buf(),
                unknown_reactor,
            )
            .err(),
            Some(AttestError::UnsupportedTeeProvider)
        );
        assert_no_subdirs_remain(dir.path())?;

        let mismatch_reactor = Arc::new(MockTsmReactor::new(
            "sev_guest",
            "tdx_guest",
            MockFailureMode::MismatchProviderAfterStartup,
        ));
        let provider = ConfigfsTsmProvider::new_for_test_with_reactor(
            dir.path().to_path_buf(),
            mismatch_reactor,
        )?;
        assert!(matches!(
            provider.collect_evidence(&[0x11u8; 64]),
            Err(AttestError::InvalidQuote(_))
        ));
        assert_no_subdirs_remain(dir.path())?;
        Ok(())
    }

    #[test]
    fn configfs_tsm_rejects_generation_races_and_cleans_up(
    ) -> Result<(), Box<dyn std::error::Error>> {
        for mode in [
            MockFailureMode::NoIncrementAfterWrite,
            MockFailureMode::BumpDuringOutblobRead,
        ] {
            let dir = tempfile::tempdir()?;
            let reactor = Arc::new(MockTsmReactor::new("sev_guest", "sev_guest", mode));
            let provider =
                ConfigfsTsmProvider::new_for_test_with_reactor(dir.path().to_path_buf(), reactor)?;
            assert!(matches!(
                provider.collect_evidence(&[0x22u8; 64]),
                Err(AttestError::InvalidQuote(_))
            ));
            assert_no_subdirs_remain(dir.path())?;
        }
        Ok(())
    }

    #[test]
    fn configfs_tsm_enforces_outblob_bounds_and_cleans_up() -> Result<(), Box<dyn std::error::Error>>
    {
        for mode in [
            MockFailureMode::EmptyOutblob,
            MockFailureMode::OversizedOutblob,
        ] {
            let dir = tempfile::tempdir()?;
            let reactor = Arc::new(MockTsmReactor::new("tdx_guest", "tdx_guest", mode));
            let provider =
                ConfigfsTsmProvider::new_for_test_with_reactor(dir.path().to_path_buf(), reactor)?;
            assert!(matches!(
                provider.collect_evidence(&[0x33u8; 64]),
                Err(AttestError::InvalidQuote(_))
            ));
            assert_no_subdirs_remain(dir.path())?;
        }

        let dir = tempfile::tempdir()?;
        let reactor = Arc::new(MockTsmReactor::new(
            "tdx_guest",
            "tdx_guest",
            MockFailureMode::ExactMaxOutblob,
        ));
        let provider =
            ConfigfsTsmProvider::new_for_test_with_reactor(dir.path().to_path_buf(), reactor)?;
        let tee = provider.collect_evidence(&[0x33u8; 64])?;
        let quote_bytes = STANDARD.decode(tee.quote_base64().ok_or("missing quote")?)?;
        assert_eq!(quote_bytes.len(), 65_536);
        assert_no_subdirs_remain(dir.path())?;
        Ok(())
    }

    #[test]
    fn configfs_tsm_rejects_short_or_mismatched_quote_report_data_and_cleans_up(
    ) -> Result<(), Box<dyn std::error::Error>> {
        for kernel_name in ["sev_guest", "tdx_guest"] {
            for mode in [
                MockFailureMode::ShortQuote,
                MockFailureMode::WrongReportData,
            ] {
                let dir = tempfile::tempdir()?;
                let reactor = Arc::new(MockTsmReactor::new(kernel_name, kernel_name, mode));
                let provider = ConfigfsTsmProvider::new_for_test_with_reactor(
                    dir.path().to_path_buf(),
                    reactor,
                )?;
                assert!(matches!(
                    provider.collect_evidence(&[0x44u8; 64]),
                    Err(AttestError::InvalidQuote(_))
                ));
                assert_no_subdirs_remain(dir.path())?;
            }
        }

        assert_eq!(
            verify_quote_report_data("unknown-tee", &[0u8; 1024], &[0u8; 64]),
            Err(AttestError::UnsupportedTeeProvider)
        );
        Ok(())
    }

    #[test]
    fn configfs_tsm_serializes_concurrent_collect_evidence_calls(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let reactor = Arc::new(MockTsmReactor::new(
            "sev_guest",
            "sev_guest",
            MockFailureMode::None,
        ));
        let provider = Arc::new(ConfigfsTsmProvider::new_for_test_with_reactor(
            dir.path().to_path_buf(),
            reactor,
        )?);

        let mut handles = Vec::new();
        for idx in 0u8..8u8 {
            let p = Arc::clone(&provider);
            handles.push(std::thread::spawn(move || -> Result<(), AttestError> {
                let report_data = [idx; 64];
                let tee = p.collect_evidence(&report_data)?;
                let quote_b64 = tee
                    .quote_base64()
                    .ok_or_else(|| AttestError::InvalidQuote("missing quote".to_string()))?;
                let quote = STANDARD
                    .decode(quote_b64)
                    .map_err(|_| AttestError::InvalidQuote("bad base64".to_string()))?;
                verify_quote_report_data("sev-snp", &quote, &report_data)
            }));
        }
        for handle in handles {
            handle.join().map_err(|_| "worker thread panicked")??;
        }
        assert_no_subdirs_remain(dir.path())?;
        Ok(())
    }

    #[test]
    fn service_rejects_mismatched_tier_invalid_bounds_and_phase2_confidential_without_tee_or_fips(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (tls, weights, _dir) = test_tls_and_weights()?;
        let signer = Arc::new(Ed25519Keypair::generate()?);

        // Zero concurrency rejected.
        assert!(matches!(
            AttestationConfig::from_verified(
                AssuranceTier::SovereignLocal,
                "meta-llama-3-8b".to_string(),
                &tls,
                &weights,
                0,
                DEFAULT_REQUEST_TIMEOUT,
            ),
            Err(AttestError::InvalidConfig(_))
        ));

        // Concurrency above Semaphore::MAX_PERMITS rejected (no panic).
        assert!(matches!(
            AttestationConfig::from_verified(
                AssuranceTier::SovereignLocal,
                "meta-llama-3-8b".to_string(),
                &tls,
                &weights,
                Semaphore::MAX_PERMITS.saturating_add(1),
                DEFAULT_REQUEST_TIMEOUT,
            ),
            Err(AttestError::InvalidConfig(_))
        ));

        // Mismatched provider tier rejected.
        let cpu_cfg = AttestationConfig::from_verified(
            AssuranceTier::ConfidentialCpu,
            "meta-llama-3-8b".to_string(),
            &tls,
            &weights,
            DEFAULT_MAX_CONCURRENCY,
            DEFAULT_REQUEST_TIMEOUT,
        )?;
        assert!(matches!(
            AttestationService::new(
                cpu_cfg.clone(),
                Arc::new(SovereignLocalProvider),
                signer.clone(),
            ),
            Err(AttestError::InvalidConfig(_))
        ));

        // Confidential-CPU fails closed when hardware TEE is unavailable.
        assert_eq!(
            ConfigfsTsmProvider::new().err(),
            Some(AttestError::HardwareTeeUnavailable)
        );

        // Even with a mock configfs-tsm provider, Confidential-CPU fails closed without active FIPS TLS.
        if !tls.fips_active() {
            let tsm_dir = tempfile::tempdir()?;
            let reactor = Arc::new(MockTsmReactor::new(
                "sev_guest",
                "sev_guest",
                MockFailureMode::None,
            ));
            let tsm_provider = Arc::new(ConfigfsTsmProvider::new_for_test_with_reactor(
                tsm_dir.path().to_path_buf(),
                reactor,
            )?);
            assert!(matches!(
                AttestationService::new(cpu_cfg, tsm_provider, signer.clone()),
                Err(AttestError::InvalidConfig(_))
            ));
            assert_no_subdirs_remain(tsm_dir.path())?;
        }

        let gpu_cfg = AttestationConfig::from_verified(
            AssuranceTier::ConfidentialGpu,
            "meta-llama-3-8b".to_string(),
            &tls,
            &weights,
            DEFAULT_MAX_CONCURRENCY,
            DEFAULT_REQUEST_TIMEOUT,
        )?;
        assert_eq!(
            AttestationService::new(gpu_cfg, Arc::new(GpuCcStubProvider), signer).err(),
            Some(AttestError::HardwareTeeUnavailable)
        );
        Ok(())
    }

    struct CapturingSovereignProvider {
        captured_report_data: Mutex<Option<[u8; 64]>>,
    }

    impl CapturingSovereignProvider {
        fn new() -> Self {
            Self {
                captured_report_data: Mutex::new(None),
            }
        }
    }

    impl AttestationProvider for CapturingSovereignProvider {
        fn tier(&self) -> AssuranceTier {
            AssuranceTier::SovereignLocal
        }

        fn hardware_tee_label(&self) -> &'static str {
            "none"
        }

        fn collect_evidence(&self, report_data: &[u8; 64]) -> Result<VerifiedTee, AttestError> {
            let mut guard = self
                .captured_report_data
                .lock()
                .map_err(|_| AttestError::InvalidConfig("mutex poisoned".to_string()))?;
            *guard = Some(*report_data);
            Ok(VerifiedTee::new(
                AssuranceTier::SovereignLocal,
                "none",
                HardwareTeeState::None,
                None,
            ))
        }
    }

    #[test]
    fn confidential_v5_quotes_match_offline_report_binding(
    ) -> Result<(), Box<dyn std::error::Error>> {
        use crate::test_support::{signing_key, MockSnpCpuProvider, MockTdxCpuProvider, TEST_NOW};
        use aws_lc_rs::signature::{
            ECDSA_P256_SHA256_FIXED_SIGNING, ECDSA_P384_SHA384_FIXED_SIGNING,
        };
        use ballast_crypto::{
            hpke::RecipientKeypair,
            hpke_pq::{MlKem1024Keypair, PqRecipientKeypair},
            receipt::MlDsa87Keypair,
        };

        let (tls, weights, _dir) = test_tls_and_weights()?;
        let mut signer = Ed25519Keypair::generate()?;
        signer.hybrid = Some(MlDsa87Keypair::generate()?);
        // The bootstrap entry point calls build_signed_bundle without starting a listener.
        let config = AttestationConfig::from_kms_bootstrap_pinned(
            AssuranceTier::ConfidentialCpu,
            "test-model".into(),
            &tls,
            weights.manifest_sha256().to_owned(),
            RecipientKeypair::generate()?
                .public_key()
                .public_key_bytes(),
            DEFAULT_MAX_CONCURRENCY,
            DEFAULT_REQUEST_TIMEOUT,
        )?
        .with_pq_key(PqRecipientKeypair::generate()?.public_key())
        .with_mlkem(&MlKem1024Keypair::generate()?);
        for stale in [None, Some([0u8; 64])] {
            let snp = MockSnpCpuProvider {
                vcek: signing_key("amd-vcek-key.der", &ECDSA_P384_SHA384_FIXED_SIGNING)
                    .ok_or("VCEK fixture")?,
                override_report_data: stale,
            };
            let tdx = MockTdxCpuProvider {
                pck: signing_key("intel-pck-key.der", &ECDSA_P256_SHA256_FIXED_SIGNING)
                    .ok_or("PCK fixture")?,
                override_report_data: stale,
            };
            for provider in [&snp as &dyn AttestationProvider, &tdx] {
                let bundle = service::build_kms_bootstrap_bundle(
                    &config,
                    provider,
                    &signer,
                    &valid_nonce(),
                    TEST_NOW,
                )?;
                assert!(bundle.mldsa87_signature_base64.is_some());
                assert!(bundle.mlkem1024_public_key_base64.is_some());
                // Both signatures cover even the stale quote. Only report binding rejects it.
                let verified = verify_attestation(&signer.verifying_key_bytes(), &bundle);
                if stale.is_some() {
                    assert!(verified.is_err());
                } else {
                    verified?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn service_binds_canonical_v2_report_data_with_and_without_hpke_key(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (tls, weights, _dir) = test_tls_and_weights()?;
        let signer = Arc::new(Ed25519Keypair::generate()?);
        let nonce = valid_nonce();
        let decoded_nonce = hex::decode(&nonce)?;

        // Without HPKE key.
        let cfg_no_hpke = AttestationConfig::from_verified(
            AssuranceTier::SovereignLocal,
            "meta-llama-3-8b".to_string(),
            &tls,
            &weights,
            DEFAULT_MAX_CONCURRENCY,
            DEFAULT_REQUEST_TIMEOUT,
        )?;
        assert_eq!(cfg_no_hpke.hpke_public_key(), None);
        let cap_no_hpke = Arc::new(CapturingSovereignProvider::new());
        let svc_no_hpke = AttestationService::new(
            cfg_no_hpke,
            Arc::clone(&cap_no_hpke) as Arc<dyn AttestationProvider>,
            signer.clone(),
        )?;
        let bundle_no_hpke = svc_no_hpke.build_bundle(&nonce, 1_765_200_000)?;
        assert_eq!(bundle_no_hpke.hpke_public_key_base64, None);
        verify_attestation(&signer.verifying_key_bytes(), &bundle_no_hpke)?;

        let expected_transcript_no_hpke = build_report_data_v2_transcript(
            &decoded_nonce,
            tls.spki_sha256(),
            weights.manifest_sha256(),
            &signer.verifying_key_bytes(),
            None,
        )?;
        let expected_digest_no_hpke = sha512_chunks(&[&expected_transcript_no_hpke]);
        let actual_no_hpke = *cap_no_hpke
            .captured_report_data
            .lock()
            .map_err(|_| "mutex poisoned")?;
        assert_eq!(actual_no_hpke, Some(expected_digest_no_hpke));

        // With HPKE key (sourced strictly from RecipientKeypair).
        let hpke_keypair = ballast_crypto::hpke::RecipientKeypair::generate()?;
        let hpke_pub = hpke_keypair.public_key().public_key_bytes();
        let cfg_with_hpke = AttestationConfig::from_verified(
            AssuranceTier::SovereignLocal,
            "meta-llama-3-8b".to_string(),
            &tls,
            &weights,
            DEFAULT_MAX_CONCURRENCY,
            DEFAULT_REQUEST_TIMEOUT,
        )?
        .with_hpke_public_key(hpke_keypair.public_key());
        assert_eq!(cfg_with_hpke.hpke_public_key(), Some(hpke_pub));
        let cap_with_hpke = Arc::new(CapturingSovereignProvider::new());
        let svc_with_hpke = AttestationService::new(
            cfg_with_hpke,
            Arc::clone(&cap_with_hpke) as Arc<dyn AttestationProvider>,
            signer.clone(),
        )?;
        let bundle_with_hpke = svc_with_hpke.build_bundle(&nonce, 1_765_200_000)?;
        assert_eq!(
            bundle_with_hpke.hpke_public_key_base64,
            Some(STANDARD.encode(hpke_pub))
        );
        verify_attestation(&signer.verifying_key_bytes(), &bundle_with_hpke)?;

        let expected_transcript_with_hpke = build_report_data_v2_transcript(
            &decoded_nonce,
            tls.spki_sha256(),
            weights.manifest_sha256(),
            &signer.verifying_key_bytes(),
            Some(&hpke_pub),
        )?;
        let expected_digest_with_hpke = sha512_chunks(&[&expected_transcript_with_hpke]);
        let actual_with_hpke = *cap_with_hpke
            .captured_report_data
            .lock()
            .map_err(|_| "mutex poisoned")?;
        assert_eq!(actual_with_hpke, Some(expected_digest_with_hpke));
        assert_ne!(expected_digest_no_hpke, expected_digest_with_hpke);
        Ok(())
    }

    #[tokio::test]
    async fn http_attestation_returns_verified_ed25519_bundle_and_no_store_header(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (tls, weights, _dir) = test_tls_and_weights()?;
        let signer = Arc::new(Ed25519Keypair::generate()?);
        let cfg = AttestationConfig::from_verified(
            AssuranceTier::SovereignLocal,
            "meta-llama-3-8b".to_string(),
            &tls,
            &weights,
            DEFAULT_MAX_CONCURRENCY,
            DEFAULT_REQUEST_TIMEOUT,
        )?;
        let service = Arc::new(AttestationService::new(
            cfg.clone(),
            Arc::new(SovereignLocalProvider),
            signer.clone(),
        )?);

        let app = router(service);
        let nonce = valid_nonce();
        let req = Request::builder()
            .uri(format!("/.well-known/attestation?nonce={nonce}"))
            .body(Body::empty())?;

        let response = app.oneshot(req).await?;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response
                .headers()
                .get(header::CACHE_CONTROL)
                .and_then(|v| v.to_str().ok()),
            Some("no-store")
        );

        let bytes = response.into_body().collect().await?.to_bytes();
        let bundle: AttestationBundleV1 = parse_json_no_duplicate_keys(&bytes)?;
        assert_eq!(bundle.schema_version, ATTESTATION_SCHEMA_VERSION);
        assert_eq!(bundle.assurance_tier, AssuranceTier::SovereignLocal);
        assert_eq!(bundle.hardware_tee, "none");
        assert_eq!(bundle.fips_mode, tls.fips_active());
        assert_eq!(
            bundle.weight_verification,
            WeightVerificationMode::PinnedLocalDir
        );
        assert_eq!(bundle.image_digest, None);
        assert_eq!(bundle.hpke_public_key_base64, None);
        assert_eq!(bundle.tee_quote_base64, None);
        assert_eq!(bundle.model_manifest_sha256, weights.manifest_sha256());
        assert_eq!(bundle.tls_spki_sha256, tls.spki_sha256());
        assert_eq!(bundle.nonce, nonce);

        // Verify real Ed25519 signature via ballast-crypto.
        verify_attestation(&signer.verifying_key_bytes(), &bundle)?;
        Ok(())
    }

    #[tokio::test]
    async fn http_attestation_rejects_invalid_nonces_and_returns_503_when_saturated(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (tls, weights, _dir) = test_tls_and_weights()?;
        let signer = Arc::new(Ed25519Keypair::generate()?);
        let cfg = AttestationConfig::from_verified(
            AssuranceTier::SovereignLocal,
            "meta-llama-3-8b".to_string(),
            &tls,
            &weights,
            1,
            DEFAULT_REQUEST_TIMEOUT,
        )?;
        let service = Arc::new(AttestationService::new(
            cfg,
            Arc::new(SovereignLocalProvider),
            signer,
        )?);
        let app = router(Arc::clone(&service));

        let oversized_query = format!("nonce={}", "a".repeat(251));
        for uri in [
            "/.well-known/attestation".to_string(),
            format!("/.well-known/attestation?nonce={}", "0A".repeat(16)),
            format!("/.well-known/attestation?{oversized_query}"),
        ] {
            let resp = app
                .clone()
                .oneshot(Request::builder().uri(&uri).body(Body::empty())?)
                .await?;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        }

        let permit = service.semaphore().try_acquire()?;
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/.well-known/attestation?nonce={}", valid_nonce()))
                    .body(Body::empty())?,
            )
            .await?;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            resp.headers()
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("1")
        );
        drop(permit);
        Ok(())
    }
}
