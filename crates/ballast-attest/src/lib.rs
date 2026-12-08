// SPDX-License-Identifier: Apache-2.0

//! Attestation provider traits and bounded-concurrency `/.well-known/attestation` service.

pub mod http;
pub mod provider;
pub mod service;

pub use http::{router, MAX_ATTESTATION_QUERY_BYTES};
pub use provider::{
    AttestationProvider, ConfigfsTsmStubProvider, GpuCcStubProvider, SovereignLocalProvider,
    VerifiedTee,
};
pub use service::{
    AttestationConfig, AttestationService, BundleSigner, DEFAULT_MAX_CONCURRENCY,
    DEFAULT_REQUEST_TIMEOUT,
};

use ballast_core::schema::SchemaError;
use thiserror::Error;

/// Errors returned by attestation providers, bundle signing, and the attestation service.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum AttestError {
    #[error("hardware TEE attestation is unavailable in Phase 1")]
    HardwareTeeUnavailable,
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
    use axum::body::Body;
    use axum::http::{header, Request, StatusCode};
    use ballast_core::schema::{
        parse_json_no_duplicate_keys, AttestationBundleV1, WeightVerificationMode,
        ATTESTATION_SCHEMA_VERSION,
    };
    use ballast_core::{AssuranceTier, HardwareTeeState};
    use ballast_crypto::receipt::{verify_attestation, Ed25519Keypair};
    use ballast_crypto::tls::build_tls_server_config;
    use ballast_crypto::weights::verify_weights_path;
    use http_body_util::BodyExt;
    use std::path::Path;
    use std::sync::Arc;
    use tokio::sync::Semaphore;
    use tower::ServiceExt;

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
    fn phase2_tee_stubs_fail_closed() {
        let cpu_stub = ConfigfsTsmStubProvider;
        assert_eq!(cpu_stub.tier(), AssuranceTier::ConfidentialCpu);
        assert_eq!(cpu_stub.hardware_tee_label(), "configfs-tsm");
        assert_eq!(
            cpu_stub.collect_evidence(&[0u8; 64]),
            Err(AttestError::HardwareTeeUnavailable)
        );

        let gpu_stub = GpuCcStubProvider;
        assert_eq!(gpu_stub.tier(), AssuranceTier::ConfidentialGpu);
        assert_eq!(gpu_stub.hardware_tee_label(), "gpu-cc");
        assert_eq!(
            gpu_stub.collect_evidence(&[0u8; 64]),
            Err(AttestError::HardwareTeeUnavailable)
        );
    }

    #[test]
    fn service_rejects_mismatched_tier_invalid_bounds_and_phase2_stubs_at_startup(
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

        // Confidential-CPU and Confidential-GPU fail closed at startup (constructor refuses).
        assert_eq!(
            AttestationService::new(cpu_cfg, Arc::new(ConfigfsTsmStubProvider), signer.clone())
                .err(),
            Some(AttestError::HardwareTeeUnavailable)
        );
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
