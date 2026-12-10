// SPDX-License-Identifier: Apache-2.0

//! Fail-closed startup and runtime error type for the proxy perimeter.

use crate::reload::ReloadError;
use ballast_attest::AttestError;
use ballast_core::endpoint::EndpointError;
use ballast_core::schema::SchemaError;
use ballast_core::GuardrailError;
use ballast_crypto::CryptoError;
use thiserror::Error;

/// Errors raised while validating, starting, or serving the proxy perimeter.
#[derive(Debug, Error)]
pub enum ProxyError {
    #[error("invalid proxy configuration: {0}")]
    Config(&'static str),
    #[error("confidential assurance tiers are unavailable in Phase 1")]
    ConfidentialTierUnavailable,
    #[error("upstream endpoint rejected: {0}")]
    Endpoint(#[from] EndpointError),
    #[error("startup guardrail violated: {0}")]
    Guardrail(#[from] GuardrailError),
    #[error("cryptographic startup step failed: {0}")]
    Crypto(#[from] CryptoError),
    #[error("attestation startup failed: {0}")]
    Attest(#[from] AttestError),
    #[error("schema operation failed: {0}")]
    Schema(#[from] SchemaError),
    #[error("upstream model check failed: {0}")]
    UpstreamModel(&'static str),
    #[error("receipt log failed: {0}")]
    ReceiptLog(&'static str),
    #[error("internal state error: {0}")]
    Internal(&'static str),
    #[error("I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization failed")]
    Json(#[from] serde_json::Error),
    #[error("credential reload failed: {0}")]
    Reload(#[from] ReloadError),
}
