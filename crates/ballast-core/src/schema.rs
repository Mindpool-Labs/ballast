// SPDX-License-Identifier: Apache-2.0

//! Versioned wire schemas, domain-separated signing helpers, and strict JSON parsing.

use crate::{
    is_valid_nonce_hex, is_valid_sha256_hex, is_valid_tenant_id, AssuranceTier, BackendKind,
};
use serde::de::{self, DeserializeOwned, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;
use thiserror::Error;

/// Maximum JSON-safe unsigned integer (`2^53`).
pub const MAX_SAFE_JSON_INT: u64 = 1u64 << 53;

/// Schema version constant for [`AttestationBundleV1`].
pub const ATTESTATION_SCHEMA_VERSION: &str = "ballast.attestation.v1";
/// Schema version constant for [`OagsInferenceGrantV1`].
pub const GRANT_SCHEMA_VERSION: &str = "oags.inference-grant.v1";
/// Schema version constant for [`InferenceReceiptV1`].
pub const RECEIPT_SCHEMA_VERSION: &str = "oags.inference-receipt.v1";
/// Schema version constant for [`OipsLocalitySignalV1`].
pub const OIPS_SCHEMA_VERSION: &str = "oips.locality-signal.v1";
/// Schema version constant for [`HpkeRequestEnvelopeV1`] and [`HpkeResponseEnvelopeV1`].
pub const HPKE_SCHEMA_VERSION: &str = "ballast.hpke.v1";
/// HTTP media type for HPKE-encrypted inference requests and responses.
pub const HPKE_MEDIA_TYPE: &str = "application/vnd.ballast.hpke+json";

/// Domain separator prefix for Ed25519 signing of [`AttestationBundleV1`].
pub const ATTESTATION_DOMAIN: &[u8] = b"ballast:attestation:v1\0";
/// Domain separator prefix for Ed25519 signing of [`OagsInferenceGrantV1`].
pub const GRANT_DOMAIN: &[u8] = b"ballast:oags:inference-grant:v1\0";
/// Domain separator prefix for Ed25519 signing of [`InferenceReceiptV1`].
pub const RECEIPT_DOMAIN: &[u8] = b"ballast:oags:inference-receipt:v1\0";
/// Domain separator prefix for HPKE request AAD.
pub const HPKE_REQUEST_AAD_DOMAIN: &[u8] = b"ballast:hpke:req:v1\0";
/// Domain separator prefix for HPKE response AAD.
pub const HPKE_RESPONSE_AAD_DOMAIN: &[u8] = b"ballast:hpke:resp:v1\0";
/// Domain separator prefix for v2 hardware quote `report_data` transcript hashing.
pub const REPORT_DATA_V2_DOMAIN: &[u8] = b"ballast:report-data:v2\0";

/// Honest description of how local weights were verified at startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WeightVerificationMode {
    /// Streaming SHA-256 computed over local directory without an external expected pin.
    MeasuredLocalDir,
    /// Streaming SHA-256 computed over local directory and matched against an expected pin.
    PinnedLocalDir,
    /// Sealed archive decrypted directly into swap-free `ramfs` and matched against an expected pin.
    RamOnlyUnsealed,
}

/// Wire schema validation and parsing errors.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SchemaError {
    #[error("invalid JSON: {0}")]
    Json(String),
    #[error("duplicate JSON object key: {0}")]
    DuplicateKey(String),
    #[error("invalid schema_version: expected {expected}, got {actual}")]
    InvalidSchemaVersion {
        expected: &'static str,
        actual: String,
    },
    #[error("invalid field `{field}`: {reason}")]
    InvalidField {
        field: &'static str,
        reason: &'static str,
    },
    #[error("integer field `{field}` exceeds JSON-safe bound 2^53")]
    IntegerOutOfRange { field: &'static str },
}

/// Validates that a JSON document contains no duplicate object keys at any nesting level,
/// then deserializes into `T`.
///
/// # Errors
/// Returns [`SchemaError::DuplicateKey`] if any JSON object repeats a key, or [`SchemaError::Json`]
/// on syntax or type mismatch.
pub fn parse_json_no_duplicate_keys<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, SchemaError> {
    let mut de = serde_json::Deserializer::from_slice(bytes);
    NoDupCheck::deserialize(&mut de).map_err(|err| {
        let msg = err.to_string();
        if let Some(rest) = msg.strip_prefix("duplicate key: ") {
            let key = rest.split(" at line ").next().unwrap_or(rest);
            SchemaError::DuplicateKey(key.to_string())
        } else {
            SchemaError::Json(msg)
        }
    })?;
    de.end().map_err(|err| SchemaError::Json(err.to_string()))?;

    serde_json::from_slice(bytes).map_err(|err| SchemaError::Json(err.to_string()))
}

struct NoDupCheck;

impl<'de> Deserialize<'de> for NoDupCheck {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct NoDupVisitor;

        impl<'de> Visitor<'de> for NoDupVisitor {
            type Value = NoDupCheck;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any valid JSON value without duplicate object keys")
            }

            fn visit_bool<E>(self, _v: bool) -> Result<Self::Value, E> {
                Ok(NoDupCheck)
            }
            fn visit_i64<E>(self, _v: i64) -> Result<Self::Value, E> {
                Ok(NoDupCheck)
            }
            fn visit_u64<E>(self, _v: u64) -> Result<Self::Value, E> {
                Ok(NoDupCheck)
            }
            fn visit_f64<E>(self, _v: f64) -> Result<Self::Value, E> {
                Ok(NoDupCheck)
            }
            fn visit_str<E>(self, _v: &str) -> Result<Self::Value, E> {
                Ok(NoDupCheck)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(NoDupCheck)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(NoDupCheck)
            }
            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                while seq.next_element::<NoDupCheck>()?.is_some() {}
                Ok(NoDupCheck)
            }
            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut seen = HashSet::new();
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!("duplicate key: {key}")));
                    }
                    let _ = map.next_value::<NoDupCheck>()?;
                }
                Ok(NoDupCheck)
            }
        }

        deserializer.deserialize_any(NoDupVisitor)
    }
}

fn check_safe_int(field: &'static str, value: u64) -> Result<(), SchemaError> {
    if value > MAX_SAFE_JSON_INT {
        return Err(SchemaError::IntegerOutOfRange { field });
    }
    Ok(())
}

/// Unsigned canonical payload for [`AttestationBundleV1`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttestationBundlePayloadV1 {
    pub schema_version: String,
    pub assurance_tier: AssuranceTier,
    pub hardware_tee: String,
    pub fips_mode: bool,
    pub weight_verification: WeightVerificationMode,
    pub model_id: String,
    pub image_digest: Option<String>,
    pub model_manifest_sha256: String,
    pub tls_spki_sha256: String,
    pub hpke_public_key_base64: Option<String>,
    pub receipt_verifying_key_base64: String,
    pub nonce: String,
    pub issued_at_unix: u64,
    pub tee_quote_base64: Option<String>,
}

impl AttestationBundlePayloadV1 {
    /// Produces the exact domain-separated bytes signed by Ed25519.
    ///
    /// # Errors
    /// Returns [`SchemaError`] if validation or serialization fails.
    pub fn signing_bytes(&self) -> Result<Vec<u8>, SchemaError> {
        self.validate()?;
        let json = serde_json::to_vec(self).map_err(|err| SchemaError::Json(err.to_string()))?;
        let mut out = Vec::with_capacity(ATTESTATION_DOMAIN.len().saturating_add(json.len()));
        out.extend_from_slice(ATTESTATION_DOMAIN);
        out.extend_from_slice(&json);
        Ok(out)
    }

    /// Validates all structural invariants of the attestation payload.
    ///
    /// # Errors
    /// Returns [`SchemaError`] on malformed fields.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.schema_version != ATTESTATION_SCHEMA_VERSION {
            return Err(SchemaError::InvalidSchemaVersion {
                expected: ATTESTATION_SCHEMA_VERSION,
                actual: self.schema_version.clone(),
            });
        }
        if !is_valid_sha256_hex(&self.model_manifest_sha256) {
            return Err(SchemaError::InvalidField {
                field: "model_manifest_sha256",
                reason: "must be 64 lowercase hex characters",
            });
        }
        if !is_valid_sha256_hex(&self.tls_spki_sha256) {
            return Err(SchemaError::InvalidField {
                field: "tls_spki_sha256",
                reason: "must be 64 lowercase hex characters",
            });
        }
        if !is_valid_nonce_hex(&self.nonce) {
            return Err(SchemaError::InvalidField {
                field: "nonce",
                reason: "must be 32-128 lowercase hex characters (even length)",
            });
        }
        check_safe_int("issued_at_unix", self.issued_at_unix)?;
        Ok(())
    }

    /// Combines this payload with an Ed25519 signature into [`AttestationBundleV1`].
    #[must_use]
    pub fn into_signed(self, signature_base64: String) -> AttestationBundleV1 {
        AttestationBundleV1 {
            schema_version: self.schema_version,
            assurance_tier: self.assurance_tier,
            hardware_tee: self.hardware_tee,
            fips_mode: self.fips_mode,
            weight_verification: self.weight_verification,
            model_id: self.model_id,
            image_digest: self.image_digest,
            model_manifest_sha256: self.model_manifest_sha256,
            tls_spki_sha256: self.tls_spki_sha256,
            hpke_public_key_base64: self.hpke_public_key_base64,
            receipt_verifying_key_base64: self.receipt_verifying_key_base64,
            nonce: self.nonce,
            issued_at_unix: self.issued_at_unix,
            tee_quote_base64: self.tee_quote_base64,
            signature_base64,
        }
    }
}

/// Signed attestation bundle returned by `GET /.well-known/attestation`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttestationBundleV1 {
    pub schema_version: String,
    pub assurance_tier: AssuranceTier,
    pub hardware_tee: String,
    pub fips_mode: bool,
    pub weight_verification: WeightVerificationMode,
    pub model_id: String,
    pub image_digest: Option<String>,
    pub model_manifest_sha256: String,
    pub tls_spki_sha256: String,
    pub hpke_public_key_base64: Option<String>,
    pub receipt_verifying_key_base64: String,
    pub nonce: String,
    pub issued_at_unix: u64,
    pub tee_quote_base64: Option<String>,
    pub signature_base64: String,
}

impl AttestationBundleV1 {
    /// Extracts the unsigned payload for signature verification.
    #[must_use]
    pub fn payload(&self) -> AttestationBundlePayloadV1 {
        AttestationBundlePayloadV1 {
            schema_version: self.schema_version.clone(),
            assurance_tier: self.assurance_tier,
            hardware_tee: self.hardware_tee.clone(),
            fips_mode: self.fips_mode,
            weight_verification: self.weight_verification,
            model_id: self.model_id.clone(),
            image_digest: self.image_digest.clone(),
            model_manifest_sha256: self.model_manifest_sha256.clone(),
            tls_spki_sha256: self.tls_spki_sha256.clone(),
            hpke_public_key_base64: self.hpke_public_key_base64.clone(),
            receipt_verifying_key_base64: self.receipt_verifying_key_base64.clone(),
            nonce: self.nonce.clone(),
            issued_at_unix: self.issued_at_unix,
            tee_quote_base64: self.tee_quote_base64.clone(),
        }
    }
}

/// Scoped OAGS inference authorization grant (carried in `X-OAGS-Grant` envelope).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OagsInferenceGrantV1 {
    pub schema_version: String,
    pub grant_id: String,
    pub tenant_id: String,
    pub issuer_id: String,
    pub audience: String,
    pub allowed_models: Vec<String>,
    pub min_assurance_tier: AssuranceTier,
    pub max_prompt_tokens: u64,
    pub max_completion_tokens: u64,
    pub max_total_tokens_budget: u64,
    pub not_before_unix: u64,
    pub expires_at_unix: u64,
}

impl OagsInferenceGrantV1 {
    /// Validates structural and range invariants of the grant.
    ///
    /// # Errors
    /// Returns [`SchemaError`] if any field is malformed or out of bounds.
    pub fn validate_fields(&self) -> Result<(), SchemaError> {
        if self.schema_version != GRANT_SCHEMA_VERSION {
            return Err(SchemaError::InvalidSchemaVersion {
                expected: GRANT_SCHEMA_VERSION,
                actual: self.schema_version.clone(),
            });
        }
        if self.grant_id.is_empty() || self.grant_id.len() > 128 {
            return Err(SchemaError::InvalidField {
                field: "grant_id",
                reason: "must be 1-128 characters",
            });
        }
        if !is_valid_tenant_id(&self.tenant_id) {
            return Err(SchemaError::InvalidField {
                field: "tenant_id",
                reason: "must be 1-128 ASCII [a-zA-Z0-9._-] characters",
            });
        }
        if self.issuer_id.is_empty() || self.issuer_id.len() > 128 {
            return Err(SchemaError::InvalidField {
                field: "issuer_id",
                reason: "must be 1-128 characters",
            });
        }
        if !is_valid_sha256_hex(&self.audience) {
            return Err(SchemaError::InvalidField {
                field: "audience",
                reason: "must be 64 lowercase hex characters",
            });
        }
        if self.allowed_models.is_empty() {
            return Err(SchemaError::InvalidField {
                field: "allowed_models",
                reason: "must contain at least one model ID",
            });
        }
        if self.max_prompt_tokens == 0 {
            return Err(SchemaError::InvalidField {
                field: "max_prompt_tokens",
                reason: "must be > 0",
            });
        }
        if self.max_completion_tokens == 0 {
            return Err(SchemaError::InvalidField {
                field: "max_completion_tokens",
                reason: "must be > 0",
            });
        }
        if self.max_total_tokens_budget == 0 {
            return Err(SchemaError::InvalidField {
                field: "max_total_tokens_budget",
                reason: "must be > 0",
            });
        }
        check_safe_int("max_prompt_tokens", self.max_prompt_tokens)?;
        check_safe_int("max_completion_tokens", self.max_completion_tokens)?;
        check_safe_int("max_total_tokens_budget", self.max_total_tokens_budget)?;
        check_safe_int("not_before_unix", self.not_before_unix)?;
        check_safe_int("expires_at_unix", self.expires_at_unix)?;
        if self.not_before_unix >= self.expires_at_unix {
            return Err(SchemaError::InvalidField {
                field: "not_before_unix",
                reason: "must be strictly less than expires_at_unix",
            });
        }
        Ok(())
    }
}

/// Terminal outcome recorded in [`InferenceReceiptV1`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptOutcome {
    Succeeded,
    UpstreamError,
    ClientAborted,
    BudgetExhausted,
    UsageUnknown,
}

/// Unsigned canonical payload for [`InferenceReceiptV1`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InferenceReceiptPayloadV1 {
    pub schema_version: String,
    pub seq: u64,
    pub prev_receipt_sha256: Option<String>,
    pub receipt_id: String,
    pub request_id: String,
    pub grant_id: String,
    pub tenant_id_hmac: String,
    pub model_id: String,
    pub weight_verification: WeightVerificationMode,
    pub model_manifest_sha256: String,
    pub assurance_tier: AssuranceTier,
    pub fips_mode: bool,
    pub reserved_tokens: u64,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub outcome: ReceiptOutcome,
    #[serde(default)]
    pub response_envelope_sha256: Option<String>,
    pub issued_at_unix: u64,
}

impl InferenceReceiptPayloadV1 {
    /// Produces the exact domain-separated bytes signed by Ed25519.
    ///
    /// # Errors
    /// Returns [`SchemaError`] if validation or serialization fails.
    pub fn signing_bytes(&self) -> Result<Vec<u8>, SchemaError> {
        self.validate()?;
        let json = serde_json::to_vec(self).map_err(|err| SchemaError::Json(err.to_string()))?;
        let mut out = Vec::with_capacity(RECEIPT_DOMAIN.len().saturating_add(json.len()));
        out.extend_from_slice(RECEIPT_DOMAIN);
        out.extend_from_slice(&json);
        Ok(out)
    }

    /// Validates all structural invariants of the receipt payload.
    ///
    /// # Errors
    /// Returns [`SchemaError`] on malformed fields.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.schema_version != RECEIPT_SCHEMA_VERSION {
            return Err(SchemaError::InvalidSchemaVersion {
                expected: RECEIPT_SCHEMA_VERSION,
                actual: self.schema_version.clone(),
            });
        }
        if self.seq == 0 {
            return Err(SchemaError::InvalidField {
                field: "seq",
                reason: "must be >= 1",
            });
        }
        if self.seq == 1 && self.prev_receipt_sha256.is_some() {
            return Err(SchemaError::InvalidField {
                field: "prev_receipt_sha256",
                reason: "must be null when seq == 1",
            });
        }
        if self.seq > 1 {
            let valid_prev = self
                .prev_receipt_sha256
                .as_deref()
                .is_some_and(is_valid_sha256_hex);
            if !valid_prev {
                return Err(SchemaError::InvalidField {
                    field: "prev_receipt_sha256",
                    reason: "must be 64 lowercase hex when seq > 1",
                });
            }
        }
        if !is_valid_sha256_hex(&self.tenant_id_hmac) {
            return Err(SchemaError::InvalidField {
                field: "tenant_id_hmac",
                reason: "must be 64 lowercase hex characters",
            });
        }
        if !is_valid_sha256_hex(&self.model_manifest_sha256) {
            return Err(SchemaError::InvalidField {
                field: "model_manifest_sha256",
                reason: "must be 64 lowercase hex characters",
            });
        }
        check_safe_int("seq", self.seq)?;
        check_safe_int("reserved_tokens", self.reserved_tokens)?;
        if let Some(p) = self.prompt_tokens {
            check_safe_int("prompt_tokens", p)?;
        }
        if let Some(c) = self.completion_tokens {
            check_safe_int("completion_tokens", c)?;
        }
        if let Some(ref digest) = self.response_envelope_sha256 {
            if !is_valid_sha256_hex(digest) {
                return Err(SchemaError::InvalidField {
                    field: "response_envelope_sha256",
                    reason: "must be 64 lowercase hex characters when present",
                });
            }
        }
        check_safe_int("issued_at_unix", self.issued_at_unix)?;
        Ok(())
    }

    /// Combines this payload with an Ed25519 signature into [`InferenceReceiptV1`].
    #[must_use]
    pub fn into_signed(self, signature_base64: String) -> InferenceReceiptV1 {
        InferenceReceiptV1 {
            schema_version: self.schema_version,
            seq: self.seq,
            prev_receipt_sha256: self.prev_receipt_sha256,
            receipt_id: self.receipt_id,
            request_id: self.request_id,
            grant_id: self.grant_id,
            tenant_id_hmac: self.tenant_id_hmac,
            model_id: self.model_id,
            weight_verification: self.weight_verification,
            model_manifest_sha256: self.model_manifest_sha256,
            assurance_tier: self.assurance_tier,
            fips_mode: self.fips_mode,
            reserved_tokens: self.reserved_tokens,
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            outcome: self.outcome,
            response_envelope_sha256: self.response_envelope_sha256,
            issued_at_unix: self.issued_at_unix,
            signature_base64,
        }
    }
}

/// Signed, strictly content-free OAGS inference receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InferenceReceiptV1 {
    pub schema_version: String,
    pub seq: u64,
    pub prev_receipt_sha256: Option<String>,
    pub receipt_id: String,
    pub request_id: String,
    pub grant_id: String,
    pub tenant_id_hmac: String,
    pub model_id: String,
    pub weight_verification: WeightVerificationMode,
    pub model_manifest_sha256: String,
    pub assurance_tier: AssuranceTier,
    pub fips_mode: bool,
    pub reserved_tokens: u64,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub outcome: ReceiptOutcome,
    #[serde(default)]
    pub response_envelope_sha256: Option<String>,
    pub issued_at_unix: u64,
    pub signature_base64: String,
}

impl InferenceReceiptV1 {
    /// Extracts the unsigned payload for signature verification.
    #[must_use]
    pub fn payload(&self) -> InferenceReceiptPayloadV1 {
        InferenceReceiptPayloadV1 {
            schema_version: self.schema_version.clone(),
            seq: self.seq,
            prev_receipt_sha256: self.prev_receipt_sha256.clone(),
            receipt_id: self.receipt_id.clone(),
            request_id: self.request_id.clone(),
            grant_id: self.grant_id.clone(),
            tenant_id_hmac: self.tenant_id_hmac.clone(),
            model_id: self.model_id.clone(),
            weight_verification: self.weight_verification,
            model_manifest_sha256: self.model_manifest_sha256.clone(),
            assurance_tier: self.assurance_tier,
            fips_mode: self.fips_mode,
            reserved_tokens: self.reserved_tokens,
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            outcome: self.outcome,
            response_envelope_sha256: self.response_envelope_sha256.clone(),
            issued_at_unix: self.issued_at_unix,
        }
    }
}

/// Content-free, advisory OIPS placement/locality signal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OipsLocalitySignalV1 {
    pub schema_version: String,
    pub assurance_tier: AssuranceTier,
    pub backend: BackendKind,
    pub model_id: String,
    pub queue_depth: u64,
    pub max_concurrency: u64,
    pub prefix_block_digests: Vec<String>,
    pub observed_at_unix: u64,
}

/// End-to-end HPKE-encrypted inference request envelope (`application/vnd.ballast.hpke+json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HpkeRequestEnvelopeV1 {
    pub schema_version: String,
    pub request_id: String,
    pub expires_at_unix: u64,
    pub enc_base64: String,
    pub ciphertext_base64: String,
    pub response_enc_pubkey_base64: String,
}

impl HpkeRequestEnvelopeV1 {
    /// Validates structural bounds of the HPKE request envelope.
    ///
    /// # Errors
    /// Returns [`SchemaError`] if `schema_version`, `request_id`, or `expires_at_unix` is invalid.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.schema_version != HPKE_SCHEMA_VERSION {
            return Err(SchemaError::InvalidSchemaVersion {
                expected: HPKE_SCHEMA_VERSION,
                actual: self.schema_version.clone(),
            });
        }
        if !is_valid_tenant_id(&self.request_id) {
            return Err(SchemaError::InvalidField {
                field: "request_id",
                reason: "must be 1-128 ASCII [a-zA-Z0-9._-] characters",
            });
        }
        check_safe_int("expires_at_unix", self.expires_at_unix)?;
        if self.enc_base64.is_empty()
            || self.ciphertext_base64.is_empty()
            || self.response_enc_pubkey_base64.is_empty()
        {
            return Err(SchemaError::InvalidField {
                field: "enc_base64",
                reason: "HPKE fields must not be empty",
            });
        }
        Ok(())
    }
}

/// End-to-end HPKE-encrypted inference response envelope (`application/vnd.ballast.hpke+json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HpkeResponseEnvelopeV1 {
    pub schema_version: String,
    pub request_id: String,
    pub enc_base64: String,
    pub ciphertext_base64: String,
}

impl HpkeResponseEnvelopeV1 {
    /// Validates structural bounds of the HPKE response envelope.
    ///
    /// # Errors
    /// Returns [`SchemaError`] if `schema_version`, `request_id`, or payload fields are invalid.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.schema_version != HPKE_SCHEMA_VERSION {
            return Err(SchemaError::InvalidSchemaVersion {
                expected: HPKE_SCHEMA_VERSION,
                actual: self.schema_version.clone(),
            });
        }
        if !is_valid_tenant_id(&self.request_id) {
            return Err(SchemaError::InvalidField {
                field: "request_id",
                reason: "must be 1-128 ASCII [a-zA-Z0-9._-] characters",
            });
        }
        if self.enc_base64.is_empty() || self.ciphertext_base64.is_empty() {
            return Err(SchemaError::InvalidField {
                field: "enc_base64",
                reason: "HPKE fields must not be empty",
            });
        }
        Ok(())
    }
}

fn push_len_prefixed(out: &mut Vec<u8>, bytes: &[u8]) -> Result<(), SchemaError> {
    let len = u32::try_from(bytes.len()).map_err(|_| SchemaError::InvalidField {
        field: "aad_component",
        reason: "exceeds u32 length bound",
    })?;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(bytes);
    Ok(())
}

/// Returns the canonical wire label for an [`AssuranceTier`].
#[must_use]
pub const fn assurance_tier_str(tier: AssuranceTier) -> &'static str {
    match tier {
        AssuranceTier::SovereignLocal => "sovereign-local",
        AssuranceTier::ConfidentialCpu => "confidential-cpu",
        AssuranceTier::ConfidentialGpu => "confidential-gpu",
    }
}

/// Builds length-prefixed Request AAD binding `(request_id, grant_id, tier, expires_at_unix, response_enc_pubkey)`.
///
/// # Errors
/// Returns [`SchemaError`] if any field exceeds `u32` byte length.
pub fn build_hpke_request_aad(
    request_id: &str,
    grant_id: &str,
    tier: AssuranceTier,
    expires_at_unix: u64,
    response_enc_pubkey: &[u8; 32],
) -> Result<Vec<u8>, SchemaError> {
    let mut out = Vec::new();
    out.extend_from_slice(HPKE_REQUEST_AAD_DOMAIN);
    push_len_prefixed(&mut out, request_id.as_bytes())?;
    push_len_prefixed(&mut out, grant_id.as_bytes())?;
    push_len_prefixed(&mut out, assurance_tier_str(tier).as_bytes())?;
    out.extend_from_slice(&expires_at_unix.to_be_bytes());
    push_len_prefixed(&mut out, response_enc_pubkey)?;
    Ok(out)
}

/// Builds length-prefixed Response AAD binding `(request_id, grant_id, tier, request_enc)`.
///
/// # Errors
/// Returns [`SchemaError`] if any field exceeds `u32` byte length.
pub fn build_hpke_response_aad(
    request_id: &str,
    grant_id: &str,
    tier: AssuranceTier,
    request_enc: &[u8; 32],
) -> Result<Vec<u8>, SchemaError> {
    let mut out = Vec::new();
    out.extend_from_slice(HPKE_RESPONSE_AAD_DOMAIN);
    push_len_prefixed(&mut out, request_id.as_bytes())?;
    push_len_prefixed(&mut out, grant_id.as_bytes())?;
    push_len_prefixed(&mut out, assurance_tier_str(tier).as_bytes())?;
    push_len_prefixed(&mut out, request_enc)?;
    Ok(out)
}

/// Builds the canonical length-prefixed v2 transcript hashed with SHA-512 to form 64-byte hardware
/// quote `report_data`.
///
/// # Errors
/// Returns [`SchemaError`] if any component exceeds `u32` byte length.
pub fn build_report_data_v2_transcript(
    decoded_nonce: &[u8],
    tls_spki_sha256: &str,
    model_manifest_sha256: &str,
    receipt_verifying_key: &[u8; 32],
    hpke_public_key: Option<&[u8; 32]>,
) -> Result<Vec<u8>, SchemaError> {
    let mut out = Vec::new();
    out.extend_from_slice(REPORT_DATA_V2_DOMAIN);
    push_len_prefixed(&mut out, decoded_nonce)?;
    push_len_prefixed(&mut out, tls_spki_sha256.as_bytes())?;
    push_len_prefixed(&mut out, model_manifest_sha256.as_bytes())?;
    push_len_prefixed(&mut out, receipt_verifying_key)?;
    if let Some(hpke_pub) = hpke_public_key {
        out.push(1);
        push_len_prefixed(&mut out, hpke_pub)?;
    } else {
        out.push(0);
    }
    Ok(out)
}

/// Allowlisted `OpenAI` chat message roles in Phase 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatMessageRole {
    System,
    User,
    Assistant,
}

/// Strict text-only `OpenAI` chat message (rejects multimodal arrays and unknown fields).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessage {
    pub role: ChatMessageRole,
    pub content: String,
}

impl fmt::Debug for ChatMessage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatMessage")
            .field("role", &self.role)
            .field("content", &"[REDACTED]")
            .finish()
    }
}

/// Strict allowlisted `POST /v1/chat/completions` inbound request body.
///
/// Rejects unknown fields (`n`, `best_of`, `n_predict`, `slot_id`, `logprobs`, etc.) fail-closed.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatCompletionRequestV1 {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
    #[serde(default)]
    pub max_completion_tokens: Option<u64>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop: Option<Vec<String>>,
    #[serde(default)]
    pub cache_salt: Option<String>,
}

impl fmt::Debug for ChatCompletionRequestV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatCompletionRequestV1")
            .field("model", &self.model)
            .field("message_count", &self.messages.len())
            .field("max_tokens", &self.max_tokens)
            .field("max_completion_tokens", &self.max_completion_tokens)
            .field("stream", &self.stream)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex64(ch: char) -> String {
        ch.to_string().repeat(64)
    }

    #[test]
    fn duplicate_json_keys_are_rejected() {
        let raw = br#"{"model":"m","model":"m2","messages":[]}"#;
        let err = parse_json_no_duplicate_keys::<ChatCompletionRequestV1>(raw);
        assert_eq!(err, Err(SchemaError::DuplicateKey("model".to_string())));
    }

    #[test]
    fn chat_request_rejects_unknown_fields_and_redacts_debug() {
        let raw = br#"{"model":"m","messages":[{"role":"user","content":"secret prompt"}],"n":4}"#;
        let err = parse_json_no_duplicate_keys::<ChatCompletionRequestV1>(raw);
        assert!(matches!(err, Err(SchemaError::Json(_))));

        let valid = br#"{"model":"m","messages":[{"role":"user","content":"secret prompt"}]}"#;
        let parsed = parse_json_no_duplicate_keys::<ChatCompletionRequestV1>(valid);
        assert!(parsed.is_ok());
        if let Ok(req) = parsed {
            let dbg = format!("{req:?}");
            assert!(!dbg.contains("secret prompt"));
        }
    }

    #[test]
    fn grant_validation_rejects_safe_int_overflow_and_bad_window() {
        let mut grant = OagsInferenceGrantV1 {
            schema_version: GRANT_SCHEMA_VERSION.to_string(),
            grant_id: "grt_1".to_string(),
            tenant_id: "tenant-alpha".to_string(),
            issuer_id: "issuer-1".to_string(),
            audience: hex64('a'),
            allowed_models: vec!["llama-3".to_string()],
            min_assurance_tier: AssuranceTier::SovereignLocal,
            max_prompt_tokens: 4096,
            max_completion_tokens: 512,
            max_total_tokens_budget: 100_000,
            not_before_unix: 1000,
            expires_at_unix: 2000,
        };
        assert_eq!(grant.validate_fields(), Ok(()));

        grant.max_total_tokens_budget = MAX_SAFE_JSON_INT.saturating_add(1);
        assert_eq!(
            grant.validate_fields(),
            Err(SchemaError::IntegerOutOfRange {
                field: "max_total_tokens_budget"
            })
        );

        grant.max_total_tokens_budget = 100_000;
        grant.not_before_unix = 2000;
        assert!(matches!(
            grant.validate_fields(),
            Err(SchemaError::InvalidField {
                field: "not_before_unix",
                ..
            })
        ));
    }

    #[test]
    fn receipt_signing_bytes_are_deterministic_and_domain_separated(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let payload = InferenceReceiptPayloadV1 {
            schema_version: RECEIPT_SCHEMA_VERSION.to_string(),
            seq: 1,
            prev_receipt_sha256: None,
            receipt_id: "rcp_1".to_string(),
            request_id: "req_1".to_string(),
            grant_id: "grt_1".to_string(),
            tenant_id_hmac: hex64('b'),
            model_id: "llama-3".to_string(),
            weight_verification: WeightVerificationMode::PinnedLocalDir,
            model_manifest_sha256: hex64('c'),
            assurance_tier: AssuranceTier::SovereignLocal,
            fips_mode: false,
            reserved_tokens: 1024,
            prompt_tokens: Some(128),
            completion_tokens: Some(64),
            outcome: ReceiptOutcome::Succeeded,
            response_envelope_sha256: None,
            issued_at_unix: 1_765_200_000,
        };

        let b1 = payload.signing_bytes()?;
        let b2 = payload.signing_bytes()?;
        assert_eq!(b1, b2);
        assert!(b1.starts_with(RECEIPT_DOMAIN));
        Ok(())
    }

    #[test]
    fn hpke_envelopes_and_v2_transcript_are_deterministic_and_strict(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let req = HpkeRequestEnvelopeV1 {
            schema_version: HPKE_SCHEMA_VERSION.to_string(),
            request_id: "req_01".to_string(),
            expires_at_unix: 1_765_200_300,
            enc_base64: "AAAA".to_string(),
            ciphertext_base64: "BBBB".to_string(),
            response_enc_pubkey_base64: "CCCC".to_string(),
        };
        assert_eq!(req.validate(), Ok(()));

        let resp = HpkeResponseEnvelopeV1 {
            schema_version: HPKE_SCHEMA_VERSION.to_string(),
            request_id: "req_01".to_string(),
            enc_base64: "DDDD".to_string(),
            ciphertext_base64: "EEEE".to_string(),
        };
        assert_eq!(resp.validate(), Ok(()));

        let aad1 = build_hpke_request_aad(
            "req_01",
            "grt_1",
            AssuranceTier::ConfidentialCpu,
            1_765_200_300,
            &[0x11u8; 32],
        )?;
        let aad2 = build_hpke_request_aad(
            "req_01",
            "grt_1",
            AssuranceTier::ConfidentialCpu,
            1_765_200_300,
            &[0x22u8; 32],
        )?;
        assert_ne!(aad1, aad2);
        assert!(aad1.starts_with(HPKE_REQUEST_AAD_DOMAIN));

        let t_without = build_report_data_v2_transcript(
            &[0xaa; 16],
            &hex64('a'),
            &hex64('b'),
            &[0x33; 32],
            None,
        )?;
        let t_with = build_report_data_v2_transcript(
            &[0xaa; 16],
            &hex64('a'),
            &hex64('b'),
            &[0x33; 32],
            Some(&[0x44; 32]),
        )?;
        assert_ne!(t_without, t_with);
        assert!(t_with.starts_with(REPORT_DATA_V2_DOMAIN));
        Ok(())
    }
}
