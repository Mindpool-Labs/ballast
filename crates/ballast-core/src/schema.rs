// SPDX-License-Identifier: Apache-2.0

//! Versioned wire schemas, domain-separated signing helpers, and strict JSON parsing.

use crate::{
    is_valid_nonce_hex, is_valid_sha256_hex, is_valid_tenant_id, AssuranceTier, BackendKind,
};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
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
/// Schema version constant for [`HpkeStreamChunkV1`].
pub const HPKE_STREAM_SCHEMA_VERSION: &str = "ballast.hpke.stream.v1";
/// HTTP media type for HPKE-encrypted inference requests and responses.
pub const HPKE_MEDIA_TYPE: &str = "application/vnd.ballast.hpke+json";

/// Domain separator prefix for Ed25519 signing of [`AttestationBundleV1`].
pub const ATTESTATION_DOMAIN: &[u8] = b"ballast:attestation:v1\0";
/// Domain separator prefix for Ed25519 signing of [`OagsInferenceGrantV1`].
pub const GRANT_DOMAIN: &[u8] = b"ballast:oags:inference-grant:v1\0";
/// Domain separator prefix for Ed25519 signing of [`InferenceReceiptV1`].
pub const RECEIPT_DOMAIN: &[u8] = b"ballast:oags:inference-receipt:v1\0";
/// Domain separator prefix for HPKE request AAD (v1, `/v1/chat/completions`).
pub const HPKE_REQUEST_AAD_DOMAIN: &[u8] = b"ballast:hpke:req:v1\0";
/// Domain separator prefix for HPKE request AAD (v2, route-bound for `/v1/completions` and `/v1/embeddings`).
pub const HPKE_REQUEST_AAD_V2_DOMAIN: &[u8] = b"ballast:hpke:req:v2\0";
/// Domain separator prefix for HPKE response AAD.
pub const HPKE_RESPONSE_AAD_DOMAIN: &[u8] = b"ballast:hpke:resp:v1\0";
/// Domain separator prefix for HPKE streaming chunk AAD.
pub const HPKE_STREAM_CHUNK_AAD_DOMAIN: &[u8] = b"ballast:hpke:stream:chunk:v1\0";
/// Domain separator prefix for v2 hardware quote `report_data` transcript hashing.
pub const REPORT_DATA_V2_DOMAIN: &[u8] = b"ballast:report-data:v2\0";
/// Domain separator prefix for v3 dual CPU+GPU hardware quote `report_data` transcript hashing.
pub const REPORT_DATA_V3_DOMAIN: &[u8] = b"ballast:report-data:v3\0";
/// Domain separator prefix for deriving 32-byte GPU SPDM challenge nonces from v2 digest.
pub const GPU_NONCE_V1_DOMAIN: &[u8] = b"ballast:gpu-nonce:v1\0";
/// Domain separator prefix for binding verified GPU SPDM evidence and leaf cert DER into v3 `report_data`.
pub const GPU_BIND_V1_DOMAIN: &[u8] = b"ballast:gpu-bind:v1\0";
/// Domain separator prefix for binding multi-GPU SPDM evidence and leaf cert DERs into v3 `report_data`.
pub const GPU_BIND_MULTI_V1_DOMAIN: &[u8] = b"ballast:gpu-bind-multi:v1\0";
/// Maximum number of GPUs supported in a multi-GPU `confidential-gpu` bundle.
pub const MAX_GPU_DEVICES: u8 = 16;
/// Maximum number of statically bound `LoRA` adapters supported per Ballast instance.
pub const MAX_LORA_ADAPTERS: usize = 32;
/// Schema version constant for [`GpuAttestationEvidenceV1`].
pub const GPU_ATTESTATION_SCHEMA_VERSION: &str = "ballast.gpu-attestation.v1";
/// Schema version constant for [`GpuAttestRequestV1`].
pub const GPU_ATTEST_REQ_SCHEMA_VERSION: &str = "ballast.gpu-attest-req.v1";
/// Schema version constant for [`GpuAttestBatchResponseV1`].
pub const GPU_ATTEST_BATCH_SCHEMA_VERSION: &str = "ballast.gpu-attest-batch.v1";
/// Schema version constant for [`KmsChallengeResponseV1`].
pub const KMS_CHALLENGE_SCHEMA_VERSION: &str = "ballast.kms-challenge.v1";
/// Schema version constant for [`WeightKeyReleaseRequestV1`] and [`WeightKeyReleaseResponseV1`].
pub const KMS_DEK_RELEASE_SCHEMA_VERSION: &str = "ballast.kms-dek-release.v1";
/// Domain separator prefix for KMS HPKE info and AAD.
pub const KMS_DEK_AAD_DOMAIN: &[u8] = b"ballast:kms-dek:v1\0";

/// Supported Confidential Computing GPU architectures for Phase 3 (`confidential-gpu`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GpuArchitecture {
    /// NVIDIA Hopper H100 Confidential Computing.
    HopperH100,
    /// NVIDIA Blackwell B200 Confidential Computing.
    BlackwellB200,
}

/// DMTF SPDM 1.2 GPU hardware attestation evidence carried in `confidential-gpu` bundles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuAttestationEvidenceV1 {
    pub schema_version: String,
    pub device_count: u8,
    pub gpu_architecture: GpuArchitecture,
    pub spdm_request_base64: String,
    pub spdm_response_base64: String,
    pub cert_chain_pem: String,
}

impl GpuAttestationEvidenceV1 {
    /// Validates structural bounds of the SPDM GPU attestation evidence.
    ///
    /// # Errors
    /// Returns [`SchemaError`] on invalid schema version, unsupported device count, malformed
    /// base64/length bounds, or malformed PEM header.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.schema_version != GPU_ATTESTATION_SCHEMA_VERSION {
            return Err(SchemaError::InvalidSchemaVersion {
                expected: GPU_ATTESTATION_SCHEMA_VERSION,
                actual: self.schema_version.clone(),
            });
        }
        if !(1..=MAX_GPU_DEVICES).contains(&self.device_count) {
            return Err(SchemaError::InvalidField {
                field: "device_count",
                reason: "confidential-gpu requires device_count in 1..=16",
            });
        }
        let req_bytes =
            STANDARD
                .decode(&self.spdm_request_base64)
                .map_err(|_| SchemaError::InvalidField {
                    field: "spdm_request_base64",
                    reason: "must be valid standard base64",
                })?;
        if !(4..=256).contains(&req_bytes.len()) {
            return Err(SchemaError::InvalidField {
                field: "spdm_request_base64",
                reason: "decoded SPDM request must be 4-256 bytes",
            });
        }
        let resp_bytes =
            STANDARD
                .decode(&self.spdm_response_base64)
                .map_err(|_| SchemaError::InvalidField {
                    field: "spdm_response_base64",
                    reason: "must be valid standard base64",
                })?;
        if !(140..=49_152).contains(&resp_bytes.len()) {
            return Err(SchemaError::InvalidField {
                field: "spdm_response_base64",
                reason: "decoded SPDM response must be 140-49152 bytes",
            });
        }
        if self.cert_chain_pem.is_empty()
            || self.cert_chain_pem.len() > 32_768
            || !self.cert_chain_pem.contains("-----BEGIN CERTIFICATE-----")
        {
            return Err(SchemaError::InvalidField {
                field: "cert_chain_pem",
                reason: "must be 1-32768 bytes of PEM certificate chain",
            });
        }
        Ok(())
    }
}

/// Request sent over the `0o600` UDS to the local GPU attestation collector.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuAttestRequestV1 {
    pub schema_version: String,
    pub gpu_nonce_hex: String,
}

impl GpuAttestRequestV1 {
    /// Validates the UDS collector request fields.
    ///
    /// # Errors
    /// Returns [`SchemaError`] if schema version or nonce hex is invalid.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.schema_version != GPU_ATTEST_REQ_SCHEMA_VERSION {
            return Err(SchemaError::InvalidSchemaVersion {
                expected: GPU_ATTEST_REQ_SCHEMA_VERSION,
                actual: self.schema_version.clone(),
            });
        }
        if !is_valid_sha256_hex(&self.gpu_nonce_hex) {
            return Err(SchemaError::InvalidField {
                field: "gpu_nonce_hex",
                reason: "must be 64 lowercase hex characters",
            });
        }
        Ok(())
    }
}

/// Multi-GPU batch response from the `0o600` UDS GPU attestation collector.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuAttestBatchResponseV1 {
    pub schema_version: String,
    pub gpus: Vec<GpuAttestationEvidenceV1>,
}

impl GpuAttestBatchResponseV1 {
    /// Validates batch bounds, uniform architecture, and consistent `device_count`.
    ///
    /// # Errors
    /// Returns [`SchemaError`] on malformed batch structure.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.schema_version != GPU_ATTEST_BATCH_SCHEMA_VERSION {
            return Err(SchemaError::InvalidSchemaVersion {
                expected: GPU_ATTEST_BATCH_SCHEMA_VERSION,
                actual: self.schema_version.clone(),
            });
        }
        let count = u8::try_from(self.gpus.len()).map_err(|_| SchemaError::InvalidField {
            field: "gpus",
            reason: "gpu batch exceeds MAX_GPU_DEVICES (16)",
        })?;
        if !(1..=MAX_GPU_DEVICES).contains(&count) {
            return Err(SchemaError::InvalidField {
                field: "gpus",
                reason: "gpu batch must contain 1..=16 entries",
            });
        }
        let first = self.gpus.first().ok_or(SchemaError::InvalidField {
            field: "gpus",
            reason: "gpu batch must not be empty",
        })?;
        for gpu in &self.gpus {
            gpu.validate()?;
            if gpu.device_count != count {
                return Err(SchemaError::InvalidField {
                    field: "device_count",
                    reason: "every GPU entry must declare device_count matching batch length",
                });
            }
            if gpu.gpu_architecture != first.gpu_architecture {
                return Err(SchemaError::InvalidField {
                    field: "gpu_architecture",
                    reason: "all GPUs in a batch must share the same architecture",
                });
            }
        }
        Ok(())
    }
}

/// Challenge returned by `GET /v1/kms/challenge` for two-step attested DEK release.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KmsChallengeResponseV1 {
    pub schema_version: String,
    pub challenge_nonce_hex: String,
    pub key_id: String,
    pub expires_at_unix: u64,
}

impl KmsChallengeResponseV1 {
    /// Validates structural bounds of the KMS challenge response.
    ///
    /// # Errors
    /// Returns [`SchemaError`] on invalid schema version, nonce, key ID, or timestamp.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.schema_version != KMS_CHALLENGE_SCHEMA_VERSION {
            return Err(SchemaError::InvalidSchemaVersion {
                expected: KMS_CHALLENGE_SCHEMA_VERSION,
                actual: self.schema_version.clone(),
            });
        }
        if !is_valid_nonce_hex(&self.challenge_nonce_hex) {
            return Err(SchemaError::InvalidField {
                field: "challenge_nonce_hex",
                reason: "must be 32-128 lowercase hex characters (even length)",
            });
        }
        if !is_valid_tenant_id(&self.key_id) {
            return Err(SchemaError::InvalidField {
                field: "key_id",
                reason: "must be 1-128 ASCII [a-zA-Z0-9._-]",
            });
        }
        check_safe_int("expires_at_unix", self.expires_at_unix)?;
        Ok(())
    }
}

/// Request sent to `POST /v1/kms/release` carrying a `KmsBootstrapPinned` attestation bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightKeyReleaseRequestV1 {
    pub schema_version: String,
    pub key_id: String,
    pub expected_weight_sha256: String,
    pub attestation_bundle: AttestationBundleV1,
}

impl WeightKeyReleaseRequestV1 {
    /// Validates structural invariants of the KMS key release request.
    ///
    /// # Errors
    /// Returns [`SchemaError`] on malformed fields or non-bootstrap attestation bundle.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.schema_version != KMS_DEK_RELEASE_SCHEMA_VERSION {
            return Err(SchemaError::InvalidSchemaVersion {
                expected: KMS_DEK_RELEASE_SCHEMA_VERSION,
                actual: self.schema_version.clone(),
            });
        }
        if !is_valid_tenant_id(&self.key_id) {
            return Err(SchemaError::InvalidField {
                field: "key_id",
                reason: "must be 1-128 ASCII [a-zA-Z0-9._-]",
            });
        }
        if !is_valid_sha256_hex(&self.expected_weight_sha256) {
            return Err(SchemaError::InvalidField {
                field: "expected_weight_sha256",
                reason: "must be 64 lowercase hex characters",
            });
        }
        if self.attestation_bundle.weight_verification != WeightVerificationMode::KmsBootstrapPinned
        {
            return Err(SchemaError::InvalidField {
                field: "attestation_bundle",
                reason: "KMS release requires WeightVerificationMode::KmsBootstrapPinned",
            });
        }
        if self.attestation_bundle.model_manifest_sha256 != self.expected_weight_sha256 {
            return Err(SchemaError::InvalidField {
                field: "expected_weight_sha256",
                reason: "must match attestation_bundle.model_manifest_sha256",
            });
        }
        self.attestation_bundle.payload().validate()?;
        Ok(())
    }
}

/// HPKE-sealed 32-byte DEK returned by `POST /v1/kms/release`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightKeyReleaseResponseV1 {
    pub schema_version: String,
    pub key_id: String,
    pub enc_base64: String,
    pub ciphertext_base64: String,
}

impl WeightKeyReleaseResponseV1 {
    /// Validates structural bounds of the HPKE-sealed DEK response.
    ///
    /// # Errors
    /// Returns [`SchemaError`] on malformed fields.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.schema_version != KMS_DEK_RELEASE_SCHEMA_VERSION {
            return Err(SchemaError::InvalidSchemaVersion {
                expected: KMS_DEK_RELEASE_SCHEMA_VERSION,
                actual: self.schema_version.clone(),
            });
        }
        if !is_valid_tenant_id(&self.key_id) {
            return Err(SchemaError::InvalidField {
                field: "key_id",
                reason: "must be 1-128 ASCII [a-zA-Z0-9._-]",
            });
        }
        let enc = STANDARD
            .decode(&self.enc_base64)
            .map_err(|_| SchemaError::InvalidField {
                field: "enc_base64",
                reason: "must be valid standard base64",
            })?;
        if enc.len() != 32 {
            return Err(SchemaError::InvalidField {
                field: "enc_base64",
                reason: "must decode to 32 bytes",
            });
        }
        let ct =
            STANDARD
                .decode(&self.ciphertext_base64)
                .map_err(|_| SchemaError::InvalidField {
                    field: "ciphertext_base64",
                    reason: "must be valid standard base64",
                })?;
        if ct.len() != 48 {
            return Err(SchemaError::InvalidField {
                field: "ciphertext_base64",
                reason: "sealed 32-byte DEK ciphertext must decode to 48 bytes (32B + 16B tag)",
            });
        }
        Ok(())
    }
}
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
    /// Pre-unseal KMS key-release bootstrap bundle carrying only an expected pinned digest.
    /// Rejected fail-closed by `validate_startup` and serving attestation verifiers.
    KmsBootstrapPinned,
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

/// # Errors
/// Rejects integers outside the supported JSON range.
pub fn check_safe_int(field: &'static str, value: u64) -> Result<(), SchemaError> {
    if value > MAX_SAFE_JSON_INT {
        return Err(SchemaError::IntegerOutOfRange { field });
    }
    Ok(())
}

/// Startup-measured `LoRA` adapter binding carried in [`AttestationBundleV1`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasuredAdapterV1 {
    pub adapter_id: String,
    pub manifest_sha256: String,
}

impl MeasuredAdapterV1 {
    /// Validates the opaque `adapter_id` and 64-char lowercase hex `manifest_sha256`.
    ///
    /// # Errors
    /// Returns [`SchemaError`] when `adapter_id` or `manifest_sha256` violates bounds.
    pub fn validate(&self) -> Result<(), SchemaError> {
        validate_adapter_id(&self.adapter_id)?;
        if !is_valid_sha256_hex(&self.manifest_sha256) {
            return Err(SchemaError::InvalidField {
                field: "manifest_sha256",
                reason: "must be 64 lowercase hex characters",
            });
        }
        Ok(())
    }
}

/// Validates an opaque `LoRA` `adapter_id`: `1..=128` ASCII `[a-zA-Z0-9._-]`, without `..`.
///
/// # Errors
/// Returns [`SchemaError::InvalidField`] if `adapter_id` is empty, oversized, contains `..`,
/// or contains characters outside `[a-zA-Z0-9._-]`.
pub fn validate_adapter_id(adapter_id: &str) -> Result<(), SchemaError> {
    if !is_valid_tenant_id(adapter_id) || adapter_id.contains("..") {
        return Err(SchemaError::InvalidField {
            field: "adapter_id",
            reason: "must be 1-128 ASCII [a-zA-Z0-9._-] without '..'",
        });
    }
    Ok(())
}

/// Validates `lora_adapters`: `<= 32` entries, valid fields, `adapter_id != model_id`,
/// and strictly ascending order by `adapter_id` (no duplicates).
///
/// # Errors
/// Returns [`SchemaError::InvalidField`] on any bound, ordering, collision, or format violation.
pub fn validate_measured_adapters(
    model_id: &str,
    adapters: &[MeasuredAdapterV1],
) -> Result<(), SchemaError> {
    if adapters.len() > MAX_LORA_ADAPTERS {
        return Err(SchemaError::InvalidField {
            field: "lora_adapters",
            reason: "must contain at most 32 entries",
        });
    }
    let mut prev_id: Option<&str> = None;
    for adapter in adapters {
        adapter.validate()?;
        if adapter.adapter_id == model_id {
            return Err(SchemaError::InvalidField {
                field: "lora_adapters",
                reason: "adapter_id must not equal base model_id",
            });
        }
        if let Some(prev) = prev_id {
            if adapter.adapter_id.as_str() <= prev {
                return Err(SchemaError::InvalidField {
                    field: "lora_adapters",
                    reason: "must be strictly ascending by adapter_id without duplicates",
                });
            }
        }
        prev_id = Some(adapter.adapter_id.as_str());
    }
    Ok(())
}

/// Verifies that a confidential-tier adapter weights directory resides on Linux `ramfs`
/// without following symlinks.
///
/// # Errors
/// Returns a static diagnostic string on non-Linux hosts or when the directory is not `ramfs`.
#[cfg(target_os = "linux")]
pub fn verify_confidential_ramfs_dir(path: &std::path::Path) -> Result<(), &'static str> {
    use rustix::fs::{fstatfs, open, Mode, OFlags};
    const RAMFS_MAGIC: i128 = 0x8584_58f6;
    let fd = open(
        path,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|_| "confidential adapter directory could not be opened safely")?;
    let stat = fstatfs(&fd).map_err(|_| "confidential adapter directory fstatfs failed")?;
    if i128::from(stat.f_type) == RAMFS_MAGIC {
        Ok(())
    } else {
        Err("confidential adapter weights directory must reside on ramfs")
    }
}

/// Verifies that a confidential-tier adapter weights directory resides on Linux `ramfs`.
///
/// # Errors
/// Always returns an error on non-Linux platforms.
#[cfg(not(target_os = "linux"))]
pub fn verify_confidential_ramfs_dir(_path: &std::path::Path) -> Result<(), &'static str> {
    Err("confidential adapter ramfs verification requires Linux")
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mldsa87_verifying_key_base64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mlkem1024_public_key_base64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pq_hpke_public_key_base64: Option<String>,
    pub hpke_public_key_base64: Option<String>,
    pub receipt_verifying_key_base64: String,
    pub nonce: String,
    pub issued_at_unix: u64,
    pub tee_quote_base64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_attestation: Option<GpuAttestationEvidenceV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub additional_gpu_attestations: Option<Vec<GpuAttestationEvidenceV1>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lora_adapters: Vec<MeasuredAdapterV1>,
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
        for (key, len) in [
            (&self.mldsa87_verifying_key_base64, 2592),
            (&self.mlkem1024_public_key_base64, 1568),
        ] {
            if key
                .as_ref()
                .is_some_and(|s| !STANDARD.decode(s).is_ok_and(|b| b.len() == len))
                || (self.mlkem1024_public_key_base64.is_some()
                    && self.mldsa87_verifying_key_base64.is_none())
            {
                return Err(SchemaError::InvalidField {
                    field: "pq_key",
                    reason: "invalid hybrid key",
                });
            }
        }
        if self.pq_hpke_public_key_base64.as_ref().is_some_and(|s| {
            s.len() != 1624
                || !STANDARD
                    .decode(s)
                    .is_ok_and(|b| b.len() == 1216 && STANDARD.encode(b) == *s)
        }) {
            return Err(SchemaError::InvalidField {
                field: "pq_hpke_public_key_base64",
                reason: "expected canonical X-Wing public key",
            });
        }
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
        validate_measured_adapters(&self.model_id, &self.lora_adapters)?;
        match self.assurance_tier {
            AssuranceTier::ConfidentialGpu => self.validate_confidential_gpu_fields()?,
            AssuranceTier::SovereignLocal | AssuranceTier::ConfidentialCpu => {
                if self.gpu_attestation.is_some() {
                    return Err(SchemaError::InvalidField {
                        field: "gpu_attestation",
                        reason: "gpu_attestation is only permitted for confidential-gpu tier",
                    });
                }
                if self.additional_gpu_attestations.is_some() {
                    return Err(SchemaError::InvalidField {
                        field: "additional_gpu_attestations",
                        reason:
                            "additional_gpu_attestations is only permitted for confidential-gpu tier",
                    });
                }
            }
        }
        Ok(())
    }

    fn validate_confidential_gpu_fields(&self) -> Result<(), SchemaError> {
        if !self.fips_mode {
            return Err(SchemaError::InvalidField {
                field: "fips_mode",
                reason: "confidential-gpu requires fips_mode == true",
            });
        }
        if self.weight_verification == WeightVerificationMode::MeasuredLocalDir {
            return Err(SchemaError::InvalidField {
                field: "weight_verification",
                reason: "confidential-gpu requires pinned or RAM-only unsealed weights",
            });
        }
        if self.hpke_public_key_base64.is_none()
            && self.pq_hpke_public_key_base64.is_none()
            && self.mlkem1024_public_key_base64.is_none()
        {
            return Err(SchemaError::InvalidField {
                field: "hpke_public_key_base64",
                reason: "confidential-gpu requires an attested HPKE public key",
            });
        }
        if self.tee_quote_base64.is_none() {
            return Err(SchemaError::InvalidField {
                field: "tee_quote_base64",
                reason: "confidential-gpu requires a CPU TEE quote",
            });
        }
        let gpu = self
            .gpu_attestation
            .as_ref()
            .ok_or(SchemaError::InvalidField {
                field: "gpu_attestation",
                reason: "confidential-gpu requires gpu_attestation evidence",
            })?;
        gpu.validate()?;
        let valid_label = match gpu.gpu_architecture {
            GpuArchitecture::HopperH100 => {
                matches!(self.hardware_tee.as_str(), "sev-snp-h100" | "tdx-h100")
            }
            GpuArchitecture::BlackwellB200 => {
                matches!(self.hardware_tee.as_str(), "sev-snp-b200" | "tdx-b200")
            }
        };
        if !valid_label {
            return Err(SchemaError::InvalidField {
                field: "hardware_tee",
                reason: "hardware_tee label does not match gpu_architecture",
            });
        }
        if gpu.device_count == 1 {
            if self.additional_gpu_attestations.is_some() {
                return Err(SchemaError::InvalidField {
                    field: "additional_gpu_attestations",
                    reason: "additional_gpu_attestations must be absent when device_count == 1",
                });
            }
            return Ok(());
        }
        let expected_extra = usize::from(gpu.device_count.saturating_sub(1));
        let rest = self
            .additional_gpu_attestations
            .as_ref()
            .ok_or(SchemaError::InvalidField {
                field: "additional_gpu_attestations",
                reason: "additional_gpu_attestations required when device_count > 1",
            })?;
        if rest.len() != expected_extra {
            return Err(SchemaError::InvalidField {
                field: "additional_gpu_attestations",
                reason: "additional_gpu_attestations length must equal device_count - 1",
            });
        }
        for extra in rest {
            extra.validate()?;
            if extra.device_count != gpu.device_count {
                return Err(SchemaError::InvalidField {
                    field: "additional_gpu_attestations",
                    reason: "every GPU entry must declare matching device_count",
                });
            }
            if extra.gpu_architecture != gpu.gpu_architecture {
                return Err(SchemaError::InvalidField {
                    field: "additional_gpu_attestations",
                    reason: "every GPU entry must share the same gpu_architecture",
                });
            }
        }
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
            mldsa87_verifying_key_base64: self.mldsa87_verifying_key_base64,
            mlkem1024_public_key_base64: self.mlkem1024_public_key_base64,
            pq_hpke_public_key_base64: self.pq_hpke_public_key_base64,
            hpke_public_key_base64: self.hpke_public_key_base64,
            receipt_verifying_key_base64: self.receipt_verifying_key_base64,
            nonce: self.nonce,
            issued_at_unix: self.issued_at_unix,
            tee_quote_base64: self.tee_quote_base64,
            signature_base64,
            mldsa87_signature_base64: None,
            gpu_attestation: self.gpu_attestation,
            additional_gpu_attestations: self.additional_gpu_attestations,
            lora_adapters: self.lora_adapters,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mldsa87_verifying_key_base64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mlkem1024_public_key_base64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pq_hpke_public_key_base64: Option<String>,
    pub hpke_public_key_base64: Option<String>,
    pub receipt_verifying_key_base64: String,
    pub nonce: String,
    pub issued_at_unix: u64,
    pub tee_quote_base64: Option<String>,
    pub signature_base64: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mldsa87_signature_base64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_attestation: Option<GpuAttestationEvidenceV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub additional_gpu_attestations: Option<Vec<GpuAttestationEvidenceV1>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lora_adapters: Vec<MeasuredAdapterV1>,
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
            mldsa87_verifying_key_base64: self.mldsa87_verifying_key_base64.clone(),
            mlkem1024_public_key_base64: self.mlkem1024_public_key_base64.clone(),
            pq_hpke_public_key_base64: self.pq_hpke_public_key_base64.clone(),
            hpke_public_key_base64: self.hpke_public_key_base64.clone(),
            receipt_verifying_key_base64: self.receipt_verifying_key_base64.clone(),
            nonce: self.nonce.clone(),
            issued_at_unix: self.issued_at_unix,
            tee_quote_base64: self.tee_quote_base64.clone(),
            gpu_attestation: self.gpu_attestation.clone(),
            additional_gpu_attestations: self.additional_gpu_attestations.clone(),
            lora_adapters: self.lora_adapters.clone(),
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_manifest_sha256: Option<String>,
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
        if let Some(ref digest) = self.adapter_manifest_sha256 {
            if !is_valid_sha256_hex(digest) {
                return Err(SchemaError::InvalidField {
                    field: "adapter_manifest_sha256",
                    reason: "must be 64 lowercase hex characters when present",
                });
            }
        }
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
            mldsa87_signature_base64: None,
            adapter_manifest_sha256: self.adapter_manifest_sha256,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mldsa87_signature_base64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_manifest_sha256: Option<String>,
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
            adapter_manifest_sha256: self.adapter_manifest_sha256.clone(),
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

/// End-to-end HPKE-encrypted streaming SSE chunk (`event: hpke_chunk`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HpkeStreamChunkV1 {
    pub schema_version: String,
    pub seq: u64,
    pub fin: bool,
    pub ciphertext_base64: String,
}

impl HpkeStreamChunkV1 {
    /// Validates structural bounds of one encrypted HPKE stream chunk.
    ///
    /// # Errors
    /// Returns [`SchemaError`] if `schema_version`, `seq`, or `ciphertext_base64` is invalid.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.schema_version != HPKE_STREAM_SCHEMA_VERSION {
            return Err(SchemaError::InvalidSchemaVersion {
                expected: HPKE_STREAM_SCHEMA_VERSION,
                actual: self.schema_version.clone(),
            });
        }
        check_safe_int("seq", self.seq)?;
        if self.ciphertext_base64.is_empty() {
            return Err(SchemaError::InvalidField {
                field: "ciphertext_base64",
                reason: "HPKE stream chunk ciphertext must not be empty",
            });
        }
        Ok(())
    }
}

/// Builds length-prefixed Request AAD v2 binding `(endpoint_path, request_id, grant_id, tier, expires_at_unix, response_enc_pubkey)`.
///
/// Used on `/v1/completions` and `/v1/embeddings` to bind the HPKE request envelope to its exact route.
///
/// # Errors
/// Returns [`SchemaError`] if `endpoint_path` is empty or any field exceeds `u32` byte length.
pub fn build_hpke_request_aad_v2(
    endpoint_path: &str,
    request_id: &str,
    grant_id: &str,
    tier: AssuranceTier,
    expires_at_unix: u64,
    response_enc_pubkey: &[u8; 32],
) -> Result<Vec<u8>, SchemaError> {
    if endpoint_path.is_empty() {
        return Err(SchemaError::InvalidField {
            field: "endpoint_path",
            reason: "must not be empty",
        });
    }
    let mut out = Vec::new();
    out.extend_from_slice(HPKE_REQUEST_AAD_V2_DOMAIN);
    push_len_prefixed(&mut out, endpoint_path.as_bytes())?;
    push_len_prefixed(&mut out, request_id.as_bytes())?;
    push_len_prefixed(&mut out, grant_id.as_bytes())?;
    push_len_prefixed(&mut out, assurance_tier_str(tier).as_bytes())?;
    out.extend_from_slice(&expires_at_unix.to_be_bytes());
    push_len_prefixed(&mut out, response_enc_pubkey)?;
    Ok(out)
}

/// Builds the length-prefixed AAD prefix for HPKE streaming chunks.
///
/// `StreamSenderContext::seal_chunk` and `StreamRecipientContext::open_chunk` append
/// `seq.to_be_bytes() || u8::from(fin)` internally so callers cannot drift sequence or `fin` state.
///
/// # Errors
/// Returns [`SchemaError`] if any field exceeds `u32` byte length.
pub fn build_hpke_stream_aad_prefix(
    request_id: &str,
    grant_id: &str,
    tier: AssuranceTier,
    request_enc: &[u8; 32],
) -> Result<Vec<u8>, SchemaError> {
    let mut out = Vec::new();
    out.extend_from_slice(HPKE_STREAM_CHUNK_AAD_DOMAIN);
    push_len_prefixed(&mut out, request_id.as_bytes())?;
    push_len_prefixed(&mut out, grant_id.as_bytes())?;
    push_len_prefixed(&mut out, assurance_tier_str(tier).as_bytes())?;
    push_len_prefixed(&mut out, request_enc)?;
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

/// Builds the 85-byte domain-separated input hashed with SHA-256 to derive the 32-byte GPU SPDM
/// challenge nonce from `v2_digest = SHA-512(v2_transcript)`.
#[must_use]
pub fn build_gpu_nonce_input(v2_digest: &[u8; 64]) -> [u8; 85] {
    let mut out = [0u8; 85];
    out[..21].copy_from_slice(GPU_NONCE_V1_DOMAIN);
    out[21..].copy_from_slice(v2_digest);
    out
}

/// Builds the canonical length-prefixed input hashed with SHA-256 to form `gpu_binding_sha256`,
/// committing the CPU quote to the exact SPDM `L1 || L2` transcript and GPU leaf certificate DER.
///
/// # Errors
/// Returns [`SchemaError`] if either slice exceeds `u32` byte length.
pub fn build_gpu_binding_input(
    spdm_l1_l2: &[u8],
    leaf_cert_der: &[u8],
) -> Result<Vec<u8>, SchemaError> {
    let mut out = Vec::with_capacity(
        GPU_BIND_V1_DOMAIN
            .len()
            .saturating_add(8)
            .saturating_add(spdm_l1_l2.len())
            .saturating_add(leaf_cert_der.len()),
    );
    out.extend_from_slice(GPU_BIND_V1_DOMAIN);
    push_len_prefixed(&mut out, spdm_l1_l2)?;
    push_len_prefixed(&mut out, leaf_cert_der)?;
    Ok(out)
}

/// Builds the canonical length-prefixed multi-GPU binding input hashed with SHA-256 to form
/// `gpu_binding_sha256` for `device_count` in `2..=16`.
///
/// Callers MUST sort `entries` canonically by `leaf_cert_der` ascending before calling.
///
/// # Errors
/// Returns [`SchemaError`] if `entries.len()` is outside `2..=16` or any slice exceeds `u32`.
pub fn build_gpu_binding_multi_input(entries: &[(&[u8], &[u8])]) -> Result<Vec<u8>, SchemaError> {
    if !(2..=usize::from(MAX_GPU_DEVICES)).contains(&entries.len()) {
        return Err(SchemaError::InvalidField {
            field: "additional_gpu_attestations",
            reason: "multi-GPU binding requires 2..=16 GPU entries",
        });
    }
    let count = u32::try_from(entries.len()).map_err(|_| SchemaError::InvalidField {
        field: "additional_gpu_attestations",
        reason: "entry count exceeds u32",
    })?;
    let mut out = Vec::new();
    out.extend_from_slice(GPU_BIND_MULTI_V1_DOMAIN);
    out.extend_from_slice(&count.to_be_bytes());
    for (spdm_l1_l2, leaf_cert_der) in entries {
        push_len_prefixed(&mut out, spdm_l1_l2)?;
        push_len_prefixed(&mut out, leaf_cert_der)?;
    }
    Ok(out)
}

/// Builds the HPKE `info` string for KMS DEK release: `b"ballast:kms-dek:v1\0" || key_id`.
#[must_use]
pub fn build_kms_dek_info(key_id: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(KMS_DEK_AAD_DOMAIN.len().saturating_add(key_id.len()));
    out.extend_from_slice(KMS_DEK_AAD_DOMAIN);
    out.extend_from_slice(key_id.as_bytes());
    out
}

/// Builds the canonical length-prefixed AAD for KMS DEK release HPKE sealing.
///
/// # Errors
/// Returns [`SchemaError`] if any component exceeds `u32` byte length.
pub fn build_kms_dek_aad(
    key_id: &str,
    expected_weight_sha256: &str,
    challenge_nonce_hex: &str,
    kms_hpke_pub_32: &[u8; 32],
    bundle_payload_sha512: &[u8; 64],
) -> Result<Vec<u8>, SchemaError> {
    let mut out = Vec::new();
    out.extend_from_slice(KMS_DEK_AAD_DOMAIN);
    push_len_prefixed(&mut out, key_id.as_bytes())?;
    push_len_prefixed(&mut out, expected_weight_sha256.as_bytes())?;
    push_len_prefixed(&mut out, challenge_nonce_hex.as_bytes())?;
    push_len_prefixed(&mut out, kms_hpke_pub_32)?;
    push_len_prefixed(&mut out, bundle_payload_sha512)?;
    Ok(out)
}

/// Adapter-only release binding. The base model AAD remains unchanged.
///
/// # Errors
/// Rejects invalid policy and manifest identifiers.
pub fn build_kms_lora_dek_aad(
    nonce: &str,
    payload: &[u8; 64],
    policy: &str,
    adapter: &str,
    archive: &str,
    weights: &str,
) -> Result<Vec<u8>, SchemaError> {
    validate_adapter_id(adapter)?;
    if ![policy, archive, weights]
        .into_iter()
        .all(is_valid_sha256_hex)
    {
        return Err(SchemaError::InvalidField {
            field: "lora",
            reason: "invalid digest",
        });
    }
    let mut out = b"ballast:kms:lora:dek:aad:v1\0".to_vec();
    for field in [
        nonce.as_bytes(),
        payload.as_slice(),
        policy.as_bytes(),
        adapter.as_bytes(),
        archive.as_bytes(),
        weights.as_bytes(),
    ] {
        push_len_prefixed(&mut out, field)?;
    }
    Ok(out)
}

/// Builds the canonical length-prefixed v3 transcript hashed with SHA-512 to form 64-byte CPU
/// hardware quote `report_data` for `confidential-gpu` (binding CPU quote over GPU evidence).
///
/// # Errors
/// Returns [`SchemaError`] if `v2_transcript` exceeds `u32` byte length.
pub fn build_report_data_v3_transcript(
    v2_transcript: &[u8],
    gpu_binding_sha256: &[u8; 32],
) -> Result<Vec<u8>, SchemaError> {
    let mut out = Vec::with_capacity(
        REPORT_DATA_V3_DOMAIN
            .len()
            .saturating_add(8)
            .saturating_add(v2_transcript.len())
            .saturating_add(32),
    );
    out.extend_from_slice(REPORT_DATA_V3_DOMAIN);
    push_len_prefixed(&mut out, v2_transcript)?;
    push_len_prefixed(&mut out, gpu_binding_sha256)?;
    Ok(out)
}

/// Allowlisted `OpenAI` chat message roles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatMessageRole {
    System,
    User,
    Assistant,
    Tool,
}

/// Allowlisted tool type (`"function"` only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolTypeV1 {
    Function,
}

/// Function call payload inside an assistant `tool_calls` entry.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatToolCallFunctionV1 {
    pub name: String,
    pub arguments: String,
}

impl Drop for ChatToolCallFunctionV1 {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.name.zeroize();
        self.arguments.zeroize();
    }
}

impl fmt::Debug for ChatToolCallFunctionV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatToolCallFunctionV1")
            .field("name", &"[REDACTED]")
            .field("arguments", &"[REDACTED]")
            .finish()
    }
}

/// One tool call emitted by an assistant message in conversation history.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatToolCallV1 {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: ToolTypeV1,
    pub function: ChatToolCallFunctionV1,
}

impl fmt::Debug for ChatToolCallV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatToolCallV1")
            .field("id", &"[REDACTED]")
            .field("kind", &self.kind)
            .field("function", &self.function)
            .finish()
    }
}

/// Function specification inside an inbound `tools` array entry.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolFunctionSpecV1 {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

impl Drop for ToolFunctionSpecV1 {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.name.zeroize();
        if let Some(desc) = self.description.as_mut() {
            desc.zeroize();
        }
    }
}

impl fmt::Debug for ToolFunctionSpecV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolFunctionSpecV1")
            .field("name", &"[REDACTED]")
            .field("strict", &self.strict)
            .field("parameters", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

/// One allowlisted tool definition in `ChatCompletionRequestV1::tools`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolDefinitionV1 {
    #[serde(rename = "type")]
    pub kind: ToolTypeV1,
    pub function: ToolFunctionSpecV1,
}

impl fmt::Debug for ToolDefinitionV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolDefinitionV1")
            .field("kind", &self.kind)
            .field("function", &self.function)
            .finish()
    }
}

/// String mode variants for `tool_choice`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoiceModeV1 {
    None,
    Auto,
    Required,
}

/// Named function selector inside `tool_choice`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolChoiceFunctionNameV1 {
    pub name: String,
}

impl fmt::Debug for ToolChoiceFunctionNameV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolChoiceFunctionNameV1")
            .field("name", &"[REDACTED]")
            .finish()
    }
}

/// Object form of `tool_choice` forcing one named function.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolChoiceNamedV1 {
    #[serde(rename = "type")]
    pub kind: ToolTypeV1,
    pub function: ToolChoiceFunctionNameV1,
}

impl fmt::Debug for ToolChoiceNamedV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolChoiceNamedV1")
            .field("kind", &self.kind)
            .field("function", &self.function)
            .finish()
    }
}

/// Allowlisted `tool_choice` parameter (`"none" | "auto" | "required"` or named function).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolChoiceV1 {
    Mode(ToolChoiceModeV1),
    Named(ToolChoiceNamedV1),
}

/// Strict chat message with text, inline images, or tool calls.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessage {
    pub role: ChatMessageRole,
    #[serde(default)]
    pub content: Option<ChatContentV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatToolCallV1>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Drop for ChatMessage {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        if let Some(content) = self.content.as_mut() {
            content.zeroize();
        }
        if let Some(id) = self.tool_call_id.as_mut() {
            id.zeroize();
        }
        if let Some(name) = self.name.as_mut() {
            name.zeroize();
        }
    }
}

impl fmt::Debug for ChatMessage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatMessage")
            .field("role", &self.role)
            .field("content", &"[REDACTED]")
            .field("has_tool_call_id", &self.tool_call_id.is_some())
            .field(
                "tool_call_count",
                &self.tool_calls.as_ref().map_or(0, Vec::len),
            )
            .finish_non_exhaustive()
    }
}

/// Allowlisted `stream_options` object for streaming completion requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamOptionsV1 {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

/// Allowlisted `json_schema` specification inside `response_format`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JsonSchemaSpecV1 {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub schema: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

impl fmt::Debug for JsonSchemaSpecV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JsonSchemaSpecV1")
            .field("name", &"[REDACTED]")
            .field("strict", &self.strict)
            .field("schema", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

/// Allowlisted `response_format` modes for `POST /v1/chat/completions`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ResponseFormatV1 {
    Text {},
    JsonObject {},
    JsonSchema { json_schema: JsonSchemaSpecV1 },
}

impl fmt::Debug for ResponseFormatV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text {} => f.write_str("ResponseFormatV1::Text"),
            Self::JsonObject {} => f.write_str("ResponseFormatV1::JsonObject"),
            Self::JsonSchema { json_schema } => f
                .debug_struct("ResponseFormatV1::JsonSchema")
                .field("json_schema", json_schema)
                .finish(),
        }
    }
}

/// Strict allowlisted `POST /v1/chat/completions` inbound request body.
///
/// Rejects unknown fields (`n`, `best_of`, `n_predict`, `slot_id`, `logprobs`, etc.) fail-closed.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatCompletionRequestV1 {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<Effort>,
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
    pub seed: Option<i64>,
    #[serde(default)]
    pub response_format: Option<ResponseFormatV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinitionV1>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoiceV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptionsV1>,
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

/// Input payload for `POST /v1/embeddings` (single UTF-8 string or bounded batch).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Batch(Vec<String>),
}

impl EmbeddingInput {
    /// Returns the number of input strings in this embedding request.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Batch(items) => items.len(),
        }
    }

    /// Returns `true` if a batch input contains zero items.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the total UTF-8 byte length across all input strings.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        match self {
            Self::Single(s) => s.len(),
            Self::Batch(items) => items
                .iter()
                .fold(0usize, |acc, s| acc.saturating_add(s.len())),
        }
    }
}

impl fmt::Debug for EmbeddingInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EmbeddingInput")
            .field("count", &self.len())
            .field("content", &"[REDACTED]")
            .finish()
    }
}

/// Strict allowlisted `POST /v1/embeddings` inbound request body.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingRequestV1 {
    pub model: String,
    pub input: EmbeddingInput,
    #[serde(default)]
    pub encoding_format: Option<String>,
    #[serde(default)]
    pub dimensions: Option<u32>,
}

impl fmt::Debug for EmbeddingRequestV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EmbeddingRequestV1")
            .field("model", &self.model)
            .field("input", &self.input)
            .field("encoding_format", &self.encoding_format)
            .field("dimensions", &self.dimensions)
            .finish()
    }
}

/// Prompt payload for `POST /v1/completions` (single UTF-8 string or bounded batch).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CompletionPrompt {
    Single(String),
    Batch(Vec<String>),
}

impl CompletionPrompt {
    /// Returns the number of prompts in this completion request.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Batch(items) => items.len(),
        }
    }

    /// Returns `true` if a batch prompt contains zero items.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the total UTF-8 byte length across all prompt strings.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        match self {
            Self::Single(s) => s.len(),
            Self::Batch(items) => items
                .iter()
                .fold(0usize, |acc, s| acc.saturating_add(s.len())),
        }
    }
}

impl fmt::Debug for CompletionPrompt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompletionPrompt")
            .field("count", &self.len())
            .field("content", &"[REDACTED]")
            .finish()
    }
}

/// Stop sequence option for `POST /v1/completions` (single string or bounded array).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StopSequence {
    Single(String),
    Batch(Vec<String>),
}

impl fmt::Debug for StopSequence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = match self {
            Self::Single(_) => 1,
            Self::Batch(items) => items.len(),
        };
        f.debug_struct("StopSequence")
            .field("count", &count)
            .field("values", &"[REDACTED]")
            .finish()
    }
}

/// Strict allowlisted `POST /v1/completions` inbound request body.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompletionRequestV1 {
    pub model: String,
    pub prompt: CompletionPrompt,
    #[serde(default)]
    pub max_tokens: Option<u64>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptionsV1>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub stop: Option<StopSequence>,
}

impl fmt::Debug for CompletionRequestV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompletionRequestV1")
            .field("model", &self.model)
            .field("prompt", &self.prompt)
            .field("max_tokens", &self.max_tokens)
            .field("stream", &self.stream)
            .finish_non_exhaustive()
    }
}

fn zeroize_json_value(value: &mut serde_json::Value) {
    use zeroize::Zeroize;
    match value {
        serde_json::Value::String(text) => text.zeroize(),
        serde_json::Value::Array(items) => {
            for item in items {
                zeroize_json_value(item);
            }
        }
        serde_json::Value::Object(map) => {
            for (mut key, mut val) in std::mem::take(map) {
                key.zeroize();
                zeroize_json_value(&mut val);
            }
        }
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {}
    }
}

/// Allowlisted `OpenAI` Responses API message roles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ResponsesMessageRole {
    System,
    Developer,
    User,
    Assistant,
}

/// Fixed `"message"` type tag for [`ResponsesMessageItemV1`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponsesMessageItemType {
    Message,
}

/// Fixed `"function_call_output"` type tag for [`ResponsesFunctionCallOutputItemV1`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponsesFunctionCallOutputType {
    FunctionCallOutput,
}

/// Text or inline image in a Responses message.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ResponsesContentPartV1 {
    InputImage {
        #[serde(deserialize_with = "inline_image")]
        image_url: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<Detail>,
    },
    InputText {
        text: String,
    },
}

impl Drop for ResponsesContentPartV1 {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        match self {
            Self::InputText { text } => text.zeroize(),
            Self::InputImage { image_url, .. } => image_url.zeroize(),
        }
    }
}

impl fmt::Debug for ResponsesContentPartV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputImage { .. } => f.write_str("InputImage([REDACTED])"),
            Self::InputText { .. } => f
                .debug_struct("ResponsesContentPartV1::InputText")
                .field("text", &"[REDACTED]")
                .finish(),
        }
    }
}

/// Message content in a Responses API input item (plain string or `input_text` parts).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponsesMessageContentV1 {
    Text(String),
    Parts(Vec<ResponsesContentPartV1>),
}

impl Drop for ResponsesMessageContentV1 {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        if let Self::Text(text) = self {
            text.zeroize();
        }
    }
}

impl fmt::Debug for ResponsesMessageContentV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text(_) => f
                .debug_tuple("ResponsesMessageContentV1::Text")
                .field(&"[REDACTED]")
                .finish(),
            Self::Parts(parts) => f
                .debug_struct("ResponsesMessageContentV1::Parts")
                .field("count", &parts.len())
                .finish(),
        }
    }
}

/// Message item inside `ResponsesInputV1::Items`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponsesMessageItemV1 {
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<ResponsesMessageItemType>,
    pub role: ResponsesMessageRole,
    pub content: ResponsesMessageContentV1,
}

impl fmt::Debug for ResponsesMessageItemV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResponsesMessageItemV1")
            .field("kind", &self.kind)
            .field("role", &self.role)
            .field("content", &self.content)
            .finish()
    }
}

/// Function tool output item inside `ResponsesInputV1::Items`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponsesFunctionCallOutputItemV1 {
    #[serde(rename = "type")]
    pub kind: ResponsesFunctionCallOutputType,
    pub call_id: String,
    pub output: String,
}

impl Drop for ResponsesFunctionCallOutputItemV1 {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.call_id.zeroize();
        self.output.zeroize();
    }
}

impl fmt::Debug for ResponsesFunctionCallOutputItemV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResponsesFunctionCallOutputItemV1")
            .field("kind", &self.kind)
            .field("call_id", &"[REDACTED]")
            .field("output", &"[REDACTED]")
            .finish()
    }
}

/// One allowlisted item in `ResponsesInputV1::Items`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponsesInputItemV1 {
    Message(ResponsesMessageItemV1),
    FunctionCallOutput(ResponsesFunctionCallOutputItemV1),
}

impl fmt::Debug for ResponsesInputItemV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Message(msg) => f
                .debug_tuple("ResponsesInputItemV1::Message")
                .field(msg)
                .finish(),
            Self::FunctionCallOutput(output) => f
                .debug_tuple("ResponsesInputItemV1::FunctionCallOutput")
                .field(output)
                .finish(),
        }
    }
}

/// Input payload for `POST /v1/responses` (single text string or typed input items).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponsesInputV1 {
    Text(String),
    Items(Vec<ResponsesInputItemV1>),
}

impl Drop for ResponsesInputV1 {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        if let Self::Text(text) = self {
            text.zeroize();
        }
    }
}

impl fmt::Debug for ResponsesInputV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text(_) => f
                .debug_tuple("ResponsesInputV1::Text")
                .field(&"[REDACTED]")
                .finish(),
            Self::Items(items) => f
                .debug_struct("ResponsesInputV1::Items")
                .field("count", &items.len())
                .finish(),
        }
    }
}

/// Flat function tool definition in `ResponsesRequestV1::tools`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponsesToolV1 {
    #[serde(rename = "type")]
    pub kind: ToolTypeV1,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

impl Drop for ResponsesToolV1 {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.name.zeroize();
        if let Some(desc) = self.description.as_mut() {
            desc.zeroize();
        }
        if let Some(params) = self.parameters.as_mut() {
            zeroize_json_value(params);
        }
    }
}

impl fmt::Debug for ResponsesToolV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResponsesToolV1")
            .field("kind", &self.kind)
            .field("name", &"[REDACTED]")
            .field("description", &"[REDACTED]")
            .field("parameters", &"[REDACTED]")
            .field("strict", &self.strict)
            .finish()
    }
}

/// Flat object form of `tool_choice` forcing one named function in `/v1/responses`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponsesToolChoiceNamedV1 {
    #[serde(rename = "type")]
    pub kind: ToolTypeV1,
    pub name: String,
}

impl Drop for ResponsesToolChoiceNamedV1 {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.name.zeroize();
    }
}

impl fmt::Debug for ResponsesToolChoiceNamedV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResponsesToolChoiceNamedV1")
            .field("kind", &self.kind)
            .field("name", &"[REDACTED]")
            .finish()
    }
}

/// Allowlisted `tool_choice` parameter for `POST /v1/responses`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponsesToolChoiceV1 {
    Mode(ToolChoiceModeV1),
    Named(ResponsesToolChoiceNamedV1),
}

/// Allowlisted `text.format` modes for `POST /v1/responses`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ResponsesTextFormatV1 {
    Text {},
    JsonObject {},
    JsonSchema {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        schema: serde_json::Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        strict: Option<bool>,
    },
}

impl Drop for ResponsesTextFormatV1 {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        if let Self::JsonSchema {
            name,
            description,
            schema,
            ..
        } = self
        {
            name.zeroize();
            if let Some(desc) = description.as_mut() {
                desc.zeroize();
            }
            zeroize_json_value(schema);
        }
    }
}

impl fmt::Debug for ResponsesTextFormatV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text {} => f.write_str("ResponsesTextFormatV1::Text"),
            Self::JsonObject {} => f.write_str("ResponsesTextFormatV1::JsonObject"),
            Self::JsonSchema { strict, .. } => f
                .debug_struct("ResponsesTextFormatV1::JsonSchema")
                .field("name", &"[REDACTED]")
                .field("description", &"[REDACTED]")
                .field("schema", &"[REDACTED]")
                .field("strict", strict)
                .finish(),
        }
    }
}

/// Allowlisted `text` configuration object for `POST /v1/responses`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponsesTextConfigV1 {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<ResponsesTextFormatV1>,
}

/// Strict allowlisted `POST /v1/responses` inbound request body.
///
/// Rejects unknown fields (`previous_response_id`, `metadata`, `user`, `reasoning`, etc.)
/// fail-closed. Sensitive prompt, instruction, tool, and schema buffers are zeroized on drop.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponsesRequestV1 {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Reasoning>,
    pub model: String,
    pub input: ResponsesInputV1,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ResponsesToolV1>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ResponsesToolChoiceV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<ResponsesTextConfigV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
}

impl Drop for ResponsesRequestV1 {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.model.zeroize();
        if let Some(instructions) = self.instructions.as_mut() {
            instructions.zeroize();
        }
    }
}

impl fmt::Debug for ResponsesRequestV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResponsesRequestV1")
            .field("model", &"[REDACTED]")
            .field("input", &self.input)
            .field("has_instructions", &self.instructions.is_some())
            .field("max_output_tokens", &self.max_output_tokens)
            .field("tool_count", &self.tools.as_ref().map_or(0, Vec::len))
            .field("store", &self.store)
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
            adapter_manifest_sha256: None,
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

    #[test]
    #[allow(clippy::too_many_lines)]
    fn gpu_attestation_and_v3_transcript_enforce_c3_invariants(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let valid_gpu = GpuAttestationEvidenceV1 {
            schema_version: GPU_ATTESTATION_SCHEMA_VERSION.to_string(),
            device_count: 1,
            gpu_architecture: GpuArchitecture::HopperH100,
            spdm_request_base64: STANDARD.encode([0x12u8; 36]),
            spdm_response_base64: STANDARD.encode([0x60u8; 160]),
            cert_chain_pem: "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n"
                .to_string(),
        };
        assert_eq!(valid_gpu.validate(), Ok(()));

        let mut bad_count = valid_gpu.clone();
        bad_count.device_count = 0;
        assert!(matches!(
            bad_count.validate(),
            Err(SchemaError::InvalidField {
                field: "device_count",
                ..
            })
        ));
        bad_count.device_count = 17;
        assert!(matches!(
            bad_count.validate(),
            Err(SchemaError::InvalidField {
                field: "device_count",
                ..
            })
        ));

        // C1 bundle omits gpu_attestation (backward-compatible JSON).
        let c1_payload = AttestationBundlePayloadV1 {
            schema_version: ATTESTATION_SCHEMA_VERSION.to_string(),
            assurance_tier: AssuranceTier::SovereignLocal,
            hardware_tee: "none".to_string(),
            fips_mode: false,
            weight_verification: WeightVerificationMode::PinnedLocalDir,
            model_id: "llama-3".to_string(),
            image_digest: None,
            model_manifest_sha256: hex64('a'),
            tls_spki_sha256: hex64('b'),
            mldsa87_verifying_key_base64: None,
            mlkem1024_public_key_base64: None,
            pq_hpke_public_key_base64: None,
            hpke_public_key_base64: None,
            receipt_verifying_key_base64: STANDARD.encode([1u8; 32]),
            nonce: "0123456789abcdef".repeat(2),
            issued_at_unix: 1_765_200_000,
            tee_quote_base64: None,
            gpu_attestation: None,
            additional_gpu_attestations: None,
            lora_adapters: Vec::new(),
        };
        let c1_bytes = c1_payload.signing_bytes()?;
        assert!(!String::from_utf8_lossy(&c1_bytes).contains("gpu_attestation"));
        assert!(!String::from_utf8_lossy(&c1_bytes).contains("additional_gpu_attestations"));

        // C3 bundle enforces all C3 invariants and pins gpu_attestation as last field.
        let mut c3_payload = AttestationBundlePayloadV1 {
            schema_version: ATTESTATION_SCHEMA_VERSION.to_string(),
            assurance_tier: AssuranceTier::ConfidentialGpu,
            hardware_tee: "sev-snp-h100".to_string(),
            fips_mode: true,
            weight_verification: WeightVerificationMode::RamOnlyUnsealed,
            model_id: "llama-3".to_string(),
            image_digest: None,
            model_manifest_sha256: hex64('a'),
            tls_spki_sha256: hex64('b'),
            mldsa87_verifying_key_base64: None,
            mlkem1024_public_key_base64: None,
            pq_hpke_public_key_base64: None,
            hpke_public_key_base64: Some(STANDARD.encode([2u8; 32])),
            receipt_verifying_key_base64: STANDARD.encode([1u8; 32]),
            nonce: "0123456789abcdef".repeat(2),
            issued_at_unix: 1_765_200_000,
            tee_quote_base64: Some(STANDARD.encode([0xAAu8; 1184])),
            gpu_attestation: Some(valid_gpu.clone()),
            additional_gpu_attestations: None,
            lora_adapters: Vec::new(),
        };
        let c3_bytes = c3_payload.signing_bytes()?;
        let c3_json = String::from_utf8_lossy(&c3_bytes);
        let tee_pos = c3_json
            .find("\"tee_quote_base64\"")
            .ok_or("missing tee_quote")?;
        let gpu_pos = c3_json
            .find("\"gpu_attestation\"")
            .ok_or("missing gpu_attestation")?;
        assert!(gpu_pos > tee_pos);

        // Label/architecture mismatch rejected.
        c3_payload.hardware_tee = "sev-snp-b200".to_string();
        assert!(matches!(
            c3_payload.validate(),
            Err(SchemaError::InvalidField {
                field: "hardware_tee",
                ..
            })
        ));
        c3_payload.hardware_tee = "sev-snp-h100".to_string();

        // Round-trip into_signed -> payload preserves gpu_attestation.
        let signed = c3_payload.clone().into_signed("SIG".to_string());
        assert_eq!(signed.payload(), c3_payload);

        // v3 transcript and gpu_nonce_input are deterministic and domain-separated.
        let nonce_in = build_gpu_nonce_input(&[0x55u8; 64]);
        assert!(nonce_in.starts_with(GPU_NONCE_V1_DOMAIN));
        assert_eq!(nonce_in.len(), 85);

        let bind_in = build_gpu_binding_input(b"l1l2", b"der")?;
        assert!(bind_in.starts_with(GPU_BIND_V1_DOMAIN));

        let v3 = build_report_data_v3_transcript(b"v2-transcript", &[0x99u8; 32])?;
        assert!(v3.starts_with(REPORT_DATA_V3_DOMAIN));
        Ok(())
    }

    #[test]
    fn phase4_multi_gpu_and_kms_schemas_validate() -> Result<(), Box<dyn std::error::Error>> {
        let gpu2 = GpuAttestationEvidenceV1 {
            schema_version: GPU_ATTESTATION_SCHEMA_VERSION.to_string(),
            device_count: 2,
            gpu_architecture: GpuArchitecture::HopperH100,
            spdm_request_base64: STANDARD.encode([0x12u8; 36]),
            spdm_response_base64: STANDARD.encode([0x60u8; 160]),
            cert_chain_pem: "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n"
                .to_string(),
        };
        let mut multi_payload = AttestationBundlePayloadV1 {
            schema_version: ATTESTATION_SCHEMA_VERSION.to_string(),
            assurance_tier: AssuranceTier::ConfidentialGpu,
            hardware_tee: "sev-snp-h100".to_string(),
            fips_mode: true,
            weight_verification: WeightVerificationMode::RamOnlyUnsealed,
            model_id: "llama-3".to_string(),
            image_digest: None,
            model_manifest_sha256: hex64('a'),
            tls_spki_sha256: hex64('b'),
            mldsa87_verifying_key_base64: None,
            mlkem1024_public_key_base64: None,
            pq_hpke_public_key_base64: None,
            hpke_public_key_base64: Some(STANDARD.encode([2u8; 32])),
            receipt_verifying_key_base64: STANDARD.encode([1u8; 32]),
            nonce: "0123456789abcdef".repeat(2),
            issued_at_unix: 1_765_200_000,
            tee_quote_base64: Some(STANDARD.encode([0xAAu8; 1184])),
            gpu_attestation: Some(gpu2.clone()),
            additional_gpu_attestations: None,
            lora_adapters: Vec::new(),
        };
        assert!(multi_payload.validate().is_err());
        multi_payload.additional_gpu_attestations = Some(vec![gpu2.clone()]);
        assert_eq!(multi_payload.validate(), Ok(()));

        let batch = GpuAttestBatchResponseV1 {
            schema_version: GPU_ATTEST_BATCH_SCHEMA_VERSION.to_string(),
            gpus: vec![gpu2.clone(), gpu2],
        };
        assert_eq!(batch.validate(), Ok(()));

        let multi_bind = build_gpu_binding_multi_input(&[(b"a", b"d1"), (b"b", b"d2")])?;
        assert!(multi_bind.starts_with(GPU_BIND_MULTI_V1_DOMAIN));
        assert!(build_gpu_binding_multi_input(&[(b"a", b"d1")]).is_err());

        let challenge = KmsChallengeResponseV1 {
            schema_version: KMS_CHALLENGE_SCHEMA_VERSION.to_string(),
            challenge_nonce_hex: "0123456789abcdef".repeat(2),
            key_id: "dek-llama3-v1".to_string(),
            expires_at_unix: 1_765_200_300,
        };
        assert_eq!(challenge.validate(), Ok(()));

        let kms_aad = build_kms_dek_aad(
            "dek-llama3-v1",
            &hex64('a'),
            &challenge.challenge_nonce_hex,
            &[0x11u8; 32],
            &[0x22u8; 64],
        )?;
        assert!(kms_aad.starts_with(KMS_DEK_AAD_DOMAIN));
        assert!(build_kms_dek_info("dek-llama3-v1").starts_with(KMS_DEK_AAD_DOMAIN));

        let kms_resp = WeightKeyReleaseResponseV1 {
            schema_version: KMS_DEK_RELEASE_SCHEMA_VERSION.to_string(),
            key_id: "dek-llama3-v1".to_string(),
            enc_base64: STANDARD.encode([0x33u8; 32]),
            ciphertext_base64: STANDARD.encode([0x44u8; 48]),
        };
        assert_eq!(kms_resp.validate(), Ok(()));
        Ok(())
    }

    #[test]
    fn phase5_hpke_stream_and_route_aad_vectors_and_schemas(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let chunk = HpkeStreamChunkV1 {
            schema_version: HPKE_STREAM_SCHEMA_VERSION.to_string(),
            seq: 0,
            fin: false,
            ciphertext_base64: STANDARD.encode(b"cipher"),
        };
        assert_eq!(chunk.validate(), Ok(()));

        let mut bad_chunk = chunk.clone();
        bad_chunk.schema_version = "wrong".to_string();
        assert!(bad_chunk.validate().is_err());

        let pubkey = [0x11u8; 32];
        let v1 = build_hpke_request_aad(
            "req_1",
            "grt_1",
            AssuranceTier::ConfidentialCpu,
            1_765_200_100,
            &pubkey,
        )?;
        let v2_comp = build_hpke_request_aad_v2(
            "/v1/completions",
            "req_1",
            "grt_1",
            AssuranceTier::ConfidentialCpu,
            1_765_200_100,
            &pubkey,
        )?;
        let v2_emb = build_hpke_request_aad_v2(
            "/v1/embeddings",
            "req_1",
            "grt_1",
            AssuranceTier::ConfidentialCpu,
            1_765_200_100,
            &pubkey,
        )?;
        assert!(v2_comp.starts_with(HPKE_REQUEST_AAD_V2_DOMAIN));
        assert_ne!(v1, v2_comp);
        assert_ne!(v2_comp, v2_emb);
        assert!(build_hpke_request_aad_v2(
            "",
            "req_1",
            "grt_1",
            AssuranceTier::ConfidentialCpu,
            1_765_200_100,
            &pubkey,
        )
        .is_err());

        let prefix = build_hpke_stream_aad_prefix(
            "req_1",
            "grt_1",
            AssuranceTier::ConfidentialGpu,
            &[0x22u8; 32],
        )?;
        assert!(prefix.starts_with(HPKE_STREAM_CHUNK_AAD_DOMAIN));

        let emb_raw = br#"{"model":"bge","input":["secret text 1","secret text 2"],"encoding_format":"float","dimensions":384}"#;
        let emb: EmbeddingRequestV1 = parse_json_no_duplicate_keys(emb_raw)?;
        assert_eq!(emb.input.len(), 2);
        assert_eq!(emb.input.total_bytes(), 26);
        let emb_dbg = format!("{emb:?}");
        assert!(!emb_dbg.contains("secret text"));

        let emb_unknown = br#"{"model":"bge","input":"hi","user":"leak"}"#;
        assert!(parse_json_no_duplicate_keys::<EmbeddingRequestV1>(emb_unknown).is_err());

        let comp_raw = br#"{"model":"llama-3","prompt":"secret prompt","max_tokens":32,"stream":true,"stream_options":{"include_usage":false},"stop":"END"}"#;
        let comp: CompletionRequestV1 = parse_json_no_duplicate_keys(comp_raw)?;
        assert_eq!(comp.prompt.len(), 1);
        assert_eq!(comp.stream, Some(true));
        let comp_dbg = format!("{comp:?}");
        assert!(!comp_dbg.contains("secret prompt"));
        assert!(!comp_dbg.contains("END"));

        let comp_unknown = br#"{"model":"llama-3","prompt":"hi","cache_salt":"forged"}"#;
        assert!(parse_json_no_duplicate_keys::<CompletionRequestV1>(comp_unknown).is_err());
        Ok(())
    }

    #[test]
    fn responses_request_schema_redacts_debug_and_zeroizes(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let text_raw = br#"{
            "model": "llama-3",
            "input": "secret user prompt",
            "instructions": "secret system prompt",
            "max_output_tokens": 128,
            "temperature": 0.5,
            "top_p": 0.9,
            "store": false,
            "stream": false
        }"#;
        let text_req: ResponsesRequestV1 = parse_json_no_duplicate_keys(text_raw)?;
        assert_eq!(text_req.model, "llama-3");
        assert_eq!(text_req.max_output_tokens, Some(128));
        assert_eq!(text_req.store, Some(false));
        let dbg = format!("{text_req:?}");
        assert!(!dbg.contains("llama-3"));
        assert!(!dbg.contains("secret user prompt"));
        assert!(!dbg.contains("secret system prompt"));

        let items_raw = br#"{
            "model": "llama-3",
            "input": [
                {"role": "developer", "content": "secret dev"},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "secret part"}]},
                {"role": "assistant", "content": "secret assistant"},
                {"type": "function_call_output", "call_id": "call_secret_1", "output": "secret tool result"}
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "secret_fn_tool",
                    "description": "secret tool description",
                    "parameters": {"type": "object", "properties": {"secret_arg": {"type": "string"}}},
                    "strict": true
                }
            ],
            "tool_choice": {"type": "function", "name": "secret_fn_tool"},
            "parallel_tool_calls": false,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "secret_schema",
                    "description": "secret schema desc",
                    "schema": {"type": "object", "properties": {"secret_field": {"type": "string"}}},
                    "strict": true
                }
            }
        }"#;
        let items_req: ResponsesRequestV1 = parse_json_no_duplicate_keys(items_raw)?;
        let items_dbg = format!("{items_req:?}");
        for secret in [
            "secret dev",
            "secret part",
            "secret assistant",
            "call_secret_1",
            "secret tool result",
            "secret_fn_tool",
            "secret tool description",
            "secret_arg",
            "secret_schema",
            "secret schema desc",
            "secret_field",
        ] {
            assert!(!items_dbg.contains(secret), "debug leaked {secret}");
        }
        if let Some(tools) = items_req.tools.as_ref() {
            assert!(!format!("{tools:?}").contains("secret_fn_tool"));
        }
        if let Some(choice) = items_req.tool_choice.as_ref() {
            assert!(!format!("{choice:?}").contains("secret_fn_tool"));
        }
        if let Some(text) = items_req.text.as_ref() {
            assert!(!format!("{text:?}").contains("secret_schema"));
        }
        if let ResponsesInputV1::Items(items) = &items_req.input {
            assert!(!format!("{items:?}").contains("secret"));
        }

        let mut val = serde_json::json!({"a": "secret", "b": ["secret2"]});
        zeroize_json_value(&mut val);
        assert_eq!(val, serde_json::json!({}));
        Ok(())
    }

    #[test]
    fn responses_request_schema_rejects_unknown_and_duplicate_fields() {
        for bad in [
            br#"{"model":"m","input":"hi","previous_response_id":"resp_1"}"#.as_slice(),
            br#"{"model":"m","input":"hi","metadata":{"a":"b"}}"#.as_slice(),
            br#"{"model":"m","input":[{"type":"message","role":"user","content":"hi","extra":1}]}"#
                .as_slice(),
            br#"{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"https://x"}]}]}"#
                .as_slice(),
            br#"{"model":"m","input":[{"type":"function_call_output","call_id":"c1","output":"ok","extra":1}]}"#
                .as_slice(),
            br#"{"model":"m","input":"hi","tools":[{"type":"web_search"}]}"#.as_slice(),
            br#"{"model":"m","input":"hi","tools":[{"type":"function","name":"f","extra":1}]}"#
                .as_slice(),
            br#"{"model":"m","input":"hi","tool_choice":{"type":"function","name":"f","extra":1}}"#
                .as_slice(),
            br#"{"model":"m","input":"hi","text":{"format":{"type":"text","extra":1}}}"#
                .as_slice(),
            br#"{"model":"m","input":"hi","text":{"format":{"type":"json_object","extra":1}}}"#
                .as_slice(),
            br#"{"model":"m","input":"hi","text":{"extra":1}}"#.as_slice(),
            br#"{"model":"m","model":"m2","input":"hi"}"#.as_slice(),
        ] {
            assert!(
                parse_json_no_duplicate_keys::<ResponsesRequestV1>(bad).is_err(),
                "expected rejection for {}",
                String::from_utf8_lossy(bad)
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn phase9_multilora_schemas_preserve_single_model_wire_compat_and_validate_bounds(
    ) -> Result<(), Box<dyn std::error::Error>> {
        // 1. Single-model bundle and receipt omit lora_adapters and adapter_manifest_sha256 on wire.
        let single_bundle = AttestationBundlePayloadV1 {
            schema_version: ATTESTATION_SCHEMA_VERSION.to_string(),
            assurance_tier: AssuranceTier::SovereignLocal,
            hardware_tee: "none".to_string(),
            fips_mode: false,
            weight_verification: WeightVerificationMode::PinnedLocalDir,
            model_id: "meta-llama/Llama-3.1-8B-Instruct".to_string(),
            image_digest: None,
            model_manifest_sha256: hex64('a'),
            tls_spki_sha256: hex64('b'),
            mldsa87_verifying_key_base64: None,
            mlkem1024_public_key_base64: None,
            pq_hpke_public_key_base64: None,
            hpke_public_key_base64: None,
            receipt_verifying_key_base64: STANDARD.encode([1u8; 32]),
            nonce: "0123456789abcdef".repeat(2),
            issued_at_unix: 1_765_200_000,
            tee_quote_base64: None,
            gpu_attestation: None,
            additional_gpu_attestations: None,
            lora_adapters: Vec::new(),
        };
        let single_bytes = single_bundle.signing_bytes()?;
        assert!(!String::from_utf8_lossy(&single_bytes).contains("lora_adapters"));
        let single_signed = single_bundle.clone().into_signed("SIG".to_string());
        let single_wire = serde_json::to_string(&single_signed)?;
        assert!(!single_wire.contains("lora_adapters"));
        let decoded_bundle: AttestationBundleV1 =
            parse_json_no_duplicate_keys(single_wire.as_bytes())?;
        assert_eq!(decoded_bundle.payload(), single_bundle);

        let single_receipt = InferenceReceiptPayloadV1 {
            schema_version: RECEIPT_SCHEMA_VERSION.to_string(),
            seq: 1,
            prev_receipt_sha256: None,
            receipt_id: "rcp_1".to_string(),
            request_id: "req_1".to_string(),
            grant_id: "grt_1".to_string(),
            tenant_id_hmac: hex64('c'),
            model_id: "meta-llama/Llama-3.1-8B-Instruct".to_string(),
            weight_verification: WeightVerificationMode::PinnedLocalDir,
            model_manifest_sha256: hex64('a'),
            assurance_tier: AssuranceTier::SovereignLocal,
            fips_mode: false,
            reserved_tokens: 1024,
            prompt_tokens: Some(12),
            completion_tokens: Some(24),
            outcome: ReceiptOutcome::Succeeded,
            response_envelope_sha256: None,
            issued_at_unix: 1_765_200_001,
            adapter_manifest_sha256: None,
        };
        let single_receipt_bytes = single_receipt.signing_bytes()?;
        assert!(!String::from_utf8_lossy(&single_receipt_bytes).contains("adapter_manifest_sha256"));
        let single_receipt_signed = single_receipt.clone().into_signed("SIG".to_string());
        let single_receipt_wire = serde_json::to_string(&single_receipt_signed)?;
        assert!(!single_receipt_wire.contains("adapter_manifest_sha256"));

        // 2. Multi-LoRA bundle and receipt include fields and round-trip identically.
        let mut multi_bundle = single_bundle;
        multi_bundle.lora_adapters = vec![
            MeasuredAdapterV1 {
                adapter_id: "lora_01".to_string(),
                manifest_sha256: hex64('d'),
            },
            MeasuredAdapterV1 {
                adapter_id: "lora_02".to_string(),
                manifest_sha256: hex64('e'),
            },
        ];
        let multi_bytes = multi_bundle.signing_bytes()?;
        assert!(String::from_utf8_lossy(&multi_bytes).contains("\"lora_adapters\""));
        let multi_signed = multi_bundle.clone().into_signed("SIG".to_string());
        assert_eq!(multi_signed.payload(), multi_bundle);

        let mut adapter_receipt = single_receipt;
        adapter_receipt.model_id = "lora_01".to_string();
        adapter_receipt.adapter_manifest_sha256 = Some(hex64('d'));
        let adapter_receipt_bytes = adapter_receipt.signing_bytes()?;
        assert!(
            String::from_utf8_lossy(&adapter_receipt_bytes).contains("\"adapter_manifest_sha256\"")
        );
        let adapter_receipt_signed = adapter_receipt.clone().into_signed("SIG".to_string());
        assert_eq!(adapter_receipt_signed.payload(), adapter_receipt);

        // 3. Reject invalid adapter IDs, unsorted/duplicate lists, base collision, > 32, and bad digests.
        for bad_id in [
            "",
            "../escape",
            "a..b",
            "bad/slash",
            "bad\\slash",
            "bad:colon",
            "bad=eq",
            "bad space",
            &"a".repeat(129),
        ] {
            assert!(
                validate_adapter_id(bad_id).is_err(),
                "expected {bad_id:?} rejected"
            );
        }

        // Unsorted
        let mut unsorted = multi_bundle.clone();
        unsorted.lora_adapters.reverse();
        assert!(unsorted.validate().is_err());

        // Duplicate
        let mut dup = multi_bundle.clone();
        dup.lora_adapters = vec![
            MeasuredAdapterV1 {
                adapter_id: "lora_01".to_string(),
                manifest_sha256: hex64('d'),
            },
            MeasuredAdapterV1 {
                adapter_id: "lora_01".to_string(),
                manifest_sha256: hex64('e'),
            },
        ];
        assert!(dup.validate().is_err());

        // Base collision
        let mut collision = multi_bundle.clone();
        collision.lora_adapters = vec![MeasuredAdapterV1 {
            adapter_id: collision.model_id.clone(),
            manifest_sha256: hex64('d'),
        }];
        assert!(collision.validate().is_err());

        // > 32 entries
        let mut too_many = multi_bundle;
        too_many.lora_adapters = (0..=MAX_LORA_ADAPTERS)
            .map(|i| MeasuredAdapterV1 {
                adapter_id: format!("lora_{i:02}"),
                manifest_sha256: hex64('d'),
            })
            .collect();
        assert!(too_many.validate().is_err());

        // Bad adapter_manifest_sha256 in receipt
        let mut bad_receipt = adapter_receipt;
        bad_receipt.adapter_manifest_sha256 = Some("Z".repeat(64));
        assert!(bad_receipt.validate().is_err());
        Ok(())
    }
}

pub const REPORT_DATA_V4_DOMAIN: &[u8] = b"ballast:report-data:v4\0";
pub const HPKE_REQUEST_AAD_V3_DOMAIN: &[u8] = b"ballast:hpke:req:v3\0";
pub const HPKE_SCHEMA_VERSION_V2: &str = "ballast.hpke.v2";

/// Wraps the exact output of the v2 builder before optional GPU binding.
///
/// # Errors
/// Rejects a transcript whose length cannot fit in four bytes.
pub fn build_report_data_v4_transcript(
    v2: &[u8],
    digest: &[u8; 32],
) -> Result<Vec<u8>, SchemaError> {
    let mut out = REPORT_DATA_V4_DOMAIN.to_vec();
    push_len_prefixed(&mut out, v2)?;
    out.push(1);
    out.extend_from_slice(digest);
    Ok(out)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct HpkeRequestEnvelopeV2 {
    pub schema_version: String,
    pub kem_id: u16,
    pub request_id: String,
    pub exp_unix: u64,
    pub enc_base64: String,
    pub ciphertext_base64: String,
}
/// The response echoes the authenticated request encapsulation and expiration.
pub type HpkeResponseEnvelopeV2 = HpkeRequestEnvelopeV2;

impl HpkeRequestEnvelopeV2 {
    /// # Errors
    /// Rejects noncanonical or malformed X-Wing fields.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.schema_version != HPKE_SCHEMA_VERSION_V2
            || !matches!(self.kem_id, 0x647a | 0x0042)
            || !is_valid_tenant_id(&self.request_id)
            || self.enc_base64.len() != if self.kem_id == 0x0042 { 2092 } else { 1496 }
            || !STANDARD
                .decode(&self.enc_base64)
                .is_ok_and(|b| b.len() == if self.kem_id == 0x0042 { 1568 } else { 1120 })
            || !STANDARD
                .decode(&self.ciphertext_base64)
                .is_ok_and(|b| b.len() >= 16)
        {
            return Err(SchemaError::InvalidField {
                field: "hpke",
                reason: "invalid PQ envelope",
            });
        }
        check_safe_int("exp_unix", self.exp_unix)
    }
}

/// # Errors
/// Rejects an empty endpoint or oversized identifier.
pub fn build_hpke_request_aad_v3(
    path: &str,
    id: &str,
    grant: &str,
    tier: AssuranceTier,
    exp: u64,
    hash: &[u8; 32],
) -> Result<Vec<u8>, SchemaError> {
    build_pq_request_aad(0x647a, path, id, grant, tier, exp, hash)
}
/// # Errors
/// Rejects unknown suites and invalid route fields.
pub fn build_pq_request_aad(
    kem: u16,
    path: &str,
    id: &str,
    grant: &str,
    tier: AssuranceTier,
    exp: u64,
    hash: &[u8; 32],
) -> Result<Vec<u8>, SchemaError> {
    if !matches!(kem, 0x647a | 0x0042) || path.is_empty() {
        return Err(SchemaError::InvalidField {
            field: "endpoint_path",
            reason: "empty endpoint",
        });
    }
    let mut out = HPKE_REQUEST_AAD_V3_DOMAIN.to_vec();
    for field in [path, id, grant, assurance_tier_str(tier)] {
        push_len_prefixed(&mut out, field.as_bytes())?;
    }
    out.extend_from_slice(&exp.to_be_bytes());
    out.extend_from_slice(&kem.to_be_bytes());
    push_len_prefixed(&mut out, hash)?;
    Ok(out)
}

/// # Errors
/// Rejects oversized identifiers.
pub fn pq_response_aad(
    id: &str,
    grant: &str,
    tier: AssuranceTier,
    hash: &[u8; 32],
    stream: bool,
) -> Result<Vec<u8>, SchemaError> {
    let mut out = if stream {
        b"ballast:hpke:stream:chunk:v2\0".to_vec()
    } else {
        b"ballast:hpke:resp:v2\0".to_vec()
    };
    for field in [id, grant, assurance_tier_str(tier)] {
        push_len_prefixed(&mut out, field.as_bytes())?;
    }
    push_len_prefixed(&mut out, hash)?;
    Ok(out)
}

/// # Errors
/// Rejects malformed keys or oversized transcripts.
pub fn build_report_data_v5_transcript(
    prior: &[u8],
    dsa: &[u8],
    kem: &[u8],
) -> Result<Vec<u8>, SchemaError> {
    if dsa.len() != 2592 || !matches!(kem.len(), 0 | 1568) {
        return Err(SchemaError::InvalidField {
            field: "pq_key",
            reason: "invalid key length",
        });
    }
    let mut out = b"ballast:report-data:v5\0".to_vec();
    push_len_prefixed(&mut out, prior)?;
    out.push(if kem.is_empty() { 1 } else { 2 });
    push_len_prefixed(&mut out, dsa)?;
    push_len_prefixed(&mut out, kem)?;
    Ok(out)
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Low,
    Medium,
    High,
}
#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Reasoning {
    pub effort: Option<Effort>,
}
#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Detail {
    Auto,
    Low,
    High,
}
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize, zeroize::Zeroize)]
#[serde(untagged)]
pub enum ChatContentV1 {
    Text(String),
    Parts(Vec<ChatContentPartV1>),
}
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize, zeroize::Zeroize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ChatContentPartV1 {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize, zeroize::Zeroize)]
#[serde(deny_unknown_fields)]
pub struct ImageUrl {
    #[serde(deserialize_with = "inline_image")]
    pub url: String,
    #[zeroize(skip)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<Detail>,
}
#[derive(PartialEq, Eq, Serialize, Deserialize, zeroize::ZeroizeOnDrop)]
#[serde(deny_unknown_fields)]
pub struct RerankRequestV1 {
    pub model: String,
    pub query: String,
    pub documents: Vec<String>,
    pub top_n: Option<usize>,
    pub return_documents: Option<bool>,
}
#[derive(Serialize, Deserialize, zeroize::ZeroizeOnDrop)]
#[serde(deny_unknown_fields)]
pub struct MessagesRequestV1 {
    pub model: String,
    pub max_tokens: u64,
    pub messages: Vec<MessagesItem>,
    pub system: Option<String>,
    pub stream: Option<bool>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub stop_sequences: Option<Vec<String>>,
    #[zeroize(skip)]
    pub thinking: Option<Thinking>,
}
#[derive(Serialize, Deserialize, zeroize::Zeroize)]
#[serde(deny_unknown_fields)]
pub struct MessagesItem {
    pub role: String,
    pub content: MessagesContent,
}
#[derive(Serialize, Deserialize, zeroize::Zeroize)]
#[serde(untagged)]
pub enum MessagesContent {
    Text(String),
    Blocks(Vec<MessagesContentBlockV1>),
}
#[derive(Serialize, Deserialize, zeroize::Zeroize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum MessagesContentBlockV1 {
    Text { text: String },
    Image { source: ImageSource },
}
#[derive(Serialize, Deserialize, zeroize::Zeroize)]
#[serde(deny_unknown_fields)]
pub struct ImageSource {
    pub r#type: String,
    pub media_type: String,
    pub data: String,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Thinking {
    pub r#type: String,
    pub budget_tokens: u64,
}
impl fmt::Debug for MessagesRequestV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MessagesRequestV1([REDACTED])")
    }
}
impl fmt::Debug for RerankRequestV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RerankRequestV1([REDACTED])")
    }
}
impl fmt::Debug for ChatContentV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ChatContentV1([REDACTED])")
    }
}
impl fmt::Debug for ChatContentPartV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ChatContentPartV1([REDACTED])")
    }
}
impl fmt::Debug for ImageUrl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ImageUrl([REDACTED])")
    }
}
impl fmt::Debug for MessagesContentBlockV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MessagesContentBlockV1([REDACTED])")
    }
}
impl fmt::Debug for MessagesContent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MessagesContent([REDACTED])")
    }
}
impl fmt::Debug for MessagesItem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MessagesItem([REDACTED])")
    }
}
impl fmt::Debug for ImageSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ImageSource([REDACTED])")
    }
}
impl fmt::Debug for Thinking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Thinking([REDACTED])")
    }
}

fn inline_image<'de, D: serde::Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let mut url = String::deserialize(d)?;
    if !url.starts_with("data:image/") {
        zeroize::Zeroize::zeroize(&mut url);
        return Err(serde::de::Error::custom("expected inline image"));
    }
    Ok(url)
}
