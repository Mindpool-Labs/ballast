// SPDX-License-Identifier: Apache-2.0

//! Core types, 3-tier honest assurance profiles, and fail-closed startup guardrails for Ballast.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Honest assurance tier declared in `GET /.well-known/attestation` and enforced by policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AssuranceTier {
    /// Hardened local serving (Apple Silicon MLX, bare-metal Linux, air-gapped llama.cpp).
    /// Software manifest verification with no hardware TEE (`hardware_tee: "none"`).
    SovereignLocal,
    /// CPU-level hardware TEE (AMD SEV-SNP or Intel TDX via Linux `configfs-tsm`).
    ConfidentialCpu,
    /// Dual CPU + GPU hardware TEE (`sev-snp-h100`, `tdx-h100`, `blackwell-cc`).
    ConfidentialGpu,
}

/// Supported upstream local inference backends wrapped over `0o600` UDS or loopback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackendKind {
    Vllm,
    Sglang,
    Mlx,
    LlamaCpp,
}

/// KV-cache offload posture enforced at startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum KvOffloadMode {
    /// KV cache stays strictly in enclave / GPU memory.
    Disabled,
    /// Disk or external KV offload enabled (forbidden in confidential tiers).
    DiskOrExternal,
}

/// Hardware TEE capability detected on the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HardwareTeeState {
    None,
    CpuOnly,
    CpuAndGpu,
}

/// Startup configuration validated fail-closed before binding any listener.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuardrailConfig {
    pub assurance_tier: AssuranceTier,
    pub backend: BackendKind,
    pub fips_tls_active: bool,
    pub kv_offload: KvOffloadMode,
    pub hardware_tee: HardwareTeeState,
    pub verified_weight_sha256: Option<String>,
}

/// Fail-closed startup guardrail violations.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum GuardrailError {
    #[error("confidential tiers require active FIPS 140-3 TLS 1.3")]
    FipsTlsRequired,
    #[error("disk or external KV offload is prohibited in confidential tiers")]
    DiskKvOffloadForbidden,
    #[error("confidential-cpu tier requires a verified CPU TEE guest device")]
    CpuTeeRequired,
    #[error("confidential-gpu tier requires both CPU and GPU hardware TEE evidence")]
    GpuTeeRequired,
    #[error("verified streaming SHA-256 weight manifest digest (64 lowercase hex) is required")]
    InvalidWeightDigest,
}

/// Validates a 64-character lowercase hex SHA-256 digest.
#[must_use]
pub fn is_valid_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Enforces Ballast's fail-closed startup invariants across all three assurance tiers.
///
/// # Errors
/// Returns a [`GuardrailError`] when any mandatory security invariant for the requested
/// [`AssuranceTier`] is not satisfied.
pub fn validate_startup(cfg: &GuardrailConfig) -> Result<(), GuardrailError> {
    let valid_digest = cfg
        .verified_weight_sha256
        .as_deref()
        .is_some_and(is_valid_sha256_hex);
    if !valid_digest {
        return Err(GuardrailError::InvalidWeightDigest);
    }

    match cfg.assurance_tier {
        AssuranceTier::SovereignLocal => Ok(()),
        AssuranceTier::ConfidentialCpu => {
            if !cfg.fips_tls_active {
                return Err(GuardrailError::FipsTlsRequired);
            }
            if cfg.kv_offload != KvOffloadMode::Disabled {
                return Err(GuardrailError::DiskKvOffloadForbidden);
            }
            if matches!(cfg.hardware_tee, HardwareTeeState::None) {
                return Err(GuardrailError::CpuTeeRequired);
            }
            Ok(())
        }
        AssuranceTier::ConfidentialGpu => {
            if !cfg.fips_tls_active {
                return Err(GuardrailError::FipsTlsRequired);
            }
            if cfg.kv_offload != KvOffloadMode::Disabled {
                return Err(GuardrailError::DiskKvOffloadForbidden);
            }
            if cfg.hardware_tee != HardwareTeeState::CpuAndGpu {
                return Err(GuardrailError::GpuTeeRequired);
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_digest() -> String {
        "a".repeat(64)
    }

    #[test]
    fn sovereign_local_accepts_verified_weights_without_hardware_tee() {
        let cfg = GuardrailConfig {
            assurance_tier: AssuranceTier::SovereignLocal,
            backend: BackendKind::Mlx,
            fips_tls_active: false,
            kv_offload: KvOffloadMode::Disabled,
            hardware_tee: HardwareTeeState::None,
            verified_weight_sha256: Some(valid_digest()),
        };
        assert_eq!(validate_startup(&cfg), Ok(()));
    }

    #[test]
    fn confidential_cpu_rejects_missing_fips_or_disk_kv_offload() {
        let mut cfg = GuardrailConfig {
            assurance_tier: AssuranceTier::ConfidentialCpu,
            backend: BackendKind::LlamaCpp,
            fips_tls_active: false,
            kv_offload: KvOffloadMode::Disabled,
            hardware_tee: HardwareTeeState::CpuOnly,
            verified_weight_sha256: Some(valid_digest()),
        };
        assert_eq!(validate_startup(&cfg), Err(GuardrailError::FipsTlsRequired));

        cfg.fips_tls_active = true;
        cfg.kv_offload = KvOffloadMode::DiskOrExternal;
        assert_eq!(
            validate_startup(&cfg),
            Err(GuardrailError::DiskKvOffloadForbidden)
        );

        cfg.kv_offload = KvOffloadMode::Disabled;
        assert_eq!(validate_startup(&cfg), Ok(()));
    }

    #[test]
    fn confidential_gpu_requires_both_cpu_and_gpu_tee() {
        let mut cfg = GuardrailConfig {
            assurance_tier: AssuranceTier::ConfidentialGpu,
            backend: BackendKind::Vllm,
            fips_tls_active: true,
            kv_offload: KvOffloadMode::Disabled,
            hardware_tee: HardwareTeeState::CpuOnly,
            verified_weight_sha256: Some(valid_digest()),
        };
        assert_eq!(validate_startup(&cfg), Err(GuardrailError::GpuTeeRequired));

        cfg.hardware_tee = HardwareTeeState::CpuAndGpu;
        assert_eq!(validate_startup(&cfg), Ok(()));
    }

    #[test]
    fn rejects_missing_or_malformed_weight_digest() {
        let cfg = GuardrailConfig {
            assurance_tier: AssuranceTier::SovereignLocal,
            backend: BackendKind::Sglang,
            fips_tls_active: true,
            kv_offload: KvOffloadMode::Disabled,
            hardware_tee: HardwareTeeState::None,
            verified_weight_sha256: Some("not-a-sha256".to_string()),
        };
        assert_eq!(
            validate_startup(&cfg),
            Err(GuardrailError::InvalidWeightDigest)
        );
    }
}
