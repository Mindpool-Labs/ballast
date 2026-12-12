// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

//! Core types, 3-tier honest assurance profiles, fail-closed startup guardrails,
//! zeroized secret wrappers, endpoint validation, and versioned wire schemas for Ballast.

pub mod endpoint;
pub mod schema;
pub mod secrets;

#[cfg(test)]
mod adversarial_tests;

use crate::schema::WeightVerificationMode;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Honest assurance tier declared in `GET /.well-known/attestation` and enforced by policy.
///
/// Variant declaration order is load-bearing (`SovereignLocal < ConfidentialCpu < ConfidentialGpu`)
/// and pinned by unit tests.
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

/// Multi-tenant prompt/KV cache isolation strategy enforced per backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackendIsolationMode {
    /// Strips client `cache_salt` and injects server-derived HMAC `cache_salt`.
    HmacCacheSalt,
    /// Injects `cache_prompt: false` to disable cross-tenant slot caching.
    DisablePromptCache,
    /// Locks proxy process to the first authenticated `tenant_id` (rejects 2nd tenant with `403`).
    SingleTenantProcessLock,
}

/// Returns the fail-closed cache isolation strategy for a given [`BackendKind`].
#[must_use]
pub const fn backend_isolation_mode(backend: BackendKind) -> BackendIsolationMode {
    match backend {
        BackendKind::Vllm => BackendIsolationMode::HmacCacheSalt,
        BackendKind::LlamaCpp => BackendIsolationMode::DisablePromptCache,
        BackendKind::Sglang | BackendKind::Mlx => BackendIsolationMode::SingleTenantProcessLock,
    }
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
    pub weight_verification: WeightVerificationMode,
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
    #[error("confidential tiers require pinned or RAM-only unsealed weights")]
    PinnedWeightsRequired,
}

/// Validates a 64-character lowercase hex SHA-256 digest.
#[must_use]
pub fn is_valid_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Validates a lowercase hex nonce of 32–128 characters (16–64 decoded bytes, even length).
#[must_use]
pub fn is_valid_nonce_hex(value: &str) -> bool {
    (32..=128).contains(&value.len())
        && (value.len() & 1) == 0
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Validates a tenant identifier: 1–128 ASCII characters in `[a-zA-Z0-9._-]`.
#[must_use]
pub fn is_valid_tenant_id(value: &str) -> bool {
    (1..=128).contains(&value.len())
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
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

    if cfg.weight_verification == WeightVerificationMode::KmsBootstrapPinned {
        return Err(GuardrailError::PinnedWeightsRequired);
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
            if cfg.weight_verification == WeightVerificationMode::MeasuredLocalDir {
                return Err(GuardrailError::PinnedWeightsRequired);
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
            if cfg.weight_verification == WeightVerificationMode::MeasuredLocalDir {
                return Err(GuardrailError::PinnedWeightsRequired);
            }
            if cfg.hardware_tee != HardwareTeeState::CpuAndGpu {
                return Err(GuardrailError::GpuTeeRequired);
            }
            Ok(())
        }
    }
}

/// Disables OS core dumps for the current process so sensitive key/prompt memory is never written
/// to disk on crash.
///
/// # Errors
/// Returns an `std::io::Error` if the OS refuses to set `RLIMIT_CORE` to zero.
#[cfg(unix)]
pub fn disable_core_dumps() -> std::io::Result<()> {
    use rustix::process::{setrlimit, Resource, Rlimit};
    setrlimit(
        Resource::Core,
        Rlimit {
            current: Some(0),
            maximum: Some(0),
        },
    )
    .map_err(std::io::Error::from)?;
    #[cfg(target_os = "linux")]
    {
        rustix::process::set_dumpable_behavior(rustix::process::DumpableBehavior::NotDumpable)
            .map_err(std::io::Error::from)?;
    }
    Ok(())
}

/// Non-Unix no-op stub for core dump disabling.
///
/// # Errors
/// Never returns an error on non-Unix platforms.
#[cfg(not(unix))]
pub fn disable_core_dumps() -> std::io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_digest() -> String {
        "a".repeat(64)
    }

    #[test]
    fn assurance_tier_ordering_is_pinned() {
        assert!(AssuranceTier::SovereignLocal < AssuranceTier::ConfidentialCpu);
        assert!(AssuranceTier::ConfidentialCpu < AssuranceTier::ConfidentialGpu);
        assert!(AssuranceTier::SovereignLocal < AssuranceTier::ConfidentialGpu);
    }

    #[test]
    fn nonce_and_tenant_id_validators_enforce_strict_bounds() {
        assert!(is_valid_nonce_hex(&"0a".repeat(16)));
        assert!(is_valid_nonce_hex(&"ff".repeat(64)));
        assert!(!is_valid_nonce_hex(&"0a".repeat(15)));
        assert!(!is_valid_nonce_hex(&"0A".repeat(16)));
        assert!(!is_valid_nonce_hex("a".repeat(33).as_str()));

        assert!(is_valid_tenant_id("tenant-alpha_01.prod"));
        assert!(!is_valid_tenant_id(""));
        assert!(!is_valid_tenant_id("bad tenant"));
        assert!(!is_valid_tenant_id("bad/tenant"));
        assert!(!is_valid_tenant_id(&"a".repeat(129)));
    }

    #[test]
    fn sovereign_local_accepts_verified_weights_without_hardware_tee() {
        let cfg = GuardrailConfig {
            assurance_tier: AssuranceTier::SovereignLocal,
            backend: BackendKind::Mlx,
            fips_tls_active: false,
            kv_offload: KvOffloadMode::Disabled,
            hardware_tee: HardwareTeeState::None,
            weight_verification: WeightVerificationMode::MeasuredLocalDir,
            verified_weight_sha256: Some(valid_digest()),
        };
        assert_eq!(validate_startup(&cfg), Ok(()));
    }

    #[test]
    fn confidential_cpu_rejects_missing_fips_disk_kv_or_unpinned_weights() {
        let mut cfg = GuardrailConfig {
            assurance_tier: AssuranceTier::ConfidentialCpu,
            backend: BackendKind::LlamaCpp,
            fips_tls_active: false,
            kv_offload: KvOffloadMode::Disabled,
            hardware_tee: HardwareTeeState::CpuOnly,
            weight_verification: WeightVerificationMode::RamOnlyUnsealed,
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
        cfg.weight_verification = WeightVerificationMode::MeasuredLocalDir;
        assert_eq!(
            validate_startup(&cfg),
            Err(GuardrailError::PinnedWeightsRequired)
        );

        cfg.weight_verification = WeightVerificationMode::PinnedLocalDir;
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
            weight_verification: WeightVerificationMode::RamOnlyUnsealed,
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
            weight_verification: WeightVerificationMode::MeasuredLocalDir,
            verified_weight_sha256: Some("not-a-sha256".to_string()),
        };
        assert_eq!(
            validate_startup(&cfg),
            Err(GuardrailError::InvalidWeightDigest)
        );
    }
}
