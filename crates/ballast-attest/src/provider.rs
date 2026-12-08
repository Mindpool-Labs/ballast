// SPDX-License-Identifier: Apache-2.0

//! Hardware/software attestation providers and the crate-sealed [`VerifiedTee`] token.

use crate::AttestError;
use ballast_core::{AssuranceTier, HardwareTeeState};

/// Crate-sealed evidence token produced exclusively by an [`AttestationProvider`].
///
/// Private fields guarantee external crates cannot forge or downgrade hardware TEE state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedTee {
    tier: AssuranceTier,
    hardware_tee_label: &'static str,
    state: HardwareTeeState,
    quote_base64: Option<String>,
}

impl VerifiedTee {
    /// Constructs a crate-sealed [`VerifiedTee`] token.
    #[must_use]
    pub(crate) const fn new(
        tier: AssuranceTier,
        hardware_tee_label: &'static str,
        state: HardwareTeeState,
        quote_base64: Option<String>,
    ) -> Self {
        Self {
            tier,
            hardware_tee_label,
            state,
            quote_base64,
        }
    }

    /// Returns the wire `hardware_tee` label (`"none"`, `"configfs-tsm"`, `"gpu-cc"`, etc.).
    #[must_use]
    pub const fn hardware_tee_label(&self) -> &'static str {
        self.hardware_tee_label
    }

    /// Returns the honest [`AssuranceTier`] backed by this evidence.
    #[must_use]
    pub const fn tier(&self) -> AssuranceTier {
        self.tier
    }

    /// Returns the detected [`HardwareTeeState`].
    #[must_use]
    pub const fn state(&self) -> HardwareTeeState {
        self.state
    }

    /// Returns the optional base64-encoded hardware TEE quote.
    #[must_use]
    pub fn quote_base64(&self) -> Option<&str> {
        self.quote_base64.as_deref()
    }
}

/// Abstracts attestation evidence collection across sovereign-local and confidential TEE tiers.
pub trait AttestationProvider: Send + Sync {
    /// Returns the [`AssuranceTier`] implemented by this provider.
    fn tier(&self) -> AssuranceTier;

    /// Returns the canonical wire `hardware_tee` label for this provider.
    fn hardware_tee_label(&self) -> &'static str;

    /// Collects attestation evidence bound to the 64-byte `report_data` digest.
    ///
    /// # Errors
    /// Returns [`AttestError::HardwareTeeUnavailable`] when hardware TEE evidence cannot be
    /// collected or fails closed, or another [`AttestError`] on provider failure.
    fn collect_evidence(&self, report_data: &[u8; 64]) -> Result<VerifiedTee, AttestError>;
}

/// Phase 1 `sovereign-local` provider: software manifest verification with `hardware_tee: "none"`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SovereignLocalProvider;

impl AttestationProvider for SovereignLocalProvider {
    fn tier(&self) -> AssuranceTier {
        AssuranceTier::SovereignLocal
    }

    fn hardware_tee_label(&self) -> &'static str {
        "none"
    }

    fn collect_evidence(&self, _report_data: &[u8; 64]) -> Result<VerifiedTee, AttestError> {
        Ok(VerifiedTee::new(
            AssuranceTier::SovereignLocal,
            self.hardware_tee_label(),
            HardwareTeeState::None,
            None,
        ))
    }
}

/// Phase 2 `confidential-cpu` stub (`configfs-tsm` SEV-SNP/TDX) that always fails closed in Phase 1.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConfigfsTsmStubProvider;

impl AttestationProvider for ConfigfsTsmStubProvider {
    fn tier(&self) -> AssuranceTier {
        AssuranceTier::ConfidentialCpu
    }

    fn hardware_tee_label(&self) -> &'static str {
        "configfs-tsm"
    }

    fn collect_evidence(&self, _report_data: &[u8; 64]) -> Result<VerifiedTee, AttestError> {
        Err(AttestError::HardwareTeeUnavailable)
    }
}

/// Phase 2 `confidential-gpu` stub (`gpu-cc`) that always fails closed in Phase 1.
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuCcStubProvider;

impl AttestationProvider for GpuCcStubProvider {
    fn tier(&self) -> AssuranceTier {
        AssuranceTier::ConfidentialGpu
    }

    fn hardware_tee_label(&self) -> &'static str {
        "gpu-cc"
    }

    fn collect_evidence(&self, _report_data: &[u8; 64]) -> Result<VerifiedTee, AttestError> {
        Err(AttestError::HardwareTeeUnavailable)
    }
}
