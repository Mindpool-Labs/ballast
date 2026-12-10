// SPDX-License-Identifier: Apache-2.0

//! OAGS grant admission: signature, audience, TTL, and effective-time window (Steps 1-4),
//! plus the per-request model and tier checks (Step 5).

use crate::ledger::LedgerKey;
use crate::ProxyState;
use ballast_core::schema::{parse_json_no_duplicate_keys, OagsInferenceGrantV1};
use ballast_crypto::receipt::{verify_grant_envelope, MAX_GRANT_ENVELOPE_BYTES};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use zeroize::Zeroizing;

/// Clock skew tolerated on both ends of the grant validity window.
pub const GRANT_WINDOW_SKEW_SECS: u64 = 30;

/// Reasons a grant or its request is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrantRejection {
    Malformed,
    UnknownIssuer,
    BadSignature,
    Revoked,
    AdmissionPaused,
    AudienceMismatch,
    TtlTooLong,
    OutsideWindow,
    ModelNotAllowed,
    TierTooLow,
}

impl GrantRejection {
    /// Returns `true` for authentication failures (`401`) rather than authorization failures (`403`)
    /// or fail-closed admission pauses (`503`).
    #[must_use]
    pub const fn is_authentication_failure(self) -> bool {
        !matches!(
            self,
            Self::ModelNotAllowed | Self::TierTooLow | Self::AdmissionPaused
        )
    }
}

/// A grant that passed Steps 1-4 at the time of admission.
///
/// The window, active policy generation, revocation status, and pause state are checked again
/// atomically when the budget is reserved, under the shared coordination lock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmittedGrant {
    pub grant: OagsInferenceGrantV1,
    pub policy_generation: u64,
    pub verifying_key: [u8; 32],
}

/// Verifies the `X-OAGS-Grant` envelope against the active issuer keyring, revocation set, and
/// this boot's audience.
///
/// The issuer is read from the payload only to pick the named issuer's trusted key list. The
/// signature must verify over the same bytes before any field is trusted.
///
/// # Errors
/// Returns the [`GrantRejection`] for the first failed check.
pub fn admit_grant(
    state: &ProxyState,
    envelope: &str,
    system_now: u64,
) -> Result<AdmittedGrant, GrantRejection> {
    if envelope.len() > MAX_GRANT_ENVELOPE_BYTES {
        return Err(GrantRejection::Malformed);
    }
    let snapshot = state
        .ledger
        .snapshot()
        .map_err(|_| GrantRejection::AdmissionPaused)?;
    if snapshot.admission_paused {
        return Err(GrantRejection::AdmissionPaused);
    }

    let payload_b64 = envelope
        .split('.')
        .next()
        .ok_or(GrantRejection::Malformed)?;
    let raw = Zeroizing::new(
        URL_SAFE_NO_PAD
            .decode(payload_b64)
            .map_err(|_| GrantRejection::Malformed)?,
    );
    let grant: OagsInferenceGrantV1 =
        parse_json_no_duplicate_keys(&raw).map_err(|_| GrantRejection::Malformed)?;
    grant
        .validate_fields()
        .map_err(|_| GrantRejection::Malformed)?;

    let issuer_keys = snapshot
        .issuer_keyring
        .keys_for(&grant.issuer_id)
        .ok_or(GrantRejection::UnknownIssuer)?;
    let mut matched_key: Option<[u8; 32]> = None;
    for candidate in issuer_keys {
        if let Ok(verified) = verify_grant_envelope(candidate, envelope).map(Zeroizing::new) {
            if verified.as_slice() == raw.as_slice() {
                matched_key = Some(*candidate);
                break;
            }
        }
    }
    let verifying_key = matched_key.ok_or(GrantRejection::BadSignature)?;

    let ledger_key = LedgerKey {
        issuer_id: grant.issuer_id.clone(),
        grant_id: grant.grant_id.clone(),
    };
    if snapshot.revoked_grants.contains(&ledger_key) {
        return Err(GrantRejection::Revoked);
    }

    if grant.audience != state.audience {
        return Err(GrantRejection::AudienceMismatch);
    }
    let ttl = grant.expires_at_unix.saturating_sub(grant.not_before_unix);
    if ttl > state.max_grant_ttl_secs {
        return Err(GrantRejection::TtlTooLong);
    }

    let effective_now = state.clock.effective_now(system_now);
    let lower = grant.not_before_unix.saturating_sub(GRANT_WINDOW_SKEW_SECS);
    let upper = grant.expires_at_unix.saturating_add(GRANT_WINDOW_SKEW_SECS);
    if effective_now < lower || effective_now > upper {
        return Err(GrantRejection::OutsideWindow);
    }
    Ok(AdmittedGrant {
        grant,
        policy_generation: snapshot.generation,
        verifying_key,
    })
}

/// Checks the requested model (base model or configured `LoRA` adapter) and the instance
/// assurance tier against the grant (Step 5).
///
/// Returns `Ok(None)` for the base model or `Ok(Some(adapter_manifest_sha256))` for a
/// configured `LoRA` adapter.
///
/// # Errors
/// Returns [`GrantRejection::ModelNotAllowed`] or [`GrantRejection::TierTooLow`].
pub fn admit_model(
    state: &ProxyState,
    grant: &OagsInferenceGrantV1,
    model: &str,
) -> Result<Option<String>, GrantRejection> {
    let resolved = state
        .resolve_served_model(model)
        .ok_or(GrantRejection::ModelNotAllowed)?;
    if !grant.allowed_models.iter().any(|allowed| allowed == model) {
        return Err(GrantRejection::ModelNotAllowed);
    }
    if grant.min_assurance_tier > state.assurance_tier {
        return Err(GrantRejection::TierTooLow);
    }
    Ok(resolved.into_adapter_sha256())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::test_support::offline_state;
    use ballast_core::schema::GRANT_SCHEMA_VERSION;
    use ballast_core::BackendKind;
    use ballast_crypto::receipt::sign_grant_envelope;
    use std::error::Error;

    fn envelope(
        issuer: &ballast_crypto::receipt::Ed25519Keypair,
        audience: &str,
        nbf: u64,
        exp: u64,
    ) -> Result<String, Box<dyn Error>> {
        let raw = serde_json::to_vec(&serde_json::json!({
            "schema_version": GRANT_SCHEMA_VERSION,
            "grant_id": "grt_1",
            "tenant_id": "tenant-a",
            "issuer_id": "issuer-1",
            "audience": audience,
            "allowed_models": ["test-model"],
            "min_assurance_tier": "sovereign-local",
            "max_prompt_tokens": 4096,
            "max_completion_tokens": 512,
            "max_total_tokens_budget": 1000,
            "not_before_unix": nbf,
            "expires_at_unix": exp,
        }))?;
        Ok(sign_grant_envelope(issuer, &raw)?)
    }

    #[test]
    fn monotonic_clock_blocks_replay_after_wall_clock_rollback() -> Result<(), Box<dyn Error>> {
        let (state, issuer, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let t = state.boot_unix();
        let env = envelope(&issuer, state.audience(), t - 60, t + 100)?;
        assert!(admit_grant(&state, &env, t).is_ok());
        // Far past expiry plus skew: the grant is refused.
        assert_eq!(
            admit_grant(&state, &env, t + 200).err(),
            Some(GrantRejection::OutsideWindow)
        );
        // The wall clock rolls back. The effective time stays at the maximum seen, so replay fails.
        assert_eq!(
            admit_grant(&state, &env, t - 10_000).err(),
            Some(GrantRejection::OutsideWindow)
        );
        Ok(())
    }

    #[test]
    fn audience_issuer_and_ttl_checks_reject_before_window() -> Result<(), Box<dyn Error>> {
        let (state, issuer, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let t = state.boot_unix();
        let wrong_aud = envelope(&issuer, &"ff".repeat(32), t - 60, t + 100)?;
        assert_eq!(
            admit_grant(&state, &wrong_aud, t).err(),
            Some(GrantRejection::AudienceMismatch)
        );
        let long = envelope(&issuer, state.audience(), t, t + 90_000)?;
        assert_eq!(
            admit_grant(&state, &long, t).err(),
            Some(GrantRejection::TtlTooLong)
        );
        let other_key = ballast_crypto::receipt::Ed25519Keypair::generate()?;
        let forged = envelope(&other_key, state.audience(), t - 60, t + 100)?;
        assert_eq!(
            admit_grant(&state, &forged, t).err(),
            Some(GrantRejection::BadSignature)
        );
        assert_eq!(
            admit_grant(&state, "a.b.c", t).err(),
            Some(GrantRejection::Malformed)
        );
        Ok(())
    }

    #[test]
    fn failures_map_to_authentication_or_authorization() {
        assert!(GrantRejection::BadSignature.is_authentication_failure());
        assert!(!GrantRejection::ModelNotAllowed.is_authentication_failure());
        assert!(!GrantRejection::TierTooLow.is_authentication_failure());
    }
}
