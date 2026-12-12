// SPDX-License-Identifier: Apache-2.0

//! Atomic `SIGHUP` credential and policy reload: multi-key OAGS issuer keyring,
//! local grant revocation list, and same-key TLS leaf certificate renewal.

use crate::ledger::LedgerKey;
use crate::ProxyState;
use ballast_core::schema::parse_json_no_duplicate_keys;
use ballast_crypto::{
    constant_time_eq, parse_strict_ed25519_verifying_key_base64, read_private_0600_file_zeroizing,
    validate_ed25519_verifying_key_bytes, CryptoError, StagedTlsCert,
};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Expected `schema_version` for `--oags-issuer-keys-file`.
pub const ISSUER_KEYRING_SCHEMA_VERSION: &str = "ballast.oags-issuer-keyring.v1";
/// Expected `schema_version` for `--revoked-grants-file`.
pub const REVOCATIONS_SCHEMA_VERSION: &str = "ballast.oags-revocations.v1";
/// Maximum byte size of `--oags-issuer-keys-file` (`64 KiB`).
pub const MAX_ISSUER_KEYRING_FILE_BYTES: usize = 64 * 1024;
/// Maximum byte size of `--revoked-grants-file` (`8 MiB`).
pub const MAX_REVOCATIONS_FILE_BYTES: usize = 8 * 1024 * 1024;
/// Maximum number of issuers allowed in an issuer keyring.
pub const MAX_ISSUERS: usize = 64;
/// Maximum number of Ed25519 verifying keys allowed per issuer.
pub const MAX_KEYS_PER_ISSUER: usize = 8;
/// Maximum number of entries allowed in a revocation list.
pub const MAX_REVOKED_GRANTS: usize = 100_000;
const MAX_ID_BYTES: usize = 128;

/// Content-free error reported when loading or reloading credentials, revocations, or TLS material.
///
/// Messages and codes are fixed static identifiers and never expose keys, paths, or grant IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ReloadError {
    #[error("tls_reload_io_failed")]
    TlsIo,
    #[error("tls_reload_invalid_pem")]
    TlsInvalidPem,
    #[error("tls_reload_spki_mismatch")]
    TlsSpkiMismatch,
    #[error("tls_reload_config_rejected")]
    TlsConfig,
    #[error("keyring_io_failed")]
    KeyringIo,
    #[error("keyring_invalid_json")]
    KeyringInvalidJson,
    #[error("keyring_invalid_schema")]
    KeyringInvalidSchema,
    #[error("keyring_bounds_exceeded")]
    KeyringBounds,
    #[error("keyring_invalid_issuer_id")]
    KeyringInvalidIssuerId,
    #[error("keyring_duplicate_issuer_id")]
    KeyringDuplicateIssuerId,
    #[error("keyring_invalid_key")]
    KeyringInvalidKey,
    #[error("keyring_duplicate_key")]
    KeyringDuplicateKey,
    #[error("revocations_io_failed")]
    RevocationsIo,
    #[error("revocations_invalid_json")]
    RevocationsInvalidJson,
    #[error("revocations_invalid_schema")]
    RevocationsInvalidSchema,
    #[error("revocations_bounds_exceeded")]
    RevocationsBounds,
    #[error("revocations_invalid_entry")]
    RevocationsInvalidEntry,
    #[error("reload_lock_poisoned")]
    LockPoisoned,
    #[error("policy_generation_overflow")]
    GenerationOverflow,
    #[error("reload_worker_failed")]
    WorkerFailed,
}

impl ReloadError {
    /// Returns the fixed static diagnostic error code for structured operational logs.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::TlsIo => "tls_reload_io_failed",
            Self::TlsInvalidPem => "tls_reload_invalid_pem",
            Self::TlsSpkiMismatch => "tls_reload_spki_mismatch",
            Self::TlsConfig => "tls_reload_config_rejected",
            Self::KeyringIo => "keyring_io_failed",
            Self::KeyringInvalidJson => "keyring_invalid_json",
            Self::KeyringInvalidSchema => "keyring_invalid_schema",
            Self::KeyringBounds => "keyring_bounds_exceeded",
            Self::KeyringInvalidIssuerId => "keyring_invalid_issuer_id",
            Self::KeyringDuplicateIssuerId => "keyring_duplicate_issuer_id",
            Self::KeyringInvalidKey => "keyring_invalid_key",
            Self::KeyringDuplicateKey => "keyring_duplicate_key",
            Self::RevocationsIo => "revocations_io_failed",
            Self::RevocationsInvalidJson => "revocations_invalid_json",
            Self::RevocationsInvalidSchema => "revocations_invalid_schema",
            Self::RevocationsBounds => "revocations_bounds_exceeded",
            Self::RevocationsInvalidEntry => "revocations_invalid_entry",
            Self::LockPoisoned => "reload_lock_poisoned",
            Self::GenerationOverflow => "policy_generation_overflow",
            Self::WorkerFailed => "reload_worker_failed",
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct IssuerKeyringFileV1 {
    schema_version: String,
    issuers: Vec<IssuerEntryV1>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct IssuerEntryV1 {
    issuer_id: String,
    verifying_keys_base64: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RevocationsFileV1 {
    schema_version: String,
    revoked: Vec<RevokedGrantEntryV1>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RevokedGrantEntryV1 {
    issuer_id: String,
    grant_id: String,
}

/// Bounded multi-key OAGS issuer keyring mapping `issuer_id` to `1..=8` Ed25519 verifying keys.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IssuerKeyring {
    issuers: HashMap<String, Vec<[u8; 32]>>,
}

impl IssuerKeyring {
    /// Builds a keyring from the legacy single-key-per-issuer boot map, applying identical
    /// issuer-ID, Ed25519 key validity, and cross-issuer uniqueness checks as keyring files.
    ///
    /// # Errors
    /// Returns [`ReloadError`] if `map` violates bounds, `issuer_id` format, Ed25519 key checks,
    /// or contains duplicate verifying keys across issuers.
    pub fn from_legacy_map(map: &HashMap<String, [u8; 32]>) -> Result<Self, ReloadError> {
        if map.is_empty() || map.len() > MAX_ISSUERS {
            return Err(ReloadError::KeyringBounds);
        }
        let mut issuers = HashMap::with_capacity(map.len());
        let mut seen_keys: HashSet<[u8; 32]> = HashSet::with_capacity(map.len());
        for (issuer_id, key) in map {
            if !is_valid_issuer_id(issuer_id) {
                return Err(ReloadError::KeyringInvalidIssuerId);
            }
            validate_ed25519_verifying_key_bytes(key)
                .map_err(|_| ReloadError::KeyringInvalidKey)?;
            if !seen_keys.insert(*key) {
                return Err(ReloadError::KeyringDuplicateKey);
            }
            issuers.insert(issuer_id.clone(), vec![*key]);
        }
        Ok(Self { issuers })
    }

    /// Reads and validates an issuer keyring JSON file (`0o600`, regular non-symlink, `<= 64 KiB`).
    ///
    /// # Errors
    /// Returns [`ReloadError`] if file checks, JSON parsing, bounds, or key validation fail.
    pub fn load_from_file(path: &Path) -> Result<Self, ReloadError> {
        let bytes = read_private_0600_file_zeroizing(path, MAX_ISSUER_KEYRING_FILE_BYTES)
            .map_err(|_| ReloadError::KeyringIo)?;
        Self::from_json_bytes(&bytes)
    }

    /// Parses and validates an issuer keyring from JSON bytes.
    ///
    /// # Errors
    /// Returns [`ReloadError`] if bounds, schema version, duplicate keys, or Ed25519 key checks fail.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, ReloadError> {
        if bytes.len() > MAX_ISSUER_KEYRING_FILE_BYTES {
            return Err(ReloadError::KeyringBounds);
        }
        let parsed: IssuerKeyringFileV1 =
            parse_json_no_duplicate_keys(bytes).map_err(|_| ReloadError::KeyringInvalidJson)?;
        if parsed.schema_version != ISSUER_KEYRING_SCHEMA_VERSION {
            return Err(ReloadError::KeyringInvalidSchema);
        }
        if parsed.issuers.is_empty() || parsed.issuers.len() > MAX_ISSUERS {
            return Err(ReloadError::KeyringBounds);
        }

        let mut issuers = HashMap::with_capacity(parsed.issuers.len());
        let mut seen_keys: HashSet<[u8; 32]> = HashSet::new();
        for entry in parsed.issuers {
            if !is_valid_issuer_id(&entry.issuer_id) {
                return Err(ReloadError::KeyringInvalidIssuerId);
            }
            if issuers.contains_key(&entry.issuer_id) {
                return Err(ReloadError::KeyringDuplicateIssuerId);
            }
            if entry.verifying_keys_base64.is_empty()
                || entry.verifying_keys_base64.len() > MAX_KEYS_PER_ISSUER
            {
                return Err(ReloadError::KeyringBounds);
            }
            let mut keys = Vec::with_capacity(entry.verifying_keys_base64.len());
            for encoded in entry.verifying_keys_base64 {
                let key = parse_strict_ed25519_verifying_key_base64(&encoded)
                    .map_err(|_| ReloadError::KeyringInvalidKey)?;
                if !seen_keys.insert(key) {
                    return Err(ReloadError::KeyringDuplicateKey);
                }
                keys.push(key);
            }
            issuers.insert(entry.issuer_id, keys);
        }

        Ok(Self { issuers })
    }

    /// Returns `true` when no issuers are configured.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.issuers.is_empty()
    }

    /// Returns the active verifying keys for `issuer_id`, if trusted.
    #[must_use]
    pub fn keys_for(&self, issuer_id: &str) -> Option<&[[u8; 32]]> {
        self.issuers.get(issuer_id).map(Vec::as_slice)
    }

    /// Returns `true` when `issuer_id` is trusted and currently includes `key`.
    #[must_use]
    pub fn contains_key(&self, issuer_id: &str, key: &[u8; 32]) -> bool {
        self.keys_for(issuer_id).is_some_and(|keys| {
            keys.iter()
                .any(|candidate| constant_time_eq(candidate, key))
        })
    }
}

/// Bounded set of locally revoked `(issuer_id, grant_id)` pairs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RevocationSet {
    revoked: HashSet<LedgerKey>,
}

impl RevocationSet {
    /// Reads and validates a grant revocation JSON file (`0o600`, regular non-symlink, `<= 8 MiB`).
    ///
    /// # Errors
    /// Returns [`ReloadError`] if file checks, JSON parsing, bounds, or entry validation fail.
    pub fn load_from_file(path: &Path) -> Result<Self, ReloadError> {
        let bytes = read_private_0600_file_zeroizing(path, MAX_REVOCATIONS_FILE_BYTES)
            .map_err(|_| ReloadError::RevocationsIo)?;
        Self::from_json_bytes(&bytes)
    }

    /// Parses and validates a revocation list from JSON bytes.
    ///
    /// # Errors
    /// Returns [`ReloadError`] if bounds, schema version, or entry fields fail validation.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, ReloadError> {
        if bytes.len() > MAX_REVOCATIONS_FILE_BYTES {
            return Err(ReloadError::RevocationsBounds);
        }
        let parsed: RevocationsFileV1 =
            parse_json_no_duplicate_keys(bytes).map_err(|_| ReloadError::RevocationsInvalidJson)?;
        if parsed.schema_version != REVOCATIONS_SCHEMA_VERSION {
            return Err(ReloadError::RevocationsInvalidSchema);
        }
        if parsed.revoked.len() > MAX_REVOKED_GRANTS {
            return Err(ReloadError::RevocationsBounds);
        }
        let mut revoked = HashSet::with_capacity(parsed.revoked.len());
        for entry in parsed.revoked {
            if !is_valid_issuer_id(&entry.issuer_id) || !is_valid_grant_id(&entry.grant_id) {
                return Err(ReloadError::RevocationsInvalidEntry);
            }
            revoked.insert(LedgerKey {
                issuer_id: entry.issuer_id,
                grant_id: entry.grant_id,
            });
        }
        Ok(Self { revoked })
    }

    /// Returns `true` if `(issuer_id, grant_id)` is revoked.
    #[must_use]
    pub fn contains(&self, key: &LedgerKey) -> bool {
        self.revoked.contains(key)
    }

    /// Returns the number of unique revoked grants.
    #[must_use]
    pub fn len(&self) -> usize {
        self.revoked.len()
    }

    /// Returns `true` when no grants are revoked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.revoked.is_empty()
    }
}

/// Immutable per-generation policy snapshot coordinated atomically with [`crate::ledger::OagsLedger`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PolicySnapshot {
    pub generation: u64,
    pub issuer_keyring: IssuerKeyring,
    pub revoked_grants: RevocationSet,
    pub admission_paused: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct ReloadSources {
    pub tls_cert_path: Option<PathBuf>,
    pub tls_key_path: Option<PathBuf>,
    pub oags_issuer_keys_file: Option<PathBuf>,
    pub revoked_grants_file: Option<PathBuf>,
    pub fail_closed_on_reload_error: bool,
}

/// Validates and atomically applies a `SIGHUP` reload of TLS certs, issuer keyring, and revocations.
///
/// Serializes all complete reload attempts under `state.reload_lock` while keeping file I/O outside
/// the shared policy/ledger coordination lock. On any staging error, nothing is published; if
/// `fail_closed_on_reload_error` is enabled, `policy_generation` advances and `admission_paused`
/// becomes `true`.
///
/// # Errors
/// Returns [`ReloadError`] if any configured input fails validation or file I/O.
pub fn reload_from_disk(state: &ProxyState) -> Result<u64, ReloadError> {
    reload_from_disk_with_hook(state, || {})
}

fn reload_from_disk_with_hook(
    state: &ProxyState,
    after_stage_hook: impl FnOnce(),
) -> Result<u64, ReloadError> {
    let Ok(_reload_guard) = state.reload_lock.lock() else {
        handle_reload_failure(state, ReloadError::LockPoisoned);
        return Err(ReloadError::LockPoisoned);
    };
    let staged = stage_all(state);
    after_stage_hook();
    match staged {
        Ok((staged_tls, staged_keyring, staged_revocations, trust)) => {
            let commit_result =
                state
                    .ledger
                    .commit_reload(staged_keyring, staged_revocations, || {
                        let mut current =
                            state.trust.write().map_err(|_| ReloadError::LockPoisoned)?;
                        let epoch = current.0.checked_add(1).ok_or(ReloadError::TlsConfig)?;
                        if let Some(cert_key) = staged_tls {
                            state
                                .tls
                                .resolver()
                                .swap(cert_key)
                                .map_err(|err| map_tls_error(&err))?;
                        }
                        if let Some(tls) = trust {
                            *current = (
                                epoch,
                                tls.with_http2(state.tls.http2_enabled()).config().clone(),
                            );
                            state.shutdown.send_modify(|v| v.0 = epoch);
                        }
                        Ok(())
                    });
            match commit_result {
                Ok(generation) => {
                    state.metrics.record_reload_ok(generation);
                    tracing::info!(
                        policy_generation = generation,
                        "configuration reload committed"
                    );
                    Ok(generation)
                }
                Err(err) => {
                    handle_reload_failure(state, err);
                    Err(err)
                }
            }
        }
        Err(err) => {
            handle_reload_failure(state, err);
            Err(err)
        }
    }
}

pub(crate) fn record_worker_failure(state: &ProxyState) {
    let _guard = state.reload_lock.lock();
    handle_reload_failure(state, ReloadError::WorkerFailed);
}

type StagedReload = (
    Option<StagedTlsCert>,
    Option<IssuerKeyring>,
    RevocationSet,
    Option<ballast_crypto::tls::TlsServerConfig>,
);

fn stage_all(state: &ProxyState) -> Result<StagedReload, ReloadError> {
    let sources = &state.reload_sources;
    let staged_tls = match (
        sources.tls_cert_path.as_deref(),
        sources.tls_key_path.as_deref(),
    ) {
        (Some(cert_path), Some(key_path)) => Some(
            state
                .tls
                .resolver()
                .stage_tls_reload(cert_path, key_path)
                .map_err(|err| map_tls_error(&err))?,
        ),
        (None, None) => None,
        _ => return Err(ReloadError::TlsConfig),
    };

    let staged_keyring = match sources.oags_issuer_keys_file.as_deref() {
        Some(path) => Some(IssuerKeyring::load_from_file(path)?),
        None => None,
    };

    let staged_revocations = match sources.revoked_grants_file.as_deref() {
        Some(path) => RevocationSet::load_from_file(path)?,
        None => RevocationSet::default(),
    };

    let trust = state
        .client_ca
        .as_deref()
        .map(|ca| {
            ballast_crypto::tls::server_config_with_client_trust(
                state.tls.resolver().clone(),
                state.tls.fips_active(),
                state.tls.pq_policy(),
                Some(ca),
                state.client_crl.as_deref(),
            )
        })
        .transpose()
        .map_err(|_| ReloadError::TlsConfig)?;
    Ok((staged_tls, staged_keyring, staged_revocations, trust))
}

fn handle_reload_failure(state: &ProxyState, err: ReloadError) {
    if state.reload_sources.fail_closed_on_reload_error {
        if let Ok(generation) = state.ledger.pause_admission() {
            state.metrics.record_reload_error(generation, true);
            tracing::error!(
                error_code = err.code(),
                policy_generation = generation,
                admission_paused = true,
                "configuration reload failed; admissions paused"
            );
        } else {
            state.metrics.record_reload_error_poisoned();
            tracing::error!(
                error_code = err.code(),
                admission_paused = true,
                "configuration reload failed; coordination lock unavailable"
            );
        }
    } else if let Ok((generation, paused)) = state.ledger.policy_status() {
        state.metrics.record_reload_error(generation, paused);
        tracing::error!(
            error_code = err.code(),
            policy_generation = generation,
            admission_paused = paused,
            "configuration reload failed; active generation retained"
        );
    } else {
        state.metrics.record_reload_error_poisoned();
        tracing::error!(
            error_code = err.code(),
            admission_paused = true,
            "configuration reload failed; coordination lock unavailable"
        );
    }
}

fn map_tls_error(err: &CryptoError) -> ReloadError {
    match err {
        CryptoError::TlsSpkiMismatch => ReloadError::TlsSpkiMismatch,
        CryptoError::InvalidPem(_) | CryptoError::Certificate(_) => ReloadError::TlsInvalidPem,
        CryptoError::Io(_) | CryptoError::PrivateFile(_) | CryptoError::UnsupportedPlatform => {
            ReloadError::TlsIo
        }
        _ => ReloadError::TlsConfig,
    }
}

fn is_valid_issuer_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_ID_BYTES
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
}

fn is_valid_grant_id(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_ID_BYTES && !value.chars().any(char::is_control)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grant::{admit_grant, GrantRejection};
    use crate::ledger::LedgerError;
    use crate::state::test_support::offline_state;
    use ballast_core::schema::GRANT_SCHEMA_VERSION;
    use ballast_core::BackendKind;
    use ballast_crypto::receipt::{sign_grant_envelope, Ed25519Keypair};
    use base64::engine::general_purpose::STANDARD;
    use base64::Engine as _;
    use serde_json::json;
    use std::error::Error;
    use std::os::unix::fs::PermissionsExt;

    fn write_0600(path: &Path, bytes: &[u8]) -> Result<(), Box<dyn Error>> {
        std::fs::write(path, bytes)?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        Ok(())
    }

    fn sign_grant(
        issuer_kp: &Ed25519Keypair,
        issuer_id: &str,
        grant_id: &str,
        audience: &str,
        now: u64,
    ) -> Result<String, Box<dyn Error>> {
        let raw = serde_json::to_vec(&json!({
            "schema_version": GRANT_SCHEMA_VERSION,
            "grant_id": grant_id,
            "tenant_id": "tenant-a",
            "issuer_id": issuer_id,
            "audience": audience,
            "allowed_models": ["test-model"],
            "min_assurance_tier": "sovereign-local",
            "max_prompt_tokens": 4096,
            "max_completion_tokens": 512,
            "max_total_tokens_budget": 1000,
            "not_before_unix": now.saturating_sub(60),
            "expires_at_unix": now.saturating_add(600),
        }))?;
        Ok(sign_grant_envelope(issuer_kp, &raw)?)
    }

    #[test]
    fn keyring_rejects_duplicate_keys_within_and_across_issuers_and_enforces_bounds(
    ) -> Result<(), Box<dyn Error>> {
        let k1 = Ed25519Keypair::generate()?;
        let k2 = Ed25519Keypair::generate()?;

        // Duplicate within one issuer.
        let dup_within = serde_json::to_vec(&json!({
            "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
            "issuers": [{
                "issuer_id": "issuer:a",
                "verifying_keys_base64": [k1.verifying_key_base64(), k1.verifying_key_base64()]
            }]
        }))?;
        assert_eq!(
            IssuerKeyring::from_json_bytes(&dup_within).err(),
            Some(ReloadError::KeyringDuplicateKey)
        );

        // Duplicate across distinct issuers.
        let dup_across = serde_json::to_vec(&json!({
            "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
            "issuers": [
                {
                    "issuer_id": "issuer-a",
                    "verifying_keys_base64": [k1.verifying_key_base64()]
                },
                {
                    "issuer_id": "issuer-b",
                    "verifying_keys_base64": [k2.verifying_key_base64(), k1.verifying_key_base64()]
                }
            ]
        }))?;
        assert_eq!(
            IssuerKeyring::from_json_bytes(&dup_across).err(),
            Some(ReloadError::KeyringDuplicateKey)
        );

        // > 8 keys per issuer rejected.
        let mut nine_keys = Vec::with_capacity(9);
        for _ in 0..9 {
            nine_keys.push(Ed25519Keypair::generate()?.verifying_key_base64());
        }
        let too_many_keys = serde_json::to_vec(&json!({
            "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
            "issuers": [{ "issuer_id": "issuer-a", "verifying_keys_base64": nine_keys }]
        }))?;
        assert_eq!(
            IssuerKeyring::from_json_bytes(&too_many_keys).err(),
            Some(ReloadError::KeyringBounds)
        );

        // > 64 issuers rejected.
        let mut many_issuers = Vec::with_capacity(65);
        for idx in 0..65 {
            many_issuers.push(json!({
                "issuer_id": format!("issuer-{idx}"),
                "verifying_keys_base64": [Ed25519Keypair::generate()?.verifying_key_base64()]
            }));
        }
        let too_many_issuers = serde_json::to_vec(&json!({
            "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
            "issuers": many_issuers
        }))?;
        assert_eq!(
            IssuerKeyring::from_json_bytes(&too_many_issuers).err(),
            Some(ReloadError::KeyringBounds)
        );

        // Weak zero key rejected.
        let weak = serde_json::to_vec(&json!({
            "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
            "issuers": [{
                "issuer_id": "issuer-a",
                "verifying_keys_base64": [STANDARD.encode([0u8; 32])]
            }]
        }))?;
        assert_eq!(
            IssuerKeyring::from_json_bytes(&weak).err(),
            Some(ReloadError::KeyringInvalidKey)
        );
        Ok(())
    }

    #[test]
    fn keyring_rejects_duplicate_json_keys_unknown_fields_and_invalid_ids(
    ) -> Result<(), Box<dyn Error>> {
        let k1 = Ed25519Keypair::generate()?;

        // Duplicate JSON keys rejected.
        let dup_json_key = format!(
            "{{\"schema_version\":\"{ISSUER_KEYRING_SCHEMA_VERSION}\",\"schema_version\":\"{ISSUER_KEYRING_SCHEMA_VERSION}\",\"issuers\":[]}}"
        );
        assert_eq!(
            IssuerKeyring::from_json_bytes(dup_json_key.as_bytes()).err(),
            Some(ReloadError::KeyringInvalidJson)
        );

        // Unknown fields rejected.
        let unknown_field = serde_json::to_vec(&json!({
            "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
            "extra": true,
            "issuers": [{
                "issuer_id": "issuer-a",
                "verifying_keys_base64": [k1.verifying_key_base64()]
            }]
        }))?;
        assert_eq!(
            IssuerKeyring::from_json_bytes(&unknown_field).err(),
            Some(ReloadError::KeyringInvalidJson)
        );

        // Invalid issuer_id rejected; valid colon-containing issuer_id accepted.
        let bad_id = serde_json::to_vec(&json!({
            "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
            "issuers": [{
                "issuer_id": "bad/issuer",
                "verifying_keys_base64": [k1.verifying_key_base64()]
            }]
        }))?;
        assert_eq!(
            IssuerKeyring::from_json_bytes(&bad_id).err(),
            Some(ReloadError::KeyringInvalidIssuerId)
        );

        let good_id = serde_json::to_vec(&json!({
            "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
            "issuers": [{
                "issuer_id": "urn:oags:prod-1",
                "verifying_keys_base64": [k1.verifying_key_base64()]
            }]
        }))?;
        let parsed = IssuerKeyring::from_json_bytes(&good_id)?;
        assert!(parsed.contains_key("urn:oags:prod-1", &k1.verifying_key_bytes()));
        Ok(())
    }

    #[test]
    fn revocations_enforce_schema_bounds_and_permissions() -> Result<(), Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let rev_path = dir.path().join("revoked.json");
        let valid = serde_json::to_vec(&json!({
            "schema_version": REVOCATIONS_SCHEMA_VERSION,
            "revoked": [{ "issuer_id": "oags-prod", "grant_id": "grt_1" }]
        }))?;
        std::fs::write(&rev_path, &valid)?;
        std::fs::set_permissions(&rev_path, std::fs::Permissions::from_mode(0o644))?;
        assert_eq!(
            RevocationSet::load_from_file(&rev_path).err(),
            Some(ReloadError::RevocationsIo)
        );

        std::fs::set_permissions(&rev_path, std::fs::Permissions::from_mode(0o600))?;
        let loaded = RevocationSet::load_from_file(&rev_path)?;
        assert_eq!(loaded.len(), 1);
        assert!(loaded.contains(&LedgerKey {
            issuer_id: "oags-prod".to_owned(),
            grant_id: "grt_1".to_owned(),
        }));
        Ok(())
    }

    #[test]
    fn multi_key_rollover_atomic_reload_and_check_to_use_revocation() -> Result<(), Box<dyn Error>>
    {
        let dir = tempfile::tempdir()?;
        let keys_path = dir.path().join("issuer-keys.json");
        let rev_path = dir.path().join("revoked.json");

        let k1 = Ed25519Keypair::generate()?;
        let k2 = Ed25519Keypair::generate()?;

        write_0600(
            &keys_path,
            &serde_json::to_vec(&json!({
                "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
                "issuers": [{
                    "issuer_id": "oags-prod",
                    "verifying_keys_base64": [k1.verifying_key_base64()]
                }]
            }))?,
        )?;
        write_0600(
            &rev_path,
            &serde_json::to_vec(&json!({
                "schema_version": REVOCATIONS_SCHEMA_VERSION,
                "revoked": []
            }))?,
        )?;

        let (state, _legacy_issuer, _w) = offline_state(BackendKind::Vllm, |cfg| {
            cfg.trusted_issuers.clear();
            cfg.oags_issuer_keys_file = Some(keys_path.clone());
            cfg.revoked_grants_file = Some(rev_path.clone());
        })?;

        let now = state.boot_unix();
        let g1_k1 = sign_grant(&k1, "oags-prod", "grt_1", state.audience(), now)?;
        let g2_k2 = sign_grant(&k2, "oags-prod", "grt_2", state.audience(), now)?;
        let g_unknown = sign_grant(&k1, "unknown-issuer", "grt_u", state.audience(), now)?;

        assert!(admit_grant(&state, &g1_k1, now).is_ok());
        assert_eq!(
            admit_grant(&state, &g2_k2, now).err(),
            Some(GrantRejection::BadSignature)
        );
        assert_eq!(
            admit_grant(&state, &g_unknown, now).err(),
            Some(GrantRejection::UnknownIssuer)
        );

        // Stage 1 rollover: [k1, k2] both accepted.
        write_0600(
            &keys_path,
            &serde_json::to_vec(&json!({
                "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
                "issuers": [{
                    "issuer_id": "oags-prod",
                    "verifying_keys_base64": [k1.verifying_key_base64(), k2.verifying_key_base64()]
                }]
            }))?,
        )?;
        assert_eq!(state.reload_policy_and_tls()?, 1);
        assert!(admit_grant(&state, &g1_k1, now).is_ok());
        assert!(admit_grant(&state, &g2_k2, now).is_ok());
        Ok(())
    }

    #[test]
    fn check_to_use_revocation_key_retirement_and_atomic_reload_failure(
    ) -> Result<(), Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let keys_path = dir.path().join("issuer-keys.json");
        let rev_path = dir.path().join("revoked.json");

        let k1 = Ed25519Keypair::generate()?;
        let k2 = Ed25519Keypair::generate()?;
        write_0600(
            &keys_path,
            &serde_json::to_vec(&json!({
                "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
                "issuers": [{
                    "issuer_id": "oags-prod",
                    "verifying_keys_base64": [k1.verifying_key_base64(), k2.verifying_key_base64()]
                }]
            }))?,
        )?;
        write_0600(
            &rev_path,
            &serde_json::to_vec(&json!({
                "schema_version": REVOCATIONS_SCHEMA_VERSION,
                "revoked": []
            }))?,
        )?;

        let (state, _legacy_issuer, _w) = offline_state(BackendKind::Vllm, |cfg| {
            cfg.trusted_issuers.clear();
            cfg.oags_issuer_keys_file = Some(keys_path.clone());
            cfg.revoked_grants_file = Some(rev_path.clone());
        })?;
        let now = state.boot_unix();
        let g1_k1 = sign_grant(&k1, "oags-prod", "grt_1", state.audience(), now)?;
        let g2_k2 = sign_grant(&k2, "oags-prod", "grt_2", state.audience(), now)?;

        // Check-to-use test: admit g1_k1 at generation 0, pause before OagsLedger::reserve_checked,
        // reload with grt_1 revoked (generation 1), then resume reserve_checked -> PolicyRevoked!
        let admitted_before_reload =
            admit_grant(&state, &g1_k1, now).map_err(|err| format!("{err:?}"))?;
        assert_eq!(admitted_before_reload.policy_generation, 0);

        write_0600(
            &rev_path,
            &serde_json::to_vec(&json!({
                "schema_version": REVOCATIONS_SCHEMA_VERSION,
                "revoked": [{ "issuer_id": "oags-prod", "grant_id": "grt_1" }]
            }))?,
        )?;
        assert_eq!(state.reload_policy_and_tls()?, 1);

        let key1 = LedgerKey {
            issuer_id: "oags-prod".to_owned(),
            grant_id: "grt_1".to_owned(),
        };
        let reserve_res = state.ledger.reserve_checked(
            &key1,
            100,
            admitted_before_reload.grant.max_total_tokens_budget,
            admitted_before_reload.grant.expires_at_unix,
            &state.clock,
            now,
            admitted_before_reload.policy_generation,
            &admitted_before_reload.verifying_key,
        );
        assert_eq!(reserve_res, Err(LedgerError::PolicyRevoked));
        assert_eq!(state.ledger.spent(&key1), None);
        assert_eq!(
            admit_grant(&state, &g1_k1, now).err(),
            Some(GrantRejection::Revoked)
        );

        // Check-to-use test for signing key retirement: admit g2_k2 at generation 1,
        // retire k2 -> [k1] at generation 2, then reserve_checked -> PolicyRevoked!
        let admitted_k2 = admit_grant(&state, &g2_k2, now).map_err(|err| format!("{err:?}"))?;
        write_0600(
            &keys_path,
            &serde_json::to_vec(&json!({
                "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
                "issuers": [{
                    "issuer_id": "oags-prod",
                    "verifying_keys_base64": [k1.verifying_key_base64()]
                }]
            }))?,
        )?;
        write_0600(
            &rev_path,
            &serde_json::to_vec(&json!({
                "schema_version": REVOCATIONS_SCHEMA_VERSION,
                "revoked": []
            }))?,
        )?;
        assert_eq!(state.reload_policy_and_tls()?, 2);
        let key2 = LedgerKey {
            issuer_id: "oags-prod".to_owned(),
            grant_id: "grt_2".to_owned(),
        };
        let reserve_k2 = state.ledger.reserve_checked(
            &key2,
            100,
            admitted_k2.grant.max_total_tokens_budget,
            admitted_k2.grant.expires_at_unix,
            &state.clock,
            now,
            admitted_k2.policy_generation,
            &admitted_k2.verifying_key,
        );
        assert_eq!(reserve_k2, Err(LedgerError::PolicyRevoked));
        assert_eq!(
            admit_grant(&state, &g2_k2, now).err(),
            Some(GrantRejection::BadSignature)
        );
        Ok(())
    }

    #[test]
    fn atomic_reload_failure_publishes_nothing() -> Result<(), Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let keys_path = dir.path().join("issuer-keys.json");
        let rev_path = dir.path().join("revoked.json");
        let k1 = Ed25519Keypair::generate()?;
        let k2 = Ed25519Keypair::generate()?;
        write_0600(
            &keys_path,
            &serde_json::to_vec(&json!({
                "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
                "issuers": [{
                    "issuer_id": "oags-prod",
                    "verifying_keys_base64": [k1.verifying_key_base64()]
                }]
            }))?,
        )?;
        write_0600(
            &rev_path,
            &serde_json::to_vec(&json!({
                "schema_version": REVOCATIONS_SCHEMA_VERSION,
                "revoked": []
            }))?,
        )?;
        let (state, _legacy_issuer, _w) = offline_state(BackendKind::Vllm, |cfg| {
            cfg.trusted_issuers.clear();
            cfg.oags_issuer_keys_file = Some(keys_path.clone());
            cfg.revoked_grants_file = Some(rev_path.clone());
        })?;
        let now = state.boot_unix();
        let g1_k1 = sign_grant(&k1, "oags-prod", "grt_1", state.audience(), now)?;
        let g2_k2 = sign_grant(&k2, "oags-prod", "grt_2", state.audience(), now)?;

        // Atomic all-or-nothing failure: update keyring to k2 ONLY, but delete revocations file.
        // Reload must fail and NOT publish k2!
        write_0600(
            &keys_path,
            &serde_json::to_vec(&json!({
                "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
                "issuers": [{
                    "issuer_id": "oags-prod",
                    "verifying_keys_base64": [k2.verifying_key_base64()]
                }]
            }))?,
        )?;
        std::fs::remove_file(&rev_path)?;
        assert_eq!(
            state.reload_policy_and_tls().err(),
            Some(ReloadError::RevocationsIo)
        );
        assert_eq!(state.policy_generation(), 0);
        // k1 is still active and k2 is still rejected.
        assert!(admit_grant(&state, &g1_k1, now).is_ok());
        assert_eq!(
            admit_grant(&state, &g2_k2, now).err(),
            Some(GrantRejection::BadSignature)
        );
        Ok(())
    }

    #[test]
    fn legacy_issuer_map_enforces_strict_ed25519_and_uniqueness() -> Result<(), Box<dyn Error>> {
        let k1 = Ed25519Keypair::generate()?;

        let mut weak = HashMap::new();
        weak.insert("issuer-1".to_owned(), [0u8; 32]);
        assert_eq!(
            IssuerKeyring::from_legacy_map(&weak).err(),
            Some(ReloadError::KeyringInvalidKey)
        );

        let mut dup = HashMap::new();
        dup.insert("issuer-1".to_owned(), k1.verifying_key_bytes());
        dup.insert("issuer-2".to_owned(), k1.verifying_key_bytes());
        assert_eq!(
            IssuerKeyring::from_legacy_map(&dup).err(),
            Some(ReloadError::KeyringDuplicateKey)
        );
        Ok(())
    }

    #[test]
    fn overlapping_reloads_are_serialized_and_cannot_restore_revocation_or_clear_pause(
    ) -> Result<(), Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let keys_path = dir.path().join("issuer-keys.json");
        let rev_path = dir.path().join("revoked.json");
        let k1 = Ed25519Keypair::generate()?;
        write_0600(
            &keys_path,
            &serde_json::to_vec(&json!({
                "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
                "issuers": [{
                    "issuer_id": "oags-prod",
                    "verifying_keys_base64": [k1.verifying_key_base64()]
                }]
            }))?,
        )?;
        write_0600(
            &rev_path,
            &serde_json::to_vec(&json!({
                "schema_version": REVOCATIONS_SCHEMA_VERSION,
                "revoked": []
            }))?,
        )?;

        let (state, _legacy_issuer, _w) = offline_state(BackendKind::Vllm, |cfg| {
            cfg.trusted_issuers.clear();
            cfg.oags_issuer_keys_file = Some(keys_path.clone());
            cfg.revoked_grants_file = Some(rev_path.clone());
            cfg.fail_closed_on_reload_error = true;
        })?;
        let now = state.boot_unix();
        let g1 = sign_grant(&k1, "oags-prod", "grt_1", state.audience(), now)?;

        let (tx_staged, rx_staged) = std::sync::mpsc::channel::<()>();
        let state_ref = &state;
        let rev_path_ref = &rev_path;
        std::thread::scope(|scope| -> Result<(), Box<dyn Error>> {
            let t1 = scope.spawn(move || {
                reload_from_disk_with_hook(state_ref, || {
                    let _ = tx_staged.send(());
                    std::thread::sleep(std::time::Duration::from_millis(50));
                })
            });
            rx_staged.recv()?;
            write_0600(
                rev_path_ref,
                &serde_json::to_vec(&json!({
                    "schema_version": REVOCATIONS_SCHEMA_VERSION,
                    "revoked": [{ "issuer_id": "oags-prod", "grant_id": "grt_1" }]
                }))?,
            )?;
            let gen2 = state_ref.reload_policy_and_tls()?;
            let gen1 = t1.join().map_err(|_| "t1 panicked")??;
            assert_eq!(gen1, 1);
            assert_eq!(gen2, 2);
            Ok(())
        })?;

        assert_eq!(
            admit_grant(&state, &g1, now).err(),
            Some(GrantRejection::Revoked)
        );

        state.record_reload_worker_failure();
        assert!(state.is_admission_paused());
        assert_eq!(state.policy_generation(), 3);
        Ok(())
    }

    #[test]
    fn policy_generation_overflow_fails_closed_without_mutating_state() -> Result<(), Box<dyn Error>>
    {
        let dir = tempfile::tempdir()?;
        let keys_path = dir.path().join("issuer-keys.json");
        let k1 = Ed25519Keypair::generate()?;
        write_0600(
            &keys_path,
            &serde_json::to_vec(&json!({
                "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
                "issuers": [{
                    "issuer_id": "oags-prod",
                    "verifying_keys_base64": [k1.verifying_key_base64()]
                }]
            }))?,
        )?;
        let ledger = crate::ledger::OagsLedger::with_policy(
            8,
            PolicySnapshot {
                generation: u64::MAX,
                issuer_keyring: IssuerKeyring::load_from_file(&keys_path)?,
                revoked_grants: RevocationSet::default(),
                admission_paused: false,
            },
        );
        assert_eq!(
            ledger.commit_reload(None, RevocationSet::default(), || Ok(())),
            Err(ReloadError::GenerationOverflow)
        );
        assert_eq!(
            ledger.pause_admission(),
            Err(ReloadError::GenerationOverflow)
        );
        assert_eq!(ledger.current_generation(), u64::MAX);
        assert!(!ledger.is_admission_paused());
        Ok(())
    }
}
