// SPDX-License-Identifier: Apache-2.0

//! A snapshot can subtract permissions only. Never replace the local issuer or grant policy.
use crate::ProxyState;
use ballast_crypto::{sha256_hex, tls::read_regular_file_zeroizing};
use serde::Deserialize;
use std::{
    collections::HashSet,
    path::PathBuf,
    sync::{Mutex, RwLock},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    generation: u64,
    valid_until_unix: u64,
    admission_paused: bool,
    revoked_grant_jti_hashes: Vec<String>,
    unpinned_adapter_manifest_hashes: Vec<String>,
}

#[derive(Debug, Default)]
pub(crate) struct Restrictions {
    pub path: Option<PathBuf>,
    clearance: Option<(PathBuf, [u8; 32])>,
    // Only the watcher takes this lock. Readers never wait for file I/O or parsing.
    sources: Mutex<Option<(Source, Option<Source>)>>,
    active: RwLock<Active>,
}
#[derive(Debug, PartialEq)]
struct Source {
    path: PathBuf,
    modified: std::time::SystemTime,
    size: usize,
    #[cfg(unix)]
    inode: u64,
}

impl Source {
    fn inspect(path: &std::path::Path) -> Option<Self> {
        let path = path.canonicalize().ok()?;
        let metadata = path.metadata().ok()?;
        Some(Self {
            path,
            modified: metadata.modified().ok()?,
            size: usize::try_from(metadata.len()).ok()?,
            #[cfg(unix)]
            inode: std::os::unix::fs::MetadataExt::ino(&metadata),
        })
    }
}

#[derive(Clone, Debug, Default)]
struct Active {
    available: bool,
    generation: u64,
    valid_until: u64,
    digest: Option<String>,
    paused: bool,
    grants: HashSet<String>,
    adapters: HashSet<String>,
}

#[derive(Default, Debug, serde::Serialize)]
pub(crate) struct Status {
    generation: Option<u64>,
    snapshot_sha256: Option<String>,
    pub admission_paused: bool,
    #[serde(skip)]
    pub denied: bool,
}

impl Active {
    fn accept(
        &mut self,
        bytes: &[u8],
        now: u64,
        clearance: Option<(&[u8; 32], &str, &[u8])>,
    ) -> Option<()> {
        let digest = sha256_hex(bytes);
        if self.digest.as_ref() == Some(&digest) && clearance.is_none() {
            return (now < self.valid_until).then_some(());
        }
        let next: Snapshot = ballast_core::schema::parse_json_no_duplicate_keys(bytes).ok()?;
        if next.valid_until_unix <= now
            || next.generation < self.generation
            || (next.generation == self.generation
                && self.digest.as_ref().is_some_and(|d| d != &digest))
        {
            return None;
        }
        if next
            .revoked_grant_jti_hashes
            .iter()
            .chain(&next.unpinned_adapter_manifest_hashes)
            .any(|s| !ballast_core::is_valid_sha256_hex(s))
        {
            return None;
        }
        // The signature covers the generation through the exact file digest. Even a valid
        // clearance cannot remove a restriction still present in this snapshot.
        if clearance.is_some_and(|(key, audience, sig)| {
            ballast_crypto::receipt::verify_restriction_clearance(key, audience, &digest, sig)
                .is_ok()
        }) {
            self.grants.clear();
            self.adapters.clear();
            self.paused = false;
        }
        // A hostile sequence of valid snapshots cannot grow memory without bound.
        if self
            .grants
            .len()
            .saturating_add(self.adapters.len())
            .saturating_add(next.revoked_grant_jti_hashes.len())
            .saturating_add(next.unpinned_adapter_manifest_hashes.len())
            > 1_048_576
        {
            self.paused = true;
            return None;
        }
        self.valid_until = next.valid_until_unix;
        self.grants.extend(next.revoked_grant_jti_hashes);
        self.adapters.extend(next.unpinned_adapter_manifest_hashes);
        self.paused |= next.admission_paused;
        self.generation = next.generation;
        self.digest = Some(digest);
        Some(())
    }
}
impl Restrictions {
    pub fn new(path: Option<PathBuf>, clearance: Option<(PathBuf, [u8; 32])>) -> Self {
        Self {
            path,
            clearance,
            ..Self::default()
        }
    }
}
impl ProxyState {
    pub(crate) fn refresh_restrictions(&self) {
        let restrictions = &self.restrictions;
        let Some(path) = &restrictions.path else {
            return;
        };
        let Ok(mut previous) = restrictions.sources.lock() else {
            return;
        };
        let load = || {
            let source = Source::inspect(path)?;
            let clearance = restrictions
                .clearance
                .as_ref()
                .and_then(|(file, _)| Source::inspect(file));
            let sources = (source, clearance);
            if previous.as_ref() == Some(&sources) {
                return Some(None);
            }
            let (source, clearance) = &sources;
            if !(1..=1024 * 1024).contains(&source.size) {
                return None;
            }
            let bytes = read_regular_file_zeroizing(&source.path, source.size).ok()?;
            let signature = clearance
                .as_ref()
                .and_then(|file| read_regular_file_zeroizing(&file.path, 64).ok());
            let approval = restrictions
                .clearance
                .as_ref()
                .zip(signature.as_ref())
                .map(|((_, key), sig)| (key, self.audience.as_str(), sig.as_slice()));
            let now = self.clock.effective_now(crate::state::now_unix().ok()?);
            let mut next = restrictions.active.read().ok()?.clone();
            next.accept(&bytes, now, approval)?;
            next.available = true;
            Some(Some((sources, next)))
        };
        match load() {
            Some(None) => {}
            Some(Some((sources, next))) => {
                if let Ok(mut active) = restrictions.active.write() {
                    let old = std::mem::replace(&mut *active, next);
                    drop(active);
                    drop(old);
                    *previous = Some(sources);
                }
            }
            None => {
                // Preserve the generation and accumulated denials for recovery.
                *previous = None;
                if let Ok(mut active) = restrictions.active.write() {
                    active.available = false;
                }
            }
        }
    }

    pub(crate) fn restrictions(&self, grant: Option<&str>, adapter: Option<&str>) -> Status {
        if self.restrictions.path.is_none() {
            return Status {
                admission_paused: self.is_admission_paused(),
                ..Status::default()
            };
        }
        let unavailable = Status {
            admission_paused: true,
            ..Status::default()
        };
        let Ok(now) = crate::state::now_unix() else {
            return unavailable;
        };
        let now = self.clock.effective_now(now);
        let hash = grant.map(|id| sha256_hex(id.as_bytes()));
        let paused = self.is_admission_paused();
        let Ok(active) = self.restrictions.active.read() else {
            return unavailable;
        };
        if !active.available || now >= active.valid_until {
            return unavailable;
        }
        Status {
            generation: Some(active.generation),
            snapshot_sha256: active.digest.clone(),
            admission_paused: active.paused || paused,
            denied: hash.is_some_and(|h| active.grants.contains(&h))
                || adapter.is_some_and(|a| active.adapters.contains(a)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_owner_can_clear_prior_denials() -> Result<(), Box<dyn std::error::Error>> {
        let owner = ballast_crypto::receipt::Ed25519Keypair::generate()?;
        let key = owner.verifying_key_bytes();
        let mut active = Active::default();
        let first = r#"{"generation":1,"valid_until_unix":20,"admission_paused":true,"revoked_grant_jti_hashes":[],"unpinned_adapter_manifest_hashes":[]}"#;
        let second = first.replace(":1,", ":2,").replace("true", "false");
        let sig = ballast_crypto::receipt::sign_restriction_clearance(
            &owner,
            "boot",
            &sha256_hex(second.as_bytes()),
        );
        active.accept(first.as_bytes(), 10, None).ok_or("first")?;
        active
            .accept(second.as_bytes(), 10, Some((&key, "other", &sig)))
            .ok_or("second")?;
        assert!(active.paused);
        active
            .accept(second.as_bytes(), 10, Some((&key, "boot", &sig)))
            .ok_or("signed")?;
        assert!(!active.paused);
        Ok(())
    }
    #[test]
    fn restrictions_only_accumulate() {
        let mut active = Active::default();
        let hash = sha256_hex(b"grant");
        let first = format!(
            r#"{{"generation":1,"valid_until_unix":20,"admission_paused":false,"revoked_grant_jti_hashes":["{hash}"],"unpinned_adapter_manifest_hashes":[]}}"#
        );
        let second = first
            .replace(":1,", ":2,")
            .replace(&format!("\"{hash}\""), "");
        assert!(active.accept(first.as_bytes(), 10, None).is_some());
        assert!(active.accept(second.as_bytes(), 10, None).is_some());
        assert!(active.grants.contains(&hash));
        assert!(active.accept(first.as_bytes(), 10, None).is_none());
        assert!(active.accept(second.as_bytes(), 20, None).is_none());
        assert!(active
            .accept(second.replace("false", "true").as_bytes(), 10, None)
            .is_none());
    }
}
