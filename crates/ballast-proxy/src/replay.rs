// SPDX-License-Identifier: Apache-2.0

//! Bounded replay cache for HPKE request encapsulated keys.
//!
//! Each live entry is keyed by the 32-byte `enc` alone. An entry belongs to one grant for the
//! purpose of the per-grant cap, and it stays until `expires_at_unix + 30`. When either cap is
//! full, a new claim fails. Live entries are never evicted to make room.

use crate::ledger::LedgerKey;
use crate::state::lock;
use crate::ProxyError;
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

/// Maximum live entries across all grants.
pub const HPKE_REPLAY_GLOBAL_CAP: usize = 100_000;
/// Maximum live entries held for a single grant.
pub const HPKE_REPLAY_PER_GRANT_CAP: usize = 4_096;

/// Outcome of one atomic claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReplayClaim {
    /// The `enc` was new and is now recorded.
    Claimed,
    /// The `enc` is already recorded and still live.
    Duplicate,
    /// The global or per-grant cap is reached. Nothing was evicted.
    Full,
    /// Envelope expired before claim under the monotonic clock.
    Expired,
}

/// Bounded, mutex-guarded replay cache.
#[derive(Debug)]
pub(crate) struct HpkeReplayCache {
    global_cap: usize,
    per_grant_cap: usize,
    state: Mutex<ReplayState>,
}

#[derive(Debug, Default)]
struct ReplayState {
    live: HashMap<[u8; 32], ReplayEntry>,
    expiry: BTreeMap<u64, Vec<[u8; 32]>>,
    per_grant: HashMap<LedgerKey, usize>,
}

#[derive(Debug)]
struct ReplayEntry {
    grant: LedgerKey,
}

impl HpkeReplayCache {
    /// Builds a cache with the documented production caps.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::with_caps(HPKE_REPLAY_GLOBAL_CAP, HPKE_REPLAY_PER_GRANT_CAP)
    }

    /// Builds a cache with explicit caps. Used by tests.
    #[must_use]
    pub(crate) fn with_caps(global_cap: usize, per_grant_cap: usize) -> Self {
        Self {
            global_cap,
            per_grant_cap,
            state: Mutex::new(ReplayState::default()),
        }
    }

    /// Claims `enc` for `grant` until `retain_until`, after dropping entries that expired before
    /// `now`. Check and insert happen under one lock.
    ///
    /// # Errors
    /// Returns [`ProxyError::Internal`] when the cache lock is poisoned.
    #[cfg(test)]
    pub(crate) fn claim(
        &self,
        enc: [u8; 32],
        grant: &LedgerKey,
        retain_until: u64,
        now: u64,
    ) -> Result<ReplayClaim, ProxyError> {
        let mut state = lock(&self.state)?;
        state.prune(now);
        if state.live.contains_key(&enc) {
            return Ok(ReplayClaim::Duplicate);
        }
        if state.live.len() >= self.global_cap {
            return Ok(ReplayClaim::Full);
        }
        let count = state.per_grant.get(grant).copied().unwrap_or(0);
        if count >= self.per_grant_cap {
            return Ok(ReplayClaim::Full);
        }
        state
            .per_grant
            .insert(grant.clone(), count.saturating_add(1));
        state.live.insert(
            enc,
            ReplayEntry {
                grant: grant.clone(),
            },
        );
        state.expiry.entry(retain_until).or_default().push(enc);
        Ok(ReplayClaim::Claimed)
    }

    /// Atomically reads the monotonic clock, rejects expired envelopes, prunes expired entries,
    /// and claims `enc` under one mutex so a delayed duplicate can never slip past eviction.
    pub(crate) fn claim_with_clock(
        &self,
        enc: [u8; 32],
        grant: &LedgerKey,
        retain_until: u64,
        clock: &crate::state::MonotonicClock,
        system_now: u64,
    ) -> Result<ReplayClaim, ProxyError> {
        let mut state = lock(&self.state)?;
        let now = clock.effective_now(system_now);
        if now > retain_until {
            return Ok(ReplayClaim::Expired);
        }
        state.prune(now);
        if state.live.contains_key(&enc) {
            return Ok(ReplayClaim::Duplicate);
        }
        if state.live.len() >= self.global_cap {
            return Ok(ReplayClaim::Full);
        }
        let count = state.per_grant.get(grant).copied().unwrap_or(0);
        if count >= self.per_grant_cap {
            return Ok(ReplayClaim::Full);
        }
        state
            .per_grant
            .insert(grant.clone(), count.saturating_add(1));
        state.live.insert(
            enc,
            ReplayEntry {
                grant: grant.clone(),
            },
        );
        state.expiry.entry(retain_until).or_default().push(enc);
        Ok(ReplayClaim::Claimed)
    }

    #[cfg(test)]
    fn live_len(&self) -> usize {
        self.state.lock().map_or(0, |state| state.live.len())
    }
}

impl ReplayState {
    /// Drops every entry whose retention ended before `now`.
    fn prune(&mut self, now: u64) {
        while let Some((&until, _)) = self.expiry.first_key_value() {
            if until >= now {
                break;
            }
            let Some(encs) = self.expiry.remove(&until) else {
                break;
            };
            for enc in encs {
                let Some(entry) = self.live.remove(&enc) else {
                    continue;
                };
                let emptied = match self.per_grant.get_mut(&entry.grant) {
                    Some(count) => {
                        *count = count.saturating_sub(1);
                        *count == 0
                    }
                    None => false,
                };
                if emptied {
                    self.per_grant.remove(&entry.grant);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grant(id: &str) -> LedgerKey {
        LedgerKey {
            issuer_id: "issuer-1".to_string(),
            grant_id: id.to_string(),
        }
    }

    fn enc(n: u8) -> [u8; 32] {
        [n; 32]
    }

    #[test]
    fn duplicate_enc_is_reported_while_live() -> Result<(), ProxyError> {
        let cache = HpkeReplayCache::with_caps(8, 8);
        assert_eq!(
            cache.claim(enc(1), &grant("g"), 100, 10)?,
            ReplayClaim::Claimed
        );
        assert_eq!(
            cache.claim(enc(1), &grant("g"), 100, 10)?,
            ReplayClaim::Duplicate
        );
        Ok(())
    }

    #[test]
    fn global_cap_refuses_without_evicting_live_entries() -> Result<(), ProxyError> {
        let cache = HpkeReplayCache::with_caps(2, 8);
        assert_eq!(
            cache.claim(enc(1), &grant("a"), 100, 10)?,
            ReplayClaim::Claimed
        );
        assert_eq!(
            cache.claim(enc(2), &grant("b"), 100, 10)?,
            ReplayClaim::Claimed
        );
        assert_eq!(
            cache.claim(enc(3), &grant("c"), 100, 10)?,
            ReplayClaim::Full
        );
        assert_eq!(cache.live_len(), 2);
        assert_eq!(
            cache.claim(enc(1), &grant("a"), 100, 10)?,
            ReplayClaim::Duplicate
        );
        Ok(())
    }

    #[test]
    fn per_grant_cap_limits_one_grant_only() -> Result<(), ProxyError> {
        let cache = HpkeReplayCache::with_caps(8, 2);
        assert_eq!(
            cache.claim(enc(1), &grant("a"), 100, 10)?,
            ReplayClaim::Claimed
        );
        assert_eq!(
            cache.claim(enc(2), &grant("a"), 100, 10)?,
            ReplayClaim::Claimed
        );
        assert_eq!(
            cache.claim(enc(3), &grant("a"), 100, 10)?,
            ReplayClaim::Full
        );
        assert_eq!(
            cache.claim(enc(4), &grant("b"), 100, 10)?,
            ReplayClaim::Claimed
        );
        Ok(())
    }

    #[test]
    fn entries_are_retained_until_their_deadline_then_pruned() -> Result<(), ProxyError> {
        let cache = HpkeReplayCache::with_caps(1, 1);
        assert_eq!(
            cache.claim(enc(1), &grant("a"), 100, 10)?,
            ReplayClaim::Claimed
        );
        assert_eq!(
            cache.claim(enc(2), &grant("a"), 200, 100)?,
            ReplayClaim::Full
        );
        assert_eq!(
            cache.claim(enc(2), &grant("a"), 200, 101)?,
            ReplayClaim::Claimed
        );
        assert_eq!(cache.live_len(), 1);
        Ok(())
    }
}
