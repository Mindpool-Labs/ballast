// SPDX-License-Identifier: Apache-2.0

//! Bounded in-memory OAGS token budget ledger keyed by `(issuer_id, grant_id)`.

use crate::grant::GRANT_WINDOW_SKEW_SECS;
use crate::reload::{IssuerKeyring, PolicySnapshot, ReloadError, RevocationSet};
use crate::state::MonotonicClock;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Maximum number of tracked grants (fail-closed when full).
pub const LEDGER_MAX_ENTRIES: usize = 100_000;
/// Seconds an entry is kept after its grant expires, matching the admission skew.
pub const LEDGER_RETENTION_SKEW_SECS: u64 = GRANT_WINDOW_SKEW_SECS;

/// Identity of one grant inside the ledger.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LedgerKey {
    pub issuer_id: String,
    pub grant_id: String,
}

/// Reasons a reservation is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LedgerError {
    /// The grant is outside its validity window at the monotonic effective time.
    #[error("grant is outside its validity window")]
    Expired,
    /// The reservation would exceed `max_total_tokens_budget`.
    #[error("grant token budget exhausted")]
    BudgetExhausted,
    /// The ledger has no free entry for a new grant.
    #[error("grant ledger is full")]
    LedgerFull,
    /// Admissions are paused fail-closed following a configuration reload failure.
    #[error("admissions paused fail-closed after reload error")]
    AdmissionPaused,
    /// The grant or its signing key was revoked in the active policy generation.
    #[error("grant or signing key revoked by active policy")]
    PolicyRevoked,
    /// The internal lock is poisoned.
    #[error("grant ledger lock poisoned")]
    Poisoned,
}

#[derive(Debug)]
struct LedgerEntry {
    spent: u64,
    retain_until: u64,
}

#[derive(Debug)]
struct LedgerState {
    entries: HashMap<LedgerKey, LedgerEntry>,
    policy: Arc<PolicySnapshot>,
}

/// Atomic, bounded budget ledger sharing one coordination lock with active policy publication.
#[derive(Debug)]
pub struct OagsLedger {
    inner: Mutex<LedgerState>,
    max_entries: usize,
}

impl OagsLedger {
    /// Creates an empty ledger holding at most `max_entries` grants with a default policy snapshot.
    #[cfg(test)]
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        Self::with_policy(max_entries, PolicySnapshot::default())
    }

    /// Creates an empty ledger coordinated with the given initial [`PolicySnapshot`].
    #[must_use]
    pub fn with_policy(max_entries: usize, policy: PolicySnapshot) -> Self {
        Self {
            inner: Mutex::new(LedgerState {
                entries: HashMap::new(),
                policy: Arc::new(policy),
            }),
            max_entries,
        }
    }

    /// Returns a clone of the currently active [`PolicySnapshot`].
    ///
    /// # Errors
    /// Returns [`LedgerError::Poisoned`] if the coordination lock is poisoned.
    pub fn snapshot(&self) -> Result<Arc<PolicySnapshot>, LedgerError> {
        let guard = self.inner.lock().map_err(|_| LedgerError::Poisoned)?;
        Ok(Arc::clone(&guard.policy))
    }

    /// Returns the active `(generation, admission_paused)` status under the coordination lock.
    ///
    /// # Errors
    /// Returns [`LedgerError::Poisoned`] if the coordination lock is poisoned.
    pub fn policy_status(&self) -> Result<(u64, bool), LedgerError> {
        let guard = self.inner.lock().map_err(|_| LedgerError::Poisoned)?;
        Ok((guard.policy.generation, guard.policy.admission_paused))
    }

    /// Returns the active policy generation counter (or `0` if the lock is poisoned).
    #[must_use]
    pub fn current_generation(&self) -> u64 {
        self.inner.lock().map_or(0, |guard| guard.policy.generation)
    }

    /// Returns `true` when new admissions are paused fail-closed (or if the lock is poisoned).
    #[must_use]
    pub fn is_admission_paused(&self) -> bool {
        self.inner
            .lock()
            .map_or(true, |guard| guard.policy.admission_paused)
    }

    /// Publishes a staged reload atomically under the shared policy/ledger coordination lock.
    ///
    /// # Errors
    /// Returns [`ReloadError`] if the lock is poisoned or `swap_tls` fails.
    pub(crate) fn commit_reload<F>(
        &self,
        issuer_keyring: Option<IssuerKeyring>,
        revoked_grants: RevocationSet,
        swap_tls: F,
    ) -> Result<u64, ReloadError>
    where
        F: FnOnce() -> Result<(), ReloadError>,
    {
        let mut guard = self.inner.lock().map_err(|_| ReloadError::LockPoisoned)?;
        let next_gen = guard
            .policy
            .generation
            .checked_add(1)
            .ok_or(ReloadError::GenerationOverflow)?;
        swap_tls()?;
        let keyring = issuer_keyring.unwrap_or_else(|| guard.policy.issuer_keyring.clone());
        guard.policy = Arc::new(PolicySnapshot {
            generation: next_gen,
            issuer_keyring: keyring,
            revoked_grants,
            admission_paused: false,
        });
        Ok(next_gen)
    }

    /// Advances `policy_generation` and sets `admission_paused = true` under the coordination lock.
    ///
    /// # Errors
    /// Returns [`ReloadError::LockPoisoned`] or [`ReloadError::GenerationOverflow`].
    pub(crate) fn pause_admission(&self) -> Result<u64, ReloadError> {
        let mut guard = self.inner.lock().map_err(|_| ReloadError::LockPoisoned)?;
        let next_gen = guard
            .policy
            .generation
            .checked_add(1)
            .ok_or(ReloadError::GenerationOverflow)?;
        guard.policy = Arc::new(PolicySnapshot {
            generation: next_gen,
            issuer_keyring: guard.policy.issuer_keyring.clone(),
            revoked_grants: guard.policy.revoked_grants.clone(),
            admission_paused: true,
        });
        Ok(next_gen)
    }

    /// Checks the grant validity window and reserves `amount` tokens against `budget`, atomically.
    ///
    /// The effective time is read from `clock` while the ledger lock is held, so the window
    /// check, eviction, and budget charge observe one consistent time. A refused reservation
    /// never inserts an entry. Expired entries are evicted only when the ledger is full and a
    /// new key arrives.
    ///
    /// # Errors
    /// Returns [`LedgerError::AdmissionPaused`] when admissions are paused,
    /// [`LedgerError::PolicyRevoked`] when the grant is revoked,
    /// [`LedgerError::Expired`] when the grant is past its window,
    /// [`LedgerError::BudgetExhausted`] when the reservation would exceed the budget,
    /// [`LedgerError::LedgerFull`] when no entry is free, or [`LedgerError::Poisoned`].
    #[cfg(test)]
    pub fn reserve(
        &self,
        key: &LedgerKey,
        amount: u64,
        budget: u64,
        expires_at_unix: u64,
        clock: &MonotonicClock,
        system_now: u64,
    ) -> Result<(), LedgerError> {
        let mut guard = self.inner.lock().map_err(|_| LedgerError::Poisoned)?;
        if guard.policy.admission_paused {
            return Err(LedgerError::AdmissionPaused);
        }
        if guard.policy.revoked_grants.contains(key) {
            return Err(LedgerError::PolicyRevoked);
        }
        reserve_entries(
            &mut guard.entries,
            self.max_entries,
            key,
            amount,
            budget,
            expires_at_unix,
            clock,
            system_now,
        )
    }

    /// Checks active policy generation, revocation, and admission pause under the shared
    /// coordination lock before reserving `amount` tokens against `budget`.
    ///
    /// If `policy_generation` advanced between `admit_grant` and this call, re-verifies that
    /// `verifying_key` is still trusted for `key.issuer_id` and that `key` is not revoked.
    ///
    /// # Errors
    /// Returns [`LedgerError::AdmissionPaused`], [`LedgerError::PolicyRevoked`],
    /// [`LedgerError::Expired`], [`LedgerError::BudgetExhausted`], [`LedgerError::LedgerFull`],
    /// or [`LedgerError::Poisoned`].
    #[allow(clippy::too_many_arguments)]
    pub fn reserve_checked(
        &self,
        key: &LedgerKey,
        amount: u64,
        budget: u64,
        expires_at_unix: u64,
        clock: &MonotonicClock,
        system_now: u64,
        admitted_generation: u64,
        verifying_key: &[u8; 32],
    ) -> Result<(), LedgerError> {
        let mut guard = self.inner.lock().map_err(|_| LedgerError::Poisoned)?;
        if guard.policy.admission_paused {
            return Err(LedgerError::AdmissionPaused);
        }
        if guard.policy.revoked_grants.contains(key) {
            return Err(LedgerError::PolicyRevoked);
        }
        if guard.policy.generation != admitted_generation
            && !guard
                .policy
                .issuer_keyring
                .contains_key(&key.issuer_id, verifying_key)
        {
            return Err(LedgerError::PolicyRevoked);
        }
        reserve_entries(
            &mut guard.entries,
            self.max_entries,
            key,
            amount,
            budget,
            expires_at_unix,
            clock,
            system_now,
        )
    }

    /// Returns `amount` tokens to the grant. Missing entries are ignored.
    pub fn refund(&self, key: &LedgerKey, amount: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(entry) = guard.entries.get_mut(key) {
                entry.spent = entry.spent.saturating_sub(amount);
            }
        }
    }

    /// Charges `amount` tokens beyond the reservation. The total saturates and never hides an overrun.
    pub fn charge_excess(&self, key: &LedgerKey, amount: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(entry) = guard.entries.get_mut(key) {
                entry.spent = entry.spent.saturating_add(amount);
            }
        }
    }

    /// Returns the spent total for one grant, if it is tracked.
    #[cfg(test)]
    #[must_use]
    pub fn spent(&self, key: &LedgerKey) -> Option<u64> {
        self.inner
            .lock()
            .ok()
            .and_then(|guard| guard.entries.get(key).map(|entry| entry.spent))
    }

    /// Returns the number of tracked grants.
    #[cfg(test)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.lock().map_or(0, |guard| guard.entries.len())
    }
}

#[allow(clippy::too_many_arguments)]
fn reserve_entries(
    map: &mut HashMap<LedgerKey, LedgerEntry>,
    max_entries: usize,
    key: &LedgerKey,
    amount: u64,
    budget: u64,
    expires_at_unix: u64,
    clock: &MonotonicClock,
    system_now: u64,
) -> Result<(), LedgerError> {
    let effective_now = clock.effective_now(system_now);
    let retain_until = expires_at_unix.saturating_add(LEDGER_RETENTION_SKEW_SECS);
    if effective_now > retain_until {
        return Err(LedgerError::Expired);
    }
    if !map.contains_key(key) {
        if map.len() >= max_entries {
            map.retain(|_, entry| entry.retain_until >= effective_now);
        }
        if map.len() >= max_entries {
            return Err(LedgerError::LedgerFull);
        }
    }
    let spent = map.get(key).map_or(0, |entry| entry.spent);
    let next = spent
        .checked_add(amount)
        .ok_or(LedgerError::BudgetExhausted)?;
    if next > budget {
        return Err(LedgerError::BudgetExhausted);
    }
    let entry = map.entry(key.clone()).or_insert(LedgerEntry {
        spent: 0,
        retain_until,
    });
    entry.spent = next;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn key(grant: &str) -> LedgerKey {
        LedgerKey {
            issuer_id: "issuer-1".to_string(),
            grant_id: grant.to_string(),
        }
    }

    #[test]
    fn reserve_refund_and_overrun_settle_as_specified() -> Result<(), LedgerError> {
        let ledger = OagsLedger::new(8);
        let clock = MonotonicClock::new(0);
        let k = key("g1");
        ledger.reserve(&k, 600, 1000, 2000, &clock, 1500)?;
        assert_eq!(
            ledger.reserve(&k, 500, 1000, 2000, &clock, 1500),
            Err(LedgerError::BudgetExhausted)
        );
        ledger.refund(&k, 200);
        assert_eq!(ledger.spent(&k), Some(400));
        ledger.charge_excess(&k, 1_000_000);
        assert_eq!(ledger.spent(&k), Some(1_000_400));
        assert_eq!(
            ledger.reserve(&k, 1, 1000, 2000, &clock, 1500),
            Err(LedgerError::BudgetExhausted)
        );
        Ok(())
    }

    #[test]
    fn overflowing_reservation_is_refused_without_panic() -> Result<(), LedgerError> {
        let ledger = OagsLedger::new(8);
        let clock = MonotonicClock::new(0);
        let k = key("g1");
        ledger.reserve(&k, 1, u64::MAX, u64::MAX, &clock, 1)?;
        assert_eq!(
            ledger.reserve(&k, u64::MAX, u64::MAX, u64::MAX, &clock, 1),
            Err(LedgerError::BudgetExhausted)
        );
        Ok(())
    }

    #[test]
    fn full_ledger_fails_closed_until_an_expired_entry_is_evicted() -> Result<(), LedgerError> {
        let ledger = OagsLedger::new(2);
        let clock = MonotonicClock::new(0);
        ledger.reserve(&key("a"), 1, 10, 100, &clock, 50)?;
        ledger.reserve(&key("b"), 1, 10, 10_000, &clock, 50)?;
        assert_eq!(
            ledger.reserve(&key("c"), 1, 10, 10_000, &clock, 50),
            Err(LedgerError::LedgerFull)
        );
        // Entry `a` is retained until 130; at effective time 131 it is evicted.
        ledger.reserve(&key("c"), 1, 10, 10_000, &clock, 131)?;
        assert_eq!(ledger.spent(&key("a")), None);
        assert_eq!(ledger.len(), 2);
        Ok(())
    }

    #[test]
    fn refused_budget_check_never_inserts_an_entry() {
        let ledger = OagsLedger::new(8);
        let clock = MonotonicClock::new(0);
        let k = key("new");
        assert_eq!(
            ledger.reserve(&k, 2000, 1000, 2000, &clock, 1500),
            Err(LedgerError::BudgetExhausted)
        );
        assert_eq!(ledger.len(), 0);
        assert_eq!(ledger.spent(&k), None);
    }

    #[test]
    fn expired_grant_is_refused_and_not_inserted() {
        let ledger = OagsLedger::new(8);
        let clock = MonotonicClock::new(0);
        let k = key("old");
        assert_eq!(
            ledger.reserve(&k, 1, 1000, 2000, &clock, 2031),
            Err(LedgerError::Expired)
        );
        assert_eq!(ledger.len(), 0);
        // Exactly at expiry plus skew is still valid, on a fresh clock.
        let fresh = MonotonicClock::new(0);
        assert_eq!(ledger.reserve(&k, 1, 1000, 2000, &fresh, 2030), Ok(()));
    }

    #[test]
    fn wall_clock_rollback_cannot_reopen_an_expired_grant() -> Result<(), LedgerError> {
        let ledger = OagsLedger::new(8);
        let clock = MonotonicClock::new(0);
        let k = key("g1");
        ledger.reserve(&k, 1, 1000, 2000, &clock, 2000)?;
        assert_eq!(
            ledger.reserve(&k, 1, 1000, 2000, &clock, 5000),
            Err(LedgerError::Expired)
        );
        assert_eq!(
            ledger.reserve(&k, 1, 1000, 2000, &clock, 100),
            Err(LedgerError::Expired)
        );
        Ok(())
    }

    #[test]
    fn concurrent_reservations_never_exceed_budget() {
        let ledger = Arc::new(OagsLedger::new(8));
        let clock = Arc::new(MonotonicClock::new(0));
        let k = key("race");
        let mut handles = Vec::new();
        for _ in 0..32 {
            let ledger = Arc::clone(&ledger);
            let clock = Arc::clone(&clock);
            let k = k.clone();
            handles.push(std::thread::spawn(move || {
                ledger.reserve(&k, 10, 100, 10_000, &clock, 1).is_ok()
            }));
        }
        let mut granted = 0usize;
        for handle in handles {
            if matches!(handle.join(), Ok(true)) {
                granted = granted.saturating_add(1);
            }
        }
        assert_eq!(granted, 10);
        assert_eq!(ledger.spent(&k), Some(100));
    }
}
