// SPDX-License-Identifier: Apache-2.0

use crate::grant::AdmittedGrant;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const CAPACITY: usize = 4096;
// One token in nanosecond units. This retains fractional refills and signed debt.
const MINUTE: i128 = 60_000_000_000;
fn units(tokens: u64) -> i128 {
    i128::from(tokens).saturating_mul(MINUTE)
}

type Key = (String, String);
#[derive(Debug)]
struct Entry {
    updated: Instant,
    requests: i128,
    tokens: i128,
    in_flight: usize,
}
impl Entry {
    fn refill(&mut self, limits: &Limits, now: Instant) {
        let elapsed = i128::try_from(now.saturating_duration_since(self.updated).as_nanos())
            .unwrap_or(i128::MAX);
        self.updated = now;
        let fill = |balance: i128, rate: u64| {
            balance
                .saturating_add(elapsed.saturating_mul(i128::from(rate)))
                .min(units(rate))
        };
        self.requests = fill(self.requests, limits.rpm);
        self.tokens = fill(self.tokens, limits.tpm);
    }
}

pub(crate) struct Limits {
    rpm: u64,
    tpm: u64,
    concurrency: usize,
    entries: Mutex<HashMap<Key, Entry>>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Rejection(pub &'static str, pub Option<u64>);

fn retry(deficit: i128, rate: u64) -> Option<u64> {
    let per_second = i128::from(rate).saturating_mul(1_000_000_000);
    let seconds = deficit
        .saturating_sub(1)
        .checked_div(per_second)?
        .saturating_add(1);
    u64::try_from(seconds.clamp(1, 3600)).ok()
}

impl std::fmt::Debug for Limits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Limits").finish_non_exhaustive()
    }
}

impl Limits {
    pub fn new(rpm: u32, tpm: u64, concurrency: usize) -> Self {
        Self {
            rpm: rpm.into(),
            tpm,
            concurrency,
            entries: Mutex::default(),
        }
    }
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<Key, Entry>> {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    pub fn acquire(self: &Arc<Self>, admitted: &AdmittedGrant) -> Result<Option<Guard>, Rejection> {
        if self.rpm == 0 && self.tpm == 0 && self.concurrency == 0 {
            return Ok(None);
        }
        let g = &admitted.grant;
        self.enter((g.issuer_id.clone(), g.tenant_id.clone()))
            .map(Some)
    }
    fn enter(self: &Arc<Self>, key: Key) -> Result<Guard, Rejection> {
        let mut map = self.lock();
        let now = Instant::now();
        if map.len() >= CAPACITY && !map.contains_key(&key) {
            let victim = map
                .iter_mut()
                .find_map(|(k, e)| {
                    if e.in_flight != 0 {
                        return None;
                    }
                    e.refill(self, now);
                    (e.requests == units(self.rpm) && e.tokens == units(self.tpm))
                        .then(|| k.clone())
                })
                .ok_or(Rejection("rate_limit_capacity_exceeded", Some(1)))?;
            map.remove(&victim);
        }
        let e = map.entry(key.clone()).or_insert_with(|| Entry {
            updated: now,
            requests: units(self.rpm),
            tokens: units(self.tpm),
            in_flight: 0,
        });
        e.refill(self, now);
        if self.concurrency != 0 && e.in_flight >= self.concurrency {
            return Err(Rejection("tenant_concurrency_exceeded", Some(1)));
        }
        if self.rpm != 0 {
            if e.requests < MINUTE {
                return Err(Rejection(
                    "tenant_rpm_exceeded",
                    retry(MINUTE.saturating_sub(e.requests), self.rpm),
                ));
            }
            e.requests = e.requests.saturating_sub(MINUTE);
        }
        e.in_flight = e.in_flight.saturating_add(1);
        Ok(Guard {
            limits: self.clone(),
            key,
            reserved: 0,
            committed: false,
        })
    }
}

/// The guard owns one concurrency slot. Before ledger admission, drop rolls
/// back the token reservation. After commit, only trusted usage can reduce it.
pub(crate) struct Guard {
    limits: Arc<Limits>,
    key: Key,
    reserved: u64,
    committed: bool,
}
impl std::fmt::Debug for Guard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TenantGuard")
    }
}
impl Guard {
    pub fn reserve(&mut self, tokens: u64) -> Result<(), Rejection> {
        let rate = self.limits.tpm;
        if rate == 0 {
            return Ok(());
        }
        if tokens > rate {
            return Err(Rejection("tenant_tpm_request_exceeds_limit", None));
        }
        let mut map = self.limits.lock();
        let e = map
            .get_mut(&self.key)
            .ok_or(Rejection("rate_limit_capacity_exceeded", Some(1)))?;
        e.refill(&self.limits, Instant::now());
        let cost = units(tokens);
        if e.tokens < cost {
            return Err(Rejection(
                "tenant_tpm_exceeded",
                retry(cost.saturating_sub(e.tokens), rate),
            ));
        }
        e.tokens = e.tokens.saturating_sub(cost);
        self.reserved = tokens;
        Ok(())
    }
    pub fn commit(&mut self) {
        self.committed = true;
    }
    pub fn reconcile(&mut self, actual: u64) {
        self.committed = true;
        if self.limits.tpm == 0 {
            return;
        }
        if let Some(e) = self.limits.lock().get_mut(&self.key) {
            e.refill(&self.limits, Instant::now());
            let delta = units(self.reserved).saturating_sub(units(actual));
            e.tokens = e.tokens.saturating_add(delta).min(units(self.limits.tpm));
        }
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(e) = self.limits.lock().get_mut(&self.key) {
            if !self.committed {
                e.tokens = e
                    .tokens
                    .saturating_add(units(self.reserved))
                    .min(units(self.limits.tpm));
            }
            e.in_flight = e.in_flight.saturating_sub(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key(id: usize) -> Key {
        (id.to_string(), "tenant".into())
    }
    #[test]
    fn audit_extreme_tpm_debt_caps_retry_after() -> Result<(), Rejection> {
        let limits = Arc::new(Limits::new(0, 1, 1));
        let mut guard = limits.enter(key(1))?;
        guard.reserve(1)?;
        guard.reconcile(u64::MAX);
        drop(guard);
        assert_eq!(
            limits.enter(key(1))?.reserve(1),
            Err(Rejection("tenant_tpm_exceeded", Some(3600)))
        );
        Ok(())
    }

    #[test]
    fn debt_refund_and_isolation() -> Result<(), Rejection> {
        let l = Arc::new(Limits::new(0, 10, 1));
        let mut g = l.enter(key(1))?;
        assert!(l.enter(key(1)).is_err());
        drop(l.enter(key(2))?);
        assert_eq!(
            g.reserve(11),
            Err(Rejection("tenant_tpm_request_exceeds_limit", None))
        );
        g.reserve(10)?;
        g.reconcile(4);
        drop(g);
        let mut g = l.enter(key(1))?;
        g.reserve(6)?;
        g.reconcile(9);
        drop(g);
        let mut g = l.enter(key(1))?;
        assert!(g.reserve(1).is_err());
        assert!(l.lock().get(&key(1)).is_some_and(|e| e.tokens < 0));
        Ok(())
    }
    #[test]
    fn rollback_and_unknown_usage_have_different_costs() -> Result<(), Rejection> {
        let limits = Arc::new(Limits::new(0, 100, 1));
        let mut refused = limits.enter(key(1))?;
        refused.reserve(100)?;
        drop(refused);
        let mut unknown = limits.enter(key(1))?;
        unknown.reserve(100)?;
        unknown.commit();
        drop(unknown);
        let mut next = limits.enter(key(1))?;
        assert!(next.reserve(100).is_err());
        Ok(())
    }

    #[test]
    fn capacity_protects_active_and_depleted_entries() -> Result<(), Rejection> {
        let l = Arc::new(Limits::new(1, 1, 0));
        let mut active = l.enter(key(0))?;
        active.reserve(1)?;
        active.commit();
        for i in 1..CAPACITY {
            drop(l.enter(key(i))?);
        }
        assert_eq!(
            l.enter(key(1)).err(),
            Some(Rejection("tenant_rpm_exceeded", Some(60)))
        );
        assert_eq!(
            l.enter(key(CAPACITY)).err(),
            Some(Rejection("rate_limit_capacity_exceeded", Some(1)))
        );
        for e in l.lock().values_mut().filter(|e| e.in_flight != 0) {
            e.updated = e
                .updated
                .checked_sub(std::time::Duration::from_secs(61))
                .unwrap_or(e.updated);
        }
        assert!(l.enter(key(CAPACITY)).is_err());
        drop(active);
        drop(l.enter(key(CAPACITY))?);
        assert_eq!(l.lock().len(), CAPACITY);
        Ok(())
    }
}
