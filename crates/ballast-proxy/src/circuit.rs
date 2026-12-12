// SPDX-License-Identifier: Apache-2.0

use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum State {
    Closed = 0,
    Open = 1,
    HalfOpen = 2,
}

#[derive(Debug)]
struct CircuitState {
    phase: State,
    failures: u32,
    opened_at: Option<Instant>,
    trips: u64,
}

#[derive(Debug)]
pub(crate) struct Circuit {
    threshold: u32,
    cooldown: Duration,
    inner: Mutex<CircuitState>,
}

impl Circuit {
    pub fn new(threshold: u32, seconds: u64) -> Self {
        Self {
            threshold,
            cooldown: Duration::from_secs(seconds.max(1)),
            inner: Mutex::new(CircuitState {
                phase: State::Closed,
                failures: 0,
                opened_at: None,
                trips: 0,
            }),
        }
    }
    fn lock(&self) -> std::sync::MutexGuard<'_, CircuitState> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    pub fn state(&self) -> State {
        self.lock().phase
    }
    pub fn snapshot(&self) -> (State, u64) {
        let s = self.lock();
        (s.phase, s.trips)
    }
    pub fn retry_after(&self) -> u64 {
        let elapsed = self.lock().opened_at.map_or(0, |t| t.elapsed().as_secs());
        self.cooldown
            .as_secs()
            .saturating_sub(elapsed)
            .clamp(1, self.cooldown.as_secs())
    }
    pub fn begin_probe(&self) -> bool {
        let mut s = self.lock();
        if s.phase == State::Open {
            if s.opened_at.is_none_or(|t| t.elapsed() < self.cooldown) {
                return false;
            }
            s.phase = State::HalfOpen;
        }
        true
    }
    pub fn finish_probe(&self, healthy: bool) {
        if self.threshold == 0 {
            return;
        }
        let mut s = self.lock();
        if healthy {
            s.phase = State::Closed;
            s.failures = 0;
            s.opened_at = None;
        } else {
            s.failures = s.failures.saturating_add(1);
            if s.failures >= self.threshold {
                if s.phase == State::Closed {
                    s.trips = s.trips.saturating_add(1);
                }
                s.phase = State::Open;
                s.opened_at = Some(Instant::now());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn audit_zero_cooldown_has_a_valid_retry_interval() {
        let circuit = Circuit::new(1, 0);
        circuit.finish_probe(false);
        assert_eq!(circuit.retry_after(), 1);
    }

    #[test]
    fn monitor_controls_recovery() {
        let c = Circuit::new(2, 15);
        c.finish_probe(false);
        c.finish_probe(true);
        c.finish_probe(false);
        assert_eq!(c.state(), State::Closed);
        c.finish_probe(false);
        assert_eq!(c.snapshot(), (State::Open, 1));
        assert!(!c.begin_probe());
        assert_eq!(c.retry_after(), 15);
        for healthy in [false, true] {
            c.lock().opened_at = Instant::now().checked_sub(Duration::from_secs(16));
            assert_eq!(c.retry_after(), 1);
            assert!(c.begin_probe());
            assert_eq!(c.state(), State::HalfOpen);
            c.finish_probe(healthy);
            assert_eq!(
                c.snapshot(),
                (if healthy { State::Closed } else { State::Open }, 1)
            );
        }
        let disabled = Circuit::new(0, 15);
        disabled.finish_probe(false);
        assert_eq!(disabled.snapshot(), (State::Closed, 0));
    }
}
