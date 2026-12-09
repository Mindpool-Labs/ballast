// SPDX-License-Identifier: Apache-2.0

//! Hash-chained signed receipts, the durable fsynced receipt log, and the OAGS settlement guard.

use crate::chat::UpstreamUsage;
use crate::ledger::LedgerKey;
use crate::state::lock;
use crate::{ProxyError, ProxyState};
use ballast_core::schema::MAX_SAFE_JSON_INT;
use ballast_core::schema::{
    InferenceReceiptPayloadV1, InferenceReceiptV1, ReceiptOutcome, RECEIPT_SCHEMA_VERSION,
};
use ballast_crypto::keys::derive_tenant_hmac;
use ballast_crypto::receipt::sign_receipt;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::OwnedSemaphorePermit;
use tokio_rustls::rustls::crypto::aws_lc_rs::default_provider;
use tokio_rustls::rustls::{CipherSuite, SupportedCipherSuite};

/// Append-only receipt file. Every line is fsynced before the response is released.
///
/// After any failed write or sync the log is poisoned. A poisoned log refuses every later append,
/// so a receipt sequence number is never reused on a file of uncertain content.
#[derive(Debug)]
pub(crate) struct ReceiptLog {
    file: File,
    poisoned: bool,
}

impl ReceiptLog {
    /// Creates `<dir>/receipts-<boot_unix>-<key_prefix>.jsonl` with mode `0o600`, fsyncs the
    /// directory so the new name is durable, and writes the boot attestation bundle as line 1.
    pub(crate) fn create(
        dir: &Path,
        boot_unix: u64,
        audience: &str,
        boot_bundle_json: &[u8],
    ) -> Result<Self, ProxyError> {
        let meta = std::fs::symlink_metadata(dir)?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(ProxyError::ReceiptLog(
                "receipt log directory must be a real directory",
            ));
        }
        let key_prefix = audience.get(..16).unwrap_or(audience);
        let path = dir.join(format!("receipts-{boot_unix}-{key_prefix}.jsonl"));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options.open(path)?;
        File::open(dir)?
            .sync_all()
            .map_err(|_| ProxyError::ReceiptLog("directory fsync failed"))?;
        let mut log = Self {
            file,
            poisoned: false,
        };
        log.append(boot_bundle_json)?;
        Ok(log)
    }

    /// Appends one JSON line and calls `sync_data` before returning.
    ///
    /// # Errors
    /// Returns [`ProxyError::ReceiptLog`] when the log is already poisoned, or when this write
    /// or its sync fails. A failure poisons the log.
    pub(crate) fn append(&mut self, json: &[u8]) -> Result<(), ProxyError> {
        if self.poisoned {
            return Err(ProxyError::ReceiptLog("receipt log is poisoned"));
        }
        let mut line = Vec::with_capacity(json.len().saturating_add(1));
        line.extend_from_slice(json);
        line.push(b'\n');
        let result = self
            .file
            .write_all(&line)
            .map_err(|_| ProxyError::ReceiptLog("append failed"))
            .and_then(|()| {
                self.file
                    .sync_data()
                    .map_err(|_| ProxyError::ReceiptLog("fsync failed"))
            });
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }
}

/// Sequence number, previous-receipt digest, and optional durable log.
#[derive(Debug)]
pub(crate) struct ReceiptChain {
    seq: u64,
    prev: Option<String>,
    log: Option<ReceiptLog>,
}

impl ReceiptChain {
    pub(crate) const fn new(log: Option<ReceiptLog>) -> Self {
        Self {
            seq: 0,
            prev: None,
            log,
        }
    }
}

/// SHA-256 digest, lowercase hex. The hash comes from the audited aws-lc-rs provider that
/// rustls uses for `TLS_AES_128_GCM_SHA256`, so the crate needs no direct hash dependency.
pub(crate) fn sha256_hex(data: &[u8]) -> Result<String, ProxyError> {
    let provider = default_provider();
    let hash = provider
        .cipher_suites
        .iter()
        .filter_map(SupportedCipherSuite::tls13)
        .find(|inner| inner.common.suite == CipherSuite::TLS13_AES_128_GCM_SHA256)
        .map(|inner| inner.common.hash_provider)
        .ok_or(ProxyError::Internal("SHA-256 provider unavailable"))?;
    let digest = hash.hash(data);
    Ok(hex::encode(digest.as_ref()))
}

/// Identity fields carried by every receipt for one admitted request.
#[derive(Debug, Clone)]
#[allow(clippy::struct_field_names)]
pub(crate) struct ReceiptBase {
    pub(crate) request_id: String,
    pub(crate) grant_id: String,
    pub(crate) tenant_id: String,
    pub(crate) model_id: String,
}

impl ProxyState {
    /// Signs, chains, and (when enabled) durably appends one receipt.
    ///
    /// `response_envelope_sha256` is `Some` only for HPKE responses.
    ///
    /// # Errors
    /// Returns [`ProxyError`] when signing fails or the durable append fails. A failed append
    /// leaves the chain unchanged.
    pub(crate) fn issue_receipt(
        &self,
        base: &ReceiptBase,
        reserved_tokens: u64,
        usage: Option<UpstreamUsage>,
        outcome: ReceiptOutcome,
        response_envelope_sha256: Option<String>,
    ) -> Result<InferenceReceiptV1, ProxyError> {
        let tenant_id_hmac = derive_tenant_hmac(&self.boot_secret, &base.tenant_id)?;
        let issued_at_unix = crate::state::now_unix()?;
        let mut chain = lock(&self.receipts)?;
        let seq = chain
            .seq
            .checked_add(1)
            .ok_or(ProxyError::Internal("receipt sequence exhausted"))?;
        let payload = InferenceReceiptPayloadV1 {
            schema_version: RECEIPT_SCHEMA_VERSION.to_string(),
            seq,
            prev_receipt_sha256: chain.prev.clone(),
            receipt_id: format!("rcp_{:016x}{seq:016x}", self.boot_unix),
            request_id: base.request_id.clone(),
            grant_id: base.grant_id.clone(),
            tenant_id_hmac,
            model_id: base.model_id.clone(),
            weight_verification: self.weights.verification_mode(),
            model_manifest_sha256: self.weights.manifest_sha256().to_string(),
            assurance_tier: self.assurance_tier,
            fips_mode: self.tls.fips_active(),
            reserved_tokens,
            prompt_tokens: usage.map(|u| u.prompt_tokens),
            completion_tokens: usage.map(|u| u.completion_tokens),
            outcome,
            response_envelope_sha256,
            issued_at_unix,
        };
        let signature = match sign_receipt(&self.instance_key, &payload) {
            Ok(sig) => sig,
            Err(err) => {
                self.metrics.inc_receipt_failed();
                return Err(err.into());
            }
        };
        let receipt = payload.into_signed(signature);
        let line = match serde_json::to_vec(&receipt) {
            Ok(line) => line,
            Err(err) => {
                self.metrics.inc_receipt_failed();
                return Err(err.into());
            }
        };
        if let Some(log) = chain.log.as_mut() {
            if let Err(err) = log.append(&line) {
                self.metrics.inc_receipt_failed();
                return Err(err);
            }
        }
        chain.seq = seq;
        chain.prev = Some(sha256_hex(&line)?);
        self.metrics.record_receipt(
            outcome,
            usage.map(|u| u.prompt_tokens),
            usage.map(|u| u.completion_tokens),
        );
        if self.receipt_log_enabled {
            self.exporters.try_send_receipt(receipt.clone());
        }
        Ok(receipt)
    }

    #[cfg(test)]
    pub(crate) fn poison_log_for_test(&self) -> Result<(), ProxyError> {
        let mut chain = lock(&self.receipts)?;
        if let Some(log) = chain.log.as_mut() {
            log.poisoned = true;
        }
        Ok(())
    }
}

/// Settles one reservation on a blocking thread, so the durable `fsync` never stalls the reactor.
///
/// The permit moves into the same blocking task and drops only after settlement finishes. The
/// concurrency bound therefore covers the durable write.
///
/// # Errors
/// Returns [`ProxyError`] when the receipt cannot be signed or durably appended, or when the
/// blocking task fails.
pub(crate) async fn settle_blocking(
    settlement: Settlement,
    permit: Option<OwnedSemaphorePermit>,
    outcome: ballast_core::schema::ReceiptOutcome,
    usage: Option<crate::chat::UpstreamUsage>,
    response_envelope_sha256: Option<String>,
) -> Result<InferenceReceiptV1, ProxyError> {
    let joined = tokio::task::spawn_blocking(move || {
        let result = settlement.finish_with_envelope(outcome, usage, response_envelope_sha256);
        drop(permit);
        result
    })
    .await;
    match joined {
        Ok(result) => result,
        Err(_) => Err(ProxyError::Internal("settlement task failed")),
    }
}

/// Settles one admitted reservation exactly once.
///
/// Dropping it without calling [`Settlement::finish`] (for example, a client disconnect mid-stream)
/// retains the full reserved charge and issues a `client_aborted` receipt.
#[derive(Debug)]
pub(crate) struct Settlement {
    ctx: Option<SettleCtx>,
}

#[derive(Debug)]
struct SettleCtx {
    state: Arc<ProxyState>,
    key: LedgerKey,
    reserved: u64,
    base: ReceiptBase,
}

impl Settlement {
    pub(crate) const fn new(
        state: Arc<ProxyState>,
        key: LedgerKey,
        reserved: u64,
        base: ReceiptBase,
    ) -> Self {
        Self {
            ctx: Some(SettleCtx {
                state,
                key,
                reserved,
                base,
            }),
        }
    }

    /// Returns the whole reservation after a failure before dispatch. No receipt is issued.
    pub(crate) fn refund_unused(mut self) {
        if let Some(ctx) = self.ctx.take() {
            ctx.state.ledger.refund(&ctx.key, ctx.reserved);
        }
    }

    /// Settles the reservation and issues the receipt for the given outcome.
    ///
    /// Only a `succeeded` outcome with trusted usage can refund or overrun. Every other outcome
    /// keeps the full reservation charged.
    ///
    /// # Errors
    /// Returns [`ProxyError`] when the receipt cannot be signed or durably appended.
    #[cfg(test)]
    pub(crate) fn finish(
        self,
        outcome: ReceiptOutcome,
        usage: Option<UpstreamUsage>,
    ) -> Result<InferenceReceiptV1, ProxyError> {
        self.finish_with_envelope(outcome, usage, None)
    }

    /// Settles the reservation like [`Self::finish`], and binds the HPKE response digest when given.
    ///
    /// # Errors
    /// Returns [`ProxyError`] when the receipt cannot be signed or durably appended.
    pub(crate) fn finish_with_envelope(
        mut self,
        outcome: ReceiptOutcome,
        usage: Option<UpstreamUsage>,
        response_envelope_sha256: Option<String>,
    ) -> Result<InferenceReceiptV1, ProxyError> {
        let Some(ctx) = self.ctx.take() else {
            return Err(ProxyError::Internal("settlement already consumed"));
        };
        let usage = usage.filter(|u| {
            u.prompt_tokens <= MAX_SAFE_JSON_INT && u.completion_tokens <= MAX_SAFE_JSON_INT
        });
        let outcome = match (outcome, usage) {
            (ReceiptOutcome::Succeeded, None) => ReceiptOutcome::UsageUnknown,
            (other, _) => other,
        };
        let recorded = if outcome == ReceiptOutcome::Succeeded {
            usage
        } else {
            None
        };
        if let Some(u) = recorded {
            let actual = u.prompt_tokens.saturating_add(u.completion_tokens);
            if actual <= ctx.reserved {
                ctx.state
                    .ledger
                    .refund(&ctx.key, ctx.reserved.saturating_sub(actual));
            } else {
                ctx.state
                    .ledger
                    .charge_excess(&ctx.key, actual.saturating_sub(ctx.reserved));
            }
        }
        let _guard = ctx.state.begin_pending_receipt();
        ctx.state.issue_receipt(
            &ctx.base,
            ctx.reserved,
            recorded,
            outcome,
            response_envelope_sha256,
        )
    }
}

impl Drop for Settlement {
    fn drop(&mut self) {
        if let Some(ctx) = self.ctx.take() {
            // The full charge is kept. The receipt is best effort because no response is pending.
            // `issue_receipt` enqueues to OAGS export strictly after durable append succeeds.
            // Offload to a blocking thread whenever a Tokio runtime is active so durable fsync
            // never stalls an async worker (whether dropped before upstream headers or mid-stream).
            let pending_guard = ctx.state.begin_pending_receipt();
            let issue = move || {
                let _guard = pending_guard;
                let _ = ctx.state.issue_receipt(
                    &ctx.base,
                    ctx.reserved,
                    None,
                    ReceiptOutcome::ClientAborted,
                    None,
                );
            };
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                let _detached = handle.spawn_blocking(issue);
            } else {
                issue();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::test_support::offline_state;
    use ballast_core::BackendKind;
    use ballast_crypto::receipt::verify_receipt;
    use std::error::Error;

    fn base() -> ReceiptBase {
        ReceiptBase {
            request_id: "req_1".to_string(),
            grant_id: "grt_1".to_string(),
            tenant_id: "tenant-a".to_string(),
            model_id: "test-model".to_string(),
        }
    }

    fn key(grant: &str) -> LedgerKey {
        LedgerKey {
            issuer_id: "issuer-1".to_string(),
            grant_id: grant.to_string(),
        }
    }

    #[test]
    fn receipts_form_a_signed_hash_chain() -> Result<(), Box<dyn Error>> {
        let (state, _issuer, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let first = state.issue_receipt(&base(), 155, None, ReceiptOutcome::UsageUnknown, None)?;
        let second = state.issue_receipt(&base(), 155, None, ReceiptOutcome::UsageUnknown, None)?;
        assert_eq!(first.seq, 1);
        assert_eq!(first.prev_receipt_sha256, None);
        assert_eq!(second.seq, 2);
        let expected_prev = sha256_hex(&serde_json::to_vec(&first)?)?;
        assert_eq!(
            second.prev_receipt_sha256.as_deref(),
            Some(expected_prev.as_str())
        );
        verify_receipt(&state.instance_key.verifying_key_bytes(), &first)?;
        verify_receipt(&state.instance_key.verifying_key_bytes(), &second)?;
        Ok(())
    }

    #[test]
    fn sha256_provider_matches_the_known_empty_digest() -> Result<(), ProxyError> {
        assert_eq!(
            sha256_hex(b"")?,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        Ok(())
    }

    #[test]
    fn success_refunds_unused_tokens_and_overrun_is_charged() -> Result<(), Box<dyn Error>> {
        let (state, _issuer, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let k = key("g-ok");
        state.ledger.reserve(
            &k,
            155,
            1000,
            state.boot_unix() + 10_000,
            &state.clock,
            state.boot_unix(),
        )?;
        let settle = Settlement::new(Arc::clone(&state), k.clone(), 155, base());
        let usage = UpstreamUsage {
            prompt_tokens: 10,
            completion_tokens: 5,
        };
        settle.finish(ReceiptOutcome::Succeeded, Some(usage))?;
        assert_eq!(state.ledger.spent(&k), Some(15));

        let over = key("g-over");
        state.ledger.reserve(
            &over,
            10,
            1000,
            state.boot_unix() + 10_000,
            &state.clock,
            state.boot_unix(),
        )?;
        let settle = Settlement::new(Arc::clone(&state), over.clone(), 10, base());
        let usage = UpstreamUsage {
            prompt_tokens: 30,
            completion_tokens: 20,
        };
        settle.finish(ReceiptOutcome::Succeeded, Some(usage))?;
        assert_eq!(state.ledger.spent(&over), Some(50));
        Ok(())
    }

    #[test]
    fn failure_and_abort_keep_the_full_charge() -> Result<(), Box<dyn Error>> {
        let (state, _issuer, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let k = key("g-fail");
        state.ledger.reserve(
            &k,
            155,
            1000,
            state.boot_unix() + 10_000,
            &state.clock,
            state.boot_unix(),
        )?;
        let settle = Settlement::new(Arc::clone(&state), k.clone(), 155, base());
        let receipt = settle.finish(ReceiptOutcome::UpstreamError, None)?;
        assert_eq!(receipt.outcome, ReceiptOutcome::UpstreamError);
        assert_eq!(state.ledger.spent(&k), Some(155));

        let abort = key("g-abort");
        state.ledger.reserve(
            &abort,
            155,
            1000,
            state.boot_unix() + 10_000,
            &state.clock,
            state.boot_unix(),
        )?;
        let settle = Settlement::new(Arc::clone(&state), abort.clone(), 155, base());
        drop(settle);
        assert_eq!(state.ledger.spent(&abort), Some(155));
        Ok(())
    }

    #[test]
    fn refund_unused_returns_the_whole_reservation() -> Result<(), Box<dyn Error>> {
        let (state, _issuer, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let k = key("g-refund");
        state.ledger.reserve(
            &k,
            155,
            1000,
            state.boot_unix() + 10_000,
            &state.clock,
            state.boot_unix(),
        )?;
        Settlement::new(Arc::clone(&state), k.clone(), 155, base()).refund_unused();
        assert_eq!(state.ledger.spent(&k), Some(0));
        Ok(())
    }

    #[test]
    fn durable_log_holds_boot_record_then_one_line_per_receipt() -> Result<(), Box<dyn Error>> {
        let log_dir = tempfile::tempdir()?;
        let path = log_dir.path().to_path_buf();
        let (state, _issuer, _w) = offline_state(BackendKind::Vllm, move |c| {
            c.receipt_log_dir = Some(path);
        })?;
        state.issue_receipt(&base(), 1, None, ReceiptOutcome::UsageUnknown, None)?;
        let file = std::fs::read_dir(log_dir.path())?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|e| e == "jsonl"))
            .ok_or("missing log")?;
        let lines = std::fs::read_to_string(&file)?;
        assert_eq!(lines.lines().count(), 2);
        Ok(())
    }

    #[test]
    fn failed_append_poisons_the_log_and_later_appends_fail_closed() -> Result<(), Box<dyn Error>> {
        let log_dir = tempfile::tempdir()?;
        let path = log_dir.path().join("readonly.jsonl");
        std::fs::write(&path, b"")?;
        let mut log = ReceiptLog {
            file: File::open(&path)?,
            poisoned: false,
        };
        assert!(log.append(b"{\"seq\":1}").is_err());
        assert!(log.poisoned);
        assert!(log.append(b"{\"seq\":1}").is_err());
        assert_eq!(std::fs::read(&path)?.len(), 0);
        Ok(())
    }
}
