// SPDX-License-Identifier: Apache-2.0

//! Hash-chained signed receipts, the durable fsynced receipt log, and the OAGS settlement guard.

use crate::chat::UpstreamUsage;
use crate::ledger::LedgerKey;
use crate::state::{lock, ResolvedModel};
use crate::{ProxyError, ProxyState};
use ballast_core::schema::MAX_SAFE_JSON_INT;
use ballast_core::schema::{
    InferenceReceiptPayloadV1, InferenceReceiptV1, ReceiptOutcome, RECEIPT_SCHEMA_VERSION,
};
use ballast_crypto::keys::derive_tenant_hmac;
#[cfg(unix)]
use ballast_crypto::ledger::PinnedLedgerDir as LedgerDirHandle;
use ballast_crypto::ledger::{MAX_LEDGER_FILE_BYTES, MAX_LEDGER_LINE_BYTES, MAX_LEDGER_SEGMENTS};
use ballast_crypto::receipt::sign_receipt;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::OwnedSemaphorePermit;
use tokio_rustls::rustls::crypto::aws_lc_rs::default_provider;
use tokio_rustls::rustls::{CipherSuite, SupportedCipherSuite};

#[cfg(not(unix))]
#[derive(Debug)]
struct LedgerDirHandle {
    dir: std::path::PathBuf,
}

#[cfg(not(unix))]
impl LedgerDirHandle {
    fn open(dir: &Path) -> Result<Self, ProxyError> {
        let meta = std::fs::symlink_metadata(dir)?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(ProxyError::ReceiptLog(
                "receipt log directory must be a real directory",
            ));
        }
        Ok(Self {
            dir: dir.to_path_buf(),
        })
    }

    fn create_file_0600(&self, name: &str) -> Result<File, std::io::Error> {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.dir.join(name))
    }

    fn exists_nofollow(&self, name: &str) -> Result<bool, std::io::Error> {
        match std::fs::symlink_metadata(self.dir.join(name)) {
            Ok(_) => Ok(true),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(err),
        }
    }

    fn link_at(&self, src_name: &str, dst_name: &str) -> Result<(), std::io::Error> {
        std::fs::hard_link(self.dir.join(src_name), self.dir.join(dst_name))
    }

    fn unlink_at(&self, name: &str) -> Result<(), std::io::Error> {
        std::fs::remove_file(self.dir.join(name))
    }

    fn fsync(&self) -> Result<(), std::io::Error> {
        Ok(())
    }
}

/// Append-only, segment-rotating receipt log. Every line is fsynced before the response is
/// released, and segment rollover publishes via an exclusive `0o600` temp file + `linkat`
/// relative to an FD-pinned directory descriptor (`O_RDONLY | O_DIRECTORY | O_NOFOLLOW |
/// O_CLOEXEC`).
///
/// After any failed write, sync, or rollover the log is poisoned. A poisoned log refuses every
/// later append, so a receipt sequence number is never reused on a file of uncertain content.
#[derive(Debug)]
pub(crate) struct ReceiptLog {
    dir_fd: LedgerDirHandle,
    boot_unix: u64,
    key_prefix: String,
    boot_bundle_line: Vec<u8>,
    segment_max_bytes: u64,
    segment_index: usize,
    bytes_written: u64,
    receipts_in_segment: u64,
    file: File,
    poisoned: bool,
}

impl ReceiptLog {
    /// Creates `<dir>/receipts-<boot_unix>-<key_prefix>.jsonl` with mode `0o600` via an
    /// FD-pinned directory handle, fsyncs the directory so the new name is durable, and writes
    /// the boot attestation bundle as line 1.
    ///
    /// Enforces `segment_max_bytes >= (boot_bundle_json.len() + 1) + (MAX_LEDGER_LINE_BYTES + 1)`
    /// and `<= MAX_LEDGER_FILE_BYTES` so every segment can hold line 1 plus at least one
    /// maximum-sized receipt line including its trailing newline.
    pub(crate) fn create(
        dir: &Path,
        boot_unix: u64,
        audience: &str,
        boot_bundle_json: &[u8],
        segment_max_bytes: u64,
    ) -> Result<Self, ProxyError> {
        let boot_line_len = u64::try_from(boot_bundle_json.len())
            .ok()
            .and_then(|n| n.checked_add(1))
            .ok_or(ProxyError::ReceiptLog("boot bundle line length overflow"))?;
        let max_receipt_line = u64::try_from(MAX_LEDGER_LINE_BYTES)
            .ok()
            .and_then(|n| n.checked_add(1))
            .ok_or(ProxyError::ReceiptLog("max ledger line constant overflow"))?;
        let min_segment_bytes = boot_line_len
            .checked_add(max_receipt_line)
            .ok_or(ProxyError::ReceiptLog("segment bound overflow"))?;
        if segment_max_bytes < min_segment_bytes || segment_max_bytes > MAX_LEDGER_FILE_BYTES {
            return Err(ProxyError::ReceiptLog(
                "receipt_segment_max_bytes is smaller than boot bundle plus one max receipt line",
            ));
        }
        Self::create_inner(
            dir,
            boot_unix,
            audience,
            boot_bundle_json,
            segment_max_bytes,
        )
    }

    #[cfg(test)]
    pub(crate) fn create_with_small_limit_for_test(
        dir: &Path,
        boot_unix: u64,
        audience: &str,
        boot_bundle_json: &[u8],
        segment_max_bytes: u64,
    ) -> Result<Self, ProxyError> {
        Self::create_inner(
            dir,
            boot_unix,
            audience,
            boot_bundle_json,
            segment_max_bytes,
        )
    }

    fn create_inner(
        dir: &Path,
        boot_unix: u64,
        audience: &str,
        boot_bundle_json: &[u8],
        segment_max_bytes: u64,
    ) -> Result<Self, ProxyError> {
        if boot_bundle_json.is_empty()
            || boot_bundle_json.len() > MAX_LEDGER_LINE_BYTES
            || boot_bundle_json.contains(&b'\n')
            || boot_bundle_json.contains(&b'\r')
        {
            return Err(ProxyError::ReceiptLog("boot bundle line is invalid"));
        }
        let dir_fd = LedgerDirHandle::open(dir)?;
        let key_prefix = audience.get(..16).unwrap_or(audience).to_string();
        let seg0_name = format!("receipts-{boot_unix}-{key_prefix}.jsonl");
        let mut file = dir_fd.create_file_0600(&seg0_name)?;
        dir_fd
            .fsync()
            .map_err(|_| ProxyError::ReceiptLog("directory fsync failed"))?;

        let cap = boot_bundle_json
            .len()
            .checked_add(1)
            .ok_or(ProxyError::ReceiptLog("boot bundle line length overflow"))?;
        let mut boot_bundle_line = Vec::with_capacity(cap);
        boot_bundle_line.extend_from_slice(boot_bundle_json);
        boot_bundle_line.push(b'\n');
        let boot_line_len = u64::try_from(boot_bundle_line.len())
            .map_err(|_| ProxyError::ReceiptLog("boot bundle line length overflow"))?;

        file.write_all(&boot_bundle_line)
            .map_err(|_| ProxyError::ReceiptLog("boot bundle write failed"))?;
        file.sync_data()
            .map_err(|_| ProxyError::ReceiptLog("boot bundle fsync failed"))?;

        Ok(Self {
            dir_fd,
            boot_unix,
            key_prefix,
            boot_bundle_line,
            segment_max_bytes,
            segment_index: 0,
            bytes_written: boot_line_len,
            receipts_in_segment: 0,
            file,
            poisoned: false,
        })
    }

    /// Appends one signed receipt JSON line, rotating atomically to `.seg-<N:06>.jsonl` when
    /// adding this line would exceed `segment_max_bytes` and the active segment already holds at
    /// least one receipt.
    ///
    /// Note on post-publication errors: if `linkat` succeeds and the subsequent `unlinkat` or
    /// `dir_fd` `fsync` fails, this returns an error and permanently poisons the log, while the
    /// newly published segment containing that receipt may already exist on disk.
    ///
    /// # Errors
    /// Returns [`ProxyError::ReceiptLog`] when the log is already poisoned, the line is invalid,
    /// the segment limit is reached, or any write, sync, or rollover step fails. Any failure
    /// poisons the log.
    pub(crate) fn append_receipt(&mut self, json: &[u8]) -> Result<(), ProxyError> {
        if self.poisoned {
            return Err(ProxyError::ReceiptLog("receipt log is poisoned"));
        }
        if json.is_empty()
            || json.len() > MAX_LEDGER_LINE_BYTES
            || json.contains(&b'\n')
            || json.contains(&b'\r')
        {
            self.poisoned = true;
            return Err(ProxyError::ReceiptLog("receipt line is invalid"));
        }
        let line_cap = json
            .len()
            .checked_add(1)
            .ok_or(ProxyError::ReceiptLog("receipt line length overflow"))?;
        let line_len = u64::try_from(line_cap)
            .map_err(|_| ProxyError::ReceiptLog("receipt line length overflow"))?;
        let mut line = Vec::with_capacity(line_cap);
        line.extend_from_slice(json);
        line.push(b'\n');

        if self.receipts_in_segment > 0
            && self.bytes_written.saturating_add(line_len) > self.segment_max_bytes
        {
            if let Err(err) = self.rollover_inner(&line, line_len) {
                self.poisoned = true;
                return Err(err);
            }
            return Ok(());
        }

        let result = self
            .file
            .write_all(&line)
            .map_err(|_| ProxyError::ReceiptLog("append failed"))
            .and_then(|()| {
                self.file
                    .sync_data()
                    .map_err(|_| ProxyError::ReceiptLog("fsync failed"))
            });
        if let Err(err) = result {
            self.poisoned = true;
            return Err(err);
        }
        self.bytes_written = self.bytes_written.saturating_add(line_len);
        self.receipts_in_segment = self.receipts_in_segment.saturating_add(1);
        Ok(())
    }

    /// Performs crash-safe segment rollover relative to the FD-pinned directory handle.
    ///
    /// If `link_at` succeeds, `dir_fd.fsync()` is always executed even if `unlink_at` fails. A
    /// post-publication failure (`unlink_at` or `dir_fd.fsync`) returns an error (and callers
    /// poison the log), meaning the published segment containing `line` may already exist on disk.
    fn rollover_inner(&mut self, line: &[u8], line_len: u64) -> Result<(), ProxyError> {
        self.file
            .sync_all()
            .map_err(|_| ProxyError::ReceiptLog("segment fsync failed"))?;
        let next_index = self
            .segment_index
            .checked_add(1)
            .filter(|&idx| idx < MAX_LEDGER_SEGMENTS)
            .ok_or(ProxyError::ReceiptLog(
                "maximum ledger segment count reached",
            ))?;

        let tmp_name = format!(
            ".receipts-{}-{}.seg-{next_index:06}.tmp",
            self.boot_unix, self.key_prefix
        );
        let final_name = format!(
            "receipts-{}-{}.seg-{next_index:06}.jsonl",
            self.boot_unix, self.key_prefix
        );
        match self.dir_fd.exists_nofollow(&final_name) {
            Ok(false) => {}
            Ok(true) => {
                return Err(ProxyError::ReceiptLog(
                    "rotated segment destination already exists",
                ));
            }
            Err(_) => {
                return Err(ProxyError::ReceiptLog(
                    "rotated segment destination check failed",
                ));
            }
        }

        let mut tmp_file = self
            .dir_fd
            .create_file_0600(&tmp_name)
            .map_err(|_| ProxyError::ReceiptLog("create rotated segment temp file failed"))?;

        if tmp_file
            .write_all(&self.boot_bundle_line)
            .and_then(|()| tmp_file.write_all(line))
            .and_then(|()| tmp_file.sync_all())
            .is_err()
        {
            drop(tmp_file);
            let _ = self.dir_fd.unlink_at(&tmp_name);
            return Err(ProxyError::ReceiptLog(
                "write or fsync rotated segment temp file failed",
            ));
        }

        if self.dir_fd.link_at(&tmp_name, &final_name).is_err() {
            drop(tmp_file);
            let _ = self.dir_fd.unlink_at(&tmp_name);
            return Err(ProxyError::ReceiptLog("publish rotated segment failed"));
        }

        // Once linkat has published final_name, always fsync the directory even if unlinkat fails.
        let unlink_res = self.dir_fd.unlink_at(&tmp_name);
        let dir_sync_res = self.dir_fd.fsync();
        if unlink_res.is_err() {
            return Err(ProxyError::ReceiptLog(
                "remove rotated segment temp file failed",
            ));
        }
        if dir_sync_res.is_err() {
            return Err(ProxyError::ReceiptLog("directory fsync failed"));
        }

        let boot_len = u64::try_from(self.boot_bundle_line.len())
            .map_err(|_| ProxyError::ReceiptLog("boot bundle line length overflow"))?;
        let new_bytes = boot_len
            .checked_add(line_len)
            .ok_or(ProxyError::ReceiptLog("segment byte count overflow"))?;

        self.file = tmp_file;
        self.segment_index = next_index;
        self.bytes_written = new_bytes;
        self.receipts_in_segment = 1;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn segment_filename(&self, index: usize) -> String {
        if index == 0 {
            format!("receipts-{}-{}.jsonl", self.boot_unix, self.key_prefix)
        } else {
            format!(
                "receipts-{}-{}.seg-{index:06}.jsonl",
                self.boot_unix, self.key_prefix
            )
        }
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
        let adapter_manifest_sha256 = self
            .resolve_served_model(&base.model_id)
            .ok_or(ProxyError::Internal(
                "receipt model_id is not served by this instance",
            ))?
            .into_adapter_sha256();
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
            adapter_manifest_sha256,
        };
        let signature = match sign_receipt(&self.instance_key, &payload) {
            Ok(sig) => sig,
            Err(err) => {
                self.metrics.inc_receipt_failed();
                return Err(err.into());
            }
        };
        let pq = self
            .instance_key
            .hybrid
            .as_ref()
            .map(|key| {
                key.sign(
                    &payload
                        .signing_bytes()
                        .map_err(|e| ballast_crypto::CryptoError::Schema(e.to_string()))?,
                    false,
                )
            })
            .transpose()?;
        let mut receipt = payload.into_signed(signature);
        receipt.mldsa87_signature_base64 = pq;
        let line = match serde_json::to_vec(&receipt) {
            Ok(line) => line,
            Err(err) => {
                self.metrics.inc_receipt_failed();
                return Err(err.into());
            }
        };
        if let Some(log) = chain.log.as_mut() {
            if let Err(err) = log.append_receipt(&line) {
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

    #[cfg(test)]
    pub(crate) fn set_receipt_segment_max_bytes_for_test(
        &self,
        max_bytes: u64,
    ) -> Result<(), ProxyError> {
        let mut chain = lock(&self.receipts)?;
        if let Some(log) = chain.log.as_mut() {
            log.segment_max_bytes = max_bytes;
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
    let pending = settlement
        .ctx
        .as_ref()
        .map(|c| c.state.begin_pending_receipt());
    let joined = tokio::task::spawn_blocking(move || {
        let _pending = pending;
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
    pub(crate) tenant: Option<crate::ratelimit::Guard>,
    ctx: Option<SettleCtx>,
}

#[derive(Debug)]
struct SettleCtx {
    state: Arc<ProxyState>,
    key: LedgerKey,
    reserved: u64,
    base: ReceiptBase,
    expected_model: Option<ResolvedModel>,
}

impl Settlement {
    pub(crate) const fn new(
        state: Arc<ProxyState>,
        key: LedgerKey,
        reserved: u64,
        base: ReceiptBase,
    ) -> Self {
        Self {
            tenant: None,
            ctx: Some(SettleCtx {
                state,
                key,
                reserved,
                base,
                expected_model: None,
            }),
        }
    }

    /// Binds the planner-resolved adapter manifest digest (`None` for base model) onto this
    /// settlement so receipt issuance cross-checks it fail-closed.
    pub(crate) fn with_adapter_manifest_sha256(mut self, digest: Option<String>) -> Self {
        if let Some(ref mut ctx) = self.ctx {
            ctx.expected_model = Some(match digest {
                None => ResolvedModel::Base,
                Some(sha) => ResolvedModel::Adapter(sha),
            });
        }
        self
    }

    /// Returns the expected model ID bound to this settlement.
    pub(crate) fn model_id(&self) -> Option<&str> {
        self.ctx.as_ref().map(|ctx| ctx.base.model_id.as_str())
    }

    /// Returns the whole reservation after a failure before dispatch. No receipt is issued.
    pub(crate) fn refund_unused(mut self) {
        if let Some(ctx) = self.ctx.take() {
            if let Some(g) = self.tenant.as_mut() {
                g.reconcile(0);
            }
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
        if let Some(ref expected_model) = ctx.expected_model {
            let resolved = ctx.state.resolve_served_model(&ctx.base.model_id);
            if resolved.as_ref() != Some(expected_model) {
                return Err(ProxyError::Internal(
                    "settlement adapter digest mismatch with served model",
                ));
            }
        }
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
            if let Some(g) = self.tenant.as_mut() {
                g.reconcile(actual);
            }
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
            // Register before spawning so shutdown sees queued writes as soon as abort joins.
            let pending_guard = ctx.state.begin_pending_receipt();
            let outcome = if ctx
                .state
                .interrupted
                .load(std::sync::atomic::Ordering::Acquire)
            {
                ReceiptOutcome::UpstreamError
            } else {
                ReceiptOutcome::ClientAborted
            };
            let issue = move || {
                let _guard = pending_guard;
                let _ = ctx
                    .state
                    .issue_receipt(&ctx.base, ctx.reserved, None, outcome, None);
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
    fn interrupted_settlement_is_an_upstream_error() -> Result<(), Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let (state, _issuer, _weights) = offline_state(BackendKind::Vllm, |cfg| {
            cfg.receipt_log_dir = Some(dir.path().to_owned());
        })?;
        state
            .interrupted
            .store(true, std::sync::atomic::Ordering::Release);
        drop(Settlement::new(state, key("deadline"), 42, base()));
        let log = std::fs::read_dir(dir.path())?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|e| e == "jsonl"))
            .ok_or("missing log")?;
        let text = std::fs::read_to_string(log)?;
        let receipt: InferenceReceiptV1 =
            serde_json::from_str(text.lines().nth(1).ok_or("missing receipt")?)?;
        assert_eq!(receipt.outcome, ReceiptOutcome::UpstreamError);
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

    fn assert_no_tmp_files(dir: &Path) -> Result<(), Box<dyn Error>> {
        for entry in std::fs::read_dir(dir)? {
            let name = entry?.file_name().to_string_lossy().into_owned();
            assert!(
                !Path::new(&name)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("tmp")),
                "unexpected leftover temp file: {name}"
            );
        }
        Ok(())
    }

    #[test]
    fn failed_append_poisons_the_log_and_later_appends_fail_closed() -> Result<(), Box<dyn Error>> {
        let log_dir = tempfile::tempdir()?;
        let path = log_dir.path().join("readonly.jsonl");
        std::fs::write(&path, b"")?;
        let mut log = ReceiptLog {
            dir_fd: LedgerDirHandle::open(log_dir.path())?,
            boot_unix: 1_700_000_000,
            key_prefix: "0123456789abcdef".to_string(),
            boot_bundle_line: b"{}\n".to_vec(),
            segment_max_bytes: 1024,
            segment_index: 0,
            bytes_written: 3,
            receipts_in_segment: 0,
            file: File::open(&path)?,
            poisoned: false,
        };
        assert!(log.append_receipt(b"{\"seq\":1}").is_err());
        assert!(log.poisoned);
        assert!(log.append_receipt(b"{\"seq\":1}").is_err());
        assert_eq!(std::fs::read(&path)?.len(), 0);
        Ok(())
    }

    #[test]
    fn startup_segment_max_bytes_lower_bound_is_enforced() -> Result<(), Box<dyn Error>> {
        let log_dir = tempfile::tempdir()?;
        let boot_json = br#"{"boot":"bundle"}"#;
        let boot_line_len = u64::try_from(boot_json.len())?
            .checked_add(1)
            .ok_or("overflow")?;
        let max_receipt_line_len = u64::try_from(MAX_LEDGER_LINE_BYTES)?
            .checked_add(1)
            .ok_or("overflow")?;
        let min_bytes = boot_line_len
            .checked_add(max_receipt_line_len)
            .ok_or("overflow")?;

        let too_small = ReceiptLog::create(
            log_dir.path(),
            1_700_000_001,
            "0123456789abcdef0123456789abcdef",
            boot_json,
            min_bytes.saturating_sub(1),
        );
        assert!(matches!(too_small, Err(ProxyError::ReceiptLog(_))));

        let exact = ReceiptLog::create(
            log_dir.path(),
            1_700_000_002,
            "0123456789abcdef0123456789abcdef",
            boot_json,
            min_bytes,
        )?;
        assert_eq!(exact.bytes_written, boot_line_len);
        assert_no_tmp_files(log_dir.path())?;
        Ok(())
    }

    #[test]
    fn rotates_across_three_or_more_segments_and_verifies_end_to_end() -> Result<(), Box<dyn Error>>
    {
        let log_dir = tempfile::tempdir()?;
        let dir_path = log_dir.path().to_path_buf();
        let (state, _issuer, _w) = offline_state(BackendKind::Vllm, move |c| {
            c.receipt_log_dir = Some(dir_path);
        })?;

        // Issue receipt 1 first to measure exact serialized line sizes, then set a tight segment
        // cap so every 2 receipts trigger atomic rollover.
        let r1 = state.issue_receipt(&base(), 10, None, ReceiptOutcome::UsageUnknown, None)?;
        let r1_len = serde_json::to_vec(&r1)?.len().saturating_add(1);
        let seg0_path = {
            let chain = lock(&state.receipts)?;
            log_dir.path().join(
                chain
                    .log
                    .as_ref()
                    .ok_or("missing receipt log")?
                    .segment_filename(0),
            )
        };
        let seg0_boot_len = std::fs::read(&seg0_path)?.len().saturating_sub(r1_len);
        let tight_cap = u64::try_from(seg0_boot_len.saturating_add(r1_len.saturating_mul(2)))?;
        state.set_receipt_segment_max_bytes_for_test(tight_cap)?;

        let mut last = r1;
        for _ in 2..=6 {
            last = state.issue_receipt(&base(), 10, None, ReceiptOutcome::UsageUnknown, None)?;
        }
        assert_eq!(last.seq, 6);

        let (seg_paths, seg_index) = {
            let chain = lock(&state.receipts)?;
            let log = chain.log.as_ref().ok_or("missing receipt log")?;
            let paths = (0..=log.segment_index)
                .map(|idx| log_dir.path().join(log.segment_filename(idx)))
                .collect::<Vec<_>>();
            (paths, log.segment_index)
        };
        assert!(seg_index >= 2, "expected >= 3 segments, got {seg_index}");
        assert_no_tmp_files(log_dir.path())?;

        let seg0_first_line = std::fs::read_to_string(seg_paths.first().ok_or("seg0")?)?
            .lines()
            .next()
            .ok_or("missing seg0 line 1")?
            .to_string();
        for p in &seg_paths {
            let content = std::fs::read_to_string(p)?;
            assert_eq!(
                content.lines().next().ok_or("missing line 1")?,
                seg0_first_line
            );
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(p)?.permissions().mode() & 0o777;
                assert_eq!(mode, 0o600);
            }
        }

        let path_refs = seg_paths
            .iter()
            .map(std::path::PathBuf::as_path)
            .collect::<Vec<_>>();
        let pubkey = state.instance_key.verifying_key_base64();
        let last_bytes = serde_json::to_vec(&last)?;
        let expected_head = sha256_hex(&last_bytes)?;
        let checkpoint = ballast_crypto::ledger::LedgerCheckpoint {
            policy: ballast_crypto::receipt::VerificationPolicy::default(),
            expected_min_seq: Some(6),
            expected_head_sha256: Some(expected_head),
        };
        let summary = ballast_crypto::ledger::verify_receipt_ledger_segments_with_checkpoint(
            &path_refs,
            &pubkey,
            &checkpoint,
        )?;
        assert_eq!(summary.receipt_count, 6);
        assert_eq!(summary.last_seq, 6);

        let evidence_out = log_dir.path().join("evidence.json");
        let exported = ballast_crypto::evidence::export_evidence_bundle_segments(
            &path_refs,
            &pubkey,
            &checkpoint,
            &evidence_out,
        )?;
        let verified = ballast_crypto::evidence::verify_evidence_bundle_segments(
            &evidence_out,
            &path_refs,
            &pubkey,
            &checkpoint,
        )?;
        assert_eq!(verified, exported);
        assert_no_tmp_files(log_dir.path())?;
        Ok(())
    }

    #[test]
    fn rollover_failure_poisons_log_and_preserves_existing_files() -> Result<(), Box<dyn Error>> {
        // Case 1: pre-existing destination segment blocks hard_link/linkat publication.
        let dir1 = tempfile::tempdir()?;
        let boot = br#"{"boot":"bundle-1"}"#;
        let receipt = br#"{"seq":1,"data":"aaaaaaaaaaaaaaaaaaaa"}"#;
        let cap = u64::try_from(
            boot.len()
                .saturating_add(1)
                .saturating_add(receipt.len())
                .saturating_add(1),
        )?;
        let mut log1 = ReceiptLog::create_with_small_limit_for_test(
            dir1.path(),
            1_700_000_010,
            "abcdef0123456789abcdef0123456789",
            boot,
            cap,
        )?;
        log1.append_receipt(receipt)?;
        let conflict_seg1 = dir1.path().join(log1.segment_filename(1));
        std::fs::write(&conflict_seg1, b"existing-seg1")?;
        assert!(matches!(
            log1.append_receipt(receipt),
            Err(ProxyError::ReceiptLog(_))
        ));
        assert!(log1.poisoned);
        assert_eq!(std::fs::read(&conflict_seg1)?, b"existing-seg1");
        assert_no_tmp_files(dir1.path())?;
        assert!(matches!(
            log1.append_receipt(receipt),
            Err(ProxyError::ReceiptLog("receipt log is poisoned"))
        ));

        // Case 2: pre-existing leftover .tmp file blocks O_CREAT | O_EXCL temp creation.
        let dir2 = tempfile::tempdir()?;
        let mut log2 = ReceiptLog::create_with_small_limit_for_test(
            dir2.path(),
            1_700_000_011,
            "abcdef0123456789abcdef0123456789",
            boot,
            cap,
        )?;
        log2.append_receipt(receipt)?;
        let leftover_tmp = dir2
            .path()
            .join(".receipts-1700000011-abcdef0123456789.seg-000001.tmp");
        std::fs::write(&leftover_tmp, b"leftover-tmp")?;
        assert!(matches!(
            log2.append_receipt(receipt),
            Err(ProxyError::ReceiptLog(_))
        ));
        assert!(log2.poisoned);
        assert_eq!(std::fs::read(&leftover_tmp)?, b"leftover-tmp");
        assert!(!dir2.path().join(log2.segment_filename(1)).exists());
        assert!(matches!(
            log2.append_receipt(receipt),
            Err(ProxyError::ReceiptLog("receipt log is poisoned"))
        ));

        // Case 3: segment limit reached poisons log.
        let dir3 = tempfile::tempdir()?;
        let mut log3 = ReceiptLog::create_with_small_limit_for_test(
            dir3.path(),
            1_700_000_012,
            "abcdef0123456789abcdef0123456789",
            boot,
            cap,
        )?;
        log3.append_receipt(receipt)?;
        log3.segment_index = MAX_LEDGER_SEGMENTS.saturating_sub(1);
        assert!(matches!(
            log3.append_receipt(receipt),
            Err(ProxyError::ReceiptLog(
                "maximum ledger segment count reached"
            ))
        ));
        assert!(log3.poisoned);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn rollover_survives_directory_rename_via_pinned_dir_fd_and_rejects_writable_dir(
    ) -> Result<(), Box<dyn Error>> {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir()?;
        let bad_dir = tmp.path().join("group-writable");
        std::fs::create_dir(&bad_dir)?;
        std::fs::set_permissions(&bad_dir, std::fs::Permissions::from_mode(0o770))?;
        assert!(ReceiptLog::create_with_small_limit_for_test(
            &bad_dir,
            1_700_000_020,
            "abcdef0123456789abcdef0123456789",
            br#"{"boot":"bundle"}"#,
            1024,
        )
        .is_err());

        let live_dir = tmp.path().join("live-dir");
        std::fs::create_dir(&live_dir)?;
        std::fs::set_permissions(&live_dir, std::fs::Permissions::from_mode(0o700))?;
        let dir_for_state = live_dir.clone();
        let (state, _issuer, _w) = offline_state(BackendKind::Vllm, move |c| {
            c.receipt_log_dir = Some(dir_for_state);
        })?;

        let r1 = state.issue_receipt(&base(), 10, None, ReceiptOutcome::UsageUnknown, None)?;
        let r1_len = serde_json::to_vec(&r1)?.len().saturating_add(1);
        let (seg0_name, seg1_name, seg0_len) = {
            let chain = lock(&state.receipts)?;
            let log = chain.log.as_ref().ok_or("missing receipt log")?;
            let seg0_name = log.segment_filename(0);
            let seg1_name = log.segment_filename(1);
            let len = std::fs::read(live_dir.join(&seg0_name))?.len();
            (seg0_name, seg1_name, len)
        };
        let tight_cap = u64::try_from(seg0_len.saturating_add(r1_len.saturating_sub(1)))?;
        state.set_receipt_segment_max_bytes_for_test(tight_cap)?;

        // Rename the directory and replace the old path with a decoy directory before rollover.
        let renamed_dir = tmp.path().join("renamed-dir");
        std::fs::rename(&live_dir, &renamed_dir)?;
        std::fs::create_dir(&live_dir)?;
        std::fs::set_permissions(&live_dir, std::fs::Permissions::from_mode(0o700))?;

        let r2 = state.issue_receipt(&base(), 10, None, ReceiptOutcome::UsageUnknown, None)?;
        assert_eq!(r2.seq, 2);

        let renamed_seg0 = renamed_dir.join(&seg0_name);
        let renamed_seg1 = renamed_dir.join(&seg1_name);
        assert!(renamed_seg1.exists());
        assert!(!live_dir.join(&seg1_name).exists());
        assert_no_tmp_files(&renamed_dir)?;

        let pubkey = state.instance_key.verifying_key_base64();
        let expected_head = sha256_hex(&serde_json::to_vec(&r2)?)?;
        let cp = ballast_crypto::ledger::LedgerCheckpoint {
            policy: ballast_crypto::receipt::VerificationPolicy::default(),
            expected_min_seq: Some(2),
            expected_head_sha256: Some(expected_head),
        };
        let summary = ballast_crypto::ledger::verify_receipt_ledger_segments_with_checkpoint(
            &[&renamed_seg0, &renamed_seg1],
            &pubkey,
            &cp,
        )?;
        assert_eq!(summary.receipt_count, 2);
        assert_eq!(summary.last_seq, 2);
        Ok(())
    }
}
