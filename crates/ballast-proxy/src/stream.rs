// SPDX-License-Identifier: Apache-2.0

//! Bounded upstream-to-client event stream with one durable settlement.
//!
//! The stream sends sanitized frames as they arrive. Its terminal event is withheld until the
//! reservation is settled. For HPKE streams, the `fin = true` chunk and the receipt event go out
//! together, and only when settlement succeeds. Otherwise the stream ends without `fin`, and the
//! client fails closed.

use crate::chat::UpstreamUsage;
use crate::hpke_stream::{pad_frame, HpkeStreamSealer};
use crate::receipt::{settle_blocking, Settlement};
use crate::sse::{
    receipt_event, sanitized_error_event, SseKind, SseSanitizer, DONE_EVENT, MAX_STREAM_DURATION,
    MAX_STREAM_PLAINTEXT_BYTES,
};
use ballast_core::schema::ReceiptOutcome;
use bytes::Bytes;
use futures_util::stream;
use http_body_util::BodyExt;
use hyper::body::{Body, Frame};
use std::collections::VecDeque;
use std::time::Duration;
use tokio::sync::OwnedSemaphorePermit;
use tokio::time::{timeout, Instant};
use zeroize::Zeroizing;

/// Everything one stream needs besides its body.
#[derive(Debug)]
pub(crate) struct StreamSetup {
    pub(crate) kind: SseKind,
    pub(crate) include_usage: bool,
    pub(crate) allowed_tools: Vec<String>,
    pub(crate) idle_timeout: Duration,
    pub(crate) settlement: Settlement,
    pub(crate) permit: OwnedSemaphorePermit,
    pub(crate) sealer: Option<HpkeStreamSealer>,
}

/// State for one sanitized upstream event stream.
///
/// Dropping it before the end (client disconnect) drops the [`Settlement`], which charges the
/// full reservation and issues a `client_aborted` receipt on a blocking thread.
pub(crate) struct StreamState<B> {
    body: B,
    sanitizer: SseSanitizer,
    frames: VecDeque<Zeroizing<Vec<u8>>>,
    sealer: Option<HpkeStreamSealer>,
    settlement: Option<Settlement>,
    permit: Option<OwnedSemaphorePermit>,
    pending: VecDeque<Bytes>,
    sealed_plaintext_bytes: usize,
    upstream_done: bool,
    finished: bool,
    idle_timeout: Duration,
    deadline: Instant,
}

impl<B> StreamState<B>
where
    B: Body<Data = Bytes> + Unpin,
{
    /// Starts a stream over `body`. The absolute deadline starts now.
    pub(crate) fn new(body: B, setup: StreamSetup) -> Self {
        Self {
            body,
            sanitizer: SseSanitizer::new(setup.kind, setup.include_usage, setup.allowed_tools),
            frames: VecDeque::new(),
            sealer: setup.sealer,
            settlement: Some(setup.settlement),
            permit: Some(setup.permit),
            pending: VecDeque::new(),
            sealed_plaintext_bytes: 0,
            upstream_done: false,
            finished: false,
            idle_timeout: setup.idle_timeout,
            deadline: Instant::now()
                .checked_add(MAX_STREAM_DURATION)
                .unwrap_or_else(Instant::now),
        }
    }

    /// Settles the stream once and queues its terminal events.
    ///
    /// The settlement and the permit move into the blocking task together. The permit is released
    /// only after the settlement finishes.
    async fn close(&mut self, outcome: ReceiptOutcome) {
        self.finished = true;
        self.frames.clear();
        let usage: Option<UpstreamUsage> = self.sanitizer.usage();
        let (Some(settlement), permit) = (self.settlement.take(), self.permit.take()) else {
            return;
        };
        let terminal = terminal_plaintext(outcome);
        match self.sealer.take() {
            None => {
                let result = settle_blocking(settlement, permit, outcome, usage, None).await;
                let mut out = Zeroizing::new(Vec::new());
                match result
                    .ok()
                    .and_then(|receipt| serde_json::to_vec(&receipt).ok())
                {
                    Some(json) => {
                        out.extend_from_slice(&terminal);
                        receipt_event(&json, &mut out);
                    }
                    None => sanitized_error_event(&mut out),
                }
                self.pending.push_back(Bytes::copy_from_slice(&out));
            }
            Some(mut sealer) => {
                let Ok(fin_event) = sealer.seal(&terminal, true) else {
                    settle_silently(settlement, permit, ReceiptOutcome::UpstreamError, usage).await;
                    return;
                };
                let Ok(digest) = sealer.finish() else {
                    settle_silently(settlement, permit, ReceiptOutcome::UpstreamError, usage).await;
                    return;
                };
                let result =
                    settle_blocking(settlement, permit, outcome, usage, Some(digest)).await;
                // On failure neither the fin chunk nor the receipt is queued.
                if let Some(json) = result.ok().and_then(|r| serde_json::to_vec(&r).ok()) {
                    let mut out = Zeroizing::new(Vec::new());
                    out.extend_from_slice(&fin_event);
                    receipt_event(&json, &mut out);
                    self.pending.push_back(Bytes::copy_from_slice(&out));
                }
            }
        }
    }

    /// Ends the stream with the fixed upstream error.
    async fn fail(&mut self) {
        self.close(ReceiptOutcome::UpstreamError).await;
    }

    /// Emits one sanitized frame, sealing it when the stream is encrypted.
    async fn emit(&mut self, frame: Zeroizing<Vec<u8>>) {
        let event = match self.sealer.as_mut() {
            None => {
                self.pending.push_back(Bytes::copy_from_slice(&frame));
                return;
            }
            Some(sealer) => {
                let padded = pad_frame(&frame);
                // Reserve 64 bytes so the fixed terminal frame never pushes sealed plaintext past 16 MiB.
                let next_total = self.sealed_plaintext_bytes.saturating_add(padded.len());
                if next_total > MAX_STREAM_PLAINTEXT_BYTES.saturating_sub(64) {
                    self.fail().await;
                    return;
                }
                self.sealed_plaintext_bytes = next_total;
                sealer.seal(&padded, false)
            }
        };
        match event {
            Ok(event) => self.pending.push_back(Bytes::copy_from_slice(&event)),
            Err(_) => self.fail().await,
        }
    }
}

/// The fixed plaintext that ends a stream: `[DONE]` on success, a sanitized error otherwise.
fn terminal_plaintext(outcome: ReceiptOutcome) -> Zeroizing<Vec<u8>> {
    let mut out = Zeroizing::new(Vec::new());
    if outcome == ReceiptOutcome::Succeeded {
        out.extend_from_slice(DONE_EVENT);
    } else {
        sanitized_error_event(&mut out);
    }
    out
}

/// Settles a stream whose terminal chunk could not be sealed. The charge is kept and nothing is
/// sent, so the client fails closed.
async fn settle_silently(
    settlement: Settlement,
    permit: Option<OwnedSemaphorePermit>,
    outcome: ReceiptOutcome,
    usage: Option<UpstreamUsage>,
) {
    let _ = settle_blocking(settlement, permit, outcome, usage, None).await;
}

/// Produces the next client chunk. Each call yields at most one chunk, so backpressure applies.
pub(crate) async fn next_stream_chunk<B>(
    mut st: StreamState<B>,
) -> Option<(Result<Bytes, std::io::Error>, StreamState<B>)>
where
    B: Body<Data = Bytes> + Unpin,
{
    loop {
        if !st.finished && Instant::now() >= st.deadline {
            st.pending.clear();
            st.frames.clear();
            st.fail().await;
        }
        if let Some(chunk) = st.pending.pop_front() {
            return Some((Ok(chunk), st));
        }
        if st.finished {
            return None;
        }
        if let Some(frame) = st.frames.pop_front() {
            st.emit(frame).await;
            continue;
        }
        if st.upstream_done {
            st.close(ReceiptOutcome::Succeeded).await;
            continue;
        }
        let remaining = st.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            st.fail().await;
            continue;
        }
        let wait = st.idle_timeout.min(remaining);
        match timeout(wait, st.body.frame()).await {
            Ok(Some(Ok(frame))) => {
                let Ok(data) = Frame::into_data(frame) else {
                    continue;
                };
                if st.sanitizer.push(&data, &mut st.frames).is_err() {
                    st.frames.clear();
                    st.fail().await;
                } else if st.sanitizer.is_done() {
                    st.upstream_done = true;
                }
            }
            Err(_) | Ok(Some(Err(_)) | None) => st.fail().await,
        }
    }
}

/// Wraps a stream state as an axum body stream.
pub(crate) fn into_body_stream<B>(
    setup: StreamState<B>,
) -> impl futures_util::Stream<Item = Result<Bytes, std::io::Error>>
where
    B: Body<Data = Bytes> + Unpin,
{
    stream::unfold(setup, next_stream_chunk)
}

impl<B> Drop for StreamState<B> {
    fn drop(&mut self) {
        let Some(settlement) = self.settlement.take() else {
            return;
        };
        let permit = self.permit.take();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let _detached = handle.spawn_blocking(move || {
                drop(settlement);
                drop(permit);
            });
        } else {
            drop(settlement);
            drop(permit);
        }
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::arithmetic_side_effects)]
mod tests {
    use super::*;
    use crate::hpke_stream::{HpkeStreamReply, HpkeStreamSealer};
    use crate::ledger::LedgerKey;
    use crate::receipt::ReceiptBase;
    use crate::state::test_support::offline_state;
    use crate::ProxyState;
    use ballast_core::schema::{
        build_hpke_stream_aad_prefix, HpkeStreamChunkV1, InferenceReceiptV1, ReceiptOutcome,
    };
    use ballast_core::{AssuranceTier, BackendKind};
    use ballast_crypto::hpke::{
        setup_base_stream_recipient, HpkeStreamDigest, RecipientKeypair, StreamStatus,
    };
    use base64::engine::general_purpose::STANDARD;
    use base64::Engine as _;
    use futures_util::stream as fstream;
    use http_body_util::StreamBody;
    use hyper::body::Frame;
    use std::error::Error;
    use std::sync::Arc;
    use tokio::sync::Semaphore;

    type TestResult = Result<(), Box<dyn Error>>;

    const GRANT: &str = "grt_stream";
    const REQUEST: &str = "req_stream";
    const REQUEST_ENC: [u8; 32] = [7u8; 32];

    /// One in-memory upstream body. Each string is one HTTP data frame.
    fn body(frames: &[&str]) -> impl Body<Data = Bytes, Error = std::io::Error> + Unpin {
        let items: Vec<Result<Frame<Bytes>, std::io::Error>> = frames
            .iter()
            .map(|f| Ok(Frame::data(Bytes::from(f.as_bytes().to_vec()))))
            .collect();
        StreamBody::new(fstream::iter(items))
    }

    fn setup(
        state: &Arc<ProxyState>,
        kind: SseKind,
        sealer: Option<HpkeStreamSealer>,
        include_usage: bool,
    ) -> Result<StreamSetup, Box<dyn Error>> {
        let key = LedgerKey {
            issuer_id: "issuer-1".to_string(),
            grant_id: GRANT.to_string(),
        };
        let now = crate::state::now_unix()?;
        state
            .ledger
            .reserve(&key, 100, 1000, now.saturating_add(600), &state.clock, now)?;
        let base = ReceiptBase {
            request_id: REQUEST.to_string(),
            grant_id: GRANT.to_string(),
            tenant_id: "tenant-stream".to_string(),
            model_id: "test-model".to_string(),
        };
        let settlement = Settlement::new(Arc::clone(state), key, 100, base);
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned()?;
        Ok(StreamSetup {
            kind,
            include_usage,
            allowed_tools: Vec::new(),
            idle_timeout: Duration::from_secs(5),
            settlement,
            permit,
            sealer,
        })
    }

    async fn drain<B>(mut st: StreamState<B>) -> Vec<u8>
    where
        B: Body<Data = Bytes> + Unpin,
    {
        let mut out = Vec::new();
        while let Some((chunk, next)) = next_stream_chunk(st).await {
            out.extend_from_slice(&chunk.unwrap_or_default());
            st = next;
        }
        out
    }

    /// Splits SSE output into `(event name, data)` pairs. Plain frames have an empty name.
    fn events(out: &[u8]) -> Vec<(String, String)> {
        String::from_utf8_lossy(out)
            .split("\n\n")
            .filter(|block| !block.is_empty())
            .map(|block| {
                let mut name = String::new();
                let mut data = String::new();
                for line in block.lines() {
                    if let Some(value) = line.strip_prefix("event: ") {
                        name = value.to_string();
                    } else if let Some(value) = line.strip_prefix("data: ") {
                        data = value.to_string();
                    }
                }
                (name, data)
            })
            .collect()
    }

    const FRAME: &str = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n";
    const USAGE: &str = "data: {\"id\":\"c\",\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1}}\n\n";

    #[tokio::test]
    async fn plaintext_stream_ends_with_done_then_one_receipt() -> TestResult {
        let (state, _issuer, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let setup = setup(&state, SseKind::Chat, None, true)?;
        let st = StreamState::new(body(&[FRAME, USAGE, "data: [DONE]\n\n"]), setup);
        let out = drain(st).await;
        let events = events(&out);
        let last = events.last().ok_or("no events")?;
        assert_eq!(last.0, "oags_receipt");
        let receipt: InferenceReceiptV1 = serde_json::from_str(&last.1)?;
        assert_eq!(receipt.outcome, ReceiptOutcome::Succeeded);
        assert_eq!(
            events[events.len() - 2],
            (String::new(), "[DONE]".to_string())
        );
        assert_eq!(receipt.prompt_tokens, Some(2));
        Ok(())
    }

    #[tokio::test]
    async fn hpke_stream_opens_chunk_by_chunk_and_binds_the_digest_in_the_receipt() -> TestResult {
        let (state, _issuer, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let client = RecipientKeypair::generate()?;
        let response_pub = client.public_key().public_key_bytes();
        let reply = HpkeStreamReply::new(
            REQUEST.to_string(),
            GRANT.to_string(),
            AssuranceTier::SovereignLocal,
            REQUEST_ENC,
            &response_pub,
            0,
        )
        .map_err(|e| format!("{e:?}"))?;
        let response_enc = reply.response_enc;
        let sealer = HpkeStreamSealer::new(reply)?;
        let setup = setup(&state, SseKind::Chat, Some(sealer), true)?;
        let st = StreamState::new(body(&[FRAME, USAGE, "data: [DONE]\n\n"]), setup);
        let out = drain(st).await;

        let mut recipient = setup_base_stream_recipient(&response_enc, client.secret())?;
        let aad = build_hpke_stream_aad_prefix(
            REQUEST,
            GRANT,
            AssuranceTier::SovereignLocal,
            &REQUEST_ENC,
        )?;
        let mut digest = Some(HpkeStreamDigest::new(&response_enc));
        let mut saw_fin = false;
        let mut receipt_seen = false;
        let mut plaintext_chunks = 0usize;
        for (name, data) in events(&out) {
            if name == "oags_receipt" {
                assert!(saw_fin, "receipt must follow the fin chunk");
                let receipt: InferenceReceiptV1 = serde_json::from_str(&data)?;
                assert_eq!(receipt.outcome, ReceiptOutcome::Succeeded);
                let expected = digest.take().ok_or("digest consumed")?.finalize_hex()?;
                assert_eq!(
                    receipt.response_envelope_sha256.as_deref(),
                    Some(expected.as_str())
                );
                receipt_seen = true;
                continue;
            }
            assert_eq!(name, "hpke_chunk");
            let chunk: HpkeStreamChunkV1 = serde_json::from_str(&data)?;
            let ciphertext = STANDARD.decode(&chunk.ciphertext_base64)?;
            digest
                .as_mut()
                .ok_or("digest missing")?
                .update(chunk.seq, chunk.fin, &ciphertext)?;
            let opened = recipient.open_chunk(&aad, &ciphertext, chunk.fin)?;
            if chunk.fin {
                assert_eq!(opened.as_slice(), b"data: [DONE]\n\n");
                saw_fin = true;
            } else {
                plaintext_chunks += 1;
                let text = std::str::from_utf8(&opened)?;
                let frame = text
                    .split('\n')
                    .skip_while(|line| line.starts_with(':'))
                    .collect::<Vec<_>>()
                    .join("\n");
                assert!(frame.starts_with("data: {"), "frame: {frame}");
            }
        }
        assert_eq!(plaintext_chunks, 2);
        assert_eq!(recipient.status(), StreamStatus::Completed);
        assert!(receipt_seen);
        Ok(())
    }

    #[tokio::test]
    async fn upstream_error_seals_a_fixed_fin_chunk_and_an_upstream_error_receipt() -> TestResult {
        let (state, _issuer, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let client = RecipientKeypair::generate()?;
        let response_pub = client.public_key().public_key_bytes();
        let reply = HpkeStreamReply::new(
            REQUEST.to_string(),
            GRANT.to_string(),
            AssuranceTier::SovereignLocal,
            REQUEST_ENC,
            &response_pub,
            0,
        )
        .map_err(|e| format!("{e:?}"))?;
        let response_enc = reply.response_enc;
        let sealer = HpkeStreamSealer::new(reply)?;
        let setup = setup(&state, SseKind::Chat, Some(sealer), true)?;
        let st = StreamState::new(
            body(&[FRAME, "event: error\ndata: {\"message\":\"secret\"}\n\n"]),
            setup,
        );
        let out = drain(st).await;
        let text = String::from_utf8_lossy(&out).to_string();
        assert!(!text.contains("secret"));

        let mut recipient = setup_base_stream_recipient(&response_enc, client.secret())?;
        let aad = build_hpke_stream_aad_prefix(
            REQUEST,
            GRANT,
            AssuranceTier::SovereignLocal,
            &REQUEST_ENC,
        )?;
        let mut fin_plaintext = None;
        let mut outcome = None;
        for (name, data) in events(&out) {
            if name == "oags_receipt" {
                let receipt: InferenceReceiptV1 = serde_json::from_str(&data)?;
                outcome = Some(receipt.outcome);
                continue;
            }
            let chunk: HpkeStreamChunkV1 = serde_json::from_str(&data)?;
            let ciphertext = STANDARD.decode(&chunk.ciphertext_base64)?;
            let opened = recipient.open_chunk(&aad, &ciphertext, chunk.fin)?;
            if chunk.fin {
                fin_plaintext = Some(opened.to_vec());
            }
        }
        assert_eq!(
            fin_plaintext.as_deref(),
            Some(b"event: error\ndata: {\"error\":{\"type\":\"upstream_error\"}}\n\n".as_slice())
        );
        assert_eq!(outcome, Some(ReceiptOutcome::UpstreamError));
        Ok(())
    }

    #[tokio::test]
    async fn failed_settlement_withholds_the_fin_chunk_and_the_receipt() -> TestResult {
        let log_dir = tempfile::tempdir()?;
        let path = log_dir.path().to_path_buf();
        let (state, _issuer, _w) = offline_state(BackendKind::Vllm, move |c| {
            c.receipt_log_dir = Some(path);
        })?;
        state.poison_log_for_test()?;
        let client = RecipientKeypair::generate()?;
        let response_pub = client.public_key().public_key_bytes();
        let reply = HpkeStreamReply::new(
            REQUEST.to_string(),
            GRANT.to_string(),
            AssuranceTier::SovereignLocal,
            REQUEST_ENC,
            &response_pub,
            0,
        )
        .map_err(|e| format!("{e:?}"))?;
        let sealer = HpkeStreamSealer::new(reply)?;
        let setup = setup(&state, SseKind::Chat, Some(sealer), true)?;
        let st = StreamState::new(body(&[FRAME, "data: [DONE]\n\n"]), setup);
        let out = drain(st).await;
        for (name, data) in events(&out) {
            assert_ne!(
                name, "oags_receipt",
                "no receipt may leave on a failed settlement"
            );
            if name == "hpke_chunk" {
                let chunk: HpkeStreamChunkV1 = serde_json::from_str(&data)?;
                assert!(!chunk.fin, "no fin chunk may leave on a failed settlement");
            }
        }
        Ok(())
    }
}
