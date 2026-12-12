// SPDX-License-Identifier: Apache-2.0

//! Bounded upstream-to-client event stream with one durable settlement.
//!
//! The stream sends sanitized frames as they arrive. Its terminal event is withheld until the
//! reservation is settled. For HPKE streams, the `fin = true` chunk and the receipt event go out
//! together, and only when settlement succeeds. Otherwise the stream ends without `fin`, and the
//! client fails closed.

use crate::chat::UpstreamUsage;
use crate::hpke_stream::{pad_frame_with_limit, HpkeStreamSealer};
use crate::receipt::{settle_blocking, Settlement};
use crate::route::Route;
use crate::sse::{
    receipt_event, sanitized_error_event, SseKind, SseSanitizer, DONE_EVENT, MAX_STREAM_DURATION,
    MAX_STREAM_PLAINTEXT_BYTES,
};
use crate::ProxyState;
use ballast_core::schema::ReceiptOutcome;
use bytes::Bytes;
use futures_util::stream;
use http_body_util::BodyExt;
use hyper::body::{Body, Frame};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::OwnedSemaphorePermit;
use tokio::time::{timeout, Instant};
use zeroize::Zeroizing;

const fn route_from_sse_kind(kind: SseKind) -> Route {
    match kind {
        SseKind::Chat => Route::Chat,
        SseKind::Completion => Route::Completions,
        SseKind::Responses { .. } => Route::Responses,
        SseKind::Messages => Route::Messages,
    }
}

struct StreamLatencyTracker {
    state: Option<Arc<ProxyState>>,
    route: Route,
    hpke: bool,
    started_at: Instant,
    ttft_recorded: bool,
    duration_recorded: bool,
}

impl StreamLatencyTracker {
    const fn new(kind: SseKind, hpke: bool, started_at: Instant) -> Self {
        Self {
            state: None,
            route: route_from_sse_kind(kind),
            hpke,
            started_at,
            ttft_recorded: false,
            duration_recorded: false,
        }
    }

    fn record_ttft_once(&mut self) {
        if self.ttft_recorded {
            return;
        }
        self.ttft_recorded = true;
        if let Some(state) = self.state.as_ref() {
            state
                .metrics
                .observe_ttft(self.route, self.hpke, self.started_at.elapsed());
        }
    }

    fn record_duration_once(&mut self) {
        if self.duration_recorded {
            return;
        }
        self.duration_recorded = true;
        if let Some(state) = self.state.as_ref() {
            state.metrics.observe_request_duration(
                self.route,
                self.hpke,
                self.started_at.elapsed(),
            );
        }
    }
}

/// Everything one stream needs besides its body.
#[derive(Debug)]
pub(crate) struct StreamSetup {
    pub(crate) digest_plaintext: bool,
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
    digest: Option<ballast_crypto::receipt::PlainStreamDigest>,
    sealed_plaintext_bytes: usize,
    upstream_done: bool,
    finished: bool,
    idle_timeout: Duration,
    deadline: Instant,
    latency: StreamLatencyTracker,
}

impl<B> StreamState<B>
where
    B: Body<Data = Bytes> + Unpin,
{
    /// Starts a stream over `body`. The absolute deadline starts now.
    pub(crate) fn new(body: B, setup: StreamSetup) -> Self {
        let expected_model = setup.settlement.model_id().unwrap_or_default().to_string();
        let now = Instant::now();
        let hpke = setup.sealer.is_some();
        Self {
            body,
            sanitizer: SseSanitizer::new(
                setup.kind,
                setup.include_usage,
                setup.allowed_tools,
                expected_model,
            ),
            frames: VecDeque::new(),
            sealer: setup.sealer,
            settlement: Some(setup.settlement),
            permit: Some(setup.permit),
            pending: VecDeque::new(),
            digest: setup
                .digest_plaintext
                .then(ballast_crypto::receipt::PlainStreamDigest::default),
            sealed_plaintext_bytes: 0,
            upstream_done: false,
            finished: false,
            idle_timeout: setup.idle_timeout,
            deadline: now.checked_add(MAX_STREAM_DURATION).unwrap_or(now),
            latency: StreamLatencyTracker::new(setup.kind, hpke, now),
        }
    }

    /// Attaches the proxy state so streaming TTFT and request-duration histograms are recorded.
    #[cfg(test)]
    pub(crate) fn with_state(mut self, state: Arc<ProxyState>) -> Self {
        self.latency.state = Some(state);
        self
    }

    /// Attaches the proxy state and request-entry start time so streaming TTFT and
    /// request-duration histograms include upstream header latency.
    pub(crate) fn with_state_and_start(
        mut self,
        state: Arc<ProxyState>,
        started_at: Instant,
    ) -> Self {
        self.latency.state = Some(state);
        self.latency.started_at = started_at;
        self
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
        let terminal = if self.latency.route == Route::Messages
            && outcome != ReceiptOutcome::Succeeded
        {
            Zeroizing::new(b"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"upstream_error\",\"message\":\"upstream stream failed\"}}\n\n".to_vec())
        } else if self.latency.route == Route::Messages {
            Zeroizing::new(b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".to_vec())
        } else {
            terminal_plaintext(outcome)
        };
        match self.sealer.take() {
            None => {
                let hash = self.digest.take().map(|mut d| {
                    d.update(&terminal);
                    d.finish()
                });
                let result = settle_blocking(settlement, permit, outcome, usage, hash).await;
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
                if self.sanitizer.seen_token_delta() {
                    self.latency.record_ttft_once();
                }
                if let Some(d) = &mut self.digest {
                    d.update(&frame);
                }
                self.pending.push_back(Bytes::copy_from_slice(&frame));
                return;
            }
            Some(sealer) => {
                let padded =
                    pad_frame_with_limit(&frame, self.sanitizer.kind().max_outbound_frame_bytes());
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
            Ok(event) => {
                if self.sanitizer.seen_token_delta() {
                    self.latency.record_ttft_once();
                }
                self.pending.push_back(Bytes::copy_from_slice(&event));
            }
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
            st.latency.record_duration_once();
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
        self.latency.record_duration_once();
        let Some(settlement) = self.settlement.take() else {
            return;
        };
        // Settlement registers its pending write synchronously before offloading fsync.
        drop(settlement);
        drop(self.permit.take());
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
            digest_plaintext: false,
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
    async fn progressive_plaintext_receipt_binds_exact_frames() -> TestResult {
        let (state, _, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let mut options = setup(&state, SseKind::Chat, None, true)?;
        options.digest_plaintext = true;
        let out = drain(StreamState::new(
            body(&[FRAME, USAGE, "data: [DONE]\n\n"]),
            options,
        ))
        .await;
        let (frames, receipt) = std::str::from_utf8(&out)?
            .split_once("event: oags_receipt\ndata: ")
            .ok_or("receipt")?;
        let receipt: InferenceReceiptV1 = serde_json::from_str(receipt.trim())?;
        assert_eq!(
            receipt.response_envelope_sha256,
            Some(ballast_crypto::sha256_hex(frames.as_bytes()))
        );
        Ok(())
    }
    #[tokio::test]
    async fn messages_stop_precedes_receipt() -> TestResult {
        let (state, _, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let setup = setup(&state, SseKind::Messages, None, true)?;
        let st=StreamState::new(body(&[
 "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"type\":\"message\",\"role\":\"assistant\",\"model\":\"m\",\"id\":\"r\",\"content\":[],\"usage\":{\"input_tokens\":3,\"output_tokens\":0}}}\n\n",
 "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"a\"}}\n\n",
 "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n",
 "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"]),setup);
        let result = events(&drain(st).await);
        assert_eq!(
            result.iter().map(|e| e.0.as_str()).collect::<Vec<_>>(),
            [
                "message_start",
                "content_block_delta",
                "message_delta",
                "message_stop",
                "oags_receipt"
            ]
        );
        let r: InferenceReceiptV1 =
            serde_json::from_str(&result.last().ok_or("missing receipt")?.1)?;
        assert_eq!(r.completion_tokens, Some(5));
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

    fn responses_frames(reply_text: &str, include_terminal: bool) -> Vec<String> {
        use serde_json::json;
        let mut frames = vec![
            format!(
                "event: response.created\ndata: {}\n\n",
                json!({"type":"response.created","sequence_number":0,"response":{"id":"resp_1","object":"response","status":"in_progress","model":"test-model","output":[]}})
            ),
            format!(
                "event: response.output_item.added\ndata: {}\n\n",
                json!({"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"id":"msg_1","type":"message","status":"in_progress","role":"assistant","content":[]}})
            ),
            format!(
                "event: response.content_part.added\ndata: {}\n\n",
                json!({"type":"response.content_part.added","sequence_number":2,"item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":""}})
            ),
            format!(
                "event: response.output_text.delta\ndata: {}\n\n",
                json!({"type":"response.output_text.delta","sequence_number":3,"item_id":"msg_1","output_index":0,"content_index":0,"delta":reply_text})
            ),
            format!(
                "event: response.output_text.done\ndata: {}\n\n",
                json!({"type":"response.output_text.done","sequence_number":4,"item_id":"msg_1","output_index":0,"content_index":0,"text":reply_text})
            ),
            format!(
                "event: response.content_part.done\ndata: {}\n\n",
                json!({"type":"response.content_part.done","sequence_number":5,"item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":reply_text}})
            ),
            format!(
                "event: response.output_item.done\ndata: {}\n\n",
                json!({"type":"response.output_item.done","sequence_number":6,"output_index":0,"item":{"id":"msg_1","type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":reply_text}]}})
            ),
        ];
        if include_terminal {
            frames.push(format!(
                "event: response.completed\ndata: {}\n\n",
                json!({"type":"response.completed","sequence_number":7,"response":{"id":"resp_1","object":"response","status":"completed","model":"test-model","output":[{"id":"msg_1","type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":reply_text}]}],"usage":{"input_tokens":11,"output_tokens":9,"total_tokens":20}}})
            ));
        }
        frames
    }

    #[tokio::test]
    async fn responses_plaintext_and_premature_eof_settle_correctly() -> TestResult {
        let (state, _issuer, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let setup_ok = setup(
            &state,
            SseKind::Responses {
                require_tool_call: false,
                allow_parallel_tool_calls: true,
            },
            None,
            true,
        )?;
        let frames = responses_frames("hello responses", true);
        let refs: Vec<&str> = frames.iter().map(String::as_str).collect();
        let st = StreamState::new(body(&refs), setup_ok);
        let out = drain(st).await;
        let evs = events(&out);
        let last = evs.last().ok_or("no events")?;
        assert_eq!(last.0, "oags_receipt");
        let receipt: InferenceReceiptV1 = serde_json::from_str(&last.1)?;
        assert_eq!(receipt.outcome, ReceiptOutcome::Succeeded);
        assert_eq!(receipt.prompt_tokens, Some(11));
        assert_eq!(receipt.completion_tokens, Some(9));
        assert_eq!(evs[evs.len() - 2], (String::new(), "[DONE]".to_string()));
        assert_eq!(evs[0].0, "response.created");
        assert_eq!(evs[evs.len() - 3].0, "response.completed");

        // Premature EOF before response.completed settles as UpstreamError.
        let setup_eof = setup(
            &state,
            SseKind::Responses {
                require_tool_call: false,
                allow_parallel_tool_calls: true,
            },
            None,
            true,
        )?;
        let eof_frames = responses_frames("partial", false);
        let eof_refs: Vec<&str> = eof_frames.iter().map(String::as_str).collect();
        let st_eof = StreamState::new(body(&eof_refs), setup_eof);
        let out_eof = drain(st_eof).await;
        let evs_eof = events(&out_eof);
        let last_eof = evs_eof.last().ok_or("no events")?;
        assert_eq!(last_eof.0, "oags_receipt");
        let eof_receipt: InferenceReceiptV1 = serde_json::from_str(&last_eof.1)?;
        assert_eq!(eof_receipt.outcome, ReceiptOutcome::UpstreamError);
        assert_eq!(evs_eof[evs_eof.len() - 2].0, "error");
        Ok(())
    }

    #[tokio::test]
    async fn responses_hpke_chunked_roundtrip_over_64kib_binds_digest() -> TestResult {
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
        let setup_hpke = setup(
            &state,
            SseKind::Responses {
                require_tool_call: false,
                allow_parallel_tool_calls: true,
            },
            Some(sealer),
            true,
        )?;
        let big_reply = "Z".repeat(72 * 1024);
        let frames = responses_frames(&big_reply, true);
        let refs: Vec<&str> = frames.iter().map(String::as_str).collect();
        let st = StreamState::new(body(&refs), setup_hpke);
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
        let mut response_events = Vec::new();
        for (name, data) in events(&out) {
            if name == "oags_receipt" {
                assert!(saw_fin);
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
                let text = std::str::from_utf8(&opened)?;
                let stripped: String = text
                    .split('\n')
                    .skip_while(|line| line.starts_with(':'))
                    .collect::<Vec<_>>()
                    .join("\n");
                assert!(stripped.starts_with("event: response."));
                response_events.push(stripped);
            }
        }
        assert_eq!(response_events.len(), 8);
        assert!(response_events
            .last()
            .is_some_and(|s| s.starts_with("event: response.completed\n")));
        assert_eq!(recipient.status(), StreamStatus::Completed);
        assert!(receipt_seen);
        Ok(())
    }

    fn metric_value(rendered: &str, prefix: &str) -> Result<String, Box<dyn Error>> {
        rendered
            .lines()
            .find_map(|line| line.strip_prefix(prefix).map(str::to_string))
            .ok_or_else(|| format!("missing metric line {prefix}").into())
    }

    #[tokio::test]
    async fn streaming_records_ttft_once_on_first_application_frame_and_duration_on_finish(
    ) -> TestResult {
        let (state, _issuer, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let setup_chat = setup(&state, SseKind::Chat, None, false)?;

        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Frame<Bytes>, std::io::Error>>(8);
        let async_body = StreamBody::new(Box::pin(fstream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        })));
        let st = StreamState::new(async_body, setup_chat).with_state(Arc::clone(&state));

        let sender = tokio::spawn(async move {
            // Keepalive comments and stripped usage-only frames must NOT trigger TTFT.
            let _ = tx
                .send(Ok(Frame::data(Bytes::from_static(b": keepalive\n\n"))))
                .await;
            let _ = tx
                .send(Ok(Frame::data(Bytes::from_static(USAGE.as_bytes()))))
                .await;
            tokio::time::sleep(Duration::from_millis(25)).await;
            let _ = tx
                .send(Ok(Frame::data(Bytes::from_static(FRAME.as_bytes()))))
                .await;
            tokio::time::sleep(Duration::from_millis(35)).await;
            let _ = tx
                .send(Ok(Frame::data(Bytes::from_static(FRAME.as_bytes()))))
                .await;
            let _ = tx
                .send(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n"))))
                .await;
        });

        let _out = drain(st).await;
        sender.await?;

        let rendered = state.metrics.render_prometheus(
            AssuranceTier::SovereignLocal,
            BackendKind::Vllm,
            false,
            0,
            4,
        );
        assert_eq!(
            metric_value(
                &rendered,
                "ballast_ttft_seconds_count{route=\"chat\",transport=\"plaintext\"} "
            )?,
            "1"
        );
        // First application frame arrived after 25ms sleep, so le="0.01" must be 0.
        assert_eq!(
            metric_value(
                &rendered,
                "ballast_ttft_seconds_bucket{route=\"chat\",transport=\"plaintext\",le=\"0.01\"} "
            )?,
            "0"
        );
        assert_eq!(
            metric_value(
                &rendered,
                "ballast_request_duration_seconds_count{route=\"chat\",transport=\"plaintext\"} "
            )?,
            "1"
        );
        // Full stream finished after >= 60ms, so le="0.05" must be 0.
        assert_eq!(
            metric_value(
                &rendered,
                "ballast_request_duration_seconds_bucket{route=\"chat\",transport=\"plaintext\",le=\"0.05\"} "
            )?,
            "0"
        );
        let ttft_sum: f64 = metric_value(
            &rendered,
            "ballast_ttft_seconds_sum{route=\"chat\",transport=\"plaintext\"} ",
        )?
        .parse()?;
        let dur_sum: f64 = metric_value(
            &rendered,
            "ballast_request_duration_seconds_sum{route=\"chat\",transport=\"plaintext\"} ",
        )?
        .parse()?;
        assert!(
            dur_sum > ttft_sum,
            "expected request duration {dur_sum} > ttft {ttft_sum}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn completions_hpke_and_responses_record_ttft_and_duration_and_errors_skip_ttft(
    ) -> TestResult {
        let (state, _issuer, _w) = offline_state(BackendKind::Vllm, |_| {})?;

        // 1. Completions HPKE stream records completions/hpke TTFT + duration.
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
        let setup_comp = setup(&state, SseKind::Completion, Some(sealer), true)?;
        let comp_frame = "data: {\"id\":\"cmpl_1\",\"object\":\"text_completion\",\"choices\":[{\"index\":0,\"text\":\"hello\",\"finish_reason\":null}]}\n\n";
        let st_comp = StreamState::new(body(&[comp_frame, "data: [DONE]\n\n"]), setup_comp)
            .with_state(Arc::clone(&state));
        let _ = drain(st_comp).await;

        // 2. Responses plaintext stream records responses/plaintext TTFT + duration.
        let setup_resp = setup(
            &state,
            SseKind::Responses {
                require_tool_call: false,
                allow_parallel_tool_calls: true,
            },
            None,
            true,
        )?;
        let resp_frames = responses_frames("hi", true);
        let resp_refs: Vec<&str> = resp_frames.iter().map(String::as_str).collect();
        let st_resp = StreamState::new(body(&resp_refs), setup_resp).with_state(Arc::clone(&state));
        let _ = drain(st_resp).await;

        // 3. Immediate upstream error before any sanitized frame: duration=1, ttft=0.
        let setup_err = setup(&state, SseKind::Chat, None, true)?;
        let st_err = StreamState::new(
            body(&["event: error\ndata: {\"message\":\"boom\"}\n\n"]),
            setup_err,
        )
        .with_state(Arc::clone(&state));
        let _ = drain(st_err).await;

        // 4. Premature client disconnect after first chunk records duration=1 once on Drop.
        let setup_abort = setup(&state, SseKind::Chat, None, true)?;
        let st_abort = StreamState::new(body(&[FRAME, FRAME, "data: [DONE]\n\n"]), setup_abort)
            .with_state(Arc::clone(&state));
        let next = next_stream_chunk(st_abort).await;
        assert!(next.is_some());
        drop(next);

        let rendered = state.metrics.render_prometheus(
            AssuranceTier::SovereignLocal,
            BackendKind::Vllm,
            false,
            0,
            4,
        );
        assert_eq!(
            metric_value(
                &rendered,
                "ballast_ttft_seconds_count{route=\"completions\",transport=\"hpke\"} "
            )?,
            "1"
        );
        assert_eq!(
            metric_value(
                &rendered,
                "ballast_request_duration_seconds_count{route=\"completions\",transport=\"hpke\"} "
            )?,
            "1"
        );
        assert_eq!(
            metric_value(
                &rendered,
                "ballast_ttft_seconds_count{route=\"responses\",transport=\"plaintext\"} "
            )?,
            "1"
        );
        assert_eq!(
            metric_value(
                &rendered,
                "ballast_request_duration_seconds_count{route=\"responses\",transport=\"plaintext\"} "
            )?,
            "1"
        );
        // Chat plaintext had 1 error stream (no TTFT) + 1 aborted stream (1 TTFT), 2 durations total.
        assert_eq!(
            metric_value(
                &rendered,
                "ballast_ttft_seconds_count{route=\"chat\",transport=\"plaintext\"} "
            )?,
            "1"
        );
        assert_eq!(
            metric_value(
                &rendered,
                "ballast_request_duration_seconds_count{route=\"chat\",transport=\"plaintext\"} "
            )?,
            "2"
        );
        Ok(())
    }
}
