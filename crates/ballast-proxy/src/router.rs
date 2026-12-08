// SPDX-License-Identifier: Apache-2.0

//! Allowlisted Axum routes, request admission, and the non-streaming and streaming chat paths.

use crate::chat::{apply_backend_isolation, plan_chat, sanitize_completion, ChatRejection};
use crate::config::HpkeMode;
use crate::envelope::{
    check_window, locality_header_value, open_request, parse_envelope, prepare_response,
    EnvelopeRejection, HpkeReply, HPKE_EXPIRY_GRACE_SECS,
};
use crate::grant::{admit_grant, admit_model, AdmittedGrant, GrantRejection};
use crate::ledger::{LedgerError, LedgerKey};
use crate::receipt::{ReceiptBase, Settlement};
use crate::replay::ReplayClaim;
use crate::sse::{receipt_event, sanitized_error_event, SseSanitizer};
use crate::state::now_unix;
use crate::upstream::{collect_limited, UpstreamError};
use crate::ProxyState;
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use ballast_core::schema::{
    parse_json_no_duplicate_keys, ChatCompletionRequestV1, InferenceReceiptV1,
    OipsLocalitySignalV1, ReceiptOutcome, HPKE_MEDIA_TYPE, OIPS_SCHEMA_VERSION,
};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use bytes::Bytes;
use futures_util::stream;
use http_body_util::{BodyExt, Limited};
use hyper::body::Frame;
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::OwnedSemaphorePermit;
use tokio::time::timeout;
use zeroize::Zeroizing;

/// Read deadline for the inbound request body.
const BODY_READ_TIMEOUT: Duration = Duration::from_secs(15);
/// Largest upstream error body that is read and discarded.
const MAX_ERROR_DRAIN_BYTES: usize = 64 * 1024;
/// Largest non-streaming upstream completion accepted.
const MAX_UPSTREAM_RESPONSE_BYTES: usize = 8 * 1024 * 1024;
const GRANT_HEADER: &str = "x-oags-grant";
const RECEIPT_HEADER: &str = "x-oags-receipt";
const REQUEST_ID_HEADER: &str = "x-request-id";
const LOCALITY_HEADER: &str = "x-oips-locality";

/// Builds the router for the five allowlisted routes. Every other path returns `404`.
pub fn build_router(state: Arc<ProxyState>) -> Router {
    let attestation = ballast_attest::router(state.attestation());
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(list_models))
        .route("/healthz", get(healthz))
        .route("/v1/oips/signal", get(oips_signal))
        .with_state(state)
        .merge(attestation)
        .fallback(not_found)
}

async fn healthz() -> Response {
    json_response(StatusCode::OK, &json!({ "status": "ok" }), None)
}

async fn not_found() -> Response {
    json_response(
        StatusCode::NOT_FOUND,
        &json!({ "error": { "type": "not_found" } }),
        None,
    )
}

async fn list_models(State(state): State<Arc<ProxyState>>, headers: HeaderMap) -> Response {
    let request_id = state.request_id(supplied_request_id(&headers));
    if let Err(response) = admit(&state, &headers, &request_id) {
        return response;
    }
    let body = json!({
        "object": "list",
        "data": [{ "id": state.model_id, "object": "model" }],
    });
    json_response(StatusCode::OK, &body, Some(&request_id))
}

async fn oips_signal(State(state): State<Arc<ProxyState>>, headers: HeaderMap) -> Response {
    let request_id = state.request_id(supplied_request_id(&headers));
    if let Err(response) = admit(&state, &headers, &request_id) {
        return response;
    }
    let Ok(observed_at_unix) = now_unix() else {
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            &request_id,
        );
    };
    let signal = locality_signal(&state, observed_at_unix);
    match serde_json::to_value(&signal) {
        Ok(value) => {
            state.exporters().try_send_oips(signal);
            json_response(StatusCode::OK, &value, Some(&request_id))
        }
        Err(_) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            &request_id,
        ),
    }
}

/// Body encoding selected from `Content-Type` and the configured HPKE mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BodyKind {
    Plaintext,
    Hpke,
}

/// Returns the body kind, or `None` when the media type is refused for this mode.
fn select_body_kind(headers: &HeaderMap, mode: HpkeMode) -> Option<BodyKind> {
    let is_hpke = media_type(headers).is_some_and(|value| value == HPKE_MEDIA_TYPE);
    match (mode, is_hpke) {
        (HpkeMode::Disabled, true) | (HpkeMode::Required, false) => None,
        (_, true) => Some(BodyKind::Hpke),
        (_, false) => Some(BodyKind::Plaintext),
    }
}

fn media_type(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get(header::CONTENT_TYPE)?.to_str().ok()?;
    let essence = raw.split(';').next()?;
    Some(essence.trim().to_ascii_lowercase())
}

async fn chat_completions(
    State(state): State<Arc<ProxyState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let request_id = state.request_id(supplied_request_id(&headers));
    let admitted = match admit(&state, &headers, &request_id) {
        Ok(admitted) => admitted,
        Err(response) => return response,
    };
    let Ok(permit) = Arc::clone(&state.inflight).try_acquire_owned() else {
        return busy_response(&request_id);
    };
    match select_body_kind(&headers, state.hpke_mode) {
        None => error_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "unsupported_media_type",
            &request_id,
        ),
        Some(BodyKind::Plaintext) => {
            plaintext_chat(state, admitted, &headers, body, permit, request_id).await
        }
        Some(BodyKind::Hpke) => {
            hpke_chat(state, admitted, &headers, body, permit, request_id).await
        }
    }
}

async fn plaintext_chat(
    state: Arc<ProxyState>,
    admitted: AdmittedGrant,
    headers: &HeaderMap,
    body: Body,
    permit: OwnedSemaphorePermit,
    request_id: String,
) -> Response {
    let bytes = match read_body(headers, body, state.max_request_body_bytes).await {
        Ok(bytes) => bytes,
        Err(status) => return error_response(status, "request_body", &request_id),
    };
    let req: ChatCompletionRequestV1 = match parse_json_no_duplicate_keys(&bytes) {
        Ok(req) => req,
        Err(_) => return error_response(StatusCode::BAD_REQUEST, "invalid_request", &request_id),
    };
    drop(bytes);
    run_chat(state, admitted, req, request_id, permit, None).await
}

/// Runs the HPKE pipeline: open, pre-validate the response key, claim the replay slot, then
/// hand the decrypted request to the normal budget and upstream path.
fn claim_hpke_replay(
    state: &ProxyState,
    request_enc: [u8; 32],
    key: &LedgerKey,
    expires_at_unix: u64,
    request_id: &str,
) -> Result<(), Response> {
    let Ok(claim_now) = now_unix() else {
        return Err(error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            request_id,
        ));
    };
    let retain_until = expires_at_unix.saturating_add(HPKE_EXPIRY_GRACE_SECS);
    match state.hpke_replay.claim_with_clock(
        request_enc,
        key,
        retain_until,
        &state.clock,
        claim_now,
    ) {
        Ok(ReplayClaim::Claimed) => Ok(()),
        Ok(ReplayClaim::Expired) => Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_hpke_envelope",
            request_id,
        )),
        Ok(ReplayClaim::Duplicate) => {
            Err(error_response(StatusCode::CONFLICT, "replay", request_id))
        }
        Ok(ReplayClaim::Full) => Err(error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "replay_cache_full",
            request_id,
        )),
        Err(_) => Err(error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            request_id,
        )),
    }
}

async fn hpke_chat(
    state: Arc<ProxyState>,
    admitted: AdmittedGrant,
    headers: &HeaderMap,
    body: Body,
    permit: OwnedSemaphorePermit,
    request_id: String,
) -> Response {
    let raw = match read_body(
        headers,
        body,
        state.max_request_body_bytes.saturating_mul(2),
    )
    .await
    {
        Ok(raw) => raw,
        Err(status) => return error_response(status, "request_body", &request_id),
    };
    let parsed = match parse_envelope(&raw) {
        Ok(parsed) => parsed,
        Err(rejection) => return envelope_error(rejection, &request_id),
    };
    drop(raw);
    let request_id = parsed.request_id.clone();
    let Ok(system_now) = now_unix() else {
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            &request_id,
        );
    };
    let effective = state.clock.effective_now(system_now);
    if let Err(rejection) = check_window(parsed.expires_at_unix, effective) {
        return envelope_error(rejection, &request_id);
    }
    let Some(keypair) = state.hpke.as_ref() else {
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            &request_id,
        );
    };
    let grant_id = admitted.grant.grant_id.clone();
    let plaintext = match open_request(
        keypair.secret(),
        &parsed,
        &grant_id,
        state.assurance_tier,
        state.max_request_body_bytes,
    ) {
        Ok(plaintext) => plaintext,
        Err(rejection) => return envelope_error(rejection, &request_id),
    };
    let (response_enc, sender) = match prepare_response(&parsed.response_enc_pubkey) {
        Ok(prepared) => prepared,
        Err(rejection) => return envelope_error(rejection, &request_id),
    };
    let key = LedgerKey {
        issuer_id: admitted.grant.issuer_id.clone(),
        grant_id: grant_id.clone(),
    };
    if let Err(resp) = claim_hpke_replay(
        &state,
        parsed.request_enc,
        &key,
        parsed.expires_at_unix,
        &request_id,
    ) {
        return resp;
    }
    let req: ChatCompletionRequestV1 = match parse_json_no_duplicate_keys(plaintext.as_slice()) {
        Ok(req) => req,
        Err(_) => return error_response(StatusCode::BAD_REQUEST, "invalid_request", &request_id),
    };
    drop(plaintext);
    let reply = HpkeReply {
        request_id: request_id.clone(),
        grant_id,
        tier: state.assurance_tier,
        request_enc: parsed.request_enc,
        response_enc,
        sender,
        observed_at_unix: system_now,
    };
    run_chat(state, admitted, req, request_id, permit, Some(reply)).await
}

fn envelope_error(rejection: EnvelopeRejection, request_id: &str) -> Response {
    let (status, error_type) = match rejection {
        EnvelopeRejection::Malformed => (StatusCode::BAD_REQUEST, "invalid_envelope"),
        EnvelopeRejection::Expired => (StatusCode::BAD_REQUEST, "envelope_expired"),
        EnvelopeRejection::PlaintextTooLarge => (StatusCode::PAYLOAD_TOO_LARGE, "request_body"),
        EnvelopeRejection::DecryptFailed => (StatusCode::BAD_REQUEST, "decrypt_failed"),
        EnvelopeRejection::InvalidResponseKey => (StatusCode::BAD_REQUEST, "invalid_response_key"),
    };
    error_response(status, error_type, request_id)
}

/// Budget, isolation, and upstream path shared by plaintext and HPKE requests.
async fn run_chat(
    state: Arc<ProxyState>,
    admitted: AdmittedGrant,
    req: ChatCompletionRequestV1,
    request_id: String,
    permit: OwnedSemaphorePermit,
    hpke: Option<HpkeReply>,
) -> Response {
    let grant = &admitted.grant;
    if admit_model(&state, grant, &req.model).is_err() {
        return error_response(StatusCode::FORBIDDEN, "forbidden", &request_id);
    }
    let stream = req.stream.unwrap_or(false);
    if stream && (state.receipt_log_enabled || hpke.is_some()) {
        return error_response(StatusCode::BAD_REQUEST, "stream_unsupported", &request_id);
    }
    let plan = match plan_chat(req, grant, state.prompt_limits) {
        Ok(plan) => plan,
        Err(ChatRejection::Invalid(_)) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request", &request_id)
        }
    };
    if !state.tenant_admissible(&grant.tenant_id) {
        return error_response(StatusCode::FORBIDDEN, "tenant_not_admitted", &request_id);
    }
    let key = LedgerKey {
        issuer_id: grant.issuer_id.clone(),
        grant_id: grant.grant_id.clone(),
    };
    let Ok(system_now) = now_unix() else {
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            &request_id,
        );
    };
    match state.ledger.reserve(
        &key,
        plan.reserved,
        grant.max_total_tokens_budget,
        grant.expires_at_unix,
        &state.clock,
        system_now,
    ) {
        Ok(()) => {}
        Err(LedgerError::Expired) => {
            return error_response(StatusCode::FORBIDDEN, "forbidden", &request_id)
        }
        Err(LedgerError::BudgetExhausted) => {
            return error_response(
                StatusCode::TOO_MANY_REQUESTS,
                "budget_exhausted",
                &request_id,
            )
        }
        Err(LedgerError::LedgerFull) => {
            return error_response(StatusCode::SERVICE_UNAVAILABLE, "ledger_full", &request_id)
        }
        Err(LedgerError::Poisoned) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                &request_id,
            )
        }
    }
    let base = ReceiptBase {
        request_id: request_id.clone(),
        grant_id: grant.grant_id.clone(),
        tenant_id: grant.tenant_id.clone(),
        model_id: state.model_id.clone(),
    };
    let tenant_id = grant.tenant_id.clone();
    let settlement = Settlement::new(Arc::clone(&state), key, plan.reserved, base);
    if !state.claim_tenant(&tenant_id) {
        settlement.refund_unused();
        return error_response(StatusCode::FORBIDDEN, "tenant_not_admitted", &request_id);
    }
    let dispatch = ChatDispatch {
        settlement,
        fields: plan.fields,
        stream: plan.stream,
        tenant_id,
        request_id,
        permit,
        hpke,
    };
    forward_chat(state, dispatch).await
}

/// Everything the upstream stage needs once budget is reserved.
struct ChatDispatch {
    settlement: Settlement,
    fields: Map<String, Value>,
    stream: bool,
    tenant_id: String,
    request_id: String,
    permit: OwnedSemaphorePermit,
    hpke: Option<HpkeReply>,
}

async fn forward_chat(state: Arc<ProxyState>, dispatch: ChatDispatch) -> Response {
    let ChatDispatch {
        settlement,
        mut fields,
        stream,
        tenant_id,
        request_id,
        permit,
        hpke,
    } = dispatch;
    if apply_backend_isolation(&mut fields, state.backend, &state.boot_secret, &tenant_id).is_err()
    {
        settlement.refund_unused();
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            &request_id,
        );
    }
    let Ok(payload) = serde_json::to_vec(&Value::Object(fields)).map(Zeroizing::new) else {
        settlement.refund_unused();
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            &request_id,
        );
    };
    let sent = state
        .upstream
        .send(
            Method::POST,
            "/v1/chat/completions",
            &request_id,
            Some(Bytes::copy_from_slice(&payload)),
        )
        .await;
    drop(payload);
    let response = match sent {
        Ok(response) => response,
        Err(UpstreamError::Unavailable) => {
            tracing::warn!("upstream unavailable before dispatch; reservation refunded");
            settlement.refund_unused();
            return error_response(StatusCode::BAD_GATEWAY, "upstream_unavailable", &request_id);
        }
        Err(UpstreamError::Timeout) => {
            return upstream_failure(&state, settlement, StatusCode::GATEWAY_TIMEOUT, &request_id)
                .await;
        }
        Err(UpstreamError::Protocol) => {
            return upstream_failure(&state, settlement, StatusCode::BAD_GATEWAY, &request_id)
                .await;
        }
    };
    if !response.status().is_success() {
        let status = response.status();
        let _ = timeout(
            state.upstream.timeout(),
            collect_limited(response.into_body(), MAX_ERROR_DRAIN_BYTES),
        )
        .await;
        return upstream_failure(&state, settlement, status, &request_id).await;
    }
    if stream {
        stream_response(
            response,
            settlement,
            &request_id,
            permit,
            state.upstream.timeout(),
        )
    } else {
        complete_response(&state, settlement, response, &request_id, hpke).await
    }
}

async fn complete_response(
    state: &ProxyState,
    settlement: Settlement,
    response: hyper::Response<hyper::body::Incoming>,
    request_id: &str,
    hpke: Option<HpkeReply>,
) -> Response {
    let collected = timeout(
        state.upstream.timeout(),
        collect_limited(response.into_body(), MAX_UPSTREAM_RESPONSE_BYTES),
    )
    .await;
    let completion = match collected {
        Ok(Ok(bytes)) => match sanitize_completion(&bytes) {
            Ok(completion) => completion,
            Err(_) => {
                return upstream_failure(state, settlement, StatusCode::BAD_GATEWAY, request_id)
                    .await
            }
        },
        _ => return upstream_failure(state, settlement, StatusCode::BAD_GATEWAY, request_id).await,
    };
    let Some(reply) = hpke else {
        let receipt = match finish_blocking(
            state,
            settlement,
            ReceiptOutcome::Succeeded,
            completion.usage,
            None,
        )
        .await
        {
            Ok(receipt) => receipt,
            Err(response) => return response,
        };
        let mut out = build_response(
            StatusCode::OK,
            "application/json",
            completion.body,
            request_id,
        );
        attach_receipt_header(&mut out, &receipt);
        return out;
    };
    let locality = locality_signal(state, reply.observed_at_unix);
    let completion_body = zeroize::Zeroizing::new(completion.body);
    let Ok(sealed) = reply.seal(&completion_body) else {
        // The upstream exchange succeeded, but no sealed body can leave. The full charge stays.
        let _ = finish_blocking(state, settlement, ReceiptOutcome::UpstreamError, None, None).await;
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            request_id,
        );
    };
    let receipt = match finish_blocking(
        state,
        settlement,
        ReceiptOutcome::Succeeded,
        completion.usage,
        Some(sealed.envelope_sha256),
    )
    .await
    {
        Ok(receipt) => receipt,
        Err(response) => return response,
    };
    let mut out = build_response(
        StatusCode::OK,
        HPKE_MEDIA_TYPE,
        sealed.envelope_json,
        request_id,
    );
    attach_receipt_header(&mut out, &receipt);
    attach_locality_header(&mut out, &locality);
    state.exporters().try_send_oips(locality);
    out
}

fn stream_response(
    response: hyper::Response<hyper::body::Incoming>,
    settlement: Settlement,
    request_id: &str,
    permit: OwnedSemaphorePermit,
    idle_timeout: Duration,
) -> Response {
    let init = StreamState {
        body: response.into_body(),
        sanitizer: SseSanitizer::default(),
        settlement: Some(settlement),
        pending: VecDeque::new(),
        finished: false,
        idle_timeout,
        _permit: Some(permit),
    };
    let frames = stream::unfold(init, next_stream_chunk);
    let mut out = build_response(StatusCode::OK, "text/event-stream", Vec::new(), request_id);
    *out.body_mut() = Body::from_stream(frames);
    out
}

/// State for one sanitized upstream event stream.
///
/// Dropping it before the end (client disconnect) drops the [`Settlement`], which charges the
/// full reservation and issues a `client_aborted` receipt.
struct StreamState {
    body: hyper::body::Incoming,
    sanitizer: SseSanitizer,
    settlement: Option<Settlement>,
    pending: VecDeque<Bytes>,
    finished: bool,
    /// Longest wait for the next upstream chunk before the stream is failed.
    idle_timeout: Duration,
    /// Held until the stream ends, so the concurrency bound covers streamed generations.
    _permit: Option<OwnedSemaphorePermit>,
}

impl StreamState {
    /// Settles the stream once. A receipt follows `out`; if signing fails on a success, a
    /// sanitized error event is sent instead.
    fn close(&mut self, outcome: ReceiptOutcome, mut out: Zeroizing<Vec<u8>>) {
        self.finished = true;
        let usage = self.sanitizer.usage();
        if let Some(settlement) = self.settlement.take() {
            let receipt_json = settlement
                .finish(outcome, usage)
                .ok()
                .and_then(|receipt| serde_json::to_vec(&receipt).ok());
            match receipt_json {
                Some(json) => receipt_event(&json, &mut out),
                None if outcome == ReceiptOutcome::Succeeded => sanitized_error_event(&mut out),
                None => {}
            }
        }
        if !out.is_empty() {
            self.pending.push_back(Bytes::copy_from_slice(&out));
        }
    }

    fn fail(&mut self) {
        let mut error_out = Zeroizing::new(Vec::new());
        sanitized_error_event(&mut error_out);
        self.close(ReceiptOutcome::UpstreamError, error_out);
    }
}

async fn next_stream_chunk(
    mut st: StreamState,
) -> Option<(Result<Bytes, std::io::Error>, StreamState)> {
    loop {
        if let Some(chunk) = st.pending.pop_front() {
            return Some((Ok(chunk), st));
        }
        if st.finished {
            return None;
        }
        let idle = st.idle_timeout;
        match timeout(idle, st.body.frame()).await {
            Ok(Some(Ok(frame))) => {
                let Ok(data) = Frame::into_data(frame) else {
                    continue;
                };
                let mut out = Zeroizing::new(Vec::new());
                if st.sanitizer.push(&data, &mut out).is_err() {
                    st.fail();
                } else if st.sanitizer.is_done() {
                    st.close(ReceiptOutcome::Succeeded, out);
                } else if !out.is_empty() {
                    st.pending.push_back(Bytes::copy_from_slice(&out));
                }
            }
            Err(_) | Ok(Some(Err(_)) | None) => st.fail(),
        }
    }
}

/// Settles a failed upstream exchange, withholding the response if the receipt cannot persist.
async fn upstream_failure(
    state: &ProxyState,
    settlement: Settlement,
    status: StatusCode,
    request_id: &str,
) -> Response {
    let status = if status.is_success() || status.is_redirection() || status.is_informational() {
        StatusCode::BAD_GATEWAY
    } else {
        status
    };
    tracing::warn!(
        status = status.as_u16(),
        "upstream exchange failed; charge retained"
    );
    match finish_blocking(state, settlement, ReceiptOutcome::UpstreamError, None, None).await {
        Ok(_) => upstream_error_response(status, request_id),
        Err(response) => response,
    }
}

/// Runs the settlement on a blocking thread so the durable fsync does not stall the reactor.
async fn finish_blocking(
    _state: &ProxyState,
    settlement: Settlement,
    outcome: ReceiptOutcome,
    usage: Option<crate::chat::UpstreamUsage>,
    response_envelope_sha256: Option<String>,
) -> Result<InferenceReceiptV1, Response> {
    let joined = tokio::task::spawn_blocking(move || {
        settlement.finish_with_envelope(outcome, usage, response_envelope_sha256)
    })
    .await;
    match joined {
        Ok(Ok(receipt)) => Ok(receipt),
        _ => Err(error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "receipt_unavailable",
            "",
        )),
    }
}

fn admit(
    state: &ProxyState,
    headers: &HeaderMap,
    request_id: &str,
) -> Result<AdmittedGrant, Response> {
    let mut values = headers.get_all(GRANT_HEADER).iter();
    let (Some(first), None) = (values.next(), values.next()) else {
        return Err(unauthorized(request_id));
    };
    let Ok(envelope) = first.to_str() else {
        return Err(unauthorized(request_id));
    };
    let Ok(now) = now_unix() else {
        return Err(error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            request_id,
        ));
    };
    admit_grant(state, envelope, now).map_err(|rejection: GrantRejection| {
        if rejection.is_authentication_failure() {
            unauthorized(request_id)
        } else {
            error_response(StatusCode::FORBIDDEN, "forbidden", request_id)
        }
    })
}

async fn read_body(headers: &HeaderMap, body: Body, limit: usize) -> Result<Bytes, StatusCode> {
    let declared = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<usize>().ok());
    if declared.is_some_and(|len| len > limit) {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    match timeout(BODY_READ_TIMEOUT, Limited::new(body, limit).collect()).await {
        Err(_) => Err(StatusCode::REQUEST_TIMEOUT),
        Ok(Err(_)) => Err(StatusCode::PAYLOAD_TOO_LARGE),
        Ok(Ok(collected)) => Ok(collected.to_bytes()),
    }
}

fn supplied_request_id(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(REQUEST_ID_HEADER)
        .and_then(|value| value.to_str().ok())
}

fn unauthorized(request_id: &str) -> Response {
    error_response(StatusCode::UNAUTHORIZED, "unauthorized", request_id)
}

fn busy_response(request_id: &str) -> Response {
    let mut response = error_response(StatusCode::TOO_MANY_REQUESTS, "busy", request_id);
    response
        .headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    response
}

fn upstream_error_response(status: StatusCode, request_id: &str) -> Response {
    json_response(
        status,
        &json!({
            "error": {
                "type": "upstream_error",
                "code": status.as_u16(),
                "request_id": request_id,
            }
        }),
        Some(request_id),
    )
}

fn error_response(status: StatusCode, error_type: &'static str, request_id: &str) -> Response {
    let id = (!request_id.is_empty()).then_some(request_id);
    json_response(status, &json!({ "error": { "type": error_type } }), id)
}

fn json_response(status: StatusCode, body: &Value, request_id: Option<&str>) -> Response {
    let bytes = serde_json::to_vec(body).unwrap_or_default();
    build_response(status, "application/json", bytes, request_id.unwrap_or(""))
}

fn build_response(
    status: StatusCode,
    content_type: &'static str,
    body: Vec<u8>,
    request_id: &str,
) -> Response {
    let mut response = Response::new(Body::from(body));
    *response.status_mut() = status;
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if let Ok(value) = HeaderValue::from_str(request_id) {
        headers.insert(HeaderName::from_static(REQUEST_ID_HEADER), value);
    }
    response
}

/// Builds the content-free locality signal for the given observation time.
fn locality_signal(state: &ProxyState, observed_at_unix: u64) -> OipsLocalitySignalV1 {
    OipsLocalitySignalV1 {
        schema_version: OIPS_SCHEMA_VERSION.to_string(),
        assurance_tier: state.assurance_tier,
        backend: state.backend,
        model_id: state.model_id.clone(),
        queue_depth: u64::try_from(state.in_flight()).unwrap_or(u64::MAX),
        max_concurrency: u64::try_from(state.max_concurrency).unwrap_or(u64::MAX),
        prefix_block_digests: Vec::new(),
        observed_at_unix,
    }
}

fn attach_locality_header(response: &mut Response, signal: &OipsLocalitySignalV1) {
    if let Some(encoded) = locality_header_value(signal) {
        if let Ok(value) = HeaderValue::from_str(&encoded) {
            response
                .headers_mut()
                .insert(HeaderName::from_static(LOCALITY_HEADER), value);
        }
    }
}

fn attach_receipt_header(response: &mut Response, receipt: &InferenceReceiptV1) {
    if let Ok(json) = serde_json::to_vec(receipt) {
        let encoded = URL_SAFE_NO_PAD.encode(json);
        if let Ok(value) = HeaderValue::from_str(&encoded) {
            response
                .headers_mut()
                .insert(HeaderName::from_static(RECEIPT_HEADER), value);
        }
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::arithmetic_side_effects)]
mod hpke_router_tests {
    use super::build_router;
    use crate::config::HpkeMode;
    use crate::envelope::HPKE_EXPIRY_GRACE_SECS;
    use crate::ledger::LedgerKey;
    use crate::replay::{ReplayClaim, HPKE_REPLAY_PER_GRANT_CAP};
    use crate::state::test_support::offline_state;
    use crate::ProxyState;
    use axum::body::Body;
    use axum::http::Request;
    use ballast_core::schema::{
        build_hpke_request_aad, HpkeRequestEnvelopeV1, HPKE_MEDIA_TYPE, HPKE_SCHEMA_VERSION,
    };
    use ballast_core::{AssuranceTier, BackendKind};
    use ballast_crypto::hpke::{generate_recipient_key, seal_once, RecipientKeypair, HPKE_INFO_V1};
    use ballast_crypto::receipt::{sign_grant_envelope, Ed25519Keypair};
    use base64::engine::general_purpose::STANDARD;
    use base64::Engine as _;
    use http_body_util::BodyExt;
    use serde_json::{json, Value};
    use std::error::Error;
    use std::sync::Arc;
    use tower::ServiceExt;

    type TestResult = Result<(), Box<dyn Error>>;

    fn now() -> Result<u64, Box<dyn Error>> {
        Ok(super::now_unix()?)
    }

    fn grant_envelope(
        state: &ProxyState,
        issuer: &Ed25519Keypair,
        tenant: &str,
    ) -> Result<String, Box<dyn Error>> {
        let t = now()?;
        let raw = json!({
            "schema_version": "oags.inference-grant.v1",
            "grant_id": format!("grt_{tenant}"),
            "tenant_id": tenant,
            "issuer_id": "issuer-1",
            "audience": state.audience(),
            "allowed_models": ["test-model"],
            "min_assurance_tier": "sovereign-local",
            "max_prompt_tokens": 4096,
            "max_completion_tokens": 512,
            "max_total_tokens_budget": 100_000,
            "not_before_unix": t.saturating_sub(60),
            "expires_at_unix": t.saturating_add(3600),
        });
        Ok(sign_grant_envelope(issuer, &serde_json::to_vec(&raw)?)?)
    }

    /// Everything a test needs to build one HPKE request body.
    struct Sealed {
        body: Vec<u8>,
        enc: [u8; 32],
    }

    /// Seals `plaintext` to the proxy. `response_pub` goes in the envelope, `aad_pub` in the AAD.
    fn seal_body(
        proxy_pub: &[u8; 32],
        grant_id: &str,
        expires: u64,
        response_pub: &[u8; 32],
        aad_pub: &[u8; 32],
        plaintext: &[u8],
    ) -> Result<Sealed, Box<dyn Error>> {
        let aad = build_hpke_request_aad(
            "req.router",
            grant_id,
            AssuranceTier::SovereignLocal,
            expires,
            aad_pub,
        )?;
        let (enc, ciphertext) = seal_once(proxy_pub, HPKE_INFO_V1, &aad, plaintext)?;
        let envelope = HpkeRequestEnvelopeV1 {
            schema_version: HPKE_SCHEMA_VERSION.to_string(),
            request_id: "req.router".to_string(),
            expires_at_unix: expires,
            enc_base64: STANDARD.encode(&enc),
            ciphertext_base64: STANDARD.encode(ciphertext),
            response_enc_pubkey_base64: STANDARD.encode(response_pub),
        };
        Ok(Sealed {
            body: serde_json::to_vec(&envelope)?,
            enc: <[u8; 32]>::try_from(enc.as_slice())?,
        })
    }

    fn valid_chat() -> Vec<u8> {
        serde_json::to_vec(&json!({
            "model": "test-model",
            "messages": [{ "role": "user", "content": "hello" }],
            "max_tokens": 16,
        }))
        .unwrap_or_default()
    }

    fn hpke_seal(
        state: &ProxyState,
        grant_id: &str,
        plaintext: &[u8],
    ) -> Result<(Sealed, RecipientKeypair), Box<dyn Error>> {
        let proxy_pub = state.hpke_public_key().ok_or("no HPKE key")?;
        let client = RecipientKeypair::generate()?;
        let response_pub = client.public_key().public_key_bytes();
        let sealed = seal_body(
            &proxy_pub,
            grant_id,
            now()?.saturating_add(60),
            &response_pub,
            &response_pub,
            plaintext,
        )?;
        Ok((sealed, client))
    }

    async fn post(
        state: &Arc<ProxyState>,
        content_type: &str,
        grant: &str,
        body: Vec<u8>,
    ) -> Result<(axum::http::StatusCode, Value), Box<dyn Error>> {
        let app = build_router(Arc::clone(state));
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", content_type)
            .header("x-oags-grant", grant)
            .body(Body::from(body))?;
        let response = app.oneshot(req).await?;
        let status = response.status();
        let bytes = response.into_body().collect().await?.to_bytes();
        let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        Ok((status, value))
    }

    fn error_type(value: &Value) -> Option<&str> {
        value["error"]["type"].as_str()
    }

    fn ledger_key(grant_id: &str) -> LedgerKey {
        LedgerKey {
            issuer_id: "issuer-1".to_string(),
            grant_id: grant_id.to_string(),
        }
    }

    #[tokio::test]
    async fn plaintext_json_is_415_when_hpke_is_required() -> TestResult {
        let (state, issuer, _w) =
            offline_state(BackendKind::Vllm, |c| c.hpke_mode = HpkeMode::Required)?;
        let grant = grant_envelope(&state, &issuer, "tenant-a")?;
        let (status, _) = post(&state, "application/json", &grant, valid_chat()).await?;
        assert_eq!(status, axum::http::StatusCode::UNSUPPORTED_MEDIA_TYPE);
        Ok(())
    }

    #[tokio::test]
    async fn hpke_media_type_is_415_when_hpke_is_disabled() -> TestResult {
        let (state, issuer, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let grant = grant_envelope(&state, &issuer, "tenant-a")?;
        let (status, _) = post(&state, HPKE_MEDIA_TYPE, &grant, b"{}".to_vec()).await?;
        assert_eq!(status, axum::http::StatusCode::UNSUPPORTED_MEDIA_TYPE);
        Ok(())
    }

    #[tokio::test]
    async fn all_zero_response_key_is_400_and_charges_nothing() -> TestResult {
        let (state, issuer, _w) =
            offline_state(BackendKind::Vllm, |c| c.hpke_mode = HpkeMode::Required)?;
        let grant_text = grant_envelope(&state, &issuer, "tenant-zero")?;
        let proxy_pub = state.hpke_public_key().ok_or("no HPKE key")?;
        let sealed = seal_body(
            &proxy_pub,
            "grt_tenant-zero",
            now()?.saturating_add(60),
            &[0u8; 32],
            &[0u8; 32],
            &valid_chat(),
        )?;
        let (status, value) = post(&state, HPKE_MEDIA_TYPE, &grant_text, sealed.body).await?;
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(error_type(&value), Some("invalid_response_key"));
        assert_eq!(state.ledger.spent(&ledger_key("grt_tenant-zero")), None);
        let claim =
            state
                .hpke_replay
                .claim(sealed.enc, &ledger_key("grt_tenant-zero"), u64::MAX, 0)?;
        assert_eq!(
            claim,
            ReplayClaim::Claimed,
            "a rejected key must not claim the replay slot"
        );
        Ok(())
    }

    #[tokio::test]
    async fn duplicate_enc_is_409_after_the_first_claim() -> TestResult {
        let (state, issuer, _w) =
            offline_state(BackendKind::Vllm, |c| c.hpke_mode = HpkeMode::Required)?;
        let grant_text = grant_envelope(&state, &issuer, "tenant-dup")?;
        let proxy_pub = state.hpke_public_key().ok_or("no HPKE key")?;
        let response_pub = generate_recipient_key()?.1;
        let sealed = seal_body(
            &proxy_pub,
            "grt_tenant-dup",
            now()?.saturating_add(60),
            &response_pub,
            &response_pub,
            &valid_chat(),
        )?;
        let (first, _) = post(&state, HPKE_MEDIA_TYPE, &grant_text, sealed.body.clone()).await?;
        assert_ne!(first, axum::http::StatusCode::CONFLICT);
        let (second, value) = post(&state, HPKE_MEDIA_TYPE, &grant_text, sealed.body).await?;
        assert_eq!(second, axum::http::StatusCode::CONFLICT);
        assert_eq!(error_type(&value), Some("replay"));
        Ok(())
    }

    #[tokio::test]
    async fn full_per_grant_cache_is_503_and_keeps_live_entries() -> TestResult {
        let (state, issuer, _w) =
            offline_state(BackendKind::Vllm, |c| c.hpke_mode = HpkeMode::Required)?;
        let grant_text = grant_envelope(&state, &issuer, "tenant-full")?;
        let key = ledger_key("grt_tenant-full");
        let retain = now()?.saturating_add(3_600);
        let mut first_enc = [0u8; 32];
        for i in 0..HPKE_REPLAY_PER_GRANT_CAP {
            let mut enc = [0u8; 32];
            for (dst, src) in enc.iter_mut().zip(u64::try_from(i)?.to_be_bytes()) {
                *dst = src;
            }
            if i == 0 {
                first_enc = enc;
            }
            assert_eq!(
                state.hpke_replay.claim(enc, &key, retain, now()?)?,
                ReplayClaim::Claimed
            );
        }
        let proxy_pub = state.hpke_public_key().ok_or("no HPKE key")?;
        let response_pub = generate_recipient_key()?.1;
        let sealed = seal_body(
            &proxy_pub,
            "grt_tenant-full",
            now()?.saturating_add(60),
            &response_pub,
            &response_pub,
            &valid_chat(),
        )?;
        let (status, value) = post(&state, HPKE_MEDIA_TYPE, &grant_text, sealed.body).await?;
        assert_eq!(status, axum::http::StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error_type(&value), Some("replay_cache_full"));
        assert_eq!(
            state.hpke_replay.claim(first_enc, &key, retain, now()?)?,
            ReplayClaim::Duplicate
        );
        Ok(())
    }

    #[tokio::test]
    async fn stream_true_inside_hpke_is_400() -> TestResult {
        let (state, issuer, _w) =
            offline_state(BackendKind::Vllm, |c| c.hpke_mode = HpkeMode::Required)?;
        let grant_text = grant_envelope(&state, &issuer, "tenant-stream")?;
        let plaintext = serde_json::to_vec(&json!({
            "model": "test-model", "messages": [{ "role": "user", "content": "x" }], "stream": true
        }))?;
        let (sealed, _client) = hpke_seal(&state, "grt_tenant-stream", &plaintext)?;
        let (status, value) = post(&state, HPKE_MEDIA_TYPE, &grant_text, sealed.body).await?;
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(error_type(&value), Some("stream_unsupported"));
        Ok(())
    }

    #[tokio::test]
    async fn swapped_response_key_fails_request_authentication() -> TestResult {
        let (state, issuer, _w) =
            offline_state(BackendKind::Vllm, |c| c.hpke_mode = HpkeMode::Required)?;
        let grant_text = grant_envelope(&state, &issuer, "tenant-swap")?;
        let proxy_pub = state.hpke_public_key().ok_or("no HPKE key")?;
        let (_, real_pub) = generate_recipient_key()?;
        let (_, other_pub) = generate_recipient_key()?;
        let sealed = seal_body(
            &proxy_pub,
            "grt_tenant-swap",
            now()?.saturating_add(60),
            &real_pub,
            &other_pub,
            &valid_chat(),
        )?;
        let (status, value) = post(&state, HPKE_MEDIA_TYPE, &grant_text, sealed.body).await?;
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(error_type(&value), Some("decrypt_failed"));
        Ok(())
    }

    #[tokio::test]
    async fn expired_or_long_lived_envelopes_are_400() -> TestResult {
        let (state, issuer, _w) =
            offline_state(BackendKind::Vllm, |c| c.hpke_mode = HpkeMode::Required)?;
        let grant_text = grant_envelope(&state, &issuer, "tenant-time")?;
        let proxy_pub = state.hpke_public_key().ok_or("no HPKE key")?;
        let (_, pub_key) = generate_recipient_key()?;
        let t = now()?;
        for expires in [
            t.saturating_sub(HPKE_EXPIRY_GRACE_SECS + 10),
            t.saturating_add(3_600),
        ] {
            let sealed = seal_body(
                &proxy_pub,
                "grt_tenant-time",
                expires,
                &pub_key,
                &pub_key,
                &valid_chat(),
            )?;
            let (status, value) = post(&state, HPKE_MEDIA_TYPE, &grant_text, sealed.body).await?;
            assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
            assert_eq!(error_type(&value), Some("envelope_expired"));
        }
        Ok(())
    }

    #[tokio::test]
    async fn malformed_envelope_is_400() -> TestResult {
        let (state, issuer, _w) =
            offline_state(BackendKind::Vllm, |c| c.hpke_mode = HpkeMode::Required)?;
        let grant_text = grant_envelope(&state, &issuer, "tenant-bad")?;
        let (status, value) = post(
            &state,
            HPKE_MEDIA_TYPE,
            &grant_text,
            b"{\"schema_version\":1}".to_vec(),
        )
        .await?;
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(error_type(&value), Some("invalid_envelope"));
        Ok(())
    }

    #[tokio::test]
    async fn oips_and_oags_exporter_hooks_enforce_durable_log_ordering() -> TestResult {
        use crate::receipt::{ReceiptBase, Settlement};
        use ballast_core::schema::{OipsLocalitySignalV1, ReceiptOutcome};

        let log_dir = tempfile::tempdir()?;
        let log_path = log_dir.path().to_path_buf();
        let (handles, mut oips_rx, mut oags_rx) = crate::export::ExportHandles::test_channels(16);

        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../ballast-crypto/tests/fixtures");
        let cert = std::fs::read(fixtures.join("test-leaf-cert.pem"))?;
        let key = std::fs::read(fixtures.join("test-leaf-key.pem"))?;
        let weights = tempfile::tempdir()?;
        std::fs::write(weights.path().join("w.bin"), b"weights")?;
        let issuer = Ed25519Keypair::generate()?;
        let mut trusted = std::collections::HashMap::new();
        trusted.insert("issuer-1".to_string(), issuer.verifying_key_bytes());
        let endpoint = ballast_core::endpoint::BackendEndpoint::LoopbackTcp(
            std::net::SocketAddr::from(([127, 0, 0, 1], 9)),
        );
        let mut cfg = crate::ProxyConfig::sovereign_local(
            BackendKind::Vllm,
            endpoint,
            "test-model".to_string(),
            trusted,
            weights.path().to_path_buf(),
            cert,
            ballast_core::secrets::SecretBytes::new(key),
        );
        cfg.allow_loopback_upstream = true;
        cfg.receipt_log_dir = Some(log_path);
        let mut raw_state = ProxyState::new(cfg)?;
        raw_state.set_exporters_for_test(handles);
        let state = Arc::new(raw_state);

        // 1. GET /v1/oips/signal enqueues a content-free locality signal.
        let grant_text = grant_envelope(&state, &issuer, "tenant-export")?;
        let app = build_router(Arc::clone(&state));
        let req = Request::builder()
            .method("GET")
            .uri("/v1/oips/signal")
            .header("x-oags-grant", &grant_text)
            .body(Body::empty())?;
        let resp = app.oneshot(req).await?;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let exported_oips: OipsLocalitySignalV1 = oips_rx.try_recv()?;
        assert_eq!(exported_oips.model_id, "test-model");

        // 2. Healthy durable log append emits receipt to OAGS exporter.
        let k_ok = ledger_key("grt_export_ok");
        state.ledger.reserve(
            &k_ok,
            100,
            1000,
            now()?.saturating_add(600),
            &state.clock,
            now()?,
        )?;
        let settle_ok = Settlement::new(
            Arc::clone(&state),
            k_ok,
            100,
            ReceiptBase {
                request_id: "req_ok".to_string(),
                grant_id: "grt_export_ok".to_string(),
                tenant_id: "tenant-export".to_string(),
                model_id: "test-model".to_string(),
            },
        );
        let receipt =
            super::finish_blocking(&state, settle_ok, ReceiptOutcome::Succeeded, None, None)
                .await
                .map_err(|_| "expected finish_blocking to succeed")?;
        let exported_receipt = oags_rx.try_recv()?;
        assert_eq!(exported_receipt, receipt);

        // 3. Failed durable log append must emit ZERO outbound receipt records.
        state.poison_log_for_test()?;
        let k_fail = ledger_key("grt_export_fail");
        state.ledger.reserve(
            &k_fail,
            100,
            1000,
            now()?.saturating_add(600),
            &state.clock,
            now()?,
        )?;
        let settle_fail = Settlement::new(
            Arc::clone(&state),
            k_fail,
            100,
            ReceiptBase {
                request_id: "req_fail".to_string(),
                grant_id: "grt_export_fail".to_string(),
                tenant_id: "tenant-export".to_string(),
                model_id: "test-model".to_string(),
            },
        );
        let fail_res =
            super::finish_blocking(&state, settle_fail, ReceiptOutcome::Succeeded, None, None)
                .await;
        assert!(fail_res.is_err());
        assert!(oags_rx.try_recv().is_err());

        Ok(())
    }
}
