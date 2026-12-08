// SPDX-License-Identifier: Apache-2.0

//! Allowlisted Axum routes, request admission, and the non-streaming and streaming chat paths.

use crate::chat::{apply_backend_isolation, plan_chat, sanitize_completion, ChatRejection};
use crate::grant::{admit_grant, admit_model, AdmittedGrant, GrantRejection};
use crate::ledger::{LedgerError, LedgerKey};
use crate::receipt::{ReceiptBase, Settlement};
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
    OipsLocalitySignalV1, ReceiptOutcome, OIPS_SCHEMA_VERSION,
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
    let signal = OipsLocalitySignalV1 {
        schema_version: OIPS_SCHEMA_VERSION.to_string(),
        assurance_tier: state.assurance_tier,
        backend: state.backend,
        model_id: state.model_id.clone(),
        queue_depth: u64::try_from(state.in_flight()).unwrap_or(u64::MAX),
        max_concurrency: u64::try_from(state.max_concurrency).unwrap_or(u64::MAX),
        prefix_block_digests: Vec::new(),
        observed_at_unix,
    };
    match serde_json::to_value(&signal) {
        Ok(value) => json_response(StatusCode::OK, &value, Some(&request_id)),
        Err(_) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            &request_id,
        ),
    }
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
    let bytes = match read_body(&headers, body, state.max_request_body_bytes).await {
        Ok(bytes) => bytes,
        Err(status) => return error_response(status, "request_body", &request_id),
    };
    let req: ChatCompletionRequestV1 = match parse_json_no_duplicate_keys(&bytes) {
        Ok(req) => req,
        Err(_) => return error_response(StatusCode::BAD_REQUEST, "invalid_request", &request_id),
    };
    drop(bytes);
    if admit_model(&state, &admitted.grant, &req.model).is_err() {
        return error_response(StatusCode::FORBIDDEN, "forbidden", &request_id);
    }
    let stream = req.stream.unwrap_or(false);
    if stream && state.receipt_log_enabled {
        return error_response(StatusCode::BAD_REQUEST, "stream_unsupported", &request_id);
    }
    let plan = match plan_chat(req, &admitted.grant, state.prompt_limits) {
        Ok(plan) => plan,
        Err(ChatRejection::Invalid(_)) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request", &request_id)
        }
    };
    let grant = &admitted.grant;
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
    forward_chat(
        state,
        settlement,
        plan.fields,
        plan.stream,
        &tenant_id,
        &request_id,
        permit,
    )
    .await
}

async fn forward_chat(
    state: Arc<ProxyState>,
    settlement: Settlement,
    mut fields: Map<String, Value>,
    stream: bool,
    tenant_id: &str,
    request_id: &str,
    permit: OwnedSemaphorePermit,
) -> Response {
    if apply_backend_isolation(&mut fields, state.backend, &state.boot_secret, tenant_id).is_err() {
        settlement.refund_unused();
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            request_id,
        );
    }
    let Ok(payload) = serde_json::to_vec(&Value::Object(fields)).map(Zeroizing::new) else {
        settlement.refund_unused();
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            request_id,
        );
    };
    let sent = state
        .upstream
        .send(
            Method::POST,
            "/v1/chat/completions",
            request_id,
            Some(Bytes::copy_from_slice(&payload)),
        )
        .await;
    drop(payload);
    let response = match sent {
        Ok(response) => response,
        Err(UpstreamError::Unavailable) => {
            tracing::warn!("upstream unavailable before dispatch; reservation refunded");
            settlement.refund_unused();
            return error_response(StatusCode::BAD_GATEWAY, "upstream_unavailable", request_id);
        }
        Err(UpstreamError::Timeout) => {
            return upstream_failure(settlement, StatusCode::GATEWAY_TIMEOUT, request_id).await;
        }
        Err(UpstreamError::Protocol) => {
            return upstream_failure(settlement, StatusCode::BAD_GATEWAY, request_id).await;
        }
    };
    if !response.status().is_success() {
        let status = response.status();
        let _ = timeout(
            state.upstream.timeout(),
            collect_limited(response.into_body(), MAX_ERROR_DRAIN_BYTES),
        )
        .await;
        return upstream_failure(settlement, status, request_id).await;
    }
    if stream {
        stream_response(
            response,
            settlement,
            request_id,
            permit,
            state.upstream.timeout(),
        )
    } else {
        complete_response(&state, settlement, response, request_id).await
    }
}

async fn complete_response(
    state: &ProxyState,
    settlement: Settlement,
    response: hyper::Response<hyper::body::Incoming>,
    request_id: &str,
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
                return upstream_failure(settlement, StatusCode::BAD_GATEWAY, request_id).await
            }
        },
        _ => return upstream_failure(settlement, StatusCode::BAD_GATEWAY, request_id).await,
    };
    let receipt =
        match finish_blocking(settlement, ReceiptOutcome::Succeeded, completion.usage).await {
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
    match finish_blocking(settlement, ReceiptOutcome::UpstreamError, None).await {
        Ok(_) => upstream_error_response(status, request_id),
        Err(response) => response,
    }
}

/// Runs the settlement on a blocking thread so the durable fsync does not stall the reactor.
async fn finish_blocking(
    settlement: Settlement,
    outcome: ReceiptOutcome,
    usage: Option<crate::chat::UpstreamUsage>,
) -> Result<InferenceReceiptV1, Response> {
    let joined = tokio::task::spawn_blocking(move || settlement.finish(outcome, usage)).await;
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
