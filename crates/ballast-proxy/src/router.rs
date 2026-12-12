// SPDX-License-Identifier: Apache-2.0

//! Allowlisted Axum routes, request admission, and the plaintext and HPKE dispatch paths for
//! chat, text completions, embeddings, and responses.

use crate::chat::{apply_backend_isolation, PlanRejection};
use crate::config::HpkeMode;
use crate::envelope::{
    check_window, locality_header_value, open_request, parse_envelope, prepare_response,
    EnvelopeRejection, HpkeReply, HPKE_EXPIRY_GRACE_SECS,
};
use crate::grant::{admit_grant, admit_model, AdmittedGrant, GrantRejection};
use crate::hpke_stream::{HpkeStreamReply, HpkeStreamSealer};
use crate::ledger::{LedgerError, LedgerKey};
use crate::metrics::PROMETHEUS_CONTENT_TYPE;
use crate::receipt::{settle_blocking, ReceiptBase, Settlement};
use crate::replay::ReplayClaim;
use crate::route::{parse_request, plan_request, sanitize_non_stream, Plan, Request, Route, Shape};
use crate::state::now_unix;
use crate::stream::{into_body_stream, StreamSetup, StreamState};
use crate::upstream::{collect_limited, UpstreamError};
use crate::ProxyState;
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use ballast_core::schema::{
    InferenceReceiptV1, OipsLocalitySignalV1, ReceiptOutcome, HPKE_MEDIA_TYPE, OIPS_SCHEMA_VERSION,
};
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine as _;
use bytes::Bytes;
use http_body_util::{BodyExt, Limited};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::OwnedSemaphorePermit;
use tokio::time::timeout;
use zeroize::Zeroizing;

/// Read deadline for the inbound request body.
const BODY_READ_TIMEOUT: Duration = Duration::from_secs(15);
/// Largest upstream error body that is read and discarded.
const MAX_ERROR_DRAIN_BYTES: usize = 64 * 1024;
const GRANT_HEADER: &str = "x-oags-grant";
const RECEIPT_HEADER: &str = "x-oags-receipt";
const REQUEST_ID_HEADER: &str = "x-request-id";
const LOCALITY_HEADER: &str = "x-oips-locality";
const HPKE_STREAM_HEADER: &str = "x-ballast-hpke-stream";
const HPKE_RESPONSE_ENC_HEADER: &str = "x-ballast-hpke-response-enc";

/// Builds the router for the allowlisted routes. Every other path returns `404`.
pub fn build_router(state: Arc<ProxyState>) -> Router {
    let attestation = ballast_attest::router(state.attestation());
    let router = if state.client_ca.is_none() {
        Router::new()
            .route("/healthz", get(healthz))
            .route("/readyz", get(readyz))
    } else {
        Router::new()
    };
    router
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/responses", post(responses))
        .route("/v1/messages", post(messages))
        .route("/v1/rerank", post(rerank))
        .route("/v1/models", get(list_models))
        .route("/metrics", get(metrics))
        .route(
            "/restriction-status",
            get(|State(state): State<Arc<ProxyState>>| async move {
                json_response(StatusCode::OK, &json!(state.restrictions(None, None)), None)
            }),
        )
        .route("/v1/oips/signal", get(oips_signal))
        .with_state(state.clone())
        .merge(attestation)
        .fallback(not_found)
        .layer(axum::middleware::from_fn_with_state(
            state,
            crate::trace::handle,
        ))
}

#[cfg(test)]
#[tokio::test]
async fn readyz_requires_recent_verified_upstream() -> Result<(), Box<dyn std::error::Error>> {
    use tower::ServiceExt;
    let (state, _, _dir) =
        crate::state::test_support::offline_state(ballast_core::BackendKind::Vllm, |_| {})?;
    let response = build_router(state)
        .oneshot(axum::http::Request::get("/readyz").body(Body::empty())?)
        .await?;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    Ok(())
}

pub(crate) fn probe_router(state: crate::server::ProbeState) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/readyz", get(probe_ready))
        .route(
            "/metrics",
            get(
                |State(probe): State<crate::server::ProbeState>, headers: HeaderMap| async move {
                    match probe.get().and_then(std::sync::Weak::upgrade) {
                        Some(state) => metrics(State(state), headers).await,
                        None => error_response(StatusCode::SERVICE_UNAVAILABLE, "initializing", ""),
                    }
                },
            ),
        )
        .route("/restriction-status", get(restriction_status))
        .layer(axum::middleware::from_fn(
            |req: axum::extract::Request, next: axum::middleware::Next| async move {
                if req.method() != Method::GET {
                    return error_response(
                        StatusCode::METHOD_NOT_ALLOWED,
                        "method_not_allowed",
                        "",
                    );
                }
                next.run(req).await
            },
        ))
        .with_state(state)
}
async fn probe_ready(State(probe): State<crate::server::ProbeState>) -> Response {
    if let Some(state) = probe.get().and_then(std::sync::Weak::upgrade) {
        return readyz(State(state)).await;
    }
    json_response(
        StatusCode::SERVICE_UNAVAILABLE,
        &json!({"status":"not_ready","reason":"initializing"}),
        None,
    )
}
async fn restriction_status(State(probe): State<crate::server::ProbeState>) -> Response {
    let Some(state) = probe.get().and_then(std::sync::Weak::upgrade) else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({"generation":null,"snapshot_sha256":null,"admission_paused":true}),
            None,
        );
    };
    json_response(StatusCode::OK, &json!(state.restrictions(None, None)), None)
}
async fn readyz(State(state): State<Arc<ProxyState>>) -> Response {
    if state.circuit.state() != crate::circuit::State::Closed {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({"status":"not_ready","reason":"upstream_circuit_open","upstream_circuit_open":true}),
            None,
        );
    }
    let last = state.last_healthy.lock().ok().and_then(|g| *g);
    let reason = if state.draining.load(std::sync::atomic::Ordering::Acquire) {
        "draining"
    } else if state.restrictions(None, None).admission_paused
        || state
            .pq_replay
            .lock()
            .map_or(true, |cache| cache.len() >= state.pq_replay_cap)
    {
        "admission_paused"
    } else if last.is_none_or(|t| t.elapsed() > state.health_grace) {
        "upstream_unhealthy"
    } else {
        return json_response(StatusCode::OK, &json!({"status":"ready"}), None);
    };
    json_response(
        StatusCode::SERVICE_UNAVAILABLE,
        &json!({"status":"not_ready","reason":reason}),
        None,
    )
}
pub(crate) fn reconnect() -> Response {
    let mut r = error_response(StatusCode::SERVICE_UNAVAILABLE, "reconnect", "");
    r.headers_mut()
        .insert(header::CONNECTION, HeaderValue::from_static("close"));
    r
}
async fn healthz() -> Response {
    json_response(StatusCode::OK, &json!({ "status": "ok" }), None)
}

async fn metrics(State(state): State<Arc<ProxyState>>, headers: HeaderMap) -> Response {
    let request_id = state.request_id(supplied_request_id(&headers));
    let Some(expected_token) = state.metrics_bearer_token.as_ref() else {
        return error_response(
            StatusCode::NOT_IMPLEMENTED,
            "endpoint_disabled",
            &request_id,
        );
    };
    let mut auth_values = headers.get_all(header::AUTHORIZATION).iter();
    let (Some(first), None) = (auth_values.next(), auth_values.next()) else {
        return unauthorized(&request_id);
    };
    let Some(supplied) = first.to_str().ok().and_then(|v| v.strip_prefix("Bearer ")) else {
        return unauthorized(&request_id);
    };
    if !ballast_crypto::constant_time_eq(supplied.as_bytes(), expected_token.as_slice()) {
        return unauthorized(&request_id);
    }
    let inflight = state
        .max_concurrency
        .saturating_sub(state.inflight.available_permits());
    let mut body = state.metrics.render_prometheus(
        state.assurance_tier,
        state.backend,
        state.tls.fips_active(),
        inflight,
        state.max_concurrency,
    );
    state.metrics.write_limits(&mut body, &state.circuit);
    let mut response = Response::new(Body::from(body));
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(PROMETHEUS_CONTENT_TYPE),
    );
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if let Ok(value) = HeaderValue::from_str(&request_id) {
        response
            .headers_mut()
            .insert(HeaderName::from_static(REQUEST_ID_HEADER), value);
    }
    response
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
    let admitted = match admit(&state, &headers, &request_id) {
        Ok(admitted) => admitted,
        Err(response) => return response,
    };
    let mut data = Vec::new();
    if admitted.grant.min_assurance_tier <= state.assurance_tier {
        if admitted
            .grant
            .allowed_models
            .iter()
            .any(|m| m == &state.model_id)
        {
            data.push(json!({ "id": state.model_id, "object": "model" }));
        }
        for adapter in &state.lora_adapters {
            if admitted
                .grant
                .allowed_models
                .iter()
                .any(|m| m == &adapter.adapter_id)
            {
                data.push(json!({ "id": adapter.adapter_id, "object": "model" }));
            }
        }
    }
    let body = json!({
        "object": "list",
        "data": data,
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
    serve_inference(state, Route::Chat, headers, body).await
}

async fn completions(
    State(state): State<Arc<ProxyState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    serve_inference(state, Route::Completions, headers, body).await
}

async fn embeddings(
    State(state): State<Arc<ProxyState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    serve_inference(state, Route::Embeddings, headers, body).await
}

async fn responses(
    State(state): State<Arc<ProxyState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    serve_inference(state, Route::Responses, headers, body).await
}

async fn messages(
    State(state): State<Arc<ProxyState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    serve_inference(state, Route::Messages, headers, body).await
}
async fn rerank(State(state): State<Arc<ProxyState>>, headers: HeaderMap, body: Body) -> Response {
    serve_inference(state, Route::Rerank, headers, body).await
}
struct Permits {
    global: OwnedSemaphorePermit,
    tenant: Option<crate::ratelimit::Guard>,
}

fn rejected(
    state: &ProxyState,
    id: &str,
    crate::ratelimit::Rejection(reason, wait): crate::ratelimit::Rejection,
) -> Response {
    state.metrics.reject_limit();
    let mut r = error_response(StatusCode::TOO_MANY_REQUESTS, reason, id);
    if let Some(seconds) = wait {
        r.headers_mut().insert(header::RETRY_AFTER, seconds.into());
    }
    r
}

fn blocked(state: &ProxyState, id: &str) -> Option<Response> {
    if state.circuit.state() == crate::circuit::State::Closed {
        return None;
    }
    let mut r = error_response(StatusCode::SERVICE_UNAVAILABLE, "upstream_circuit_open", id);
    r.headers_mut()
        .insert(header::RETRY_AFTER, state.circuit.retry_after().into());
    Some(r)
}

/// Admission order for every inference route: grant, feature gate, concurrency, body mode.
async fn serve_inference(
    state: Arc<ProxyState>,
    route: Route,
    headers: HeaderMap,
    body: Body,
) -> Response {
    if headers
        .get("x-ballast-stream-mode")
        .is_some_and(|v| v == "progressive")
    {
        state
            .metrics
            .progressive
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let request_id = state.request_id(supplied_request_id(&headers));
    if state.draining.load(std::sync::atomic::Ordering::Acquire) {
        return reconnect();
    }
    if state.restrictions(None, None).admission_paused {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "admission_paused",
            &request_id,
        );
    }
    if state.l5.is_some() && media_type(&headers).as_deref() != Some(HPKE_MEDIA_TYPE) {
        return error_response(StatusCode::BAD_REQUEST, "pq_policy_violation", &request_id);
    }
    if state.require_pq && media_type(&headers).as_deref() != Some(HPKE_MEDIA_TYPE) {
        return error_response(
            StatusCode::UPGRADE_REQUIRED,
            "PQ_HPKE_REQUIRED",
            &request_id,
        );
    }
    let admitted = match admit(&state, &headers, &request_id) {
        Ok(admitted) => admitted,
        Err(response) => return response,
    };
    if route == Route::Embeddings && !state.embeddings_enabled {
        return error_response(
            StatusCode::NOT_IMPLEMENTED,
            "endpoint_disabled",
            &request_id,
        );
    }
    if let Some(response) = blocked(&state, &request_id) {
        return response;
    }
    let tenant = match state.limits.acquire(&admitted) {
        Ok(g) => g,
        Err(e) => return rejected(&state, &request_id, e),
    };
    let Ok(global) = Arc::clone(&state.inflight).try_acquire_owned() else {
        return busy_response(&request_id);
    };
    let permit = Permits { global, tenant };
    match select_body_kind(&headers, state.hpke_mode) {
        None => error_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "unsupported_media_type",
            &request_id,
        ),
        Some(BodyKind::Plaintext) => {
            state.metrics.inc_request(route, false);
            plaintext_inference(state, route, admitted, &headers, body, permit, request_id).await
        }
        Some(BodyKind::Hpke) => {
            state.metrics.inc_request(route, true);
            hpke_inference(state, route, admitted, &headers, body, permit, request_id).await
        }
    }
}

async fn plaintext_inference(
    state: Arc<ProxyState>,
    route: Route,
    admitted: AdmittedGrant,
    headers: &HeaderMap,
    body: Body,
    permit: Permits,
    request_id: String,
) -> Response {
    let bytes = match read_body(headers, body, state.max_request_body_bytes).await {
        Ok(bytes) => bytes,
        Err(status) => return error_response(status, "request_body", &request_id),
    };
    let Some(parsed) = parse_request(route, &bytes) else {
        return error_response(StatusCode::BAD_REQUEST, "invalid_request", &request_id);
    };
    drop(bytes);
    run_request(
        state,
        admitted,
        parsed.request,
        request_id,
        permit,
        Delivery::Plaintext(
            headers
                .get("x-ballast-stream-mode")
                .is_some_and(|v| v == "progressive"),
        ),
    )
    .await
}

fn hpke_wire_cap(max: usize) -> usize {
    max.saturating_mul(2)
        .min(crate::config::MAX_BODY_LIMIT_BYTES)
}

fn decrypted_cap(max: usize) -> usize {
    // Reserve envelope metadata and base64 expansion at the absolute wire ceiling.
    max.min(
        crate::config::MAX_BODY_LIMIT_BYTES
            .saturating_sub(65536)
            .saturating_mul(3)
            / 4,
    )
}

/// Runs the HPKE pipeline: open, parse, build the mode-specific response sender, claim the
/// replay slot, then hand the decrypted request to the budget and upstream path.
async fn hpke_inference(
    state: Arc<ProxyState>,
    route: Route,
    admitted: AdmittedGrant,
    headers: &HeaderMap,
    body: Body,
    permit: Permits,
    request_id: String,
) -> Response {
    let raw = match read_body(headers, body, hpke_wire_cap(state.max_request_body_bytes)).await {
        Ok(raw) => raw,
        Err(status) => return error_response(status, "request_body", &request_id),
    };
    if state.pq.is_some() || state.l5.is_some() {
        if let Ok(env) = ballast_core::schema::parse_json_no_duplicate_keys::<
            ballast_core::schema::HpkeRequestEnvelopeV2,
        >(&raw)
        {
            if state.l5.is_some() && env.kem_id != 0x42 {
                return error_response(StatusCode::BAD_REQUEST, "pq_policy_violation", &request_id);
            }
            let id = env.request_id.clone();
            let (parsed, delivery) = match open_pq(&state, route, &admitted.grant.grant_id, env) {
                Ok(value) => value,
                Err(status) => return error_response(status, "invalid_hpke_envelope", &id),
            };
            return run_request(state, admitted, parsed.request, id, permit, delivery).await;
        }
        if state.l5.is_some() {
            return error_response(StatusCode::BAD_REQUEST, "pq_policy_violation", &request_id);
        }
        if state.require_pq {
            return error_response(
                StatusCode::UPGRADE_REQUIRED,
                "PQ_HPKE_REQUIRED",
                &request_id,
            );
        }
    }
    let envelope = match parse_envelope(&raw) {
        Ok(parsed) => parsed,
        Err(rejection) => return envelope_error(rejection, &request_id),
    };
    classical_inference(state, route, admitted, envelope, permit).await
}

async fn classical_inference(
    state: Arc<ProxyState>,
    route: Route,
    admitted: AdmittedGrant,
    envelope: crate::envelope::ParsedEnvelope,
    permit: Permits,
) -> Response {
    let request_id = envelope.request_id.clone();
    let Ok(system_now) = now_unix() else {
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            &request_id,
        );
    };
    let effective = state.clock.effective_now(system_now);
    if let Err(rejection) = check_window(envelope.expires_at_unix, effective) {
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
        &envelope,
        &grant_id,
        state.assurance_tier,
        decrypted_cap(state.max_request_body_bytes),
        route.request_aad(),
    ) {
        Ok(plaintext) => plaintext,
        Err(rejection) => return envelope_error(rejection, &request_id),
    };
    let Some(parsed) = parse_request(route, &plaintext) else {
        return error_response(StatusCode::BAD_REQUEST, "invalid_request", &request_id);
    };
    drop(plaintext);
    let delivery = if parsed.stream {
        match HpkeStreamReply::new(
            request_id.clone(),
            grant_id.clone(),
            state.assurance_tier,
            envelope.request_enc,
            &envelope.response_enc_pubkey,
            system_now,
        ) {
            Ok(reply) => Delivery::HpkeStream(reply),
            Err(rejection) => return envelope_error(rejection, &request_id),
        }
    } else {
        match prepare_response(&envelope.response_enc_pubkey) {
            Ok((response_enc, sender)) => Delivery::Hpke(HpkeReply {
                request_id: request_id.clone(),
                grant_id: grant_id.clone(),
                tier: state.assurance_tier,
                request_enc: envelope.request_enc,
                response_enc,
                sender: crate::envelope::ReplyKey::Classical(sender),
                observed_at_unix: system_now,
            }),
            Err(rejection) => return envelope_error(rejection, &request_id),
        }
    };
    let key = LedgerKey {
        issuer_id: admitted.grant.issuer_id.clone(),
        grant_id,
    };
    if let Err(resp) = claim_hpke_replay(
        &state,
        envelope.request_enc,
        &key,
        envelope.expires_at_unix,
        &request_id,
    ) {
        return resp;
    }
    run_request(
        state,
        admitted,
        parsed.request,
        request_id,
        permit,
        delivery,
    )
    .await
}

fn open_pq(
    state: &ProxyState,
    route: Route,
    grant_id: &str,
    env: ballast_core::schema::HpkeRequestEnvelopeV2,
) -> Result<(crate::route::Parsed, Delivery), StatusCode> {
    let bad = StatusCode::BAD_REQUEST;
    env.validate().map_err(|_| bad)?;
    let now = state
        .clock
        .effective_now(now_unix().map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?);
    if env.exp_unix <= now || env.exp_unix > now.saturating_add(300) {
        return Err(bad);
    }
    let enc = STANDARD.decode(&env.enc_base64).map_err(|_| bad)?;
    let hash = ballast_crypto::sha256(&enc);
    // Reject previously authenticated encapsulations even if outer metadata was changed.
    // The insertion after authentication repeats this check atomically for concurrent opens.
    if state
        .pq_replay
        .lock()
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?
        .contains(&hash)
    {
        return Err(StatusCode::CONFLICT);
    }
    let ct = STANDARD.decode(env.ciphertext_base64).map_err(|_| bad)?;
    let tier = state.assurance_tier;
    let request_id = env.request_id;
    let aad = ballast_core::schema::build_pq_request_aad(
        env.kem_id,
        route.path(),
        &request_id,
        grant_id,
        tier,
        env.exp_unix,
        &hash,
    )
    .map_err(|_| bad)?;
    let (plain, response) = match env.kem_id {
        0x42 => state.l5.as_ref().ok_or(bad)?.recipient(&enc),
        0x647a => ballast_crypto::hpke_pq::setup_pq_recipient(&enc, state.pq.as_ref().ok_or(bad)?),
        _ => return Err(bad),
    }
    .and_then(|ctx| ctx.open(&aad, &ct))
    .map_err(|_| bad)?;
    let metric = if env.kem_id == 0x42 {
        &state.metrics.kem
    } else {
        &state.metrics.xwing
    };
    metric.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if plain.len() > decrypted_cap(state.max_request_body_bytes) {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    {
        let mut cache = state
            .pq_replay
            .lock()
            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
        if cache.contains(&hash) {
            return Err(StatusCode::CONFLICT);
        }
        if cache.len() >= state.pq_replay_cap {
            return Err(StatusCode::SERVICE_UNAVAILABLE);
        }
        cache.insert(hash);
    }
    let parsed = parse_request(route, &plain).ok_or(bad)?;
    let grant_id = grant_id.to_string();
    let delivery = if parsed.stream {
        Delivery::HpkeStream(HpkeStreamReply {
            request_id,
            grant_id,
            tier,
            request_enc: hash,
            response_enc: hash,
            sender: crate::hpke_stream::StreamKey::Pq(response.into_stream_sealer()),
            observed_at_unix: now,
        })
    } else {
        Delivery::Hpke(HpkeReply {
            request_id,
            grant_id,
            tier,
            request_enc: hash,
            response_enc: hash,
            sender: crate::envelope::ReplyKey::Pq(
                response,
                env.enc_base64,
                env.exp_unix,
                env.kem_id,
            ),
            observed_at_unix: now,
        })
    };
    Ok((parsed, delivery))
}

/// Claims the HPKE replay slot for `(request_enc, key)` before any budget or upstream work.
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

/// How the response leaves the proxy. Chosen from the request's `stream` flag and body mode.
enum Delivery {
    Plaintext(bool),
    Hpke(HpkeReply),
    HpkeStream(HpkeStreamReply),
}

impl Delivery {
    /// Returns `true` when this delivery can carry a response for the given stream flag.
    const fn fits(&self, stream: bool) -> bool {
        match self {
            Self::Plaintext(_) => true,
            Self::Hpke(_) => !stream,
            Self::HpkeStream(_) => stream,
        }
    }
}

/// Budget, isolation, and upstream path shared by plaintext and HPKE requests on every route.
#[allow(clippy::too_many_lines)]
async fn run_request(
    state: Arc<ProxyState>,
    admitted: AdmittedGrant,
    request: Request,
    request_id: String,
    permit: Permits,
    delivery: Delivery,
) -> Response {
    let started_at = std::time::Instant::now();
    let grant = &admitted.grant;
    let Ok(adapter_manifest_sha256) = admit_model(&state, grant, request.model()) else {
        return error_response(StatusCode::FORBIDDEN, "forbidden", &request_id);
    };
    let status = state.restrictions(Some(&grant.grant_id), adapter_manifest_sha256.as_deref());
    if status.admission_paused {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "admission_paused",
            &request_id,
        );
    }
    if status.denied {
        return error_response(StatusCode::FORBIDDEN, "forbidden", &request_id);
    }
    let plan = match plan_request(request, grant, state.prompt_limits, adapter_manifest_sha256) {
        Ok(plan) => plan,
        Err(PlanRejection::Invalid("reasoning_requires_token_limit")) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "reasoning_requires_token_limit",
                &request_id,
            )
        }
        Err(PlanRejection::Invalid(_)) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request", &request_id)
        }
    };
    if plan.multimodal {
        state
            .metrics
            .images
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if !delivery.fits(plan.stream) {
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            &request_id,
        );
    }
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
    if let Some(response) = blocked(&state, &request_id) {
        return response;
    }
    let Permits {
        global: permit,
        mut tenant,
    } = permit;
    if let Some(g) = tenant.as_mut() {
        if let Err(e) = g.reserve(plan.reserved) {
            return rejected(&state, &request_id, e);
        }
    }
    match state.ledger.reserve_checked(
        &key,
        plan.reserved,
        grant.max_total_tokens_budget,
        grant.expires_at_unix,
        &state.clock,
        system_now,
        admitted.policy_generation,
        &admitted.verifying_key,
    ) {
        Ok(()) => {}
        Err(LedgerError::AdmissionPaused) => {
            return error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "admission_paused",
                &request_id,
            )
        }
        Err(LedgerError::PolicyRevoked) => {
            state.metrics.inc_grant_rejected();
            return unauthorized(&request_id);
        }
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
        model_id: plan.model.clone(),
    };
    let tenant_id = grant.tenant_id.clone();
    let reserved = plan.reserved;
    let mut settlement = Settlement::new(Arc::clone(&state), key, reserved, base)
        .with_adapter_manifest_sha256(plan.adapter_manifest_sha256.clone());
    if let Some(g) = tenant.as_mut() {
        g.commit();
    }
    settlement.tenant = tenant;
    if !state.claim_tenant(&tenant_id) {
        settlement.refund_unused();
        return error_response(StatusCode::FORBIDDEN, "tenant_not_admitted", &request_id);
    }
    let dispatch = Dispatch {
        settlement,
        plan,
        tenant_id,
        request_id,
        permit,
        delivery,
        started_at,
    };
    forward(state, dispatch).await
}

/// Everything the upstream stage needs once budget is reserved.
struct Dispatch {
    settlement: Settlement,
    plan: Plan,
    tenant_id: String,
    request_id: String,
    permit: OwnedSemaphorePermit,
    delivery: Delivery,
    started_at: std::time::Instant,
}

#[allow(clippy::too_many_lines)]
async fn forward(state: Arc<ProxyState>, dispatch: Dispatch) -> Response {
    let Dispatch {
        settlement,
        plan,
        tenant_id,
        request_id,
        permit,
        delivery,
        started_at,
    } = dispatch;
    let is_hpke = !matches!(delivery, Delivery::Plaintext(_));
    let Plan {
        route,
        model,
        stream,
        mut fields,
        shape,
        include_usage,
        ..
    } = plan;
    if apply_backend_isolation(
        &mut fields.0,
        state.backend,
        &state.boot_secret,
        &tenant_id,
        &model,
    )
    .is_err()
    {
        settlement.refund_unused();
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            &request_id,
        );
    }
    let body_guard =
        crate::json_guard::ZeroizingValue(Value::Object(std::mem::take(&mut fields.0)));
    let Ok(payload) = serde_json::to_vec(&*body_guard).map(Zeroizing::new) else {
        settlement.refund_unused();
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            &request_id,
        );
    };
    drop(body_guard);
    let sent = state
        .upstream
        .send(
            Method::POST,
            route.path(),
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
            state
                .metrics
                .observe_request_duration(route, is_hpke, started_at.elapsed());
            return error_response(StatusCode::BAD_GATEWAY, "upstream_unavailable", &request_id);
        }
        Err(UpstreamError::Timeout) => {
            let out = upstream_failure(settlement, StatusCode::GATEWAY_TIMEOUT, &request_id).await;
            state
                .metrics
                .observe_request_duration(route, is_hpke, started_at.elapsed());
            return out;
        }
        Err(UpstreamError::Protocol) => {
            let out = upstream_failure(settlement, StatusCode::BAD_GATEWAY, &request_id).await;
            state
                .metrics
                .observe_request_duration(route, is_hpke, started_at.elapsed());
            return out;
        }
    };
    if !response.status().is_success() {
        let status = response.status();
        let _ = timeout(
            state.upstream.timeout(),
            crate::upstream::collect_limited(response.into_body(), MAX_ERROR_DRAIN_BYTES),
        )
        .await;
        let out = upstream_failure(settlement, status, &request_id).await;
        state
            .metrics
            .observe_request_duration(route, is_hpke, started_at.elapsed());
        return out;
    }
    if stream {
        let Some(kind) = shape.sse_kind() else {
            let out = upstream_failure(settlement, StatusCode::BAD_GATEWAY, &request_id).await;
            state
                .metrics
                .observe_request_duration(route, is_hpke, started_at.elapsed());
            return out;
        };
        return stream_response(
            &state,
            response,
            settlement,
            &request_id,
            permit,
            started_at,
            StreamRequest {
                kind,
                include_usage,
                allowed_tools: plan.allowed_tools,
                delivery,
            },
        );
    }
    let out = complete_response(
        &state,
        settlement,
        response,
        &request_id,
        &model,
        shape,
        &plan.allowed_tools,
        delivery,
    )
    .await;
    state
        .metrics
        .observe_request_duration(route, is_hpke, started_at.elapsed());
    out
}

/// Non-streaming path: reads, sanitizes, settles, and returns one response.
#[allow(clippy::too_many_arguments)]
async fn complete_response(
    state: &ProxyState,
    settlement: Settlement,
    response: hyper::Response<hyper::body::Incoming>,
    request_id: &str,
    expected_model: &str,
    shape: Shape,
    allowed_tools: &[String],
    delivery: Delivery,
) -> Response {
    let collected = timeout(
        state.upstream.timeout(),
        collect_limited(response.into_body(), shape.max_response_bytes()),
    )
    .await;
    let sanitized = match collected {
        Ok(Ok(bytes)) => match sanitize_non_stream(shape, expected_model, allowed_tools, &bytes) {
            Ok(sanitized) => sanitized,
            Err(_) => {
                return upstream_failure(settlement, StatusCode::BAD_GATEWAY, request_id).await
            }
        },
        _ => return upstream_failure(settlement, StatusCode::BAD_GATEWAY, request_id).await,
    };
    match delivery {
        Delivery::Plaintext(_) => {
            let Ok(receipt) = settle_blocking(
                settlement,
                None,
                ReceiptOutcome::Succeeded,
                sanitized.usage,
                None,
            )
            .await
            else {
                return receipt_unavailable(request_id);
            };
            let mut out = build_response(
                StatusCode::OK,
                "application/json",
                sanitized.body,
                request_id,
            );
            attach_receipt_header(&mut out, &receipt);
            out
        }
        Delivery::Hpke(reply) => {
            let locality = locality_signal(state, reply.observed_at_unix);
            let completion_body = Zeroizing::new(sanitized.body);
            let Ok(sealed) = reply.seal(&completion_body) else {
                // The upstream exchange succeeded, but no sealed body can leave. The full charge stays.
                let _ =
                    settle_blocking(settlement, None, ReceiptOutcome::UpstreamError, None, None)
                        .await;
                return error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal_error",
                    request_id,
                );
            };
            let Ok(receipt) = settle_blocking(
                settlement,
                None,
                ReceiptOutcome::Succeeded,
                sanitized.usage,
                Some(sealed.envelope_sha256),
            )
            .await
            else {
                return receipt_unavailable(request_id);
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
        Delivery::HpkeStream(_) => {
            let _ =
                settle_blocking(settlement, None, ReceiptOutcome::UpstreamError, None, None).await;
            error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                request_id,
            )
        }
    }
}

/// Parameters for one streamed response, after the upstream accepted the request.
struct StreamRequest {
    kind: crate::sse::SseKind,
    include_usage: bool,
    allowed_tools: Vec<String>,
    delivery: Delivery,
}

/// Starts the sanitized stream. HPKE streams add their stream headers and the locality signal.
fn stream_response(
    state: &Arc<ProxyState>,
    response: hyper::Response<hyper::body::Incoming>,
    settlement: Settlement,
    request_id: &str,
    permit: OwnedSemaphorePermit,
    started_at: std::time::Instant,
    request: StreamRequest,
) -> Response {
    let StreamRequest {
        kind,
        include_usage,
        allowed_tools,
        delivery,
    } = request;
    let digest_plaintext = matches!(delivery, Delivery::Plaintext(true));
    let (sealer, hpke_headers) = match delivery {
        Delivery::Plaintext(_) => (None, None),
        Delivery::HpkeStream(reply) => {
            let response_enc = reply.response_enc;
            let locality = locality_signal(state, reply.observed_at_unix);
            match HpkeStreamSealer::new(reply) {
                Ok(sealer) => (Some(sealer), Some((response_enc, locality))),
                Err(_) => {
                    return error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "internal_error",
                        request_id,
                    )
                }
            }
        }
        Delivery::Hpke(_) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                request_id,
            )
        }
    };
    let setup = StreamSetup {
        digest_plaintext,
        kind,
        include_usage,
        allowed_tools,
        idle_timeout: state.upstream.timeout(),
        settlement,
        permit,
        sealer,
    };
    let stream = StreamState::new(response.into_body(), setup)
        .with_state_and_start(Arc::clone(state), started_at.into());
    let mut out = build_response(StatusCode::OK, "text/event-stream", Vec::new(), request_id);
    if let Some((response_enc, locality)) = hpke_headers {
        let headers = out.headers_mut();
        headers.insert(
            HeaderName::from_static(HPKE_STREAM_HEADER),
            HeaderValue::from_static("1"),
        );
        if let Ok(value) = HeaderValue::from_str(&STANDARD.encode(response_enc)) {
            headers.insert(HeaderName::from_static(HPKE_RESPONSE_ENC_HEADER), value);
        }
        attach_locality_header(&mut out, &locality);
        state.exporters().try_send_oips(locality);
    }
    *out.body_mut() = Body::from_stream(into_body_stream(stream));
    out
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
    match settle_blocking(settlement, None, ReceiptOutcome::UpstreamError, None, None).await {
        Ok(_) => upstream_error_response(status, request_id),
        Err(_) => receipt_unavailable(request_id),
    }
}

fn receipt_unavailable(request_id: &str) -> Response {
    error_response(
        StatusCode::INTERNAL_SERVER_ERROR,
        "receipt_unavailable",
        request_id,
    )
}

fn admit(
    state: &ProxyState,
    headers: &HeaderMap,
    request_id: &str,
) -> Result<AdmittedGrant, Response> {
    let mut values = headers.get_all(GRANT_HEADER).iter();
    let (Some(first), None) = (values.next(), values.next()) else {
        state.metrics.inc_grant_rejected();
        return Err(unauthorized(request_id));
    };
    let Ok(envelope) = first.to_str() else {
        state.metrics.inc_grant_rejected();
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
        if rejection == GrantRejection::AdmissionPaused {
            return error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "admission_paused",
                request_id,
            );
        }
        state.metrics.inc_grant_rejected();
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
        if encoded.len() > ballast_crypto::receipt::MAX_RECEIPT_HEADER_BYTES {
            return;
        }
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
    use crate::ledger::LedgerKey;
    use crate::receipt::{ReceiptBase, Settlement};
    use crate::replay::{ReplayClaim, HPKE_REPLAY_PER_GRANT_CAP};
    use crate::state::test_support::offline_state;
    use crate::ProxyState;
    use axum::body::Body;
    use axum::http::Request;
    use ballast_core::schema::{
        build_hpke_request_aad, build_hpke_request_aad_v2, HpkeRequestEnvelopeV1, ReceiptOutcome,
        HPKE_MEDIA_TYPE, HPKE_SCHEMA_VERSION,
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

    #[tokio::test]
    async fn tenant_guard_precedes_global_permit_and_releases_on_cancel() -> TestResult {
        let (state, issuer, _dir) = offline_state(BackendKind::Vllm, |cfg| {
            cfg.max_concurrency = 1;
            cfg.tenant_max_concurrency = 1;
        })?;
        let grant = grant_envelope(&state, &issuer, "tenant-held")?;
        let app = build_router(state.clone());
        let request = |body| {
            Request::post("/v1/responses")
                .header("content-type", "application/json")
                .header("x-oags-grant", &grant)
                .body(body)
        };
        let stream = futures_util::stream::pending::<Result<bytes::Bytes, std::io::Error>>();
        let mut pending = Box::pin(app.clone().oneshot(request(Body::from_stream(stream))?));
        assert!(futures_util::poll!(&mut pending).is_pending());
        assert_eq!(state.inflight.available_permits(), 0);
        let response = app.clone().oneshot(request(Body::empty())?).await?;
        assert_eq!(response.status(), 429);
        let body = response.into_body().collect().await?.to_bytes();
        assert!(String::from_utf8_lossy(&body).contains("tenant_concurrency_exceeded"));
        drop(pending);
        assert_eq!(state.inflight.available_permits(), 1);
        assert_eq!(app.oneshot(request(Body::empty())?).await?.status(), 400);
        Ok(())
    }

    #[tokio::test]
    async fn probe_metrics_and_tls_restrictions() -> TestResult {
        let token = "0123456789abcdef0123456789abcdef01234567";
        let (state, _, _dir) = offline_state(BackendKind::Vllm, |cfg| {
            cfg.metrics_bearer_token = Some(ballast_core::secrets::SecretBytes::new(
                token.as_bytes().to_vec(),
            ));
        })?;
        let probe = crate::server::ProbeState::default();
        probe.set(Arc::downgrade(&state)).map_err(|_| "probe")?;
        let app = super::probe_router(probe);
        assert_eq!(
            app.clone()
                .oneshot(Request::get("/metrics").body(Body::empty())?)
                .await?
                .status(),
            401
        );
        let metrics = fetch_metrics_text(app, token).await?;
        for name in [
            "upstream_circuit_state",
            "upstream_circuit_trips_total",
            "rate_limit_rejected_total",
            "inflight_requests",
        ] {
            assert!(metrics.contains(&format!("ballast_{name} 0")));
        }
        assert_eq!(
            build_router(state)
                .oneshot(Request::get("/restriction-status").body(Body::empty())?)
                .await?
                .status(),
            200
        );
        Ok(())
    }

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

    async fn post_to(
        state: &Arc<ProxyState>,
        path: &str,
        content_type: &str,
        grant: &str,
        body: Vec<u8>,
    ) -> Result<(axum::http::StatusCode, Value), Box<dyn Error>> {
        let app = build_router(Arc::clone(state));
        let req = Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", content_type)
            .header("x-oags-grant", grant)
            .body(Body::from(body))?;
        let response = app.oneshot(req).await?;
        let status = response.status();
        let bytes = response.into_body().collect().await?.to_bytes();
        let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        Ok((status, value))
    }

    async fn post(
        state: &Arc<ProxyState>,
        content_type: &str,
        grant: &str,
        body: Vec<u8>,
    ) -> Result<(axum::http::StatusCode, Value), Box<dyn Error>> {
        post_to(state, "/v1/chat/completions", content_type, grant, body).await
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

    #[test]
    fn hpke_limits_preserve_plaintext_and_bound_wire_expansion() {
        let mib = 1024 * 1024;
        assert_eq!(super::hpke_wire_cap(mib), 2 * mib);
        assert_eq!(super::decrypted_cap(mib), mib);
        assert_eq!(super::hpke_wire_cap(usize::MAX), 16 * mib);
        assert_eq!(super::decrypted_cap(16 * mib), 12_533_760);
    }

    #[tokio::test]
    async fn default_hpke_accepts_900_kib_plaintext() -> TestResult {
        let (state, issuer, _w) =
            offline_state(BackendKind::Vllm, |c| c.hpke_mode = HpkeMode::Required)?;
        assert_eq!(state.max_request_body_bytes, 1024 * 1024);
        let grant = grant_envelope(&state, &issuer, "large")?;
        // JSON whitespace isolates the transport limit from the prompt budget.
        let mut plain = valid_chat();
        plain.resize(900 * 1024, b' ');
        let (sealed, _client) = hpke_seal(&state, "grt_large", &plain)?;
        assert!(sealed.body.len() > 1024 * 1024);
        let (status, value) = post(&state, HPKE_MEDIA_TYPE, &grant, sealed.body).await?;
        // Reaching the offline backend proves the envelope opened and passed admission.
        assert_eq!(status, axum::http::StatusCode::BAD_GATEWAY);
        assert_eq!(error_type(&value), Some("upstream_unavailable"));
        Ok(())
    }

    #[tokio::test]
    async fn hpke_stream_is_admitted_and_refunded_when_no_backend_listens() -> TestResult {
        let (state, issuer, _w) =
            offline_state(BackendKind::Vllm, |c| c.hpke_mode = HpkeMode::Required)?;
        let grant_text = grant_envelope(&state, &issuer, "tenant-stream")?;
        let plaintext = serde_json::to_vec(&json!({
            "model": "test-model", "messages": [{ "role": "user", "content": "x" }], "stream": true
        }))?;
        let (sealed, _client) = hpke_seal(&state, "grt_tenant-stream", &plaintext)?;
        let (status, value) = post(&state, HPKE_MEDIA_TYPE, &grant_text, sealed.body).await?;
        assert_eq!(status, axum::http::StatusCode::BAD_GATEWAY);
        assert_eq!(error_type(&value), Some("upstream_unavailable"));
        assert_eq!(
            state.ledger.spent(&ledger_key("grt_tenant-stream")),
            Some(0)
        );
        Ok(())
    }

    #[tokio::test]
    async fn request_sealed_for_one_route_fails_authentication_on_another() -> TestResult {
        let (state, issuer, _w) =
            offline_state(BackendKind::Vllm, |c| c.hpke_mode = HpkeMode::Required)?;
        let grant_text = grant_envelope(&state, &issuer, "tenant-route")?;
        let proxy_pub = state.hpke_public_key().ok_or("no HPKE key")?;
        let response_pub = generate_recipient_key()?.1;
        let expires = now()?.saturating_add(60);
        let plaintext = serde_json::to_vec(&json!({
            "model": "test-model", "prompt": "x", "max_tokens": 4
        }))?;
        let aad = build_hpke_request_aad_v2(
            "/v1/completions",
            "req.router",
            "grt_tenant-route",
            AssuranceTier::SovereignLocal,
            expires,
            &response_pub,
        )?;
        let (enc, ciphertext) = seal_once(&proxy_pub, HPKE_INFO_V1, &aad, &plaintext)?;
        let envelope = HpkeRequestEnvelopeV1 {
            schema_version: HPKE_SCHEMA_VERSION.to_string(),
            request_id: "req.router".to_string(),
            expires_at_unix: expires,
            enc_base64: STANDARD.encode(&enc),
            ciphertext_base64: STANDARD.encode(ciphertext),
            response_enc_pubkey_base64: STANDARD.encode(response_pub),
        };
        let body = serde_json::to_vec(&envelope)?;
        let (status, value) = post_to(
            &state,
            "/v1/chat/completions",
            HPKE_MEDIA_TYPE,
            &grant_text,
            body.clone(),
        )
        .await?;
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(error_type(&value), Some("decrypt_failed"));
        let claim = state.hpke_replay.claim(
            <[u8; 32]>::try_from(enc.as_slice())?,
            &ledger_key("grt_tenant-route"),
            u64::MAX,
            0,
        )?;
        assert_eq!(
            claim,
            ReplayClaim::Claimed,
            "the failed route consumes no slot"
        );
        Ok(())
    }

    #[tokio::test]
    async fn embeddings_are_501_when_disabled_and_checked_for_shape_when_enabled() -> TestResult {
        let (state, issuer, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let grant_text = grant_envelope(&state, &issuer, "tenant-emb")?;
        let body = serde_json::to_vec(&json!({ "model": "test-model", "input": "hi" }))?;
        let (status, value) = post_to(
            &state,
            "/v1/embeddings",
            "application/json",
            &grant_text,
            body,
        )
        .await?;
        assert_eq!(status, axum::http::StatusCode::NOT_IMPLEMENTED);
        assert_eq!(error_type(&value), Some("endpoint_disabled"));

        let (enabled, issuer, _w) =
            offline_state(BackendKind::Vllm, |c| c.embeddings_enabled = true)?;
        let grant_text = grant_envelope(&enabled, &issuer, "tenant-emb")?;
        let streaming = serde_json::to_vec(&json!({
            "model": "test-model", "input": "hi", "stream": true
        }))?;
        let (status, value) = post_to(
            &enabled,
            "/v1/embeddings",
            "application/json",
            &grant_text,
            streaming,
        )
        .await?;
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(error_type(&value), Some("invalid_request"));
        Ok(())
    }

    #[tokio::test]
    async fn streamed_completion_batch_is_refused_before_any_charge() -> TestResult {
        let (state, issuer, _w) = offline_state(BackendKind::Vllm, |_| {})?;
        let grant_text = grant_envelope(&state, &issuer, "tenant-batch")?;
        let body = serde_json::to_vec(&json!({
            "model": "test-model", "prompt": ["a", "b"], "stream": true
        }))?;
        let (status, value) = post_to(
            &state,
            "/v1/completions",
            "application/json",
            &grant_text,
            body,
        )
        .await?;
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(error_type(&value), Some("invalid_request"));
        assert_eq!(state.ledger.spent(&ledger_key("grt_tenant-batch")), None);
        Ok(())
    }

    #[tokio::test]
    async fn oips_and_oags_exporter_hooks_enforce_durable_log_ordering() -> TestResult {
        use ballast_core::schema::OipsLocalitySignalV1;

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
            crate::receipt::settle_blocking(settle_ok, None, ReceiptOutcome::Succeeded, None, None)
                .await
                .map_err(|_| "expected settlement to succeed")?;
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
        let fail_res = crate::receipt::settle_blocking(
            settle_fail,
            None,
            ReceiptOutcome::Succeeded,
            None,
            None,
        )
        .await;
        assert!(fail_res.is_err());
        assert!(oags_rx.try_recv().is_err());

        Ok(())
    }

    #[tokio::test]
    async fn metrics_endpoint_requires_operator_token_and_stays_content_free() -> TestResult {
        use axum::http::{header, StatusCode};
        use ballast_core::secrets::SecretBytes;

        // 1. Disabled by default: returns 501 immediately without auth work.
        let (state_disabled, issuer, _dir1) = offline_state(BackendKind::Vllm, |_| {})?;
        let app_disabled = build_router(Arc::clone(&state_disabled));

        let disabled_resp = app_disabled
            .oneshot(Request::builder().uri("/metrics").body(Body::empty())?)
            .await?;
        assert_eq!(disabled_resp.status(), StatusCode::NOT_IMPLEMENTED);

        // 2. Enabled with dedicated operator bearer token: tenant OAGS grant is rejected (401).
        let operator_token = "0123456789abcdef0123456789abcdef01234567";
        let (state_enabled, issuer2, _dir2) = offline_state(BackendKind::Vllm, |cfg| {
            cfg.metrics_bearer_token = Some(SecretBytes::new(operator_token.as_bytes().to_vec()));
        })?;
        let app_enabled = build_router(Arc::clone(&state_enabled));

        let grant2 = grant_envelope(&state_enabled, &issuer2, "tenant-secret-2")?;
        let tenant_attempt = app_enabled
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .header(super::GRANT_HEADER, &grant2)
                    .body(Body::empty())?,
            )
            .await?;
        assert_eq!(tenant_attempt.status(), StatusCode::UNAUTHORIZED);

        // Trigger one rejected grant on /v1/models to verify counter increments.
        let _ = app_enabled
            .clone()
            .oneshot(Request::builder().uri("/v1/models").body(Body::empty())?)
            .await?;

        let resp = app_enabled
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .header(header::AUTHORIZATION, format!("Bearer {operator_token}"))
                    .body(Body::empty())?,
            )
            .await?;
        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default();
        assert_eq!(ct, super::PROMETHEUS_CONTENT_TYPE);
        let body = resp.into_body().collect().await?.to_bytes();
        let text = String::from_utf8(body.to_vec())?;
        assert!(text.contains("ballast_info{assurance_tier=\"sovereign-local\""));
        assert!(text.contains("ballast_grants_rejected_total 1"));
        assert!(!text.contains("tenant-secret"));
        let _ = issuer;
        Ok(())
    }

    async fn spawn_mock_responses_backend(
        recorded: Arc<std::sync::Mutex<Vec<Value>>>,
        reply_body: Value,
    ) -> Result<std::net::SocketAddr, Box<dyn Error>> {
        use hyper::body::Incoming;
        use hyper::server::conn::http1 as server_http1;
        use hyper::service::service_fn;
        use hyper_util::rt::TokioIo;
        use std::convert::Infallible;
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        tokio::spawn(async move {
            while let Ok((tcp, _)) = listener.accept().await {
                let recorded = Arc::clone(&recorded);
                let reply_body = reply_body.clone();
                tokio::spawn(async move {
                    let service = service_fn(move |req: hyper::Request<Incoming>| {
                        let recorded = Arc::clone(&recorded);
                        let reply_body = reply_body.clone();
                        async move {
                            let path = req.uri().path().to_string();
                            let bytes = req
                                .into_body()
                                .collect()
                                .await
                                .map(http_body_util::Collected::to_bytes)
                                .unwrap_or_default();
                            if path == "/v1/responses" {
                                if let Ok(parsed) = serde_json::from_slice::<Value>(&bytes) {
                                    if let Ok(mut log) = recorded.lock() {
                                        log.push(parsed);
                                    }
                                }
                                let out = serde_json::to_vec(&reply_body).unwrap_or_default();
                                return Ok::<_, Infallible>(
                                    hyper::Response::builder()
                                        .status(200)
                                        .header("content-type", "application/json")
                                        .body(http_body_util::Full::new(bytes::Bytes::from(out)))
                                        .unwrap_or_else(|_| {
                                            hyper::Response::new(http_body_util::Full::new(
                                                bytes::Bytes::new(),
                                            ))
                                        }),
                                );
                            }
                            Ok::<_, Infallible>(
                                hyper::Response::builder()
                                    .status(404)
                                    .body(http_body_util::Full::new(bytes::Bytes::new()))
                                    .unwrap_or_else(|_| {
                                        hyper::Response::new(http_body_util::Full::new(
                                            bytes::Bytes::new(),
                                        ))
                                    }),
                            )
                        }
                    });
                    let _ = server_http1::Builder::new()
                        .serve_connection(TokioIo::new(tcp), service)
                        .await;
                });
            }
        });
        Ok(addr)
    }

    fn state_with_loopback_upstream(
        addr: std::net::SocketAddr,
        tweak: impl FnOnce(&mut crate::ProxyConfig),
    ) -> Result<(Arc<ProxyState>, Ed25519Keypair, tempfile::TempDir), Box<dyn Error>> {
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../ballast-crypto/tests/fixtures");
        let cert = std::fs::read(fixtures.join("test-leaf-cert.pem"))?;
        let key = std::fs::read(fixtures.join("test-leaf-key.pem"))?;
        let weights = tempfile::tempdir()?;
        std::fs::write(weights.path().join("w.bin"), b"weights")?;
        let issuer = Ed25519Keypair::generate()?;
        let mut trusted = std::collections::HashMap::new();
        trusted.insert("issuer-1".to_string(), issuer.verifying_key_bytes());
        let endpoint = ballast_core::endpoint::BackendEndpoint::LoopbackTcp(addr);
        let mut config = crate::ProxyConfig::sovereign_local(
            BackendKind::Vllm,
            endpoint,
            "test-model".to_string(),
            trusted,
            weights.path().to_path_buf(),
            cert,
            ballast_core::secrets::SecretBytes::new(key),
        );
        config.allow_loopback_upstream = true;
        tweak(&mut config);
        Ok((Arc::new(ProxyState::new(config)?), issuer, weights))
    }

    fn sample_responses_upstream_reply() -> Value {
        json!({
            "id": "resp_e2e_1",
            "object": "response",
            "created_at": 1_765_200_000u64,
            "status": "completed",
            "error": null,
            "model": "test-model",
            "system_fingerprint": "drop-me",
            "output": [
                {
                    "id": "msg_1",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": "hello from responses",
                        "annotations": [{"drop": true}]
                    }]
                },
                {
                    "id": "fc_1",
                    "type": "function_call",
                    "status": "completed",
                    "call_id": "call_1",
                    "name": "lookup_weather",
                    "arguments": "{\"city\":\"NYC\"}",
                    "secret": "drop-me"
                }
            ],
            "usage": {
                "input_tokens": 20,
                "output_tokens": 10,
                "total_tokens": 30,
                "output_tokens_details": {"reasoning_tokens": 4}
            }
        })
    }

    fn sample_responses_request() -> Value {
        json!({
            "model": "test-model",
            "input": "check weather",
            "instructions": "be concise",
            "max_output_tokens": 64,
            "tools": [{
                "type": "function",
                "name": "lookup_weather",
                "description": "Get weather",
                "parameters": { "type": "object", "properties": { "city": { "type": "string" } } },
                "strict": true
            }],
            "tool_choice": "auto"
        })
    }

    fn seal_v2_envelope(
        proxy_pub: &[u8; 32],
        path: &str,
        req_id: &str,
        grant_id: &str,
        expires: u64,
        response_pub: &[u8; 32],
        plaintext: &[u8],
    ) -> Result<(Vec<u8>, [u8; 32]), Box<dyn Error>> {
        let aad = build_hpke_request_aad_v2(
            path,
            req_id,
            grant_id,
            AssuranceTier::SovereignLocal,
            expires,
            response_pub,
        )?;
        let (enc, ciphertext) = seal_once(proxy_pub, HPKE_INFO_V1, &aad, plaintext)?;
        let req_enc = <[u8; 32]>::try_from(enc.as_slice())?;
        let envelope = HpkeRequestEnvelopeV1 {
            schema_version: HPKE_SCHEMA_VERSION.to_string(),
            request_id: req_id.to_string(),
            expires_at_unix: expires,
            enc_base64: STANDARD.encode(&enc),
            ciphertext_base64: STANDARD.encode(ciphertext),
            response_enc_pubkey_base64: STANDARD.encode(response_pub),
        };
        Ok((serde_json::to_vec(&envelope)?, req_enc))
    }

    #[tokio::test]
    async fn responses_route_fail_closed_rejections() -> TestResult {
        let recorded = Arc::new(std::sync::Mutex::new(Vec::new()));
        let addr =
            spawn_mock_responses_backend(Arc::clone(&recorded), sample_responses_upstream_reply())
                .await?;
        let (state, issuer, _weights) = state_with_loopback_upstream(addr, |_| {})?;
        let grant_plain = grant_envelope(&state, &issuer, "tenant-resp-reject")?;

        for bad in [
            json!({ "model": "test-model", "input": "hi", "store": true }),
            json!({ "model": "test-model", "input": "hi", "previous_response_id": "resp_0" }),
        ] {
            let (status, val) = post_to(
                &state,
                "/v1/responses",
                "application/json",
                &grant_plain,
                serde_json::to_vec(&bad)?,
            )
            .await?;
            assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
            assert_eq!(error_type(&val), Some("invalid_request"));
        }
        assert_eq!(
            state.ledger.spent(&ledger_key("grt_tenant-resp-reject")),
            None
        );

        let no_tools_req = json!({ "model": "test-model", "input": "do not call tools" });
        let (bad_gw_status, bad_gw_val) = post_to(
            &state,
            "/v1/responses",
            "application/json",
            &grant_plain,
            serde_json::to_vec(&no_tools_req)?,
        )
        .await?;
        assert_eq!(bad_gw_status, axum::http::StatusCode::BAD_GATEWAY);
        assert_eq!(error_type(&bad_gw_val), Some("upstream_error"));
        Ok(())
    }

    async fn fetch_metrics_text(app: axum::Router, token: &str) -> Result<String, Box<dyn Error>> {
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .header(axum::http::header::AUTHORIZATION, format!("Bearer {token}"))
                    .body(Body::empty())?,
            )
            .await?;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        Ok(String::from_utf8(
            resp.into_body().collect().await?.to_bytes().to_vec(),
        )?)
    }

    #[tokio::test]
    async fn responses_route_plaintext_receipt_and_metrics() -> TestResult {
        use ballast_core::schema::InferenceReceiptV1;
        use ballast_crypto::receipt::verify_receipt;
        use base64::engine::general_purpose::URL_SAFE_NO_PAD;

        let recorded = Arc::new(std::sync::Mutex::new(Vec::new()));
        let addr =
            spawn_mock_responses_backend(Arc::clone(&recorded), sample_responses_upstream_reply())
                .await?;
        let log_dir = tempfile::tempdir()?;
        let log_path = log_dir.path().to_path_buf();
        let operator_token = "0123456789abcdef0123456789abcdef01234567";
        let (state, issuer, _weights) = state_with_loopback_upstream(addr, |cfg| {
            cfg.receipt_log_dir = Some(log_path);
            cfg.metrics_bearer_token = Some(ballast_core::secrets::SecretBytes::new(
                operator_token.as_bytes().to_vec(),
            ));
        })?;
        let app = build_router(Arc::clone(&state));
        let grant_plain = grant_envelope(&state, &issuer, "tenant-resp-plain")?;

        let plain_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .header("x-oags-grant", &grant_plain)
                    .body(Body::from(serde_json::to_vec(&sample_responses_request())?))?,
            )
            .await?;
        assert_eq!(plain_resp.status(), axum::http::StatusCode::OK);
        let receipt_hdr = plain_resp
            .headers()
            .get(super::RECEIPT_HEADER)
            .ok_or("missing receipt header")?
            .to_str()?
            .to_string();
        let plain_bytes = plain_resp.into_body().collect().await?.to_bytes();
        let plain_text = String::from_utf8_lossy(&plain_bytes);
        assert!(plain_text.contains("\"hello from responses\""));
        assert!(plain_text.contains("\"lookup_weather\""));
        assert!(!plain_text.contains("system_fingerprint"));
        assert!(!plain_text.contains("annotations"));
        assert!(!plain_text.contains("reasoning_tokens"));

        let receipt: InferenceReceiptV1 =
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(&receipt_hdr)?)?;
        verify_receipt(&state.receipt_verifying_key(), &receipt)?;
        assert_eq!(receipt.outcome, ReceiptOutcome::Succeeded);
        assert_eq!(receipt.prompt_tokens, Some(20));
        assert_eq!(receipt.completion_tokens, Some(10));
        assert_eq!(
            state.ledger.spent(&ledger_key("grt_tenant-resp-plain")),
            Some(30)
        );
        {
            let log = recorded.lock().map_err(|_| "lock poisoned")?;
            let forwarded = log.first().ok_or("no upstream request")?;
            assert_eq!(forwarded["store"], json!(false));
            assert_eq!(forwarded["max_output_tokens"], json!(64));
            assert!(forwarded["cache_salt"].as_str().is_some());
        }

        let log_file = std::fs::read_dir(log_dir.path())?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|ext| ext == "jsonl"))
            .ok_or("missing receipt log file")?;
        assert_eq!(std::fs::read_to_string(log_file)?.lines().count(), 2);

        let metrics_text = fetch_metrics_text(app, operator_token).await?;
        assert!(metrics_text
            .contains("ballast_requests_total{route=\"responses\",mode=\"plaintext\"} 1"));
        Ok(())
    }

    #[tokio::test]
    async fn readyz_pauses_at_xwing_capacity() -> TestResult {
        let (mut state, _, _dir) = offline_state(BackendKind::Vllm, |_| {})?;
        Arc::get_mut(&mut state)
            .ok_or("shared state")?
            .pq_replay_cap = 1;
        *state.last_healthy.lock().map_err(|_| "health")? = Some(std::time::Instant::now());
        let ready = || super::readyz(axum::extract::State(state.clone()));
        assert_eq!(ready().await.status(), 200);
        state.pq_replay.lock().map_err(|_| "cache")?.insert([1; 32]);
        let response = ready().await;
        assert_eq!(response.status(), 503);
        let body: Value =
            serde_json::from_slice(&response.into_body().collect().await?.to_bytes())?;
        assert_eq!(body["reason"], "admission_paused");
        Ok(())
    }

    #[tokio::test]
    async fn probes_and_snapshot_fail_closed() -> TestResult {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("snapshot");
        let (state, issuer, _weights) = offline_state(BackendKind::Vllm, |c| {
            c.restriction_snapshot_file = Some(path.clone());
        })?;
        let probe = crate::server::ProbeState::default();
        let app = super::probe_router(probe.clone());
        let get = |url: &'static str| {
            app.clone()
                .oneshot(Request::get(url).body(Body::empty()).unwrap_or_default())
        };
        let init = get("/readyz").await?;
        assert_eq!(init.status(), 503);
        assert_eq!(init.headers()["cache-control"], "no-store");
        assert_eq!(
            serde_json::from_slice::<Value>(&init.into_body().collect().await?.to_bytes())?
                ["reason"],
            "initializing"
        );
        probe.set(Arc::downgrade(&state)).map_err(|_| "probe")?;
        *state.last_healthy.lock().map_err(|_| "health")? = Some(std::time::Instant::now());
        let grant = grant_envelope(&state, &issuer, "paused")?;
        assert_eq!(get("/readyz").await?.status(), 503);
        assert_eq!(
            post(&state, "application/json", &grant, Vec::new())
                .await?
                .0,
            503
        );
        let expires = now()?.saturating_add(30);
        let snapshot = serde_json::to_vec(
            &json!({"generation":4,"valid_until_unix":expires,"admission_paused":false,"revoked_grant_jti_hashes":[ballast_crypto::sha256_hex(b"grt_paused")],"unpinned_adapter_manifest_hashes":[]}),
        )?;
        std::fs::write(&path, &snapshot)?;
        assert_eq!(get("/readyz").await?.status(), 503);
        state.refresh_restrictions();
        assert_eq!(get("/readyz").await?.status(), 200);
        assert_eq!(get("/v1/chat/completions").await?.status(), 404);
        assert_eq!(
            app.clone()
                .oneshot(Request::head("/healthz").body(Body::empty())?)
                .await?
                .status(),
            405
        );
        let status: Value = serde_json::from_slice(
            &get("/restriction-status")
                .await?
                .into_body()
                .collect()
                .await?
                .to_bytes(),
        )?;
        assert_eq!(
            status,
            json!({"generation":4,"snapshot_sha256":ballast_crypto::sha256_hex(&snapshot),"admission_paused":false})
        );
        let body = serde_json::to_vec(&sample_responses_request())?;
        assert_eq!(
            post_to(&state, "/v1/responses", "application/json", &grant, body)
                .await?
                .0,
            403
        );
        std::fs::write(&path, b"{}")?;
        assert_eq!(get("/readyz").await?.status(), 200);
        state.refresh_restrictions();
        assert_eq!(get("/readyz").await?.status(), 503);
        std::fs::write(&path, &snapshot)?;
        state.refresh_restrictions();
        assert_eq!(get("/readyz").await?.status(), 200);
        assert_eq!(state.clock.effective_now(expires), expires);
        assert_eq!(get("/readyz").await?.status(), 503);
        state
            .draining
            .store(true, std::sync::atomic::Ordering::Release);
        assert_eq!(get("/healthz").await?.status(), 200);
        let response = build_router(state)
            .oneshot(Request::post("/v1/responses").body(Body::empty())?)
            .await?;
        assert_eq!(response.status(), 503);
        assert_eq!(response.headers()["connection"], "close");
        Ok(())
    }

    #[tokio::test]
    async fn level_five_requires_bound_key_and_hybrid_receipts() -> TestResult {
        use ballast_core::schema::{build_pq_request_aad, pq_response_aad, HpkeRequestEnvelopeV2};
        use ballast_crypto::{
            hpke_pq::setup_mlkem1024_sender, receipt::verify_attestation, tls::PqTlsPolicy,
        };

        let recorded = Arc::new(std::sync::Mutex::new(Vec::new()));
        let addr =
            spawn_mock_responses_backend(recorded.clone(), sample_responses_upstream_reply())
                .await?;
        let (state, issuer, _dir) =
            state_with_loopback_upstream(addr, |cfg| cfg.tls_policy = PqTlsPolicy::RequirePqL5)?;
        let grant = grant_envelope(&state, &issuer, "pq")?;
        let bundle = state.attestation.build_bundle(state.audience(), now()?)?;
        verify_attestation(&state.receipt_verifying_key(), &bundle)?;
        assert!(bundle.mldsa87_signature_base64.is_some());
        assert!(
            bundle.hpke_public_key_base64.is_none() && bundle.pq_hpke_public_key_base64.is_none()
        );
        let pk = STANDARD.decode(bundle.mlkem1024_public_key_base64.ok_or("missing KEM")?)?;
        let (enc, sender) = setup_mlkem1024_sender(&pk)?;
        let hash = ballast_crypto::sha256(&enc);
        let exp = now()?.saturating_add(60);
        let path = "/v1/responses";
        let tier = state.assurance_tier;
        let aad = build_pq_request_aad(0x42, path, "id", "grt_pq", tier, exp, &hash)?;
        let (ct, response) =
            sender.seal(&aad, &serde_json::to_vec(&sample_responses_request())?)?;
        let mut env = HpkeRequestEnvelopeV2 {
            schema_version: "ballast.hpke.v2".into(),
            kem_id: 0x647a,
            request_id: "id".into(),
            exp_unix: exp,
            enc_base64: STANDARD.encode(enc),
            ciphertext_base64: STANDARD.encode(ct),
        };
        for (media, body) in [
            ("application/json", b"{}".to_vec()),
            (HPKE_MEDIA_TYPE, b"{}".to_vec()),
            (HPKE_MEDIA_TYPE, serde_json::to_vec(&env)?),
        ] {
            let (status, error) = post_to(&state, path, media, &grant, body).await?;
            assert_eq!(status, 400);
            assert!(error.to_string().contains("pq_policy_violation"));
        }
        env.kem_id = 0x42;
        let (status, body) = post_to(
            &state,
            path,
            HPKE_MEDIA_TYPE,
            &grant,
            serde_json::to_vec(&env)?,
        )
        .await?;
        assert_eq!(status, 200);
        let reply: HpkeRequestEnvelopeV2 = serde_json::from_value(body)?;
        reply.validate()?;
        assert_eq!(reply.kem_id, 0x42);
        let plain = response.open_response(
            &pq_response_aad("id", "grt_pq", tier, &hash, false)?,
            &STANDARD.decode(reply.ciphertext_base64)?,
        )?;
        assert!(!plain.is_empty());
        Ok(())
    }
    #[tokio::test]
    async fn xwing_in_memory() -> TestResult {
        use ballast_core::schema::{
            build_hpke_request_aad_v3, pq_response_aad, HpkeRequestEnvelopeV2, HpkeStreamChunkV1,
        };
        use ballast_crypto::hpke_pq::{setup_pq_sender, HpkePolicy, PqRecipientPublicKey};
        let (state, issuer, _dir) = offline_state(BackendKind::Vllm, |cfg| {
            cfg.hpke_policy = Some(HpkePolicy::RequirePq);
        })?;
        let grant = grant_envelope(&state, &issuer, "pq")?;
        let bundle = state.attestation.build_bundle(state.audience(), now()?)?;
        assert!(bundle.hpke_public_key_base64.is_none());
        let pk = PqRecipientPublicKey::from_bytes(
            &STANDARD.decode(bundle.pq_hpke_public_key_base64.ok_or("missing key")?)?,
        )?;

        for stream in [false, true] {
            let (enc, sender) = setup_pq_sender(&pk)?;
            let hash = ballast_crypto::sha256(&enc);
            let exp = now()?.saturating_add(60);
            let route = super::Route::Chat;
            let tier = state.assurance_tier;
            let aad = build_hpke_request_aad_v3(route.path(), "id", "grt_pq", tier, exp, &hash)?;
            let body = json!({"model":"test-model","messages":[{"role":"user","content":"test"}],"max_tokens":8,"stream":stream});
            let (ct, response) = sender.seal(&aad, &serde_json::to_vec(&body)?)?;
            let mut env = HpkeRequestEnvelopeV2 {
                schema_version: "ballast.hpke.v2".into(),
                kem_id: 0x647a,
                request_id: "id".into(),
                exp_unix: exp,
                enc_base64: STANDARD.encode(enc),
                ciphertext_base64: STANDARD.encode(ct),
            };
            let open = |e| super::open_pq(&state, route, "grt_pq", e);
            env.request_id = "other".into();
            assert_eq!(
                open(env.clone()).err(),
                Some(super::StatusCode::BAD_REQUEST)
            );
            env.request_id = "id".into();
            let (_, delivery) = open(env.clone()).map_err(|_| "open")?;
            env.request_id = "other".into();
            assert_eq!(
                post(&state, HPKE_MEDIA_TYPE, &grant, serde_json::to_vec(&env)?)
                    .await?
                    .0,
                409
            );
            let aad = pq_response_aad("id", "grt_pq", tier, &hash, stream)?;
            match delivery {
                super::Delivery::Hpke(reply) => {
                    let sealed = reply.seal(b"reply")?;
                    let wire: HpkeRequestEnvelopeV2 =
                        serde_json::from_slice(&sealed.envelope_json)?;
                    wire.validate()?;
                    assert_eq!(
                        *response.open_response(&aad, &STANDARD.decode(wire.ciphertext_base64)?)?,
                        b"reply"
                    );
                }
                super::Delivery::HpkeStream(reply) => {
                    let mut sealer = super::HpkeStreamSealer::new(reply)?;
                    let event = sealer.seal(b"final", true)?;
                    let line = std::str::from_utf8(&event)?
                        .lines()
                        .nth(1)
                        .and_then(|s| s.strip_prefix("data: "))
                        .ok_or("event")?;
                    let chunk: HpkeStreamChunkV1 = serde_json::from_str(line)?;
                    let mut opener = response.into_stream_opener();
                    assert_eq!(
                        *opener.open_chunk(
                            &aad,
                            &STANDARD.decode(chunk.ciphertext_base64)?,
                            chunk.fin
                        )?,
                        b"final"
                    );
                    assert!(opener.is_completed());
                    sealer.finish()?;
                }
                super::Delivery::Plaintext(_) => return Err("downgrade".into()),
            }
        }
        assert_eq!(
            post(&state, "application/json", &grant, b"{}".to_vec())
                .await?
                .0,
            426
        );
        assert_eq!(
            post(
                &state,
                HPKE_MEDIA_TYPE,
                &grant,
                br#"{"schema_version":"ballast.hpke.v1"}"#.to_vec()
            )
            .await?
            .0,
            426
        );
        Ok(())
    }

    #[tokio::test]
    async fn xwing_wire_roundtrip_and_replay() -> TestResult {
        use ballast_core::schema::{
            build_hpke_request_aad_v3, pq_response_aad, HpkeRequestEnvelopeV2,
        };
        use ballast_crypto::hpke_pq::{setup_pq_sender, HpkePolicy, PqRecipientPublicKey};
        let recorded = Arc::new(std::sync::Mutex::new(Vec::new()));
        let addr =
            spawn_mock_responses_backend(recorded.clone(), sample_responses_upstream_reply())
                .await?;
        let (state, issuer, _dir) = state_with_loopback_upstream(addr, |cfg| {
            cfg.hpke_policy = Some(HpkePolicy::RequirePq);
        })?;
        let grant = grant_envelope(&state, &issuer, "pq")?;
        let bundle = state.attestation.build_bundle(state.audience(), now()?)?;
        assert!(bundle.hpke_public_key_base64.is_none());
        let encoded = bundle
            .pq_hpke_public_key_base64
            .ok_or("missing X-Wing key")?;
        assert_eq!(encoded.len(), 1624);
        let pk = PqRecipientPublicKey::from_bytes(&STANDARD.decode(encoded)?)?;
        let (enc, sender) = setup_pq_sender(&pk)?;
        let hash = ballast_crypto::sha256(&enc);
        let exp = now()?.saturating_add(60);
        let path = "/v1/responses";
        let tier = state.assurance_tier;
        let aad = build_hpke_request_aad_v3(path, "id", "grt_pq", tier, exp, &hash)?;
        let (ct, response) =
            sender.seal(&aad, &serde_json::to_vec(&sample_responses_request())?)?;
        let env = HpkeRequestEnvelopeV2 {
            schema_version: "ballast.hpke.v2".into(),
            kem_id: 0x647a,
            request_id: "id".into(),
            exp_unix: exp,
            enc_base64: STANDARD.encode(enc),
            ciphertext_base64: STANDARD.encode(ct),
        };
        let raw = serde_json::to_vec(&env)?;
        let mut tampered = env.clone();
        tampered.request_id = "other".into();
        assert_eq!(
            post_to(
                &state,
                path,
                HPKE_MEDIA_TYPE,
                &grant,
                serde_json::to_vec(&tampered)?
            )
            .await?
            .0,
            400
        );
        let (status, body) = post_to(&state, path, HPKE_MEDIA_TYPE, &grant, raw.clone()).await?;
        assert_eq!(status, 200);
        let reply: HpkeRequestEnvelopeV2 = serde_json::from_value(body)?;
        reply.validate()?;
        assert_eq!(env.enc_base64, reply.enc_base64);
        let aad = pq_response_aad("id", "grt_pq", tier, &hash, false)?;
        let plain = response.open_response(&aad, &STANDARD.decode(reply.ciphertext_base64)?)?;
        assert!(!plain.is_empty());
        assert_eq!(
            post_to(&state, path, HPKE_MEDIA_TYPE, &grant, raw).await?.0,
            409
        );
        assert_eq!(
            post(&state, "application/json", &grant, b"{}".to_vec())
                .await?
                .0,
            426
        );
        assert_eq!(
            post(
                &state,
                HPKE_MEDIA_TYPE,
                &grant,
                br#"{"schema_version":"ballast.hpke.v1"}"#.to_vec()
            )
            .await?
            .0,
            426
        );
        assert_eq!(recorded.lock().map_err(|_| "recording")?.len(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn responses_route_hpke_round_trip_and_receipt() -> TestResult {
        use ballast_core::schema::{
            build_hpke_response_aad, parse_json_no_duplicate_keys, HpkeResponseEnvelopeV1,
            InferenceReceiptV1,
        };
        use ballast_crypto::hpke::{open_once, RecipientKeypair};
        use ballast_crypto::receipt::verify_receipt;
        use base64::engine::general_purpose::URL_SAFE_NO_PAD;

        let recorded = Arc::new(std::sync::Mutex::new(Vec::new()));
        let addr =
            spawn_mock_responses_backend(Arc::clone(&recorded), sample_responses_upstream_reply())
                .await?;
        let operator_token = "0123456789abcdef0123456789abcdef01234567";
        let (state, issuer, _weights) = state_with_loopback_upstream(addr, |cfg| {
            cfg.hpke_mode = HpkeMode::Required;
            cfg.metrics_bearer_token = Some(ballast_core::secrets::SecretBytes::new(
                operator_token.as_bytes().to_vec(),
            ));
        })?;
        let app = build_router(Arc::clone(&state));
        let grant_hpke = grant_envelope(&state, &issuer, "tenant-resp-hpke")?;
        let proxy_pub = state.hpke_public_key().ok_or("no HPKE key")?;
        let client = RecipientKeypair::generate()?;
        let response_pub = client.public_key().public_key_bytes();
        let expires = now()?.saturating_add(60);
        let req_id = "req.resp-hpke-1";
        let req_bytes = serde_json::to_vec(&sample_responses_request())?;
        let (env_bytes, req_enc) = seal_v2_envelope(
            &proxy_pub,
            "/v1/responses",
            req_id,
            "grt_tenant-resp-hpke",
            expires,
            &response_pub,
            &req_bytes,
        )?;
        let hpke_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", HPKE_MEDIA_TYPE)
                    .header("x-oags-grant", &grant_hpke)
                    .body(Body::from(env_bytes))?,
            )
            .await?;
        assert_eq!(hpke_resp.status(), axum::http::StatusCode::OK);
        let hpke_receipt_hdr = hpke_resp
            .headers()
            .get(super::RECEIPT_HEADER)
            .ok_or("missing hpke receipt header")?
            .to_str()?
            .to_string();
        let hpke_body = hpke_resp.into_body().collect().await?.to_bytes();
        let resp_env: HpkeResponseEnvelopeV1 = parse_json_no_duplicate_keys(&hpke_body)?;
        let resp_aad = build_hpke_response_aad(
            req_id,
            "grt_tenant-resp-hpke",
            AssuranceTier::SovereignLocal,
            &req_enc,
        )?;
        let opened = open_once(
            client.secret(),
            &STANDARD.decode(&resp_env.enc_base64)?,
            HPKE_INFO_V1,
            &resp_aad,
            &STANDARD.decode(&resp_env.ciphertext_base64)?,
        )?;
        let opened_json: Value = serde_json::from_slice(&opened)?;
        assert_eq!(opened_json["object"], "response");
        assert_eq!(
            opened_json["output"][0]["content"][0]["text"],
            "hello from responses"
        );
        let hpke_receipt: InferenceReceiptV1 =
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(&hpke_receipt_hdr)?)?;
        verify_receipt(&state.receipt_verifying_key(), &hpke_receipt)?;
        assert!(hpke_receipt.response_envelope_sha256.is_some());

        let metrics_text = fetch_metrics_text(app, operator_token).await?;
        assert!(
            metrics_text.contains("ballast_requests_total{route=\"responses\",mode=\"hpke\"} 1")
        );
        Ok(())
    }

    #[tokio::test]
    async fn responses_route_hpke_rejects_cross_route_aad() -> TestResult {
        let (state, issuer, _weights) =
            offline_state(BackendKind::Vllm, |cfg| cfg.hpke_mode = HpkeMode::Required)?;
        let grant_hpke = grant_envelope(&state, &issuer, "tenant-resp-aad")?;
        let proxy_pub = state.hpke_public_key().ok_or("no HPKE key")?;
        let response_pub = generate_recipient_key()?.1;
        let expires = now()?.saturating_add(60);
        let req_bytes = serde_json::to_vec(&sample_responses_request())?;
        let (wrong_env, _) = seal_v2_envelope(
            &proxy_pub,
            "/v1/completions",
            "req.resp-wrong-route",
            "grt_tenant-resp-aad",
            expires,
            &response_pub,
            &req_bytes,
        )?;
        let (wrong_status, wrong_val) = post_to(
            &state,
            "/v1/responses",
            HPKE_MEDIA_TYPE,
            &grant_hpke,
            wrong_env,
        )
        .await?;
        assert_eq!(wrong_status, axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(error_type(&wrong_val), Some("decrypt_failed"));
        Ok(())
    }

    async fn get_models_status(
        app: &axum::Router,
        grant: &str,
    ) -> Result<axum::http::StatusCode, Box<dyn Error>> {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header(super::GRANT_HEADER, grant)
                    .body(Body::empty())?,
            )
            .await?;
        Ok(resp.status())
    }

    #[tokio::test]
    async fn fail_closed_reload_error_pauses_admissions_and_recovers_on_valid_reload() -> TestResult
    {
        use axum::http::StatusCode;
        use ballast_core::secrets::SecretBytes;
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir()?;
        let keys_path = dir.path().join("keys.json");
        let rev_path = dir.path().join("revoked.json");
        let issuer = Ed25519Keypair::generate()?;
        let write_0600 = |p: &std::path::Path, bytes: &[u8]| -> Result<(), Box<dyn Error>> {
            std::fs::write(p, bytes)?;
            std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o600))?;
            Ok(())
        };
        write_0600(
            &keys_path,
            &serde_json::to_vec(&json!({
                "schema_version": crate::reload::ISSUER_KEYRING_SCHEMA_VERSION,
                "issuers": [{
                    "issuer_id": "issuer-1",
                    "verifying_keys_base64": [issuer.verifying_key_base64()]
                }]
            }))?,
        )?;
        write_0600(
            &rev_path,
            &serde_json::to_vec(&json!({
                "schema_version": crate::reload::REVOCATIONS_SCHEMA_VERSION,
                "revoked": []
            }))?,
        )?;

        let operator_token = "0123456789abcdef0123456789abcdef01234567";
        let (state, _ignored_issuer, _weights) = offline_state(BackendKind::Vllm, |cfg| {
            cfg.trusted_issuers.clear();
            cfg.oags_issuer_keys_file = Some(keys_path.clone());
            cfg.revoked_grants_file = Some(rev_path.clone());
            cfg.fail_closed_on_reload_error = true;
            cfg.metrics_bearer_token = Some(SecretBytes::new(operator_token.as_bytes().to_vec()));
        })?;
        let grant_ok = grant_envelope(&state, &issuer, "tenant-a")?;
        let grant_revoked = grant_envelope(&state, &issuer, "tenant-revoked")?;
        let app = build_router(Arc::clone(&state));
        assert_eq!(get_models_status(&app, &grant_ok).await?, StatusCode::OK);

        // Corrupt revocations file -> reload fails -> fail-closed admission pause (503).
        write_0600(&rev_path, b"{not valid json")?;
        assert!(state.reload_policy_and_tls().is_err());
        assert_eq!(state.policy_generation(), 1);
        assert!(state.is_admission_paused());
        assert_eq!(
            get_models_status(&app, &grant_ok).await?,
            StatusCode::SERVICE_UNAVAILABLE
        );
        let r_health = app
            .clone()
            .oneshot(Request::builder().uri("/healthz").body(Body::empty())?)
            .await?;
        assert_eq!(r_health.status(), StatusCode::OK);
        let metrics_paused = fetch_metrics_text(app.clone(), operator_token).await?;
        assert!(metrics_paused.contains("ballast_policy_generation 1"));
        assert!(metrics_paused.contains("ballast_admission_paused 1"));
        assert!(metrics_paused.contains("ballast_config_reloads_total{result=\"error\"} 1"));

        // Fix revocations file (revoking grt_tenant-revoked) -> valid reload unpauses!
        write_0600(
            &rev_path,
            &serde_json::to_vec(&json!({
                "schema_version": crate::reload::REVOCATIONS_SCHEMA_VERSION,
                "revoked": [{ "issuer_id": "issuer-1", "grant_id": "grt_tenant-revoked" }]
            }))?,
        )?;
        assert_eq!(state.reload_policy_and_tls()?, 2);
        assert!(!state.is_admission_paused());
        assert_eq!(get_models_status(&app, &grant_ok).await?, StatusCode::OK);
        assert_eq!(
            get_models_status(&app, &grant_revoked).await?,
            StatusCode::UNAUTHORIZED
        );
        let metrics_recovered = fetch_metrics_text(app, operator_token).await?;
        assert!(metrics_recovered.contains("ballast_policy_generation 2"));
        assert!(metrics_recovered.contains("ballast_admission_paused 0"));
        assert!(metrics_recovered.contains("ballast_config_reloads_total{result=\"ok\"} 1"));
        assert!(metrics_recovered.contains("ballast_config_reloads_total{result=\"error\"} 1"));
        Ok(())
    }

    #[tokio::test]
    async fn spki_changing_tls_reload_is_rejected_and_retains_active_state() -> TestResult {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir()?;
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../ballast-crypto/tests/fixtures");
        let cert_path = dir.path().join("leaf.pem");
        let key_path = dir.path().join("leaf.key");
        let keys_path = dir.path().join("keys.json");
        let issuer = Ed25519Keypair::generate()?;

        std::fs::copy(fixtures.join("test-leaf-cert.pem"), &cert_path)?;
        std::fs::copy(fixtures.join("test-leaf-key.pem"), &key_path)?;
        std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600))?;
        std::fs::write(
            &keys_path,
            serde_json::to_vec(&json!({
                "schema_version": crate::reload::ISSUER_KEYRING_SCHEMA_VERSION,
                "issuers": [{
                    "issuer_id": "issuer-1",
                    "verifying_keys_base64": [issuer.verifying_key_base64()]
                }]
            }))?,
        )?;
        std::fs::set_permissions(&keys_path, std::fs::Permissions::from_mode(0o600))?;

        let (state, _ignored, _weights) = offline_state(BackendKind::Vllm, |cfg| {
            cfg.trusted_issuers.clear();
            cfg.oags_issuer_keys_file = Some(keys_path.clone());
            cfg.tls_cert_path = Some(cert_path.clone());
            cfg.tls_key_path = Some(key_path.clone());
        })?;
        let boot_spki = state.tls_spki_sha256().to_owned();

        // Reloading with the same cert+key succeeds (same SPKI).
        assert_eq!(state.reload_policy_and_tls()?, 1);
        assert_eq!(state.tls_spki_sha256(), boot_spki);

        // Replacing cert with CA cert (different SPKI!) fails closed with TlsSpkiMismatch.
        std::fs::copy(fixtures.join("test-ca-cert.pem"), &cert_path)?;
        assert_eq!(
            state.reload_policy_and_tls().err(),
            Some(crate::ReloadError::TlsSpkiMismatch)
        );
        assert_eq!(state.policy_generation(), 1);
        assert_eq!(state.tls_spki_sha256(), boot_spki);
        Ok(())
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn multi_lora_discovery_concurrent_cache_salt_isolation_and_receipts() -> TestResult {
        use axum::http::StatusCode;
        use ballast_core::schema::{AttestationBundleV1, InferenceReceiptV1};
        use ballast_crypto::ledger::{
            verify_receipt_against_boot_bundle, verify_receipt_ledger_segments_with_checkpoint,
            LedgerCheckpoint,
        };
        use ballast_crypto::receipt::verify_receipt;
        use ballast_crypto::weights::verify_weights_path;
        use base64::engine::general_purpose::URL_SAFE_NO_PAD;
        use bytes::Bytes;
        use http_body_util::Full;
        use hyper::server::conn::http1;
        use hyper::service::service_fn;
        use hyper_util::rt::TokioIo;
        use tokio::net::TcpListener;

        let tmp = tempfile::tempdir()?;
        let dir_alpha = tmp.path().join("alpha");
        let dir_beta = tmp.path().join("beta");
        let log_dir = tmp.path().join("logs");
        std::fs::create_dir(&dir_alpha)?;
        std::fs::create_dir(&dir_beta)?;
        std::fs::create_dir(&log_dir)?;
        std::fs::write(dir_alpha.join("adapter.bin"), b"alpha-weights")?;
        std::fs::write(dir_beta.join("adapter.bin"), b"beta-weights")?;
        let sha_alpha = verify_weights_path(&dir_alpha, None)?
            .manifest_sha256()
            .to_string();
        let sha_beta = verify_weights_path(&dir_beta, None)?
            .manifest_sha256()
            .to_string();

        // Echo back a valid chat completion echoing the requested `model`, while recording all upstream JSON bodies.
        let recorded = Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
        let rec_clone = Arc::clone(&recorded);
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let rec = Arc::clone(&rec_clone);
                tokio::spawn(async move {
                    let _ = http1::Builder::new()
                        .serve_connection(
                            TokioIo::new(stream),
                            service_fn(move |req: hyper::Request<hyper::body::Incoming>| {
                                let rec = Arc::clone(&rec);
                                async move {
                                    let bytes = req
                                        .into_body()
                                        .collect()
                                        .await
                                        .map(http_body_util::Collected::to_bytes)
                                        .unwrap_or_default();
                                    let parsed: Value =
                                        serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                                    let model = parsed
                                        .get("model")
                                        .and_then(Value::as_str)
                                        .unwrap_or("unknown")
                                        .to_string();
                                    if let Ok(mut g) = rec.lock() {
                                        g.push(parsed);
                                    }
                                    let reply = json!({
                                        "id": "chatcmpl-lora",
                                        "object": "chat.completion",
                                        "created": 1_765_200_000u64,
                                        "model": model,
                                        "choices": [{
                                            "index": 0,
                                            "message": { "role": "assistant", "content": "ok" },
                                            "finish_reason": "stop"
                                        }],
                                        "usage": { "prompt_tokens": 5, "completion_tokens": 2 }
                                    });
                                    let out = serde_json::to_vec(&reply).unwrap_or_default();
                                    Ok::<_, std::convert::Infallible>(hyper::Response::new(
                                        Full::new(Bytes::from(out)),
                                    ))
                                }
                            }),
                        )
                        .await;
                });
            }
        });

        let log_dir_clone = log_dir.clone();
        let (state, issuer, _base_w) = state_with_loopback_upstream(addr, |cfg| {
            cfg.receipt_log_dir = Some(log_dir_clone);
            cfg.add_lora_adapter("lora-beta".to_string(), dir_beta, sha_beta.clone());
            cfg.add_lora_adapter("lora-alpha".to_string(), dir_alpha, sha_alpha.clone());
        })?;
        let app = build_router(Arc::clone(&state));
        let t = now()?;

        let make_grant = |tenant: &str, models: Vec<&str>| -> Result<String, Box<dyn Error>> {
            let raw = json!({
                "schema_version": "oags.inference-grant.v1",
                "grant_id": format!("grt_{tenant}"),
                "tenant_id": tenant,
                "issuer_id": "issuer-1",
                "audience": state.audience(),
                "allowed_models": models,
                "min_assurance_tier": "sovereign-local",
                "max_prompt_tokens": 4096,
                "max_completion_tokens": 512,
                "max_total_tokens_budget": 100_000,
                "not_before_unix": t.saturating_sub(60),
                "expires_at_unix": t.saturating_add(3600),
            });
            Ok(sign_grant_envelope(&issuer, &serde_json::to_vec(&raw)?)?)
        };

        let grant_a = make_grant("tenant-a", vec!["test-model", "lora-alpha"])?;
        let grant_b = make_grant("tenant-b", vec!["lora-alpha", "lora-beta"])?;

        // 1. Grant-filtered GET /v1/models for tenant-a and tenant-b.
        let list_models_for = |grant: &str| {
            let app = app.clone();
            let grant = grant.to_string();
            async move {
                let resp = app
                    .oneshot(
                        Request::builder()
                            .uri("/v1/models")
                            .header(super::GRANT_HEADER, grant)
                            .body(Body::empty())?,
                    )
                    .await?;
                assert_eq!(resp.status(), StatusCode::OK);
                let body = resp.into_body().collect().await?.to_bytes();
                let val: Value = serde_json::from_slice(&body)?;
                let ids: Vec<String> = val
                    .get("data")
                    .and_then(Value::as_array)
                    .ok_or("data array")?
                    .iter()
                    .filter_map(|e| e.get("id").and_then(Value::as_str).map(ToOwned::to_owned))
                    .collect();
                Ok::<_, Box<dyn Error>>(ids)
            }
        };
        assert_eq!(
            list_models_for(&grant_a).await?,
            vec!["test-model".to_string(), "lora-alpha".to_string()]
        );
        assert_eq!(
            list_models_for(&grant_b).await?,
            vec!["lora-alpha".to_string(), "lora-beta".to_string()]
        );

        // 2. tenant-a is forbidden from lora-beta (not in grant) and unconfigured adapter.
        for forbidden_model in ["lora-beta", "lora-unknown"] {
            let (st, _) = post_to(
                &state,
                "/v1/chat/completions",
                "application/json",
                &grant_a,
                serde_json::to_vec(&json!({
                    "model": forbidden_model,
                    "messages": [{"role": "user", "content": "hi"}]
                }))?,
            )
            .await?;
            assert_eq!(st, StatusCode::FORBIDDEN);
        }

        // 3. Concurrent multi-tenant requests across base + distinct adapters.
        let send_chat = |grant: String, model: String| {
            let app = app.clone();
            async move {
                let resp = app
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/chat/completions")
                            .header("content-type", "application/json")
                            .header(super::GRANT_HEADER, grant)
                            .body(Body::from(serde_json::to_vec(&json!({
                                "model": model,
                                "messages": [{"role": "user", "content": "hello"}],
                                "cache_salt": "attacker-supplied"
                            }))?))?,
                    )
                    .await?;
                assert_eq!(resp.status(), StatusCode::OK);
                let receipt_b64 = resp
                    .headers()
                    .get(super::RECEIPT_HEADER)
                    .ok_or("missing receipt")?
                    .to_str()?
                    .to_string();
                let decoded = URL_SAFE_NO_PAD.decode(receipt_b64)?;
                let receipt: InferenceReceiptV1 = serde_json::from_slice(&decoded)?;
                Ok::<_, Box<dyn Error>>(receipt)
            }
        };

        let (rcp_t1_base, rcp_t1_alpha, rcp_t2_alpha, rcp_t2_beta) = tokio::join!(
            send_chat(grant_a.clone(), "test-model".to_string()),
            send_chat(grant_a, "lora-alpha".to_string()),
            send_chat(grant_b.clone(), "lora-alpha".to_string()),
            send_chat(grant_b, "lora-beta".to_string()),
        );
        let rcp_t1_base = rcp_t1_base?;
        let rcp_t1_alpha = rcp_t1_alpha?;
        let rcp_t2_alpha = rcp_t2_alpha?;
        let rcp_t2_beta = rcp_t2_beta?;

        // Verify attestation bundle + unified receipt rules for all 4 receipts.
        let bundle: AttestationBundleV1 = state.attestation().build_bundle(&"ab".repeat(16), t)?;
        assert_eq!(bundle.lora_adapters.len(), 2);
        let vk = state.receipt_verifying_key();
        for (receipt, expected_model, expected_adapter_sha) in [
            (&rcp_t1_base, "test-model", None),
            (&rcp_t1_alpha, "lora-alpha", Some(sha_alpha.as_str())),
            (&rcp_t2_alpha, "lora-alpha", Some(sha_alpha.as_str())),
            (&rcp_t2_beta, "lora-beta", Some(sha_beta.as_str())),
        ] {
            verify_receipt(&vk, receipt)?;
            verify_receipt_against_boot_bundle(receipt, &bundle)?;
            assert_eq!(receipt.model_id, expected_model);
            assert_eq!(
                receipt.adapter_manifest_sha256.as_deref(),
                expected_adapter_sha
            );
        }

        // Verify cache_salt isolation across BOTH (tenant, model) pairs!
        let upstream_bodies = recorded.lock().map_err(|_| "lock poisoned")?.clone();
        assert_eq!(upstream_bodies.len(), 4);
        let mut salts = std::collections::HashSet::new();
        for body in &upstream_bodies {
            let salt = body
                .get("cache_salt")
                .and_then(Value::as_str)
                .ok_or("missing cache_salt")?;
            assert_ne!(salt, "attacker-supplied");
            assert_eq!(salt.len(), 64);
            assert!(
                salts.insert(salt.to_string()),
                "cache_salt collided across (tenant, resolved_model) pairs"
            );
        }

        // 4. Verify the durable JSONL receipt ledger on disk verifies mixed base + adapter receipts.
        state
            .wait_pending_receipts(std::time::Duration::from_secs(2))
            .await;
        let mut ledger_files: Vec<std::path::PathBuf> = std::fs::read_dir(&log_dir)?
            .filter_map(|e| e.ok().map(|ent| ent.path()))
            .collect();
        ledger_files.sort();
        let ledger_refs: Vec<&std::path::Path> = ledger_files
            .iter()
            .map(std::path::PathBuf::as_path)
            .collect();
        let ledger_summary = verify_receipt_ledger_segments_with_checkpoint(
            &ledger_refs,
            &state.instance_key.verifying_key_base64(),
            &LedgerCheckpoint {
                policy: ballast_crypto::receipt::VerificationPolicy::default(),
                expected_min_seq: Some(4),
                expected_head_sha256: None,
            },
        )?;
        assert_eq!(ledger_summary.receipt_count, 4);
        Ok(())
    }
}
