// SPDX-License-Identifier: Apache-2.0
#![allow(clippy::indexing_slicing, clippy::arithmetic_side_effects)]

//! Router-level tests that exercise admission, allowlisting, and content-free signals
//! without binding a socket. Requests here are rejected before any upstream call.

mod common;

use axum::body::Body;
use ballast_core::schema::{parse_json_no_duplicate_keys, AttestationBundleV1};
use ballast_crypto::receipt::{parse_verifying_key_base64, verify_attestation};
use common::{chat_body, offline_state, BoxError, GrantSpec};
use http_body_util::BodyExt;
use hyper::{Method, Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

type TestResult = Result<(), BoxError>;

fn request(
    method: Method,
    uri: &str,
    grant: Option<&str>,
    body: Vec<u8>,
) -> Result<Request<Body>, BoxError> {
    let mut builder = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json");
    if let Some(value) = grant {
        builder = builder.header("x-oags-grant", value);
    }
    Ok(builder.body(Body::from(body))?)
}

async fn send(
    app: &axum::Router,
    req: Request<Body>,
) -> Result<(StatusCode, hyper::HeaderMap, Vec<u8>), BoxError> {
    let response = app.clone().oneshot(req).await?;
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = response.into_body().collect().await?.to_bytes();
    Ok((status, headers, bytes.to_vec()))
}

#[tokio::test]
async fn unknown_routes_return_404_and_health_is_open() -> TestResult {
    let (state, _issuer, _w) = offline_state(|_| {})?;
    let app = ballast_proxy::build_router(state);
    for uri in ["/v1/files", "/admin", "/"] {
        let (status, _, _) = send(&app, request(Method::GET, uri, None, Vec::new())?).await?;
        assert_eq!(status, StatusCode::NOT_FOUND, "{uri}");
    }
    let (status, _, _) = send(
        &app,
        request(Method::GET, "/v1/completions", None, Vec::new())?,
    )
    .await?;
    assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
    let (status, _, _) = send(&app, request(Method::GET, "/healthz", None, Vec::new())?).await?;
    assert_eq!(status, StatusCode::OK);
    Ok(())
}

#[tokio::test]
async fn chat_without_valid_grant_is_unauthorized() -> TestResult {
    let (state, issuer, _w) = offline_state(|_| {})?;
    let app = ballast_proxy::build_router(state.clone());
    let body = serde_json::to_vec(&chat_body())?;

    let (status, _, _) = send(
        &app,
        request(Method::POST, "/v1/chat/completions", None, body.clone())?,
    )
    .await?;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let spec = GrantSpec::new(&"aa".repeat(32), "tenant-x");
    let wrong_audience = spec.envelope(&issuer)?;
    let (status, _, _) = send(
        &app,
        request(
            Method::POST,
            "/v1/chat/completions",
            Some(&wrong_audience),
            body.clone(),
        )?,
    )
    .await?;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let good = GrantSpec::new(state.audience(), "tenant-x").envelope(&issuer)?;
    let (payload, sig) = good.split_once('.').ok_or("envelope")?;
    let first = if sig.starts_with('A') { "B" } else { "A" };
    let tampered = format!("{payload}.{first}{}", sig.get(1..).unwrap_or_default());
    let (status, _, _) = send(
        &app,
        request(Method::POST, "/v1/chat/completions", Some(&tampered), body)?,
    )
    .await?;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    Ok(())
}

#[tokio::test]
async fn allowlist_rejects_before_dispatch_with_valid_grant() -> TestResult {
    let (state, issuer, _w) = offline_state(|_| {})?;
    let app = ballast_proxy::build_router(state.clone());
    let grant = GrantSpec::new(state.audience(), "tenant-x").envelope(&issuer)?;
    let bad_bodies = [
        json!({ "model": "test-model", "messages": [{"role":"user","content":"x"}], "n": 2 }),
        json!({ "model": "test-model", "messages": [{"role":"user","content":"x"}], "n_predict": 2 }),
        json!({ "model": "test-model", "messages": [{"role":"user","content":[{"type":"text","text":"x","extra":true}]}] }),
        json!({ "model": "test-model", "messages": [{"role":"user","content":"x"}], "cache_salt": "x", "slot_id": 1 }),
    ];
    for body in &bad_bodies {
        let (status, _, _) = send(
            &app,
            request(
                Method::POST,
                "/v1/chat/completions",
                Some(&grant),
                serde_json::to_vec(body)?,
            )?,
        )
        .await?;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
    Ok(())
}

#[tokio::test]
async fn model_and_stream_policy_are_enforced_before_dispatch() -> TestResult {
    let (state, issuer, _w) = offline_state(|_| {})?;
    let app = ballast_proxy::build_router(state.clone());
    let mut other_model = GrantSpec::new(state.audience(), "tenant-x");
    other_model.allowed_models = vec!["other".to_string()];
    let grant = other_model.envelope(&issuer)?;
    let (status, _, _) = send(
        &app,
        request(
            Method::POST,
            "/v1/chat/completions",
            Some(&grant),
            serde_json::to_vec(&chat_body())?,
        )?,
    )
    .await?;
    assert_eq!(status, StatusCode::FORBIDDEN);

    let ok_grant = GrantSpec::new(state.audience(), "tenant-x").envelope(&issuer)?;
    let mut streaming = chat_body();
    streaming["stream"] = json!(true);
    let (status, _, _) = send(
        &app,
        request(
            Method::POST,
            "/v1/chat/completions",
            Some(&ok_grant),
            serde_json::to_vec(&streaming)?,
        )?,
    )
    .await?;
    // Admitted (not 400/403), then refused at dispatch because no backend listens here.
    assert_eq!(
        status,
        StatusCode::BAD_GATEWAY,
        "stream without receipt log is admitted"
    );
    Ok(())
}

#[tokio::test]
async fn stream_with_receipt_log_is_admitted_and_refunded_when_no_backend_listens() -> TestResult {
    let log_dir = tempfile::tempdir()?;
    let path = log_dir.path().to_path_buf();
    let (state, issuer, _w) = offline_state(move |config| config.receipt_log_dir = Some(path))?;
    let app = ballast_proxy::build_router(state.clone());
    let grant = GrantSpec::new(state.audience(), "tenant-x").envelope(&issuer)?;
    let mut streaming = chat_body();
    streaming["stream"] = json!(true);
    let (status, _, body) = send(
        &app,
        request(
            Method::POST,
            "/v1/chat/completions",
            Some(&grant),
            serde_json::to_vec(&streaming)?,
        )?,
    )
    .await?;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    let parsed: Value = serde_json::from_slice(&body)?;
    assert_eq!(parsed["error"]["type"], "upstream_unavailable");

    let file = std::fs::read_dir(log_dir.path())?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|p| p.extension().is_some_and(|e| e == "jsonl"))
        .ok_or("no receipt log")?;
    let text = std::fs::read_to_string(&file)?;
    assert_eq!(text.lines().count(), 1, "only the boot bundle is written");
    let bundle: AttestationBundleV1 = parse_json_no_duplicate_keys(text.as_bytes())?;
    let key = parse_verifying_key_base64(&bundle.receipt_verifying_key_base64)?;
    verify_attestation(&key, &bundle)?;
    Ok(())
}

#[tokio::test]
async fn oversized_body_is_rejected_with_413() -> TestResult {
    let (state, issuer, _w) = offline_state(|config| config.max_request_body_bytes = 32)?;
    let app = ballast_proxy::build_router(state.clone());
    let grant = GrantSpec::new(state.audience(), "tenant-x").envelope(&issuer)?;
    let big = vec![b' '; 200];
    let (status, _, _) = send(
        &app,
        request(Method::POST, "/v1/chat/completions", Some(&grant), big)?,
    )
    .await?;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    Ok(())
}

#[tokio::test]
async fn oips_signal_is_auth_only_and_content_free() -> TestResult {
    let (state, issuer, _w) =
        offline_state(|config| config.backend = ballast_core::BackendKind::Mlx)?;
    let app = ballast_proxy::build_router(state.clone());
    let mut spec = GrantSpec::new(state.audience(), "tenant-x");
    spec.budget = 1;
    let grant = spec.envelope(&issuer)?;
    let (status, _, body) = send(
        &app,
        request(Method::GET, "/v1/oips/signal", Some(&grant), Vec::new())?,
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    let signal: Value = serde_json::from_slice(&body)?;
    assert_eq!(signal["backend"], "mlx");
    assert_eq!(signal["prefix_block_digests"], json!([]));
    assert_eq!(signal["max_concurrency"], 16);
    assert!(!String::from_utf8_lossy(&body).contains("tenant-x"));

    let (status, _, _) = send(
        &app,
        request(Method::GET, "/v1/oips/signal", None, Vec::new())?,
    )
    .await?;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    Ok(())
}

#[tokio::test]
async fn attestation_is_mounted_with_strict_nonce_and_no_store() -> TestResult {
    let (state, _issuer, _w) = offline_state(|_| {})?;
    let app = ballast_proxy::build_router(state.clone());
    let nonce = "cd".repeat(32);
    let (status, headers, body) = send(
        &app,
        request(
            Method::GET,
            &format!("/.well-known/attestation?nonce={nonce}"),
            None,
            Vec::new(),
        )?,
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers.get("cache-control").and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
    let bundle: AttestationBundleV1 = parse_json_no_duplicate_keys(&body)?;
    assert_eq!(bundle.nonce, nonce);
    assert_eq!(bundle.hardware_tee, "none");
    let key = parse_verifying_key_base64(&bundle.receipt_verifying_key_base64)?;
    verify_attestation(&key, &bundle)?;

    let (status, _, _) = send(
        &app,
        request(
            Method::GET,
            "/.well-known/attestation?nonce=ABCD",
            None,
            Vec::new(),
        )?,
    )
    .await?;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    Ok(())
}
