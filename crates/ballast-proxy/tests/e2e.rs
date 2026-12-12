// SPDX-License-Identifier: Apache-2.0
#![allow(clippy::indexing_slicing, clippy::arithmetic_side_effects)]

//! End-to-end tests: TLS 1.3 listener, UDS and loopback backends, OAGS admission, budget
//! settlement, durable receipts, backend isolation, and content-free OIPS signals.

mod common;

use ballast_core::endpoint::BackendEndpoint;
use ballast_core::schema::{
    parse_json_no_duplicate_keys, AttestationBundleV1, InferenceReceiptV1, ReceiptOutcome,
};
use ballast_core::secrets::SecretBytes;
use ballast_core::BackendKind;
use ballast_crypto::receipt::{
    parse_verifying_key_base64, verify_attestation, verify_receipt, Ed25519Keypair,
};
use ballast_proxy::{ProxyConfig, ProxyState};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use common::{
    boot, chat, chat_body, https, json_body, now, tls_pems, weights_dir, BoxError, GrantSpec, Mock,
    MockReply, Transport, MODEL,
};
use hyper::{Method, StatusCode};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::os::unix::fs::PermissionsExt;
use std::sync::Arc;
use std::time::Duration;

type TestResult = Result<(), BoxError>;

fn receipt_header(reply: &common::Reply) -> Result<InferenceReceiptV1, BoxError> {
    let raw = reply
        .headers
        .get("x-oags-receipt")
        .ok_or("missing X-OAGS-Receipt")?
        .to_str()?;
    let bytes = URL_SAFE_NO_PAD.decode(raw)?;
    Ok(parse_json_no_duplicate_keys(&bytes)?)
}

/// Fetches the boot attestation bundle over TLS and returns the instance receipt key.
async fn attested_key(booted: &common::Booted) -> Result<[u8; 32], BoxError> {
    let nonce = "ab".repeat(32);
    let reply = https(
        booted.addr,
        &booted.ca_der,
        Method::GET,
        &format!("/.well-known/attestation?nonce={nonce}"),
        &[],
        Vec::new(),
    )
    .await?;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(
        reply
            .headers
            .get("cache-control")
            .and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
    let bundle: AttestationBundleV1 = parse_json_no_duplicate_keys(&reply.body)?;
    assert_eq!(bundle.hardware_tee, "none");
    assert_eq!(bundle.hpke_public_key_base64, None);
    let key = parse_verifying_key_base64(&bundle.receipt_verifying_key_base64)?;
    verify_attestation(&key, &bundle)?;
    Ok(key)
}

fn base_config(
    backend: BackendKind,
    endpoint: BackendEndpoint,
    weights: &std::path::Path,
    issuer: &Ed25519Keypair,
) -> Result<ProxyConfig, BoxError> {
    let (cert, key) = tls_pems()?;
    let mut trusted = HashMap::new();
    trusted.insert(common::ISSUER_ID.to_string(), issuer.verifying_key_bytes());
    let mut config = ProxyConfig::sovereign_local(
        backend,
        endpoint,
        MODEL.to_string(),
        trusted,
        weights.to_path_buf(),
        cert,
        SecretBytes::new(key),
    );
    config.allow_loopback_upstream = true;
    Ok(config)
}

#[tokio::test(flavor = "multi_thread")]
async fn tls13_uds_end_to_end_signs_receipt_and_sanitizes_response() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |_| {},
    )
    .await?;
    let mode = std::fs::metadata(booted.sock_path.as_ref().ok_or("sock")?)?
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);

    let key = attested_key(&booted).await?;
    let envelope = booted.grant("tenant-alpha")?;
    let reply = chat(&booted, &envelope, &chat_body()).await?;
    assert_eq!(
        reply.tls_version,
        Some(tokio_rustls::rustls::ProtocolVersion::TLSv1_3)
    );
    assert_eq!(reply.status, StatusCode::OK);

    let body = json_body(&reply)?;
    assert_eq!(body["choices"][0]["message"]["content"], "answer");
    assert!(
        body.get("system_fingerprint").is_none(),
        "unallowlisted field leaked"
    );

    let receipt = receipt_header(&reply)?;
    verify_receipt(&key, &receipt)?;
    assert_eq!(receipt.outcome, ReceiptOutcome::Succeeded);
    assert_eq!(receipt.seq, 1);
    assert_eq!(receipt.prev_receipt_sha256, None);
    assert_eq!(receipt.prompt_tokens, Some(10));
    assert_eq!(receipt.completion_tokens, Some(5));
    assert_eq!(receipt.reserved_tokens, 91 + 64);

    let recorded = booted.mock.requests();
    let upstream = recorded
        .iter()
        .find(|r| r.path == "/v1/chat/completions")
        .ok_or("no upstream chat call")?;
    let sent: Value = serde_json::from_slice(&upstream.body)?;
    assert_eq!(sent["max_tokens"], 64);
    assert!(sent.get("max_completion_tokens").is_none());
    assert_eq!(sent["cache_salt"].as_str().map(str::len), Some(64));
    assert!(!upstream.header_names.iter().any(|h| h == "x-oags-grant"));
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn loopback_upstream_is_refused_without_opt_in() -> TestResult {
    let weights = weights_dir()?;
    let issuer = common::issuer()?;
    let addr: std::net::SocketAddr = "127.0.0.1:9".parse()?;
    let mut config = base_config(
        BackendKind::LlamaCpp,
        BackendEndpoint::LoopbackTcp(addr),
        weights.path(),
        &issuer,
    )?;
    config.allow_loopback_upstream = false;
    assert!(ProxyState::new(config).is_err());

    let mut wildcard = base_config(
        BackendKind::LlamaCpp,
        BackendEndpoint::LoopbackTcp("0.0.0.0:9".parse()?),
        weights.path(),
        &issuer,
    )?;
    wildcard.allow_loopback_upstream = true;
    assert!(ProxyState::new(wildcard).is_err());
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn insecure_uds_socket_or_parent_mode_fails_startup() -> TestResult {
    let weights = weights_dir()?;
    let issuer = common::issuer()?;
    let sock_dir = common::socket_dir()?;
    let path = sock_dir.path().join("backend.sock");
    let _listener = std::os::unix::net::UnixListener::bind(&path)?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644))?;
    let config = base_config(
        BackendKind::Vllm,
        BackendEndpoint::UnixSocket(path.clone()),
        weights.path(),
        &issuer,
    )?;
    assert!(ProxyState::new(config).is_err());

    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
    std::fs::set_permissions(sock_dir.path(), std::fs::Permissions::from_mode(0o755))?;
    let config = base_config(
        BackendKind::Vllm,
        BackendEndpoint::UnixSocket(path),
        weights.path(),
        &issuer,
    )?;
    assert!(ProxyState::new(config).is_err());
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn confidential_cpu_without_tee_fails_closed_before_serving() -> TestResult {
    let weights = weights_dir()?;
    let issuer = common::issuer()?;
    let sock_dir = common::socket_dir()?;
    let path = sock_dir.path().join("backend.sock");
    let _listener = std::os::unix::net::UnixListener::bind(&path)?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
    let mut config = base_config(
        BackendKind::Vllm,
        BackendEndpoint::UnixSocket(path),
        weights.path(),
        &issuer,
    )?;
    config.assurance_tier = ballast_core::AssuranceTier::ConfidentialCpu;
    config.hpke_mode = ballast_proxy::HpkeMode::Required;
    config.require_fips = false;
    let Err(err) = ProxyState::new(config) else {
        return Err("confidential-cpu must not start without a TEE".into());
    };
    assert!(matches!(
        err,
        ballast_proxy::ProxyError::Attest(ballast_attest::AttestError::HardwareTeeUnavailable)
            | ballast_proxy::ProxyError::Crypto(_)
            | ballast_proxy::ProxyError::Guardrail(_)
    ));
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn only_allowlisted_routes_are_served() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |_| {},
    )
    .await?;
    for (method, path) in [(Method::GET, "/v1/files"), (Method::GET, "/admin")] {
        let reply = https(booted.addr, &booted.ca_der, method, path, &[], Vec::new()).await?;
        assert_eq!(reply.status, StatusCode::NOT_FOUND, "{path} must be 404");
    }
    let get_completions = https(
        booted.addr,
        &booted.ca_der,
        Method::GET,
        "/v1/completions",
        &[],
        Vec::new(),
    )
    .await?;
    assert_eq!(
        get_completions.status,
        StatusCode::METHOD_NOT_ALLOWED,
        "GET /v1/completions must be 405"
    );
    let health = https(
        booted.addr,
        &booted.ca_der,
        Method::GET,
        "/healthz",
        &[],
        Vec::new(),
    )
    .await?;
    assert_eq!(health.status, StatusCode::OK);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn allowlist_rejects_unsupported_fields_before_dispatch() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |_| {},
    )
    .await?;
    let envelope = booted.grant("tenant-alpha")?;
    let bad_bodies = [
        json!({ "model": MODEL, "messages": [{"role":"user","content":"x"}], "n": 4 }),
        json!({ "model": MODEL, "messages": [{"role":"user","content":"x"}], "n_predict": 4 }),
        json!({ "model": MODEL, "messages": [{"role":"user","content":"x"}], "logprobs": true }),
        json!({ "model": MODEL, "messages": [{"role":"user","content":[{"type":"image_url"}]}] }),
        json!({ "model": MODEL, "messages": [{"role":"user","content":"x"}], "tools": [] }),
    ];
    for body in &bad_bodies {
        let reply = chat(&booted, &envelope, body).await?;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    }
    assert!(booted
        .mock
        .requests()
        .iter()
        .all(|r| r.path != "/v1/chat/completions"));
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn grant_failures_are_rejected_without_contacting_upstream() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |_| {},
    )
    .await?;
    let good = booted.grant("tenant-alpha")?;

    let no_grant = https(
        booted.addr,
        &booted.ca_der,
        Method::POST,
        "/v1/chat/completions",
        &[("content-type", "application/json")],
        serde_json::to_vec(&chat_body())?,
    )
    .await?;
    assert_eq!(no_grant.status, StatusCode::UNAUTHORIZED);

    let (payload, sig) = good.split_once('.').ok_or("envelope")?;
    let first = if sig.starts_with('A') { "B" } else { "A" };
    let flipped = format!("{payload}.{first}{}", sig.get(1..).unwrap_or_default());
    let tampered = chat(&booted, &flipped, &chat_body()).await?;
    assert_eq!(tampered.status, StatusCode::UNAUTHORIZED);

    let audience_spec = GrantSpec::new(&"ff".repeat(32), "tenant-alpha");
    let wrong_aud = chat(
        &booted,
        &audience_spec.envelope(&booted.issuer)?,
        &chat_body(),
    )
    .await?;
    assert_eq!(wrong_aud.status, StatusCode::UNAUTHORIZED);

    let mut rogue = GrantSpec::new(booted.state.audience(), "tenant-alpha");
    rogue.issuer_id = "rogue".to_string();
    let unknown = chat(&booted, &rogue.envelope(&booted.issuer)?, &chat_body()).await?;
    assert_eq!(unknown.status, StatusCode::UNAUTHORIZED);

    let mut expired = booted.spec("tenant-alpha");
    expired.not_before = now().saturating_sub(7200);
    expired.expires = now().saturating_sub(3600);
    let late = chat(&booted, &expired.envelope(&booted.issuer)?, &chat_body()).await?;
    assert_eq!(late.status, StatusCode::UNAUTHORIZED);

    let mut ttl = booted.spec("tenant-alpha");
    ttl.expires = ttl.not_before.saturating_add(10 * 86_400);
    let long = chat(&booted, &ttl.envelope(&booted.issuer)?, &chat_body()).await?;
    assert_eq!(long.status, StatusCode::UNAUTHORIZED);

    assert!(booted
        .mock
        .requests()
        .iter()
        .all(|r| r.path != "/v1/chat/completions"));
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn model_outside_grant_is_forbidden() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |_| {},
    )
    .await?;
    let mut spec = booted.spec("tenant-alpha");
    spec.allowed_models = vec!["other-model".to_string()];
    let envelope = spec.envelope(&booted.issuer)?;
    let reply = chat(&booted, &envelope, &chat_body()).await?;
    assert_eq!(reply.status, StatusCode::FORBIDDEN);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn budget_settles_refund_and_rejects_overspend() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |_| {},
    )
    .await?;
    // Reservation per request: prompt bound 11 + 16 + 64 = 91, plus max_tokens 64 = 155.
    let mut spec = booted.spec("tenant-budget");
    spec.budget = 200;
    let envelope = spec.envelope(&booted.issuer)?;

    let first = chat(&booted, &envelope, &chat_body()).await?;
    assert_eq!(first.status, StatusCode::OK);
    // Actual usage is 15, so each success refunds 140 and leaves 15 spent.
    // Admission at request n needs 15 * (n - 1) + 155 <= 200, so requests 1-4 pass and 5 fails.
    for _ in 0..3 {
        let reply = chat(&booted, &envelope, &chat_body()).await?;
        assert_eq!(reply.status, StatusCode::OK);
    }
    let fifth = chat(&booted, &envelope, &chat_body()).await?;
    assert_eq!(fifth.status, StatusCode::TOO_MANY_REQUESTS);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn upstream_error_retains_full_charge_and_is_sanitized() -> TestResult {
    let canary = "CANARY-upstream-error-body-7f3a";
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(move |path: &str, _: &[u8]| {
            if path == "/v1/chat/completions" {
                MockReply::json(500, &json!({ "error": { "message": canary } }))
            } else {
                MockReply::json(200, &json!({ "object": "list", "data": [{ "id": MODEL }] }))
            }
        }),
        |_| {},
    )
    .await?;
    let mut spec = booted.spec("tenant-err");
    spec.budget = 200;
    let envelope = spec.envelope(&booted.issuer)?;

    let reply = chat(&booted, &envelope, &chat_body()).await?;
    assert_eq!(reply.status, StatusCode::INTERNAL_SERVER_ERROR);
    let text = String::from_utf8_lossy(&reply.body);
    assert!(!text.contains(canary), "upstream body leaked to client");
    let body = json_body(&reply)?;
    assert_eq!(body["error"]["type"], "upstream_error");
    assert_eq!(body["error"]["code"], 500);

    assert!(reply.headers.get("x-oags-receipt").is_none());

    // Full 155 charge retained, so the next 155 reservation exceeds the 200 budget.
    let next = chat(&booted, &envelope, &chat_body()).await?;
    assert_eq!(next.status, StatusCode::TOO_MANY_REQUESTS);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn pre_dispatch_connect_failure_refunds_reservation() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |_| {},
    )
    .await?;
    let sock_path = booted.sock_path.clone().ok_or("sock path")?;
    std::fs::remove_file(&sock_path)?;
    let mut spec = booted.spec("tenant-refund");
    spec.budget = 200;
    let envelope = spec.envelope(&booted.issuer)?;
    let first = chat(&booted, &envelope, &chat_body()).await?;
    assert_eq!(first.status, StatusCode::BAD_GATEWAY);
    let second = chat(&booted, &envelope, &chat_body()).await?;
    assert_eq!(
        second.status,
        StatusCode::BAD_GATEWAY,
        "reservation should have been refunded"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn streamed_response_is_sanitized_and_ends_with_receipt() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |_| {},
    )
    .await?;
    let key = attested_key(&booted).await?;
    let envelope = booted.grant("tenant-stream")?;
    let mut body = chat_body();
    body["stream"] = json!(true);
    let reply = chat(&booted, &envelope, &body).await?;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(reply.headers.get("x-oags-receipt").is_none());
    let text = String::from_utf8_lossy(&reply.body).to_string();
    assert!(!text.contains("logprobs"), "unallowlisted field forwarded");
    assert!(!text.contains("\"extra\""), "unallowlisted field forwarded");
    assert!(text.contains("data: [DONE]"));

    let final_event = text
        .rsplit("\n\n")
        .find(|event| !event.is_empty())
        .ok_or("no final event")?;
    let data = final_event
        .strip_prefix("event: oags_receipt\ndata: ")
        .ok_or("final event is not oags_receipt")?;
    let receipt: InferenceReceiptV1 = parse_json_no_duplicate_keys(data.as_bytes())?;
    verify_receipt(&key, &receipt)?;
    assert_eq!(receipt.outcome, ReceiptOutcome::Succeeded);
    assert_eq!(receipt.prompt_tokens, Some(10));

    let upstream = booted
        .mock
        .requests()
        .into_iter()
        .find(|r| r.path == "/v1/chat/completions")
        .ok_or("no upstream call")?;
    let sent: Value = serde_json::from_slice(&upstream.body)?;
    assert_eq!(sent["stream_options"]["include_usage"], true);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn durable_receipt_log_fsyncs_before_response() -> TestResult {
    let log_dir = tempfile::tempdir()?;
    std::fs::set_permissions(log_dir.path(), std::fs::Permissions::from_mode(0o700))?;
    let dir = log_dir.path().to_path_buf();
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        move |config| config.receipt_log_dir = Some(dir),
    )
    .await?;
    let key = attested_key(&booted).await?;
    let envelope = booted.grant("tenant-log")?;

    let reply = chat(&booted, &envelope, &chat_body()).await?;
    assert_eq!(reply.status, StatusCode::OK);
    let receipt = receipt_header(&reply)?;
    verify_receipt(&key, &receipt)?;

    let file = std::fs::read_dir(log_dir.path())?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|p| p.extension().is_some_and(|e| e == "jsonl"))
        .ok_or("no receipt log")?;
    let mode = std::fs::metadata(&file)?.permissions().mode() & 0o777;
    assert_eq!(mode, 0o600);
    // The receipt is already on disk when the response arrives.
    let lines: Vec<String> = std::fs::read_to_string(&file)?
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(
        lines.len(),
        2,
        "line 1 is the boot bundle, line 2 the receipt"
    );
    let on_disk: InferenceReceiptV1 = parse_json_no_duplicate_keys(lines[1].as_bytes())?;
    assert_eq!(on_disk, receipt);

    let second = chat(&booted, &envelope, &chat_body()).await?;
    let second_receipt = receipt_header(&second)?;
    assert_eq!(second_receipt.seq, 2);
    assert_eq!(
        second_receipt.prev_receipt_sha256.as_ref().map(String::len),
        Some(64)
    );
    Ok(())
}

async fn cache_salt_for(
    booted: &common::Booted,
    tenant: &str,
    salt: &str,
) -> Result<Value, BoxError> {
    let envelope = booted.grant(tenant)?;
    let mut body = chat_body();
    body["cache_salt"] = json!(salt);
    let reply = chat(booted, &envelope, &body).await?;
    assert_eq!(reply.status, StatusCode::OK);
    let upstream = booted
        .mock
        .requests()
        .into_iter()
        .rfind(|r| r.path == "/v1/chat/completions")
        .ok_or("no upstream call")?;
    Ok(serde_json::from_slice(&upstream.body)?)
}

#[tokio::test(flavor = "multi_thread")]
async fn vllm_cache_salt_is_server_derived_per_tenant() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |_| {},
    )
    .await?;
    let a = cache_salt_for(&booted, "tenant-a", "attacker-chosen").await?;
    let b = cache_salt_for(&booted, "tenant-b", "attacker-chosen").await?;
    let salt_a = a["cache_salt"].as_str().ok_or("salt a")?;
    let salt_b = b["cache_salt"].as_str().ok_or("salt b")?;
    assert_ne!(salt_a, "attacker-chosen");
    assert_eq!(salt_a.len(), 64);
    assert_ne!(salt_a, salt_b, "tenants must not share a cache salt");
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn llama_cpp_disables_prompt_cache_and_drops_client_salt() -> TestResult {
    let booted = boot(
        BackendKind::LlamaCpp,
        Transport::Loopback,
        Mock::new(common::standard_handler()),
        |_| {},
    )
    .await?;
    let sent = cache_salt_for(&booted, "tenant-a", "client").await?;
    assert_eq!(sent["cache_prompt"], false);
    assert!(sent.get("cache_salt").is_none());
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn sglang_and_mlx_lock_to_first_tenant() -> TestResult {
    for backend in [BackendKind::Sglang, BackendKind::Mlx] {
        let booted = boot(
            backend,
            Transport::Loopback,
            Mock::new(common::standard_handler()),
            |_| {},
        )
        .await?;
        let first = booted.grant("tenant-one")?;
        let other = booted.grant("tenant-two")?;
        assert_eq!(
            chat(&booted, &first, &chat_body()).await?.status,
            StatusCode::OK
        );
        assert_eq!(
            chat(&booted, &other, &chat_body()).await?.status,
            StatusCode::FORBIDDEN,
            "second tenant must be refused on {backend:?}"
        );
        assert_eq!(
            chat(&booted, &first, &chat_body()).await?.status,
            StatusCode::OK
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn oversized_request_body_is_rejected() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |config| config.max_request_body_bytes = 64,
    )
    .await?;
    let envelope = booted.grant("tenant-big")?;
    let big = json!({ "model": MODEL, "messages": [{"role":"user","content":"x".repeat(200)}] });
    let reply = chat(&booted, &envelope, &big).await?;
    assert_eq!(reply.status, StatusCode::PAYLOAD_TOO_LARGE);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn oips_signal_requires_grant_and_exposes_no_content() -> TestResult {
    let booted = boot(
        BackendKind::Mlx,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |_| {},
    )
    .await?;
    let mut spec = booted.spec("tenant-oips");
    spec.budget = 1;
    let envelope = spec.envelope(&booted.issuer)?;
    let signal = https(
        booted.addr,
        &booted.ca_der,
        Method::GET,
        "/v1/oips/signal",
        &[("x-oags-grant", &envelope)],
        Vec::new(),
    )
    .await?;
    assert_eq!(signal.status, StatusCode::OK);
    let body = json_body(&signal)?;
    assert_eq!(body["schema_version"], "oips.locality-signal.v1");
    assert_eq!(body["backend"], "mlx");
    assert_eq!(body["prefix_block_digests"], json!([]));
    let mut keys: Vec<&str> = body
        .as_object()
        .ok_or("object")?
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "assurance_tier",
            "backend",
            "max_concurrency",
            "model_id",
            "observed_at_unix",
            "prefix_block_digests",
            "queue_depth",
            "schema_version",
        ]
    );
    let missing = https(
        booted.addr,
        &booted.ca_der,
        Method::GET,
        "/v1/oips/signal",
        &[],
        Vec::new(),
    )
    .await?;
    assert_eq!(missing.status, StatusCode::UNAUTHORIZED);
    assert!(booted
        .mock
        .requests()
        .iter()
        .all(|r| r.path != "/v1/chat/completions"));
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn mid_stream_disconnect_retains_full_charge() -> TestResult {
    // Each SSE data frame carries ~60 KiB, so the client can stop reading long before the end.
    let big_chunk = "y".repeat(60_000);
    let frame = format!(
        "data: {{\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{big_chunk}\"}}}}]}}\n\n"
    );
    let stream_body = format!(
        "{}data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":10,\"completion_tokens\":5}}}}\n\ndata: [DONE]\n\n",
        frame.repeat(150)
    );
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(move |path: &str, _: &[u8]| {
            if path == "/v1/chat/completions" {
                MockReply::sse(&stream_body)
            } else {
                MockReply::json(200, &json!({ "data": [{ "id": MODEL }] }))
            }
        }),
        |_| {},
    )
    .await?;
    let mut spec = booted.spec("tenant-abort");
    spec.budget = 200;
    let envelope = spec.envelope(&booted.issuer)?;
    let mut body = chat_body();
    body["stream"] = json!(true);
    let (mut sender, first_chunk) = begin_and_read_first_chunk(&booted, &envelope, &body).await?;
    assert!(!first_chunk.is_empty());
    drop(sender.take());
    tokio::time::sleep(Duration::from_millis(500)).await;

    let next = chat(&booted, &envelope, &chat_body()).await?;
    assert_eq!(
        next.status,
        StatusCode::TOO_MANY_REQUESTS,
        "aborted stream must keep its full reservation"
    );
    Ok(())
}

/// Sends a streaming request, reads one body frame, and returns the open sender for dropping.
async fn begin_and_read_first_chunk(
    booted: &common::Booted,
    envelope: &str,
    body: &Value,
) -> Result<
    (
        Option<hyper::client::conn::http1::SendRequest<http_body_util::Full<bytes::Bytes>>>,
        bytes::Bytes,
    ),
    BoxError,
> {
    use http_body_util::{BodyExt, Full};
    use hyper::Request;
    let mut roots = tokio_rustls::rustls::RootCertStore::empty();
    roots.add(tokio_rustls::rustls::pki_types::CertificateDer::from(
        booted.ca_der.clone(),
    ))?;
    let config = tokio_rustls::rustls::ClientConfig::builder_with_provider(Arc::new(
        tokio_rustls::rustls::crypto::aws_lc_rs::default_provider(),
    ))
    .with_protocol_versions(&[&tokio_rustls::rustls::version::TLS13])?
    .with_root_certificates(roots)
    .with_no_client_auth();
    let connector = tokio_rustls::TlsConnector::from(Arc::new(config));
    let tcp = tokio::net::TcpStream::connect(booted.addr).await?;
    let tls = connector
        .connect(
            tokio_rustls::rustls::pki_types::ServerName::try_from("localhost")?,
            tcp,
        )
        .await?;
    let (mut sender, connection) =
        hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(tls)).await?;
    tokio::spawn(async move {
        let _ = connection.await;
    });
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(hyper::header::HOST, "localhost")
        .header("content-type", "application/json")
        .header("x-oags-grant", envelope)
        .body(Full::new(bytes::Bytes::from(serde_json::to_vec(body)?)))?;
    let mut response = sender.send_request(request).await?;
    let mut first = bytes::Bytes::new();
    while let Some(frame) = response.body_mut().frame().await {
        if let Ok(data) = frame?.into_data() {
            first = data;
            break;
        }
    }
    Ok((Some(sender), first))
}

#[tokio::test(flavor = "multi_thread")]
async fn upstream_request_headers_are_allowlisted() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |_| {},
    )
    .await?;
    let envelope = booted.grant("tenant-headers")?;
    let reply = https(
        booted.addr,
        &booted.ca_der,
        Method::POST,
        "/v1/chat/completions",
        &[
            ("content-type", "application/json"),
            ("x-oags-grant", &envelope),
            ("authorization", "Bearer should-not-forward"),
            ("x-custom-debug", "1"),
            (
                "traceparent",
                "00-0123456789abcdef0123456789abcdef-abcdef0123456789-ff",
            ),
            ("tracestate", "a=1"),
            ("baggage", "a=1"),
        ],
        serde_json::to_vec(&chat_body())?,
    )
    .await?;
    assert_eq!(reply.status, StatusCode::OK);
    let upstream = booted
        .mock
        .requests()
        .into_iter()
        .find(|r| r.path == "/v1/chat/completions")
        .ok_or("no upstream call")?;
    assert!(!reply.headers.contains_key("traceparent"));
    let parent = upstream.traceparent.ok_or("missing traceparent")?;
    assert!(parent.starts_with("00-0123456789abcdef0123456789abcdef-"));
    assert!(parent.ends_with("-01"));
    assert!(!parent.contains("-abcdef0123456789-"));
    for forbidden in [
        "authorization",
        "x-oags-grant",
        "x-custom-debug",
        "tracestate",
        "baggage",
    ] {
        assert!(
            !upstream.header_names.iter().any(|h| h == forbidden),
            "{forbidden} forwarded"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn models_listing_requires_grant() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |_| {},
    )
    .await?;
    let envelope = booted.grant("tenant-models")?;
    let listed = https(
        booted.addr,
        &booted.ca_der,
        Method::GET,
        "/v1/models",
        &[("x-oags-grant", &envelope)],
        Vec::new(),
    )
    .await?;
    assert_eq!(listed.status, StatusCode::OK);
    let anonymous = https(
        booted.addr,
        &booted.ca_der,
        Method::GET,
        "/v1/models",
        &[],
        Vec::new(),
    )
    .await?;
    assert_eq!(anonymous.status, StatusCode::UNAUTHORIZED);
    Ok(())
}

#[tokio::test]
async fn monitor_opens_and_recovers_independently_of_request_failures() -> TestResult {
    use std::sync::atomic::{AtomicBool, Ordering};
    let healthy = Arc::new(AtomicBool::new(true));
    let flag = healthy.clone();
    let mock = Mock::new(move |path, body| {
        if path == "/v1/models" && flag.load(Ordering::Acquire) {
            common::standard_handler()(path, body)
        } else {
            MockReply::json(502, &json!({}))
        }
    });
    let booted = boot(BackendKind::Vllm, Transport::Loopback, mock, |cfg| {
        cfg.upstream_cb_failures = 1;
        cfg.upstream_health_grace_secs = 1;
        cfg.upstream_cb_cooldown_secs = 1;
    })
    .await?;
    let grant = booted.grant("tenant-circuit")?;
    for _ in 0..2 {
        assert_eq!(
            chat(&booted, &grant, &chat_body()).await?.status,
            StatusCode::BAD_GATEWAY
        );
    }
    healthy.store(false, Ordering::Release);
    for expected in [true, false] {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let reply = https(
                    booted.addr,
                    &booted.ca_der,
                    Method::GET,
                    "/readyz",
                    &[],
                    vec![],
                )
                .await?;
                if expected
                    && reply.status == 503
                    && json_body(&reply)?.get("upstream_circuit_open") == Some(&Value::Bool(true))
                {
                    break;
                }
                if !expected && reply.status == 200 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            Ok::<_, BoxError>(())
        })
        .await??;
        if expected {
            let r = chat(&booted, &grant, &chat_body()).await?;
            assert_eq!(r.status, 503);
            assert_eq!(r.headers.get("retry-after").ok_or("missing retry")?, "1");
            assert_eq!(json_body(&r)?["error"]["type"], "upstream_circuit_open");
            healthy.store(true, Ordering::Release);
        }
    }
    assert_eq!(
        booted
            .mock
            .requests()
            .iter()
            .filter(|r| r.path == "/v1/chat/completions")
            .count(),
        2
    );
    Ok(())
}

#[tokio::test]
async fn tenant_limits_settle_and_isolate_verified_grants() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Loopback,
        Mock::new(common::standard_handler()),
        |cfg| {
            cfg.tenant_tpm = 175;
            cfg.tenant_rpm = 4;
            cfg.tenant_max_concurrency = 1;
        },
    )
    .await?;
    let grant = booted.grant("tenant-first")?;
    let mut large = chat_body();
    large["max_tokens"] = json!(128);
    let r = chat(&booted, &grant, &large).await?;
    assert_eq!(r.status, 429);
    assert_eq!(
        json_body(&r)?["error"]["type"],
        "tenant_tpm_request_exceeds_limit"
    );
    assert!(!r.headers.contains_key("retry-after"));
    for _ in 0..2 {
        assert_eq!(chat(&booted, &grant, &chat_body()).await?.status, 200);
    }
    let r = chat(&booted, &grant, &chat_body()).await?;
    assert_eq!(json_body(&r)?["error"]["type"], "tenant_tpm_exceeded");
    assert!(r.headers.contains_key("retry-after"));
    let r = chat(&booted, &grant, &chat_body()).await?;
    assert_eq!(json_body(&r)?["error"]["type"], "tenant_rpm_exceeded");
    assert_eq!(
        chat(&booted, &booted.grant("tenant-second")?, &chat_body())
            .await?
            .status,
        200
    );
    let traces: Vec<_> = booted
        .mock
        .requests()
        .into_iter()
        .filter_map(|r| r.traceparent)
        .collect();
    assert_eq!(traces.len(), 3);
    assert!(traces.iter().all(|v| v.len() == 55 && v.ends_with("-00")));
    assert_ne!(traces.first(), traces.last());
    Ok(())
}
