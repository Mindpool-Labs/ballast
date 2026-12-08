// SPDX-License-Identifier: Apache-2.0
#![allow(clippy::indexing_slicing, clippy::arithmetic_side_effects)]

//! End-to-end HPKE tests over TLS 1.3 and a `0o600` Unix socket backend.

mod common;

use ballast_core::schema::{OipsLocalitySignalV1, ReceiptOutcome, HPKE_MEDIA_TYPE};
use ballast_core::BackendKind;
use ballast_crypto::receipt::verify_receipt;
use ballast_proxy::HpkeMode;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use common::{
    boot, chat_body, hpke_chat, https, now, sha256_hex, BoxError, Mock, Transport, MODEL,
};
use hyper::{Method, StatusCode};
use serde_json::json;

type TestResult = Result<(), BoxError>;

#[tokio::test(flavor = "multi_thread")]
async fn hpke_round_trip_verifies_receipt_digest_and_sealed_body() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |config| config.hpke_mode = HpkeMode::Required,
    )
    .await?;
    let spec = booted.spec("tenant-hpke");
    let grant = booted.grant("tenant-hpke")?;

    let (exchange, reply) =
        hpke_chat(&booted, &spec.grant_id, &grant, "req.e2e-1", &chat_body()).await?;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(
        reply
            .headers
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some(HPKE_MEDIA_TYPE)
    );

    let plaintext = common::open_hpke_response(&exchange, &reply)?;
    let answer: serde_json::Value = serde_json::from_slice(&plaintext)?;
    assert_eq!(answer["choices"][0]["message"]["content"], "answer");
    assert!(answer.get("system_fingerprint").is_none());

    let receipt = common::receipt_header(&reply)?;
    verify_receipt(&booted.state.receipt_verifying_key(), &receipt)?;
    assert_eq!(receipt.outcome, ReceiptOutcome::Succeeded);
    let envelope: serde_json::Value = serde_json::from_slice(&reply.body)?;
    let enc = base64::engine::general_purpose::STANDARD
        .decode(envelope["enc_base64"].as_str().ok_or("enc")?)?;
    let ct = base64::engine::general_purpose::STANDARD
        .decode(envelope["ciphertext_base64"].as_str().ok_or("ct")?)?;
    let mut digest_input = enc;
    digest_input.extend_from_slice(&ct);
    assert_eq!(
        receipt.response_envelope_sha256.as_deref(),
        Some(sha256_hex(&digest_input)?.as_str())
    );

    let locality = reply
        .headers
        .get("x-oips-locality")
        .ok_or("missing X-OIPS-Locality")?
        .to_str()?;
    let signal: OipsLocalitySignalV1 = serde_json::from_slice(&URL_SAFE_NO_PAD.decode(locality)?)?;
    assert_eq!(signal.model_id, MODEL);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn plaintext_json_is_415_over_tls_when_hpke_is_required() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |config| config.hpke_mode = HpkeMode::Required,
    )
    .await?;
    let grant = booted.grant("tenant-plain")?;
    let reply = common::chat(&booted, &grant, &chat_body()).await?;
    assert_eq!(reply.status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert!(!String::from_utf8_lossy(&reply.body).contains("hello there"));
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn replayed_envelope_over_tls_is_409_and_hpke_stream_is_served() -> TestResult {
    let booted = boot(
        BackendKind::Vllm,
        Transport::Uds,
        Mock::new(common::standard_handler()),
        |config| config.hpke_mode = HpkeMode::Required,
    )
    .await?;
    let spec = booted.spec("tenant-replay");
    let grant = booted.grant("tenant-replay")?;
    let proxy_pub = booted.state.hpke_public_key().ok_or("no HPKE key")?;

    let exchange = common::hpke_request(
        &proxy_pub,
        &spec.grant_id,
        "req.e2e-replay",
        now().saturating_add(60),
        &serde_json::to_vec(&chat_body())?,
    )?;
    let first = https(
        booted.addr,
        &booted.ca_der,
        Method::POST,
        "/v1/chat/completions",
        &[("content-type", HPKE_MEDIA_TYPE), ("x-oags-grant", &grant)],
        exchange.body.clone(),
    )
    .await?;
    assert_eq!(first.status, StatusCode::OK);
    let replay = https(
        booted.addr,
        &booted.ca_der,
        Method::POST,
        "/v1/chat/completions",
        &[("content-type", HPKE_MEDIA_TYPE), ("x-oags-grant", &grant)],
        exchange.body,
    )
    .await?;
    assert_eq!(replay.status, StatusCode::CONFLICT);

    let streaming =
        json!({ "model": MODEL, "messages": [{"role": "user", "content": "x"}], "stream": true });
    let (_, refused) = hpke_chat(
        &booted,
        &spec.grant_id,
        &grant,
        "req.e2e-stream",
        &streaming,
    )
    .await?;
    assert_eq!(refused.status, StatusCode::OK);
    assert_eq!(
        refused
            .headers
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("text/event-stream")
    );
    assert_eq!(
        refused
            .headers
            .get("x-ballast-hpke-stream")
            .and_then(|v| v.to_str().ok()),
        Some("1")
    );
    Ok(())
}
