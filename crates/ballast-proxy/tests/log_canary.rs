// SPDX-License-Identifier: Apache-2.0

//! Log canary: a global tracing subscriber captures every event while canary strings travel
//! through the prompt, the upstream response, an upstream 500 body, and a mid-stream SSE error.
//! No canary may appear in any captured event.

#![allow(clippy::indexing_slicing, clippy::arithmetic_side_effects)]

mod common;

use ballast_proxy::HpkeMode;
use common::{boot, chat, chat_body, hpke_chat, BoxError, Mock, MockReply, Transport, MODEL};
use hyper::StatusCode;
use serde_json::json;
use std::io::Write;
use std::sync::{Mutex, Once, OnceLock};
use tracing::Level;

const PROMPT_CANARY: &str = "CANARY-PROMPT-91c2e7";
const RESPONSE_CANARY: &str = "CANARY-RESPONSE-4d08af";
const ERROR_CANARY: &str = "CANARY-UPSTREAM-500-b13e62";
const SSE_CANARY: &str = "CANARY-SSE-ERROR-0f9d21";

fn captured() -> &'static Mutex<Vec<u8>> {
    static BUF: OnceLock<Mutex<Vec<u8>>> = OnceLock::new();
    BUF.get_or_init(|| Mutex::new(Vec::new()))
}

struct CaptureWriter;

impl Write for CaptureWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if let Ok(mut sink) = captured().lock() {
            sink.extend_from_slice(buf);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn install_subscriber() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(Level::TRACE)
            .with_ansi(false)
            .with_writer(|| CaptureWriter)
            .finish();
        let _ = tracing::subscriber::set_global_default(subscriber);
    });
}

fn handler(path: &str, body: &[u8]) -> MockReply {
    match path {
        "/v1/models" => MockReply::json(200, &json!({ "data": [{ "id": MODEL }] })),
        "/v1/chat/completions" => {
            let text = String::from_utf8_lossy(body).to_string();
            if text.contains(ERROR_CANARY) {
                MockReply::json(500, &json!({ "error": { "message": ERROR_CANARY } }))
            } else if text.contains("\"stream\":true") {
                MockReply::sse(&format!(
                    "data: {{\"id\":\"c\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"a\"}}}}]}}\n\nevent: error\ndata: {{\"error\":\"{SSE_CANARY}\"}}\n\n"
                ))
            } else {
                MockReply::json(
                    200,
                    &json!({
                        "id": "c",
                        "object": "chat.completion",
                        "model": MODEL,
                        "choices": [{ "index": 0, "message": { "role": "assistant", "content": RESPONSE_CANARY }, "finish_reason": "stop" }],
                        "usage": { "prompt_tokens": 3, "completion_tokens": 2 }
                    }),
                )
            }
        }
        _ => MockReply::json(404, &json!({})),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn no_canary_reaches_logs_across_prompt_response_500_and_sse_error() -> Result<(), BoxError> {
    install_subscriber();
    let booted = boot(
        ballast_core::BackendKind::Vllm,
        Transport::Uds,
        Mock::new(handler),
        |_| {},
    )
    .await?;
    let envelope = booted.grant("tenant-canary")?;
    let payload_segment = envelope.split('.').next().unwrap_or_default().to_string();

    let mut prompt_body = chat_body();
    prompt_body["messages"][0]["content"] = json!(PROMPT_CANARY);
    let ok = chat(&booted, &envelope, &prompt_body).await?;
    assert_eq!(ok.status, StatusCode::OK);
    assert!(String::from_utf8_lossy(&ok.body).contains(RESPONSE_CANARY));

    let mut failing = chat_body();
    failing["messages"][0]["content"] = json!(ERROR_CANARY);
    let err = chat(&booted, &envelope, &failing).await?;
    assert_eq!(err.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(!String::from_utf8_lossy(&err.body).contains(ERROR_CANARY));

    let mut streaming = chat_body();
    streaming["stream"] = json!(true);
    let sse = chat(&booted, &envelope, &streaming).await?;
    assert_eq!(sse.status, StatusCode::OK);
    assert!(!String::from_utf8_lossy(&sse.body).contains(SSE_CANARY));

    let logs = String::from_utf8_lossy(&captured().lock().map(|g| g.clone()).unwrap_or_default())
        .to_string();
    for canary in [PROMPT_CANARY, RESPONSE_CANARY, ERROR_CANARY, SSE_CANARY] {
        assert!(!logs.contains(canary), "canary {canary} reached the logs");
    }
    assert!(
        !logs.contains(&payload_segment),
        "grant envelope reached the logs"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn hpke_canaries_stay_out_of_logs_for_malformed_json_and_upstream_500() -> Result<(), BoxError>
{
    install_subscriber();
    let booted = boot(
        ballast_core::BackendKind::Vllm,
        Transport::Uds,
        Mock::new(handler),
        |config| config.hpke_mode = HpkeMode::Required,
    )
    .await?;
    let grant = booted.grant("tenant-hpke-canary")?;
    let spec = booted.spec("tenant-hpke-canary");

    let malformed = format!("{{\"model\":\"{MODEL}\",\"messages\":[{{\"role\":\"user\",\"content\":\"{PROMPT_CANARY}\"}}");
    let proxy_pub = booted.state.hpke_public_key().ok_or("no HPKE key")?;
    let exchange = common::hpke_request(
        &proxy_pub,
        &spec.grant_id,
        "req.canary-malformed",
        common::now().saturating_add(60),
        malformed.as_bytes(),
    )?;
    let bad = common::https(
        booted.addr,
        &booted.ca_der,
        hyper::Method::POST,
        "/v1/chat/completions",
        &[
            ("content-type", ballast_core::schema::HPKE_MEDIA_TYPE),
            ("x-oags-grant", &grant),
        ],
        exchange.body.clone(),
    )
    .await?;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST);
    assert!(!String::from_utf8_lossy(&bad.body).contains(PROMPT_CANARY));

    let mut failing = chat_body();
    failing["messages"][0]["content"] = json!(ERROR_CANARY);
    let (_, err) = hpke_chat(&booted, &spec.grant_id, &grant, "req.canary-500", &failing).await?;
    assert_eq!(err.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(!String::from_utf8_lossy(&err.body).contains(ERROR_CANARY));

    let logs = String::from_utf8_lossy(&captured().lock().map(|g| g.clone()).unwrap_or_default())
        .to_string();
    for canary in [PROMPT_CANARY, ERROR_CANARY] {
        assert!(!logs.contains(canary), "canary {canary} reached the logs");
    }
    Ok(())
}
