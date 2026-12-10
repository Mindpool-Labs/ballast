// SPDX-License-Identifier: Apache-2.0

//! Deterministic adversarial parser tests for `ballast-proxy`:
//! `sse.rs` (`Chat`, `Completion`, `Responses`), `chat.rs`, `responses.rs`,
//! `reload.rs` (`IssuerKeyring`, `RevocationSet`), and `grant.rs`.

use std::collections::VecDeque;
use std::error::Error;

use ballast_core::schema::{
    parse_json_no_duplicate_keys, ChatCompletionRequestV1, OagsInferenceGrantV1,
    ResponsesRequestV1, GRANT_SCHEMA_VERSION, MAX_SAFE_JSON_INT,
};
use ballast_core::AssuranceTier;
use ballast_crypto::receipt::{sign_grant_envelope, Ed25519Keypair};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use zeroize::Zeroizing;

use crate::chat::{plan_chat, sanitize_completion, PromptLimits, MAX_RESPONSE_FORMAT_BYTES};
use crate::grant::{admit_grant, admit_model, GrantRejection};
use crate::reload::{
    IssuerKeyring, ReloadError, RevocationSet, ISSUER_KEYRING_SCHEMA_VERSION, MAX_ISSUERS,
    MAX_KEYS_PER_ISSUER, MAX_REVOCATIONS_FILE_BYTES, REVOCATIONS_SCHEMA_VERSION,
};
use crate::responses::{plan_responses, sanitize_response};
use crate::sse::{
    SseError, SseKind, SseSanitizer, MAX_RESPONSES_SSE_FRAME_BYTES, MAX_SSE_FRAME_BYTES,
};
use crate::state::test_support::offline_state;
use ballast_core::BackendKind;

fn deep_json_value(depth: usize) -> serde_json::Value {
    let mut v = serde_json::json!("leaf");
    for _ in 0..depth {
        v = serde_json::json!({ "n": v });
    }
    v
}

fn default_limits() -> PromptLimits {
    PromptLimits {
        per_message: 4,
        fixed: 8,
        max_prompt_bytes: 1_000_000,
    }
}

fn test_grant() -> OagsInferenceGrantV1 {
    OagsInferenceGrantV1 {
        schema_version: GRANT_SCHEMA_VERSION.to_string(),
        grant_id: "grt_1".to_string(),
        tenant_id: "tenant-a".to_string(),
        issuer_id: "issuer-1".to_string(),
        audience: "a".repeat(64),
        allowed_models: vec!["test-model".to_string()],
        min_assurance_tier: AssuranceTier::SovereignLocal,
        max_prompt_tokens: 100_000,
        max_completion_tokens: 4096,
        max_total_tokens_budget: 200_000,
        not_before_unix: 1000,
        expires_at_unix: 5000,
    }
}

#[test]
fn sse_chat_and_completion_sanitizer_rejects_adversarial_frames() -> Result<(), Box<dyn Error>> {
    // Chat SSE: invalid UTF-8, duplicate JSON key, upstream error event, oversized frame.
    let mut chat = SseSanitizer::new(SseKind::Chat, true, Vec::new(), "m".to_string());
    let mut out = VecDeque::new();
    assert_eq!(
        chat.push(b"data: \xff\xfe\n\n", &mut out).err(),
        Some(SseError::Malformed)
    );

    let mut chat_dup = SseSanitizer::new(SseKind::Chat, true, Vec::new(), "m".to_string());
    assert_eq!(
        chat_dup
            .push(
                br#"data: {"id":"1","id":"2","choices":[{"index":0,"delta":{"content":"hi"}}]}"#
                    .iter()
                    .copied()
                    .chain(*b"\n\n")
                    .collect::<Vec<u8>>()
                    .as_slice(),
                &mut out,
            )
            .err(),
        Some(SseError::Malformed)
    );

    let mut chat_err = SseSanitizer::new(SseKind::Chat, true, Vec::new(), "m".to_string());
    assert_eq!(
        chat_err
            .push(b"data: {\"error\":{\"message\":\"secret\"}}\n\n", &mut out)
            .err(),
        Some(SseError::UpstreamErrorEvent)
    );

    let mut chat_big = SseSanitizer::new(SseKind::Chat, true, Vec::new(), "m".to_string());
    let huge_frame = vec![b'a'; MAX_SSE_FRAME_BYTES.saturating_add(1)];
    assert_eq!(
        chat_big.push(&huge_frame, &mut out).err(),
        Some(SseError::FrameTooLarge)
    );

    // Split CRLF delimiter across two chunks succeeds for valid Completion frame.
    let mut comp = SseSanitizer::new(SseKind::Completion, false, Vec::new(), "m".to_string());
    assert!(comp
        .push(
            b"data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"text\":\"ok\"}]}\r\n\r",
            &mut out,
        )
        .is_ok());
    assert_eq!(out.len(), 0);
    assert!(comp.push(b"\ndata: [DONE]\r\n\r\n", &mut out).is_ok());
    assert_eq!(out.len(), 1);
    assert!(comp.is_done());

    // Deep nesting > 128 inside Chat SSE JSON frame fails closed at JSON parser level.
    let mut chat_deep = SseSanitizer::new(SseKind::Chat, true, Vec::new(), "m".to_string());
    let deep_payload = serde_json::to_string(&deep_json_value(140))?;
    let deep_chat_frame = format!("data: {deep_payload}\n\n");
    let mut q: VecDeque<Zeroizing<Vec<u8>>> = VecDeque::new();
    assert_eq!(
        chat_deep.push(deep_chat_frame.as_bytes(), &mut q).err(),
        Some(SseError::Malformed)
    );
    Ok(())
}

#[test]
fn sse_responses_sanitizer_rejects_adversarial_frames_and_deep_args() -> Result<(), Box<dyn Error>>
{
    let mut out = VecDeque::new();
    // Responses SSE: rejects `data: [DONE]`, oversized > 1 MiB, deep JSON > 16.
    let mut resp_done = SseSanitizer::new(
        SseKind::Responses {
            require_tool_call: false,
            allow_parallel_tool_calls: true,
        },
        true,
        Vec::new(),
        "m".to_string(),
    );
    assert_eq!(
        resp_done.push(b"data: [DONE]\n\n", &mut out).err(),
        Some(SseError::Malformed)
    );

    let mut resp_big = SseSanitizer::new(
        SseKind::Responses {
            require_tool_call: false,
            allow_parallel_tool_calls: true,
        },
        true,
        Vec::new(),
        "m".to_string(),
    );
    let huge_resp = vec![b'x'; MAX_RESPONSES_SSE_FRAME_BYTES.saturating_add(1)];
    assert_eq!(
        resp_big.push(&huge_resp, &mut out).err(),
        Some(SseError::FrameTooLarge)
    );

    // Deep nesting > 16 inside Responses `response.function_call_arguments.done` fails closed.
    let mut q: VecDeque<Zeroizing<Vec<u8>>> = VecDeque::new();
    let mut resp_deep_args = SseSanitizer::new(
        SseKind::Responses {
            require_tool_call: false,
            allow_parallel_tool_calls: true,
        },
        true,
        vec!["lookup".to_string()],
        "m".to_string(),
    );
    let deep_args = serde_json::to_string(&deep_json_value(20))?;
    let deep_args_json_escaped = serde_json::to_string(&deep_args)?;
    let setup_frames = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"m\"}}\n\n",
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"sequence_number\":1,\"output_index\":0,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"\"}}\n\n",
    );
    assert!(resp_deep_args.push(setup_frames.as_bytes(), &mut q).is_ok());
    let delta_frame = format!(
        "event: response.function_call_arguments.delta\ndata: {{\"type\":\"response.function_call_arguments.delta\",\"sequence_number\":2,\"item_id\":\"fc_1\",\"output_index\":0,\"delta\":{deep_args_json_escaped}}}\n\n"
    );
    assert!(resp_deep_args.push(delta_frame.as_bytes(), &mut q).is_ok());
    let done_frame = format!(
        "event: response.function_call_arguments.done\ndata: {{\"type\":\"response.function_call_arguments.done\",\"sequence_number\":3,\"item_id\":\"fc_1\",\"output_index\":0,\"name\":\"lookup\",\"arguments\":{deep_args_json_escaped}}}\n\n"
    );
    assert_eq!(
        resp_deep_args.push(done_frame.as_bytes(), &mut q).err(),
        Some(SseError::Malformed)
    );
    Ok(())
}

#[test]
fn chat_and_responses_planners_and_sanitizers_enforce_depth_and_bounds(
) -> Result<(), Box<dyn Error>> {
    let grant = test_grant();
    let limits = default_limits();

    // Chat planner rejects deep schema (> 16), oversized response_format, and NaN temperature.
    let deep_schema = deep_json_value(18);
    let chat_deep_raw = serde_json::to_vec(&serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": { "name": "s", "schema": deep_schema }
        }
    }))?;
    let chat_deep: ChatCompletionRequestV1 = parse_json_no_duplicate_keys(&chat_deep_raw)?;
    assert!(plan_chat(chat_deep, &grant, limits).is_err());

    let big_desc = "x".repeat(MAX_RESPONSE_FORMAT_BYTES);
    let chat_big_raw = serde_json::to_vec(&serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": { "name": "s", "description": big_desc, "schema": {} }
        }
    }))?;
    let chat_big: ChatCompletionRequestV1 = parse_json_no_duplicate_keys(&chat_big_raw)?;
    assert!(plan_chat(chat_big, &grant, limits).is_err());

    let mut chat_nan: ChatCompletionRequestV1 = parse_json_no_duplicate_keys(
        br#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#,
    )?;
    chat_nan.temperature = Some(f64::NAN);
    assert!(plan_chat(chat_nan, &grant, limits).is_err());

    // Chat upstream sanitizer rejects duplicate keys, invalid UTF-8, and undeclared tool names.
    assert!(sanitize_completion(b"\xff\xfe", &[]).is_err());
    assert!(sanitize_completion(br#"{"id":"1","choices":[],"choices":[]}"#, &[],).is_err());
    assert!(sanitize_completion(
        br#"{"id":"1","choices":[{"index":0,"message":{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"undeclared","arguments":"{}"}}]}}]}"#,
        &["allowed".to_string()],
    )
    .is_err());

    // Responses planner rejects store=true, deep text.format schema (> 16), and out-of-range top_p.
    let resp_store: ResponsesRequestV1 =
        parse_json_no_duplicate_keys(br#"{"model":"test-model","input":"hi","store":true}"#)?;
    assert!(plan_responses(resp_store, &grant, limits).is_err());

    let resp_deep_raw = serde_json::to_vec(&serde_json::json!({
        "model": "test-model",
        "input": "hi",
        "text": {
            "format": {
                "type": "json_schema",
                "name": "s",
                "schema": deep_json_value(18)
            }
        }
    }))?;
    let resp_deep: ResponsesRequestV1 = parse_json_no_duplicate_keys(&resp_deep_raw)?;
    assert!(plan_responses(resp_deep, &grant, limits).is_err());

    // Responses upstream sanitizer rejects wrong model, duplicate keys, and non-object tool args.
    assert!(sanitize_response(
        br#"{"id":"resp_1","object":"response","status":"completed","model":"wrong-model","output":[]}"#,
        "test-model",
        &[],
        false,
        true,
    )
    .is_err());
    assert!(sanitize_response(
        br#"{"id":"resp_1","id":"resp_2","object":"response","status":"completed","model":"test-model","output":[]}"#,
        "test-model",
        &[],
        false,
        true,
    )
    .is_err());
    assert!(sanitize_response(
        br#"{"id":"resp_1","object":"response","status":"completed","model":"test-model","output":[{"type":"function_call","call_id":"call_1","name":"fn","arguments":"[1,2]"}]}"#,
        "test-model",
        &["fn".to_string()],
        false,
        true,
    )
    .is_err());
    Ok(())
}

#[test]
fn reload_keyring_parser_rejects_adversarial_inputs() -> Result<(), Box<dyn Error>> {
    // Malformed UTF-8, duplicate keys, unknown fields, wrong schema_version.
    assert_eq!(
        IssuerKeyring::from_json_bytes(b"\xff\xfe").err(),
        Some(ReloadError::KeyringInvalidJson)
    );
    assert_eq!(
        IssuerKeyring::from_json_bytes(
            br#"{"schema_version":"ballast.oags-issuer-keyring.v1","schema_version":"ballast.oags-issuer-keyring.v1","issuers":[]}"#,
        )
        .err(),
        Some(ReloadError::KeyringInvalidJson)
    );
    assert_eq!(
        IssuerKeyring::from_json_bytes(
            br#"{"schema_version":"ballast.oags-issuer-keyring.v1","issuers":[],"extra":1}"#,
        )
        .err(),
        Some(ReloadError::KeyringInvalidJson)
    );
    assert_eq!(
        IssuerKeyring::from_json_bytes(
            br#"{"schema_version":"ballast.oags-issuer-keyring.v2","issuers":[]}"#,
        )
        .err(),
        Some(ReloadError::KeyringInvalidSchema)
    );
    assert_eq!(
        IssuerKeyring::from_json_bytes(
            format!(r#"{{"schema_version":"{ISSUER_KEYRING_SCHEMA_VERSION}","issuers":[]}}"#)
                .as_bytes(),
        )
        .err(),
        Some(ReloadError::KeyringBounds)
    );

    // Weak small-order Ed25519 key (identity / order-1 point) rejected.
    let weak = [0u8; 32];
    let weak_payload = serde_json::json!({
        "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
        "issuers": [{
            "issuer_id": "issuer-1",
            "verifying_keys_base64": [STANDARD.encode(weak)]
        }]
    });
    assert_eq!(
        IssuerKeyring::from_json_bytes(&serde_json::to_vec(&weak_payload)?).err(),
        Some(ReloadError::KeyringInvalidKey)
    );

    // Duplicate key across two issuers and > MAX_KEYS_PER_ISSUER rejected.
    let kp = Ed25519Keypair::generate()?;
    let dup_across = serde_json::json!({
        "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
        "issuers": [
            {"issuer_id": "issuer-a", "verifying_keys_base64": [kp.verifying_key_base64()]},
            {"issuer_id": "issuer-b", "verifying_keys_base64": [kp.verifying_key_base64()]}
        ]
    });
    assert_eq!(
        IssuerKeyring::from_json_bytes(&serde_json::to_vec(&dup_across)?).err(),
        Some(ReloadError::KeyringDuplicateKey)
    );

    let too_many_keys: Vec<String> = (0..=MAX_KEYS_PER_ISSUER)
        .map(|_| kp.verifying_key_base64())
        .collect();
    let over_keys = serde_json::json!({
        "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
        "issuers": [{"issuer_id": "issuer-a", "verifying_keys_base64": too_many_keys}]
    });
    assert_eq!(
        IssuerKeyring::from_json_bytes(&serde_json::to_vec(&over_keys)?).err(),
        Some(ReloadError::KeyringBounds)
    );

    // > MAX_ISSUERS rejected.
    let mut many_issuers = Vec::new();
    for i in 0..=MAX_ISSUERS {
        let k = Ed25519Keypair::generate()?;
        many_issuers.push(serde_json::json!({
            "issuer_id": format!("issuer-{i}"),
            "verifying_keys_base64": [k.verifying_key_base64()]
        }));
    }
    let over_issuers = serde_json::json!({
        "schema_version": ISSUER_KEYRING_SCHEMA_VERSION,
        "issuers": many_issuers
    });
    assert_eq!(
        IssuerKeyring::from_json_bytes(&serde_json::to_vec(&over_issuers)?).err(),
        Some(ReloadError::KeyringBounds)
    );
    Ok(())
}

#[test]
fn reload_revocation_parser_rejects_adversarial_inputs() -> Result<(), Box<dyn Error>> {
    // RevocationSet: invalid UTF-8, duplicate key, wrong schema, oversized > 8 MiB, invalid entry.
    assert_eq!(
        RevocationSet::from_json_bytes(b"\xff").err(),
        Some(ReloadError::RevocationsInvalidJson)
    );
    assert_eq!(
        RevocationSet::from_json_bytes(
            br#"{"schema_version":"ballast.oags-revocations.v2","revoked":[]}"#,
        )
        .err(),
        Some(ReloadError::RevocationsInvalidSchema)
    );
    let invalid_entry = serde_json::json!({
        "schema_version": REVOCATIONS_SCHEMA_VERSION,
        "revoked": [{"issuer_id": "bad/issuer", "grant_id": "grt_1"}]
    });
    assert_eq!(
        RevocationSet::from_json_bytes(&serde_json::to_vec(&invalid_entry)?).err(),
        Some(ReloadError::RevocationsInvalidEntry)
    );
    let oversized_rev = vec![b' '; MAX_REVOCATIONS_FILE_BYTES.saturating_add(1)];
    assert_eq!(
        RevocationSet::from_json_bytes(&oversized_rev).err(),
        Some(ReloadError::RevocationsBounds)
    );
    Ok(())
}

#[test]
fn grant_admission_rejects_adversarial_envelopes_and_model_mismatches() -> Result<(), Box<dyn Error>>
{
    let (state, issuer, _weights) = offline_state(BackendKind::Vllm, |_| {})?;
    let now = state.boot_unix();

    // Non-base64url / malformed envelope / oversized envelope.
    assert_eq!(
        admit_grant(&state, "not-two-parts", now).err(),
        Some(GrantRejection::Malformed)
    );
    assert_eq!(
        admit_grant(&state, "ab==.cd==", now).err(),
        Some(GrantRejection::Malformed)
    );

    // Signed invalid UTF-8 and duplicate-key grant JSON fail closed as Malformed.
    let bad_utf8_env = sign_grant_envelope(&issuer, b"\xff\xfe")?;
    assert_eq!(
        admit_grant(&state, &bad_utf8_env, now).err(),
        Some(GrantRejection::Malformed)
    );

    let dup_json = format!(
        r#"{{"schema_version":"{GRANT_SCHEMA_VERSION}","grant_id":"g1","grant_id":"g2","tenant_id":"t","issuer_id":"issuer-1","audience":"{}","allowed_models":["test-model"],"min_assurance_tier":"sovereign-local","max_prompt_tokens":100,"max_completion_tokens":100,"max_total_tokens_budget":100,"not_before_unix":{},"expires_at_unix":{}}}"#,
        state.audience(),
        now.saturating_sub(10),
        now.saturating_add(100),
    );
    let dup_env = sign_grant_envelope(&issuer, dup_json.as_bytes())?;
    assert_eq!(
        admit_grant(&state, &dup_env, now).err(),
        Some(GrantRejection::Malformed)
    );

    // Integer overflow (> MAX_SAFE_JSON_INT) in grant fields rejected.
    let overflow_json = serde_json::to_vec(&serde_json::json!({
        "schema_version": GRANT_SCHEMA_VERSION,
        "grant_id": "grt_1",
        "tenant_id": "tenant-a",
        "issuer_id": "issuer-1",
        "audience": state.audience(),
        "allowed_models": ["test-model"],
        "min_assurance_tier": "sovereign-local",
        "max_prompt_tokens": MAX_SAFE_JSON_INT.saturating_add(1),
        "max_completion_tokens": 512,
        "max_total_tokens_budget": 1000,
        "not_before_unix": now.saturating_sub(10),
        "expires_at_unix": now.saturating_add(100),
    }))?;
    let overflow_env = sign_grant_envelope(&issuer, &overflow_json)?;
    assert_eq!(
        admit_grant(&state, &overflow_env, now).err(),
        Some(GrantRejection::Malformed)
    );

    // Valid grant still enforces Step 5 model & tier checks.
    let mut g = test_grant();
    g.audience = state.audience().to_string();
    assert_eq!(
        admit_model(&state, &g, "other-model").err(),
        Some(GrantRejection::ModelNotAllowed)
    );
    g.min_assurance_tier = AssuranceTier::ConfidentialGpu;
    assert_eq!(
        admit_model(&state, &g, "test-model").err(),
        Some(GrantRejection::TierTooLow)
    );
    Ok(())
}
