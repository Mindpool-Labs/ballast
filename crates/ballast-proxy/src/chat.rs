// SPDX-License-Identifier: Apache-2.0

//! Chat request planning: token bounds, upstream field allowlist, backend cache isolation,
//! and sanitization of non-streaming completions.

use crate::ProxyError;
use ballast_core::schema::{
    parse_json_no_duplicate_keys, ChatCompletionRequestV1, ChatMessageRole, OagsInferenceGrantV1,
};
use ballast_core::{backend_isolation_mode, BackendIsolationMode, BackendKind};
use ballast_crypto::keys::{derive_cache_salt, BootSecret};
use serde_json::{json, Map, Value};

/// Conservative token overhead terms for the prompt upper bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PromptLimits {
    pub(crate) per_message: u64,
    pub(crate) fixed: u64,
}

/// Token usage reported by a trusted upstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UpstreamUsage {
    pub(crate) prompt_tokens: u64,
    pub(crate) completion_tokens: u64,
}

/// Reasons a chat request is refused before dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChatRejection {
    Invalid(&'static str),
}

/// Validated, token-bounded plan for one chat request.
#[derive(Debug)]
pub(crate) struct ChatPlan {
    pub(crate) stream: bool,
    pub(crate) reserved: u64,
    pub(crate) fields: Map<String, Value>,
}

/// Validates the request against the grant and builds the upstream field map.
///
/// `max_tokens` and `max_completion_tokens` are both treated as caps. The smaller value wins.
/// The grant cap applies when neither is set. The output always carries an injected `max_tokens`.
///
/// # Errors
/// Returns [`ChatRejection::Invalid`] for an empty message list, a zero cap, a non-finite
/// sampling value, or a prompt bound that exceeds the grant.
pub(crate) fn plan_chat(
    req: ChatCompletionRequestV1,
    grant: &OagsInferenceGrantV1,
    limits: PromptLimits,
) -> Result<ChatPlan, ChatRejection> {
    let requested = match (req.max_tokens, req.max_completion_tokens) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    if requested == Some(0) {
        return Err(ChatRejection::Invalid(
            "token cap must be greater than zero",
        ));
    }
    let effective = requested
        .unwrap_or(grant.max_completion_tokens)
        .min(grant.max_completion_tokens);

    if req.messages.is_empty() {
        return Err(ChatRejection::Invalid("messages must not be empty"));
    }
    let prompt_bound = prompt_upper_bound(&req, limits)
        .filter(|bound| *bound <= grant.max_prompt_tokens)
        .ok_or(ChatRejection::Invalid("prompt exceeds grant prompt budget"))?;
    let reserved = prompt_bound
        .checked_add(effective)
        .ok_or(ChatRejection::Invalid("reservation overflows"))?;

    let stream = req.stream.unwrap_or(false);
    let mut fields = Map::new();
    fields.insert("model".to_string(), Value::String(req.model.clone()));
    fields.insert(
        "messages".to_string(),
        Value::Array(
            req.messages
                .iter()
                .map(|m| json!({ "role": role_name(m.role), "content": m.content }))
                .collect(),
        ),
    );
    fields.insert("max_tokens".to_string(), Value::from(effective));
    fields.insert("stream".to_string(), Value::Bool(stream));
    if stream {
        fields.insert(
            "stream_options".to_string(),
            json!({ "include_usage": true }),
        );
    }
    if let Some(value) = req.temperature {
        fields.insert("temperature".to_string(), finite_number(value)?);
    }
    if let Some(value) = req.top_p {
        fields.insert("top_p".to_string(), finite_number(value)?);
    }
    if let Some(stop) = req.stop {
        fields.insert(
            "stop".to_string(),
            Value::Array(stop.into_iter().map(Value::String).collect()),
        );
    }
    Ok(ChatPlan {
        stream,
        reserved,
        fields,
    })
}

fn prompt_upper_bound(req: &ChatCompletionRequestV1, limits: PromptLimits) -> Option<u64> {
    let mut content_bytes: u64 = 0;
    for message in &req.messages {
        let len = u64::try_from(message.content.len()).ok()?;
        content_bytes = content_bytes.checked_add(len)?;
    }
    let count = u64::try_from(req.messages.len()).ok()?;
    let per_message = count.checked_mul(limits.per_message)?;
    content_bytes
        .checked_add(per_message)?
        .checked_add(limits.fixed)
}

fn finite_number(value: f64) -> Result<Value, ChatRejection> {
    serde_json::Number::from_f64(value)
        .map(Value::Number)
        .ok_or(ChatRejection::Invalid("sampling value must be finite"))
}

const fn role_name(role: ChatMessageRole) -> &'static str {
    match role {
        ChatMessageRole::System => "system",
        ChatMessageRole::User => "user",
        ChatMessageRole::Assistant => "assistant",
    }
}

/// Applies the backend's cache isolation to the upstream field map.
///
/// * `vllm` receives a server-derived HMAC `cache_salt` for the tenant.
/// * `llama-cpp` receives `cache_prompt: false`.
/// * `sglang` and `mlx` rely on the single-tenant process lock, which the caller enforces.
///
/// # Errors
/// Returns [`ProxyError::Crypto`] when the salt derivation fails.
pub(crate) fn apply_backend_isolation(
    fields: &mut Map<String, Value>,
    backend: BackendKind,
    boot: &BootSecret,
    tenant_id: &str,
) -> Result<(), ProxyError> {
    match backend_isolation_mode(backend) {
        BackendIsolationMode::HmacCacheSalt => {
            let salt = derive_cache_salt(boot, tenant_id)?;
            fields.insert("cache_salt".to_string(), Value::String(salt));
        }
        BackendIsolationMode::DisablePromptCache => {
            fields.insert("cache_prompt".to_string(), Value::Bool(false));
        }
        BackendIsolationMode::SingleTenantProcessLock => {}
    }
    Ok(())
}

/// Sanitized non-streaming completion plus the trusted usage it reported.
#[derive(Debug)]
pub(crate) struct SanitizedCompletion {
    pub(crate) body: Vec<u8>,
    pub(crate) usage: Option<UpstreamUsage>,
}

/// Rebuilds a non-streaming completion from the allowlisted `OpenAI` fields only.
///
/// # Errors
/// Returns [`CompletionRejection`] when the body is not strict JSON, is an error object, or
/// has the wrong shape.
pub(crate) fn sanitize_completion(
    bytes: &[u8],
) -> Result<SanitizedCompletion, CompletionRejection> {
    let value: Value = parse_json_no_duplicate_keys(bytes).map_err(|_| CompletionRejection)?;
    let object = value.as_object().ok_or(CompletionRejection)?;
    if object.contains_key("error") {
        return Err(CompletionRejection);
    }
    let mut out = Map::new();
    copy_string(object, "id", &mut out);
    copy_string(object, "object", &mut out);
    copy_string(object, "model", &mut out);
    if let Some(created) = object.get("created").and_then(Value::as_u64) {
        out.insert("created".to_string(), Value::from(created));
    }
    let choices = object
        .get("choices")
        .and_then(Value::as_array)
        .ok_or(CompletionRejection)?;
    let sanitized_choices: Vec<Value> =
        choices.iter().filter_map(sanitize_message_choice).collect();
    out.insert("choices".to_string(), Value::Array(sanitized_choices));
    let usage = object.get("usage").and_then(usage_from);
    if let Some(found) = usage {
        out.insert("usage".to_string(), usage_json(found));
    }
    let body = serde_json::to_vec(&Value::Object(out)).map_err(|_| CompletionRejection)?;
    Ok(SanitizedCompletion { body, usage })
}

/// Marker for a completion body that must be replaced with a sanitized upstream error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompletionRejection;

fn sanitize_message_choice(choice: &Value) -> Option<Value> {
    let obj = choice.as_object()?;
    let index = obj.get("index").and_then(Value::as_u64).unwrap_or(0);
    let message = obj.get("message").and_then(Value::as_object);
    let role = message.and_then(|m| m.get("role")).and_then(Value::as_str);
    let content = message
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str);
    Some(json!({
        "index": index,
        "message": { "role": role, "content": content },
        "finish_reason": obj.get("finish_reason").and_then(Value::as_str),
    }))
}

pub(crate) fn usage_from(value: &Value) -> Option<UpstreamUsage> {
    let obj = value.as_object()?;
    Some(UpstreamUsage {
        prompt_tokens: obj.get("prompt_tokens").and_then(Value::as_u64)?,
        completion_tokens: obj.get("completion_tokens").and_then(Value::as_u64)?,
    })
}

pub(crate) fn usage_json(usage: UpstreamUsage) -> Value {
    json!({
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens.saturating_add(usage.completion_tokens),
    })
}

fn copy_string(source: &Map<String, Value>, key: &str, out: &mut Map<String, Value>) {
    if let Some(value) = source.get(key).and_then(Value::as_str) {
        out.insert(key.to_string(), Value::String(value.to_string()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ballast_core::schema::{
        ChatMessage, ChatMessageRole, OagsInferenceGrantV1, GRANT_SCHEMA_VERSION,
    };
    use ballast_core::AssuranceTier;

    fn grant() -> OagsInferenceGrantV1 {
        OagsInferenceGrantV1 {
            schema_version: GRANT_SCHEMA_VERSION.to_string(),
            grant_id: "grt_1".to_string(),
            tenant_id: "tenant-a".to_string(),
            issuer_id: "issuer-1".to_string(),
            audience: "a".repeat(64),
            allowed_models: vec!["m".to_string()],
            min_assurance_tier: AssuranceTier::SovereignLocal,
            max_prompt_tokens: 1000,
            max_completion_tokens: 512,
            max_total_tokens_budget: 100_000,
            not_before_unix: 1,
            expires_at_unix: 10,
        }
    }

    fn request(content: &str) -> ChatCompletionRequestV1 {
        ChatCompletionRequestV1 {
            model: "m".to_string(),
            messages: vec![ChatMessage {
                role: ChatMessageRole::User,
                content: content.to_string(),
            }],
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            stream: None,
            stop: None,
            cache_salt: Some("client-chosen".to_string()),
        }
    }

    const LIMITS: PromptLimits = PromptLimits {
        per_message: 16,
        fixed: 64,
    };

    #[test]
    fn token_cap_is_clamped_to_grant_and_always_injected() -> Result<(), ChatRejection> {
        let mut req = request("hello");
        req.max_tokens = Some(10_000);
        let plan = plan_chat(req, &grant(), LIMITS)?;
        assert_eq!(plan.fields.get("max_tokens"), Some(&Value::from(512u64)));
        assert_eq!(plan.reserved, 5 + 16 + 64 + 512);
        assert!(plan.fields.get("max_completion_tokens").is_none());
        assert!(
            plan.fields.get("cache_salt").is_none(),
            "client salt is stripped"
        );
        Ok(())
    }

    #[test]
    fn smaller_of_the_two_caps_wins() -> Result<(), ChatRejection> {
        let mut req = request("hello");
        req.max_tokens = Some(100);
        req.max_completion_tokens = Some(40);
        let plan = plan_chat(req, &grant(), LIMITS)?;
        assert_eq!(plan.fields.get("max_tokens"), Some(&Value::from(40u64)));
        Ok(())
    }

    #[test]
    fn zero_cap_and_empty_messages_are_refused() {
        let mut zero = request("hello");
        zero.max_tokens = Some(0);
        assert!(plan_chat(zero, &grant(), LIMITS).is_err());

        let mut empty = request("hello");
        empty.messages.clear();
        assert!(plan_chat(empty, &grant(), LIMITS).is_err());
    }

    #[test]
    fn prompt_over_grant_budget_is_refused() {
        let big = "x".repeat(2000);
        assert!(plan_chat(request(&big), &grant(), LIMITS).is_err());
    }

    #[test]
    fn include_usage_is_injected_only_for_streams() -> Result<(), ChatRejection> {
        let mut streaming = request("hello");
        streaming.stream = Some(true);
        let plan = plan_chat(streaming, &grant(), LIMITS)?;
        assert_eq!(
            plan.fields.get("stream_options"),
            Some(&json!({ "include_usage": true }))
        );

        let plan = plan_chat(request("hello"), &grant(), LIMITS)?;
        assert!(plan.fields.get("stream_options").is_none());
        Ok(())
    }

    #[test]
    fn backend_isolation_matches_the_matrix() -> Result<(), ProxyError> {
        let boot = BootSecret::generate()?;
        let mut vllm = Map::new();
        apply_backend_isolation(&mut vllm, BackendKind::Vllm, &boot, "tenant-a")?;
        let salt = vllm
            .get("cache_salt")
            .and_then(Value::as_str)
            .unwrap_or_default();
        assert_eq!(salt.len(), 64);

        let mut llama = Map::new();
        apply_backend_isolation(&mut llama, BackendKind::LlamaCpp, &boot, "tenant-a")?;
        assert_eq!(llama.get("cache_prompt"), Some(&Value::Bool(false)));
        assert!(llama.get("cache_salt").is_none());

        for backend in [BackendKind::Sglang, BackendKind::Mlx] {
            let mut map = Map::new();
            apply_backend_isolation(&mut map, backend, &boot, "tenant-a")?;
            assert!(map.is_empty());
        }
        Ok(())
    }

    #[test]
    fn completion_sanitizer_drops_extra_fields_and_reads_usage() -> Result<(), CompletionRejection>
    {
        let raw = br#"{"id":"c","object":"chat.completion","created":7,"model":"m","system_fingerprint":"fp","choices":[{"index":0,"message":{"role":"assistant","content":"ok","refusal":null},"finish_reason":"stop","logprobs":{"x":1}}],"usage":{"prompt_tokens":4,"completion_tokens":2,"extra":1}}"#;
        let done = sanitize_completion(raw)?;
        let text = String::from_utf8_lossy(&done.body).to_string();
        assert!(!text.contains("system_fingerprint"));
        assert!(!text.contains("logprobs"));
        assert!(!text.contains("refusal"));
        assert!(text.contains("\"content\":\"ok\""));
        assert_eq!(
            done.usage,
            Some(UpstreamUsage {
                prompt_tokens: 4,
                completion_tokens: 2
            })
        );
        Ok(())
    }

    #[test]
    fn completion_error_objects_and_duplicate_keys_are_refused() {
        assert!(sanitize_completion(br#"{"error":{"message":"x"}}"#).is_err());
        assert!(sanitize_completion(br#"{"choices":[],"choices":[]}"#).is_err());
        assert!(sanitize_completion(br#"{"id":"no-choices"}"#).is_err());
    }
}
