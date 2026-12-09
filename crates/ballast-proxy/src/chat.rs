// SPDX-License-Identifier: Apache-2.0

//! Chat request planning: token bounds, upstream field allowlist, backend cache isolation,
//! and sanitization of non-streaming completions.

use crate::json_guard::ZeroizingValue;
use crate::route::{Plan, Route, Shape};
use crate::ProxyError;
use ballast_core::schema::{
    parse_json_no_duplicate_keys, ChatCompletionRequestV1, ChatMessageRole, OagsInferenceGrantV1,
    ResponseFormatV1, StreamOptionsV1,
};

/// Maximum serialized byte size of an inbound `response_format` object (32 KiB).
const MAX_RESPONSE_FORMAT_BYTES: usize = 32 * 1024;
/// Maximum JSON nesting depth allowed inside `response_format.json_schema.schema`.
const MAX_RESPONSE_FORMAT_DEPTH: usize = 16;
/// Maximum byte length of `response_format.json_schema.name`.
const MAX_SCHEMA_NAME_BYTES: usize = 64;
use ballast_core::{backend_isolation_mode, BackendIsolationMode, BackendKind};
use ballast_crypto::keys::{derive_cache_salt, BootSecret};
use serde_json::{json, Map, Value};

/// Conservative token overhead terms for the prompt upper bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PromptLimits {
    pub(crate) per_message: u64,
    pub(crate) fixed: u64,
    /// Largest total UTF-8 prompt size accepted on any route.
    pub(crate) max_prompt_bytes: usize,
}

/// Token usage reported by a trusted upstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UpstreamUsage {
    pub(crate) prompt_tokens: u64,
    pub(crate) completion_tokens: u64,
}

/// Reasons a request is refused before dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanRejection {
    Invalid(&'static str),
}

/// Validates the chat request against the grant and builds the upstream field map.
///
/// `max_tokens` and `max_completion_tokens` are both treated as caps. The smaller value wins.
/// The grant cap applies when neither is set. The output always carries an injected `max_tokens`.
///
/// # Errors
/// Returns [`PlanRejection::Invalid`] for an empty message list, a zero cap, a non-finite
/// sampling value, or a prompt bound that exceeds the grant.
pub(crate) fn plan_chat(
    req: ChatCompletionRequestV1,
    grant: &OagsInferenceGrantV1,
    limits: PromptLimits,
) -> Result<Plan, PlanRejection> {
    let requested = match (req.max_tokens, req.max_completion_tokens) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let effective = effective_max_tokens(requested, grant)?;
    if req.messages.is_empty() {
        return Err(PlanRejection::Invalid("messages must not be empty"));
    }
    let (response_format_value, response_format_bytes) = match req.response_format.as_ref() {
        Some(rf) => {
            let (val, len) = validate_response_format(rf)?;
            (Some(val), len)
        }
        None => (None, 0),
    };
    let content_bytes: usize = req.messages.iter().fold(response_format_bytes, |acc, m| {
        acc.saturating_add(m.content.len())
    });
    if content_bytes > limits.max_prompt_bytes {
        return Err(PlanRejection::Invalid("prompt exceeds the byte limit"));
    }
    let prompt_bound = prompt_upper_bound(&req, response_format_bytes, limits)
        .filter(|bound| *bound <= grant.max_prompt_tokens)
        .ok_or(PlanRejection::Invalid("prompt exceeds grant prompt budget"))?;
    let reserved = prompt_bound
        .checked_add(effective)
        .ok_or(PlanRejection::Invalid("reservation overflows"))?;

    let stream = req.stream.unwrap_or(false);
    let include_usage = client_includes_usage(req.stream_options);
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
    if let Some(seed) = req.seed {
        fields.insert("seed".to_string(), Value::from(seed));
    }
    if let Some(response_format) = response_format_value {
        fields.insert("response_format".to_string(), response_format);
    }
    if let Some(stop) = req.stop {
        fields.insert(
            "stop".to_string(),
            Value::Array(stop.into_iter().map(Value::String).collect()),
        );
    }
    Ok(Plan {
        route: Route::Chat,
        stream,
        reserved,
        fields,
        shape: Shape::Chat,
        include_usage,
    })
}

/// Returns the output cap a request may use, clamped to the grant. A zero cap is refused.
///
/// # Errors
/// Returns [`PlanRejection::Invalid`] when the requested cap is zero.
pub(crate) fn effective_max_tokens(
    requested: Option<u64>,
    grant: &OagsInferenceGrantV1,
) -> Result<u64, PlanRejection> {
    if requested == Some(0) {
        return Err(PlanRejection::Invalid(
            "token cap must be greater than zero",
        ));
    }
    Ok(requested
        .unwrap_or(grant.max_completion_tokens)
        .min(grant.max_completion_tokens))
}

/// Returns `true` unless the client explicitly declined usage with `include_usage: false`.
pub(crate) fn client_includes_usage(options: Option<StreamOptionsV1>) -> bool {
    options.and_then(|o| o.include_usage) != Some(false)
}

struct BoundedByteCounter {
    count: usize,
    limit: usize,
}

impl std::io::Write for BoundedByteCounter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let next = self.count.saturating_add(buf.len());
        if next > self.limit {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "limit exceeded",
            ));
        }
        self.count = next;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn validate_response_format(rf: &ResponseFormatV1) -> Result<(Value, usize), PlanRejection> {
    // Enforce the byte limit first without allocating a plaintext buffer.
    let mut counter = BoundedByteCounter {
        count: 0,
        limit: MAX_RESPONSE_FORMAT_BYTES,
    };
    serde_json::to_writer(&mut counter, rf)
        .map_err(|_| PlanRejection::Invalid("response_format exceeds byte limit"))?;
    let serialized_len = counter.count;

    if let ResponseFormatV1::JsonSchema { json_schema } = rf {
        if json_schema.name.is_empty()
            || json_schema.name.len() > MAX_SCHEMA_NAME_BYTES
            || !json_schema
                .name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(PlanRejection::Invalid("invalid json_schema name"));
        }
        if !json_schema.schema.is_object() {
            return Err(PlanRejection::Invalid(
                "json_schema.schema must be a JSON object",
            ));
        }
        check_json_depth(&json_schema.schema, MAX_RESPONSE_FORMAT_DEPTH)?;
    }
    let value = serde_json::to_value(rf)
        .map_err(|_| PlanRejection::Invalid("response_format serialization failed"))?;
    Ok((value, serialized_len))
}

fn check_json_depth(root: &Value, max_depth: usize) -> Result<(), PlanRejection> {
    let mut stack: Vec<(&Value, usize)> = vec![(root, 1)];
    while let Some((node, depth)) = stack.pop() {
        if depth > max_depth {
            return Err(PlanRejection::Invalid(
                "response_format json_schema exceeds nesting limit",
            ));
        }
        let next_depth = depth.saturating_add(1);
        match node {
            Value::Array(items) => {
                for item in items {
                    stack.push((item, next_depth));
                }
            }
            Value::Object(map) => {
                for val in map.values() {
                    stack.push((val, next_depth));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn prompt_upper_bound(
    req: &ChatCompletionRequestV1,
    extra_bytes: usize,
    limits: PromptLimits,
) -> Option<u64> {
    let mut content_bytes: u64 = u64::try_from(extra_bytes).ok()?;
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

pub(crate) fn finite_number(value: f64) -> Result<Value, PlanRejection> {
    serde_json::Number::from_f64(value)
        .map(Value::Number)
        .ok_or(PlanRejection::Invalid("sampling value must be finite"))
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
pub(crate) struct SanitizedBody {
    pub(crate) body: Vec<u8>,
    pub(crate) usage: Option<UpstreamUsage>,
}

/// Marker for a body that must be replaced with a sanitized upstream error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SanitizeRejection;

/// Rebuilds a non-streaming chat completion from the allowlisted `OpenAI` fields only.
///
/// # Errors
/// Returns [`SanitizeRejection`] when the body is not strict JSON, is an error object, or
/// has the wrong shape.
pub(crate) fn sanitize_completion(bytes: &[u8]) -> Result<SanitizedBody, SanitizeRejection> {
    let value = ZeroizingValue(
        parse_json_no_duplicate_keys::<Value>(bytes).map_err(|_| SanitizeRejection)?,
    );
    let object = value.as_object().ok_or(SanitizeRejection)?;
    if object.contains_key("error") {
        return Err(SanitizeRejection);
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
        .ok_or(SanitizeRejection)?;
    let sanitized_choices: Vec<Value> =
        choices.iter().filter_map(sanitize_message_choice).collect();
    out.insert("choices".to_string(), Value::Array(sanitized_choices));
    let usage = object.get("usage").and_then(usage_from);
    if let Some(found) = usage {
        out.insert("usage".to_string(), usage_json(found));
    }
    let out = ZeroizingValue(Value::Object(out));
    let body = serde_json::to_vec(&out.0).map_err(|_| SanitizeRejection)?;
    Ok(SanitizedBody { body, usage })
}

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

pub(crate) fn copy_string(source: &Map<String, Value>, key: &str, out: &mut Map<String, Value>) {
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
            seed: None,
            response_format: None,
            stream: None,
            stream_options: None,
            stop: None,
            cache_salt: Some("client-chosen".to_string()),
        }
    }

    const LIMITS: PromptLimits = PromptLimits {
        per_message: 16,
        fixed: 64,
        max_prompt_bytes: 1 << 20,
    };

    #[test]
    fn token_cap_is_clamped_to_grant_and_always_injected() -> Result<(), PlanRejection> {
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
    fn smaller_of_the_two_caps_wins() -> Result<(), PlanRejection> {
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
    fn include_usage_is_injected_only_for_streams() -> Result<(), PlanRejection> {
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
    fn completion_sanitizer_drops_extra_fields_and_reads_usage() -> Result<(), SanitizeRejection> {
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

    #[test]
    fn response_format_and_seed_are_validated_and_forwarded() -> Result<(), PlanRejection> {
        use ballast_core::schema::{JsonSchemaSpecV1, ResponseFormatV1};

        let mut req = request("return sql");
        req.seed = Some(42);
        req.response_format = Some(ResponseFormatV1::JsonSchema {
            json_schema: JsonSchemaSpecV1 {
                name: "sql_result_v1".to_string(),
                description: Some("SQL query output".to_string()),
                schema: json!({
                    "type": "object",
                    "properties": { "sql": { "type": "string" } },
                    "required": ["sql"]
                }),
                strict: Some(true),
            },
        });
        let plan = plan_chat(req, &grant(), LIMITS)?;
        assert_eq!(plan.fields.get("seed"), Some(&json!(42)));
        assert_eq!(
            plan.fields
                .get("response_format")
                .and_then(|v| v.get("type")),
            Some(&json!("json_schema"))
        );

        let mut bad_name = request("hi");
        bad_name.response_format = Some(ResponseFormatV1::JsonSchema {
            json_schema: JsonSchemaSpecV1 {
                name: "bad name!".to_string(),
                description: None,
                schema: json!({ "type": "object" }),
                strict: None,
            },
        });
        assert!(plan_chat(bad_name, &grant(), LIMITS).is_err());

        let mut non_obj = request("hi");
        non_obj.response_format = Some(ResponseFormatV1::JsonSchema {
            json_schema: JsonSchemaSpecV1 {
                name: "ok_name".to_string(),
                description: None,
                schema: json!(["not-an-object"]),
                strict: None,
            },
        });
        assert!(plan_chat(non_obj, &grant(), LIMITS).is_err());

        let mut deep = json!({ "type": "string" });
        for _ in 0..20 {
            deep = json!({ "nested": deep });
        }
        let mut too_deep = request("hi");
        too_deep.response_format = Some(ResponseFormatV1::JsonSchema {
            json_schema: JsonSchemaSpecV1 {
                name: "deep_schema".to_string(),
                description: None,
                schema: deep,
                strict: None,
            },
        });
        assert!(plan_chat(too_deep, &grant(), LIMITS).is_err());

        // Text and json_object modes must reject unknown extra fields fail-closed.
        assert!(
            parse_json_no_duplicate_keys::<ResponseFormatV1>(br#"{"type":"text","extra":1}"#)
                .is_err()
        );
        assert!(parse_json_no_duplicate_keys::<ResponseFormatV1>(
            br#"{"type":"json_object","extra":1}"#
        )
        .is_err());
        assert!(parse_json_no_duplicate_keys::<ResponseFormatV1>(br#"{"type":"text"}"#).is_ok());
        assert!(
            parse_json_no_duplicate_keys::<ResponseFormatV1>(br#"{"type":"json_object"}"#).is_ok()
        );

        Ok(())
    }
}
