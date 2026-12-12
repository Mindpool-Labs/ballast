// SPDX-License-Identifier: Apache-2.0

//! Chat request planning: token bounds, upstream field allowlist, backend cache isolation,
//! and sanitization of non-streaming completions.

use crate::json_guard::ZeroizingValue;
use crate::route::{Plan, Route, Shape};
use crate::ProxyError;
use ballast_core::schema::{
    parse_json_no_duplicate_keys, ChatCompletionRequestV1, ChatMessage, ChatMessageRole,
    OagsInferenceGrantV1, ResponseFormatV1, StreamOptionsV1, ToolChoiceV1, ToolDefinitionV1,
};

/// Maximum serialized byte size of an inbound `response_format` or `text.format` object (32 KiB).
pub(crate) const MAX_RESPONSE_FORMAT_BYTES: usize = 32 * 1024;
/// Maximum JSON nesting depth allowed inside schemas and tool parameters.
pub(crate) const MAX_RESPONSE_FORMAT_DEPTH: usize = 16;
/// Maximum byte length of schema names and tool function names.
const MAX_SCHEMA_NAME_BYTES: usize = 64;
/// Maximum number of tool definitions accepted per request.
pub(crate) const MAX_TOOLS_COUNT: usize = 64;
/// Maximum serialized byte size of the `tools` array (128 KiB).
pub(crate) const MAX_TOOLS_BYTES: usize = 128 * 1024;
/// Maximum number of `tool_calls` allowed on one inbound assistant message.
const MAX_TOOL_CALLS_PER_MESSAGE: usize = 32;
/// Maximum byte length of a `tool_call_id`, `call_id`, or `tool_calls[].id`.
pub(crate) const MAX_TOOL_CALL_ID_BYTES: usize = 128;
/// Maximum number of tool calls retained when sanitizing an upstream response.
pub(crate) const MAX_SANITIZED_TOOL_CALLS: usize = 64;
use ballast_core::schema::{ChatContentPartV1, ChatContentV1};
use ballast_core::{backend_isolation_mode, BackendIsolationMode, BackendKind};
use ballast_crypto::keys::{derive_cache_salt, BootSecret};
use serde_json::{json, Map, Value};
use zeroize::Zeroizing;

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
#[allow(clippy::too_many_lines)]
pub(crate) fn plan_chat(
    req: ChatCompletionRequestV1,
    grant: &OagsInferenceGrantV1,
    limits: PromptLimits,
) -> Result<Plan, PlanRejection> {
    let requested = match (req.max_tokens, req.max_completion_tokens) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    if req.reasoning_effort.is_some() && requested.is_none() {
        return Err(PlanRejection::Invalid("reasoning_requires_token_limit"));
    }
    let effective = effective_max_tokens(requested, grant)?;
    let mut images = crate::images::Images::default();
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
    let (tools_value, tools_bytes) = match req.tools.as_deref() {
        Some(tools) => {
            let (val, len) = validate_tools(tools)?;
            (Some(val), len)
        }
        None => (None, 0),
    };
    let (tool_choice_value, tool_choice_bytes) = match req.tool_choice.as_ref() {
        Some(choice) => {
            let (val, len) = validate_tool_choice(choice, req.tools.as_deref())?;
            (Some(val), len)
        }
        None => (None, 0),
    };
    let allowed_tools = compute_allowed_tools(req.tools.as_deref(), req.tool_choice.as_ref());
    if req.parallel_tool_calls.is_some()
        && req
            .tools
            .as_deref()
            .is_none_or(<[ToolDefinitionV1]>::is_empty)
    {
        return Err(PlanRejection::Invalid(
            "parallel_tool_calls requires non-empty tools",
        ));
    }

    let mut sanitized_messages = Vec::with_capacity(req.messages.len());
    let mut message_bytes: usize = 0;
    let mut framing_units: usize = req.messages.len();
    for msg in &req.messages {
        let (msg_val, msg_len, msg_calls) = validate_and_serialize_message(msg, &mut images)?;
        message_bytes = message_bytes.saturating_add(msg_len);
        framing_units = framing_units.saturating_add(msg_calls);
        sanitized_messages.push(msg_val);
    }
    if let Some(tools) = req.tools.as_deref() {
        framing_units = framing_units.saturating_add(tools.len());
    }

    let extra_bytes = response_format_bytes
        .saturating_add(tools_bytes)
        .saturating_add(tool_choice_bytes);
    let content_bytes = message_bytes.saturating_add(extra_bytes);
    if content_bytes > limits.max_prompt_bytes {
        return Err(PlanRejection::Invalid("prompt exceeds the byte limit"));
    }
    let prompt_bound = prompt_upper_bound(framing_units, content_bytes, limits)
        .and_then(|n| n.checked_add(images.tokens))
        .filter(|bound| *bound <= grant.max_prompt_tokens)
        .ok_or(PlanRejection::Invalid("prompt exceeds grant prompt budget"))?;
    let effective = effective.min(grant.max_total_tokens_budget.saturating_sub(prompt_bound));
    if effective == 0 {
        return Err(PlanRejection::Invalid("grant exhausted"));
    }
    let reserved = prompt_bound
        .checked_add(effective)
        .ok_or(PlanRejection::Invalid("reservation overflows"))?;

    let stream = req.stream.unwrap_or(false);
    let include_usage = client_includes_usage(req.stream_options);
    let mut fields = Map::new();
    fields.insert("model".to_string(), Value::String(req.model.clone()));
    if let Some(e) = req.reasoning_effort {
        fields.insert("reasoning_effort".into(), json!(e));
    }
    fields.insert("messages".to_string(), Value::Array(sanitized_messages));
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
    if let Some(tools) = tools_value {
        fields.insert("tools".to_string(), tools);
    }
    if let Some(tool_choice) = tool_choice_value {
        fields.insert("tool_choice".to_string(), tool_choice);
    }
    if let Some(parallel) = req.parallel_tool_calls {
        fields.insert("parallel_tool_calls".to_string(), Value::Bool(parallel));
    }
    if let Some(stop) = req.stop {
        fields.insert(
            "stop".to_string(),
            Value::Array(stop.into_iter().map(Value::String).collect()),
        );
    }
    Ok(Plan {
        route: Route::Chat,
        model: req.model,
        adapter_manifest_sha256: None,
        stream,
        reserved,
        fields: crate::route::UpstreamFields(fields),
        multimodal: images.tokens != 0,
        shape: Shape::Chat,
        include_usage,
        allowed_tools,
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

pub(crate) struct BoundedByteCounter {
    pub(crate) count: usize,
    pub(crate) limit: usize,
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

pub(crate) fn check_json_depth(root: &Value, max_depth: usize) -> Result<(), PlanRejection> {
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

pub(crate) fn is_valid_tool_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_SCHEMA_NAME_BYTES
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub(crate) fn is_valid_tool_call_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_TOOL_CALL_ID_BYTES
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':'))
}

fn validate_tools(tools: &[ToolDefinitionV1]) -> Result<(Value, usize), PlanRejection> {
    if tools.is_empty() || tools.len() > MAX_TOOLS_COUNT {
        return Err(PlanRejection::Invalid(
            "tools must contain 1 to 64 definitions",
        ));
    }
    let mut counter = BoundedByteCounter {
        count: 0,
        limit: MAX_TOOLS_BYTES,
    };
    serde_json::to_writer(&mut counter, tools)
        .map_err(|_| PlanRejection::Invalid("tools exceeds byte limit"))?;
    let serialized_len = counter.count;

    for tool in tools {
        if !is_valid_tool_name(&tool.function.name) {
            return Err(PlanRejection::Invalid("invalid tool function name"));
        }
        if let Some(params) = tool.function.parameters.as_ref() {
            if !params.is_object() {
                return Err(PlanRejection::Invalid(
                    "tool function.parameters must be a JSON object",
                ));
            }
            check_json_depth(params, MAX_RESPONSE_FORMAT_DEPTH)?;
        }
    }
    let value = serde_json::to_value(tools)
        .map_err(|_| PlanRejection::Invalid("tools serialization failed"))?;
    Ok((value, serialized_len))
}

fn validate_tool_choice(
    choice: &ToolChoiceV1,
    tools: Option<&[ToolDefinitionV1]>,
) -> Result<(Value, usize), PlanRejection> {
    let Some(tools) = tools.filter(|t| !t.is_empty()) else {
        return Err(PlanRejection::Invalid(
            "tool_choice requires non-empty tools",
        ));
    };
    if let ToolChoiceV1::Named(named) = choice {
        if !is_valid_tool_name(&named.function.name) {
            return Err(PlanRejection::Invalid("invalid tool_choice function name"));
        }
        if !tools.iter().any(|t| t.function.name == named.function.name) {
            return Err(PlanRejection::Invalid(
                "tool_choice function name is not declared in tools",
            ));
        }
    }
    let mut counter = BoundedByteCounter {
        count: 0,
        limit: 512,
    };
    serde_json::to_writer(&mut counter, choice)
        .map_err(|_| PlanRejection::Invalid("tool_choice exceeds byte limit"))?;
    let val = serde_json::to_value(choice)
        .map_err(|_| PlanRejection::Invalid("tool_choice serialization failed"))?;
    Ok((val, counter.count))
}

fn compute_allowed_tools(
    tools: Option<&[ToolDefinitionV1]>,
    choice: Option<&ToolChoiceV1>,
) -> Vec<String> {
    use ballast_core::schema::ToolChoiceModeV1;
    let Some(tools) = tools.filter(|t| !t.is_empty()) else {
        return Vec::new();
    };
    match choice {
        Some(ToolChoiceV1::Mode(ToolChoiceModeV1::None)) => Vec::new(),
        Some(ToolChoiceV1::Named(named)) => vec![named.function.name.clone()],
        _ => tools.iter().map(|t| t.function.name.clone()).collect(),
    }
}

fn validate_and_serialize_message(
    msg: &ChatMessage,
    images: &mut crate::images::Images,
) -> Result<(Value, usize, usize), PlanRejection> {
    let mut bytes: usize = 0;
    if let Some(name) = msg.name.as_deref() {
        if !is_valid_tool_name(name) {
            return Err(PlanRejection::Invalid("invalid message name"));
        }
        bytes = bytes.saturating_add(name.len());
    }
    match msg.role {
        ChatMessageRole::System | ChatMessageRole::User => {
            if msg.content.is_none() || msg.tool_call_id.is_some() || msg.tool_calls.is_some() {
                return Err(PlanRejection::Invalid(
                    "system/user messages require content and disallow tool fields",
                ));
            }
        }
        ChatMessageRole::Tool => {
            let Some(id) = msg.tool_call_id.as_deref() else {
                return Err(PlanRejection::Invalid("tool messages require tool_call_id"));
            };
            if !is_valid_tool_call_id(id) || msg.content.is_none() || msg.tool_calls.is_some() {
                return Err(PlanRejection::Invalid("invalid tool message fields"));
            }
            bytes = bytes.saturating_add(id.len());
        }
        ChatMessageRole::Assistant => {
            if msg.tool_call_id.is_some() {
                return Err(PlanRejection::Invalid(
                    "assistant messages cannot carry tool_call_id",
                ));
            }
            let has_calls = msg.tool_calls.as_ref().is_some_and(|c| !c.is_empty());
            if msg.content.is_none() && !has_calls {
                return Err(PlanRejection::Invalid(
                    "assistant messages require content or non-empty tool_calls",
                ));
            }
            if let Some(calls) = msg.tool_calls.as_ref() {
                if calls.len() > MAX_TOOL_CALLS_PER_MESSAGE {
                    return Err(PlanRejection::Invalid("too many tool_calls in message"));
                }
                for call in calls {
                    if !is_valid_tool_call_id(&call.id) || !is_valid_tool_name(&call.function.name)
                    {
                        return Err(PlanRejection::Invalid("invalid assistant tool_call"));
                    }
                    bytes = bytes
                        .saturating_add(call.id.len())
                        .saturating_add(call.function.name.len())
                        .saturating_add(call.function.arguments.len());
                }
            }
        }
    }

    match &msg.content {
        Some(ChatContentV1::Parts(parts)) => {
            if parts.is_empty() || parts.len() > 64 {
                return Err(PlanRejection::Invalid("invalid parts"));
            }
            for p in parts {
                match p {
                    ChatContentPartV1::Text { text } => bytes = bytes.saturating_add(text.len()),
                    ChatContentPartV1::ImageUrl { image_url } => {
                        images.uri(&image_url.url, msg.role == ChatMessageRole::User)?;
                    }
                }
            }
        }
        Some(ChatContentV1::Text(text)) => bytes = bytes.saturating_add(text.len()),
        None => {}
    }
    let mut obj = Map::new();
    obj.insert("role".into(), json!(role_name(msg.role)));
    obj.insert(
        "content".into(),
        serde_json::to_value(&msg.content)
            .map_err(|_| PlanRejection::Invalid("invalid content"))?,
    );
    if let Some(id) = msg.tool_call_id.as_deref() {
        obj.insert("tool_call_id".to_string(), Value::String(id.to_string()));
    }
    if let Some(name) = msg.name.as_deref() {
        obj.insert("name".to_string(), Value::String(name.to_string()));
    }
    if let Some(calls) = msg.tool_calls.as_ref() {
        let calls_val = serde_json::to_value(calls)
            .map_err(|_| PlanRejection::Invalid("tool_calls serialization failed"))?;
        obj.insert("tool_calls".to_string(), calls_val);
    }
    let call_count = msg.tool_calls.as_ref().map_or(0, Vec::len);
    Ok((Value::Object(obj), bytes, call_count))
}

pub(crate) fn prompt_upper_bound(
    message_count: usize,
    total_content_bytes: usize,
    limits: PromptLimits,
) -> Option<u64> {
    let content_bytes = u64::try_from(total_content_bytes).ok()?;
    let count = u64::try_from(message_count).ok()?;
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
        ChatMessageRole::Tool => "tool",
    }
}

/// Applies the backend's cache isolation to the upstream field map.
///
/// * `vllm` receives a server-derived HMAC `cache_salt` over `tenant_id || "\0" || resolved_model_id`.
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
    resolved_model_id: &str,
) -> Result<(), ProxyError> {
    match backend_isolation_mode(backend) {
        BackendIsolationMode::HmacCacheSalt => {
            let mut salt_input = Zeroizing::new(String::with_capacity(
                tenant_id
                    .len()
                    .saturating_add(1)
                    .saturating_add(resolved_model_id.len()),
            ));
            salt_input.push_str(tenant_id);
            salt_input.push('\0');
            salt_input.push_str(resolved_model_id);
            let salt = derive_cache_salt(boot, &salt_input)?;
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
pub(crate) fn sanitize_completion(
    bytes: &[u8],
    allowed_tools: &[String],
) -> Result<SanitizedBody, SanitizeRejection> {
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
    let mut sanitized_choices = Vec::with_capacity(choices.len());
    for choice in choices {
        sanitized_choices.push(sanitize_message_choice(choice, allowed_tools)?);
    }
    out.insert("choices".to_string(), Value::Array(sanitized_choices));
    let usage = object.get("usage").and_then(usage_from);
    if let Some(found) = usage {
        out.insert("usage".to_string(), detailed_usage(object, found)?);
    }
    let out = ZeroizingValue(Value::Object(out));
    let body = serde_json::to_vec(&out.0).map_err(|_| SanitizeRejection)?;
    Ok(SanitizedBody { body, usage })
}

fn sanitize_message_choice(
    choice: &Value,
    allowed_tools: &[String],
) -> Result<Value, SanitizeRejection> {
    let obj = choice.as_object().ok_or(SanitizeRejection)?;
    let index = obj.get("index").and_then(Value::as_u64).unwrap_or(0);
    let message = obj.get("message").and_then(Value::as_object);
    let role = message.and_then(|m| m.get("role")).and_then(Value::as_str);
    let content = message
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str);
    let mut msg_out = Map::new();
    msg_out.insert(
        "role".to_string(),
        role.map_or(Value::Null, |r| Value::String(r.to_string())),
    );
    msg_out.insert(
        "content".to_string(),
        content.map_or(Value::Null, |c| Value::String(c.to_string())),
    );
    if let Some(msg) = message {
        copy_string(msg, "reasoning_content", &mut msg_out);
    }
    if let Some(raw_calls) = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
    {
        if !raw_calls.is_empty() && allowed_tools.is_empty() {
            return Err(SanitizeRejection);
        }
        if raw_calls.len() > MAX_SANITIZED_TOOL_CALLS {
            return Err(SanitizeRejection);
        }
        let mut sanitized_calls = Vec::with_capacity(raw_calls.len());
        for raw_call in raw_calls {
            sanitized_calls.push(sanitize_tool_call(raw_call, allowed_tools)?);
        }
        if !sanitized_calls.is_empty() {
            msg_out.insert("tool_calls".to_string(), Value::Array(sanitized_calls));
        }
    }
    Ok(json!({
        "index": index,
        "message": Value::Object(msg_out),
        "finish_reason": obj.get("finish_reason").and_then(Value::as_str),
    }))
}

fn sanitize_tool_call(call: &Value, allowed_tools: &[String]) -> Result<Value, SanitizeRejection> {
    let obj = call.as_object().ok_or(SanitizeRejection)?;
    if obj.get("type").and_then(Value::as_str) != Some("function") {
        return Err(SanitizeRejection);
    }
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .ok_or(SanitizeRejection)?;
    let func = obj
        .get("function")
        .and_then(Value::as_object)
        .ok_or(SanitizeRejection)?;
    let name = func
        .get("name")
        .and_then(Value::as_str)
        .ok_or(SanitizeRejection)?;
    if !allowed_tools.iter().any(|allowed| allowed == name) {
        return Err(SanitizeRejection);
    }
    let arguments = func
        .get("arguments")
        .and_then(Value::as_str)
        .ok_or(SanitizeRejection)?;
    Ok(json!({
        "id": id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments,
        }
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

pub(crate) fn detailed_usage(
    obj: &Map<String, Value>,
    found: UpstreamUsage,
) -> Result<Value, SanitizeRejection> {
    let mut out = usage_json(found);
    if let Some(n) = obj
        .get("usage")
        .and_then(|v| v.pointer("/completion_tokens_details/reasoning_tokens"))
    {
        let tokens = n.as_u64().ok_or(SanitizeRejection)?;
        ballast_core::schema::check_safe_int("reasoning_tokens", tokens)
            .map_err(|_| SanitizeRejection)?;
        out.as_object_mut().ok_or(SanitizeRejection)?.insert(
            "completion_tokens_details".into(),
            json!({"reasoning_tokens":tokens}),
        );
    }
    Ok(out)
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
            reasoning_effort: None,
            model: "m".to_string(),
            messages: vec![ChatMessage {
                role: ChatMessageRole::User,
                content: Some(ballast_core::schema::ChatContentV1::Text(
                    content.to_string(),
                )),
                tool_call_id: None,
                tool_calls: None,
                name: None,
            }],
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            seed: None,
            response_format: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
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
    fn audit_prompt_limits_and_framing() -> Result<(), PlanRejection> {
        use crate::route::{parse_request, plan_request};
        let mut g = grant();
        g.max_prompt_tokens = 10000;
        let build = |route, value: &Value, max_prompt_bytes| {
            let parsed = parse_request(route, value.to_string().as_bytes())
                .ok_or(PlanRejection::Invalid("parse"))?;
            plan_request(
                parsed.request,
                &g,
                PromptLimits {
                    max_prompt_bytes,
                    ..LIMITS
                },
                None,
            )
        };
        let rerank = json!({"model":"m","query":"é","documents":vec!["x";256]});
        assert!(build(Route::Rerank, &rerank, 257).is_err());
        assert_eq!(
            build(Route::Rerank, &rerank, 258)?.reserved,
            256 * (3 + 16) + 64
        );
        let messages = json!({"model":"m","system":"é","max_tokens":5,"messages":[
            {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},
            {"role":"assistant","content":"c"}]});
        assert!(build(Route::Messages, &messages, 4).is_err());
        assert_eq!(
            build(Route::Messages, &messages, 5)?.reserved,
            5 + 4 * 16 + 64 + 5
        );
        Ok(())
    }

    #[test]
    fn inline_image_limits_and_reasoning_reserve() -> Result<(), PlanRejection> {
        use crate::route::{parse_request, plan_request};
        use base64::{engine::general_purpose::STANDARD, Engine as _};
        let data = STANDARD.encode(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\x08\0\0\0\x08\0");
        let url = format!("data:image/png;base64,{data}");
        let mut g = grant();
        g.max_prompt_tokens = 10000;
        g.max_completion_tokens = 5000;
        let chat = json!({"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"x"},{"type":"image_url","image_url":{"url":url,"detail":"low"}}]}],"reasoning_effort":"high","max_completion_tokens":1200});
        let responses = json!({"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":url}]}],"reasoning":{"effort":"medium"},"max_output_tokens":1200});
        let messages = json!({"model":"m","messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":data}}]}],"max_tokens":1200,"thinking":{"type":"enabled","budget_tokens":1024}});
        let build = |route, v: &Value| {
            let raw = v.to_string();
            let parsed =
                parse_request(route, raw.as_bytes()).ok_or(PlanRejection::Invalid("parse"))?;
            plan_request(parsed.request, &g, LIMITS, None)
        };
        for (route, value, extra) in [
            (Route::Chat, chat, 1),
            (Route::Responses, responses, 0),
            (Route::Messages, messages, 0),
        ] {
            let result = build(route, &value)?;
            assert_eq!(
                result.reserved,
                1200 + 80 + extra + 4_194_304_u64.div_ceil(784) + 256
            );
            let invalid = value.to_string().replace("user", "assistant");
            assert!(parse_request(route, invalid.as_bytes())
                .is_some_and(|r| plan_request(r.request, &g, LIMITS, None).is_err()));
        }
        let mut r = request("text");
        r.reasoning_effort = Some(ballast_core::schema::Effort::High);
        r.max_tokens = None;
        r.max_completion_tokens = None;
        assert!(matches!(
            plan_chat(r, &g, LIMITS),
            Err(PlanRejection::Invalid("reasoning_requires_token_limit"))
        ));
        Ok(())
    }
    #[test]
    fn reasoning_fields_are_sanitized() -> Result<(), SanitizeRejection> {
        let body=br#"{"choices":[{"message":{"role":"assistant","reasoning_content":"abc","hidden":true}}],"usage":{"prompt_tokens":3,"completion_tokens":8,"completion_tokens_details":{"reasoning_tokens":7,"unknown":true}}}"#;
        let clean = sanitize_completion(body, &[])?;
        let value: Value = serde_json::from_slice(&clean.body).map_err(|_| SanitizeRejection)?;
        assert_eq!(
            value.pointer("/choices/0/message/reasoning_content"),
            Some(&json!("abc"))
        );
        assert_eq!(
            value.pointer("/usage/completion_tokens_details"),
            Some(&json!({"reasoning_tokens":7}))
        );
        Ok(())
    }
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
        apply_backend_isolation(
            &mut vllm,
            BackendKind::Vllm,
            &boot,
            "tenant-a",
            "model-base",
        )?;
        let salt = vllm
            .get("cache_salt")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        assert_eq!(salt.len(), 64);

        let mut vllm_adapter = Map::new();
        apply_backend_isolation(
            &mut vllm_adapter,
            BackendKind::Vllm,
            &boot,
            "tenant-a",
            "lora-1",
        )?;
        let adapter_salt = vllm_adapter
            .get("cache_salt")
            .and_then(Value::as_str)
            .unwrap_or_default();
        assert_eq!(adapter_salt.len(), 64);
        assert_ne!(salt, adapter_salt);

        let mut llama = Map::new();
        apply_backend_isolation(
            &mut llama,
            BackendKind::LlamaCpp,
            &boot,
            "tenant-a",
            "model-base",
        )?;
        assert_eq!(llama.get("cache_prompt"), Some(&Value::Bool(false)));
        assert!(llama.get("cache_salt").is_none());

        for backend in [BackendKind::Sglang, BackendKind::Mlx] {
            let mut map = Map::new();
            apply_backend_isolation(&mut map, backend, &boot, "tenant-a", "model-base")?;
            assert_eq!(map.len(), 0);
        }
        Ok(())
    }

    #[test]
    fn completion_sanitizer_drops_extra_fields_and_reads_usage() -> Result<(), SanitizeRejection> {
        let raw = br#"{"id":"c","object":"chat.completion","created":7,"model":"m","system_fingerprint":"fp","choices":[{"index":0,"message":{"role":"assistant","content":"ok","refusal":null},"finish_reason":"stop","logprobs":{"x":1}}],"usage":{"prompt_tokens":4,"completion_tokens":2,"extra":1}}"#;
        let done = sanitize_completion(raw, &[])?;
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
        assert!(sanitize_completion(br#"{"error":{"message":"x"}}"#, &[]).is_err());
        assert!(sanitize_completion(br#"{"choices":[],"choices":[]}"#, &[]).is_err());
        assert!(sanitize_completion(br#"{"id":"no-choices"}"#, &[]).is_err());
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

    #[test]
    fn tool_calling_request_and_response_sanitization_are_fail_closed() -> Result<(), PlanRejection>
    {
        use ballast_core::schema::{
            ChatToolCallFunctionV1, ChatToolCallV1, ToolChoiceFunctionNameV1, ToolChoiceNamedV1,
            ToolChoiceV1, ToolDefinitionV1, ToolFunctionSpecV1, ToolTypeV1,
        };

        let mut req = request("query sales");
        req.messages.push(ChatMessage {
            role: ChatMessageRole::Assistant,
            content: None,
            tool_call_id: None,
            tool_calls: Some(vec![ChatToolCallV1 {
                id: "call_1".to_string(),
                kind: ToolTypeV1::Function,
                function: ChatToolCallFunctionV1 {
                    name: "run_sql".to_string(),
                    arguments: "{\"sql\":\"SELECT 1\"}".to_string(),
                },
            }]),
            name: None,
        });
        req.messages.push(ChatMessage {
            role: ChatMessageRole::Tool,
            content: Some(ballast_core::schema::ChatContentV1::Text(
                "{\"rows\":[[1]]}".to_string(),
            )),
            tool_call_id: Some("call_1".to_string()),
            tool_calls: None,
            name: Some("run_sql".to_string()),
        });
        req.tools = Some(vec![ToolDefinitionV1 {
            kind: ToolTypeV1::Function,
            function: ToolFunctionSpecV1 {
                name: "run_sql".to_string(),
                description: Some("Execute read-only SQL".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": { "sql": { "type": "string" } }
                })),
                strict: Some(true),
            },
        }]);
        req.tool_choice = Some(ToolChoiceV1::Named(ToolChoiceNamedV1 {
            kind: ToolTypeV1::Function,
            function: ToolChoiceFunctionNameV1 {
                name: "run_sql".to_string(),
            },
        }));
        req.parallel_tool_calls = Some(false);

        let plan = plan_chat(req.clone(), &grant(), LIMITS)?;
        assert!(plan.fields.get("tools").is_some());
        assert!(plan.fields.get("tool_choice").is_some());
        assert_eq!(plan.fields.get("parallel_tool_calls"), Some(&json!(false)));

        // Undeclared tool_choice must be rejected fail-closed.
        let mut bad_choice = req;
        bad_choice.tool_choice = Some(ToolChoiceV1::Named(ToolChoiceNamedV1 {
            kind: ToolTypeV1::Function,
            function: ToolChoiceFunctionNameV1 {
                name: "undeclared_fn".to_string(),
            },
        }));
        assert!(plan_chat(bad_choice, &grant(), LIMITS).is_err());

        // Response sanitizer retains allowlisted tool_calls and strips unknown fields.
        let upstream = br#"{"id":"c1","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_9","type":"function","extra":"drop","function":{"name":"run_sql","arguments":"{}","secret":"drop"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#;
        let sanitized = sanitize_completion(upstream, &["run_sql".to_string()])
            .map_err(|_| PlanRejection::Invalid("sanitize failed"))?;
        let text = String::from_utf8_lossy(&sanitized.body);
        assert!(text.contains("\"tool_calls\""));
        assert!(text.contains("\"call_9\""));
        assert!(!text.contains("\"extra\""));
        assert!(!text.contains("\"secret\""));

        // Undeclared tool calls (or tool_choice: none) must be rejected fail-closed.
        assert!(sanitize_completion(upstream, &[]).is_err());
        assert!(sanitize_completion(upstream, &["other_fn".to_string()]).is_err());
        Ok(())
    }

    #[test]
    fn golden_canonical_browser_tools_pass_ballast_tool_allowlist() -> Result<(), PlanRejection> {
        use ballast_core::schema::{ToolFunctionSpecV1, ToolTypeV1};

        let canonical_browser_tools: Vec<ToolDefinitionV1> = [
            (
                "browser_navigate",
                "Navigate to a reviewed https:// URL (GET only)",
                json!({ "type": "object", "properties": { "url": { "type": "string" } }, "required": ["url"], "additionalProperties": false }),
            ),
            (
                "browser_snapshot",
                "Capture bounded structured accessibility snapshot (<= 64 KiB)",
                json!({ "type": "object", "properties": { "include_hidden_count": { "type": "boolean" } }, "additionalProperties": false }),
            ),
            (
                "browser_screenshot",
                "Capture viewport PNG stored inside customer VPC volume",
                json!({ "type": "object", "properties": { "full_page": { "type": "boolean" } }, "additionalProperties": false }),
            ),
            (
                "browser_scroll",
                "Scroll the active viewport",
                json!({ "type": "object", "properties": { "delta_x": { "type": "integer" }, "delta_y": { "type": "integer" } }, "required": ["delta_x", "delta_y"], "additionalProperties": false }),
            ),
            (
                "browser_wait",
                "Wait up to 15 seconds",
                json!({ "type": "object", "properties": { "timeout_ms": { "type": "integer" } }, "required": ["timeout_ms"], "additionalProperties": false }),
            ),
            (
                "browser_click",
                "Page-local click interaction only",
                json!({ "type": "object", "properties": { "ref_id": { "type": "string" } }, "required": ["ref_id"], "additionalProperties": false }),
            ),
            (
                "browser_fill",
                "Fill non-secret plaintext field (fails closed on password/OTP)",
                json!({ "type": "object", "properties": { "ref_id": { "type": "string" }, "value": { "type": "string" } }, "required": ["ref_id", "value"], "additionalProperties": false }),
            ),
            (
                "browser_submit",
                "Typed mutating form/JSON submission requiring single-use hardware approval",
                json!({ "type": "object", "properties": { "intent_id": { "type": "string" }, "ref_id": { "type": "string" }, "expected_origin": { "type": "string" }, "expected_path": { "type": "string" }, "expected_method": { "type": "string" }, "expected_content_type": { "type": "string" }, "expected_field_keys": { "type": "array", "items": { "type": "string" } } }, "required": ["intent_id", "ref_id", "expected_origin", "expected_path", "expected_method", "expected_content_type", "expected_field_keys"], "additionalProperties": false }),
            ),
            (
                "browser_upload",
                "Typed single-file upload (<= 8 MiB) requiring single-use hardware approval",
                json!({ "type": "object", "properties": { "intent_id": { "type": "string" }, "ref_id": { "type": "string" }, "expected_origin": { "type": "string" }, "expected_path": { "type": "string" }, "file_name": { "type": "string" }, "content_type": { "type": "string" }, "file_sha256": { "type": "string" } }, "required": ["intent_id", "ref_id", "expected_origin", "expected_path", "file_name", "content_type", "file_sha256"], "additionalProperties": false }),
            ),
        ]
        .into_iter()
        .map(|(name, desc, params)| ToolDefinitionV1 {
            kind: ToolTypeV1::Function,
            function: ToolFunctionSpecV1 {
                name: name.to_owned(),
                description: Some(desc.to_owned()),
                parameters: Some(params),
                strict: Some(true),
            },
        })
        .collect();

        assert_eq!(canonical_browser_tools.len(), 9);
        let allowed_names: Vec<String> = canonical_browser_tools
            .iter()
            .map(|t| t.function.name.clone())
            .collect();

        let mut req = request("inspect tickets");
        req.tools = Some(canonical_browser_tools);
        req.parallel_tool_calls = Some(false);
        let mut browser_grant = grant();
        browser_grant.max_prompt_tokens = 4096;
        let plan = plan_chat(req, &browser_grant, LIMITS)?;
        assert!(plan.fields.get("tools").is_some());

        // Allowed browser_submit call passes sanitizer; undeclared browser_download fails closed.
        let ok_resp = br#"{"id":"c2","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"browser_submit","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#;
        assert!(sanitize_completion(ok_resp, &allowed_names).is_ok());

        let forbidden_resp = br#"{"id":"c3","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_2","type":"function","function":{"name":"browser_download","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#;
        assert!(sanitize_completion(forbidden_resp, &allowed_names).is_err());
        Ok(())
    }
}
