// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/responses` planning and response sanitizing.
//!
//! Validates inbound Responses API requests against the strict schema and OAGS grant bounds
//! before allocating upstream JSON copies, forces `"store": false` in every upstream payload so
//! backends never persist prompt or output state, and allowlists only assistant `output_text`
//! messages and declared `function_call` items on the way back out.

use crate::chat::{
    check_json_depth, effective_max_tokens, is_valid_tool_call_id, is_valid_tool_name,
    prompt_upper_bound, BoundedByteCounter, PlanRejection, PromptLimits, SanitizeRejection,
    SanitizedBody, UpstreamUsage, MAX_RESPONSE_FORMAT_BYTES, MAX_RESPONSE_FORMAT_DEPTH,
    MAX_SANITIZED_TOOL_CALLS, MAX_TOOLS_BYTES, MAX_TOOLS_COUNT, MAX_TOOL_CALL_ID_BYTES,
};
use crate::json_guard::ZeroizingValue;
use crate::route::{Plan, Route, Shape};
use ballast_core::schema::{
    parse_json_no_duplicate_keys, OagsInferenceGrantV1, ResponsesContentPartV1,
    ResponsesInputItemV1, ResponsesInputV1, ResponsesMessageContentV1, ResponsesMessageItemV1,
    ResponsesMessageRole, ResponsesRequestV1, ResponsesTextConfigV1, ResponsesTextFormatV1,
    ResponsesToolChoiceV1, ResponsesToolV1, ToolChoiceModeV1,
};
use serde_json::{json, Map, Value};
use std::collections::HashSet;

/// Maximum byte length of `model` and `id` strings on `/v1/responses`.
pub(crate) const MAX_IDENTIFIER_BYTES: usize = 256;
/// Maximum number of input items allowed in `ResponsesInputV1::Items`.
const MAX_INPUT_ITEMS: usize = 1024;
/// Maximum number of output items accepted from an upstream `/v1/responses` payload.
const MAX_OUTPUT_ITEMS: usize = 128;
/// Maximum byte length of a single sanitized `function_call.arguments` string (64 KiB).
pub(crate) const MAX_TOOL_ARGUMENTS_BYTES: usize = 64 * 1024;
/// Maximum serialized byte size of `tool_choice`.
const MAX_TOOL_CHOICE_BYTES: usize = 512;
/// Maximum JSON-safe unsigned integer (`2^53 - 1`).
pub(crate) const MAX_SAFE_INT: u64 = 9_007_199_254_740_991;

/// Validates a `/v1/responses` request against the OAGS grant and builds its upstream plan.
///
/// Server-side persistence (`store: true`) is rejected fail-closed. All structural, tool, schema,
/// and token budget validations execute before any owned JSON payload is constructed, and every
/// forwarded upstream payload explicitly carries `"store": false` and `"stream": <bool>`.
///
/// # Errors
/// Returns [`PlanRejection::Invalid`] on any schema bound, sampling range, tool, schema,
/// or grant token budget violation.
pub(crate) fn plan_responses(
    req: ResponsesRequestV1,
    grant: &OagsInferenceGrantV1,
    limits: PromptLimits,
) -> Result<Plan, PlanRejection> {
    if req.reasoning.is_some_and(|r| r.effort.is_some()) && req.max_output_tokens.is_none() {
        return Err(PlanRejection::Invalid("reasoning_requires_token_limit"));
    }
    let mut images = crate::images::Images::default();
    if req.store == Some(true) {
        return Err(PlanRejection::Invalid("store=true is forbidden"));
    }
    if req.model.is_empty() || req.model.len() > MAX_IDENTIFIER_BYTES {
        return Err(PlanRejection::Invalid("model must be 1 to 256 bytes"));
    }
    let effective = effective_max_tokens(req.max_output_tokens.map(u64::from), grant)?;

    validate_sampling(
        req.temperature,
        0.0..=2.0,
        "temperature must be within 0 to 2",
    )?;
    validate_sampling(req.top_p, 0.0..=1.0, "top_p must be within 0 to 1")?;

    let text_bytes = match req.text.as_ref() {
        Some(cfg) => validate_text_config(cfg)?,
        None => 0,
    };
    let tools_bytes = match req.tools.as_deref() {
        Some(tools) => validate_tools(tools)?,
        None => 0,
    };
    let tool_choice_bytes = match req.tool_choice.as_ref() {
        Some(choice) => validate_tool_choice(choice, req.tools.as_deref())?,
        None => 0,
    };
    if req.parallel_tool_calls.is_some()
        && req
            .tools
            .as_deref()
            .is_none_or(<[ResponsesToolV1]>::is_empty)
    {
        return Err(PlanRejection::Invalid(
            "parallel_tool_calls requires non-empty tools",
        ));
    }

    let (input_bytes, mut framing_units) = validate_input(&req.input, &mut images)?;
    let instructions_bytes = match req.instructions.as_deref() {
        Some(instructions) => {
            framing_units = framing_units.saturating_add(1);
            instructions.len()
        }
        None => 0,
    };
    if let Some(tools) = req.tools.as_deref() {
        framing_units = framing_units.saturating_add(tools.len());
    }

    let content_bytes = input_bytes
        .saturating_add(instructions_bytes)
        .saturating_add(tools_bytes)
        .saturating_add(tool_choice_bytes)
        .saturating_add(text_bytes);
    if content_bytes > limits.max_prompt_bytes {
        return Err(PlanRejection::Invalid("prompt exceeds the byte limit"));
    }
    let prompt_bound = prompt_upper_bound(framing_units, content_bytes, limits)
        .and_then(|n| n.checked_add(images.tokens))
        .filter(|bound| *bound <= grant.max_prompt_tokens)
        .ok_or(PlanRejection::Invalid("prompt exceeds grant prompt budget"))?;
    let reserved = prompt_bound
        .checked_add(effective)
        .ok_or(PlanRejection::Invalid("reservation overflows"))?;
    if reserved > grant.max_total_tokens_budget {
        return Err(PlanRejection::Invalid(
            "reservation exceeds grant total token budget",
        ));
    }

    let stream = req.stream.unwrap_or(false);
    let require_tool_call = matches!(
        req.tool_choice,
        Some(
            ResponsesToolChoiceV1::Mode(ToolChoiceModeV1::Required)
                | ResponsesToolChoiceV1::Named(_)
        )
    );
    let allow_parallel_tool_calls = req.parallel_tool_calls != Some(false);
    let allowed_tools = compute_allowed_tools(req.tools.as_deref(), req.tool_choice.as_ref());
    let fields = build_upstream_fields(&req, effective, stream)?;
    let model = req.model.clone();
    drop(req);

    Ok(Plan {
        route: Route::Responses,
        model,
        adapter_manifest_sha256: None,
        stream,
        reserved,
        fields: crate::route::UpstreamFields(fields),
        multimodal: images.tokens != 0,
        shape: Shape::Responses {
            require_tool_call,
            allow_parallel_tool_calls,
        },
        include_usage: true,
        allowed_tools,
    })
}

fn validate_sampling(
    value: Option<f32>,
    range: std::ops::RangeInclusive<f32>,
    reason: &'static str,
) -> Result<(), PlanRejection> {
    if let Some(val) = value {
        if !val.is_finite() || !range.contains(&val) {
            return Err(PlanRejection::Invalid(reason));
        }
    }
    Ok(())
}

fn validate_text_config(cfg: &ResponsesTextConfigV1) -> Result<usize, PlanRejection> {
    let Some(format) = cfg.format.as_ref() else {
        return Ok(0);
    };
    let mut counter = BoundedByteCounter {
        count: 0,
        limit: MAX_RESPONSE_FORMAT_BYTES,
    };
    serde_json::to_writer(&mut counter, format)
        .map_err(|_| PlanRejection::Invalid("text.format exceeds byte limit"))?;

    if let ResponsesTextFormatV1::JsonSchema { name, schema, .. } = format {
        if !is_valid_tool_name(name) {
            return Err(PlanRejection::Invalid(
                "invalid text.format json_schema name",
            ));
        }
        if !schema.is_object() {
            return Err(PlanRejection::Invalid(
                "text.format.schema must be a JSON object",
            ));
        }
        check_json_depth(schema, MAX_RESPONSE_FORMAT_DEPTH)?;
    }

    Ok(counter.count)
}

fn validate_tools(tools: &[ResponsesToolV1]) -> Result<usize, PlanRejection> {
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

    let mut seen_names = HashSet::with_capacity(tools.len());
    for tool in tools {
        if !is_valid_tool_name(&tool.name) {
            return Err(PlanRejection::Invalid("invalid tool name"));
        }
        if !seen_names.insert(tool.name.as_str()) {
            return Err(PlanRejection::Invalid("duplicate tool name"));
        }
        if let Some(params) = tool.parameters.as_ref() {
            if !params.is_object() {
                return Err(PlanRejection::Invalid(
                    "tool parameters must be a JSON object",
                ));
            }
            check_json_depth(params, MAX_RESPONSE_FORMAT_DEPTH)?;
        }
    }
    Ok(counter.count)
}

fn validate_tool_choice(
    choice: &ResponsesToolChoiceV1,
    tools: Option<&[ResponsesToolV1]>,
) -> Result<usize, PlanRejection> {
    let Some(tools) = tools.filter(|t| !t.is_empty()) else {
        return Err(PlanRejection::Invalid(
            "tool_choice requires non-empty tools",
        ));
    };
    if let ResponsesToolChoiceV1::Named(named) = choice {
        if !is_valid_tool_name(&named.name) {
            return Err(PlanRejection::Invalid("invalid tool_choice function name"));
        }
        if !tools.iter().any(|t| t.name == named.name) {
            return Err(PlanRejection::Invalid(
                "tool_choice function name is not declared in tools",
            ));
        }
    }
    let mut counter = BoundedByteCounter {
        count: 0,
        limit: MAX_TOOL_CHOICE_BYTES,
    };
    serde_json::to_writer(&mut counter, choice)
        .map_err(|_| PlanRejection::Invalid("tool_choice exceeds byte limit"))?;
    Ok(counter.count)
}

fn compute_allowed_tools(
    tools: Option<&[ResponsesToolV1]>,
    choice: Option<&ResponsesToolChoiceV1>,
) -> Vec<String> {
    let Some(tools) = tools.filter(|t| !t.is_empty()) else {
        return Vec::new();
    };
    match choice {
        Some(ResponsesToolChoiceV1::Mode(ToolChoiceModeV1::None)) => Vec::new(),
        Some(ResponsesToolChoiceV1::Named(named)) => vec![named.name.clone()],
        _ => tools.iter().map(|t| t.name.clone()).collect(),
    }
}

fn validate_input(
    input: &ResponsesInputV1,
    images: &mut crate::images::Images,
) -> Result<(usize, usize), PlanRejection> {
    match input {
        ResponsesInputV1::Text(text) => Ok((text.len(), 1)),
        ResponsesInputV1::Items(items) => {
            if items.is_empty() || items.len() > MAX_INPUT_ITEMS {
                return Err(PlanRejection::Invalid(
                    "input items must contain 1 to 1024 entries",
                ));
            }
            let mut bytes: usize = 0;
            let mut framing_units: usize = 0;
            for item in items {
                match item {
                    ResponsesInputItemV1::Message(msg) => {
                        let (msg_bytes, msg_units) = validate_message_bounds(msg, images)?;
                        bytes = bytes.saturating_add(msg_bytes);
                        framing_units = framing_units.saturating_add(msg_units);
                    }
                    ResponsesInputItemV1::FunctionCallOutput(fco) => {
                        if !is_valid_tool_call_id(&fco.call_id) {
                            return Err(PlanRejection::Invalid(
                                "invalid function_call_output call_id",
                            ));
                        }
                        bytes = bytes
                            .saturating_add(fco.call_id.len())
                            .saturating_add(fco.output.len());
                        framing_units = framing_units.saturating_add(1);
                    }
                }
            }
            Ok((bytes, framing_units))
        }
    }
}

fn validate_message_bounds(
    msg: &ResponsesMessageItemV1,
    images: &mut crate::images::Images,
) -> Result<(usize, usize), PlanRejection> {
    match &msg.content {
        ResponsesMessageContentV1::Text(text) => Ok((text.len(), 1)),
        ResponsesMessageContentV1::Parts(parts) => {
            if parts.is_empty() || parts.len() > 64 {
                return Err(PlanRejection::Invalid(
                    "message content parts must not be empty",
                ));
            }
            let mut bytes: usize = 0;
            for part in parts {
                match part {
                    ResponsesContentPartV1::InputImage { image_url, .. } => {
                        images.uri(image_url, msg.role == ResponsesMessageRole::User)?;
                    }
                    ResponsesContentPartV1::InputText { text } => {
                        bytes = bytes.saturating_add(text.len());
                    }
                }
            }
            Ok((bytes, parts.len()))
        }
    }
}

fn build_upstream_fields(
    req: &ResponsesRequestV1,
    effective: u64,
    stream: bool,
) -> Result<Map<String, Value>, PlanRejection> {
    let mut guard = ZeroizingValue(Value::Object(Map::new()));
    let Value::Object(ref mut fields) = guard.0 else {
        return Err(PlanRejection::Invalid("internal map construction failed"));
    };
    if let Some(r) = req.reasoning {
        fields.insert("reasoning".into(), json!(r));
    }
    fields.insert("model".to_string(), Value::String(req.model.clone()));
    fields.insert("input".to_string(), serialize_input(&req.input));
    if let Some(instructions) = req.instructions.as_deref() {
        fields.insert(
            "instructions".to_string(),
            Value::String(instructions.to_string()),
        );
    }
    fields.insert("max_output_tokens".to_string(), Value::from(effective));
    fields.insert("store".to_string(), Value::Bool(false));
    fields.insert("stream".to_string(), Value::Bool(stream));
    if let Some(value) = req.temperature {
        let num = serde_json::to_value(value)
            .map_err(|_| PlanRejection::Invalid("sampling value must be finite"))?;
        fields.insert("temperature".to_string(), num);
    }
    if let Some(value) = req.top_p {
        let num = serde_json::to_value(value)
            .map_err(|_| PlanRejection::Invalid("sampling value must be finite"))?;
        fields.insert("top_p".to_string(), num);
    }
    if let Some(tools) = req.tools.as_deref() {
        let tools_val = serde_json::to_value(tools)
            .map_err(|_| PlanRejection::Invalid("tools serialization failed"))?;
        fields.insert("tools".to_string(), tools_val);
    }
    if let Some(choice) = req.tool_choice.as_ref() {
        let choice_val = serde_json::to_value(choice)
            .map_err(|_| PlanRejection::Invalid("tool_choice serialization failed"))?;
        fields.insert("tool_choice".to_string(), choice_val);
    }
    if let Some(parallel) = req.parallel_tool_calls {
        fields.insert("parallel_tool_calls".to_string(), Value::Bool(parallel));
    }
    if let Some(cfg) = req.text.as_ref().filter(|c| c.format.is_some()) {
        let text_val = serde_json::to_value(cfg)
            .map_err(|_| PlanRejection::Invalid("text config serialization failed"))?;
        fields.insert("text".to_string(), text_val);
    }
    Ok(std::mem::take(fields))
}

fn serialize_input(input: &ResponsesInputV1) -> Value {
    match input {
        ResponsesInputV1::Text(text) => Value::String(text.clone()),
        ResponsesInputV1::Items(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ResponsesInputItemV1::Message(msg) => out.push(serialize_message(msg)),
                    ResponsesInputItemV1::FunctionCallOutput(fco) => {
                        out.push(json!({
                            "type": "function_call_output",
                            "call_id": fco.call_id,
                            "output": fco.output,
                        }));
                    }
                }
            }
            Value::Array(out)
        }
    }
}

fn serialize_message(msg: &ResponsesMessageItemV1) -> Value {
    let content_val = match &msg.content {
        ResponsesMessageContentV1::Text(text) => Value::String(text.clone()),
        ResponsesMessageContentV1::Parts(parts) => Value::Array(
            parts
                .iter()
                .map(|part| match part {
                    ResponsesContentPartV1::InputImage { .. } => json!(part),
                    ResponsesContentPartV1::InputText { text } => json!({
                        "type": "input_text",
                        "text": text,
                    }),
                })
                .collect(),
        ),
    };
    json!({
        "type": "message",
        "role": role_name(msg.role),
        "content": content_val,
    })
}

const fn role_name(role: ResponsesMessageRole) -> &'static str {
    match role {
        ResponsesMessageRole::System => "system",
        ResponsesMessageRole::Developer => "developer",
        ResponsesMessageRole::User => "user",
        ResponsesMessageRole::Assistant => "assistant",
    }
}

/// Rebuilds a non-streaming `/v1/responses` response from the allowlisted fields only.
///
/// Enforces `object == "response"`, non-empty `id`, `status` in `["completed", "incomplete"]`,
/// exact `model == expected_model`, and allowlisted `output` items (`message` with `assistant`
/// `output_text` parts, or `function_call` declared in `allowed_tools`). When `status == "completed"`,
/// enforces `require_tool_call`, `allow_parallel_tool_calls`, and strict JSON object parsing
/// (`<= 64 KiB`, depth `<= 16`, no duplicate keys) on `function_call.arguments`. Strictly validates
/// `usage` (`input_tokens`, `output_tokens`, `total_tokens`) when present and non-null.
///
/// # Errors
/// Returns [`SanitizeRejection`] on duplicate JSON keys, error payloads, model/status mismatches,
/// undeclared or policy-violating function calls, malformed usage, or non-allowlisted output shapes.
pub(crate) fn sanitize_response(
    bytes: &[u8],
    expected_model: &str,
    allowed_tools: &[String],
    require_tool_call: bool,
    allow_parallel_tool_calls: bool,
) -> Result<SanitizedBody, SanitizeRejection> {
    let value = ZeroizingValue(
        parse_json_no_duplicate_keys::<Value>(bytes).map_err(|_| SanitizeRejection)?,
    );
    let object = value.as_object().ok_or(SanitizeRejection)?;
    if object.get("error").is_some_and(|v| !v.is_null()) {
        return Err(SanitizeRejection);
    }
    if object.get("object").and_then(Value::as_str) != Some("response") {
        return Err(SanitizeRejection);
    }
    let id = object
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty() && id.len() <= MAX_IDENTIFIER_BYTES)
        .ok_or(SanitizeRejection)?;
    let status = object
        .get("status")
        .and_then(Value::as_str)
        .filter(|status| matches!(*status, "completed" | "incomplete"))
        .ok_or(SanitizeRejection)?;
    let model = object
        .get("model")
        .and_then(Value::as_str)
        .filter(|model| *model == expected_model)
        .ok_or(SanitizeRejection)?;
    let usage = responses_usage_from(object.get("usage"))?;

    let raw_output = object
        .get("output")
        .and_then(Value::as_array)
        .ok_or(SanitizeRejection)?;
    if raw_output.len() > MAX_OUTPUT_ITEMS {
        return Err(SanitizeRejection);
    }
    let is_completed = status == "completed";
    let mut sanitized_output = ZeroizingValue(Value::Array(Vec::with_capacity(raw_output.len())));
    let mut tool_call_count: usize = 0;
    for item in raw_output {
        let sanitized_item =
            sanitize_output_item(item, allowed_tools, is_completed, &mut tool_call_count)?;
        if let Value::Array(ref mut items) = sanitized_output.0 {
            items.push(sanitized_item);
        }
    }
    if is_completed {
        if require_tool_call && tool_call_count == 0 {
            return Err(SanitizeRejection);
        }
        if !allow_parallel_tool_calls && tool_call_count > 1 {
            return Err(SanitizeRejection);
        }
    }

    let mut out = ZeroizingValue(Value::Object(Map::new()));
    if let Value::Object(ref mut map) = out.0 {
        map.insert("id".to_string(), Value::String(id.to_string()));
        map.insert("object".to_string(), Value::String("response".to_string()));
        if let Some(created_at) = object.get("created_at").and_then(Value::as_u64) {
            map.insert("created_at".to_string(), Value::from(created_at));
        }
        map.insert("status".to_string(), Value::String(status.to_string()));
        map.insert("model".to_string(), Value::String(model.to_string()));
        if let Value::Array(ref mut items) = sanitized_output.0 {
            map.insert("output".to_string(), Value::Array(std::mem::take(items)));
        }
        if let Some(found) = usage {
            map.insert("usage".to_string(), responses_usage_json(found));
        }
    }
    let body = serde_json::to_vec(&out.0).map_err(|_| SanitizeRejection)?;
    Ok(SanitizedBody { body, usage })
}

fn sanitize_output_item(
    item: &Value,
    allowed_tools: &[String],
    is_completed: bool,
    tool_call_count: &mut usize,
) -> Result<Value, SanitizeRejection> {
    let obj = item.as_object().ok_or(SanitizeRejection)?;
    match obj.get("type").and_then(Value::as_str) {
        Some("message") => sanitize_message_output(obj),
        Some("function_call") => {
            sanitize_function_call_output(obj, allowed_tools, is_completed, tool_call_count)
        }
        _ => Err(SanitizeRejection),
    }
}

fn sanitize_message_output(obj: &Map<String, Value>) -> Result<Value, SanitizeRejection> {
    if obj.get("role").and_then(Value::as_str) != Some("assistant") {
        return Err(SanitizeRejection);
    }
    let raw_content = obj
        .get("content")
        .and_then(Value::as_array)
        .ok_or(SanitizeRejection)?;
    let mut sanitized_content = ZeroizingValue(Value::Array(Vec::with_capacity(raw_content.len())));
    for part in raw_content {
        let part_obj = part.as_object().ok_or(SanitizeRejection)?;
        if part_obj.get("type").and_then(Value::as_str) != Some("output_text") {
            return Err(SanitizeRejection);
        }
        let text = part_obj
            .get("text")
            .and_then(Value::as_str)
            .ok_or(SanitizeRejection)?;
        if let Value::Array(ref mut parts) = sanitized_content.0 {
            parts.push(json!({
                "type": "output_text",
                "text": text,
            }));
        }
    }

    let mut out = Map::new();
    if let Some(id) = obj
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty() && id.len() <= MAX_IDENTIFIER_BYTES)
    {
        out.insert("id".to_string(), Value::String(id.to_string()));
    }
    out.insert("type".to_string(), Value::String("message".to_string()));
    if let Some(status) = obj
        .get("status")
        .and_then(Value::as_str)
        .filter(|status| matches!(*status, "completed" | "incomplete"))
    {
        out.insert("status".to_string(), Value::String(status.to_string()));
    }
    out.insert("role".to_string(), Value::String("assistant".to_string()));
    if let Value::Array(ref mut parts) = sanitized_content.0 {
        out.insert("content".to_string(), Value::Array(std::mem::take(parts)));
    }
    Ok(Value::Object(out))
}

fn sanitize_function_call_output(
    obj: &Map<String, Value>,
    allowed_tools: &[String],
    is_completed: bool,
    tool_call_count: &mut usize,
) -> Result<Value, SanitizeRejection> {
    let next_count = tool_call_count
        .checked_add(1)
        .filter(|count| *count <= MAX_SANITIZED_TOOL_CALLS)
        .ok_or(SanitizeRejection)?;
    *tool_call_count = next_count;
    if allowed_tools.is_empty() {
        return Err(SanitizeRejection);
    }
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .ok_or(SanitizeRejection)?;
    if !allowed_tools.iter().any(|allowed| allowed == name) {
        return Err(SanitizeRejection);
    }
    let call_id = obj
        .get("call_id")
        .and_then(Value::as_str)
        .filter(|id| is_valid_tool_call_id(id))
        .ok_or(SanitizeRejection)?;
    let arguments = obj
        .get("arguments")
        .and_then(Value::as_str)
        .filter(|args| args.len() <= MAX_TOOL_ARGUMENTS_BYTES)
        .ok_or(SanitizeRejection)?;
    if is_completed {
        let parsed_args = ZeroizingValue(
            parse_json_no_duplicate_keys::<Value>(arguments.as_bytes())
                .map_err(|_| SanitizeRejection)?,
        );
        if !parsed_args.is_object() {
            return Err(SanitizeRejection);
        }
        check_json_depth(&parsed_args, MAX_RESPONSE_FORMAT_DEPTH).map_err(|_| SanitizeRejection)?;
    }

    let mut out = Map::new();
    if let Some(id) = obj
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty() && id.len() <= MAX_TOOL_CALL_ID_BYTES)
    {
        out.insert("id".to_string(), Value::String(id.to_string()));
    }
    out.insert(
        "type".to_string(),
        Value::String("function_call".to_string()),
    );
    if let Some(status) = obj
        .get("status")
        .and_then(Value::as_str)
        .filter(|status| matches!(*status, "completed" | "incomplete"))
    {
        out.insert("status".to_string(), Value::String(status.to_string()));
    }
    out.insert("call_id".to_string(), Value::String(call_id.to_string()));
    out.insert("name".to_string(), Value::String(name.to_string()));
    out.insert(
        "arguments".to_string(),
        Value::String(arguments.to_string()),
    );
    Ok(Value::Object(out))
}

pub(crate) fn responses_usage_json(usage: UpstreamUsage) -> Value {
    json!({
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens.saturating_add(usage.completion_tokens),
    })
}

pub(crate) fn responses_usage_from(
    value: Option<&Value>,
) -> Result<Option<UpstreamUsage>, SanitizeRejection> {
    let Some(raw) = value.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let obj = raw.as_object().ok_or(SanitizeRejection)?;
    let input_tokens = obj
        .get("input_tokens")
        .and_then(Value::as_u64)
        .filter(|v| *v <= MAX_SAFE_INT)
        .ok_or(SanitizeRejection)?;
    let output_tokens = obj
        .get("output_tokens")
        .and_then(Value::as_u64)
        .filter(|v| *v <= MAX_SAFE_INT)
        .ok_or(SanitizeRejection)?;
    let sum = input_tokens
        .checked_add(output_tokens)
        .filter(|total| *total <= MAX_SAFE_INT)
        .ok_or(SanitizeRejection)?;
    if let Some(total_val) = obj.get("total_tokens") {
        let total = total_val.as_u64().ok_or(SanitizeRejection)?;
        if total != sum {
            return Err(SanitizeRejection);
        }
    }
    Ok(Some(UpstreamUsage {
        prompt_tokens: input_tokens,
        completion_tokens: output_tokens,
    }))
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::arithmetic_side_effects)]
mod tests {
    use super::*;
    use ballast_core::schema::{
        ResponsesFunctionCallOutputItemV1, ResponsesFunctionCallOutputType,
        ResponsesMessageItemType, ResponsesToolChoiceNamedV1, ToolTypeV1, GRANT_SCHEMA_VERSION,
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

    const LIMITS: PromptLimits = PromptLimits {
        per_message: 16,
        fixed: 64,
        max_prompt_bytes: 1 << 20,
    };

    fn request(text: &str) -> ResponsesRequestV1 {
        ResponsesRequestV1 {
            reasoning: None,
            model: "m".to_string(),
            input: ResponsesInputV1::Text(text.to_string()),
            instructions: None,
            max_output_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            text: None,
            store: None,
            stream: None,
        }
    }

    #[test]
    fn store_false_is_forced_and_stream_true_is_supported() -> Result<(), PlanRejection> {
        let plan = plan_responses(request("hello"), &grant(), LIMITS)?;
        assert_eq!(plan.route, Route::Responses);
        assert_eq!(
            plan.shape,
            Shape::Responses {
                require_tool_call: false,
                allow_parallel_tool_calls: true,
            }
        );
        assert!(!plan.stream);
        assert_eq!(plan.fields.get("store"), Some(&Value::Bool(false)));
        assert_eq!(plan.fields.get("stream"), Some(&Value::Bool(false)));
        assert_eq!(
            plan.fields.get("max_output_tokens"),
            Some(&Value::from(512u64))
        );
        assert_eq!(plan.reserved, 5 + 16 + 64 + 512);

        let mut store_true = request("hello");
        store_true.store = Some(true);
        assert!(plan_responses(store_true, &grant(), LIMITS).is_err());

        let mut stream_true = request("hello");
        stream_true.stream = Some(true);
        let stream_plan = plan_responses(stream_true, &grant(), LIMITS)?;
        assert!(stream_plan.stream);
        assert!(stream_plan.include_usage);
        assert_eq!(stream_plan.fields.get("store"), Some(&Value::Bool(false)));
        assert_eq!(stream_plan.fields.get("stream"), Some(&Value::Bool(true)));
        Ok(())
    }

    #[test]
    fn grant_bounds_clamp_output_and_enforce_prompt_and_total_budget() -> Result<(), PlanRejection>
    {
        let mut clamped = request("hello");
        clamped.max_output_tokens = Some(10_000);
        let plan = plan_responses(clamped, &grant(), LIMITS)?;
        assert_eq!(
            plan.fields.get("max_output_tokens"),
            Some(&Value::from(512u64))
        );

        let mut zero_cap = request("hello");
        zero_cap.max_output_tokens = Some(0);
        assert!(plan_responses(zero_cap, &grant(), LIMITS).is_err());

        let big = request(&"x".repeat(2000));
        assert!(plan_responses(big, &grant(), LIMITS).is_err());

        let mut tight_total = grant();
        tight_total.max_total_tokens_budget = 100;
        assert!(plan_responses(request("hello"), &tight_total, LIMITS).is_err());

        let mut with_instructions = request("hello");
        with_instructions.instructions = Some("x".repeat(950));
        assert!(plan_responses(with_instructions, &grant(), LIMITS).is_err());
        Ok(())
    }

    #[test]
    fn items_tools_and_duplicate_tool_names_are_enforced() -> Result<(), PlanRejection> {
        let mut req = request("unused");
        req.input = ResponsesInputV1::Items(vec![
            ResponsesInputItemV1::Message(ResponsesMessageItemV1 {
                kind: Some(ResponsesMessageItemType::Message),
                role: ResponsesMessageRole::Developer,
                content: ResponsesMessageContentV1::Parts(vec![
                    ResponsesContentPartV1::InputText {
                        text: "be terse".to_string(),
                    },
                ]),
            }),
            ResponsesInputItemV1::FunctionCallOutput(ResponsesFunctionCallOutputItemV1 {
                kind: ResponsesFunctionCallOutputType::FunctionCallOutput,
                call_id: "call_1".to_string(),
                output: "{\"ok\":true}".to_string(),
            }),
        ]);
        req.tools = Some(vec![ResponsesToolV1 {
            kind: ToolTypeV1::Function,
            name: "run_sql".to_string(),
            description: Some("SQL".to_string()),
            parameters: Some(json!({ "type": "object" })),
            strict: Some(true),
        }]);
        req.tool_choice = Some(ResponsesToolChoiceV1::Named(ResponsesToolChoiceNamedV1 {
            kind: ToolTypeV1::Function,
            name: "run_sql".to_string(),
        }));
        req.parallel_tool_calls = Some(false);
        let plan = plan_responses(req.clone(), &grant(), LIMITS)?;
        assert_eq!(plan.allowed_tools, vec!["run_sql".to_string()]);
        assert_eq!(
            plan.shape,
            Shape::Responses {
                require_tool_call: true,
                allow_parallel_tool_calls: false,
            }
        );
        assert_eq!(plan.fields.get("store"), Some(&Value::Bool(false)));

        let mut dup_tools = request("hi");
        dup_tools.tools = Some(vec![
            ResponsesToolV1 {
                kind: ToolTypeV1::Function,
                name: "dup_fn".to_string(),
                description: None,
                parameters: None,
                strict: None,
            },
            ResponsesToolV1 {
                kind: ToolTypeV1::Function,
                name: "dup_fn".to_string(),
                description: None,
                parameters: None,
                strict: None,
            },
        ]);
        assert!(plan_responses(dup_tools, &grant(), LIMITS).is_err());

        let mut none_choice = req.clone();
        none_choice.tool_choice = Some(ResponsesToolChoiceV1::Mode(ToolChoiceModeV1::None));
        let none_plan = plan_responses(none_choice, &grant(), LIMITS)?;
        assert_eq!(none_plan.allowed_tools, Vec::<String>::new());

        let mut bad_choice = req;
        bad_choice.tool_choice = Some(ResponsesToolChoiceV1::Named(ResponsesToolChoiceNamedV1 {
            kind: ToolTypeV1::Function,
            name: "undeclared".to_string(),
        }));
        assert!(plan_responses(bad_choice, &grant(), LIMITS).is_err());

        let mut too_many_tools = request("hi");
        too_many_tools.tools = Some(
            (0..65)
                .map(|i| ResponsesToolV1 {
                    kind: ToolTypeV1::Function,
                    name: format!("f_{i}"),
                    description: None,
                    parameters: None,
                    strict: None,
                })
                .collect(),
        );
        assert!(plan_responses(too_many_tools, &grant(), LIMITS).is_err());
        Ok(())
    }

    #[test]
    fn text_format_and_sampling_bounds_are_enforced() {
        let mut req = request("hi");
        req.temperature = Some(0.5);
        req.top_p = Some(0.9);
        req.text = Some(ResponsesTextConfigV1 {
            format: Some(ResponsesTextFormatV1::JsonSchema {
                name: "out_schema".to_string(),
                description: None,
                schema: json!({ "type": "object", "properties": { "x": { "type": "string" } } }),
                strict: Some(true),
            }),
        });
        assert!(plan_responses(req, &grant(), LIMITS).is_ok());

        let mut deep = json!({ "type": "string" });
        for _ in 0..20 {
            deep = json!({ "nested": deep });
        }
        let mut deep_req = request("hi");
        deep_req.text = Some(ResponsesTextConfigV1 {
            format: Some(ResponsesTextFormatV1::JsonSchema {
                name: "deep".to_string(),
                description: None,
                schema: deep,
                strict: None,
            }),
        });
        assert!(plan_responses(deep_req, &grant(), LIMITS).is_err());

        let mut huge_schema = request("hi");
        huge_schema.text = Some(ResponsesTextConfigV1 {
            format: Some(ResponsesTextFormatV1::JsonSchema {
                name: "huge".to_string(),
                description: Some("d".repeat(33 * 1024)),
                schema: json!({ "type": "object" }),
                strict: None,
            }),
        });
        assert!(plan_responses(huge_schema, &grant(), LIMITS).is_err());

        let mut hot = request("hi");
        hot.temperature = Some(2.5);
        assert!(plan_responses(hot, &grant(), LIMITS).is_err());

        let mut bad_p = request("hi");
        bad_p.top_p = Some(1.5);
        assert!(plan_responses(bad_p, &grant(), LIMITS).is_err());

        let mut empty_items = request("hi");
        empty_items.input = ResponsesInputV1::Items(Vec::new());
        assert!(plan_responses(empty_items, &grant(), LIMITS).is_err());
    }

    #[test]
    fn sanitizer_accepts_output_text_and_declared_function_calls_and_rejects_violations(
    ) -> Result<(), SanitizeRejection> {
        let raw = br#"{
            "id": "resp_1",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "error": null,
            "model": "m",
            "system_fingerprint": "leak-me-not",
            "output": [
                {
                    "id": "msg_1",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Calling tool",
                            "annotations": [{"secret": 1}],
                            "logprobs": []
                        }
                    ]
                },
                {
                    "id": "fc_1",
                    "type": "function_call",
                    "status": "completed",
                    "call_id": "call_1",
                    "name": "run_sql",
                    "arguments": "{\"sql\":\"SELECT 1\"}",
                    "extra": "drop"
                }
            ],
            "usage": {
                "input_tokens": 12,
                "output_tokens": 7,
                "total_tokens": 19,
                "output_tokens_details": {"reasoning_tokens": 3}
            }
        }"#;
        let sanitized = sanitize_response(raw, "m", &["run_sql".to_string()], true, false)?;
        assert_eq!(
            sanitized.usage,
            Some(UpstreamUsage {
                prompt_tokens: 12,
                completion_tokens: 7,
            })
        );
        let text = String::from_utf8_lossy(&sanitized.body);
        assert!(text.contains("\"object\":\"response\""));
        assert!(text.contains("\"text\":\"Calling tool\""));
        assert!(text.contains("\"name\":\"run_sql\""));
        assert!(text.contains("\"input_tokens\":12"));
        assert!(text.contains("\"output_tokens\":7"));
        assert!(!text.contains("system_fingerprint"));
        assert!(!text.contains("annotations"));
        assert!(!text.contains("logprobs"));
        assert!(!text.contains("reasoning_tokens"));
        assert!(!text.contains("\"extra\""));

        // Undeclared function_call or empty allowed_tools must fail closed.
        assert!(sanitize_response(raw, "m", &[], false, true).is_err());
        assert!(sanitize_response(raw, "m", &["other_fn".to_string()], false, true).is_err());

        // Model mismatch, bad status, error payload, duplicate keys, or disallowed item types must fail closed.
        assert!(
            sanitize_response(raw, "other-model", &["run_sql".to_string()], false, true).is_err()
        );
        assert!(sanitize_response(
            br#"{"id":"r","object":"response","status":"failed","model":"m","output":[]}"#,
            "m",
            &[],
            false,
            true
        )
        .is_err());
        assert!(sanitize_response(
            br#"{"id":"r","object":"response","status":"completed","error":{"message":"x"},"model":"m","output":[]}"#,
            "m",
            &[],
            false,
            true
        )
        .is_err());
        assert!(sanitize_response(
            br#"{"id":"r","object":"response","status":"completed","model":"m","output":[{"type":"reasoning","summary":[]}]}"#,
            "m",
            &[],
            false,
            true
        )
        .is_err());
        assert!(sanitize_response(
            br#"{"id":"r","id":"r2","object":"response","status":"completed","model":"m","output":[]}"#,
            "m",
            &[],
            false,
            true
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn sanitizer_enforces_strict_usage_tool_choice_parallel_and_arguments() {
        let msg_only = br#"{"id":"r","object":"response","status":"completed","model":"m","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}]}"#;
        // tool_choice required / named with 0 calls fails on completed.
        assert!(sanitize_response(msg_only, "m", &["fn_a".to_string()], true, true).is_err());
        // Absent or null usage is Ok(None).
        assert!(sanitize_response(msg_only, "m", &[], false, true).is_ok());
        let null_usage = br#"{"id":"r","object":"response","status":"completed","model":"m","output":[],"usage":null}"#;
        assert!(sanitize_response(null_usage, "m", &[], false, true).is_ok());

        // Malformed usage or total_tokens mismatch must fail closed.
        for bad_usage in [
            br#"{"id":"r","object":"response","status":"completed","model":"m","output":[],"usage":"bad"}"#.as_slice(),
            br#"{"id":"r","object":"response","status":"completed","model":"m","output":[],"usage":{"input_tokens":5}}"#.as_slice(),
            br#"{"id":"r","object":"response","status":"completed","model":"m","output":[],"usage":{"input_tokens":5,"output_tokens":3,"total_tokens":9}}"#.as_slice(),
            br#"{"id":"r","object":"response","status":"completed","model":"m","output":[],"usage":{"input_tokens":9007199254740992,"output_tokens":0}}"#.as_slice(),
            br#"{"id":"r","object":"response","status":"completed","model":"m","output":[],"usage":{"input_tokens":9007199254740991,"output_tokens":1}}"#.as_slice(),
        ] {
            assert!(sanitize_response(bad_usage, "m", &[], false, true).is_err());
        }

        // parallel_tool_calls: false rejects > 1 function_call on completed, permits 1, and parallel: true permits 2.
        let two_calls = br#"{"id":"r","object":"response","status":"completed","model":"m","output":[{"type":"function_call","call_id":"c1","name":"fn_a","arguments":"{}"},{"type":"function_call","call_id":"c2","name":"fn_a","arguments":"{}"}]}"#;
        assert!(sanitize_response(two_calls, "m", &["fn_a".to_string()], false, false).is_err());
        assert!(sanitize_response(two_calls, "m", &["fn_a".to_string()], false, true).is_ok());

        // Completed function_call.arguments must be strict JSON object without duplicate keys, <= 64 KiB, depth <= 16.
        for bad_args in ["not-json", "[\"array\"]", "{\"a\":1,\"a\":2}"] {
            let payload = serde_json::to_vec(&json!({
                "id": "r",
                "object": "response",
                "status": "completed",
                "model": "m",
                "output": [{
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "fn_a",
                    "arguments": bad_args,
                }],
            }))
            .unwrap_or_default();
            assert!(sanitize_response(&payload, "m", &["fn_a".to_string()], true, true).is_err());
        }

        // > 64 KiB arguments rejected.
        let huge_args = format!("{{\"k\":\"{}\"}}", "x".repeat(65 * 1024));
        let huge_payload = serde_json::to_vec(&json!({
            "id": "r",
            "object": "response",
            "status": "completed",
            "model": "m",
            "output": [{
                "type": "function_call",
                "call_id": "c1",
                "name": "fn_a",
                "arguments": huge_args,
            }],
        }))
        .unwrap_or_default();
        assert!(sanitize_response(&huge_payload, "m", &["fn_a".to_string()], true, true).is_err());

        // > 16 depth arguments rejected.
        let mut deep_obj = json!({ "leaf": 1 });
        for _ in 0..18 {
            deep_obj = json!({ "nest": deep_obj });
        }
        let deep_payload = serde_json::to_vec(&json!({
            "id": "r",
            "object": "response",
            "status": "completed",
            "model": "m",
            "output": [{
                "type": "function_call",
                "call_id": "c1",
                "name": "fn_a",
                "arguments": serde_json::to_string(&deep_obj).unwrap_or_default(),
            }],
        }))
        .unwrap_or_default();
        assert!(sanitize_response(&deep_payload, "m", &["fn_a".to_string()], true, true).is_err());
    }
}
