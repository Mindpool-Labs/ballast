// SPDX-License-Identifier: Apache-2.0

//! Bounded SSE frame sanitizer. Forwards only allowlisted `OpenAI` fields and replaces any
//! upstream `error` event, malformed frame, or oversized frame with a fixed error event.
//!
//! The sanitizer never emits the `data: [DONE]` terminator. The caller writes the terminal
//! event itself, so the same code path serves plaintext and HPKE streams.

use crate::chat::{
    check_json_depth, is_valid_tool_call_id, usage_from, UpstreamUsage, MAX_RESPONSE_FORMAT_DEPTH,
};
use crate::json_guard::ZeroizingValue;
use crate::responses::{
    responses_usage_from, responses_usage_json, MAX_IDENTIFIER_BYTES, MAX_SAFE_INT,
    MAX_TOOL_ARGUMENTS_BYTES,
};
use ballast_core::schema::parse_json_no_duplicate_keys;
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::time::Duration;
use zeroize::Zeroizing;

/// Largest upstream SSE event accepted, in bytes, before the separator.
pub(crate) const MAX_SSE_FRAME_BYTES: usize = 64 * 1024;
/// Largest sanitized frame the client can receive, before any HPKE padding or sealing.
pub(crate) const MAX_STREAM_PLAINTEXT_FRAME: usize = 64 * 1024;
/// Largest upstream SSE event accepted for `/v1/responses`, in bytes, before the separator (1 MiB).
pub(crate) const MAX_RESPONSES_SSE_FRAME_BYTES: usize = 1024 * 1024;
/// Largest sanitized `/v1/responses` frame the client can receive (1 MiB).
pub(crate) const MAX_RESPONSES_PLAINTEXT_FRAME: usize = 1024 * 1024;
/// Largest total sanitized plaintext emitted for one stream.
pub(crate) const MAX_STREAM_PLAINTEXT_BYTES: usize = 16 * 1024 * 1024;
/// Absolute wall-clock deadline for one stream, measured from the upstream response.
pub(crate) const MAX_STREAM_DURATION: Duration = Duration::from_secs(600);
/// Fixed terminal event for a successful stream. Sent unpadded as the final HPKE chunk.
pub(crate) const DONE_EVENT: &[u8] = b"data: [DONE]\n\n";

/// Longest event delimiter accepted: `\r\n\r\n`.
const MAX_DELIMITER_BYTES: usize = 4;
/// Largest number of choices a streamed frame may carry.
const MAX_CHOICES: usize = 1;
/// Maximum number of distinct tool calls (and maximum index + 1) allowed in one streamed choice.
const MAX_STREAM_TOOL_CALLS: usize = 64;
/// Maximum number of output items allowed in one streamed `/v1/responses` reply.
const MAX_RESPONSE_OUTPUT_ITEMS: usize = 64;
/// Maximum number of content parts allowed in one streamed `/v1/responses` message item.
const MAX_MESSAGE_CONTENT_PARTS: usize = 64;
/// Maximum byte length of a `/v1/responses` `item.id` string.
const MAX_RESPONSE_ITEM_ID_BYTES: usize = 128;

/// Endpoint-specific frame shape. Each kind has its own allowlisted choice fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SseKind {
    Messages,
    /// `chat.completion.chunk` frames carry a `delta` object.
    Chat,
    /// Text completion frames carry a `text` string.
    Completion,
    /// `/v1/responses` SSE frames carry typed `event: response.*` + JSON `data: {...}`.
    Responses {
        require_tool_call: bool,
        allow_parallel_tool_calls: bool,
    },
}

impl SseKind {
    /// Returns the largest inbound SSE frame accepted before `\n\n` or `\r\n\r\n`.
    pub(crate) const fn max_inbound_frame_bytes(self) -> usize {
        match self {
            Self::Messages | Self::Chat | Self::Completion => MAX_SSE_FRAME_BYTES,
            Self::Responses { .. } => MAX_RESPONSES_SSE_FRAME_BYTES,
        }
    }

    /// Returns the largest sanitized outbound SSE frame emitted before HPKE padding.
    pub(crate) const fn max_outbound_frame_bytes(self) -> usize {
        match self {
            Self::Messages | Self::Chat | Self::Completion => MAX_STREAM_PLAINTEXT_FRAME,
            Self::Responses { .. } => MAX_RESPONSES_PLAINTEXT_FRAME,
        }
    }
}

/// Why an upstream stream cannot continue. Carries no upstream content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SseError {
    FrameTooLarge,
    StreamTooLarge,
    UpstreamErrorEvent,
    Malformed,
}

#[derive(Debug, Default)]
struct ResponsesStreamState {
    response_id: Option<String>,
    slots: Vec<OutputSlot>,
    registered_tool_calls: usize,
    accumulated_text_bytes: usize,
}

#[derive(Debug)]
enum OutputSlot {
    Message(MessageSlot),
    FunctionCall(FunctionCallSlot),
}

#[derive(Debug)]
struct MessageSlot {
    item_id: String,
    parts: Vec<MessagePartSlot>,
    closed: bool,
}

#[derive(Debug)]
struct MessagePartSlot {
    text_buf: Zeroizing<Vec<u8>>,
    text_frozen: bool,
    closed: bool,
}

#[derive(Debug)]
struct FunctionCallSlot {
    item_id: String,
    call_id: String,
    name: String,
    args_buf: Zeroizing<Vec<u8>>,
    args_frozen: bool,
    closed: bool,
}

/// Incremental sanitizer for one upstream event stream.
#[derive(Debug)]
pub(crate) struct SseSanitizer {
    kind: SseKind,
    include_usage: bool,
    allowed_tools: Vec<String>,
    expected_model: String,
    tool_call_names: std::collections::BTreeMap<u64, String>,
    responses: ResponsesStreamState,
    pending: Zeroizing<Vec<u8>>,
    scan_offset: usize,
    usage: Option<UpstreamUsage>,
    emitted: usize,
    seen_token_delta: bool,
    done: bool,
}

impl SseSanitizer {
    /// Starts a sanitizer for one stream. A `false` `include_usage` strips usage-only frames
    /// and the `usage` field from the client stream. Usage is still recorded for settlement.
    pub(crate) fn new(
        kind: SseKind,
        include_usage: bool,
        allowed_tools: Vec<String>,
        expected_model: String,
    ) -> Self {
        Self {
            kind,
            include_usage,
            allowed_tools,
            expected_model,
            tool_call_names: std::collections::BTreeMap::new(),
            responses: ResponsesStreamState::default(),
            pending: Zeroizing::new(Vec::new()),
            scan_offset: 0,
            usage: None,
            emitted: 0,
            seen_token_delta: false,
            done: false,
        }
    }

    /// Returns the SSE kind enforced by this sanitizer.
    pub(crate) const fn kind(&self) -> SseKind {
        self.kind
    }

    /// Returns `true` once at least one token/text/tool-call delta frame has been sanitized.
    pub(crate) const fn seen_token_delta(&self) -> bool {
        self.seen_token_delta
    }

    /// Consumes upstream bytes and appends each sanitized client frame to `frames`, in order.
    ///
    /// The frame bound is checked before each extension of the buffer. Bytes after `data: [DONE]`
    /// (or after terminal `response.completed` / `response.incomplete`) are ignored.
    ///
    /// # Errors
    /// Returns [`SseError`] at the first frame that must not be forwarded.
    pub(crate) fn push(
        &mut self,
        chunk: &[u8],
        frames: &mut VecDeque<Zeroizing<Vec<u8>>>,
    ) -> Result<(), SseError> {
        let max_frame = self.kind.max_inbound_frame_bytes();
        let mut rest = chunk;
        while !rest.is_empty() && !self.done {
            // The buffer holds at most one unfinished frame, so it never exceeds the frame bound
            // plus one delimiter.
            let room = max_frame
                .saturating_add(MAX_DELIMITER_BYTES)
                .saturating_sub(self.pending.len());
            let take = room.min(rest.len());
            let (piece, tail) = rest.split_at(take);
            self.pending.extend_from_slice(piece);
            rest = tail;
            self.drain_frames(frames)?;
        }
        Ok(())
    }

    fn drain_frames(&mut self, frames: &mut VecDeque<Zeroizing<Vec<u8>>>) -> Result<(), SseError> {
        let max_frame = self.kind.max_inbound_frame_bytes();
        while !self.done {
            let scan_start = self.scan_offset.saturating_sub(3);
            let Some((end, delimiter)) = frame_boundary_from(&self.pending, scan_start) else {
                self.scan_offset = self.pending.len();
                if self.pending.len() > max_frame {
                    let tail = self.pending.get(max_frame..).unwrap_or_default();
                    if !is_partial_delimiter_tail(tail) {
                        return Err(SseError::FrameTooLarge);
                    }
                }
                return Ok(());
            };
            if end > max_frame {
                return Err(SseError::FrameTooLarge);
            }
            let Some(bytes) = self.pending.get(..end) else {
                return Err(SseError::Malformed);
            };
            let frame = Zeroizing::new(bytes.to_vec());
            self.pending.drain(..end.saturating_add(delimiter));
            self.scan_offset = 0;
            self.process_frame(&frame, frames)?;
        }
        Ok(())
    }

    /// Returns the last trusted usage seen in the stream.
    pub(crate) const fn usage(&self) -> Option<UpstreamUsage> {
        self.usage
    }

    /// Returns `true` after the upstream sent `data: [DONE]` or a terminal Responses event.
    pub(crate) const fn is_done(&self) -> bool {
        self.done
    }

    fn process_frame(
        &mut self,
        frame: &[u8],
        frames: &mut VecDeque<Zeroizing<Vec<u8>>>,
    ) -> Result<(), SseError> {
        let Some(ParsedRawSse { event_name, data }) = parse_sse_lines(self.kind, frame)? else {
            return Ok(());
        };
        if data.as_str() == "[DONE]" {
            if matches!(self.kind, SseKind::Messages | SseKind::Responses { .. }) {
                return Err(SseError::Malformed);
            }
            self.done = true;
            return Ok(());
        }
        let value = ZeroizingValue(
            parse_json_no_duplicate_keys::<Value>(data.as_bytes())
                .map_err(|_| SseError::Malformed)?,
        );
        let object = value.as_object().ok_or(SseError::Malformed)?;
        if self.allowed_tools.is_empty() && contains_tool(&value, false) {
            return Err(SseError::Malformed);
        }
        let out = match self.kind {
            SseKind::Messages => {
                let name = event_name.ok_or(SseError::Malformed)?;
                let clean = ZeroizingValue(
                    crate::apps::event(name, &value, &mut self.usage)
                        .map_err(|_| SseError::Malformed)?,
                );
                if name == "message_stop" {
                    self.done = true;
                    return Ok(());
                }
                if name == "content_block_delta" {
                    self.seen_token_delta = true;
                }
                let mut out = Zeroizing::new(format!("event: {name}\ndata: ").into_bytes());
                serde_json::to_writer(&mut *out, &clean.0).map_err(|_| SseError::Malformed)?;
                out.extend_from_slice(b"\n\n");
                out
            }
            SseKind::Chat | SseKind::Completion => match self.build_chat_frame(object)? {
                Some(out) => out,
                None => return Ok(()),
            },
            SseKind::Responses {
                require_tool_call,
                allow_parallel_tool_calls,
            } => self.build_responses_frame(
                event_name,
                object,
                require_tool_call,
                allow_parallel_tool_calls,
            )?,
        };
        if out.len() > self.kind.max_outbound_frame_bytes() {
            return Err(SseError::FrameTooLarge);
        }
        let max_stream_bytes = MAX_STREAM_PLAINTEXT_BYTES.saturating_sub(DONE_EVENT.len());
        self.emitted = self
            .emitted
            .checked_add(out.len())
            .filter(|total| *total <= max_stream_bytes)
            .ok_or(SseError::StreamTooLarge)?;
        frames.push_back(out);
        Ok(())
    }

    fn build_chat_frame(
        &mut self,
        object: &Map<String, Value>,
    ) -> Result<Option<Zeroizing<Vec<u8>>>, SseError> {
        if object.contains_key("error") {
            return Err(SseError::UpstreamErrorEvent);
        }
        let mut usage = self.usage;
        let mut sanitized = ZeroizingValue(sanitize_chunk(
            self.kind,
            object,
            &mut usage,
            &self.allowed_tools,
            &mut self.tool_call_names,
        )?);
        self.usage = usage;
        if chunk_has_token_delta(self.kind, &sanitized.0) {
            self.seen_token_delta = true;
        }
        let usage_only = sanitized
            .get("choices")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty);
        if !self.include_usage {
            if usage_only {
                return Ok(None);
            }
            if let Some(map) = sanitized.0.as_object_mut() {
                map.remove("usage");
            }
        }
        let json =
            Zeroizing::new(serde_json::to_vec(&sanitized.0).map_err(|_| SseError::Malformed)?);
        let mut out = Zeroizing::new(Vec::with_capacity(json.len().saturating_add(8)));
        out.extend_from_slice(b"data: ");
        out.extend_from_slice(&json);
        out.extend_from_slice(b"\n\n");
        Ok(Some(out))
    }

    fn build_responses_frame(
        &mut self,
        event_name: Option<&str>,
        object: &Map<String, Value>,
        require_tool_call: bool,
        allow_parallel_tool_calls: bool,
    ) -> Result<Zeroizing<Vec<u8>>, SseError> {
        if object.get("error").is_some_and(|v| !v.is_null()) {
            return Err(SseError::UpstreamErrorEvent);
        }
        let event_type = object
            .get("type")
            .and_then(Value::as_str)
            .ok_or(SseError::Malformed)?;
        if matches!(event_type, "error" | "response.failed") {
            return Err(SseError::UpstreamErrorEvent);
        }
        if event_name != Some(event_type) {
            return Err(SseError::Malformed);
        }
        let mut usage = self.usage;
        let (mut sanitized, is_terminal) = sanitize_responses_event(
            event_type,
            object,
            &self.expected_model,
            &self.allowed_tools,
            require_tool_call,
            allow_parallel_tool_calls,
            &mut self.responses,
            &mut usage,
        )?;
        self.usage = usage;
        if matches!(
            event_type,
            "response.output_text.delta" | "response.function_call_arguments.delta"
        ) {
            self.seen_token_delta = true;
        }
        if !self.include_usage {
            if let Some(resp_map) = sanitized
                .0
                .as_object_mut()
                .and_then(|m| m.get_mut("response"))
                .and_then(Value::as_object_mut)
            {
                resp_map.remove("usage");
            }
        }
        if is_terminal {
            self.done = true;
        }
        let json =
            Zeroizing::new(serde_json::to_vec(&sanitized.0).map_err(|_| SseError::Malformed)?);
        let header_len = 7usize
            .saturating_add(event_type.len())
            .saturating_add(7)
            .saturating_add(2);
        let mut out = Zeroizing::new(Vec::with_capacity(json.len().saturating_add(header_len)));
        out.extend_from_slice(b"event: ");
        out.extend_from_slice(event_type.as_bytes());
        out.extend_from_slice(b"\ndata: ");
        out.extend_from_slice(&json);
        out.extend_from_slice(b"\n\n");
        Ok(out)
    }
}

struct ParsedRawSse<'a> {
    event_name: Option<&'a str>,
    data: Zeroizing<String>,
}

fn chunk_has_token_delta(kind: SseKind, value: &Value) -> bool {
    let Some(choices) = value.get("choices").and_then(Value::as_array) else {
        return false;
    };
    match kind {
        SseKind::Chat => choices.iter().any(|choice| {
            let Some(delta) = choice.get("delta").and_then(Value::as_object) else {
                return false;
            };
            let has_content = delta
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty());
            let has_tools = delta
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty());
            has_content || has_tools || delta.get("reasoning_content").is_some_and(Value::is_string)
        }),
        SseKind::Completion => choices.iter().any(|choice| {
            choice
                .get("text")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
        }),
        SseKind::Messages | SseKind::Responses { .. } => false,
    }
}

fn parse_sse_lines(kind: SseKind, frame: &[u8]) -> Result<Option<ParsedRawSse<'_>>, SseError> {
    let text = std::str::from_utf8(frame).map_err(|_| SseError::Malformed)?;
    let mut event_name: Option<&str> = None;
    let mut data = Zeroizing::new(String::new());
    let mut has_data = false;
    for raw_line in text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if let Some(event) = line.strip_prefix("event:") {
            let name = event.strip_prefix(' ').unwrap_or(event);
            if name.trim() == "error" {
                return Err(SseError::UpstreamErrorEvent);
            }
            if !matches!(kind, SseKind::Messages | SseKind::Responses { .. }) {
                return Err(SseError::Malformed);
            }
            if name.trim() == "response.failed" {
                return Err(SseError::UpstreamErrorEvent);
            }
            if event_name.is_some() {
                return Err(SseError::Malformed);
            }
            event_name = Some(name);
        } else if let Some(value) = line.strip_prefix("data:") {
            if has_data {
                data.push('\n');
            }
            data.push_str(value.strip_prefix(' ').unwrap_or(value));
            has_data = true;
        } else if !(line.is_empty()
            || line.starts_with(':')
            || line.starts_with("id:")
            || line.starts_with("retry:"))
        {
            return Err(SseError::Malformed);
        }
    }
    if !has_data {
        return if event_name.is_some() {
            Err(SseError::Malformed)
        } else {
            Ok(None)
        };
    }
    Ok(Some(ParsedRawSse { event_name, data }))
}

fn is_partial_delimiter_tail(tail: &[u8]) -> bool {
    !tail.is_empty()
        && tail.len() < MAX_DELIMITER_BYTES
        && (b"\r\n\r\n".starts_with(tail) || b"\n\n".starts_with(tail))
}

/// Returns the offset of the earliest `\n\n` or `\r\n\r\n` at or after `start` and its length.
fn frame_boundary_from(buf: &[u8], start: usize) -> Option<(usize, usize)> {
    (start..buf.len()).find_map(|index| {
        let rest = buf.get(index..)?;
        if rest.starts_with(b"\r\n\r\n") {
            Some((index, 4))
        } else if rest.starts_with(b"\n\n") {
            Some((index, 2))
        } else {
            None
        }
    })
}

/// Detects tool execution fields before stripping any untrusted delta fields.
#[must_use]
pub fn has_tool_delta(v: &Value) -> bool {
    contains_tool(v, true)
}
fn contains_tool(v: &Value, strict: bool) -> bool {
    match v {
        Value::Object(o) => o.iter().any(|(k, v)| {
            // Legacy streams may include an empty tool list. It is stripped on output.
            if !strict && k == "tool_calls" && v.as_array().is_some_and(Vec::is_empty) {
                return false;
            }
            matches!(
                k.as_str(),
                "tool_calls" | "function_call" | "tool_use" | "input_json_delta"
            ) || (k == "type"
                && v.as_str().is_some_and(|t| {
                    matches!(t, "function_call" | "tool_use" | "input_json_delta")
                        || t.starts_with("response.function_call")
                }))
                || contains_tool(v, strict)
        }),
        Value::Array(a) => a.iter().any(|v| contains_tool(v, strict)),
        _ => false,
    }
}

/// Rebuilds a tool-free message or completion event at the local release boundary.
/// Named response events have already passed the server's stateful sanitizer.
#[must_use]
pub fn clean_delta(path: &str, name: Option<&str>, v: &Value) -> Option<Zeroizing<Vec<u8>>> {
    let object = v.as_object()?;
    let mut out = Zeroizing::new(Vec::new());
    let clean = match (path, name) {
        ("/v1/chat/completions" | "/v1/completions", None) => {
            let kind = if path == "/v1/completions" {
                SseKind::Completion
            } else {
                SseKind::Chat
            };
            ZeroizingValue(
                sanitize_chunk(
                    kind,
                    object,
                    &mut None,
                    &[],
                    &mut std::collections::BTreeMap::new(),
                )
                .ok()?,
            )
        }
        ("/v1/messages", Some(name)) => {
            ZeroizingValue(crate::apps::event(name, v, &mut None).ok()?)
        }
        ("/v1/responses", Some(name))
            if name.starts_with("response.")
                && !name.contains(['\r', '\n'])
                && v.get("type")?.as_str()? == name =>
        {
            let mut filtered = ZeroizingValue(json!({}));
            let fields = filtered.0.as_object_mut()?;
            for key in [
                "type",
                "sequence_number",
                "output_index",
                "item_id",
                "content_index",
                "delta",
                "text",
                "item",
                "part",
                "response",
                "logprobs",
            ] {
                if let Some(value) = object.get(key) {
                    fields.insert(key.into(), value.clone());
                }
            }
            filtered
        }
        _ => return None,
    };
    if let Some(n) = name {
        out.extend_from_slice(b"event: ");
        out.extend_from_slice(n.as_bytes());
        out.push(b'\n');
    }
    out.extend_from_slice(b"data: ");
    serde_json::to_writer(&mut *out, &clean.0).ok()?;
    out.extend_from_slice(b"\n\n");
    Some(out)
}
fn sanitize_chunk(
    kind: SseKind,
    object: &Map<String, Value>,
    usage: &mut Option<UpstreamUsage>,
    allowed_tools: &[String],
    tool_call_names: &mut std::collections::BTreeMap<u64, String>,
) -> Result<Value, SseError> {
    let mut out = Map::new();
    for key in ["id", "object", "model"] {
        if let Some(value) = object.get(key).and_then(Value::as_str) {
            out.insert(key.to_string(), Value::String(value.to_string()));
        }
    }
    if let Some(created) = object.get("created").and_then(Value::as_u64) {
        out.insert("created".to_string(), Value::from(created));
    }
    let choices = object
        .get("choices")
        .and_then(Value::as_array)
        .ok_or(SseError::Malformed)?;
    if choices.len() > MAX_CHOICES {
        return Err(SseError::Malformed);
    }
    let mut sanitized = Vec::with_capacity(choices.len());
    for choice in choices {
        sanitized.push(sanitize_choice(
            kind,
            choice,
            allowed_tools,
            tool_call_names,
        )?);
    }
    out.insert("choices".to_string(), Value::Array(sanitized));
    if let Some(found) = object.get("usage").and_then(usage_from) {
        *usage = Some(found);
        out.insert(
            "usage".to_string(),
            crate::chat::detailed_usage(object, found).map_err(|_| SseError::Malformed)?,
        );
    }
    Ok(Value::Object(out))
}

fn sanitize_choice(
    kind: SseKind,
    choice: &Value,
    allowed_tools: &[String],
    tool_call_names: &mut std::collections::BTreeMap<u64, String>,
) -> Result<Value, SseError> {
    let obj = choice.as_object().ok_or(SseError::Malformed)?;
    let index = obj.get("index").and_then(Value::as_u64).unwrap_or(0);
    let finish_reason = obj.get("finish_reason").and_then(Value::as_str);
    match kind {
        SseKind::Chat => {
            let delta = match obj.get("delta") {
                None | Some(Value::Null) => None,
                Some(Value::Object(delta)) => Some(delta),
                Some(_) => return Err(SseError::Malformed),
            };
            let role = delta.and_then(|d| d.get("role")).and_then(Value::as_str);
            let content = delta.and_then(|d| d.get("content")).and_then(Value::as_str);
            let mut delta_out = Map::new();
            delta_out.insert(
                "role".to_string(),
                role.map_or(Value::Null, |r| Value::String(r.to_string())),
            );
            delta_out.insert(
                "content".to_string(),
                content.map_or(Value::Null, |c| Value::String(c.to_string())),
            );
            if let Some(d) = delta {
                crate::chat::copy_string(d, "reasoning_content", &mut delta_out);
                if d.contains_key("function_call") {
                    return Err(SseError::Malformed);
                }
            }
            if let Some(raw_calls) = delta
                .and_then(|d| d.get("tool_calls"))
                .and_then(Value::as_array)
            {
                if allowed_tools.is_empty() && !raw_calls.is_empty() {
                    return Err(SseError::Malformed);
                }
                if raw_calls.len() > MAX_STREAM_TOOL_CALLS {
                    return Err(SseError::Malformed);
                }
                let mut sanitized_calls = Vec::with_capacity(raw_calls.len());
                for raw_call in raw_calls {
                    sanitized_calls.push(sanitize_delta_tool_call(
                        raw_call,
                        allowed_tools,
                        tool_call_names,
                    )?);
                }
                if !sanitized_calls.is_empty() {
                    delta_out.insert("tool_calls".to_string(), Value::Array(sanitized_calls));
                }
            }
            Ok(json!({
                "index": index,
                "delta": Value::Object(delta_out),
                "finish_reason": finish_reason,
            }))
        }
        SseKind::Completion => {
            let text = obj.get("text").and_then(Value::as_str);
            Ok(json!({
                "index": index,
                "text": text,
                "finish_reason": finish_reason,
            }))
        }
        SseKind::Messages | SseKind::Responses { .. } => Err(SseError::Malformed),
    }
}

struct ResponsesSanitizeCtx<'a> {
    expected_model: &'a str,
    allowed_tools: &'a [String],
    require_tool_call: bool,
    allow_parallel_tool_calls: bool,
}

#[allow(clippy::too_many_arguments)]
fn sanitize_responses_event(
    event_type: &str,
    object: &Map<String, Value>,
    expected_model: &str,
    allowed_tools: &[String],
    require_tool_call: bool,
    allow_parallel_tool_calls: bool,
    state: &mut ResponsesStreamState,
    usage: &mut Option<UpstreamUsage>,
) -> Result<(ZeroizingValue, bool), SseError> {
    let ctx = ResponsesSanitizeCtx {
        expected_model,
        allowed_tools,
        require_tool_call,
        allow_parallel_tool_calls,
    };
    match event_type {
        "response.created" | "response.in_progress" => {
            let val = sanitize_response_lifecycle(event_type, object, &ctx, state)?;
            Ok((val, false))
        }
        "response.output_item.added" => {
            let val = sanitize_output_item_added(object, &ctx, state)?;
            Ok((val, false))
        }
        "response.content_part.added" => {
            let val = sanitize_content_part_added(object, state)?;
            Ok((val, false))
        }
        "response.output_text.delta" => {
            let val = sanitize_output_text_delta(object, state)?;
            Ok((val, false))
        }
        "response.output_text.done" => {
            let val = sanitize_output_text_done(object, state)?;
            Ok((val, false))
        }
        "response.content_part.done" => {
            let val = sanitize_content_part_done(object, state)?;
            Ok((val, false))
        }
        "response.function_call_arguments.delta" => {
            let val = sanitize_fc_args_delta(object, state)?;
            Ok((val, false))
        }
        "response.function_call_arguments.done" => {
            let val = sanitize_fc_args_done(object, state)?;
            Ok((val, false))
        }
        "response.output_item.done" => {
            let val = sanitize_output_item_done(object, state)?;
            Ok((val, false))
        }
        "response.completed" | "response.incomplete" => {
            let val = sanitize_response_terminal(event_type, object, &ctx, state, usage)?;
            Ok((val, true))
        }
        _ => Err(SseError::Malformed),
    }
}

fn copy_sequence_number(
    object: &Map<String, Value>,
    out: &mut Map<String, Value>,
) -> Result<(), SseError> {
    if let Some(val) = object.get("sequence_number").filter(|v| !v.is_null()) {
        let seq = val
            .as_u64()
            .filter(|v| *v <= MAX_SAFE_INT)
            .ok_or(SseError::Malformed)?;
        out.insert("sequence_number".to_string(), Value::from(seq));
    }
    Ok(())
}

fn validate_item_id(val: Option<&Value>) -> Result<&str, SseError> {
    val.and_then(Value::as_str)
        .filter(|s| !s.is_empty() && s.len() <= MAX_RESPONSE_ITEM_ID_BYTES)
        .ok_or(SseError::Malformed)
}

fn validate_response_id<'a>(
    val: Option<&'a Value>,
    recorded: &mut Option<String>,
) -> Result<&'a str, SseError> {
    let id = val
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty() && s.len() <= MAX_IDENTIFIER_BYTES)
        .ok_or(SseError::Malformed)?;
    if let Some(existing) = recorded.as_deref() {
        if existing != id {
            return Err(SseError::Malformed);
        }
    } else {
        *recorded = Some(id.to_string());
    }
    Ok(id)
}

fn slot_index(val: Option<&Value>) -> Result<(u64, usize), SseError> {
    let idx = val.and_then(Value::as_u64).ok_or(SseError::Malformed)?;
    let pos = usize::try_from(idx).map_err(|_| SseError::Malformed)?;
    Ok((idx, pos))
}

fn open_message_slot_mut<'a>(
    state: &'a mut ResponsesStreamState,
    pos: usize,
    item_id: &str,
) -> Result<&'a mut MessageSlot, SseError> {
    let Some(OutputSlot::Message(slot)) = state.slots.get_mut(pos) else {
        return Err(SseError::Malformed);
    };
    if slot.closed || slot.item_id != item_id {
        return Err(SseError::Malformed);
    }
    Ok(slot)
}

fn open_fc_slot_mut<'a>(
    state: &'a mut ResponsesStreamState,
    pos: usize,
    item_id: &str,
) -> Result<&'a mut FunctionCallSlot, SseError> {
    let Some(OutputSlot::FunctionCall(slot)) = state.slots.get_mut(pos) else {
        return Err(SseError::Malformed);
    };
    if slot.closed || slot.item_id != item_id {
        return Err(SseError::Malformed);
    }
    Ok(slot)
}

fn sanitize_response_lifecycle(
    event_type: &str,
    object: &Map<String, Value>,
    ctx: &ResponsesSanitizeCtx<'_>,
    state: &mut ResponsesStreamState,
) -> Result<ZeroizingValue, SseError> {
    let resp = object
        .get("response")
        .and_then(Value::as_object)
        .ok_or(SseError::Malformed)?;
    if resp.get("error").is_some_and(|v| !v.is_null()) {
        return Err(SseError::UpstreamErrorEvent);
    }
    let id = validate_response_id(resp.get("id"), &mut state.response_id)?;
    if resp.get("object").and_then(Value::as_str) != Some("response") {
        return Err(SseError::Malformed);
    }
    if resp.get("model").and_then(Value::as_str) != Some(ctx.expected_model) {
        return Err(SseError::Malformed);
    }
    let status = match resp.get("status").filter(|v| !v.is_null()) {
        None => None,
        Some(val) => {
            let s = val.as_str().ok_or(SseError::Malformed)?;
            if s == "failed" {
                return Err(SseError::UpstreamErrorEvent);
            }
            if !matches!(s, "in_progress" | "queued" | "created") {
                return Err(SseError::Malformed);
            }
            Some(s)
        }
    };
    let created_at = match resp.get("created_at").filter(|v| !v.is_null()) {
        None => None,
        Some(val) => Some(
            val.as_u64()
                .filter(|v| *v <= MAX_SAFE_INT)
                .ok_or(SseError::Malformed)?,
        ),
    };

    let mut resp_out = Map::new();
    resp_out.insert("id".to_string(), Value::String(id.to_string()));
    resp_out.insert("object".to_string(), Value::String("response".to_string()));
    if let Some(ts) = created_at {
        resp_out.insert("created_at".to_string(), Value::from(ts));
    }
    if let Some(st) = status {
        resp_out.insert("status".to_string(), Value::String(st.to_string()));
    }
    resp_out.insert(
        "model".to_string(),
        Value::String(ctx.expected_model.to_string()),
    );
    resp_out.insert("output".to_string(), Value::Array(Vec::new()));

    let mut out = Map::new();
    out.insert("type".to_string(), Value::String(event_type.to_string()));
    copy_sequence_number(object, &mut out)?;
    out.insert("response".to_string(), Value::Object(resp_out));
    Ok(ZeroizingValue(Value::Object(out)))
}

fn sanitize_output_item_added(
    object: &Map<String, Value>,
    ctx: &ResponsesSanitizeCtx<'_>,
    state: &mut ResponsesStreamState,
) -> Result<ZeroizingValue, SseError> {
    let (output_index, pos) = slot_index(object.get("output_index"))?;
    if pos != state.slots.len() || state.slots.len() >= MAX_RESPONSE_OUTPUT_ITEMS {
        return Err(SseError::Malformed);
    }
    let item = object
        .get("item")
        .and_then(Value::as_object)
        .ok_or(SseError::Malformed)?;
    let item_id = validate_item_id(item.get("id"))?;
    let status = optional_item_status(item, &["in_progress", "completed"])?;

    let mut item_out = Map::new();
    item_out.insert("id".to_string(), Value::String(item_id.to_string()));
    match item.get("type").and_then(Value::as_str) {
        Some("message") => add_message_slot(item, item_id, status, state, &mut item_out)?,
        Some("function_call") => {
            add_function_call_slot(item, item_id, status, ctx, state, &mut item_out)?;
        }
        _ => return Err(SseError::Malformed),
    }

    let mut out = Map::new();
    out.insert(
        "type".to_string(),
        Value::String("response.output_item.added".to_string()),
    );
    copy_sequence_number(object, &mut out)?;
    out.insert("output_index".to_string(), Value::from(output_index));
    out.insert("item".to_string(), Value::Object(item_out));
    Ok(ZeroizingValue(Value::Object(out)))
}

fn optional_item_status<'a>(
    item: &'a Map<String, Value>,
    allowed: &[&str],
) -> Result<Option<&'a str>, SseError> {
    match item.get("status").filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(val) => {
            let s = val
                .as_str()
                .filter(|s| allowed.contains(s))
                .ok_or(SseError::Malformed)?;
            Ok(Some(s))
        }
    }
}

fn add_message_slot(
    item: &Map<String, Value>,
    item_id: &str,
    status: Option<&str>,
    state: &mut ResponsesStreamState,
    item_out: &mut Map<String, Value>,
) -> Result<(), SseError> {
    if item.get("role").and_then(Value::as_str) != Some("assistant") {
        return Err(SseError::Malformed);
    }
    if let Some(content) = item.get("content").filter(|v| !v.is_null()) {
        if !content.as_array().is_some_and(Vec::is_empty) {
            return Err(SseError::Malformed);
        }
    }
    state.slots.push(OutputSlot::Message(MessageSlot {
        item_id: item_id.to_string(),
        parts: Vec::new(),
        closed: false,
    }));
    item_out.insert("type".to_string(), Value::String("message".to_string()));
    if let Some(st) = status {
        item_out.insert("status".to_string(), Value::String(st.to_string()));
    }
    item_out.insert("role".to_string(), Value::String("assistant".to_string()));
    item_out.insert("content".to_string(), Value::Array(Vec::new()));
    Ok(())
}

fn add_function_call_slot(
    item: &Map<String, Value>,
    item_id: &str,
    status: Option<&str>,
    ctx: &ResponsesSanitizeCtx<'_>,
    state: &mut ResponsesStreamState,
    item_out: &mut Map<String, Value>,
) -> Result<(), SseError> {
    if ctx.allowed_tools.is_empty() {
        return Err(SseError::Malformed);
    }
    let name = item
        .get("name")
        .and_then(Value::as_str)
        .ok_or(SseError::Malformed)?;
    if !ctx.allowed_tools.iter().any(|allowed| allowed == name) {
        return Err(SseError::Malformed);
    }
    let call_id = item
        .get("call_id")
        .and_then(Value::as_str)
        .filter(|id| is_valid_tool_call_id(id))
        .ok_or(SseError::Malformed)?;
    if let Some(args) = item.get("arguments").filter(|v| !v.is_null()) {
        if args.as_str() != Some("") {
            return Err(SseError::Malformed);
        }
    }
    let next_calls = state
        .registered_tool_calls
        .checked_add(1)
        .filter(|count| *count <= MAX_STREAM_TOOL_CALLS)
        .ok_or(SseError::Malformed)?;
    if !ctx.allow_parallel_tool_calls && next_calls > 1 {
        return Err(SseError::Malformed);
    }
    state.registered_tool_calls = next_calls;
    state.slots.push(OutputSlot::FunctionCall(FunctionCallSlot {
        item_id: item_id.to_string(),
        call_id: call_id.to_string(),
        name: name.to_string(),
        args_buf: Zeroizing::new(Vec::new()),
        args_frozen: false,
        closed: false,
    }));
    item_out.insert(
        "type".to_string(),
        Value::String("function_call".to_string()),
    );
    if let Some(st) = status {
        item_out.insert("status".to_string(), Value::String(st.to_string()));
    }
    item_out.insert("call_id".to_string(), Value::String(call_id.to_string()));
    item_out.insert("name".to_string(), Value::String(name.to_string()));
    item_out.insert("arguments".to_string(), Value::String(String::new()));
    Ok(())
}

fn sanitize_content_part_added(
    object: &Map<String, Value>,
    state: &mut ResponsesStreamState,
) -> Result<ZeroizingValue, SseError> {
    let (output_index, pos) = slot_index(object.get("output_index"))?;
    let item_id = validate_item_id(object.get("item_id"))?;
    let (content_index, part_pos) = slot_index(object.get("content_index"))?;
    let part = object
        .get("part")
        .and_then(Value::as_object)
        .ok_or(SseError::Malformed)?;
    if part.get("type").and_then(Value::as_str) != Some("output_text") {
        return Err(SseError::Malformed);
    }
    if let Some(text) = part.get("text").filter(|v| !v.is_null()) {
        if text.as_str() != Some("") {
            return Err(SseError::Malformed);
        }
    }

    let msg_slot = open_message_slot_mut(state, pos, item_id)?;
    if part_pos != msg_slot.parts.len() || msg_slot.parts.len() >= MAX_MESSAGE_CONTENT_PARTS {
        return Err(SseError::Malformed);
    }
    msg_slot.parts.push(MessagePartSlot {
        text_buf: Zeroizing::new(Vec::new()),
        text_frozen: false,
        closed: false,
    });

    let mut out = Map::new();
    out.insert(
        "type".to_string(),
        Value::String("response.content_part.added".to_string()),
    );
    copy_sequence_number(object, &mut out)?;
    out.insert("item_id".to_string(), Value::String(item_id.to_string()));
    out.insert("output_index".to_string(), Value::from(output_index));
    out.insert("content_index".to_string(), Value::from(content_index));
    out.insert(
        "part".to_string(),
        json!({ "type": "output_text", "text": "" }),
    );
    Ok(ZeroizingValue(Value::Object(out)))
}

fn sanitize_output_text_delta(
    object: &Map<String, Value>,
    state: &mut ResponsesStreamState,
) -> Result<ZeroizingValue, SseError> {
    let (output_index, pos) = slot_index(object.get("output_index"))?;
    let item_id = validate_item_id(object.get("item_id"))?;
    let (content_index, part_pos) = slot_index(object.get("content_index"))?;
    let delta = object
        .get("delta")
        .and_then(Value::as_str)
        .ok_or(SseError::Malformed)?;

    let next_accum = state
        .accumulated_text_bytes
        .checked_add(delta.len())
        .filter(|total| *total <= MAX_STREAM_PLAINTEXT_BYTES)
        .ok_or(SseError::StreamTooLarge)?;
    let msg_slot = open_message_slot_mut(state, pos, item_id)?;
    let part = msg_slot
        .parts
        .get_mut(part_pos)
        .ok_or(SseError::Malformed)?;
    if part.closed || part.text_frozen {
        return Err(SseError::Malformed);
    }
    part.text_buf.extend_from_slice(delta.as_bytes());
    state.accumulated_text_bytes = next_accum;

    let mut out = ZeroizingValue(Value::Object(Map::new()));
    if let Value::Object(ref mut map) = out.0 {
        map.insert(
            "type".to_string(),
            Value::String("response.output_text.delta".to_string()),
        );
        copy_sequence_number(object, map)?;
        map.insert("item_id".to_string(), Value::String(item_id.to_string()));
        map.insert("output_index".to_string(), Value::from(output_index));
        map.insert("content_index".to_string(), Value::from(content_index));
        map.insert("delta".to_string(), Value::String(delta.to_string()));
    }
    Ok(out)
}

fn sanitize_output_text_done(
    object: &Map<String, Value>,
    state: &mut ResponsesStreamState,
) -> Result<ZeroizingValue, SseError> {
    let (output_index, pos) = slot_index(object.get("output_index"))?;
    let item_id = validate_item_id(object.get("item_id"))?;
    let (content_index, part_pos) = slot_index(object.get("content_index"))?;
    let text = object
        .get("text")
        .and_then(Value::as_str)
        .ok_or(SseError::Malformed)?;

    let msg_slot = open_message_slot_mut(state, pos, item_id)?;
    let part = msg_slot
        .parts
        .get_mut(part_pos)
        .ok_or(SseError::Malformed)?;
    if part.closed || part.text_frozen || text.as_bytes() != part.text_buf.as_slice() {
        return Err(SseError::Malformed);
    }
    part.text_frozen = true;

    let mut out = Map::new();
    out.insert(
        "type".to_string(),
        Value::String("response.output_text.done".to_string()),
    );
    copy_sequence_number(object, &mut out)?;
    out.insert("item_id".to_string(), Value::String(item_id.to_string()));
    out.insert("output_index".to_string(), Value::from(output_index));
    out.insert("content_index".to_string(), Value::from(content_index));
    Ok(ZeroizingValue(Value::Object(out)))
}

fn sanitize_content_part_done(
    object: &Map<String, Value>,
    state: &mut ResponsesStreamState,
) -> Result<ZeroizingValue, SseError> {
    let (output_index, pos) = slot_index(object.get("output_index"))?;
    let item_id = validate_item_id(object.get("item_id"))?;
    let (content_index, part_pos) = slot_index(object.get("content_index"))?;
    let part = object
        .get("part")
        .and_then(Value::as_object)
        .ok_or(SseError::Malformed)?;
    if part.get("type").and_then(Value::as_str) != Some("output_text") {
        return Err(SseError::Malformed);
    }
    let text = part
        .get("text")
        .and_then(Value::as_str)
        .ok_or(SseError::Malformed)?;

    let msg_slot = open_message_slot_mut(state, pos, item_id)?;
    let part_slot = msg_slot
        .parts
        .get_mut(part_pos)
        .ok_or(SseError::Malformed)?;
    if !part_slot.text_frozen
        || part_slot.closed
        || text.as_bytes() != part_slot.text_buf.as_slice()
    {
        return Err(SseError::Malformed);
    }
    part_slot.closed = true;

    let mut out = Map::new();
    out.insert(
        "type".to_string(),
        Value::String("response.content_part.done".to_string()),
    );
    copy_sequence_number(object, &mut out)?;
    out.insert("item_id".to_string(), Value::String(item_id.to_string()));
    out.insert("output_index".to_string(), Value::from(output_index));
    out.insert("content_index".to_string(), Value::from(content_index));
    out.insert("part".to_string(), json!({ "type": "output_text" }));
    Ok(ZeroizingValue(Value::Object(out)))
}

fn sanitize_fc_args_delta(
    object: &Map<String, Value>,
    state: &mut ResponsesStreamState,
) -> Result<ZeroizingValue, SseError> {
    let (output_index, pos) = slot_index(object.get("output_index"))?;
    let item_id = validate_item_id(object.get("item_id"))?;
    let delta = object
        .get("delta")
        .and_then(Value::as_str)
        .ok_or(SseError::Malformed)?;

    let fc_slot = open_fc_slot_mut(state, pos, item_id)?;
    if fc_slot.args_frozen {
        return Err(SseError::Malformed);
    }
    let next_len = fc_slot
        .args_buf
        .len()
        .checked_add(delta.len())
        .ok_or(SseError::Malformed)?;
    if next_len > MAX_TOOL_ARGUMENTS_BYTES {
        return Err(SseError::Malformed);
    }
    fc_slot.args_buf.extend_from_slice(delta.as_bytes());

    let mut out = Map::new();
    out.insert(
        "type".to_string(),
        Value::String("response.function_call_arguments.delta".to_string()),
    );
    copy_sequence_number(object, &mut out)?;
    out.insert("item_id".to_string(), Value::String(item_id.to_string()));
    out.insert("output_index".to_string(), Value::from(output_index));
    out.insert("delta".to_string(), Value::String(delta.to_string()));
    Ok(ZeroizingValue(Value::Object(out)))
}

fn sanitize_fc_args_done(
    object: &Map<String, Value>,
    state: &mut ResponsesStreamState,
) -> Result<ZeroizingValue, SseError> {
    let (output_index, pos) = slot_index(object.get("output_index"))?;
    let item_id = validate_item_id(object.get("item_id"))?;
    let arguments = object
        .get("arguments")
        .and_then(Value::as_str)
        .filter(|args| args.len() <= MAX_TOOL_ARGUMENTS_BYTES)
        .ok_or(SseError::Malformed)?;

    let fc_slot = open_fc_slot_mut(state, pos, item_id)?;
    if fc_slot.args_frozen || arguments.as_bytes() != fc_slot.args_buf.as_slice() {
        return Err(SseError::Malformed);
    }
    if let Some(name) = object.get("name").filter(|v| !v.is_null()) {
        if name.as_str() != Some(fc_slot.name.as_str()) {
            return Err(SseError::Malformed);
        }
    }
    let parsed_args = ZeroizingValue(
        parse_json_no_duplicate_keys::<Value>(arguments.as_bytes())
            .map_err(|_| SseError::Malformed)?,
    );
    if !parsed_args.is_object() {
        return Err(SseError::Malformed);
    }
    check_json_depth(&parsed_args, MAX_RESPONSE_FORMAT_DEPTH).map_err(|_| SseError::Malformed)?;
    fc_slot.args_frozen = true;

    let mut out = ZeroizingValue(Value::Object(Map::new()));
    if let Value::Object(ref mut map) = out.0 {
        map.insert(
            "type".to_string(),
            Value::String("response.function_call_arguments.done".to_string()),
        );
        copy_sequence_number(object, map)?;
        map.insert("item_id".to_string(), Value::String(item_id.to_string()));
        map.insert("output_index".to_string(), Value::from(output_index));
        map.insert(
            "arguments".to_string(),
            Value::String(arguments.to_string()),
        );
    }
    Ok(out)
}

fn sanitize_output_item_done(
    object: &Map<String, Value>,
    state: &mut ResponsesStreamState,
) -> Result<ZeroizingValue, SseError> {
    let (output_index, pos) = slot_index(object.get("output_index"))?;
    let item = object
        .get("item")
        .and_then(Value::as_object)
        .ok_or(SseError::Malformed)?;
    let item_id = validate_item_id(item.get("id"))?;
    let status = optional_item_status(item, &["completed", "incomplete"])?;

    let mut item_out = Map::new();
    item_out.insert("id".to_string(), Value::String(item_id.to_string()));
    match state.slots.get_mut(pos).ok_or(SseError::Malformed)? {
        OutputSlot::Message(msg_slot) => {
            close_message_slot(msg_slot, item, item_id, status, &mut item_out)?;
        }
        OutputSlot::FunctionCall(fc_slot) => {
            close_function_call_slot(fc_slot, item, item_id, status, &mut item_out)?;
        }
    }

    let mut out = Map::new();
    out.insert(
        "type".to_string(),
        Value::String("response.output_item.done".to_string()),
    );
    copy_sequence_number(object, &mut out)?;
    out.insert("output_index".to_string(), Value::from(output_index));
    out.insert("item".to_string(), Value::Object(item_out));
    Ok(ZeroizingValue(Value::Object(out)))
}

fn close_message_slot(
    msg_slot: &mut MessageSlot,
    item: &Map<String, Value>,
    item_id: &str,
    status: Option<&str>,
    item_out: &mut Map<String, Value>,
) -> Result<(), SseError> {
    if msg_slot.closed || msg_slot.item_id != item_id {
        return Err(SseError::Malformed);
    }
    if item.get("type").and_then(Value::as_str) != Some("message")
        || item.get("role").and_then(Value::as_str) != Some("assistant")
    {
        return Err(SseError::Malformed);
    }
    if !msg_slot
        .parts
        .iter()
        .all(|part| part.closed && part.text_frozen)
    {
        return Err(SseError::Malformed);
    }
    let raw_content = item
        .get("content")
        .and_then(Value::as_array)
        .ok_or(SseError::Malformed)?;
    if raw_content.len() != msg_slot.parts.len() {
        return Err(SseError::Malformed);
    }
    let mut stripped_parts = Vec::with_capacity(msg_slot.parts.len());
    for (raw_part, part_slot) in raw_content.iter().zip(&msg_slot.parts) {
        let p_obj = raw_part.as_object().ok_or(SseError::Malformed)?;
        if p_obj.get("type").and_then(Value::as_str) != Some("output_text") {
            return Err(SseError::Malformed);
        }
        let text = p_obj
            .get("text")
            .and_then(Value::as_str)
            .ok_or(SseError::Malformed)?;
        if text.as_bytes() != part_slot.text_buf.as_slice() {
            return Err(SseError::Malformed);
        }
        stripped_parts.push(json!({ "type": "output_text" }));
    }
    msg_slot.closed = true;

    item_out.insert("type".to_string(), Value::String("message".to_string()));
    if let Some(st) = status {
        item_out.insert("status".to_string(), Value::String(st.to_string()));
    }
    item_out.insert("role".to_string(), Value::String("assistant".to_string()));
    item_out.insert("content".to_string(), Value::Array(stripped_parts));
    Ok(())
}

fn close_function_call_slot(
    fc_slot: &mut FunctionCallSlot,
    item: &Map<String, Value>,
    item_id: &str,
    status: Option<&str>,
    item_out: &mut Map<String, Value>,
) -> Result<(), SseError> {
    if fc_slot.closed || !fc_slot.args_frozen || fc_slot.item_id != item_id {
        return Err(SseError::Malformed);
    }
    if item.get("type").and_then(Value::as_str) != Some("function_call")
        || item.get("name").and_then(Value::as_str) != Some(fc_slot.name.as_str())
        || item.get("call_id").and_then(Value::as_str) != Some(fc_slot.call_id.as_str())
    {
        return Err(SseError::Malformed);
    }
    let arguments = item
        .get("arguments")
        .and_then(Value::as_str)
        .ok_or(SseError::Malformed)?;
    if arguments.as_bytes() != fc_slot.args_buf.as_slice() {
        return Err(SseError::Malformed);
    }
    fc_slot.closed = true;

    item_out.insert(
        "type".to_string(),
        Value::String("function_call".to_string()),
    );
    if let Some(st) = status {
        item_out.insert("status".to_string(), Value::String(st.to_string()));
    }
    item_out.insert(
        "call_id".to_string(),
        Value::String(fc_slot.call_id.clone()),
    );
    item_out.insert("name".to_string(), Value::String(fc_slot.name.clone()));
    item_out.insert(
        "arguments".to_string(),
        Value::String(arguments.to_string()),
    );
    Ok(())
}

fn sanitize_response_terminal(
    event_type: &str,
    object: &Map<String, Value>,
    ctx: &ResponsesSanitizeCtx<'_>,
    state: &mut ResponsesStreamState,
    usage: &mut Option<UpstreamUsage>,
) -> Result<ZeroizingValue, SseError> {
    let is_completed = event_type == "response.completed";
    let expected_status = if is_completed {
        "completed"
    } else {
        "incomplete"
    };
    let resp = object
        .get("response")
        .and_then(Value::as_object)
        .ok_or(SseError::Malformed)?;
    if resp.get("error").is_some_and(|v| !v.is_null()) {
        return Err(SseError::UpstreamErrorEvent);
    }
    let id = validate_response_id(resp.get("id"), &mut state.response_id)?;
    if resp.get("object").and_then(Value::as_str) != Some("response")
        || resp.get("status").and_then(Value::as_str) != Some(expected_status)
        || resp.get("model").and_then(Value::as_str) != Some(ctx.expected_model)
    {
        return Err(SseError::Malformed);
    }
    let found_usage = responses_usage_from(resp.get("usage")).map_err(|_| SseError::Malformed)?;
    *usage = found_usage;

    let raw_output = resp
        .get("output")
        .and_then(Value::as_array)
        .ok_or(SseError::Malformed)?;
    verify_terminal_slots(is_completed, raw_output.len(), &state.slots)?;

    let created_at = match resp.get("created_at").filter(|v| !v.is_null()) {
        None => None,
        Some(val) => Some(
            val.as_u64()
                .filter(|v| *v <= MAX_SAFE_INT)
                .ok_or(SseError::Malformed)?,
        ),
    };
    let mut out_guard = ZeroizingValue(Value::Object(Map::new()));
    if let Value::Object(ref mut out_map) = out_guard.0 {
        out_map.insert("type".to_string(), Value::String(event_type.to_string()));
        copy_sequence_number(object, out_map)?;
    }

    let mut sanitized_output = ZeroizingValue(Value::Array(Vec::with_capacity(raw_output.len())));
    let mut verified_tool_calls: usize = 0;
    for (raw_item, slot) in raw_output.iter().zip(&state.slots) {
        let mut item_val =
            verify_terminal_output_item(raw_item, slot, is_completed, &mut verified_tool_calls)?;
        if let Value::Array(ref mut items) = sanitized_output.0 {
            items.push(std::mem::take(&mut item_val.0));
        }
    }
    if is_completed && ctx.require_tool_call && verified_tool_calls == 0 {
        return Err(SseError::Malformed);
    }
    if !ctx.allow_parallel_tool_calls && verified_tool_calls > 1 {
        return Err(SseError::Malformed);
    }

    let mut resp_guard = ZeroizingValue(Value::Object(Map::new()));
    if let Value::Object(ref mut resp_out) = resp_guard.0 {
        resp_out.insert("id".to_string(), Value::String(id.to_string()));
        resp_out.insert("object".to_string(), Value::String("response".to_string()));
        if let Some(ts) = created_at {
            resp_out.insert("created_at".to_string(), Value::from(ts));
        }
        resp_out.insert(
            "status".to_string(),
            Value::String(expected_status.to_string()),
        );
        resp_out.insert(
            "model".to_string(),
            Value::String(ctx.expected_model.to_string()),
        );
        if let Value::Array(ref mut items) = sanitized_output.0 {
            resp_out.insert("output".to_string(), Value::Array(std::mem::take(items)));
        }
        if let Some(u) = found_usage {
            resp_out.insert("usage".to_string(), responses_usage_json(u));
        }
    }
    if let Value::Object(ref mut out_map) = out_guard.0 {
        out_map.insert("response".to_string(), std::mem::take(&mut resp_guard.0));
    }
    Ok(out_guard)
}

fn verify_terminal_slots(
    is_completed: bool,
    output_len: usize,
    slots: &[OutputSlot],
) -> Result<(), SseError> {
    if is_completed {
        if output_len != slots.len() {
            return Err(SseError::Malformed);
        }
        for slot in slots {
            match slot {
                OutputSlot::Message(msg) => {
                    if !msg.closed || !msg.parts.iter().all(|p| p.closed && p.text_frozen) {
                        return Err(SseError::Malformed);
                    }
                }
                OutputSlot::FunctionCall(fc) => {
                    if !fc.closed || !fc.args_frozen {
                        return Err(SseError::Malformed);
                    }
                }
            }
        }
    } else {
        for slot in slots {
            if let OutputSlot::FunctionCall(fc) = slot {
                if !fc.closed || !fc.args_frozen {
                    return Err(SseError::Malformed);
                }
            }
        }
        if output_len > slots.len() {
            return Err(SseError::Malformed);
        }
    }
    Ok(())
}

fn verify_terminal_output_item(
    raw_item: &Value,
    slot: &OutputSlot,
    is_completed: bool,
    verified_tool_calls: &mut usize,
) -> Result<ZeroizingValue, SseError> {
    let obj = raw_item.as_object().ok_or(SseError::Malformed)?;
    let status = optional_item_status(obj, &["completed", "incomplete"])?;
    match slot {
        OutputSlot::Message(msg_slot) => {
            verify_terminal_message_item(obj, msg_slot, status, is_completed)
        }
        OutputSlot::FunctionCall(fc_slot) => {
            verify_terminal_fc_item(obj, fc_slot, status, verified_tool_calls)
        }
    }
}

fn verify_terminal_message_item(
    obj: &Map<String, Value>,
    msg_slot: &MessageSlot,
    status: Option<&str>,
    is_completed: bool,
) -> Result<ZeroizingValue, SseError> {
    if obj.get("type").and_then(Value::as_str) != Some("message")
        || obj.get("role").and_then(Value::as_str) != Some("assistant")
        || validate_item_id(obj.get("id"))? != msg_slot.item_id
    {
        return Err(SseError::Malformed);
    }
    let raw_content = obj
        .get("content")
        .and_then(Value::as_array)
        .ok_or(SseError::Malformed)?;
    if is_completed {
        if raw_content.len() != msg_slot.parts.len() {
            return Err(SseError::Malformed);
        }
    } else if raw_content.len() > msg_slot.parts.len() {
        return Err(SseError::Malformed);
    }
    let mut content_guard = ZeroizingValue(Value::Array(Vec::with_capacity(raw_content.len())));
    for (raw_part, part_slot) in raw_content.iter().zip(&msg_slot.parts) {
        let p_obj = raw_part.as_object().ok_or(SseError::Malformed)?;
        if p_obj.get("type").and_then(Value::as_str) != Some("output_text") {
            return Err(SseError::Malformed);
        }
        let text = p_obj
            .get("text")
            .and_then(Value::as_str)
            .ok_or(SseError::Malformed)?;
        if text.as_bytes() != part_slot.text_buf.as_slice() {
            return Err(SseError::Malformed);
        }
        if let Value::Array(ref mut content_out) = content_guard.0 {
            content_out.push(json!({
                "type": "output_text",
                "text": text,
            }));
        }
    }
    let mut out = ZeroizingValue(Value::Object(Map::new()));
    if let Value::Object(ref mut map) = out.0 {
        map.insert("id".to_string(), Value::String(msg_slot.item_id.clone()));
        map.insert("type".to_string(), Value::String("message".to_string()));
        if let Some(st) = status {
            map.insert("status".to_string(), Value::String(st.to_string()));
        }
        map.insert("role".to_string(), Value::String("assistant".to_string()));
        if let Value::Array(ref mut content_out) = content_guard.0 {
            map.insert(
                "content".to_string(),
                Value::Array(std::mem::take(content_out)),
            );
        }
    }
    Ok(out)
}

fn verify_terminal_fc_item(
    obj: &Map<String, Value>,
    fc_slot: &FunctionCallSlot,
    status: Option<&str>,
    verified_tool_calls: &mut usize,
) -> Result<ZeroizingValue, SseError> {
    if !fc_slot.closed || !fc_slot.args_frozen {
        return Err(SseError::Malformed);
    }
    if obj.get("type").and_then(Value::as_str) != Some("function_call")
        || validate_item_id(obj.get("id"))? != fc_slot.item_id
        || obj.get("name").and_then(Value::as_str) != Some(fc_slot.name.as_str())
        || obj.get("call_id").and_then(Value::as_str) != Some(fc_slot.call_id.as_str())
    {
        return Err(SseError::Malformed);
    }
    let arguments = obj
        .get("arguments")
        .and_then(Value::as_str)
        .ok_or(SseError::Malformed)?;
    if arguments.as_bytes() != fc_slot.args_buf.as_slice() {
        return Err(SseError::Malformed);
    }
    *verified_tool_calls = verified_tool_calls.saturating_add(1);
    let mut out = ZeroizingValue(Value::Object(Map::new()));
    if let Value::Object(ref mut map) = out.0 {
        map.insert("id".to_string(), Value::String(fc_slot.item_id.clone()));
        map.insert(
            "type".to_string(),
            Value::String("function_call".to_string()),
        );
        if let Some(st) = status {
            map.insert("status".to_string(), Value::String(st.to_string()));
        }
        map.insert(
            "call_id".to_string(),
            Value::String(fc_slot.call_id.clone()),
        );
        map.insert("name".to_string(), Value::String(fc_slot.name.clone()));
        map.insert(
            "arguments".to_string(),
            Value::String(arguments.to_string()),
        );
    }
    Ok(out)
}

fn sanitize_delta_tool_call(
    call: &Value,
    allowed_tools: &[String],
    tool_call_names: &mut std::collections::BTreeMap<u64, String>,
) -> Result<Value, SseError> {
    let obj = call.as_object().ok_or(SseError::Malformed)?;
    let index = obj
        .get("index")
        .and_then(Value::as_u64)
        .ok_or(SseError::Malformed)?;
    if index >= u64::try_from(MAX_STREAM_TOOL_CALLS).unwrap_or(64) {
        return Err(SseError::Malformed);
    }
    let mut out = Map::new();
    out.insert("index".to_string(), Value::from(index));
    if let Some(id) = obj.get("id").and_then(Value::as_str) {
        out.insert("id".to_string(), Value::String(id.to_string()));
    }
    if let Some(kind) = obj.get("type").and_then(Value::as_str) {
        if kind != "function" {
            return Err(SseError::Malformed);
        }
        out.insert("type".to_string(), Value::String("function".to_string()));
    }
    if let Some(func) = obj.get("function").and_then(Value::as_object) {
        let mut func_out = Map::new();
        if let Some(name_chunk) = func.get("name").and_then(Value::as_str) {
            let acc = tool_call_names.entry(index).or_default();
            acc.push_str(name_chunk);
            if !allowed_tools
                .iter()
                .any(|allowed| allowed.starts_with(acc.as_str()))
            {
                return Err(SseError::Malformed);
            }
            func_out.insert("name".to_string(), Value::String(name_chunk.to_string()));
        }
        if let Some(args) = func.get("arguments").and_then(Value::as_str) {
            func_out.insert("arguments".to_string(), Value::String(args.to_string()));
        }
        if !func_out.is_empty() {
            out.insert("function".to_string(), Value::Object(func_out));
        }
    }
    Ok(Value::Object(out))
}

/// Fixed, content-free error event emitted in place of any upstream failure.
pub(crate) fn sanitized_error_event(out: &mut Vec<u8>) {
    out.extend_from_slice(b"event: error\ndata: {\"error\":{\"type\":\"upstream_error\"}}\n\n");
}

/// Final receipt event. The receipt JSON is serialized by the caller.
pub(crate) fn receipt_event(receipt_json: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(b"event: oags_receipt\ndata: ");
    out.extend_from_slice(receipt_json);
    out.extend_from_slice(b"\n\n");
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::arithmetic_side_effects)]
mod tests {
    use super::*;

    fn run(
        kind: SseKind,
        include_usage: bool,
        chunks: &[&[u8]],
    ) -> (Result<(), SseError>, Vec<u8>, SseSanitizer) {
        let mut sanitizer = SseSanitizer::new(kind, include_usage, Vec::new(), "m".to_string());
        let mut frames = VecDeque::new();
        let mut result = Ok(());
        for chunk in chunks {
            result = sanitizer.push(chunk, &mut frames);
            if result.is_err() {
                break;
            }
        }
        let out = frames.iter().flat_map(|f| f.iter().copied()).collect();
        (result, out, sanitizer)
    }

    fn chat(chunks: &[&[u8]]) -> (Result<(), SseError>, Vec<u8>, SseSanitizer) {
        run(SseKind::Chat, true, chunks)
    }

    #[test]
    fn forwards_only_allowlisted_fields_and_records_usage() {
        let frame = br#"data: {"id":"c","object":"chat.completion.chunk","model":"m","secret":"x","choices":[{"index":0,"delta":{"role":"assistant","content":"hi","tool_calls":[]},"finish_reason":null,"logprobs":{"a":1}}],"usage":{"prompt_tokens":3,"completion_tokens":2,"junk":9}}

data: [DONE]

"#;
        let (result, out, sanitizer) = chat(&[frame]);
        assert_eq!(result, Ok(()));
        let text = String::from_utf8_lossy(&out).to_string();
        assert!(!text.contains("secret"));
        assert!(!text.contains("logprobs"));
        assert!(!text.contains("tool_calls"));
        assert!(!text.contains("junk"));
        assert!(text.contains("\"content\":\"hi\""));
        assert!(!text.contains("[DONE]"), "the caller writes the terminator");
        assert_eq!(
            sanitizer.usage(),
            Some(UpstreamUsage {
                prompt_tokens: 3,
                completion_tokens: 2
            })
        );
        assert!(sanitizer.is_done());
    }

    #[test]
    fn frames_split_across_chunks_are_reassembled() {
        let (result, out, _) = chat(&[
            b"data: {\"id\":\"a\"",
            b",\"choices\":[]}\n",
            b"\ndata: [DONE]\n\n",
        ]);
        assert_eq!(result, Ok(()));
        assert!(String::from_utf8_lossy(&out).contains("\"id\":\"a\""));
    }

    #[test]
    fn upstream_error_event_and_error_object_are_refused() {
        assert_eq!(
            chat(&[b"event: error\ndata: {\"message\":\"secret\"}\n\n"]).0,
            Err(SseError::UpstreamErrorEvent)
        );
        assert_eq!(
            chat(&[b"data: {\"error\":{\"message\":\"secret\"}}\n\n"]).0,
            Err(SseError::UpstreamErrorEvent)
        );
    }

    #[test]
    fn malformed_and_duplicate_key_frames_are_refused() {
        assert_eq!(chat(&[b"data: {not json}\n\n"]).0, Err(SseError::Malformed));
        assert_eq!(
            chat(&[b"data: {\"id\":\"a\",\"id\":\"b\"}\n\n"]).0,
            Err(SseError::Malformed)
        );
        assert_eq!(chat(&[b"garbage line\n\n"]).0, Err(SseError::Malformed));
    }

    #[test]
    fn frame_without_a_choices_array_is_refused() {
        assert_eq!(
            chat(&[b"data: {\"id\":\"a\"}\n\n"]).0,
            Err(SseError::Malformed)
        );
    }

    #[test]
    fn more_than_one_choice_is_refused() {
        let frame = br#"data: {"choices":[{"index":0,"delta":{}},{"index":1,"delta":{}}]}

"#;
        assert_eq!(chat(&[frame]).0, Err(SseError::Malformed));
    }

    #[test]
    fn completion_kind_emits_text_and_refuses_a_delta_object_shape() {
        let text = br#"data: {"id":"c","object":"text_completion","choices":[{"index":0,"text":"hi","finish_reason":null,"logprobs":null}]}

"#;
        let (result, out, _) = run(SseKind::Completion, true, &[text]);
        assert_eq!(result, Ok(()));
        let out = String::from_utf8_lossy(&out).to_string();
        assert!(out.contains("\"text\":\"hi\""));
        assert!(!out.contains("delta"));
        assert!(!out.contains("logprobs"));

        let chat_shape = br#"data: {"choices":[{"index":0,"delta":"nope"}]}

"#;
        assert_eq!(
            run(SseKind::Chat, true, &[chat_shape]).0,
            Err(SseError::Malformed)
        );
    }

    #[test]
    fn usage_only_frames_and_usage_fields_are_stripped_when_the_client_declined_usage() {
        let frames = br#"data: {"choices":[{"index":0,"delta":{"content":"a"},"finish_reason":null}],"usage":{"prompt_tokens":1,"completion_tokens":1}}

data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}

"#;
        let (result, out, sanitizer) = run(SseKind::Chat, false, &[frames]);
        assert_eq!(result, Ok(()));
        let text = String::from_utf8_lossy(&out).to_string();
        assert!(text.contains("\"content\":\"a\""));
        assert!(!text.contains("usage"));
        assert_eq!(
            sanitizer.usage(),
            Some(UpstreamUsage {
                prompt_tokens: 1,
                completion_tokens: 1
            }),
            "usage is still recorded for settlement"
        );
    }

    #[test]
    fn crlf_delimited_frames_are_sanitized_like_lf_frames() {
        let (result, out, sanitizer) = chat(&[
            b"data: {\"id\":\"a\",\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}\r\n\r\n",
            b"data: [DONE]\r\n\r\n",
        ]);
        assert_eq!(result, Ok(()));
        let text = String::from_utf8_lossy(&out).to_string();
        assert!(text.contains("\"id\":\"a\""));
        assert!(sanitizer.is_done());
    }

    #[test]
    fn done_settles_at_once_and_later_bytes_are_ignored() {
        let (result, out, sanitizer) = chat(&[b"data: [DONE]\n\ndata: {\"id\":\"late\"}\n\n"]);
        assert_eq!(result, Ok(()));
        assert!(sanitizer.is_done());
        assert_eq!(out, b"");
    }

    #[test]
    fn frame_at_the_limit_is_accepted_and_one_byte_more_is_refused() {
        let body = |len: usize| {
            let mut frame = b": ".to_vec();
            frame.resize(len, b'x');
            frame.extend_from_slice(b"\n\n");
            frame
        };
        let at_limit = body(MAX_SSE_FRAME_BYTES);
        assert_eq!(chat(&[&at_limit]).0, Ok(()));
        let over = body(MAX_SSE_FRAME_BYTES.saturating_add(1));
        assert_eq!(chat(&[&over]).0, Err(SseError::FrameTooLarge));
    }

    #[test]
    fn unfinished_frame_is_refused_before_the_buffer_grows_past_the_bound() {
        let mut sanitizer = SseSanitizer::new(SseKind::Chat, true, Vec::new(), "m".to_string());
        let mut frames = VecDeque::new();
        let chunk = vec![b'a'; MAX_SSE_FRAME_BYTES];
        assert_eq!(sanitizer.push(&chunk, &mut frames), Ok(()));
        assert_eq!(
            sanitizer.push(&chunk, &mut frames),
            Err(SseError::FrameTooLarge)
        );
        assert!(sanitizer.pending.len() <= MAX_SSE_FRAME_BYTES + MAX_DELIMITER_BYTES);
    }

    #[test]
    fn sanitized_frame_over_the_plaintext_limit_is_refused() {
        // The sanitizer adds null fields that the upstream frame omitted. A frame that sits at the
        // upstream limit therefore grows past the plaintext limit once it is rebuilt.
        let prefix = "data: {\"choices\":[{\"delta\":{\"content\":\"";
        let suffix = "\"}}]}\n\n";
        let fill = MAX_SSE_FRAME_BYTES - prefix.len() - suffix.len() - 2;
        let frame = format!("{prefix}{}{suffix}", "a".repeat(fill));
        assert_eq!(chat(&[frame.as_bytes()]).0, Err(SseError::FrameTooLarge));
    }

    #[test]
    fn stream_total_is_capped_at_sixteen_mebibytes() {
        let frame = format!(
            "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n",
            "a".repeat(60 * 1024)
        );
        let bytes = frame.as_bytes();
        let mut sanitizer = SseSanitizer::new(SseKind::Chat, true, Vec::new(), "m".to_string());
        let mut frames = VecDeque::new();
        let mut refused = None;
        for count in 0..400 {
            if let Err(err) = sanitizer.push(bytes, &mut frames) {
                refused = Some((count, err));
                break;
            }
        }
        let (count, err) = refused.unwrap_or((usize::MAX, SseError::Malformed));
        assert_eq!(err, SseError::StreamTooLarge);
        assert!(count > 200, "the cap admits roughly 16 MiB of frames first");
    }

    #[test]
    fn comments_and_keepalives_are_dropped() {
        let (result, out, _) = chat(&[b": keep-alive\n\n"]);
        assert_eq!(result, Ok(()));
        assert_eq!(out, b"");
    }

    #[test]
    fn sanitized_error_and_receipt_events_have_fixed_shape() {
        let mut out = Vec::new();
        sanitized_error_event(&mut out);
        assert_eq!(
            out,
            b"event: error\ndata: {\"error\":{\"type\":\"upstream_error\"}}\n\n".to_vec()
        );
        let mut receipt = Vec::new();
        receipt_event(b"{\"seq\":1}", &mut receipt);
        assert_eq!(
            receipt,
            b"event: oags_receipt\ndata: {\"seq\":1}\n\n".to_vec()
        );
    }

    #[test]
    fn chat_delta_tool_calls_are_allowlisted_and_extra_fields_dropped() {
        let frame = b"data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"extra\":\"drop\",\"function\":{\"name\":\"run_sql\",\"arguments\":\"{\\\"sql\\\":\",\"leaked\":\"drop\"}}]},\"finish_reason\":null}]}\n\n";
        let mut sanitizer = SseSanitizer::new(
            SseKind::Chat,
            true,
            vec!["run_sql".to_string()],
            "m".to_string(),
        );
        let mut frames = VecDeque::new();
        assert_eq!(sanitizer.push(frame, &mut frames), Ok(()));
        let out: Vec<u8> = frames.into_iter().flat_map(|f| f.to_vec()).collect();
        let text = String::from_utf8_lossy(&out);
        assert!(text.contains("\"tool_calls\""));
        assert!(text.contains("\"call_1\""));
        assert!(text.contains("\"run_sql\""));
        assert!(!text.contains("\"extra\""));
        assert!(!text.contains("\"leaked\""));

        // Undeclared tool name and out-of-bounds index must fail closed.
        let mut no_tools = SseSanitizer::new(SseKind::Chat, true, Vec::new(), "m".to_string());
        let mut f2 = VecDeque::new();
        assert_eq!(no_tools.push(frame, &mut f2), Err(SseError::Malformed));

        let bad_idx = b"data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"index\":999,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"run_sql\",\"arguments\":\"{}\"}}]},\"finish_reason\":null}]}\n\n";
        let mut s_idx = SseSanitizer::new(
            SseKind::Chat,
            true,
            vec!["run_sql".to_string()],
            "m".to_string(),
        );
        let mut f3 = VecDeque::new();
        assert_eq!(s_idx.push(bad_idx, &mut f3), Err(SseError::Malformed));
    }

    fn resp_event(name: &str, payload: &Value) -> Vec<u8> {
        format!("event: {name}\ndata: {payload}\n\n").into_bytes()
    }

    fn run_responses(
        require_tool_call: bool,
        allow_parallel_tool_calls: bool,
        allowed_tools: Vec<String>,
        chunks: &[&[u8]],
    ) -> (Result<(), SseError>, Vec<u8>, SseSanitizer) {
        let mut sanitizer = SseSanitizer::new(
            SseKind::Responses {
                require_tool_call,
                allow_parallel_tool_calls,
            },
            true,
            allowed_tools,
            "m".to_string(),
        );
        let mut frames = VecDeque::new();
        let mut result = Ok(());
        for chunk in chunks {
            result = sanitizer.push(chunk, &mut frames);
            if result.is_err() {
                break;
            }
        }
        let out = frames.iter().flat_map(|f| f.iter().copied()).collect();
        (result, out, sanitizer)
    }

    #[test]
    fn responses_sse_message_flow_strips_middle_done_text_and_allows_over_64kib_and_1mib_cap() {
        let big_part_a = "A".repeat(40 * 1024);
        let big_part_b = "B".repeat(40 * 1024);
        let full_text = format!("{big_part_a}{big_part_b}");
        assert!(full_text.len() > 64 * 1024);

        let frames: Vec<Vec<u8>> = vec![
            resp_event(
                "response.created",
                &json!({"type":"response.created","sequence_number":0,"response":{"id":"resp_1","object":"response","created_at":1,"status":"in_progress","model":"m","output":[]}}),
            ),
            resp_event(
                "response.in_progress",
                &json!({"type":"response.in_progress","sequence_number":1,"response":{"id":"resp_1","object":"response","status":"in_progress","model":"m","output":[]}}),
            ),
            resp_event(
                "response.output_item.added",
                &json!({"type":"response.output_item.added","sequence_number":2,"output_index":0,"item":{"id":"msg_1","type":"message","status":"in_progress","role":"assistant","content":[]}}),
            ),
            resp_event(
                "response.content_part.added",
                &json!({"type":"response.content_part.added","sequence_number":3,"item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":"","annotations":["drop"]}}),
            ),
            resp_event(
                "response.output_text.delta",
                &json!({"type":"response.output_text.delta","sequence_number":4,"item_id":"msg_1","output_index":0,"content_index":0,"delta":big_part_a,"logprobs":["drop"]}),
            ),
            resp_event(
                "response.output_text.delta",
                &json!({"type":"response.output_text.delta","sequence_number":5,"item_id":"msg_1","output_index":0,"content_index":0,"delta":big_part_b}),
            ),
            resp_event(
                "response.output_text.done",
                &json!({"type":"response.output_text.done","sequence_number":6,"item_id":"msg_1","output_index":0,"content_index":0,"text":full_text}),
            ),
            resp_event(
                "response.content_part.done",
                &json!({"type":"response.content_part.done","sequence_number":7,"item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":full_text,"annotations":["drop"]}}),
            ),
            resp_event(
                "response.output_item.done",
                &json!({"type":"response.output_item.done","sequence_number":8,"output_index":0,"item":{"id":"msg_1","type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":full_text}]}}),
            ),
            resp_event(
                "response.completed",
                &json!({"type":"response.completed","sequence_number":9,"response":{"id":"resp_1","object":"response","created_at":1,"status":"completed","error":null,"model":"m","system_fingerprint":"leak","output":[{"id":"msg_1","type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":full_text,"annotations":["drop"]}]}],"usage":{"input_tokens":10,"output_tokens":20,"total_tokens":30}}}),
            ),
        ];

        let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        let (result, out, sanitizer) = run_responses(false, true, Vec::new(), &refs);
        assert_eq!(result, Ok(()));
        assert!(sanitizer.is_done());
        assert_eq!(
            sanitizer.usage(),
            Some(UpstreamUsage {
                prompt_tokens: 10,
                completion_tokens: 20
            })
        );

        let text = String::from_utf8_lossy(&out);
        assert!(text.contains("event: response.created\ndata: "));
        assert!(text.contains("event: response.completed\ndata: "));
        assert!(!text.contains("annotations"));
        assert!(!text.contains("logprobs"));
        assert!(!text.contains("system_fingerprint"));

        // Intermediate .done events must NOT repeat the 80 KiB text.
        // Only deltas (80 KiB) + terminal response.completed (80 KiB) carry full text (~160 KiB << 400 KiB).
        assert!(out.len() < 180 * 1024, "emitted {} bytes", out.len());

        // Frame at 1 MiB limit succeeds; 1 byte over fails.
        let mut at_limit = b": ".to_vec();
        at_limit.resize(MAX_RESPONSES_SSE_FRAME_BYTES, b'x');
        at_limit.extend_from_slice(b"\n\n");
        assert_eq!(
            run_responses(false, true, Vec::new(), &[&at_limit]).0,
            Ok(())
        );
        let mut over = b": ".to_vec();
        over.resize(MAX_RESPONSES_SSE_FRAME_BYTES + 1, b'x');
        over.extend_from_slice(b"\n\n");
        assert_eq!(
            run_responses(false, true, Vec::new(), &[&over]).0,
            Err(SseError::FrameTooLarge)
        );
    }

    #[test]
    fn responses_sse_tool_call_verification_and_policy_parity() {
        let args1 = "{\"sql\":\"SELECT 1\"}";
        let ok_frames: Vec<Vec<u8>> = vec![
            resp_event(
                "response.created",
                &json!({"type":"response.created","response":{"id":"r1","object":"response","status":"in_progress","model":"m","output":[]}}),
            ),
            resp_event(
                "response.output_item.added",
                &json!({"type":"response.output_item.added","output_index":0,"item":{"id":"fc_1","type":"function_call","status":"in_progress","call_id":"call_1","name":"run_sql","arguments":""}}),
            ),
            resp_event(
                "response.function_call_arguments.delta",
                &json!({"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"delta":"{\"sql\":"}),
            ),
            resp_event(
                "response.function_call_arguments.delta",
                &json!({"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"delta":"\"SELECT 1\"}"}),
            ),
            resp_event(
                "response.function_call_arguments.done",
                &json!({"type":"response.function_call_arguments.done","item_id":"fc_1","output_index":0,"arguments":args1}),
            ),
            resp_event(
                "response.output_item.done",
                &json!({"type":"response.output_item.done","output_index":0,"item":{"id":"fc_1","type":"function_call","status":"completed","call_id":"call_1","name":"run_sql","arguments":args1}}),
            ),
            resp_event(
                "response.completed",
                &json!({"type":"response.completed","response":{"id":"r1","object":"response","status":"completed","model":"m","output":[{"id":"fc_1","type":"function_call","status":"completed","call_id":"call_1","name":"run_sql","arguments":args1}],"usage":{"input_tokens":5,"output_tokens":3,"total_tokens":8}}}),
            ),
        ];
        let refs: Vec<&[u8]> = ok_frames.iter().map(Vec::as_slice).collect();
        let (outcome, _, sanitizer) =
            run_responses(true, false, vec!["run_sql".to_string()], &refs);
        assert_eq!(outcome, Ok(()));
        assert!(sanitizer.is_done());

        // Mid-stream parallel_tool_calls: false rejects second function_call immediately.
        let second_fc = resp_event(
            "response.output_item.added",
            &json!({"type":"response.output_item.added","output_index":1,"item":{"id":"fc_2","type":"function_call","call_id":"call_2","name":"run_sql","arguments":""}}),
        );
        let mut with_second: Vec<&[u8]> = ok_frames[..6].iter().map(Vec::as_slice).collect();
        with_second.push(&second_fc);
        assert_eq!(
            run_responses(false, false, vec!["run_sql".to_string()], &with_second).0,
            Err(SseError::Malformed)
        );

        // require_tool_call: true fails on response.completed with only a message item.
        let msg_only: Vec<Vec<u8>> = vec![
            resp_event(
                "response.output_item.added",
                &json!({"type":"response.output_item.added","output_index":0,"item":{"id":"msg_1","type":"message","role":"assistant","content":[]}}),
            ),
            resp_event(
                "response.content_part.added",
                &json!({"type":"response.content_part.added","item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":""}}),
            ),
            resp_event(
                "response.output_text.delta",
                &json!({"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"hi"}),
            ),
            resp_event(
                "response.output_text.done",
                &json!({"type":"response.output_text.done","item_id":"msg_1","output_index":0,"content_index":0,"text":"hi"}),
            ),
            resp_event(
                "response.content_part.done",
                &json!({"type":"response.content_part.done","item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":"hi"}}),
            ),
            resp_event(
                "response.output_item.done",
                &json!({"type":"response.output_item.done","output_index":0,"item":{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}}),
            ),
            resp_event(
                "response.completed",
                &json!({"type":"response.completed","response":{"id":"r1","object":"response","status":"completed","model":"m","output":[{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}]}}),
            ),
        ];
        let msg_refs: Vec<&[u8]> = msg_only.iter().map(Vec::as_slice).collect();
        assert_eq!(
            run_responses(true, true, vec!["run_sql".to_string()], &msg_refs).0,
            Err(SseError::Malformed)
        );
    }

    #[test]
    fn responses_sse_rejects_mismatches_mutations_reasoning_and_incomplete_tools() {
        // 1. event: header mismatch and duplicate event: header
        assert_eq!(
            run_responses(
                false,
                true,
                Vec::new(),
                &[b"event: response.in_progress\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"model\":\"m\"}}\n\n"]
            )
            .0,
            Err(SseError::Malformed)
        );
        assert_eq!(
            run_responses(
                false,
                true,
                Vec::new(),
                &[b"event: response.created\nevent: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"model\":\"m\"}}\n\n"]
            )
            .0,
            Err(SseError::Malformed)
        );

        // 2. response.failed and response.reasoning_* rejected fail-closed
        assert_eq!(
            run_responses(
                false,
                true,
                Vec::new(),
                &[b"event: response.failed\ndata: {\"type\":\"response.failed\"}\n\n"]
            )
            .0,
            Err(SseError::UpstreamErrorEvent)
        );
        assert_eq!(
            run_responses(
                false,
                true,
                Vec::new(),
                &[b"event: response.reasoning_summary_text.delta\ndata: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"secret\"}\n\n"]
            )
            .0,
            Err(SseError::Malformed)
        );

        // 3. Premature [DONE] without response.completed rejected
        assert_eq!(
            run_responses(false, true, Vec::new(), &[b"data: [DONE]\n\n"]).0,
            Err(SseError::Malformed)
        );

        // 4. Model mismatch rejected
        let bad_model = resp_event(
            "response.created",
            &json!({"type":"response.created","response":{"id":"r1","object":"response","model":"other"}}),
        );
        assert_eq!(
            run_responses(false, true, Vec::new(), &[&bad_model]).0,
            Err(SseError::Malformed)
        );

        // 5. Delta after output_text.done or byte-equality mismatch on .done rejected
        let added = resp_event(
            "response.output_item.added",
            &json!({"type":"response.output_item.added","output_index":0,"item":{"id":"msg_1","type":"message","role":"assistant","content":[]}}),
        );
        let part_added = resp_event(
            "response.content_part.added",
            &json!({"type":"response.content_part.added","item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":""}}),
        );
        let delta = resp_event(
            "response.output_text.delta",
            &json!({"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"hi"}),
        );
        let bad_text_done = resp_event(
            "response.output_text.done",
            &json!({"type":"response.output_text.done","item_id":"msg_1","output_index":0,"content_index":0,"text":"tampered"}),
        );
        assert_eq!(
            run_responses(
                false,
                true,
                Vec::new(),
                &[&added, &part_added, &delta, &bad_text_done]
            )
            .0,
            Err(SseError::Malformed)
        );
        let good_text_done = resp_event(
            "response.output_text.done",
            &json!({"type":"response.output_text.done","item_id":"msg_1","output_index":0,"content_index":0,"text":"hi"}),
        );
        assert_eq!(
            run_responses(
                false,
                true,
                Vec::new(),
                &[&added, &part_added, &delta, &good_text_done, &delta]
            )
            .0,
            Err(SseError::Malformed)
        );
    }

    #[test]
    fn responses_sse_rejects_tool_mutations_and_incomplete_unclosed_tool_calls() {
        let fc_added = resp_event(
            "response.output_item.added",
            &json!({"type":"response.output_item.added","output_index":0,"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"run_sql","arguments":""}}),
        );
        let fc_delta = resp_event(
            "response.function_call_arguments.delta",
            &json!({"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"delta":"{}"}),
        );
        let fc_done = resp_event(
            "response.function_call_arguments.done",
            &json!({"type":"response.function_call_arguments.done","item_id":"fc_1","output_index":0,"arguments":"{}"}),
        );
        let fc_mismatch = resp_event(
            "response.function_call_arguments.done",
            &json!({"type":"response.function_call_arguments.done","item_id":"fc_1","output_index":0,"arguments":"{\"a\":1}"}),
        );
        let incomplete = resp_event(
            "response.incomplete",
            &json!({"type":"response.incomplete","response":{"id":"r1","object":"response","status":"incomplete","model":"m","output":[]}}),
        );
        assert_eq!(
            run_responses(
                false,
                true,
                vec!["run_sql".to_string()],
                &[&fc_added, &fc_delta, &fc_mismatch]
            )
            .0,
            Err(SseError::Malformed)
        );
        assert_eq!(
            run_responses(
                false,
                true,
                vec!["run_sql".to_string()],
                &[&fc_added, &fc_delta, &fc_done, &fc_delta]
            )
            .0,
            Err(SseError::Malformed)
        );
        assert_eq!(
            run_responses(
                false,
                true,
                vec!["run_sql".to_string()],
                &[&fc_added, &fc_delta, &fc_done, &incomplete]
            )
            .0,
            Err(SseError::Malformed)
        );
    }

    #[test]
    fn responses_sse_requires_output_text_done_event_header_and_handles_split_crlf_at_limit() {
        // M1: content_part.done without preceding output_text.done must be rejected.
        let added = resp_event(
            "response.output_item.added",
            &json!({"type":"response.output_item.added","output_index":0,"item":{"id":"msg_1","type":"message","role":"assistant","content":[]}}),
        );
        let part_added = resp_event(
            "response.content_part.added",
            &json!({"type":"response.content_part.added","item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":""}}),
        );
        let delta = resp_event(
            "response.output_text.delta",
            &json!({"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"hi"}),
        );
        let part_done = resp_event(
            "response.content_part.done",
            &json!({"type":"response.content_part.done","item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":"hi"}}),
        );
        assert_eq!(
            run_responses(
                false,
                true,
                Vec::new(),
                &[&added, &part_added, &delta, &part_done]
            )
            .0,
            Err(SseError::Malformed)
        );

        // L2: data-only Responses frame without `event:` header must be rejected.
        assert_eq!(
            run_responses(
                false,
                true,
                Vec::new(),
                &[b"data: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"model\":\"m\"}}\n\n"]
            )
            .0,
            Err(SseError::Malformed)
        );

        // L1: split \r\n\r\n delimiter at exact max_frame boundary succeeds; 1 payload byte over fails.
        let mut chunk1 = b": ".to_vec();
        chunk1.resize(MAX_RESPONSES_SSE_FRAME_BYTES, b'x');
        chunk1.extend_from_slice(b"\r\n");
        let chunk2 = b"\r\n";
        assert_eq!(
            run_responses(false, true, Vec::new(), &[&chunk1, chunk2]).0,
            Ok(())
        );

        let mut over_chunk1 = b": ".to_vec();
        over_chunk1.resize(MAX_RESPONSES_SSE_FRAME_BYTES + 1, b'x');
        over_chunk1.extend_from_slice(b"\r\n");
        assert_eq!(
            run_responses(false, true, Vec::new(), &[&over_chunk1]).0,
            Err(SseError::FrameTooLarge)
        );
    }
}
