// SPDX-License-Identifier: Apache-2.0

//! Bounded SSE frame sanitizer. Forwards only allowlisted `OpenAI` fields and replaces any
//! upstream `error` event, malformed frame, or oversized frame with a fixed error event.
//!
//! The sanitizer never emits the `data: [DONE]` terminator. The caller writes the terminal
//! event itself, so the same code path serves plaintext and HPKE streams.

use crate::chat::{usage_from, usage_json, UpstreamUsage};
use crate::json_guard::ZeroizingValue;
use ballast_core::schema::parse_json_no_duplicate_keys;
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::time::Duration;
use zeroize::Zeroizing;

/// Largest upstream SSE event accepted, in bytes, before the separator.
pub(crate) const MAX_SSE_FRAME_BYTES: usize = 64 * 1024;
/// Largest sanitized frame the client can receive, before any HPKE padding or sealing.
pub(crate) const MAX_STREAM_PLAINTEXT_FRAME: usize = 64 * 1024;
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

/// Endpoint-specific frame shape. Each kind has its own allowlisted choice fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SseKind {
    /// `chat.completion.chunk` frames carry a `delta` object.
    Chat,
    /// Text completion frames carry a `text` string.
    Completion,
}

/// Why an upstream stream cannot continue. Carries no upstream content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SseError {
    FrameTooLarge,
    StreamTooLarge,
    UpstreamErrorEvent,
    Malformed,
}

/// Incremental sanitizer for one upstream event stream.
#[derive(Debug)]
pub(crate) struct SseSanitizer {
    kind: SseKind,
    include_usage: bool,
    allowed_tools: Vec<String>,
    tool_call_names: std::collections::BTreeMap<u64, String>,
    pending: Zeroizing<Vec<u8>>,
    usage: Option<UpstreamUsage>,
    emitted: usize,
    done: bool,
}

impl SseSanitizer {
    /// Starts a sanitizer for one stream. A `false` `include_usage` strips usage-only frames
    /// and the `usage` field from the client stream. Usage is still recorded for settlement.
    pub(crate) fn new(kind: SseKind, include_usage: bool, allowed_tools: Vec<String>) -> Self {
        Self {
            kind,
            include_usage,
            allowed_tools,
            tool_call_names: std::collections::BTreeMap::new(),
            pending: Zeroizing::new(Vec::new()),
            usage: None,
            emitted: 0,
            done: false,
        }
    }

    /// Consumes upstream bytes and appends each sanitized client frame to `frames`, in order.
    ///
    /// The frame bound is checked before each extension of the buffer. Bytes after `data: [DONE]`
    /// are ignored.
    ///
    /// # Errors
    /// Returns [`SseError`] at the first frame that must not be forwarded.
    pub(crate) fn push(
        &mut self,
        chunk: &[u8],
        frames: &mut VecDeque<Zeroizing<Vec<u8>>>,
    ) -> Result<(), SseError> {
        let mut rest = chunk;
        while !rest.is_empty() && !self.done {
            // The buffer holds at most one unfinished frame, so it never exceeds the frame bound
            // plus one delimiter.
            let room = MAX_SSE_FRAME_BYTES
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
        while !self.done {
            let Some((end, delimiter)) = frame_boundary(&self.pending) else {
                if self.pending.len() > MAX_SSE_FRAME_BYTES {
                    return Err(SseError::FrameTooLarge);
                }
                return Ok(());
            };
            if end > MAX_SSE_FRAME_BYTES {
                return Err(SseError::FrameTooLarge);
            }
            let Some(bytes) = self.pending.get(..end) else {
                return Err(SseError::Malformed);
            };
            let frame = Zeroizing::new(bytes.to_vec());
            self.pending.drain(..end.saturating_add(delimiter));
            self.process_frame(&frame, frames)?;
        }
        Ok(())
    }

    /// Returns the last trusted usage seen in the stream.
    pub(crate) const fn usage(&self) -> Option<UpstreamUsage> {
        self.usage
    }

    /// Returns `true` after the upstream sent `data: [DONE]`.
    pub(crate) const fn is_done(&self) -> bool {
        self.done
    }

    fn process_frame(
        &mut self,
        frame: &[u8],
        frames: &mut VecDeque<Zeroizing<Vec<u8>>>,
    ) -> Result<(), SseError> {
        let text = std::str::from_utf8(frame).map_err(|_| SseError::Malformed)?;
        let mut data = Zeroizing::new(String::new());
        let mut has_data = false;
        for raw_line in text.split('\n') {
            let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            if let Some(event) = line.strip_prefix("event:") {
                return if event.trim() == "error" {
                    Err(SseError::UpstreamErrorEvent)
                } else {
                    Err(SseError::Malformed)
                };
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
            return Ok(());
        }
        if data.as_str() == "[DONE]" {
            self.done = true;
            return Ok(());
        }
        let value = ZeroizingValue(
            parse_json_no_duplicate_keys::<Value>(data.as_bytes())
                .map_err(|_| SseError::Malformed)?,
        );
        let object = value.as_object().ok_or(SseError::Malformed)?;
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
        let usage_only = sanitized
            .get("choices")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty);
        if !self.include_usage {
            if usage_only {
                return Ok(());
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
        if out.len() > MAX_STREAM_PLAINTEXT_FRAME {
            return Err(SseError::FrameTooLarge);
        }
        self.emitted = self
            .emitted
            .checked_add(out.len())
            .filter(|total| *total <= MAX_STREAM_PLAINTEXT_BYTES)
            .ok_or(SseError::StreamTooLarge)?;
        frames.push_back(out);
        Ok(())
    }
}

/// Returns the offset of the earliest `\n\n` or `\r\n\r\n` and the delimiter length.
fn frame_boundary(buf: &[u8]) -> Option<(usize, usize)> {
    (0..buf.len()).find_map(|index| {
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
        out.insert("usage".to_string(), usage_json(found));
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
    }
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
        let mut sanitizer = SseSanitizer::new(kind, include_usage, Vec::new());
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
        let mut sanitizer = SseSanitizer::new(SseKind::Chat, true, Vec::new());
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
        let mut sanitizer = SseSanitizer::new(SseKind::Chat, true, Vec::new());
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
        let mut sanitizer = SseSanitizer::new(SseKind::Chat, true, vec!["run_sql".to_string()]);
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
        let mut no_tools = SseSanitizer::new(SseKind::Chat, true, Vec::new());
        let mut f2 = VecDeque::new();
        assert_eq!(no_tools.push(frame, &mut f2), Err(SseError::Malformed));

        let bad_idx = b"data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"index\":999,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"run_sql\",\"arguments\":\"{}\"}}]},\"finish_reason\":null}]}\n\n";
        let mut s_idx = SseSanitizer::new(SseKind::Chat, true, vec!["run_sql".to_string()]);
        let mut f3 = VecDeque::new();
        assert_eq!(s_idx.push(bad_idx, &mut f3), Err(SseError::Malformed));
    }
}
