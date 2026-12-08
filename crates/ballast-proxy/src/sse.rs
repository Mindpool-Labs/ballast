// SPDX-License-Identifier: Apache-2.0

//! Bounded SSE frame sanitizer. Forwards only allowlisted `OpenAI` fields and replaces any
//! upstream `error` event, malformed frame, or oversized frame with a fixed error event.

use crate::chat::{usage_from, usage_json, UpstreamUsage};
use ballast_core::schema::parse_json_no_duplicate_keys;
use serde_json::{json, Map, Value};
use zeroize::Zeroizing;

/// Largest accepted SSE event, in bytes, before the separator.
pub(crate) const MAX_SSE_FRAME_BYTES: usize = 64 * 1024;

/// Why an upstream stream cannot continue. Carries no upstream content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SseError {
    FrameTooLarge,
    UpstreamErrorEvent,
    Malformed,
}

/// Longest event delimiter accepted: `\r\n\r\n`.
const MAX_DELIMITER_BYTES: usize = 4;

/// Incremental sanitizer for one upstream event stream.
#[derive(Debug, Default)]
pub(crate) struct SseSanitizer {
    pending: Zeroizing<Vec<u8>>,
    usage: Option<UpstreamUsage>,
    done: bool,
}

impl SseSanitizer {
    /// Consumes upstream bytes and appends sanitized client bytes to `out`.
    ///
    /// The frame bound is checked before each extension of the buffer. Bytes after `data: [DONE]`
    /// are ignored.
    ///
    /// # Errors
    /// Returns [`SseError`] at the first frame that must not be forwarded.
    pub(crate) fn push(&mut self, chunk: &[u8], out: &mut Vec<u8>) -> Result<(), SseError> {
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
            self.drain_frames(out)?;
        }
        Ok(())
    }

    fn drain_frames(&mut self, out: &mut Vec<u8>) -> Result<(), SseError> {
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
            self.process_frame(&frame, out)?;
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

    fn process_frame(&mut self, frame: &[u8], out: &mut Vec<u8>) -> Result<(), SseError> {
        let text = std::str::from_utf8(frame).map_err(|_| SseError::Malformed)?;
        let mut data = String::new();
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
        if data == "[DONE]" {
            self.done = true;
            out.extend_from_slice(b"data: [DONE]\n\n");
            return Ok(());
        }
        let value: Value =
            parse_json_no_duplicate_keys(data.as_bytes()).map_err(|_| SseError::Malformed)?;
        let object = value.as_object().ok_or(SseError::Malformed)?;
        if object.contains_key("error") {
            return Err(SseError::UpstreamErrorEvent);
        }
        let sanitized = sanitize_chunk(object, &mut self.usage);
        let json = serde_json::to_vec(&sanitized).map_err(|_| SseError::Malformed)?;
        out.extend_from_slice(b"data: ");
        out.extend_from_slice(&json);
        out.extend_from_slice(b"\n\n");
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

fn sanitize_chunk(object: &Map<String, Value>, usage: &mut Option<UpstreamUsage>) -> Value {
    let mut out = Map::new();
    for key in ["id", "object", "model"] {
        if let Some(value) = object.get(key).and_then(Value::as_str) {
            out.insert(key.to_string(), Value::String(value.to_string()));
        }
    }
    if let Some(created) = object.get("created").and_then(Value::as_u64) {
        out.insert("created".to_string(), Value::from(created));
    }
    if let Some(choices) = object.get("choices").and_then(Value::as_array) {
        let sanitized: Vec<Value> = choices.iter().filter_map(sanitize_delta_choice).collect();
        out.insert("choices".to_string(), Value::Array(sanitized));
    }
    if let Some(found) = object.get("usage").and_then(usage_from) {
        *usage = Some(found);
        out.insert("usage".to_string(), usage_json(found));
    }
    Value::Object(out)
}

fn sanitize_delta_choice(choice: &Value) -> Option<Value> {
    let obj = choice.as_object()?;
    let index = obj.get("index").and_then(Value::as_u64).unwrap_or(0);
    let delta = obj.get("delta").and_then(Value::as_object);
    let role = delta.and_then(|d| d.get("role")).and_then(Value::as_str);
    let content = delta.and_then(|d| d.get("content")).and_then(Value::as_str);
    Some(json!({
        "index": index,
        "delta": { "role": role, "content": content },
        "finish_reason": obj.get("finish_reason").and_then(Value::as_str),
    }))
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
mod tests {
    use super::*;

    fn run(chunks: &[&[u8]]) -> (Result<(), SseError>, Vec<u8>, SseSanitizer) {
        let mut sanitizer = SseSanitizer::default();
        let mut out = Vec::new();
        let mut result = Ok(());
        for chunk in chunks {
            result = sanitizer.push(chunk, &mut out);
            if result.is_err() {
                break;
            }
        }
        (result, out, sanitizer)
    }

    #[test]
    fn forwards_only_allowlisted_fields_and_records_usage() {
        let frame = br#"data: {"id":"c","object":"chat.completion.chunk","model":"m","secret":"x","choices":[{"index":0,"delta":{"role":"assistant","content":"hi","tool_calls":[]},"finish_reason":null,"logprobs":{"a":1}}],"usage":{"prompt_tokens":3,"completion_tokens":2,"junk":9}}

data: [DONE]

"#;
        let (result, out, sanitizer) = run(&[frame]);
        assert_eq!(result, Ok(()));
        let text = String::from_utf8_lossy(&out).to_string();
        assert!(!text.contains("secret"));
        assert!(!text.contains("logprobs"));
        assert!(!text.contains("tool_calls"));
        assert!(!text.contains("junk"));
        assert!(text.contains("\"content\":\"hi\""));
        assert!(text.ends_with("data: [DONE]\n\n"));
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
        let (result, out, _) = run(&[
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
            run(&[b"event: error\ndata: {\"message\":\"secret\"}\n\n"]).0,
            Err(SseError::UpstreamErrorEvent)
        );
        assert_eq!(
            run(&[b"data: {\"error\":{\"message\":\"secret\"}}\n\n"]).0,
            Err(SseError::UpstreamErrorEvent)
        );
    }

    #[test]
    fn malformed_and_duplicate_key_frames_are_refused() {
        assert_eq!(run(&[b"data: {not json}\n\n"]).0, Err(SseError::Malformed));
        assert_eq!(
            run(&[b"data: {\"id\":\"a\",\"id\":\"b\"}\n\n"]).0,
            Err(SseError::Malformed)
        );
        assert_eq!(run(&[b"garbage line\n\n"]).0, Err(SseError::Malformed));
    }

    #[test]
    fn oversized_frame_is_refused_before_buffering_more() {
        let big = vec![b'a'; MAX_SSE_FRAME_BYTES.saturating_add(1)];
        assert_eq!(run(&[&big]).0, Err(SseError::FrameTooLarge));
    }

    #[test]
    fn crlf_delimited_frames_are_sanitized_like_lf_frames() {
        let (result, out, sanitizer) = run(&[
            b"data: {\"id\":\"a\",\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}\r\n\r\n",
            b"data: [DONE]\r\n\r\n",
        ]);
        assert_eq!(result, Ok(()));
        let text = String::from_utf8_lossy(&out).to_string();
        assert!(text.contains("\"id\":\"a\""));
        assert!(text.ends_with("data: [DONE]\n\n"));
        assert!(sanitizer.is_done());
    }

    #[test]
    fn done_settles_at_once_and_later_bytes_are_ignored() {
        let mut sanitizer = SseSanitizer::default();
        let mut out = Vec::new();
        let result = sanitizer.push(b"data: [DONE]\n\ndata: {\"id\":\"late\"}\n\n", &mut out);
        assert_eq!(result, Ok(()));
        assert!(sanitizer.is_done());
        assert_eq!(out, b"data: [DONE]\n\n".to_vec());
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
        assert_eq!(run(&[&at_limit]).0, Ok(()));
        let over = body(MAX_SSE_FRAME_BYTES.saturating_add(1));
        assert_eq!(run(&[&over]).0, Err(SseError::FrameTooLarge));
    }

    #[test]
    fn unfinished_frame_is_refused_before_the_buffer_grows_past_the_bound() {
        let mut sanitizer = SseSanitizer::default();
        let mut out = Vec::new();
        let chunk = vec![b'a'; MAX_SSE_FRAME_BYTES];
        assert_eq!(sanitizer.push(&chunk, &mut out), Ok(()));
        assert_eq!(
            sanitizer.push(&chunk, &mut out),
            Err(SseError::FrameTooLarge)
        );
        assert!(sanitizer.pending.len() <= MAX_SSE_FRAME_BYTES + MAX_DELIMITER_BYTES);
    }

    #[test]
    fn comments_and_keepalives_are_dropped() {
        let (result, out, _) = run(&[b": keep-alive\n\n"]);
        assert_eq!(result, Ok(()));
        assert!(out.is_empty());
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
}
