// SPDX-License-Identifier: Apache-2.0
use crate::{
    chat::{
        prompt_upper_bound, PlanRejection, PromptLimits, SanitizeRejection as Bad, SanitizedBody,
        UpstreamUsage,
    },
    images::Images,
    json_guard::ZeroizingValue,
    route::{Plan, Route, Shape},
};
use ballast_core::schema::{
    check_safe_int, parse_json_no_duplicate_keys, MessagesContent, MessagesContentBlockV1,
    MessagesRequestV1, OagsInferenceGrantV1, RerankRequestV1,
};
use serde_json::{json, Map, Value};
const INVALID: PlanRejection = PlanRejection::Invalid("invalid request");
fn plan(
    route: Route,
    shape: Shape,
    model: &str,
    stream: bool,
    reserved: u64,
    multimodal: bool,
    mut body: Value,
) -> Result<Plan, PlanRejection> {
    let fields = body.as_object_mut().ok_or(INVALID)?;
    fields.retain(|_, v| !v.is_null());
    Ok(Plan {
        route,
        shape,
        model: model.into(),
        stream,
        reserved,
        fields: crate::route::UpstreamFields(std::mem::take(fields)),
        multimodal,
        adapter_manifest_sha256: None,
        include_usage: true,
        allowed_tools: vec![],
    })
}
pub(crate) fn rerank(
    req: RerankRequestV1,
    g: &OagsInferenceGrantV1,
    limits: PromptLimits,
) -> Result<Plan, PlanRejection> {
    if !(1..=32768).contains(&req.query.len())
        || !(1..=256).contains(&req.documents.len())
        || req.top_n.is_some_and(|n| !(1..=256).contains(&n))
    {
        return Err(INVALID);
    }
    let mut document_bytes = 0usize;
    for doc in &req.documents {
        if doc.len() > 32768 {
            return Err(INVALID);
        }
        document_bytes = document_bytes.checked_add(doc.len()).ok_or(INVALID)?;
    }
    if document_bytes.saturating_add(req.query.len()) > limits.max_prompt_bytes {
        return Err(INVALID);
    }
    // The query occurs once on the wire but once per pair at inference.
    let pairs = req.documents.len();
    let pair_bytes = req
        .query
        .len()
        .checked_mul(pairs)
        .and_then(|n| n.checked_add(document_bytes))
        .ok_or(INVALID)?;
    let tokens = prompt_upper_bound(pairs, pair_bytes, limits).ok_or(INVALID)?;
    if tokens > g.max_prompt_tokens.min(g.max_total_tokens_budget) {
        return Err(INVALID);
    }
    let body = json!(req);
    let model = req.model.clone();
    plan(
        Route::Rerank,
        Shape::Rerank(Box::new(req)),
        &model,
        false,
        tokens,
        false,
        body,
    )
}
pub(crate) fn messages(
    req: &MessagesRequestV1,
    g: &OagsInferenceGrantV1,
    limits: PromptLimits,
) -> Result<Plan, PlanRejection> {
    if req.messages.is_empty()
        || req.max_tokens == 0
        || req.max_tokens > g.max_completion_tokens
        || req.thinking.as_ref().is_some_and(|t| {
            t.r#type != "enabled" || !(1024..req.max_tokens).contains(&t.budget_tokens)
        })
        || req.temperature.is_some_and(|v| !(0.0..=1.0).contains(&v))
        || req.top_p.is_some_and(|v| !(0.0..=1.0).contains(&v))
        || req.stop_sequences.as_ref().is_some_and(|s| s.len() > 16)
    {
        return Err(INVALID);
    }
    let mut images = Images::default();
    let mut bytes = req.system.as_ref().map_or(0, String::len);
    let mut units = usize::from(req.system.is_some());
    for msg in &req.messages {
        if !matches!(msg.role.as_str(), "user" | "assistant") {
            return Err(INVALID);
        }
        match &msg.content {
            MessagesContent::Text(t) => {
                units = units.saturating_add(1);
                bytes = bytes.saturating_add(t.len());
            }
            MessagesContent::Blocks(blocks) => {
                if !(1..=64).contains(&blocks.len()) {
                    return Err(INVALID);
                }
                units = units.saturating_add(blocks.len());
                for block in blocks {
                    match block {
                        MessagesContentBlockV1::Text { text } => {
                            bytes = bytes.saturating_add(text.len());
                        }
                        MessagesContentBlockV1::Image { source } => images.add(
                            &source.media_type,
                            &source.data,
                            msg.role == "user" && source.r#type == "base64",
                        )?,
                    }
                }
            }
        }
    }
    if bytes > limits.max_prompt_bytes {
        return Err(INVALID);
    }
    let prompt = prompt_upper_bound(units, bytes, limits)
        .ok_or(INVALID)?
        .saturating_add(images.tokens);
    let total = prompt.saturating_add(req.max_tokens);
    if prompt > g.max_prompt_tokens || total > g.max_total_tokens_budget {
        return Err(INVALID);
    }
    plan(
        Route::Messages,
        Shape::Messages,
        &req.model,
        req.stream.unwrap_or(false),
        total,
        images.tokens != 0,
        json!(req),
    )
}
fn string<'a>(v: &'a Value, key: &str) -> Result<&'a str, Bad> {
    v.get(key).and_then(Value::as_str).ok_or(Bad)
}
fn number(v: &Value, key: &'static str) -> Result<u64, Bad> {
    let n = v.get(key).and_then(Value::as_u64).ok_or(Bad)?;
    check_safe_int(key, n).map_err(|_| Bad)?;
    Ok(n)
}
fn block(v: &Value, delta: bool) -> Result<Value, Bad> {
    let kind = string(v, "type")?;
    let key = match (delta, kind) {
        (false, "text") | (true, "text_delta") => "text",
        (false, "thinking") | (true, "thinking_delta") => "thinking",
        (true, "signature_delta") => "signature",
        _ => return Err(Bad),
    };
    let text = string(v, key)?;
    if key == "signature" && text.len() > 16384 {
        return Err(Bad);
    }
    let mut out = ZeroizingValue(json!({"type":kind,(key):text}));
    if kind == "thinking" && v.get("signature").is_some() {
        let sig = string(v, "signature")?;
        if sig.len() > 16384 {
            return Err(Bad);
        }
        out.0
            .as_object_mut()
            .ok_or(Bad)?
            .insert("signature".into(), json!(sig));
    }
    Ok(out.0.take())
}
fn stop(v: &Value) -> Result<Value, Bad> {
    let reason = v.get("stop_reason").and_then(Value::as_str);
    if !matches!(
        reason,
        None | Some("end_turn" | "max_tokens" | "stop_sequence" | "pause_turn" | "refusal")
    ) {
        return Err(Bad);
    }
    Ok(json!({"stop_reason":reason,"stop_sequence":v.get("stop_sequence").and_then(Value::as_str)}))
}
fn message(v: &Value, usage: &mut Option<UpstreamUsage>) -> Result<Value, Bad> {
    if string(v, "role")? != "assistant" || string(v, "type")? != "message" {
        return Err(Bad);
    }
    let mut out = ZeroizingValue(stop(v)?);
    let obj = out.0.as_object_mut().ok_or(Bad)?;
    let mut content = ZeroizingValue(Value::Array(Vec::new()));
    for part in v.get("content").and_then(Value::as_array).ok_or(Bad)? {
        content
            .0
            .as_array_mut()
            .ok_or(Bad)?
            .push(block(part, false)?);
    }
    for key in ["id", "model", "type", "role"] {
        obj.insert(key.into(), json!(string(v, key)?));
    }
    obj.insert("content".into(), content.0.take());
    if let Some(u) = v.get("usage") {
        let prompt_tokens = number(u, "input_tokens")?;
        let completion_tokens = number(u, "output_tokens")?;
        *usage = Some(UpstreamUsage {
            prompt_tokens,
            completion_tokens,
        });
        obj.insert(
            "usage".into(),
            json!({"input_tokens":prompt_tokens,"output_tokens":completion_tokens}),
        );
    }
    Ok(out.0.take())
}
pub(crate) fn event(
    name: &str,
    v: &Value,
    usage: &mut Option<UpstreamUsage>,
) -> Result<Value, Bad> {
    if string(v, "type")? != name {
        return Err(Bad);
    }
    let mut out = ZeroizingValue(json!({"type":name}));
    let obj = out.0.as_object_mut().ok_or(Bad)?;
    match name {
        "message_start" => {
            obj.insert(
                "message".into(),
                message(v.get("message").ok_or(Bad)?, usage)?,
            );
        }
        "content_block_start" | "content_block_delta" | "content_block_stop" => {
            obj.insert("index".into(), json!(number(v, "index")?));
            if name != "content_block_stop" {
                let delta = name == "content_block_delta";
                let key = if delta { "delta" } else { "content_block" };
                obj.insert(key.into(), block(v.get(key).ok_or(Bad)?, delta)?);
            }
        }
        "message_delta" => {
            let delta = v.get("delta").filter(|d| d.is_object()).ok_or(Bad)?;
            obj.insert("delta".into(), stop(delta)?);
            if let Some(u) = v.get("usage") {
                let n = number(u, "output_tokens")?;
                if let Some(prev) = usage {
                    prev.completion_tokens = n;
                }
                obj.insert("usage".into(), json!({"output_tokens":n}));
            }
        }
        "ping" | "message_stop" => {}
        _ => return Err(Bad),
    }
    Ok(out.0.take())
}
pub(crate) fn sanitize(bytes: &[u8], req: Option<&RerankRequestV1>) -> Result<SanitizedBody, Bad> {
    let v = ZeroizingValue(parse_json_no_duplicate_keys(bytes).map_err(|_| Bad)?);
    if v.get("error").is_some() {
        return Err(Bad);
    }
    let mut usage = None;
    let out = ZeroizingValue(if let Some(req) = req {
        let rows = v.get("results").and_then(Value::as_array).ok_or(Bad)?;
        if rows.len() > req.top_n.unwrap_or(req.documents.len()) {
            return Err(Bad);
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut results = ZeroizingValue(Value::Array(Vec::new()));
        for row in rows {
            let i = usize::try_from(number(row, "index")?).map_err(|_| Bad)?;
            let doc = req.documents.get(i).ok_or(Bad)?;
            if !seen.insert(i) {
                return Err(Bad);
            }
            let score = row
                .get("relevance_score")
                .and_then(Value::as_f64)
                .filter(|s| s.is_finite())
                .ok_or(Bad)?;
            let mut result = Map::new();
            result.insert("index".into(), json!(i));
            result.insert("relevance_score".into(), json!(score));
            if req.return_documents == Some(true) {
                result.insert("document".into(), json!({"text":doc}));
            }
            results
                .0
                .as_array_mut()
                .ok_or(Bad)?
                .push(Value::Object(result));
        }
        let mut out = Map::new();
        if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
            let mut counts = Map::new();
            for key in ["total_tokens", "prompt_tokens"] {
                if u.get(key).is_some() {
                    let n = number(u, key)?;
                    if usage.is_some_and(|prev: UpstreamUsage| prev.prompt_tokens != n) {
                        return Err(Bad);
                    }
                    usage = Some(UpstreamUsage {
                        prompt_tokens: n,
                        completion_tokens: 0,
                    });
                    counts.insert(key.into(), json!(n));
                }
            }
            if !counts.is_empty() {
                out.insert("usage".into(), Value::Object(counts));
            }
        }
        out.insert("results".into(), results.0.take());
        Value::Object(out)
    } else {
        message(&v, &mut usage)?
    });
    Ok(SanitizedBody {
        body: serde_json::to_vec(&out.0).map_err(|_| Bad)?,
        usage,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn audit_rerank_usage() -> Result<(), Bad> {
        let req = serde_json::from_value(json!({"model":"m","query":"q","documents":["d"]}))
            .map_err(|_| Bad)?;
        for key in ["total_tokens", "prompt_tokens"] {
            let raw = json!({"results":[],"usage":{(key):7,"extra":"drop"}});
            let clean = sanitize(raw.to_string().as_bytes(), Some(&req))?;
            assert_eq!(
                clean.usage,
                Some(UpstreamUsage {
                    prompt_tokens: 7,
                    completion_tokens: 0
                })
            );
            let body: Value = serde_json::from_slice(&clean.body).map_err(|_| Bad)?;
            assert_eq!(body.get("usage"), Some(&json!({(key):7})));
            let bad = json!({"results":[],"usage":{(key):ballast_core::schema::MAX_SAFE_JSON_INT.saturating_add(1)}});
            assert!(sanitize(bad.to_string().as_bytes(), Some(&req)).is_err());
        }
        Ok(())
    }

    #[test]
    fn rerank_uses_local_documents_and_unique_indices() -> Result<(), Bad> {
        let mut req: RerankRequestV1 = serde_json::from_value(
            json!({"model":"m","query":"q","documents":["local","second"],"return_documents":true}),
        )
        .map_err(|_| Bad)?;
        let raw =
            br#"{"results":[{"index":0,"relevance_score":0.5,"document":{"text":"untrusted"}}]}"#;
        let clean = sanitize(raw, Some(&req))?;
        let value: Value = serde_json::from_slice(&clean.body).map_err(|_| Bad)?;
        assert_eq!(
            value.pointer("/results/0/document/text"),
            Some(&json!("local"))
        );
        req.return_documents = None;
        let clean = sanitize(raw, Some(&req))?;
        let value: Value = serde_json::from_slice(&clean.body).map_err(|_| Bad)?;
        assert!(value.pointer("/results/0/document").is_none());
        assert!(sanitize(
            br#"{"results":[{"index":0,"relevance_score":1},{"index":0,"relevance_score":2}]}"#,
            Some(&req)
        )
        .is_err());
        assert!(sanitize(
            br#"{"results":[{"index":2,"relevance_score":1}]}"#,
            Some(&req)
        )
        .is_err());
        Ok(())
    }
    #[test]
    fn messages_reject_tools_and_strip_unknown_fields() -> Result<(), Bad> {
        let raw=br#"{"type":"message","id":"r","model":"m","role":"assistant","content":[{"type":"thinking","thinking":"a","signature":"s","extra":"x"},{"type":"text","text":"b"}],"usage":{"input_tokens":4,"output_tokens":5}}"#;
        let clean = sanitize(raw, None)?;
        assert_eq!(clean.usage.map(|u| u.completion_tokens), Some(5));
        assert!(!String::from_utf8_lossy(&clean.body).contains("extra"));
        assert!(event("content_block_delta",&json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{"}}),&mut None).is_err());
        assert!(event(
            "content_block_start",
            &json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use"}}),
            &mut None
        )
        .is_err());
        Ok(())
    }
}
