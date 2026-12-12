// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/completions` planning and response sanitizing.
//!
//! The route accepts one prompt or a batch of up to [`MAX_COMPLETION_PROMPTS`]. A streamed
//! request accepts exactly one prompt. Every upstream request sets `cache_prompt: false`.

use crate::chat::{
    client_includes_usage, copy_string, effective_max_tokens, finite_number, usage_from,
    usage_json, PlanRejection, PromptLimits, SanitizeRejection, SanitizedBody,
};
use crate::json_guard::ZeroizingValue;
use crate::route::{Plan, Route, Shape};
use ballast_core::schema::{
    parse_json_no_duplicate_keys, CompletionPrompt, CompletionRequestV1, OagsInferenceGrantV1,
    StopSequence,
};
use serde_json::{json, Map, Value};

/// Largest number of prompts in one request.
pub(crate) const MAX_COMPLETION_PROMPTS: usize = 16;
/// Largest number of stop sequences.
const MAX_STOP_SEQUENCES: usize = 4;
/// Largest stop sequence, in bytes.
const MAX_STOP_BYTES: usize = 64;

/// Validates a completion request and builds its upstream plan.
///
/// The reservation is the sum of each prompt's bound plus `prompt_count * effective_max_tokens`.
///
/// # Errors
/// Returns [`PlanRejection`] for a bad prompt count, a streamed batch, a bound overflow, an
/// out-of-range sampling value, or a bad stop list.
pub(crate) fn plan_completion(
    req: CompletionRequestV1,
    grant: &OagsInferenceGrantV1,
    limits: PromptLimits,
) -> Result<Plan, PlanRejection> {
    let CompletionRequestV1 {
        model,
        prompt,
        max_tokens,
        stream,
        stream_options,
        temperature,
        top_p,
        stop,
    } = req;
    let stream = stream.unwrap_or(false);
    let prompts = prompt.len();
    if prompts == 0 || prompts > MAX_COMPLETION_PROMPTS {
        return Err(PlanRejection::Invalid("prompt count must be 1 to 16"));
    }
    if stream && prompts != 1 {
        return Err(PlanRejection::Invalid(
            "streaming accepts exactly one prompt",
        ));
    }
    if prompt.total_bytes() > limits.max_prompt_bytes {
        return Err(PlanRejection::Invalid("prompt exceeds the byte limit"));
    }
    let effective = effective_max_tokens(max_tokens, grant)?;
    let reserved = reservation(&prompt, effective, grant, limits)?;

    let mut fields = Map::new();
    fields.insert("model".to_string(), Value::String(model.clone()));
    fields.insert(
        "prompt".to_string(),
        match prompt {
            CompletionPrompt::Single(text) => Value::String(text),
            CompletionPrompt::Batch(items) => {
                Value::Array(items.into_iter().map(Value::String).collect())
            }
        },
    );
    fields.insert("max_tokens".to_string(), Value::from(effective));
    fields.insert("stream".to_string(), Value::Bool(stream));
    if stream {
        fields.insert(
            "stream_options".to_string(),
            json!({ "include_usage": true }),
        );
    }
    if let Some(value) = temperature {
        if !(0.0..=2.0).contains(&value) {
            return Err(PlanRejection::Invalid("temperature must be within 0 to 2"));
        }
        fields.insert("temperature".to_string(), finite_number(value)?);
    }
    if let Some(value) = top_p {
        if !(0.0..=1.0).contains(&value) {
            return Err(PlanRejection::Invalid("top_p must be within 0 to 1"));
        }
        fields.insert("top_p".to_string(), finite_number(value)?);
    }
    if let Some(stop) = stop {
        fields.insert("stop".to_string(), Value::Array(stop_list(stop)?));
    }
    fields.insert("cache_prompt".to_string(), Value::Bool(false));
    Ok(Plan {
        route: Route::Completions,
        model,
        adapter_manifest_sha256: None,
        stream,
        reserved,
        fields: crate::route::UpstreamFields(fields),
        multimodal: false,
        shape: Shape::Completion { prompts },
        include_usage: client_includes_usage(stream_options),
        allowed_tools: Vec::new(),
    })
}

fn reservation(
    prompt: &CompletionPrompt,
    effective: u64,
    grant: &OagsInferenceGrantV1,
    limits: PromptLimits,
) -> Result<u64, PlanRejection> {
    let overflow = PlanRejection::Invalid("reservation overflows");
    let per_prompt = limits
        .per_message
        .checked_add(limits.fixed)
        .ok_or(overflow)?;
    let lengths = match prompt {
        CompletionPrompt::Single(text) => vec![text.len()],
        CompletionPrompt::Batch(items) => items.iter().map(String::len).collect(),
    };
    let mut total: u64 = 0;
    for len in lengths {
        let bound = u64::try_from(len)
            .ok()
            .and_then(|bytes| bytes.checked_add(per_prompt))
            .ok_or(overflow)?;
        if bound > grant.max_prompt_tokens {
            return Err(PlanRejection::Invalid("prompt exceeds grant prompt budget"));
        }
        total = total.checked_add(bound).ok_or(overflow)?;
    }
    let count = u64::try_from(prompt.len()).map_err(|_| overflow)?;
    let output = count.checked_mul(effective).ok_or(overflow)?;
    total.checked_add(output).ok_or(overflow)
}

fn stop_list(stop: StopSequence) -> Result<Vec<Value>, PlanRejection> {
    let items = match stop {
        StopSequence::Single(item) => vec![item],
        StopSequence::Batch(items) => items,
    };
    if items.len() > MAX_STOP_SEQUENCES {
        return Err(PlanRejection::Invalid("at most four stop sequences"));
    }
    if items.iter().any(|item| item.len() > MAX_STOP_BYTES) {
        return Err(PlanRejection::Invalid("stop sequence exceeds 64 bytes"));
    }
    Ok(items.into_iter().map(Value::String).collect())
}

/// Rebuilds a non-streaming text completion from the allowlisted fields only.
///
/// The body must carry exactly one choice per prompt.
///
/// # Errors
/// Returns [`SanitizeRejection`] for a non-JSON body, an error object, or a wrong choice count.
pub(crate) fn sanitize_text_completion(
    bytes: &[u8],
    prompts: usize,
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
    if choices.len() != prompts {
        return Err(SanitizeRejection);
    }
    let mut sanitized = Vec::with_capacity(choices.len());
    for choice in choices {
        sanitized.push(sanitize_text_choice(choice)?);
    }
    out.insert("choices".to_string(), Value::Array(sanitized));
    let usage = object.get("usage").and_then(usage_from);
    if let Some(found) = usage {
        out.insert("usage".to_string(), usage_json(found));
    }
    let out = ZeroizingValue(Value::Object(out));
    let body = serde_json::to_vec(&out.0).map_err(|_| SanitizeRejection)?;
    Ok(SanitizedBody { body, usage })
}

fn sanitize_text_choice(choice: &Value) -> Result<Value, SanitizeRejection> {
    let obj = choice.as_object().ok_or(SanitizeRejection)?;
    let index = obj.get("index").and_then(Value::as_u64).unwrap_or(0);
    Ok(json!({
        "index": index,
        "text": obj.get("text").and_then(Value::as_str),
        "finish_reason": obj.get("finish_reason").and_then(Value::as_str),
    }))
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::arithmetic_side_effects)]
mod tests {
    use super::*;
    use ballast_core::schema::{StreamOptionsV1, GRANT_SCHEMA_VERSION};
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

    fn request(prompt: CompletionPrompt) -> CompletionRequestV1 {
        CompletionRequestV1 {
            model: "m".to_string(),
            prompt,
            max_tokens: Some(20),
            stream: None,
            stream_options: None,
            temperature: None,
            top_p: None,
            stop: None,
        }
    }

    #[test]
    fn batch_reservation_is_sum_of_prompt_bounds_plus_outputs() -> Result<(), PlanRejection> {
        let req = request(CompletionPrompt::Batch(vec!["abc".into(), "de".into()]));
        let plan = plan_completion(req, &grant(), LIMITS)?;
        // Each prompt bound is bytes + 16 + 64. Each output reserves the effective cap of 20.
        assert_eq!(plan.reserved, (3 + 80) + (2 + 80) + 2 * 20);
        assert_eq!(plan.shape, Shape::Completion { prompts: 2 });
        assert_eq!(plan.fields.get("cache_prompt"), Some(&Value::Bool(false)));
        Ok(())
    }

    #[test]
    fn streamed_batches_and_empty_or_large_batches_are_refused() {
        let mut streamed = request(CompletionPrompt::Batch(vec!["a".into(), "b".into()]));
        streamed.stream = Some(true);
        assert!(plan_completion(streamed, &grant(), LIMITS).is_err());

        let empty = request(CompletionPrompt::Batch(Vec::new()));
        assert!(plan_completion(empty, &grant(), LIMITS).is_err());

        let too_many = request(CompletionPrompt::Batch(vec!["a".into(); 17]));
        assert!(plan_completion(too_many, &grant(), LIMITS).is_err());
    }

    #[test]
    fn streamed_single_prompt_requests_usage_upstream_and_honors_client_opt_out(
    ) -> Result<(), PlanRejection> {
        let mut streamed = request(CompletionPrompt::Single("hi".into()));
        streamed.stream = Some(true);
        streamed.stream_options = Some(StreamOptionsV1 {
            include_usage: Some(false),
        });
        let plan = plan_completion(streamed, &grant(), LIMITS)?;
        assert!(plan.stream);
        assert!(!plan.include_usage);
        assert_eq!(
            plan.fields.get("stream_options"),
            Some(&json!({ "include_usage": true }))
        );
        Ok(())
    }

    #[test]
    fn prompt_over_the_grant_budget_and_bad_sampling_are_refused() {
        let big = request(CompletionPrompt::Single("x".repeat(2000)));
        assert!(plan_completion(big, &grant(), LIMITS).is_err());

        let mut hot = request(CompletionPrompt::Single("x".into()));
        hot.temperature = Some(2.5);
        assert!(plan_completion(hot, &grant(), LIMITS).is_err());

        let mut nucleus = request(CompletionPrompt::Single("x".into()));
        nucleus.top_p = Some(-0.1);
        assert!(plan_completion(nucleus, &grant(), LIMITS).is_err());

        let mut stops = request(CompletionPrompt::Single("x".into()));
        stops.stop = Some(StopSequence::Batch(vec!["s".into(); 5]));
        assert!(plan_completion(stops, &grant(), LIMITS).is_err());
    }

    #[test]
    fn text_sanitizer_keeps_allowlisted_fields_and_checks_the_choice_count(
    ) -> Result<(), SanitizeRejection> {
        let raw = br#"{"id":"c","object":"text_completion","created":3,"model":"m","system_fingerprint":"x","choices":[{"index":0,"text":"ok","finish_reason":"stop","logprobs":{"a":1}}],"usage":{"prompt_tokens":4,"completion_tokens":2,"extra":1}}"#;
        let done = sanitize_text_completion(raw, 1)?;
        let text = String::from_utf8_lossy(&done.body).to_string();
        assert!(text.contains("\"text\":\"ok\""));
        assert!(!text.contains("system_fingerprint"));
        assert!(!text.contains("logprobs"));
        assert!(sanitize_text_completion(raw, 2).is_err());
        assert!(sanitize_text_completion(br#"{"error":{"message":"x"}}"#, 1).is_err());
        Ok(())
    }
}
