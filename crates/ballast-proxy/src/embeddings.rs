// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/embeddings` planning and response sanitizing.
//!
//! Embeddings never stream and charge no output tokens. The reservation is a byte-based bound
//! on the prompt. The response is validated vector by vector before any byte reaches the client.

use crate::chat::{
    copy_string, PlanRejection, PromptLimits, SanitizeRejection, SanitizedBody, UpstreamUsage,
};
use crate::json_guard::ZeroizingValue;
use crate::route::{Plan, Route, Shape};
use ballast_core::schema::{
    parse_json_no_duplicate_keys, EmbeddingInput, EmbeddingRequestV1, OagsInferenceGrantV1,
};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use serde_json::{json, Map, Value};
use zeroize::Zeroizing;

/// Largest number of inputs in one request.
pub(crate) const MAX_EMBEDDING_INPUTS: usize = 128;
/// Largest requested vector dimension.
pub(crate) const MAX_EMBEDDING_DIMENSIONS: u32 = 16_384;
/// Largest total number of floats across every vector in one response.
pub(crate) const MAX_EMBEDDING_TOTAL_FLOATS: usize = 262_144;
/// Fixed token overhead added to the embeddings prompt bound.
const EMBEDDING_FIXED_TOKENS: u64 = 16;
/// Per-input token overhead added to the embeddings prompt bound.
const EMBEDDING_PER_INPUT_TOKENS: u64 = 4;

/// Validates an embeddings request and builds its upstream plan.
///
/// # Errors
/// Returns [`PlanRejection`] for a bad input count, an oversized prompt, an unknown encoding,
/// a bad dimension, or a prompt bound above the grant.
pub(crate) fn plan_embedding(
    req: EmbeddingRequestV1,
    grant: &OagsInferenceGrantV1,
    limits: PromptLimits,
) -> Result<Plan, PlanRejection> {
    let EmbeddingRequestV1 {
        model,
        input,
        encoding_format,
        dimensions,
    } = req;
    let inputs = input.len();
    if inputs == 0 || inputs > MAX_EMBEDDING_INPUTS {
        return Err(PlanRejection::Invalid("input count must be 1 to 128"));
    }
    let total = input.total_bytes();
    if total > limits.max_prompt_bytes {
        return Err(PlanRejection::Invalid("input exceeds the byte limit"));
    }
    if let Some(format) = encoding_format.as_deref() {
        if format != "float" && format != "base64" {
            return Err(PlanRejection::Invalid(
                "encoding_format must be float or base64",
            ));
        }
    }
    if let Some(dims) = dimensions {
        if dims == 0 || dims > MAX_EMBEDDING_DIMENSIONS {
            return Err(PlanRejection::Invalid("dimensions must be 1 to 16384"));
        }
        let floats = usize::try_from(dims)
            .ok()
            .and_then(|d| d.checked_mul(inputs));
        if floats.is_none_or(|f| f > MAX_EMBEDDING_TOTAL_FLOATS) {
            return Err(PlanRejection::Invalid(
                "input count times dimensions exceeds the float limit",
            ));
        }
    }
    let reserved = prompt_bound(total, inputs)
        .filter(|bound| *bound <= grant.max_prompt_tokens)
        .ok_or(PlanRejection::Invalid("prompt exceeds grant prompt budget"))?;

    let mut fields = Map::new();
    fields.insert("model".to_string(), Value::String(model.clone()));
    fields.insert(
        "input".to_string(),
        match input {
            EmbeddingInput::Single(text) => Value::String(text),
            EmbeddingInput::Batch(items) => {
                Value::Array(items.into_iter().map(Value::String).collect())
            }
        },
    );
    if let Some(format) = encoding_format {
        fields.insert("encoding_format".to_string(), Value::String(format));
    }
    if let Some(dims) = dimensions {
        fields.insert("dimensions".to_string(), Value::from(dims));
    }
    fields.insert("cache_prompt".to_string(), Value::Bool(false));
    Ok(Plan {
        route: Route::Embeddings,
        model,
        adapter_manifest_sha256: None,
        stream: false,
        reserved,
        fields: crate::route::UpstreamFields(fields),
        multimodal: false,
        shape: Shape::Embedding { inputs, dimensions },
        include_usage: false,
        allowed_tools: Vec::new(),
    })
}

/// Byte-based prompt bound: `total_utf8_bytes + 16 + 4 * input_count`, all checked.
fn prompt_bound(total_bytes: usize, inputs: usize) -> Option<u64> {
    let bytes = u64::try_from(total_bytes).ok()?;
    let count = u64::try_from(inputs).ok()?;
    bytes
        .checked_add(EMBEDDING_FIXED_TOKENS)?
        .checked_add(count.checked_mul(EMBEDDING_PER_INPUT_TOKENS)?)
}

/// Validates an embeddings response and rebuilds it from the allowlisted fields.
///
/// Every input index must appear exactly once. Every vector must match the requested dimension
/// when one was given. Floats must be finite, and the total float count is capped.
///
/// # Errors
/// Returns [`SanitizeRejection`] for any shape, index, float, or size violation.
pub(crate) fn sanitize_embeddings(
    bytes: &[u8],
    inputs: usize,
    dimensions: Option<u32>,
) -> Result<SanitizedBody, SanitizeRejection> {
    let value = ZeroizingValue(
        parse_json_no_duplicate_keys::<Value>(bytes).map_err(|_| SanitizeRejection)?,
    );
    let object = value.as_object().ok_or(SanitizeRejection)?;
    if object.contains_key("error") {
        return Err(SanitizeRejection);
    }
    if object.get("object").and_then(Value::as_str) != Some("list") {
        return Err(SanitizeRejection);
    }
    let data = object
        .get("data")
        .and_then(Value::as_array)
        .ok_or(SanitizeRejection)?;
    if data.len() != inputs {
        return Err(SanitizeRejection);
    }
    let expected = match dimensions {
        Some(dims) => Some(usize::try_from(dims).map_err(|_| SanitizeRejection)?),
        None => None,
    };
    let mut slots: Vec<Option<Value>> = vec![None; inputs];
    let mut total_floats: usize = 0;
    for item in data {
        let entry = item.as_object().ok_or(SanitizeRejection)?;
        if entry.get("object").and_then(Value::as_str) != Some("embedding") {
            return Err(SanitizeRejection);
        }
        let index = entry
            .get("index")
            .and_then(Value::as_u64)
            .and_then(|i| usize::try_from(i).ok())
            .ok_or(SanitizeRejection)?;
        let slot = slots.get_mut(index).ok_or(SanitizeRejection)?;
        if slot.is_some() {
            return Err(SanitizeRejection);
        }
        let vector = entry.get("embedding").ok_or(SanitizeRejection)?;
        let (embedding, floats) = sanitize_vector(vector, expected)?;
        total_floats = total_floats
            .checked_add(floats)
            .filter(|total| *total <= MAX_EMBEDDING_TOTAL_FLOATS)
            .ok_or(SanitizeRejection)?;
        *slot = Some(json!({
            "object": "embedding",
            "index": index,
            "embedding": embedding,
        }));
    }
    let mut out_data = Vec::with_capacity(inputs);
    for slot in slots {
        out_data.push(slot.ok_or(SanitizeRejection)?);
    }
    let mut out = Map::new();
    out.insert("object".to_string(), Value::String("list".to_string()));
    copy_string(object, "model", &mut out);
    out.insert("data".to_string(), Value::Array(out_data));
    let usage = object.get("usage").and_then(embedding_usage_from);
    if let Some(found) = usage {
        out.insert(
            "usage".to_string(),
            json!({
                "prompt_tokens": found.prompt_tokens,
                "total_tokens": found.prompt_tokens,
            }),
        );
    }
    let out = ZeroizingValue(Value::Object(out));
    let body = serde_json::to_vec(&out.0).map_err(|_| SanitizeRejection)?;
    Ok(SanitizedBody { body, usage })
}

/// Checks one vector and returns it with its float count. Accepts a JSON float array or a
/// base64 string of little-endian `f32` values.
fn sanitize_vector(
    vector: &Value,
    expected: Option<usize>,
) -> Result<(Value, usize), SanitizeRejection> {
    match vector {
        Value::Array(values) => {
            if values.is_empty() || expected.is_some_and(|dims| dims != values.len()) {
                return Err(SanitizeRejection);
            }
            for value in values {
                let float = value.as_f64().ok_or(SanitizeRejection)?;
                if !float.is_finite() {
                    return Err(SanitizeRejection);
                }
            }
            Ok((Value::Array(values.clone()), values.len()))
        }
        Value::String(text) => {
            let raw = Zeroizing::new(STANDARD.decode(text).map_err(|_| SanitizeRejection)?);
            let (chunks, remainder) = raw.as_chunks::<4>();
            if !remainder.is_empty() {
                return Err(SanitizeRejection);
            }
            let count = chunks.len();
            if count == 0 || expected.is_some_and(|dims| dims != count) {
                return Err(SanitizeRejection);
            }
            for &bytes in chunks {
                if !f32::from_le_bytes(bytes).is_finite() {
                    return Err(SanitizeRejection);
                }
            }
            Ok((Value::String(text.clone()), count))
        }
        _ => Err(SanitizeRejection),
    }
}

fn embedding_usage_from(value: &Value) -> Option<UpstreamUsage> {
    let obj = value.as_object()?;
    Some(UpstreamUsage {
        prompt_tokens: obj.get("prompt_tokens").and_then(Value::as_u64)?,
        completion_tokens: 0,
    })
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::arithmetic_side_effects)]
mod tests {
    use super::*;
    use ballast_core::schema::GRANT_SCHEMA_VERSION;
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

    fn request(input: EmbeddingInput, dimensions: Option<u32>) -> EmbeddingRequestV1 {
        EmbeddingRequestV1 {
            model: "m".to_string(),
            input,
            encoding_format: None,
            dimensions,
        }
    }

    #[test]
    fn reservation_is_bytes_plus_sixteen_plus_four_per_input() -> Result<(), PlanRejection> {
        let plan = plan_embedding(
            request(EmbeddingInput::Batch(vec!["abc".into(), "de".into()]), None),
            &grant(),
            LIMITS,
        )?;
        assert_eq!(plan.reserved, 5 + 16 + 4 * 2);
        assert_eq!(
            plan.shape,
            Shape::Embedding {
                inputs: 2,
                dimensions: None
            }
        );
        assert!(!plan.stream);
        assert_eq!(plan.fields.get("cache_prompt"), Some(&Value::Bool(false)));
        Ok(())
    }

    #[test]
    fn input_bounds_encodings_and_dimensions_are_enforced() {
        let empty = request(EmbeddingInput::Batch(Vec::new()), None);
        assert!(plan_embedding(empty, &grant(), LIMITS).is_err());

        let many = request(EmbeddingInput::Batch(vec!["a".into(); 129]), None);
        assert!(plan_embedding(many, &grant(), LIMITS).is_err());

        let mut bad_format = request(EmbeddingInput::Single("a".into()), None);
        bad_format.encoding_format = Some("int8".into());
        assert!(plan_embedding(bad_format, &grant(), LIMITS).is_err());

        let zero_dims = request(EmbeddingInput::Single("a".into()), Some(0));
        assert!(plan_embedding(zero_dims, &grant(), LIMITS).is_err());

        let too_wide = request(EmbeddingInput::Batch(vec!["a".into(); 32]), Some(16_384));
        assert!(plan_embedding(too_wide, &grant(), LIMITS).is_err());
    }

    #[test]
    fn prompt_over_the_grant_budget_is_refused() {
        let big = request(EmbeddingInput::Single("x".repeat(2000)), None);
        assert!(plan_embedding(big, &grant(), LIMITS).is_err());
    }

    #[allow(clippy::needless_pass_by_value)]
    fn vector_body(data: Value) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "object": "list",
            "model": "m",
            "data": data,
            "usage": { "prompt_tokens": 7, "total_tokens": 7 },
        }))
        .unwrap_or_default()
    }

    #[test]
    fn valid_float_response_is_rebuilt_in_input_order_with_zero_completion_tokens(
    ) -> Result<(), SanitizeRejection> {
        let body = vector_body(json!([
            { "object": "embedding", "index": 1, "embedding": [0.5, 0.25], "extra": 1 },
            { "object": "embedding", "index": 0, "embedding": [1.0, 2.0] },
        ]));
        let sanitized = sanitize_embeddings(&body, 2, Some(2))?;
        let text = String::from_utf8_lossy(&sanitized.body).to_string();
        assert!(!text.contains("extra"));
        assert_eq!(
            sanitized.usage,
            Some(UpstreamUsage {
                prompt_tokens: 7,
                completion_tokens: 0
            })
        );
        let value: Value =
            serde_json::from_slice(&sanitized.body).map_err(|_| SanitizeRejection)?;
        assert_eq!(value["data"][0]["index"], json!(0));
        assert_eq!(value["data"][1]["embedding"], json!([0.5, 0.25]));
        Ok(())
    }

    #[test]
    fn base64_vectors_must_decode_to_whole_floats_of_the_requested_size() {
        let good = STANDARD.encode(1.0f32.to_le_bytes());
        let body = vector_body(json!([{ "object": "embedding", "index": 0, "embedding": good }]));
        assert!(sanitize_embeddings(&body, 1, Some(1)).is_ok());
        assert!(sanitize_embeddings(&body, 1, Some(2)).is_err());

        let torn = STANDARD.encode([1u8, 2, 3]);
        let body = vector_body(json!([{ "object": "embedding", "index": 0, "embedding": torn }]));
        assert!(sanitize_embeddings(&body, 1, None).is_err());

        let nan = STANDARD.encode(f32::NAN.to_le_bytes());
        let body = vector_body(json!([{ "object": "embedding", "index": 0, "embedding": nan }]));
        assert!(sanitize_embeddings(&body, 1, None).is_err());
    }

    #[test]
    fn index_coverage_and_list_shape_are_checked() {
        let duplicate = vector_body(json!([
            { "object": "embedding", "index": 0, "embedding": [1.0] },
            { "object": "embedding", "index": 0, "embedding": [2.0] },
        ]));
        assert!(sanitize_embeddings(&duplicate, 2, None).is_err());

        let out_of_range = vector_body(json!([
            { "object": "embedding", "index": 5, "embedding": [1.0] },
        ]));
        assert!(sanitize_embeddings(&out_of_range, 1, None).is_err());

        let wrong_count = vector_body(json!([
            { "object": "embedding", "index": 0, "embedding": [1.0] },
        ]));
        assert!(sanitize_embeddings(&wrong_count, 2, None).is_err());

        let not_a_list =
            serde_json::to_vec(&json!({ "object": "other", "data": [] })).unwrap_or_default();
        assert!(sanitize_embeddings(&not_a_list, 0, None).is_err());
    }

    #[test]
    fn aggregate_float_count_is_capped() {
        let row = json!({ "object": "embedding", "index": 0, "embedding": vec![0.5f64; 200_000] });
        let body = vector_body(json!([row]));
        assert!(sanitize_embeddings(&body, 1, None).is_ok());
        let two = vector_body(json!([
            { "object": "embedding", "index": 0, "embedding": vec![0.5f64; 200_000] },
            { "object": "embedding", "index": 1, "embedding": vec![0.5f64; 200_000] },
        ]));
        assert!(sanitize_embeddings(&two, 2, None).is_err());
    }
}
