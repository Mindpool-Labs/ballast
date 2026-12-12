// SPDX-License-Identifier: Apache-2.0

//! Route table for the three inference endpoints: request parsing, planning, and response
//! sanitizing. Each route produces one [`Plan`] that the dispatch path consumes.

use crate::chat::{
    plan_chat, sanitize_completion, PlanRejection, PromptLimits, SanitizeRejection, SanitizedBody,
};
use crate::completions::{plan_completion, sanitize_text_completion};
use crate::embeddings::{plan_embedding, sanitize_embeddings};
use crate::envelope::RequestAad;
use crate::responses::{plan_responses, sanitize_response};
use crate::sse::SseKind;
use ballast_core::schema::{
    parse_json_no_duplicate_keys, ChatCompletionRequestV1, CompletionRequestV1, EmbeddingRequestV1,
    OagsInferenceGrantV1, ResponsesRequestV1,
};
use serde_json::{Map, Value};

/// Largest non-streaming chat or completion response accepted from the upstream.
pub(crate) const MAX_UPSTREAM_RESPONSE_BYTES: usize = 8 * 1024 * 1024;
/// Largest embeddings response accepted from the upstream, enforced while reading.
pub(crate) const MAX_EMBEDDING_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

/// One allowlisted inference endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Route {
    Chat,
    Completions,
    Embeddings,
    Responses,
    Messages,
    Rerank,
}

impl Route {
    /// Returns the path the proxy serves and forwards to the upstream.
    pub(crate) const fn path(self) -> &'static str {
        match self {
            Self::Chat => "/v1/chat/completions",
            Self::Completions => "/v1/completions",
            Self::Embeddings => "/v1/embeddings",
            Self::Responses => "/v1/responses",
            Self::Messages => "/v1/messages",
            Self::Rerank => "/v1/rerank",
        }
    }

    /// Returns the request AAD version. Chat keeps `v1`. The other routes bind their path in `v2`.
    pub(crate) const fn request_aad(self) -> RequestAad {
        match self {
            Self::Chat => RequestAad::V1,
            Self::Completions
            | Self::Embeddings
            | Self::Responses
            | Self::Messages
            | Self::Rerank => RequestAad::V2(self.path()),
        }
    }
}

/// A decrypted or plaintext request, parsed with its route's strict schema.
#[derive(Debug)]
pub(crate) enum Request {
    Chat(ChatCompletionRequestV1),
    Completion(CompletionRequestV1),
    Embedding(EmbeddingRequestV1),
    Responses(ResponsesRequestV1),
    Messages(ballast_core::schema::MessagesRequestV1),
    Rerank(ballast_core::schema::RerankRequestV1),
}

impl Request {
    /// Returns the model ID named by the request.
    pub(crate) fn model(&self) -> &str {
        match self {
            Self::Chat(req) => &req.model,
            Self::Completion(req) => &req.model,
            Self::Embedding(req) => &req.model,
            Self::Responses(req) => &req.model,
            Self::Messages(req) => &req.model,
            Self::Rerank(req) => &req.model,
        }
    }
}

/// A parsed request and its streaming flag.
#[derive(Debug)]
pub(crate) struct Parsed {
    pub(crate) request: Request,
    pub(crate) stream: bool,
}

/// Parses `bytes` with the strict schema for `route`. Returns `None` on any schema violation.
pub(crate) fn parse_request(route: Route, bytes: &[u8]) -> Option<Parsed> {
    match route {
        Route::Messages => {
            let req: ballast_core::schema::MessagesRequestV1 =
                parse_json_no_duplicate_keys(bytes).ok()?;
            Some(Parsed {
                stream: req.stream.unwrap_or(false),
                request: Request::Messages(req),
            })
        }
        Route::Rerank => Some(Parsed {
            stream: false,
            request: Request::Rerank(parse_json_no_duplicate_keys(bytes).ok()?),
        }),
        Route::Chat => {
            let req: ChatCompletionRequestV1 = parse_json_no_duplicate_keys(bytes).ok()?;
            let stream = req.stream.unwrap_or(false);
            Some(Parsed {
                request: Request::Chat(req),
                stream,
            })
        }
        Route::Completions => {
            let req: CompletionRequestV1 = parse_json_no_duplicate_keys(bytes).ok()?;
            let stream = req.stream.unwrap_or(false);
            Some(Parsed {
                request: Request::Completion(req),
                stream,
            })
        }
        Route::Embeddings => {
            let req: EmbeddingRequestV1 = parse_json_no_duplicate_keys(bytes).ok()?;
            Some(Parsed {
                request: Request::Embedding(req),
                stream: false,
            })
        }
        Route::Responses => {
            let req: ResponsesRequestV1 = parse_json_no_duplicate_keys(bytes).ok()?;
            let stream = req.stream.unwrap_or(false);
            Some(Parsed {
                request: Request::Responses(req),
                stream,
            })
        }
    }
}

/// Response shape the sanitizer enforces for one request.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    Messages,
    Rerank(Box<ballast_core::schema::RerankRequestV1>),
    Chat,
    Completion {
        prompts: usize,
    },
    Embedding {
        inputs: usize,
        dimensions: Option<u32>,
    },
    Responses {
        require_tool_call: bool,
        allow_parallel_tool_calls: bool,
    },
}

impl Shape {
    /// Returns the response byte cap for the non-streaming read.
    pub(crate) const fn max_response_bytes(&self) -> usize {
        match self {
            Self::Embedding { .. } => MAX_EMBEDDING_RESPONSE_BYTES,
            Self::Messages
            | Self::Rerank(_)
            | Self::Chat
            | Self::Completion { .. }
            | Self::Responses { .. } => MAX_UPSTREAM_RESPONSE_BYTES,
        }
    }

    /// Returns the SSE frame kind, or `None` when the route never streams.
    pub(crate) fn sse_kind(self) -> Option<SseKind> {
        match self {
            Self::Chat => Some(SseKind::Chat),
            Self::Messages => Some(SseKind::Messages),
            Self::Completion { .. } => Some(SseKind::Completion),
            Self::Rerank(_) | Self::Embedding { .. } => None,
            Self::Responses {
                require_tool_call,
                allow_parallel_tool_calls,
            } => Some(SseKind::Responses {
                require_tool_call,
                allow_parallel_tool_calls,
            }),
        }
    }
}

pub(crate) struct UpstreamFields(pub Map<String, Value>);
impl std::ops::Deref for UpstreamFields {
    type Target = Map<String, Value>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl std::fmt::Debug for UpstreamFields {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UpstreamFields([REDACTED])")
    }
}
impl Drop for UpstreamFields {
    fn drop(&mut self) {
        crate::json_guard::zeroize_tree(&mut Value::Object(std::mem::take(&mut self.0)));
    }
}
/// Validated, budget-bounded plan for one request, ready for dispatch.
#[derive(Debug)]
pub(crate) struct Plan {
    pub(crate) route: Route,
    pub(crate) model: String,
    pub(crate) adapter_manifest_sha256: Option<String>,
    pub(crate) stream: bool,
    pub(crate) reserved: u64,
    pub(crate) multimodal: bool,
    pub(crate) fields: UpstreamFields,
    pub(crate) shape: Shape,
    /// Whether the client receives usage frames. The proxy always requests usage upstream.
    pub(crate) include_usage: bool,
    /// Declared tool function names permitted in upstream `tool_calls` (empty when tools are
    /// absent or `tool_choice` is `"none"`).
    pub(crate) allowed_tools: Vec<String>,
}

/// Validates the request against the grant and builds its upstream plan.
///
/// # Errors
/// Returns [`PlanRejection`] for any bound, budget, or shape violation.
pub(crate) fn plan_request(
    request: Request,
    grant: &OagsInferenceGrantV1,
    limits: PromptLimits,
    adapter_manifest_sha256: Option<String>,
) -> Result<Plan, PlanRejection> {
    let mut plan = match request {
        Request::Messages(req) => crate::apps::messages(&req, grant, limits)?,
        Request::Rerank(req) => crate::apps::rerank(req, grant, limits)?,
        Request::Chat(req) => plan_chat(req, grant, limits)?,
        Request::Completion(req) => plan_completion(req, grant, limits)?,
        Request::Embedding(req) => plan_embedding(req, grant, limits)?,
        Request::Responses(req) => plan_responses(req, grant, limits)?,
    };
    plan.adapter_manifest_sha256 = adapter_manifest_sha256;
    Ok(plan)
}

/// Sanitizes a non-streaming upstream body against the route's shape.
///
/// # Errors
/// Returns [`SanitizeRejection`] when the body does not match the shape.
pub(crate) fn sanitize_non_stream(
    shape: Shape,
    expected_model: &str,
    allowed_tools: &[String],
    bytes: &[u8],
) -> Result<SanitizedBody, SanitizeRejection> {
    match shape {
        Shape::Messages => crate::apps::sanitize(bytes, None),
        Shape::Rerank(req) => crate::apps::sanitize(bytes, Some(&req)),
        Shape::Chat => sanitize_completion(bytes, allowed_tools),
        Shape::Completion { prompts } => sanitize_text_completion(bytes, prompts),
        Shape::Embedding { inputs, dimensions } => sanitize_embeddings(bytes, inputs, dimensions),
        Shape::Responses {
            require_tool_call,
            allow_parallel_tool_calls,
        } => sanitize_response(
            bytes,
            expected_model,
            allowed_tools,
            require_tool_call,
            allow_parallel_tool_calls,
        ),
    }
}
