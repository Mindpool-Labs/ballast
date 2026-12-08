// SPDX-License-Identifier: Apache-2.0

//! Axum HTTP router for `GET /.well-known/attestation`.

use crate::service::AttestationService;
use crate::AttestError;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use ballast_core::is_valid_nonce_hex;
use serde_json::json;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// Hard cap on raw query string byte length for `GET /.well-known/attestation`.
pub const MAX_ATTESTATION_QUERY_BYTES: usize = 256;

/// Builds the Axum router serving `GET /.well-known/attestation`.
pub fn router(service: Arc<AttestationService>) -> Router {
    Router::new()
        .route("/.well-known/attestation", get(handle_attestation))
        .with_state(service)
}

async fn handle_attestation(State(service): State<Arc<AttestationService>>, uri: Uri) -> Response {
    let Some(nonce) = extract_exact_nonce(uri.query()) else {
        return error_response(StatusCode::BAD_REQUEST, "invalid_nonce", false);
    };

    // Acquire permit BEFORE submitting blocking work so saturation always returns 503 immediately.
    let permit = match service.try_acquire_owned() {
        Ok(permit) => permit,
        Err(err) => return map_attest_error(&err),
    };

    let Ok(now_duration) = SystemTime::now().duration_since(UNIX_EPOCH) else {
        return error_response(StatusCode::INTERNAL_SERVER_ERROR, "clock_error", false);
    };
    let issued_at_unix = now_duration.as_secs();

    let timeout = service.config().request_timeout();
    let service_for_task = Arc::clone(&service);
    let nonce_owned = nonce.to_string();

    let task = tokio::task::spawn_blocking(move || {
        service_for_task.build_bundle_with_permit(&nonce_owned, issued_at_unix, permit)
    });

    match tokio::time::timeout(timeout, task).await {
        Ok(Ok(Ok(bundle))) => (
            StatusCode::OK,
            [(header::CACHE_CONTROL, HeaderValue::from_static("no-store"))],
            Json(bundle),
        )
            .into_response(),
        Ok(Ok(Err(err))) => map_attest_error(&err),
        Ok(Err(_join_err)) => {
            error_response(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", false)
        }
        Err(_elapsed) => error_response(StatusCode::GATEWAY_TIMEOUT, "timeout", false),
    }
}

fn extract_exact_nonce(raw_query: Option<&str>) -> Option<&str> {
    let query = raw_query?;
    if query.len() > MAX_ATTESTATION_QUERY_BYTES {
        return None;
    }
    let nonce = query.strip_prefix("nonce=")?;
    if !is_valid_nonce_hex(nonce) {
        return None;
    }
    Some(nonce)
}

fn map_attest_error(err: &AttestError) -> Response {
    match err {
        AttestError::InvalidNonce => {
            error_response(StatusCode::BAD_REQUEST, "invalid_nonce", false)
        }
        AttestError::Busy => error_response(StatusCode::SERVICE_UNAVAILABLE, "busy", true),
        AttestError::HardwareTeeUnavailable => error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "hardware_tee_unavailable",
            false,
        ),
        AttestError::Timeout => error_response(StatusCode::GATEWAY_TIMEOUT, "timeout", false),
        AttestError::InvalidConfig(_)
        | AttestError::UnsupportedTeeProvider
        | AttestError::InvalidQuote(_)
        | AttestError::Signing(_)
        | AttestError::Schema(_) => {
            error_response(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", false)
        }
    }
}

fn error_response(status: StatusCode, error_type: &'static str, retry_after: bool) -> Response {
    let body = Json(json!({
        "error": {
            "type": error_type,
        }
    }));
    if retry_after {
        (
            status,
            [
                (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
                (header::RETRY_AFTER, HeaderValue::from_static("1")),
            ],
            body,
        )
            .into_response()
    } else {
        (
            status,
            [(header::CACHE_CONTROL, HeaderValue::from_static("no-store"))],
            body,
        )
            .into_response()
    }
}
