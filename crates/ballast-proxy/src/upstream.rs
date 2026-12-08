// SPDX-License-Identifier: Apache-2.0

//! Hardened HTTP/1.1 client for the local backend over a `0o600` Unix socket or loopback TCP.

use crate::{ProxyError, ProxyState};
use ballast_core::endpoint::{is_strict_loopback, validate_unix_socket_path, BackendEndpoint};
use ballast_core::schema::parse_json_no_duplicate_keys;
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::client::conn::http1;
use hyper::header::HOST;
use hyper::{Method, Request, Response};
use hyper_util::rt::TokioIo;
use std::os::unix::fs::MetadataExt;
use std::time::Duration;
use tokio::net::{TcpStream, UnixStream};
use tokio::time::timeout;
use zeroize::Zeroizing;

/// Largest model-list response accepted during the startup check.
const MAX_MODEL_LIST_BYTES: usize = 1024 * 1024;

/// Failures of one upstream exchange. Messages never carry upstream bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpstreamError {
    /// The endpoint failed validation or could not be reached.
    Unavailable,
    /// The exchange exceeded its deadline.
    Timeout,
    /// The HTTP exchange failed or a body exceeded its limit.
    Protocol,
}

/// Single-exchange HTTP/1.1 client. Each exchange opens a fresh, validated connection.
#[derive(Debug)]
pub(crate) struct UpstreamClient {
    endpoint: BackendEndpoint,
    timeout: Duration,
}

impl UpstreamClient {
    pub(crate) const fn new(endpoint: BackendEndpoint, timeout: Duration) -> Self {
        Self { endpoint, timeout }
    }

    /// Returns the deadline applied to one exchange.
    pub(crate) const fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Sends one request and returns the response head with a streaming body.
    ///
    /// The Unix socket path is validated again before every connect. The peer UID must match
    /// the socket owner.
    pub(crate) async fn send(
        &self,
        method: Method,
        path: &'static str,
        request_id: &str,
        body: Option<Bytes>,
    ) -> Result<Response<Incoming>, UpstreamError> {
        match timeout(self.timeout, self.exchange(method, path, request_id, body)).await {
            Ok(result) => result,
            Err(_) => Err(UpstreamError::Timeout),
        }
    }

    async fn exchange(
        &self,
        method: Method,
        path: &'static str,
        request_id: &str,
        body: Option<Bytes>,
    ) -> Result<Response<Incoming>, UpstreamError> {
        match &self.endpoint {
            BackendEndpoint::UnixSocket(socket) => {
                validate_unix_socket_path(socket).map_err(|_| UpstreamError::Unavailable)?;
                let owner = std::fs::symlink_metadata(socket)
                    .map_err(|_| UpstreamError::Unavailable)?
                    .uid();
                let stream = UnixStream::connect(socket)
                    .await
                    .map_err(|_| UpstreamError::Unavailable)?;
                let peer = stream
                    .peer_cred()
                    .map_err(|_| UpstreamError::Unavailable)?
                    .uid();
                if peer != owner {
                    return Err(UpstreamError::Unavailable);
                }
                dispatch(TokioIo::new(stream), method, path, request_id, body).await
            }
            BackendEndpoint::LoopbackTcp(addr) => {
                if !is_strict_loopback(addr.ip()) {
                    return Err(UpstreamError::Unavailable);
                }
                let stream = TcpStream::connect(addr)
                    .await
                    .map_err(|_| UpstreamError::Unavailable)?;
                dispatch(TokioIo::new(stream), method, path, request_id, body).await
            }
        }
    }
}

async fn dispatch<T>(
    io: T,
    method: Method,
    path: &'static str,
    request_id: &str,
    body: Option<Bytes>,
) -> Result<Response<Incoming>, UpstreamError>
where
    T: hyper::rt::Read + hyper::rt::Write + Unpin + Send + 'static,
{
    let (mut sender, connection) = http1::handshake::<T, Full<Bytes>>(io)
        .await
        .map_err(|_| UpstreamError::Protocol)?;
    tokio::spawn(async move {
        let _ = connection.await;
    });
    sender.ready().await.map_err(|_| UpstreamError::Protocol)?;
    let payload = body.unwrap_or_default();
    let mut builder = Request::builder()
        .method(method)
        .uri(path)
        .header(HOST, "localhost")
        .header("x-request-id", request_id);
    if !payload.is_empty() {
        builder = builder.header(hyper::header::CONTENT_TYPE, "application/json");
    }
    let request = builder
        .body(Full::new(payload))
        .map_err(|_| UpstreamError::Protocol)?;
    sender
        .send_request(request)
        .await
        .map_err(|_| UpstreamError::Protocol)
}

/// Reads a body into a zeroized buffer, failing before any byte beyond `limit` is stored.
///
/// The caller must bound the wait with a deadline. This function does not time out on its own.
pub(crate) async fn collect_limited(
    mut body: Incoming,
    limit: usize,
) -> Result<Zeroizing<Vec<u8>>, UpstreamError> {
    let mut out = Zeroizing::new(Vec::new());
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(|_| UpstreamError::Protocol)?;
        let Ok(data) = frame.into_data() else {
            continue;
        };
        if data.len() > limit.saturating_sub(out.len()) {
            return Err(UpstreamError::Protocol);
        }
        out.extend_from_slice(&data);
    }
    Ok(out)
}

/// Startup check: `GET /v1/models` must succeed and list the configured model ID.
///
/// # Errors
/// Returns [`ProxyError::UpstreamModel`] when the upstream is unreachable, returns a non-200
/// status, returns malformed JSON, or does not list the configured model.
pub async fn verify_upstream_model(state: &ProxyState) -> Result<(), ProxyError> {
    let response = state
        .upstream
        .send(Method::GET, "/v1/models", "startup-model-check", None)
        .await
        .map_err(|_| ProxyError::UpstreamModel("upstream is unreachable"))?;
    if response.status() != hyper::StatusCode::OK {
        return Err(ProxyError::UpstreamModel(
            "upstream returned a non-200 status",
        ));
    }
    let bytes = timeout(
        state.upstream.timeout(),
        collect_limited(response.into_body(), MAX_MODEL_LIST_BYTES),
    )
    .await
    .map_err(|_| ProxyError::UpstreamModel("model list could not be read"))?
    .map_err(|_| ProxyError::UpstreamModel("model list could not be read"))?;
    let listing: serde_json::Value = parse_json_no_duplicate_keys(&bytes)
        .map_err(|_| ProxyError::UpstreamModel("model list is not valid JSON"))?;
    let served = listing
        .get("data")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|entries| {
            entries.iter().any(|entry| {
                entry.get("id").and_then(serde_json::Value::as_str) == Some(state.model_id.as_str())
            })
        });
    if served {
        Ok(())
    } else {
        Err(ProxyError::UpstreamModel(
            "configured model is not served by the upstream",
        ))
    }
}
