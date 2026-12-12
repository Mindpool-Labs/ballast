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
    if let Some(parent) = crate::trace::parent() {
        builder = builder.header("traceparent", parent);
    }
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
    let entries = listing
        .get("data")
        .and_then(serde_json::Value::as_array)
        .ok_or(ProxyError::UpstreamModel(
            "configured model is not served by the upstream",
        ))?;
    let mut advertised = std::collections::HashSet::with_capacity(entries.len());
    for entry in entries {
        if let Some(id) = entry.get("id").and_then(serde_json::Value::as_str) {
            advertised.insert(id);
        }
    }
    if !advertised.contains(state.model_id.as_str()) {
        return Err(ProxyError::UpstreamModel(
            "configured model is not served by the upstream",
        ));
    }
    for adapter in &state.lora_adapters {
        if !advertised.contains(adapter.adapter_id.as_str()) {
            return Err(ProxyError::UpstreamModel(
                "configured LoRA adapter is not served by the upstream",
            ));
        }
    }
    *state
        .last_healthy
        .lock()
        .map_err(|_| ProxyError::Internal("health lock"))? = Some(std::time::Instant::now());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::verify_upstream_model;
    use crate::state::test_support::offline_state;
    use crate::ProxyError;
    use ballast_core::BackendKind;
    use ballast_crypto::weights::verify_weights_path;
    use bytes::Bytes;
    use http_body_util::Full;
    use hyper::server::conn::http1;
    use hyper::service::service_fn;
    use hyper::{Request, Response};
    use hyper_util::rt::TokioIo;
    use serde_json::json;
    use std::error::Error;
    use std::net::SocketAddr;
    use tokio::net::TcpListener;

    async fn spawn_models_mock(ids: Vec<&'static str>) -> Result<SocketAddr, Box<dyn Error>> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let body = serde_json::to_vec(&json!({
            "object": "list",
            "data": ids.into_iter().map(|id| json!({ "id": id })).collect::<Vec<_>>(),
        }))?;
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let bytes = body.clone();
                tokio::spawn(async move {
                    let _ = http1::Builder::new()
                        .serve_connection(
                            TokioIo::new(stream),
                            service_fn(move |_req: Request<hyper::body::Incoming>| {
                                let bytes = bytes.clone();
                                async move {
                                    Ok::<_, std::convert::Infallible>(Response::new(Full::new(
                                        Bytes::from(bytes),
                                    )))
                                }
                            }),
                        )
                        .await;
                });
            }
        });
        Ok(addr)
    }

    #[tokio::test]
    async fn verify_upstream_model_checks_base_and_all_configured_adapters(
    ) -> Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let a_dir = tmp.path().join("a");
        let b_dir = tmp.path().join("b");
        std::fs::create_dir(&a_dir)?;
        std::fs::create_dir(&b_dir)?;
        std::fs::write(a_dir.join("w.bin"), b"a")?;
        std::fs::write(b_dir.join("w.bin"), b"b")?;
        let a_sha = verify_weights_path(&a_dir, None)?
            .manifest_sha256()
            .to_string();
        let b_sha = verify_weights_path(&b_dir, None)?
            .manifest_sha256()
            .to_string();

        // Missing one adapter fails closed.
        let incomplete_addr = spawn_models_mock(vec!["test-model", "lora-a"]).await?;
        let (incomplete_state, _i1, _w1) = offline_state(BackendKind::Vllm, |cfg| {
            cfg.upstream = ballast_core::endpoint::BackendEndpoint::LoopbackTcp(incomplete_addr);
            cfg.add_lora_adapter("lora-a".to_string(), a_dir.clone(), a_sha.clone());
            cfg.add_lora_adapter("lora-b".to_string(), b_dir.clone(), b_sha.clone());
        })?;
        assert!(matches!(
            verify_upstream_model(&incomplete_state).await,
            Err(ProxyError::UpstreamModel(
                "configured LoRA adapter is not served by the upstream"
            ))
        ));

        // Advertising base + all adapters succeeds.
        let ok_addr = spawn_models_mock(vec!["test-model", "lora-a", "lora-b"]).await?;
        let (ok_state, _i2, _w2) = offline_state(BackendKind::Vllm, |cfg| {
            cfg.upstream = ballast_core::endpoint::BackendEndpoint::LoopbackTcp(ok_addr);
            cfg.add_lora_adapter("lora-a".to_string(), a_dir, a_sha);
            cfg.add_lora_adapter("lora-b".to_string(), b_dir, b_sha);
        })?;
        assert!(verify_upstream_model(&ok_state).await.is_ok());
        Ok(())
    }
}
