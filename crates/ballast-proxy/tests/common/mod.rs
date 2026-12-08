// SPDX-License-Identifier: Apache-2.0

//! Shared fixtures for proxy integration tests: TLS client, mock backend over UDS and
//! loopback TCP, OAGS grant signing, and a booted proxy.

#![allow(dead_code, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

use ballast_core::endpoint::BackendEndpoint;
use ballast_core::secrets::SecretBytes;
use ballast_core::BackendKind;
use ballast_crypto::receipt::{sign_grant_envelope, Ed25519Keypair};
use ballast_proxy::{serve_tls, ProxyConfig, ProxyState};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::header::{CONTENT_TYPE, HOST};
use hyper::server::conn::http1 as server_http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::error::Error;
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tempfile::TempDir;
use tokio::net::{TcpListener, TcpStream, UnixListener};
use tokio_rustls::rustls::pki_types::{CertificateDer, ServerName};
use tokio_rustls::rustls::{self, ClientConfig, RootCertStore};
use tokio_rustls::TlsConnector;

pub type BoxError = Box<dyn Error + Send + Sync>;

pub const MODEL: &str = "test-model";
pub const ISSUER_ID: &str = "issuer-1";

/// Returns the current Unix time in seconds.
pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../ballast-crypto/tests/fixtures")
        .join(name)
}

/// Returns the listener certificate and key PEM from the shared fixtures.
pub fn tls_pems() -> Result<(Vec<u8>, Vec<u8>), BoxError> {
    Ok((
        std::fs::read(fixture("test-leaf-cert.pem"))?,
        std::fs::read(fixture("test-leaf-key.pem"))?,
    ))
}

/// Decodes the first PEM block of `pem` into DER bytes.
pub fn pem_to_der(pem: &[u8]) -> Result<Vec<u8>, BoxError> {
    let text = std::str::from_utf8(pem)?;
    let body: String = text
        .lines()
        .filter(|line| !line.starts_with("-----"))
        .collect();
    Ok(STANDARD.decode(body)?)
}

/// Creates a weight directory holding one file.
pub fn weights_dir() -> Result<TempDir, BoxError> {
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("model.safetensors"), b"weights-for-tests")?;
    Ok(dir)
}

/// Creates the per-test issuer key.
pub fn issuer() -> Result<Ed25519Keypair, BoxError> {
    Ok(Ed25519Keypair::generate()?)
}

/// Fields of one OAGS grant. Defaults grant the model for one hour.
#[derive(Clone, Debug)]
pub struct GrantSpec {
    pub grant_id: String,
    pub tenant_id: String,
    pub issuer_id: String,
    pub audience: String,
    pub allowed_models: Vec<String>,
    pub min_tier: &'static str,
    pub max_prompt_tokens: u64,
    pub max_completion_tokens: u64,
    pub budget: u64,
    pub not_before: u64,
    pub expires: u64,
}

impl GrantSpec {
    pub fn new(audience: &str, tenant: &str) -> Self {
        let t = now();
        Self {
            grant_id: format!("grt_{tenant}"),
            tenant_id: tenant.to_string(),
            issuer_id: ISSUER_ID.to_string(),
            audience: audience.to_string(),
            allowed_models: vec![MODEL.to_string()],
            min_tier: "sovereign-local",
            max_prompt_tokens: 4096,
            max_completion_tokens: 512,
            budget: 100_000,
            not_before: t.saturating_sub(60),
            expires: t.saturating_add(3600),
        }
    }

    /// Signs the grant with `issuer` and returns the `X-OAGS-Grant` envelope.
    pub fn envelope(&self, issuer: &Ed25519Keypair) -> Result<String, BoxError> {
        let raw = json!({
            "schema_version": "oags.inference-grant.v1",
            "grant_id": self.grant_id,
            "tenant_id": self.tenant_id,
            "issuer_id": self.issuer_id,
            "audience": self.audience,
            "allowed_models": self.allowed_models,
            "min_assurance_tier": self.min_tier,
            "max_prompt_tokens": self.max_prompt_tokens,
            "max_completion_tokens": self.max_completion_tokens,
            "max_total_tokens_budget": self.budget,
            "not_before_unix": self.not_before,
            "expires_at_unix": self.expires,
        });
        let bytes = serde_json::to_vec(&raw)?;
        Ok(sign_grant_envelope(issuer, &bytes)?)
    }
}

/// One request the mock backend received.
#[derive(Clone, Debug)]
pub struct MockRequest {
    pub path: String,
    pub body: Vec<u8>,
    pub header_names: Vec<String>,
}

/// Reply from a mock handler.
#[derive(Clone, Debug)]
pub struct MockReply {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
}

impl MockReply {
    pub fn json(status: u16, value: &Value) -> Self {
        Self {
            status,
            content_type: "application/json",
            body: serde_json::to_vec(value).unwrap_or_default(),
        }
    }

    pub fn sse(body: &str) -> Self {
        Self {
            status: 200,
            content_type: "text/event-stream",
            body: body.as_bytes().to_vec(),
        }
    }
}

type Handler = Arc<dyn Fn(&str, &[u8]) -> MockReply + Send + Sync>;

/// Mock backend that records every request.
#[derive(Clone)]
pub struct Mock {
    pub recorded: Arc<Mutex<Vec<MockRequest>>>,
    handler: Handler,
}

impl Mock {
    pub fn new(handler: impl Fn(&str, &[u8]) -> MockReply + Send + Sync + 'static) -> Self {
        Self {
            recorded: Arc::new(Mutex::new(Vec::new())),
            handler: Arc::new(handler),
        }
    }

    pub fn requests(&self) -> Vec<MockRequest> {
        self.recorded.lock().map(|g| g.clone()).unwrap_or_default()
    }

    async fn handle(&self, req: Request<Incoming>) -> Response<Full<Bytes>> {
        let (parts, body) = req.into_parts();
        let bytes = body
            .collect()
            .await
            .map(http_body_util::Collected::to_bytes)
            .unwrap_or_default();
        let path = parts.uri.path().to_string();
        let header_names = parts
            .headers
            .keys()
            .map(|k| k.as_str().to_string())
            .collect();
        if let Ok(mut log) = self.recorded.lock() {
            log.push(MockRequest {
                path: path.clone(),
                body: bytes.to_vec(),
                header_names,
            });
        }
        let reply = (self.handler)(&path, &bytes);
        Response::builder()
            .status(reply.status)
            .header(CONTENT_TYPE, reply.content_type)
            .body(Full::new(Bytes::from(reply.body)))
            .unwrap_or_else(|_| Response::new(Full::new(Bytes::new())))
    }

    async fn serve_io<T>(self, io: T)
    where
        T: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
    {
        let service = service_fn(move |req: Request<Incoming>| {
            let mock = self.clone();
            async move { Ok::<_, Infallible>(mock.handle(req).await) }
        });
        let _ = server_http1::Builder::new()
            .serve_connection(TokioIo::new(io), service)
            .await;
    }
}

/// Mock handler for the standard test model.
pub fn standard_handler() -> impl Fn(&str, &[u8]) -> MockReply + Send + Sync + 'static {
    |path: &str, body: &[u8]| match path {
        "/v1/models" => MockReply::json(
            200,
            &json!({ "object": "list", "data": [{ "id": MODEL, "object": "model" }] }),
        ),
        "/v1/chat/completions" => {
            let stream = serde_json::from_slice::<Value>(body)
                .ok()
                .and_then(|v| v.get("stream").and_then(Value::as_bool))
                .unwrap_or(false);
            if stream {
                MockReply::sse(
                    "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null,\"logprobs\":{\"junk\":1}}],\"extra\":1}\n\ndata: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\ndata: [DONE]\n\n",
                )
            } else {
                MockReply::json(
                    200,
                    &json!({
                        "id": "cmpl-1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": MODEL,
                        "system_fingerprint": "leak-me-not",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": "answer" },
                            "finish_reason": "stop",
                            "logprobs": null
                        }],
                        "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 }
                    }),
                )
            }
        }
        _ => MockReply::json(404, &json!({ "error": "not found" })),
    }
}

/// Starts a loopback TCP mock and returns its address.
pub async fn spawn_tcp_mock(mock: Mock) -> Result<SocketAddr, BoxError> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        while let Ok((tcp, _)) = listener.accept().await {
            tokio::spawn(mock.clone().serve_io(tcp));
        }
    });
    Ok(addr)
}

/// Starts a Unix socket mock at `path` with mode `0o600`.
pub fn spawn_uds_mock(mock: Mock, path: &Path) -> Result<(), BoxError> {
    let listener = UnixListener::bind(path)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            tokio::spawn(mock.clone().serve_io(stream));
        }
    });
    Ok(())
}

/// Creates a `0o700` directory for the Unix socket.
pub fn socket_dir() -> Result<TempDir, BoxError> {
    let dir = tempfile::tempdir()?;
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700))?;
    Ok(dir)
}

/// A running proxy with its backend and fixtures. Drop to stop nothing: tasks end with the runtime.
pub struct Booted {
    pub addr: SocketAddr,
    pub state: Arc<ProxyState>,
    pub issuer: Ed25519Keypair,
    pub mock: Mock,
    pub ca_der: Vec<u8>,
    pub weights: TempDir,
    pub sock: Option<TempDir>,
    pub sock_path: Option<PathBuf>,
}

impl Booted {
    pub fn grant(&self, tenant: &str) -> Result<String, BoxError> {
        GrantSpec::new(self.state.audience(), tenant).envelope(&self.issuer)
    }

    pub fn spec(&self, tenant: &str) -> GrantSpec {
        GrantSpec::new(self.state.audience(), tenant)
    }
}

/// Transport the proxy uses to reach its backend.
pub enum Transport {
    Uds,
    Loopback,
}

/// Boots a proxy, its mock backend, and the TLS listener.
pub async fn boot(
    backend: BackendKind,
    transport: Transport,
    mock: Mock,
    tweak: impl FnOnce(&mut ProxyConfig),
) -> Result<Booted, BoxError> {
    let weights = weights_dir()?;
    let issuer = issuer()?;
    let (cert, key) = tls_pems()?;
    let ca_der = pem_to_der(&std::fs::read(fixture("test-ca-cert.pem"))?)?;

    let mut trusted = HashMap::new();
    trusted.insert(ISSUER_ID.to_string(), issuer.verifying_key_bytes());

    let (endpoint, sock, sock_path) = match transport {
        Transport::Uds => {
            let sock = socket_dir()?;
            let path = sock.path().join("backend.sock");
            spawn_uds_mock(mock.clone(), &path)?;
            (
                BackendEndpoint::UnixSocket(path.clone()),
                Some(sock),
                Some(path),
            )
        }
        Transport::Loopback => {
            let addr = spawn_tcp_mock(mock.clone()).await?;
            (BackendEndpoint::LoopbackTcp(addr), None, None)
        }
    };

    let mut config = ProxyConfig::sovereign_local(
        backend,
        endpoint,
        MODEL.to_string(),
        trusted,
        weights.path().to_path_buf(),
        cert,
        SecretBytes::new(key),
    );
    config.allow_loopback_upstream = true;
    tweak(&mut config);
    let state = Arc::new(ProxyState::new(config)?);
    ballast_proxy::verify_upstream_model(&state).await?;

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(serve_tls(
        listener,
        Arc::clone(&state),
        std::future::pending::<()>(),
    ));

    Ok(Booted {
        addr,
        state,
        issuer,
        mock,
        ca_der,
        weights,
        sock,
        sock_path,
    })
}

/// Result of one HTTPS request to the proxy.
pub struct Reply {
    pub status: StatusCode,
    pub headers: hyper::HeaderMap,
    pub body: Bytes,
    pub tls_version: Option<rustls::ProtocolVersion>,
}

/// Sends one HTTPS request over TLS 1.3 with the test CA as the only trust anchor.
pub async fn https(
    addr: SocketAddr,
    ca_der: &[u8],
    method: Method,
    path: &str,
    headers: &[(&str, &str)],
    body: Vec<u8>,
) -> Result<Reply, BoxError> {
    let mut roots = RootCertStore::empty();
    roots.add(CertificateDer::from(ca_der.to_vec()))?;
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let config = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_root_certificates(roots)
        .with_no_client_auth();
    let connector = TlsConnector::from(Arc::new(config));
    let tcp = TcpStream::connect(addr).await?;
    let tls = connector
        .connect(ServerName::try_from("localhost")?, tcp)
        .await?;
    let tls_version = tls.get_ref().1.protocol_version();

    let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(tls)).await?;
    tokio::spawn(async move {
        let _ = connection.await;
    });
    let mut builder = Request::builder()
        .method(method)
        .uri(path)
        .header(HOST, "localhost");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let request = builder.body(Full::new(Bytes::from(body)))?;
    let response = sender.send_request(request).await?;
    let status = response.status();
    let headers = response.headers().clone();
    let body = response.into_body().collect().await?.to_bytes();
    Ok(Reply {
        status,
        headers,
        body,
        tls_version,
    })
}

/// Convenience: `POST /v1/chat/completions` with a grant and a JSON body.
pub async fn chat(booted: &Booted, envelope: &str, body: &Value) -> Result<Reply, BoxError> {
    https(
        booted.addr,
        &booted.ca_der,
        Method::POST,
        "/v1/chat/completions",
        &[
            ("content-type", "application/json"),
            ("x-oags-grant", envelope),
        ],
        serde_json::to_vec(body)?,
    )
    .await
}

/// A minimal valid chat body for `MODEL`.
pub fn chat_body() -> Value {
    json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": "hello there" }],
        "max_tokens": 64,
    })
}

/// Parses the response body as JSON.
pub fn json_body(reply: &Reply) -> Result<Value, BoxError> {
    Ok(serde_json::from_slice(&reply.body)?)
}

/// Builds a proxy state without binding any socket. Upstream calls are not made by the
/// requests these tests send, so the loopback endpoint is only validated.
pub fn offline_state(
    tweak: impl FnOnce(&mut ProxyConfig),
) -> Result<(Arc<ProxyState>, Ed25519Keypair, TempDir), BoxError> {
    let weights = weights_dir()?;
    let issuer = issuer()?;
    let (cert, key) = tls_pems()?;
    let mut trusted = HashMap::new();
    trusted.insert(ISSUER_ID.to_string(), issuer.verifying_key_bytes());
    let mut config = ProxyConfig::sovereign_local(
        BackendKind::Vllm,
        BackendEndpoint::LoopbackTcp("127.0.0.1:9".parse()?),
        MODEL.to_string(),
        trusted,
        weights.path().to_path_buf(),
        cert,
        SecretBytes::new(key),
    );
    config.allow_loopback_upstream = true;
    tweak(&mut config);
    let state = Arc::new(ProxyState::new(config)?);
    Ok((state, issuer, weights))
}
