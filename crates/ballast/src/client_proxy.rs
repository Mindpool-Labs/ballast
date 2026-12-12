// SPDX-License-Identifier: Apache-2.0

//! Loopback-only local OpenAI-compatible HTTP sidecar (`ballast client-proxy`).
//!
//! Bridges unmodified OpenAI-compatible SDKs to a remote Ballast server over
//! attested, SPKI-pinned TLS 1.3 and RFC 9180 HPKE, enforcing strict local HTTP
//! boundary checks, per-request grant loading, serialized re-attestation on
//! pre-send key/SPKI rotation, and strict receipt-before-release on all routes.

use crate::attest_client::{wall_clock_unix, AttestVerifyOptions, MAX_CLI_FILE_BYTES};
use crate::request_client::{
    attest_server, dispatch_verified_request, parse_grant_token, trim_zeroizing_string,
    validate_base_origin_url, AttestCollateralBytes, AttestSessionParams, CliEndpoint,
    DispatchError, LoadedGrant, RequestClientError, VerifiedAttestationSession, VerifiedResponse,
    ZeroizingBytesOwner,
};
use ballast_core::schema::parse_json_no_duplicate_keys;
use ballast_core::secrets::SecretBytes;
use ballast_core::AssuranceTier;
use ballast_crypto::constant_time_eq;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use http_body_util::{BodyExt, Full};
use hyper::body::{Body, Bytes, Frame, Incoming};
use hyper::header::{self, HeaderName, HeaderValue};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::fmt;
use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;
use thiserror::Error;
use tokio::net::TcpListener;
use tokio::sync::{Mutex, OwnedSemaphorePermit, RwLock, Semaphore};
use tokio::time::{timeout, Instant};
use zeroize::{Zeroize, Zeroizing};

/// Default local request body limit (4 MiB).
pub(crate) const MAX_CLIENT_REQUEST_BYTES: usize = 4 * 1024 * 1024;
/// Read deadline for local inbound request headers and bodies.
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(15);
const BODY_READ_TIMEOUT: Duration = Duration::from_secs(15);
/// Minimum accepted bearer token length from `--client-auth-token-file`.
const MIN_CLIENT_AUTH_TOKEN_BYTES: usize = 32;
/// Maximum accepted bearer token length from `--client-auth-token-file`.
const MAX_CLIENT_AUTH_TOKEN_BYTES: usize = 256;
/// Maximum raw file bytes read from `--client-auth-token-file`.
const MAX_AUTH_TOKEN_FILE_BYTES: usize = 512;
const GRANT_ENV_VAR: &str = "BALLAST_OAGS_GRANT";
const GRANT_HEADER: &str = "x-oags-grant";
const RECEIPT_HEADER: &str = "x-oags-receipt";
const REQUEST_ID_HEADER: &str = "x-request-id";

/// Errors returned during `ballast client-proxy` startup and runtime.
#[derive(Debug, Error)]
pub enum ClientProxyError {
    #[error("invalid argument: {0}")]
    InvalidArgument(&'static str),
    #[error("--listen address must be loopback (127.0.0.1 or ::1)")]
    NonLoopbackListen,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Request(#[from] RequestClientError),
}

/// Configuration for [`ClientProxyState::prepare`] and [`run_client_proxy`].
#[derive(Clone)]
pub(crate) struct ClientProxyConfig {
    pub policy: ballast_crypto::receipt::VerificationPolicy,
    pub progressive: bool,
    pub max_bytes: usize,
    pub listen: SocketAddr,
    pub upstream_url: String,
    pub client_auth_token_file: PathBuf,
    pub grant_file: Option<PathBuf>,
    pub grant_env_override: Option<Zeroizing<String>>,
    pub plaintext: bool,
    pub timeout_secs: u64,
    pub attest_refresh_secs: u64,
    pub max_concurrency: usize,
    pub nonce: Option<String>,
    pub pin_spki: Option<String>,
    pub require_hpke_flag: bool,
    pub attest_options: AttestVerifyOptions,
    pub collateral: AttestCollateralBytes,
}

impl fmt::Debug for ClientProxyConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientProxyConfig")
            .field("policy", &self.policy)
            .field("progressive", &self.progressive)
            .field("max_bytes", &self.max_bytes)
            .field("listen", &self.listen)
            .field("upstream_url", &self.upstream_url)
            .field("client_auth_token_file", &self.client_auth_token_file)
            .field("grant_file", &self.grant_file)
            .field(
                "grant_env_override",
                &self.grant_env_override.as_ref().map(|_| "[REDACTED]"),
            )
            .field("plaintext", &self.plaintext)
            .field("timeout_secs", &self.timeout_secs)
            .field("attest_refresh_secs", &self.attest_refresh_secs)
            .field("max_concurrency", &self.max_concurrency)
            .field("nonce", &self.nonce)
            .field("pin_spki", &self.pin_spki)
            .field("require_hpke_flag", &self.require_hpke_flag)
            .field("attest_options", &self.attest_options)
            .field("collateral", &self.collateral)
            .finish()
    }
}

enum GrantSource {
    File(PathBuf),
    Env(Arc<LoadedGrant>),
}

impl fmt::Debug for GrantSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::File(path) => f.debug_tuple("File").field(path).finish(),
            Self::Env(_) => f.write_str("Env([REDACTED])"),
        }
    }
}

/// Shared runtime state for `ballast client-proxy`.
#[derive(Debug)]
pub(crate) struct ClientProxyState {
    policy: ballast_crypto::receipt::VerificationPolicy,
    progressive: bool,
    max_bytes: usize,
    upstream_origin: String,
    client_auth_token: SecretBytes,
    grant_source: GrantSource,
    plaintext: bool,
    timeout: Duration,
    attest_refresh_secs: u64,
    pin_spki: Option<String>,
    require_hpke_flag: bool,
    attest_options: AttestVerifyOptions,
    collateral: AttestCollateralBytes,
    conn_limit: Arc<Semaphore>,
    inflight: Arc<Semaphore>,
    cache: RwLock<Option<Arc<VerifiedAttestationSession>>>,
    refresh_lock: Mutex<()>,
}

impl ClientProxyState {
    /// Validates startup invariants, loads secrets, and performs fail-closed initial attestation.
    pub(crate) async fn prepare(cfg: ClientProxyConfig) -> Result<Arc<Self>, ClientProxyError> {
        if !cfg.listen.ip().is_loopback() {
            return Err(ClientProxyError::NonLoopbackListen);
        }
        if cfg.timeout_secs == 0 || cfg.timeout_secs > 3600 {
            return Err(ClientProxyError::InvalidArgument(
                "--timeout-secs must be between 1 and 3600",
            ));
        }
        if !(30..=900).contains(&cfg.attest_refresh_secs) {
            return Err(ClientProxyError::InvalidArgument(
                "--attest-refresh-secs must be between 30 and 900",
            ));
        }
        if cfg.max_concurrency == 0 || cfg.max_concurrency > 256 {
            return Err(ClientProxyError::InvalidArgument(
                "--max-concurrency must be between 1 and 256",
            ));
        }
        if cfg.plaintext && cfg.require_hpke_flag {
            return Err(ClientProxyError::InvalidArgument(
                "--plaintext conflicts with --require-hpke",
            ));
        }

        let (_, upstream_origin) = validate_base_origin_url(&cfg.upstream_url)?;
        let client_auth_token = load_client_auth_token(&cfg.client_auth_token_file)?;

        let (grant_source, initial_grant) = if let Some(path) = cfg.grant_file {
            let loaded = Arc::new(load_grant_file_secure(&path)?);
            (GrantSource::File(path), loaded)
        } else {
            let raw = match cfg.grant_env_override {
                Some(val) => trim_zeroizing_string(val),
                None => match std::env::var(GRANT_ENV_VAR) {
                    Ok(val) => trim_zeroizing_string(Zeroizing::new(val)),
                    Err(_) => {
                        return Err(ClientProxyError::Request(RequestClientError::MissingGrant));
                    }
                },
            };
            let loaded = Arc::new(parse_grant_token(raw)?);
            (GrantSource::Env(Arc::clone(&loaded)), loaded)
        };

        let timeout = Duration::from_secs(cfg.timeout_secs);
        let initial_session = attest_server(&AttestSessionParams {
            policy: &cfg.policy,
            base_url: &upstream_origin,
            nonce: cfg.nonce.as_deref(),
            pin_spki: cfg.pin_spki.as_deref(),
            plaintext: cfg.plaintext,
            require_hpke_flag: cfg.require_hpke_flag,
            min_tier_override: Some(initial_grant.min_assurance_tier),
            attest_options: &cfg.attest_options,
            refresh_ttl_secs: cfg.attest_refresh_secs,
            io_timeout: timeout,
            collateral: &cfg.collateral,
            enforce_collateral_deadlines: true,
        })
        .await?;

        let max_conns = cfg.max_concurrency.saturating_mul(2).max(16);
        Ok(Arc::new(Self {
            policy: cfg.policy,
            progressive: cfg.progressive,
            max_bytes: cfg.max_bytes,
            upstream_origin,
            client_auth_token,
            grant_source,
            plaintext: cfg.plaintext,
            timeout,
            attest_refresh_secs: cfg.attest_refresh_secs,
            pin_spki: cfg.pin_spki,
            require_hpke_flag: cfg.require_hpke_flag,
            attest_options: cfg.attest_options,
            collateral: cfg.collateral,
            conn_limit: Arc::new(Semaphore::new(max_conns)),
            inflight: Arc::new(Semaphore::new(cfg.max_concurrency)),
            cache: RwLock::new(Some(Arc::new(initial_session))),
            refresh_lock: Mutex::new(()),
        }))
    }

    fn load_active_grant(&self) -> Result<Arc<LoadedGrant>, ClientProxyError> {
        match &self.grant_source {
            GrantSource::File(path) => Ok(Arc::new(load_grant_file_secure(path)?)),
            GrantSource::Env(grant) => Ok(Arc::clone(grant)),
        }
    }

    async fn get_or_refresh_session(
        &self,
        min_tier_override: Option<AssuranceTier>,
    ) -> Result<Arc<VerifiedAttestationSession>, RequestClientError> {
        let now_unix = wall_clock_unix()?;
        let now_instant = Instant::now();
        if let Some(existing) = self.cache.read().await.as_ref().cloned() {
            if existing.is_fresh(now_unix, now_instant)
                && min_tier_override.is_none_or(|min| existing.bundle.assurance_tier >= min)
            {
                return Ok(existing);
            }
        }
        self.refresh_session_serialized(None, min_tier_override)
            .await
    }

    async fn refresh_session_serialized(
        &self,
        stale_if_matching: Option<&Arc<VerifiedAttestationSession>>,
        min_tier_override: Option<AssuranceTier>,
    ) -> Result<Arc<VerifiedAttestationSession>, RequestClientError> {
        let _guard = self.refresh_lock.lock().await;
        let now_unix = wall_clock_unix()?;
        let now_instant = Instant::now();
        if let Some(current) = self.cache.read().await.as_ref().cloned() {
            let replaced = stale_if_matching.is_some_and(|stale| !Arc::ptr_eq(&current, stale));
            let tier_ok = min_tier_override.is_none_or(|min| current.bundle.assurance_tier >= min);
            if current.is_fresh(now_unix, now_instant)
                && tier_ok
                && (stale_if_matching.is_none() || replaced)
            {
                return Ok(current);
            }
        }

        let refreshed = match attest_server(&AttestSessionParams {
            policy: &self.policy,
            base_url: &self.upstream_origin,
            nonce: None,
            pin_spki: self.pin_spki.as_deref(),
            plaintext: self.plaintext,
            require_hpke_flag: self.require_hpke_flag,
            min_tier_override,
            attest_options: &self.attest_options,
            refresh_ttl_secs: self.attest_refresh_secs,
            io_timeout: self.timeout,
            collateral: &self.collateral,
            enforce_collateral_deadlines: true,
        })
        .await
        {
            Ok(session) => Arc::new(session),
            Err(err) => {
                *self.cache.write().await = None;
                return Err(err);
            }
        };

        *self.cache.write().await = Some(Arc::clone(&refreshed));
        Ok(refreshed)
    }

    async fn invalidate_session_if_matching(&self, target: &Arc<VerifiedAttestationSession>) {
        let mut guard = self.cache.write().await;
        if guard
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, target))
        {
            *guard = None;
        }
    }

    #[cfg(test)]
    async fn replace_cached_spki_for_test(&self, fake_spki: String) {
        let mut guard = self.cache.write().await;
        if let Some(current) = guard.as_ref() {
            let mut cloned = (**current).clone();
            cloned.bundle.tls_spki_sha256 = fake_spki;
            *guard = Some(Arc::new(cloned));
        }
    }

    #[cfg(test)]
    async fn expire_cached_session_for_test(&self) {
        let mut guard = self.cache.write().await;
        if let Some(current) = guard.as_ref() {
            let mut cloned = (**current).clone();
            cloned.expires_at_unix = 1;
            cloned.expires_at = Instant::now();
            *guard = Some(Arc::new(cloned));
        }
    }
}

/// Validates config, attests the upstream server, binds the loopback listener, and serves until
/// `shutdown` completes.
pub(crate) async fn run_client_proxy<F>(
    cfg: ClientProxyConfig,
    shutdown: F,
) -> Result<(), ClientProxyError>
where
    F: Future<Output = ()> + Send,
{
    let listen_addr = cfg.listen;
    let state = ClientProxyState::prepare(cfg).await?;
    let listener = TcpListener::bind(listen_addr).await?;
    let bound_addr = listener.local_addr()?;
    tracing::info!(
        listen = %bound_addr,
        upstream = %state.upstream_origin,
        "ballast client-proxy listening"
    );
    serve_client_proxy(listener, state, shutdown).await
}

/// Serves an already-bound loopback [`TcpListener`] with `state` until `shutdown` resolves.
pub(crate) async fn serve_client_proxy<F>(
    listener: TcpListener,
    state: Arc<ClientProxyState>,
    shutdown: F,
) -> Result<(), ClientProxyError>
where
    F: Future<Output = ()> + Send,
{
    let bound_addr = listener.local_addr()?;
    if !bound_addr.ip().is_loopback() {
        return Err(ClientProxyError::NonLoopbackListen);
    }
    tokio::pin!(shutdown);

    loop {
        tokio::select! {
            biased;
            () = &mut shutdown => break,
            accepted = listener.accept() => {
                let (stream, _peer) = match accepted {
                    Ok(conn) => conn,
                    Err(err) => {
                        tracing::warn!(error = %err, "client-proxy accept failed");
                        continue;
                    }
                };
                let Ok(conn_permit) = Arc::clone(&state.conn_limit).try_acquire_owned() else {
                    drop(stream);
                    continue;
                };
                let state = Arc::clone(&state);
                tokio::spawn(async move {
                    let _conn_permit = conn_permit;
                    let io = TokioIo::new(stream);
                    let svc = service_fn(move |req: Request<Incoming>| {
                        let state = Arc::clone(&state);
                        async move {
                            Ok::<_, Infallible>(handle_local_request(state, bound_addr, req).await)
                        }
                    });
                    if let Err(err) = http1::Builder::new()
                        .timer(TokioTimer::new())
                        .header_read_timeout(HEADER_READ_TIMEOUT)
                        .serve_connection(io, svc)
                        .await
                    {
                        tracing::debug!(error = %err, "client-proxy connection closed");
                    }
                });
            }
        }
    }
    Ok(())
}

enum ProxyBody {
    Progressive {
        rx: tokio::sync::mpsc::Receiver<Zeroizing<Vec<u8>>>,
        _permit: OwnedSemaphorePermit,
    },
    Static {
        body: Full<Bytes>,
        _permit: Option<OwnedSemaphorePermit>,
    },
    Verified(ZeroizingBody),
}

impl Body for ProxyBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match &mut *self {
            Self::Progressive { rx, .. } => rx.poll_recv(cx).map(|o| {
                o.map(|bytes| Ok(Frame::data(Bytes::from_owner(ZeroizingBytesOwner(bytes)))))
            }),
            Self::Static { body, .. } => Pin::new(body).poll_frame(cx),
            Self::Verified(inner) => Pin::new(inner).poll_frame(cx),
        }
    }

    fn is_end_stream(&self) -> bool {
        match self {
            Self::Progressive { rx, .. } => rx.is_closed() && rx.is_empty(),
            Self::Static { body, .. } => body.is_end_stream(),
            Self::Verified(inner) => inner.is_end_stream(),
        }
    }
}

struct ZeroizingBody {
    chunks: std::vec::IntoIter<Zeroizing<Vec<u8>>>,
    _permit: Option<OwnedSemaphorePermit>,
}

impl ZeroizingBody {
    fn new(chunks: Vec<Zeroizing<Vec<u8>>>, permit: OwnedSemaphorePermit) -> Self {
        Self {
            chunks: chunks.into_iter(),
            _permit: Some(permit),
        }
    }
}

impl Body for ZeroizingBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        for chunk in self.chunks.by_ref() {
            if !chunk.is_empty() {
                let frame = Frame::data(Bytes::from_owner(ZeroizingBytesOwner(chunk)));
                return Poll::Ready(Some(Ok(frame)));
            }
        }
        Poll::Ready(None)
    }
}

pub(crate) struct ZeroizingValue(pub(crate) Value);

impl Deref for ZeroizingValue {
    type Target = Value;

    fn deref(&self) -> &Value {
        &self.0
    }
}

impl Drop for ZeroizingValue {
    fn drop(&mut self) {
        zeroize_tree(&mut self.0);
    }
}

fn zeroize_tree(value: &mut Value) {
    match value {
        Value::String(text) => text.zeroize(),
        Value::Array(items) => items.iter_mut().for_each(zeroize_tree),
        Value::Object(map) => {
            for (mut key, mut val) in std::mem::take(map) {
                key.zeroize();
                zeroize_tree(&mut val);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

async fn handle_local_request(
    state: Arc<ClientProxyState>,
    bound_addr: SocketAddr,
    req: Request<Incoming>,
) -> Response<ProxyBody> {
    if let Some(rejection) = check_local_boundary_before_auth(&req, bound_addr) {
        return rejection;
    }

    let method = req.method().clone();
    let path = req.uri().path().to_owned();

    if method == Method::GET && path == "/healthz" {
        if req.headers().contains_key(GRANT_HEADER) {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request");
        }
        return handle_healthz(&state).await;
    }

    if !authorize_bearer(&req, &state.client_auth_token) {
        return error_response(StatusCode::UNAUTHORIZED, "unauthorized");
    }

    if req.headers().contains_key(GRANT_HEADER) {
        return error_response(StatusCode::BAD_REQUEST, "invalid_request");
    }

    match (method, path.as_str()) {
        (Method::GET, "/v1/models") => handle_models(&state).await,
        (Method::POST, "/v1/chat/completions") => {
            handle_inference(&state, CliEndpoint::Chat, req).await
        }
        (Method::POST, "/v1/completions") => {
            handle_inference(&state, CliEndpoint::Completions, req).await
        }
        (Method::POST, "/v1/embeddings") => {
            handle_inference(&state, CliEndpoint::Embeddings, req).await
        }
        (Method::POST, "/v1/messages") => {
            handle_inference(&state, CliEndpoint::Messages, req).await
        }
        (Method::POST, "/v1/rerank") => handle_inference(&state, CliEndpoint::Rerank, req).await,
        (Method::POST, "/v1/responses") => {
            handle_inference(&state, CliEndpoint::Responses, req).await
        }
        _ => error_response(StatusCode::NOT_FOUND, "not_found"),
    }
}

fn check_local_boundary_before_auth(
    req: &Request<Incoming>,
    bound_addr: SocketAddr,
) -> Option<Response<ProxyBody>> {
    if req.method() == Method::CONNECT {
        return Some(error_response(StatusCode::BAD_REQUEST, "invalid_request"));
    }
    let uri = req.uri();
    if uri.scheme().is_some()
        || uri.authority().is_some()
        || !uri.path().starts_with('/')
        || uri.to_string().contains("://")
    {
        return Some(error_response(StatusCode::BAD_REQUEST, "invalid_request"));
    }
    if req.headers().contains_key(":authority") {
        return Some(error_response(StatusCode::BAD_REQUEST, "invalid_request"));
    }

    let mut host_values = req.headers().get_all(header::HOST).iter();
    let (Some(host_hdr), None) = (host_values.next(), host_values.next()) else {
        return Some(error_response(StatusCode::BAD_REQUEST, "invalid_request"));
    };
    let Ok(host_str) = host_hdr.to_str() else {
        return Some(error_response(StatusCode::BAD_REQUEST, "invalid_request"));
    };
    if !host_matches_listener(host_str, bound_addr) {
        return Some(error_response(StatusCode::BAD_REQUEST, "invalid_request"));
    }

    if req.headers().contains_key(header::ORIGIN) {
        return Some(error_response(StatusCode::FORBIDDEN, "forbidden"));
    }
    None
}

fn host_matches_listener(host_hdr: &str, bound_addr: SocketAddr) -> bool {
    let lower = host_hdr.trim().to_ascii_lowercase();
    let port = bound_addr.port();
    let (bound_ip_only, bound_ip_port) = match bound_addr.ip() {
        IpAddr::V4(ip) => (ip.to_string(), format!("{ip}:{port}")),
        IpAddr::V6(ip) => (format!("[{ip}]"), format!("[{ip}]:{port}")),
    };
    if lower == bound_ip_port || lower == format!("localhost:{port}") {
        return true;
    }
    port == 80 && (lower == bound_ip_only || lower == "localhost")
}

fn authorize_bearer(req: &Request<Incoming>, expected: &SecretBytes) -> bool {
    let mut auth_values = req.headers().get_all(header::AUTHORIZATION).iter();
    let (Some(first), None) = (auth_values.next(), auth_values.next()) else {
        return false;
    };
    let Some(supplied) = first.to_str().ok().and_then(|v| v.strip_prefix("Bearer ")) else {
        return false;
    };
    constant_time_eq(supplied.as_bytes(), expected.as_slice())
}

async fn handle_healthz(state: &ClientProxyState) -> Response<ProxyBody> {
    let Ok(now_unix) = wall_clock_unix() else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "status": "degraded" }),
        );
    };
    let now_instant = Instant::now();
    let fresh = state
        .cache
        .read()
        .await
        .as_ref()
        .is_some_and(|session| session.is_fresh(now_unix, now_instant));
    if fresh {
        json_response(StatusCode::OK, &json!({ "status": "ok" }))
    } else {
        json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "status": "degraded" }),
        )
    }
}

fn busy_response() -> Response<ProxyBody> {
    let mut resp = error_response(StatusCode::TOO_MANY_REQUESTS, "busy");
    resp.headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    resp
}

async fn handle_models(state: &ClientProxyState) -> Response<ProxyBody> {
    let Ok(permit) = Arc::clone(&state.inflight).try_acquire_owned() else {
        return busy_response();
    };
    let Ok(grant) = state.load_active_grant() else {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "grant_unavailable");
    };
    let session = match state
        .get_or_refresh_session(Some(grant.min_assurance_tier))
        .await
    {
        Ok(s) => s,
        Err(err) => return map_request_client_error(&err),
    };
    let active_session = if constant_time_eq(
        grant.audience.as_bytes(),
        session.audience_sha256.as_bytes(),
    ) {
        session
    } else {
        match state
            .refresh_session_serialized(Some(&session), Some(grant.min_assurance_tier))
            .await
        {
            Ok(refreshed) => {
                if !constant_time_eq(
                    grant.audience.as_bytes(),
                    refreshed.audience_sha256.as_bytes(),
                ) {
                    return error_response(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "grant_audience_mismatch",
                    );
                }
                refreshed
            }
            Err(err) => return map_request_client_error(&err),
        }
    };

    let Ok(now_unix) = wall_clock_unix() else {
        return error_response(StatusCode::BAD_GATEWAY, "upstream_verification_failed");
    };
    let mut data = Vec::new();
    if grant.is_currently_valid(now_unix)
        && active_session.bundle.assurance_tier >= grant.min_assurance_tier
    {
        if grant
            .allowed_models
            .iter()
            .any(|m| m == &active_session.bundle.model_id)
        {
            data.push(json!({
                "id": active_session.bundle.model_id,
                "object": "model",
            }));
        }
        for adapter in &active_session.bundle.lora_adapters {
            if grant
                .allowed_models
                .iter()
                .any(|m| m == &adapter.adapter_id)
            {
                data.push(json!({
                    "id": adapter.adapter_id,
                    "object": "model",
                }));
            }
        }
    }
    json_response_with_permit(
        StatusCode::OK,
        &json!({
            "object": "list",
            "data": data,
        }),
        Some(permit),
    )
}

async fn handle_inference(
    state: &ClientProxyState,
    endpoint: CliEndpoint,
    req: Request<Incoming>,
) -> Response<ProxyBody> {
    let Ok(permit) = Arc::clone(&state.inflight).try_acquire_owned() else {
        return busy_response();
    };

    let body_bytes = match read_local_body(req, state.max_bytes).await {
        Ok(bytes) => bytes,
        Err(resp) => return resp,
    };

    let (requested_model, stream) = match pre_parse_request(endpoint, &body_bytes) {
        Ok(parsed) => parsed,
        Err(resp) => return resp,
    };

    let Ok(grant) = state.load_active_grant() else {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "grant_unavailable");
    };

    let session = match state
        .get_or_refresh_session(Some(grant.min_assurance_tier))
        .await
    {
        Ok(s) => s,
        Err(err) => return map_request_client_error(&err),
    };

    if state.progressive && stream && progressive_allowed(endpoint, &body_bytes) {
        return progressive_response(
            session,
            endpoint,
            grant,
            requested_model,
            body_bytes,
            state.timeout,
            permit,
        );
    }
    let first_attempt = dispatch_verified_request(
        &session,
        endpoint,
        &grant,
        &requested_model,
        &body_bytes,
        stream,
        state.timeout,
        true,
        None,
    )
    .await;

    match first_attempt {
        Ok(verified) => build_verified_response(verified, permit),
        Err(DispatchError {
            post_send: false,
            error:
                RequestClientError::GrantAudienceMismatch
                | RequestClientError::PreSendConnect(_)
                | RequestClientError::PreSendSessionExpired,
        }) => {
            retry_after_reattest(
                state,
                &session,
                endpoint,
                &grant,
                &requested_model,
                &body_bytes,
                stream,
                permit,
            )
            .await
        }
        Err(err) => handle_dispatch_error(state, &session, &err).await,
    }
}

#[allow(clippy::too_many_arguments)]
async fn retry_after_reattest(
    state: &ClientProxyState,
    stale_session: &Arc<VerifiedAttestationSession>,
    endpoint: CliEndpoint,
    grant: &LoadedGrant,
    requested_model: &str,
    body_bytes: &[u8],
    stream: bool,
    permit: OwnedSemaphorePermit,
) -> Response<ProxyBody> {
    let refreshed = match state
        .refresh_session_serialized(Some(stale_session), Some(grant.min_assurance_tier))
        .await
    {
        Ok(s) => s,
        Err(err) => return map_request_client_error(&err),
    };

    if !constant_time_eq(
        grant.audience.as_bytes(),
        refreshed.audience_sha256.as_bytes(),
    ) {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "grant_audience_mismatch");
    }

    match dispatch_verified_request(
        &refreshed,
        endpoint,
        grant,
        requested_model,
        body_bytes,
        stream,
        state.timeout,
        true,
        None,
    )
    .await
    {
        Ok(verified) => build_verified_response(verified, permit),
        Err(err) => handle_dispatch_error(state, &refreshed, &err).await,
    }
}

async fn handle_dispatch_error(
    state: &ClientProxyState,
    session: &Arc<VerifiedAttestationSession>,
    err: &DispatchError,
) -> Response<ProxyBody> {
    if err.post_send {
        state.invalidate_session_if_matching(session).await;
    }
    map_request_client_error(&err.error)
}

fn map_request_client_error(err: &RequestClientError) -> Response<ProxyBody> {
    match err {
        RequestClientError::GrantAudienceMismatch => {
            error_response(StatusCode::SERVICE_UNAVAILABLE, "grant_audience_mismatch")
        }
        RequestClientError::InvalidGrant(_) => error_response(StatusCode::FORBIDDEN, "forbidden"),
        RequestClientError::HttpStatus(status) => match *status {
            StatusCode::BAD_REQUEST => error_response(StatusCode::BAD_REQUEST, "invalid_request"),
            StatusCode::UNAUTHORIZED => error_response(StatusCode::UNAUTHORIZED, "unauthorized"),
            StatusCode::FORBIDDEN => error_response(StatusCode::FORBIDDEN, "forbidden"),
            StatusCode::NOT_FOUND => error_response(StatusCode::NOT_FOUND, "not_found"),
            StatusCode::PAYLOAD_TOO_LARGE => {
                error_response(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large")
            }
            StatusCode::TOO_MANY_REQUESTS => {
                let mut resp = error_response(StatusCode::TOO_MANY_REQUESTS, "rate_limited");
                resp.headers_mut()
                    .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
                resp
            }
            StatusCode::NOT_IMPLEMENTED => {
                error_response(StatusCode::NOT_IMPLEMENTED, "endpoint_disabled")
            }
            StatusCode::SERVICE_UNAVAILABLE => {
                error_response(StatusCode::SERVICE_UNAVAILABLE, "upstream_unavailable")
            }
            _ => error_response(StatusCode::BAD_GATEWAY, "upstream_verification_failed"),
        },
        _ => error_response(StatusCode::BAD_GATEWAY, "upstream_verification_failed"),
    }
}

fn build_verified_response(
    verified: VerifiedResponse,
    permit: OwnedSemaphorePermit,
) -> Response<ProxyBody> {
    let Some(ref receipt) = verified.receipt else {
        return error_response(StatusCode::BAD_GATEWAY, "upstream_verification_failed");
    };
    let Ok(request_id_hdr) = HeaderValue::from_str(&verified.request_id) else {
        return error_response(StatusCode::BAD_GATEWAY, "upstream_verification_failed");
    };
    let Ok(receipt_json) = serde_json::to_vec(receipt) else {
        return error_response(StatusCode::BAD_GATEWAY, "upstream_verification_failed");
    };
    let encoded_receipt = URL_SAFE_NO_PAD.encode(receipt_json);
    if encoded_receipt.len() > ballast_crypto::receipt::MAX_RECEIPT_HEADER_BYTES {
        return error_response(StatusCode::BAD_GATEWAY, "upstream_verification_failed");
    }
    let Ok(receipt_hdr) = HeaderValue::from_str(&encoded_receipt) else {
        return error_response(StatusCode::BAD_GATEWAY, "upstream_verification_failed");
    };

    let content_type = if verified.stream {
        "text/event-stream; charset=utf-8"
    } else {
        "application/json"
    };
    let body = ZeroizingBody::new(verified.output.into_chunks(), permit);
    let mut response = Response::new(ProxyBody::Verified(body));
    *response.status_mut() = StatusCode::OK;
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(HeaderName::from_static(REQUEST_ID_HEADER), request_id_hdr);
    headers.insert(HeaderName::from_static(RECEIPT_HEADER), receipt_hdr);
    response
}

async fn read_local_body(
    max_req: Request<Incoming>,
    max: usize,
) -> Result<Zeroizing<Vec<u8>>, Response<ProxyBody>> {
    let req = max_req;
    let declared = req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<usize>().ok());
    if declared.is_some_and(|len| len > max) {
        return Err(error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
        ));
    }

    let initial_cap = declared.unwrap_or(0).min(max);
    let mut body = req.into_body();
    let read_fut = async {
        let mut buf = Zeroizing::new(Vec::with_capacity(initial_cap));
        while let Some(frame_res) = body.frame().await {
            let frame = frame_res
                .map_err(|_| error_response(StatusCode::BAD_REQUEST, "invalid_request"))?;
            if let Ok(data) = frame.into_data() {
                let next_len = buf.len().checked_add(data.len()).ok_or_else(|| {
                    error_response(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large")
                })?;
                if next_len > max {
                    return Err(error_response(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "payload_too_large",
                    ));
                }
                buf.extend_from_slice(&data);
            }
        }
        Ok(buf)
    };

    match timeout(BODY_READ_TIMEOUT, read_fut).await {
        Err(_) => Err(error_response(
            StatusCode::REQUEST_TIMEOUT,
            "request_timeout",
        )),
        Ok(outcome) => outcome,
    }
}

fn pre_parse_request(
    endpoint: CliEndpoint,
    body_bytes: &[u8],
) -> Result<(String, bool), Response<ProxyBody>> {
    let parsed = ZeroizingValue(
        parse_json_no_duplicate_keys::<Value>(body_bytes)
            .map_err(|_| error_response(StatusCode::BAD_REQUEST, "invalid_request"))?,
    );
    let Some(obj) = parsed.as_object() else {
        return Err(error_response(StatusCode::BAD_REQUEST, "invalid_request"));
    };
    let Some(model) = obj.get("model").and_then(Value::as_str) else {
        return Err(error_response(StatusCode::BAD_REQUEST, "invalid_request"));
    };
    if model.trim().is_empty() {
        return Err(error_response(StatusCode::BAD_REQUEST, "invalid_request"));
    }
    let stream = match obj.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => return Err(error_response(StatusCode::BAD_REQUEST, "invalid_request")),
    };
    if stream && matches!(endpoint, CliEndpoint::Embeddings | CliEndpoint::Rerank) {
        return Err(error_response(StatusCode::BAD_REQUEST, "invalid_request"));
    }
    Ok((model.to_owned(), stream))
}

fn error_response(status: StatusCode, error_type: &'static str) -> Response<ProxyBody> {
    json_response(status, &json!({ "error": { "type": error_type } }))
}

fn json_response(status: StatusCode, body: &Value) -> Response<ProxyBody> {
    json_response_with_permit(status, body, None)
}

fn json_response_with_permit(
    status: StatusCode,
    body: &Value,
    permit: Option<OwnedSemaphorePermit>,
) -> Response<ProxyBody> {
    let bytes = serde_json::to_vec(body).unwrap_or_default();
    let mut response = Response::new(ProxyBody::Static {
        body: Full::new(Bytes::from(bytes)),
        _permit: permit,
    });
    *response.status_mut() = status;
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

fn load_client_auth_token(path: &Path) -> Result<SecretBytes, ClientProxyError> {
    let mut raw = read_secure_file_zeroizing(
        path,
        MAX_AUTH_TOKEN_FILE_BYTES,
        "--client-auth-token-file must be a regular non-symlink file",
        "--client-auth-token-file must be owned by effective UID",
        "--client-auth-token-file must have mode 0o600",
        "--client-auth-token-file exceeds 512 byte cap",
    )?;
    if raw.ends_with(b"\n") {
        let _ = raw.pop();
    }
    if raw.ends_with(b"\r") {
        let _ = raw.pop();
    }
    if raw.len() < MIN_CLIENT_AUTH_TOKEN_BYTES || raw.len() > MAX_CLIENT_AUTH_TOKEN_BYTES {
        return Err(ClientProxyError::InvalidArgument(
            "--client-auth-token-file token must be 32 to 256 bytes",
        ));
    }
    if !raw.iter().all(|b| (0x21..=0x7E).contains(b)) {
        return Err(ClientProxyError::InvalidArgument(
            "--client-auth-token-file token must contain visible ASCII characters only",
        ));
    }
    let bytes = std::mem::take(&mut *raw);
    Ok(SecretBytes::new(bytes))
}

fn load_grant_file_secure(path: &Path) -> Result<LoadedGrant, ClientProxyError> {
    let max_bytes = usize::try_from(MAX_CLI_FILE_BYTES).unwrap_or(1024 * 1024);
    let raw_bytes = read_secure_file_zeroizing(
        path,
        max_bytes,
        "--grant-file must be a regular non-symlink file",
        "--grant-file must be owned by effective UID",
        "--grant-file must have mode 0o600",
        "--grant-file exceeds 1 MiB cap",
    )?;
    let raw_str = std::str::from_utf8(&raw_bytes).map_err(|_| {
        ClientProxyError::Request(RequestClientError::InvalidGrant(
            "grant file is not valid UTF-8",
        ))
    })?;
    let trimmed = Zeroizing::new(raw_str.trim().to_owned());
    Ok(parse_grant_token(trimmed)?)
}

#[cfg(unix)]
fn read_secure_file_zeroizing(
    path: &Path,
    max_bytes: usize,
    not_regular_msg: &'static str,
    wrong_owner_msg: &'static str,
    bad_mode_msg: &'static str,
    too_large_msg: &'static str,
) -> Result<Zeroizing<Vec<u8>>, ClientProxyError> {
    use rustix::fs::{fstat, open, FileType, Mode, OFlags};
    use rustix::process::geteuid;
    use std::io::Read as _;

    let fd = open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|err| std::io::Error::from_raw_os_error(err.raw_os_error()))?;
    let stat = fstat(&fd).map_err(|err| std::io::Error::from_raw_os_error(err.raw_os_error()))?;
    if !FileType::from_raw_mode(stat.st_mode).is_file() {
        return Err(ClientProxyError::InvalidArgument(not_regular_msg));
    }
    if stat.st_uid != geteuid().as_raw() {
        return Err(ClientProxyError::InvalidArgument(wrong_owner_msg));
    }
    if (stat.st_mode & 0o7777) != 0o600 {
        return Err(ClientProxyError::InvalidArgument(bad_mode_msg));
    }

    let mut file = std::fs::File::from(fd);
    let limit = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut buf = Zeroizing::new(Vec::new());
    file.by_ref().take(limit).read_to_end(&mut buf)?;
    if buf.len() > max_bytes {
        return Err(ClientProxyError::InvalidArgument(too_large_msg));
    }
    Ok(buf)
}

#[cfg(not(unix))]
fn read_secure_file_zeroizing(
    _path: &Path,
    _max_bytes: usize,
    _not_regular_msg: &'static str,
    _wrong_owner_msg: &'static str,
    _bad_mode_msg: &'static str,
    _too_large_msg: &'static str,
) -> Result<Zeroizing<Vec<u8>>, ClientProxyError> {
    Err(ClientProxyError::InvalidArgument(
        "secret token and grant files require a Unix platform with 0o600/UID enforcement",
    ))
}

fn progressive_allowed(endpoint: CliEndpoint, bytes: &[u8]) -> bool {
    matches!(
        endpoint,
        CliEndpoint::Chat
            | CliEndpoint::Completions
            | CliEndpoint::Responses
            | CliEndpoint::Messages
    ) && parse_json_no_duplicate_keys::<Value>(bytes).is_ok_and(|v| {
        let v = ZeroizingValue(v);
        v.get("stream").and_then(Value::as_bool) == Some(true)
            && v.get("tools").is_none()
            && v.get("tool_choice").is_none()
    })
}
fn progressive_response(
    session: Arc<VerifiedAttestationSession>,
    endpoint: CliEndpoint,
    grant: Arc<LoadedGrant>,
    model: String,
    body: Zeroizing<Vec<u8>>,
    limit: Duration,
    permit: OwnedSemaphorePermit,
) -> Response<ProxyBody> {
    let (tx, rx) = tokio::sync::mpsc::channel(8);
    tokio::spawn(async move {
        let result = timeout(
            limit,
            dispatch_verified_request(
                &session,
                endpoint,
                &grant,
                &model,
                &body,
                true,
                limit,
                true,
                Some(&tx),
            ),
        )
        .await;
        if let Ok(Ok(VerifiedResponse {
            receipt: Some(receipt),
            output,
            ..
        })) = result
        {
            if let Ok(bytes) = serde_json::to_vec(&receipt) {
                let digest = ballast_crypto::sha256_hex(&bytes);
                for frame in output.into_chunks() {
                    if tx.send(frame).await.is_err() {
                        return;
                    }
                }
                let _ = tx
                    .send(Zeroizing::new(
                        format!(
                            ": ballast-receipt-verified seq={} sha256={digest}\n\n",
                            receipt.seq
                        )
                        .into_bytes(),
                    ))
                    .await;
                return;
            }
        }
        tracing::warn!("progressive stream receipt verification failed");
        let error = if endpoint == CliEndpoint::Messages {
            "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"ballast_receipt_verification_failed\",\"message\":\"terminal receipt verification failed\"}}\n\n"
        } else {
            "data: {\"error\":{\"type\":\"ballast_receipt_verification_failed\",\"message\":\"terminal receipt verification failed\"}}\n\n"
        };
        let _ = tx.send(Zeroizing::new(error.as_bytes().to_vec())).await;
    });
    let mut response = Response::new(ProxyBody::Progressive {
        rx,
        _permit: permit,
    });
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        "x-ballast-stream-mode",
        HeaderValue::from_static("progressive"),
    );
    headers.insert(
        "x-ballast-receipt-verified",
        HeaderValue::from_static("deferred"),
    );
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use ballast_core::schema::{
        build_hpke_request_aad, build_hpke_request_aad_v2, build_hpke_response_aad,
        build_hpke_stream_aad_prefix, build_report_data_v2_transcript, AttestationBundlePayloadV1,
        AttestationBundleV1, HpkeRequestEnvelopeV1, HpkeResponseEnvelopeV1, HpkeStreamChunkV1,
        InferenceReceiptPayloadV1, InferenceReceiptV1, ReceiptOutcome, WeightVerificationMode,
        ATTESTATION_SCHEMA_VERSION, GRANT_SCHEMA_VERSION, HPKE_MEDIA_TYPE, HPKE_SCHEMA_VERSION,
        HPKE_STREAM_SCHEMA_VERSION, RECEIPT_SCHEMA_VERSION,
    };
    use ballast_crypto::hpke::{
        open_once, seal_once, setup_base_stream_sender, HpkeStreamDigest, RecipientKeypair,
        HPKE_INFO_V1,
    };
    use ballast_crypto::receipt::{
        sha512_chunks, sign_attestation, sign_grant_envelope, sign_receipt, verify_receipt,
        Ed25519Keypair,
    };
    use ballast_crypto::sha256_hex;
    use ballast_crypto::tls::build_tls_server_config;
    use base64::engine::general_purpose::STANDARD;
    use std::error::Error;
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;
    use tokio::sync::oneshot;
    use tokio_rustls::TlsAcceptor;

    const CA_PEM: &[u8] = include_bytes!("../../ballast-crypto/tests/fixtures/test-ca-cert.pem");
    const LEAF_PEM: &[u8] =
        include_bytes!("../../ballast-crypto/tests/fixtures/test-leaf-cert.pem");
    const LEAF_KEY_PEM: &[u8] =
        include_bytes!("../../ballast-crypto/tests/fixtures/test-leaf-key.pem");
    const TEST_AUTH_TOKEN: &str = "ballast_local_sdk_bearer_token_0123456789abcdef";

    fn write_0600(path: &Path, contents: &[u8]) -> Result<(), Box<dyn Error>> {
        std::fs::write(path, contents)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(())
    }

    fn make_grant(
        issuer: &Ed25519Keypair,
        audience: &str,
        allowed_models: &[&str],
        min_tier: &str,
        now: u64,
    ) -> Result<String, Box<dyn Error>> {
        let raw = serde_json::to_vec(&json!({
            "schema_version": GRANT_SCHEMA_VERSION,
            "grant_id": "grt_cp_1",
            "tenant_id": "tenant-cp",
            "issuer_id": "issuer-cp",
            "audience": audience,
            "allowed_models": allowed_models,
            "min_assurance_tier": min_tier,
            "max_prompt_tokens": 4096,
            "max_completion_tokens": 512,
            "max_total_tokens_budget": 10_000,
            "not_before_unix": now.saturating_sub(60),
            "expires_at_unix": now.saturating_add(3600),
        }))?;
        Ok(sign_grant_envelope(issuer, &raw)?)
    }

    #[derive(Clone, Copy)]
    enum UpstreamBehavior {
        Normal,
        ConfidentialCpu,
        TamperedReceipt,
        TruncatedStream,
        PostSendStatus(StatusCode),
    }

    struct UpstreamShared {
        signer: tokio::sync::RwLock<Arc<Ed25519Keypair>>,
        hpke: Arc<RecipientKeypair>,
        spki: String,
        behavior: tokio::sync::RwLock<UpstreamBehavior>,
        attest_count: AtomicUsize,
        post_count: AtomicUsize,
    }

    struct MockUpstream {
        base_url: String,
        shared: Arc<UpstreamShared>,
        issuer: Ed25519Keypair,
        handle: tokio::task::JoinHandle<()>,
    }

    impl MockUpstream {
        fn initial_audience(&self) -> String {
            self.shared
                .signer
                .try_read()
                .map(|s| s.verifying_key_sha256_hex())
                .unwrap_or_default()
        }

        async fn rotate_signer(&self) -> Result<String, Box<dyn Error>> {
            let new_kp = Arc::new(Ed25519Keypair::generate()?);
            let aud = new_kp.verifying_key_sha256_hex();
            *self.shared.signer.write().await = new_kp;
            Ok(aud)
        }

        async fn set_behavior(&self, behavior: UpstreamBehavior) {
            *self.shared.behavior.write().await = behavior;
        }
    }

    impl Drop for MockUpstream {
        fn drop(&mut self) {
            self.handle.abort();
        }
    }

    async fn spawn_mock_upstream(
        behavior: UpstreamBehavior,
    ) -> Result<MockUpstream, Box<dyn Error>> {
        let tls = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let spki = tls.spki_sha256().to_owned();
        let signer = Arc::new(Ed25519Keypair::generate()?);
        let issuer = Ed25519Keypair::generate()?;
        let hpke = Arc::new(RecipientKeypair::generate()?);
        let shared = Arc::new(UpstreamShared {
            signer: tokio::sync::RwLock::new(signer),
            hpke,
            spki,
            behavior: tokio::sync::RwLock::new(behavior),
            attest_count: AtomicUsize::new(0),
            post_count: AtomicUsize::new(0),
        });

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let acceptor = TlsAcceptor::from(Arc::clone(tls.config()));
        let shared_loop = Arc::clone(&shared);
        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let acceptor = acceptor.clone();
                let shared = Arc::clone(&shared_loop);
                tokio::spawn(async move {
                    let Ok(tls_stream) = acceptor.accept(stream).await else {
                        return;
                    };
                    let io = TokioIo::new(tls_stream);
                    let svc = service_fn(move |req: Request<Incoming>| {
                        let shared = Arc::clone(&shared);
                        async move { handle_mock_upstream(req, &shared).await }
                    });
                    let _ = http1::Builder::new().serve_connection(io, svc).await;
                });
            }
        });

        Ok(MockUpstream {
            base_url: format!("https://localhost:{}", addr.port()),
            shared,
            issuer,
            handle,
        })
    }

    fn build_upstream_bundle(
        behavior: UpstreamBehavior,
        signer: &Ed25519Keypair,
        hpke: &RecipientKeypair,
        spki: &str,
        nonce: &str,
        now: u64,
    ) -> AttestationBundleV1 {
        let tier = if matches!(behavior, UpstreamBehavior::ConfidentialCpu) {
            AssuranceTier::ConfidentialCpu
        } else {
            AssuranceTier::SovereignLocal
        };
        let manifest = "b".repeat(64);
        let tee_quote_base64 = if tier == AssuranceTier::ConfidentialCpu {
            let decoded_nonce = hex::decode(nonce).unwrap_or_default();
            let hpke_pub = hpke.public_key().public_key_bytes();
            let transcript = build_report_data_v2_transcript(
                &decoded_nonce,
                spki,
                &manifest,
                &signer.verifying_key_bytes(),
                Some(&hpke_pub),
            )
            .unwrap_or_default();
            let report_data = sha512_chunks(&[&transcript]);
            let mut quote = vec![0xAAu8; 1184];
            if let Some(slot) = quote.get_mut(0x50..0x90) {
                slot.copy_from_slice(&report_data);
            }
            Some(STANDARD.encode(quote))
        } else {
            None
        };
        let payload = AttestationBundlePayloadV1 {
            schema_version: ATTESTATION_SCHEMA_VERSION.to_owned(),
            assurance_tier: tier,
            hardware_tee: if tier == AssuranceTier::ConfidentialCpu {
                "sev-snp".to_owned()
            } else {
                "none".to_owned()
            },
            fips_mode: false,
            weight_verification: WeightVerificationMode::MeasuredLocalDir,
            model_id: "meta-llama-3-8b".to_owned(),
            image_digest: None,
            model_manifest_sha256: manifest,
            tls_spki_sha256: spki.to_owned(),
            mldsa87_verifying_key_base64: None,
            mlkem1024_public_key_base64: None,
            pq_hpke_public_key_base64: None,
            hpke_public_key_base64: Some(hpke.public_key().public_key_base64()),
            receipt_verifying_key_base64: signer.verifying_key_base64(),
            nonce: nonce.to_owned(),
            issued_at_unix: now,
            tee_quote_base64,
            gpu_attestation: None,
            additional_gpu_attestations: None,
            lora_adapters: Vec::new(),
        };
        let sig = sign_attestation(signer, &payload).unwrap_or_default();
        payload.into_signed(sig)
    }

    async fn handle_mock_upstream(
        req: Request<Incoming>,
        shared: &UpstreamShared,
    ) -> Result<Response<Full<Bytes>>, hyper::http::Error> {
        let path = req.uri().path().to_owned();
        let query = req.uri().query().unwrap_or("").to_owned();
        let behavior = *shared.behavior.read().await;
        let signer = Arc::clone(&*shared.signer.read().await);
        let now = wall_clock_unix().unwrap_or(1_765_200_000);
        let nonce = query
            .strip_prefix("nonce=")
            .unwrap_or("00112233445566778899aabbccddeeff");
        let bundle =
            build_upstream_bundle(behavior, &signer, &shared.hpke, &shared.spki, nonce, now);

        if path == "/.well-known/attestation" {
            shared.attest_count.fetch_add(1, Ordering::SeqCst);
            let json = serde_json::to_vec(&bundle).unwrap_or_default();
            return Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Full::new(Bytes::from(json)));
        }

        shared.post_count.fetch_add(1, Ordering::SeqCst);
        let grant_raw = req
            .headers()
            .get(GRANT_HEADER)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned();
        let Ok(grant) = parse_grant_token(Zeroizing::new(grant_raw)) else {
            return Response::builder()
                .status(StatusCode::UNAUTHORIZED)
                .body(Full::new(Bytes::from_static(b"SECRET_PROMPT_LEAK")));
        };
        let Ok(body) = req.into_body().collect().await else {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::new()));
        };
        if let UpstreamBehavior::PostSendStatus(status) = behavior {
            return Response::builder()
                .status(status)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Full::new(Bytes::from_static(
                    br#"{"error":{"message":"SECRET_PROMPT_LEAK"}}"#,
                )));
        }
        respond_hpke_upstream(
            behavior,
            &path,
            &body.to_bytes(),
            &signer,
            &shared.hpke,
            &grant.grant_id,
            &bundle,
            now,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn respond_hpke_upstream(
        behavior: UpstreamBehavior,
        path: &str,
        body: &[u8],
        signer: &Ed25519Keypair,
        server_hpke: &RecipientKeypair,
        grant_id: &str,
        bundle: &AttestationBundleV1,
        now: u64,
    ) -> Result<Response<Full<Bytes>>, hyper::http::Error> {
        let Ok(env): Result<HpkeRequestEnvelopeV1, _> = parse_json_no_duplicate_keys(body) else {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::new()));
        };
        let Ok(req_enc) = STANDARD
            .decode(&env.enc_base64)
            .ok()
            .and_then(|v| <[u8; 32]>::try_from(v).ok())
            .ok_or(())
        else {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::new()));
        };
        let Ok(resp_pk) = STANDARD
            .decode(&env.response_enc_pubkey_base64)
            .ok()
            .and_then(|v| <[u8; 32]>::try_from(v).ok())
            .ok_or(())
        else {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::new()));
        };
        let Ok(ct) = STANDARD.decode(&env.ciphertext_base64) else {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::new()));
        };
        let aad = if path == "/v1/chat/completions" {
            build_hpke_request_aad(
                &env.request_id,
                grant_id,
                bundle.assurance_tier,
                env.expires_at_unix,
                &resp_pk,
            )
        } else {
            build_hpke_request_aad_v2(
                path,
                &env.request_id,
                grant_id,
                bundle.assurance_tier,
                env.expires_at_unix,
                &resp_pk,
            )
        };
        let Ok(aad) = aad else {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::new()));
        };
        let Ok(pt) = open_once(server_hpke.secret(), &req_enc, HPKE_INFO_V1, &aad, &ct) else {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::new()));
        };
        let Ok(val): Result<Value, _> = parse_json_no_duplicate_keys(&pt) else {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::new()));
        };
        let stream = val.get("stream").and_then(Value::as_bool).unwrap_or(false);

        if stream {
            respond_hpke_stream(
                behavior,
                path,
                signer,
                &env.request_id,
                grant_id,
                bundle,
                &req_enc,
                &resp_pk,
                now,
            )
        } else {
            respond_hpke_single_shot(
                behavior,
                path,
                signer,
                &env.request_id,
                grant_id,
                bundle,
                &req_enc,
                &resp_pk,
                now,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn respond_hpke_stream(
        behavior: UpstreamBehavior,
        path: &str,
        signer: &Ed25519Keypair,
        request_id: &str,
        grant_id: &str,
        bundle: &AttestationBundleV1,
        req_enc: &[u8; 32],
        resp_pk: &[u8; 32],
        now: u64,
    ) -> Result<Response<Full<Bytes>>, hyper::http::Error> {
        let Ok((resp_enc, mut sender)) = setup_base_stream_sender(resp_pk) else {
            return Response::builder()
                .status(StatusCode::INTERNAL_SERVER_ERROR)
                .body(Full::new(Bytes::new()));
        };
        let Ok(aad_prefix) =
            build_hpke_stream_aad_prefix(request_id, grant_id, bundle.assurance_tier, req_enc)
        else {
            return Response::builder()
                .status(StatusCode::INTERNAL_SERVER_ERROR)
                .body(Full::new(Bytes::new()));
        };
        let mut digest = HpkeStreamDigest::new(&resp_enc);
        let mut sse = Vec::new();
        let chunks: &[&[u8]] = if path == "/v1/responses" {
            &[
                b": padding\nevent: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"hi\"}\n\n",
                b"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"meta-llama-3-8b\",\"output\":[]}}\n\n",
            ]
        } else {
            &[b": padding\ndata: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"]
        };
        for chunk_pt in chunks {
            if let Ok((seq, ct)) = sender.seal_chunk(&aad_prefix, chunk_pt, false) {
                let _ = digest.update(seq, false, &ct);
                let chunk = HpkeStreamChunkV1 {
                    schema_version: HPKE_STREAM_SCHEMA_VERSION.to_owned(),
                    seq,
                    fin: false,
                    ciphertext_base64: STANDARD.encode(ct),
                };
                sse.extend_from_slice(b"event: hpke_chunk\ndata: ");
                sse.extend_from_slice(&serde_json::to_vec(&chunk).unwrap_or_default());
                sse.extend_from_slice(b"\n\n");
            }
        }
        if !matches!(behavior, UpstreamBehavior::TruncatedStream) {
            if let Ok((seq1, ct1)) = sender.seal_chunk(&aad_prefix, b"data: [DONE]\n\n", true) {
                let _ = digest.update(seq1, true, &ct1);
                let c1 = HpkeStreamChunkV1 {
                    schema_version: HPKE_STREAM_SCHEMA_VERSION.to_owned(),
                    seq: seq1,
                    fin: true,
                    ciphertext_base64: STANDARD.encode(ct1),
                };
                sse.extend_from_slice(b"event: hpke_chunk\ndata: ");
                sse.extend_from_slice(&serde_json::to_vec(&c1).unwrap_or_default());
                sse.extend_from_slice(b"\n\n");
            }
            let digest_hex = digest.finalize_hex().unwrap_or_default();
            let mut receipt =
                make_upstream_receipt(signer, request_id, grant_id, bundle, Some(digest_hex), now);
            if matches!(behavior, UpstreamBehavior::TamperedReceipt) {
                receipt.signature_base64 = STANDARD.encode([0x11u8; 64]);
            }
            sse.extend_from_slice(b"event: oags_receipt\ndata: ");
            sse.extend_from_slice(&serde_json::to_vec(&receipt).unwrap_or_default());
            sse.extend_from_slice(b"\n\n");
        }
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header("x-ballast-hpke-stream", "1")
            .header("x-ballast-hpke-response-enc", STANDARD.encode(resp_enc))
            .body(Full::new(Bytes::from(sse)))
    }

    #[allow(clippy::too_many_arguments)]
    fn respond_hpke_single_shot(
        behavior: UpstreamBehavior,
        path: &str,
        signer: &Ed25519Keypair,
        request_id: &str,
        grant_id: &str,
        bundle: &AttestationBundleV1,
        req_enc: &[u8; 32],
        resp_pk: &[u8; 32],
        now: u64,
    ) -> Result<Response<Full<Bytes>>, hyper::http::Error> {
        let resp_json = format!(
            "{{\"id\":\"resp-1\",\"path\":\"{path}\",\"model\":\"{}\"}}",
            bundle.model_id
        );
        let Ok(resp_aad) =
            build_hpke_response_aad(request_id, grant_id, bundle.assurance_tier, req_enc)
        else {
            return Response::builder()
                .status(StatusCode::INTERNAL_SERVER_ERROR)
                .body(Full::new(Bytes::new()));
        };
        let Ok((resp_enc, resp_ct)) =
            seal_once(resp_pk, HPKE_INFO_V1, &resp_aad, resp_json.as_bytes())
        else {
            return Response::builder()
                .status(StatusCode::INTERNAL_SERVER_ERROR)
                .body(Full::new(Bytes::new()));
        };
        let mut d_in = Vec::new();
        d_in.extend_from_slice(&resp_enc);
        d_in.extend_from_slice(&resp_ct);
        let mut receipt = make_upstream_receipt(
            signer,
            request_id,
            grant_id,
            bundle,
            Some(sha256_hex(&d_in)),
            now,
        );
        if matches!(behavior, UpstreamBehavior::TamperedReceipt) {
            receipt.signature_base64 = STANDARD.encode([0x22u8; 64]);
        }
        let receipt_encoded =
            URL_SAFE_NO_PAD.encode(serde_json::to_vec(&receipt).unwrap_or_default());
        let out_env = HpkeResponseEnvelopeV1 {
            schema_version: HPKE_SCHEMA_VERSION.to_owned(),
            request_id: request_id.to_owned(),
            enc_base64: STANDARD.encode(resp_enc),
            ciphertext_base64: STANDARD.encode(resp_ct),
        };
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, HPKE_MEDIA_TYPE)
            .header(RECEIPT_HEADER, receipt_encoded)
            .body(Full::new(Bytes::from(
                serde_json::to_vec(&out_env).unwrap_or_default(),
            )))
    }

    fn make_upstream_receipt(
        signer: &Ed25519Keypair,
        request_id: &str,
        grant_id: &str,
        bundle: &AttestationBundleV1,
        response_envelope_sha256: Option<String>,
        now: u64,
    ) -> InferenceReceiptV1 {
        let payload = InferenceReceiptPayloadV1 {
            schema_version: RECEIPT_SCHEMA_VERSION.to_owned(),
            seq: 1,
            prev_receipt_sha256: None,
            receipt_id: "rcp_cp_1".to_owned(),
            request_id: request_id.to_owned(),
            grant_id: grant_id.to_owned(),
            tenant_id_hmac: "a".repeat(64),
            model_id: bundle.model_id.clone(),
            weight_verification: bundle.weight_verification,
            model_manifest_sha256: bundle.model_manifest_sha256.clone(),
            assurance_tier: bundle.assurance_tier,
            fips_mode: bundle.fips_mode,
            reserved_tokens: 512,
            prompt_tokens: Some(10),
            completion_tokens: Some(4),
            outcome: ReceiptOutcome::Succeeded,
            response_envelope_sha256,
            issued_at_unix: now,
            adapter_manifest_sha256: None,
        };
        let sig = sign_receipt(signer, &payload).unwrap_or_default();
        payload.into_signed(sig)
    }

    struct RunningClientProxy {
        addr: SocketAddr,
        state: Arc<ClientProxyState>,
        shutdown_tx: Option<oneshot::Sender<()>>,
        handle: tokio::task::JoinHandle<()>,
    }

    impl Drop for RunningClientProxy {
        fn drop(&mut self) {
            if let Some(tx) = self.shutdown_tx.take() {
                let _ = tx.send(());
            }
            self.handle.abort();
        }
    }

    async fn start_test_proxy(
        cfg: ClientProxyConfig,
    ) -> Result<RunningClientProxy, Box<dyn Error>> {
        let listen = cfg.listen;
        let state = ClientProxyState::prepare(cfg).await?;
        let listener = TcpListener::bind(listen).await?;
        let addr = listener.local_addr()?;
        let (tx, rx) = oneshot::channel::<()>();
        let state_run = Arc::clone(&state);
        let handle = tokio::spawn(async move {
            let _ = serve_client_proxy(listener, state_run, async move {
                let _ = rx.await;
            })
            .await;
        });
        Ok(RunningClientProxy {
            addr,
            state,
            shutdown_tx: Some(tx),
            handle,
        })
    }

    fn base_proxy_cfg(
        upstream_url: &str,
        _ca_path: &Path,
        token_path: &Path,
        grant_file: Option<&Path>,
        grant_env: Option<String>,
    ) -> ClientProxyConfig {
        ClientProxyConfig {
            policy: ballast_crypto::receipt::VerificationPolicy::default(),
            progressive: false,
            max_bytes: MAX_CLIENT_REQUEST_BYTES,
            listen: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            upstream_url: upstream_url.to_owned(),
            client_auth_token_file: token_path.to_path_buf(),
            grant_file: grant_file.map(Path::to_path_buf),
            grant_env_override: grant_env.map(Zeroizing::new),
            plaintext: false,
            timeout_secs: 10,
            attest_refresh_secs: 300,
            max_concurrency: 8,
            nonce: None,
            pin_spki: None,
            require_hpke_flag: false,
            attest_options: AttestVerifyOptions::default(),
            collateral: AttestCollateralBytes {
                ca_cert_pem: CA_PEM.to_vec(),
                pki_cert_pems: Vec::new(),
                intel_tcb_info_json: None,
                intel_qe_identity_json: None,
            },
        }
    }

    async fn send_local_http(
        addr: SocketAddr,
        method: Method,
        path: &str,
        headers: Vec<(&str, String)>,
        body: Vec<u8>,
    ) -> Result<(StatusCode, hyper::HeaderMap, Vec<u8>), Box<dyn Error>> {
        let stream = TcpStream::connect(addr).await?;
        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await?;
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });
        let mut builder = Request::builder().method(method).uri(path);
        for (name, val) in headers {
            builder = builder.header(name, val);
        }
        let req = builder.body(Full::new(Bytes::from(body)))?;
        let resp = sender.send_request(req).await?;
        let status = resp.status();
        let resp_headers = resp.headers().clone();
        let resp_body = resp.into_body().collect().await?.to_bytes().to_vec();
        conn_task.abort();
        Ok((status, resp_headers, resp_body))
    }

    async fn send_raw_http(addr: SocketAddr, raw: &[u8]) -> Result<String, Box<dyn Error>> {
        let mut stream = TcpStream::connect(addr).await?;
        stream.write_all(raw).await?;
        // Wait for the HTTP close response. A TCP half-close can cancel the service first.
        let mut out = Vec::new();
        stream.read_to_end(&mut out).await?;
        Ok(String::from_utf8_lossy(&out).into_owned())
    }

    #[tokio::test]
    async fn client_proxy_enforces_loopback_listen_and_strict_upstream_url(
    ) -> Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let token_path = tmp.path().join("token.txt");
        write_0600(&ca_path, CA_PEM)?;
        write_0600(&token_path, TEST_AUTH_TOKEN.as_bytes())?;
        let issuer = Ed25519Keypair::generate()?;
        let grant = make_grant(
            &issuer,
            &"a".repeat(64),
            &["meta-llama-3-8b"],
            "sovereign-local",
            wall_clock_unix()?,
        )?;

        for bad_ip in [
            SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8080),
            SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)), 8080),
            SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 8080),
        ] {
            let mut cfg = base_proxy_cfg(
                "https://localhost:8443",
                &ca_path,
                &token_path,
                None,
                Some(grant.clone()),
            );
            cfg.listen = bad_ip;
            assert!(matches!(
                ClientProxyState::prepare(cfg).await,
                Err(ClientProxyError::NonLoopbackListen)
            ));
        }

        for bad_url in [
            "http://localhost:8443",
            "https://user@localhost:8443",
            "https://localhost:8443?x=1",
            "https://localhost:8443#frag",
            "https://localhost:8443/v1",
            "https://localhost:8443/.well-known/attestation",
        ] {
            let cfg = base_proxy_cfg(bad_url, &ca_path, &token_path, None, Some(grant.clone()));
            assert!(ClientProxyState::prepare(cfg).await.is_err());
        }
        Ok(())
    }

    #[tokio::test]
    async fn client_proxy_enforces_auth_token_and_grant_file_security() -> Result<(), Box<dyn Error>>
    {
        let upstream = spawn_mock_upstream(UpstreamBehavior::Normal).await?;
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        write_0600(&ca_path, CA_PEM)?;
        let now = wall_clock_unix()?;
        let grant = make_grant(
            &upstream.issuer,
            &upstream.initial_audience(),
            &["meta-llama-3-8b"],
            "sovereign-local",
            now,
        )?;

        let short_tok = tmp.path().join("short.tok");
        write_0600(&short_tok, b"too-short")?;
        assert!(matches!(
            ClientProxyState::prepare(base_proxy_cfg(
                &upstream.base_url,
                &ca_path,
                &short_tok,
                None,
                Some(grant.clone())
            ))
            .await,
            Err(ClientProxyError::InvalidArgument(_))
        ));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for bad_mode in [0o644_u32, 0o700_u32] {
                let loose_tok = tmp.path().join(format!("tok_{bad_mode:o}.tok"));
                std::fs::write(&loose_tok, TEST_AUTH_TOKEN)?;
                std::fs::set_permissions(&loose_tok, std::fs::Permissions::from_mode(bad_mode))?;
                assert!(matches!(
                    ClientProxyState::prepare(base_proxy_cfg(
                        &upstream.base_url,
                        &ca_path,
                        &loose_tok,
                        None,
                        Some(grant.clone())
                    ))
                    .await,
                    Err(ClientProxyError::InvalidArgument(_))
                ));
            }

            let good_tok = tmp.path().join("good.tok");
            write_0600(&good_tok, TEST_AUTH_TOKEN.as_bytes())?;
            let link_tok = tmp.path().join("link.tok");
            std::os::unix::fs::symlink(&good_tok, &link_tok)?;
            assert!(ClientProxyState::prepare(base_proxy_cfg(
                &upstream.base_url,
                &ca_path,
                &link_tok,
                None,
                Some(grant.clone())
            ))
            .await
            .is_err());

            for bad_mode in [0o644_u32, 0o700_u32] {
                let loose_grant = tmp.path().join(format!("grant_{bad_mode:o}.grant"));
                std::fs::write(&loose_grant, &grant)?;
                std::fs::set_permissions(&loose_grant, std::fs::Permissions::from_mode(bad_mode))?;
                assert!(matches!(
                    ClientProxyState::prepare(base_proxy_cfg(
                        &upstream.base_url,
                        &ca_path,
                        &good_tok,
                        Some(&loose_grant),
                        None
                    ))
                    .await,
                    Err(ClientProxyError::InvalidArgument(_))
                ));
            }
        }

        // Neither --grant-file nor BALLAST_OAGS_GRANT fails closed when env is absent.
        let tok_path = tmp.path().join("tok.txt");
        write_0600(&tok_path, TEST_AUTH_TOKEN.as_bytes())?;
        if std::env::var_os(GRANT_ENV_VAR).is_none() {
            assert!(matches!(
                ClientProxyState::prepare(base_proxy_cfg(
                    &upstream.base_url,
                    &ca_path,
                    &tok_path,
                    None,
                    None
                ))
                .await,
                Err(ClientProxyError::Request(RequestClientError::MissingGrant))
            ));
        }
        Ok(())
    }

    async fn setup_normal_proxy(
    ) -> Result<(MockUpstream, tempfile::TempDir, RunningClientProxy), Box<dyn Error>> {
        let upstream = spawn_mock_upstream(UpstreamBehavior::Normal).await?;
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let tok_path = tmp.path().join("tok.txt");
        write_0600(&ca_path, CA_PEM)?;
        write_0600(&tok_path, TEST_AUTH_TOKEN.as_bytes())?;
        let grant = make_grant(
            &upstream.issuer,
            &upstream.initial_audience(),
            &["meta-llama-3-8b"],
            "sovereign-local",
            wall_clock_unix()?,
        )?;
        let proxy = start_test_proxy(base_proxy_cfg(
            &upstream.base_url,
            &ca_path,
            &tok_path,
            None,
            Some(grant),
        ))
        .await?;
        Ok((upstream, tmp, proxy))
    }

    #[tokio::test]
    async fn client_proxy_enforces_local_http_boundary_and_auth_checks(
    ) -> Result<(), Box<dyn Error>> {
        let (upstream, _tmp, proxy) = setup_normal_proxy().await?;
        let host = format!("127.0.0.1:{}", proxy.addr.port());
        let auth = format!("Bearer {TEST_AUTH_TOKEN}");
        let chat_body =
            br#"{"model":"meta-llama-3-8b","messages":[{"role":"user","content":"hi"}]}"#.to_vec();

        // /healthz works unauthenticated and exposes no model/key metadata.
        let (st, _, h_body) = send_local_http(
            proxy.addr,
            Method::GET,
            "/healthz",
            vec![("host", host.clone())],
            Vec::new(),
        )
        .await?;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(
            serde_json::from_slice::<Value>(&h_body)?,
            json!({ "status": "ok" })
        );

        // Origin header -> 403; wrong Host -> 400; caller X-OAGS-Grant -> 400.
        for (method, path, hdrs, expected) in [
            (
                Method::GET,
                "/healthz",
                vec![
                    ("host", host.clone()),
                    ("origin", "https://evil.example".into()),
                ],
                StatusCode::FORBIDDEN,
            ),
            (
                Method::POST,
                "/v1/chat/completions",
                vec![
                    ("host", "evil.example:8080".into()),
                    ("authorization", auth.clone()),
                ],
                StatusCode::BAD_REQUEST,
            ),
            (
                Method::POST,
                "/v1/chat/completions",
                vec![
                    ("host", format!("[::1]:{}", proxy.addr.port())),
                    ("authorization", auth.clone()),
                ],
                StatusCode::BAD_REQUEST,
            ),
            (
                Method::POST,
                "/v1/chat/completions",
                vec![
                    ("host", host.clone()),
                    ("authorization", auth.clone()),
                    ("x-oags-grant", "forged.grant".into()),
                ],
                StatusCode::BAD_REQUEST,
            ),
        ] {
            let (code, _, _) =
                send_local_http(proxy.addr, method, path, hdrs, chat_body.clone()).await?;
            assert_eq!(code, expected);
        }

        // Missing Authorization -> 401 on models, inference, and unknown paths.
        for (method, path) in [
            (Method::GET, "/v1/models"),
            (Method::POST, "/v1/chat/completions"),
            (Method::GET, "/unknown"),
        ] {
            let (code, _, _) = send_local_http(
                proxy.addr,
                method,
                path,
                vec![("host", host.clone())],
                Vec::new(),
            )
            .await?;
            assert_eq!(code, StatusCode::UNAUTHORIZED);
        }

        // Unknown route / wrong method -> 404.
        let (st, _, not_found_body) = send_local_http(
            proxy.addr,
            Method::GET,
            "/v1/chat/completions",
            vec![("host", host), ("authorization", auth)],
            Vec::new(),
        )
        .await?;
        assert_eq!(st, StatusCode::NOT_FOUND);
        assert_eq!(
            serde_json::from_slice::<Value>(&not_found_body)?,
            json!({ "error": { "type": "not_found" } })
        );
        assert_eq!(upstream.shared.post_count.load(Ordering::SeqCst), 0);
        Ok(())
    }

    #[tokio::test]
    async fn client_proxy_rejects_raw_connect_absolute_uri_and_disallowed_streams(
    ) -> Result<(), Box<dyn Error>> {
        let upstream = spawn_mock_upstream(UpstreamBehavior::Normal).await?;
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let tok_path = tmp.path().join("tok.txt");
        write_0600(&ca_path, CA_PEM)?;
        write_0600(&tok_path, TEST_AUTH_TOKEN.as_bytes())?;
        let grant = make_grant(
            &upstream.issuer,
            &upstream.initial_audience(),
            &["meta-llama-3-8b"],
            "sovereign-local",
            wall_clock_unix()?,
        )?;
        let proxy = start_test_proxy(base_proxy_cfg(
            &upstream.base_url,
            &ca_path,
            &tok_path,
            None,
            Some(grant),
        ))
        .await?;
        let host = format!("127.0.0.1:{}", proxy.addr.port());
        let auth = format!("Bearer {TEST_AUTH_TOKEN}");

        // stream: true on embeddings -> 400 before touching upstream.
        let stream_body = br#"{"model":"meta-llama-3-8b","stream":true}"#.to_vec();
        let (st, _, _) = send_local_http(
            proxy.addr,
            Method::POST,
            "/v1/embeddings",
            vec![("host", host.clone()), ("authorization", auth.clone())],
            stream_body,
        )
        .await?;
        assert_eq!(st, StatusCode::BAD_REQUEST);

        // Raw CONNECT & absolute-form URI -> 400.
        let connect_resp = send_raw_http(
            proxy.addr,
            format!("CONNECT 127.0.0.1:443 HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n")
                .as_bytes(),
        )
        .await?;
        assert!(connect_resp.starts_with("HTTP/1.1 400"));

        let abs_resp = send_raw_http(
            proxy.addr,
            format!(
                "GET http://{host}/v1/models HTTP/1.1\r\nHost: {host}\r\nAuthorization: {auth}\r\nConnection: close\r\n\r\n"
            )
            .as_bytes(),
        )
        .await?;
        assert!(abs_resp.starts_with("HTTP/1.1 400"));
        assert_eq!(upstream.shared.post_count.load(Ordering::SeqCst), 0);
        Ok(())
    }

    #[tokio::test]
    async fn client_proxy_models_filters_and_grant_file_rotates_per_request(
    ) -> Result<(), Box<dyn Error>> {
        let upstream = spawn_mock_upstream(UpstreamBehavior::Normal).await?;
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let tok_path = tmp.path().join("tok.txt");
        let grant_path = tmp.path().join("grant.tok");
        write_0600(&ca_path, CA_PEM)?;
        write_0600(&tok_path, TEST_AUTH_TOKEN.as_bytes())?;

        let now = wall_clock_unix()?;
        let aud = upstream.initial_audience();
        let grant1 = make_grant(
            &upstream.issuer,
            &aud,
            &["meta-llama-3-8b"],
            "sovereign-local",
            now,
        )?;
        write_0600(&grant_path, grant1.as_bytes())?;

        let proxy = start_test_proxy(base_proxy_cfg(
            &upstream.base_url,
            &ca_path,
            &tok_path,
            Some(&grant_path),
            None,
        ))
        .await?;
        let host = format!("localhost:{}", proxy.addr.port());
        let auth = format!("Bearer {TEST_AUTH_TOKEN}");

        let (st1, _, body1) = send_local_http(
            proxy.addr,
            Method::GET,
            "/v1/models",
            vec![("host", host.clone()), ("authorization", auth.clone())],
            Vec::new(),
        )
        .await?;
        assert_eq!(st1, StatusCode::OK);
        assert_eq!(
            serde_json::from_slice::<Value>(&body1)?,
            json!({ "object": "list", "data": [{ "id": "meta-llama-3-8b", "object": "model" }] })
        );

        // Rotate grant file to exclude meta-llama-3-8b; proxy re-reads it per request.
        let grant2 = make_grant(
            &upstream.issuer,
            &aud,
            &["other-model"],
            "sovereign-local",
            now,
        )?;
        write_0600(&grant_path, grant2.as_bytes())?;

        let (st2, _, body2) = send_local_http(
            proxy.addr,
            Method::GET,
            "/v1/models",
            vec![("host", host), ("authorization", auth)],
            Vec::new(),
        )
        .await?;
        assert_eq!(st2, StatusCode::OK);
        assert_eq!(
            serde_json::from_slice::<Value>(&body2)?,
            json!({ "object": "list", "data": [] })
        );
        Ok(())
    }

    #[tokio::test]
    async fn client_proxy_hpke_single_shot_roundtrip_across_all_routes(
    ) -> Result<(), Box<dyn Error>> {
        let upstream = spawn_mock_upstream(UpstreamBehavior::Normal).await?;
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let tok_path = tmp.path().join("tok.txt");
        write_0600(&ca_path, CA_PEM)?;
        write_0600(&tok_path, TEST_AUTH_TOKEN.as_bytes())?;
        let grant = make_grant(
            &upstream.issuer,
            &upstream.initial_audience(),
            &["meta-llama-3-8b"],
            "sovereign-local",
            wall_clock_unix()?,
        )?;
        let proxy = start_test_proxy(base_proxy_cfg(
            &upstream.base_url,
            &ca_path,
            &tok_path,
            None,
            Some(grant),
        ))
        .await?;
        let host = format!("127.0.0.1:{}", proxy.addr.port());
        let auth = format!("Bearer {TEST_AUTH_TOKEN}");
        let server_vk = {
            let signer = upstream.shared.signer.read().await;
            signer.verifying_key_bytes()
        };

        for path in [
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/embeddings",
            "/v1/responses",
        ] {
            let req_body =
                br#"{"model":"meta-llama-3-8b","messages":[{"role":"user","content":"hi"}]}"#
                    .to_vec();
            let (st, hdrs, body) = send_local_http(
                proxy.addr,
                Method::POST,
                path,
                vec![("host", host.clone()), ("authorization", auth.clone())],
                req_body,
            )
            .await?;
            assert_eq!(st, StatusCode::OK);
            assert_eq!(
                hdrs.get(header::CACHE_CONTROL)
                    .and_then(|v| v.to_str().ok()),
                Some("no-store")
            );
            let receipt_b64 = hdrs
                .get(RECEIPT_HEADER)
                .and_then(|v| v.to_str().ok())
                .ok_or("missing X-OAGS-Receipt")?;
            let receipt_json = URL_SAFE_NO_PAD.decode(receipt_b64)?;
            let receipt: InferenceReceiptV1 = parse_json_no_duplicate_keys(&receipt_json)?;
            verify_receipt(&server_vk, &receipt)?;
            assert_eq!(
                hdrs.get(REQUEST_ID_HEADER).and_then(|v| v.to_str().ok()),
                Some(receipt.request_id.as_str())
            );
            let json_body: Value = serde_json::from_slice(&body)?;
            assert_eq!(json_body.get("path").and_then(Value::as_str), Some(path));
        }
        Ok(())
    }

    #[test]
    fn tools_and_non_streaming_requests_never_progress() {
        for raw in [
            br#"{"stream":true,"tools":[]}"#.as_slice(),
            br#"{"stream":true,"tool_choice":null}"#,
            br#"{"stream":false}"#,
            b"{}",
        ] {
            assert!(!progressive_allowed(CliEndpoint::Chat, raw));
        }
        assert!(!progressive_allowed(
            CliEndpoint::Rerank,
            br#"{"stream":true}"#
        ));
    }
    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn client_proxy_hpke_sse_modes() -> Result<(), Box<dyn Error>> {
        let upstream = spawn_mock_upstream(UpstreamBehavior::Normal).await?;
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let tok_path = tmp.path().join("tok.txt");
        write_0600(&ca_path, CA_PEM)?;
        write_0600(&tok_path, TEST_AUTH_TOKEN.as_bytes())?;
        let grant = make_grant(
            &upstream.issuer,
            &upstream.initial_audience(),
            &["meta-llama-3-8b"],
            "sovereign-local",
            wall_clock_unix()?,
        )?;
        let cfg = base_proxy_cfg(&upstream.base_url, &ca_path, &tok_path, None, Some(grant));
        let proxy = start_test_proxy(cfg.clone()).await?;
        let host = format!("127.0.0.1:{}", proxy.addr.port());
        let auth = format!("Bearer {TEST_AUTH_TOKEN}");
        let stream_req = br#"{"model":"meta-llama-3-8b","stream":true,"messages":[{"role":"user","content":"hi"}]}"#.to_vec();

        let (st, hdrs, sse_body) = send_local_http(
            proxy.addr,
            Method::POST,
            "/v1/chat/completions",
            vec![("host", host.clone()), ("authorization", auth.clone())],
            stream_req.clone(),
        )
        .await?;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(
            hdrs.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
            Some("text/event-stream; charset=utf-8")
        );
        let sse_text = std::str::from_utf8(&sse_body)?;
        assert!(!sse_text.contains(": padding"));
        assert_eq!(
            sse_text,
            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n"
        );

        let responses_stream_req =
            br#"{"model":"meta-llama-3-8b","input":"hi","stream":true}"#.to_vec();
        let (resp_st, resp_hdrs, resp_sse_body) = send_local_http(
            proxy.addr,
            Method::POST,
            "/v1/responses",
            vec![("host", host.clone()), ("authorization", auth.clone())],
            responses_stream_req,
        )
        .await?;
        assert_eq!(resp_st, StatusCode::OK);
        assert_eq!(
            resp_hdrs
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("text/event-stream; charset=utf-8")
        );
        let resp_sse_text = std::str::from_utf8(&resp_sse_body)?;
        assert!(!resp_sse_text.contains(": padding"));
        assert_eq!(
            resp_sse_text,
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"hi\"}\n\nevent: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"meta-llama-3-8b\",\"output\":[]}}\n\ndata: [DONE]\n\n"
        );

        for bad_behavior in [
            UpstreamBehavior::TamperedReceipt,
            UpstreamBehavior::TruncatedStream,
        ] {
            upstream.set_behavior(bad_behavior).await;
            let (bad_st, bad_hdrs, bad_body) = send_local_http(
                proxy.addr,
                Method::POST,
                "/v1/chat/completions",
                vec![("host", host.clone()), ("authorization", auth.clone())],
                stream_req.clone(),
            )
            .await?;
            assert_eq!(bad_st, StatusCode::BAD_GATEWAY);
            assert!(bad_hdrs.get(RECEIPT_HEADER).is_none());
            assert_eq!(
                serde_json::from_slice::<Value>(&bad_body)?,
                json!({ "error": { "type": "upstream_verification_failed" } })
            );
        }
        let mut progressive = cfg;
        progressive.progressive = true;
        let proxy = start_test_proxy(progressive).await?;
        let host = format!("127.0.0.1:{}", proxy.addr.port());
        for behavior in [
            UpstreamBehavior::Normal,
            UpstreamBehavior::TamperedReceipt,
            UpstreamBehavior::TruncatedStream,
        ] {
            let valid = matches!(behavior, UpstreamBehavior::Normal);
            upstream.set_behavior(behavior).await;
            let (st, headers, bytes) = send_local_http(
                proxy.addr,
                Method::POST,
                "/v1/chat/completions",
                vec![("host", host.clone()), ("authorization", auth.clone())],
                stream_req.clone(),
            )
            .await?;
            assert_eq!(st, StatusCode::OK);
            assert!(headers
                .get("x-ballast-receipt-verified")
                .is_some_and(|v| v == "deferred"));
            let text = std::str::from_utf8(&bytes)?;
            assert!(text.contains("\"content\":\"hi\""));
            assert_eq!(text.contains("[DONE]"), valid);
            assert_eq!(text.contains(": ballast-receipt-verified seq="), valid);
            assert_eq!(text.contains("ballast_receipt_verification_failed"), !valid);
        }
        Ok(())
    }
    #[tokio::test]
    async fn client_proxy_refuses_plaintext_on_confidential_cpu() -> Result<(), Box<dyn Error>> {
        let upstream = spawn_mock_upstream(UpstreamBehavior::ConfidentialCpu).await?;
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let tok_path = tmp.path().join("tok.txt");
        write_0600(&ca_path, CA_PEM)?;
        write_0600(&tok_path, TEST_AUTH_TOKEN.as_bytes())?;
        let grant = make_grant(
            &upstream.issuer,
            &upstream.initial_audience(),
            &["meta-llama-3-8b"],
            "confidential-cpu",
            wall_clock_unix()?,
        )?;
        let mut cfg = base_proxy_cfg(&upstream.base_url, &ca_path, &tok_path, None, Some(grant));
        cfg.plaintext = true;
        let err = ClientProxyState::prepare(cfg).await;
        assert!(matches!(
            err,
            Err(ClientProxyError::Request(
                RequestClientError::PlaintextDisallowed(AssuranceTier::ConfidentialCpu)
            ))
        ));
        Ok(())
    }

    #[tokio::test]
    async fn client_proxy_grant_audience_mismatch_reattests_and_returns_503_without_sending(
    ) -> Result<(), Box<dyn Error>> {
        let upstream = spawn_mock_upstream(UpstreamBehavior::Normal).await?;
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let tok_path = tmp.path().join("tok.txt");
        let grant_path = tmp.path().join("grant.tok");
        write_0600(&ca_path, CA_PEM)?;
        write_0600(&tok_path, TEST_AUTH_TOKEN.as_bytes())?;

        let now = wall_clock_unix()?;
        let initial_grant = make_grant(
            &upstream.issuer,
            &upstream.initial_audience(),
            &["meta-llama-3-8b"],
            "sovereign-local",
            now,
        )?;
        write_0600(&grant_path, initial_grant.as_bytes())?;

        let proxy = start_test_proxy(base_proxy_cfg(
            &upstream.base_url,
            &ca_path,
            &tok_path,
            Some(&grant_path),
            None,
        ))
        .await?;
        let host = format!("127.0.0.1:{}", proxy.addr.port());
        let auth = format!("Bearer {TEST_AUTH_TOKEN}");
        let req_body =
            br#"{"model":"meta-llama-3-8b","messages":[{"role":"user","content":"hi"}]}"#.to_vec();

        // Rotate grant to an unmatched audience: proxy re-attests ONCE and returns 503 with 0 POSTs.
        let wrong_grant = make_grant(
            &upstream.issuer,
            &"f".repeat(64),
            &["meta-llama-3-8b"],
            "sovereign-local",
            now,
        )?;
        write_0600(&grant_path, wrong_grant.as_bytes())?;
        let before_attest = upstream.shared.attest_count.load(Ordering::SeqCst);

        let (st, _, resp_body) = send_local_http(
            proxy.addr,
            Method::POST,
            "/v1/chat/completions",
            vec![("host", host.clone()), ("authorization", auth.clone())],
            req_body.clone(),
        )
        .await?;
        assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            serde_json::from_slice::<Value>(&resp_body)?,
            json!({ "error": { "type": "grant_audience_mismatch" } })
        );
        assert_eq!(upstream.shared.post_count.load(Ordering::SeqCst), 0);
        assert_eq!(
            upstream.shared.attest_count.load(Ordering::SeqCst),
            before_attest.saturating_add(1)
        );

        // Now rotate upstream signer AND grant to match: proxy re-attests once and succeeds!
        let new_aud = upstream.rotate_signer().await?;
        let new_grant = make_grant(
            &upstream.issuer,
            &new_aud,
            &["meta-llama-3-8b"],
            "sovereign-local",
            now,
        )?;
        write_0600(&grant_path, new_grant.as_bytes())?;

        let (ok_st, _, _) = send_local_http(
            proxy.addr,
            Method::POST,
            "/v1/chat/completions",
            vec![("host", host), ("authorization", auth)],
            req_body,
        )
        .await?;
        assert_eq!(ok_st, StatusCode::OK);
        assert_eq!(upstream.shared.post_count.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[tokio::test]
    async fn client_proxy_presend_spki_mismatch_reattests_once_and_retries_once(
    ) -> Result<(), Box<dyn Error>> {
        let upstream = spawn_mock_upstream(UpstreamBehavior::Normal).await?;
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let tok_path = tmp.path().join("tok.txt");
        write_0600(&ca_path, CA_PEM)?;
        write_0600(&tok_path, TEST_AUTH_TOKEN.as_bytes())?;
        let grant = make_grant(
            &upstream.issuer,
            &upstream.initial_audience(),
            &["meta-llama-3-8b"],
            "sovereign-local",
            wall_clock_unix()?,
        )?;
        let proxy = start_test_proxy(base_proxy_cfg(
            &upstream.base_url,
            &ca_path,
            &tok_path,
            None,
            Some(grant),
        ))
        .await?;
        let before_attest = upstream.shared.attest_count.load(Ordering::SeqCst);

        // Simulate stale cached SPKI so connect_pinned fails pre-send with PinSpkiMismatch.
        proxy
            .state
            .replace_cached_spki_for_test("0".repeat(64))
            .await;

        let host = format!("127.0.0.1:{}", proxy.addr.port());
        let auth = format!("Bearer {TEST_AUTH_TOKEN}");
        let req_body =
            br#"{"model":"meta-llama-3-8b","messages":[{"role":"user","content":"hi"}]}"#.to_vec();
        let (st, _, _) = send_local_http(
            proxy.addr,
            Method::POST,
            "/v1/chat/completions",
            vec![("host", host), ("authorization", auth)],
            req_body,
        )
        .await?;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(
            upstream.shared.attest_count.load(Ordering::SeqCst),
            before_attest.saturating_add(1)
        );
        assert_eq!(upstream.shared.post_count.load(Ordering::SeqCst), 1);
        Ok(())
    }

    async fn assert_healthz_degraded(addr: SocketAddr, host: &str) -> Result<(), Box<dyn Error>> {
        let (status, _, body) = send_local_http(
            addr,
            Method::GET,
            "/healthz",
            vec![("host", host.to_owned())],
            Vec::new(),
        )
        .await?;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            serde_json::from_slice::<Value>(&body)?,
            json!({ "status": "degraded" })
        );
        Ok(())
    }

    #[tokio::test]
    async fn client_proxy_post_send_failure_invalidates_cache_without_retry_and_maps_sdk_statuses(
    ) -> Result<(), Box<dyn Error>> {
        let (upstream, _tmp, proxy) = setup_normal_proxy().await?;
        let host = format!("127.0.0.1:{}", proxy.addr.port());
        let auth = format!("Bearer {TEST_AUTH_TOKEN}");
        let req_body =
            br#"{"model":"meta-llama-3-8b","messages":[{"role":"user","content":"hi"}]}"#.to_vec();

        // Known SDK pass-through statuses return fixed content-free JSON without leaking body,
        // and invalidate the matching session cache post-send without retrying.
        for status in [
            StatusCode::BAD_REQUEST,
            StatusCode::UNAUTHORIZED,
            StatusCode::FORBIDDEN,
            StatusCode::NOT_FOUND,
            StatusCode::PAYLOAD_TOO_LARGE,
            StatusCode::TOO_MANY_REQUESTS,
            StatusCode::NOT_IMPLEMENTED,
            StatusCode::SERVICE_UNAVAILABLE,
        ] {
            let posts_now = upstream.shared.post_count.load(Ordering::SeqCst);
            upstream
                .set_behavior(UpstreamBehavior::PostSendStatus(status))
                .await;
            let (st, _, body) = send_local_http(
                proxy.addr,
                Method::POST,
                "/v1/chat/completions",
                vec![("host", host.clone()), ("authorization", auth.clone())],
                req_body.clone(),
            )
            .await?;
            assert_eq!(st, status);
            assert_eq!(
                upstream.shared.post_count.load(Ordering::SeqCst),
                posts_now.saturating_add(1)
            );
            let text = std::str::from_utf8(&body)?;
            assert!(!text.contains("SECRET_PROMPT_LEAK"));
            assert_healthz_degraded(proxy.addr, &host).await?;
        }

        // Upstream 500 post-send -> 502, NO retry (post_count + 1), and /healthz becomes degraded.
        let posts_before = upstream.shared.post_count.load(Ordering::SeqCst);
        upstream
            .set_behavior(UpstreamBehavior::PostSendStatus(
                StatusCode::INTERNAL_SERVER_ERROR,
            ))
            .await;
        let (st502, _, body502) = send_local_http(
            proxy.addr,
            Method::POST,
            "/v1/chat/completions",
            vec![("host", host.clone()), ("authorization", auth)],
            req_body,
        )
        .await?;
        assert_eq!(st502, StatusCode::BAD_GATEWAY);
        assert_eq!(
            serde_json::from_slice::<Value>(&body502)?,
            json!({ "error": { "type": "upstream_verification_failed" } })
        );
        assert_eq!(
            upstream.shared.post_count.load(Ordering::SeqCst),
            posts_before.saturating_add(1)
        );
        assert_healthz_degraded(proxy.addr, &host).await?;
        Ok(())
    }

    #[tokio::test]
    async fn client_proxy_caps_attestation_cache_by_collateral_expiry_and_single_handshake(
    ) -> Result<(), Box<dyn Error>> {
        let upstream = spawn_mock_upstream(UpstreamBehavior::Normal).await?;
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let tok_path = tmp.path().join("tok.txt");
        write_0600(&ca_path, CA_PEM)?;
        write_0600(&tok_path, TEST_AUTH_TOKEN.as_bytes())?;
        // Set nextUpdate to 10 seconds in the future (RFC 3339 UTC) while refresh TTL is 300s.
        let now = wall_clock_unix()?;
        let target_ts = now.saturating_add(10);
        let iso = format_unix_rfc3339_for_test(target_ts);
        let pcs_bytes = serde_json::to_vec(&json!({ "tcbInfo": { "nextUpdate": iso } }))?;

        let grant = make_grant(
            &upstream.issuer,
            &upstream.initial_audience(),
            &["meta-llama-3-8b"],
            "sovereign-local",
            now,
        )?;
        let mut cfg = base_proxy_cfg(
            &upstream.base_url,
            &ca_path,
            &tok_path,
            None,
            Some(grant.clone()),
        );
        cfg.attest_refresh_secs = 300;
        cfg.collateral.intel_tcb_info_json = Some(pcs_bytes);

        let state = ClientProxyState::prepare(cfg).await?;
        assert_eq!(upstream.shared.attest_count.load(Ordering::SeqCst), 1);
        let session = state
            .cache
            .read()
            .await
            .as_ref()
            .cloned()
            .ok_or("missing cached session")?;
        assert!(session.expires_at_unix <= target_ts);
        assert!(session.expires_at_unix > now);

        // Unparseable collateral nextUpdate fails closed.
        let mut bad_cfg =
            base_proxy_cfg(&upstream.base_url, &ca_path, &tok_path, None, Some(grant));
        bad_cfg.collateral.intel_tcb_info_json = Some(b"{}".to_vec());
        assert!(ClientProxyState::prepare(bad_cfg).await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn client_proxy_expired_grant_hides_models_and_presend_expiry_refreshes_once(
    ) -> Result<(), Box<dyn Error>> {
        let upstream = spawn_mock_upstream(UpstreamBehavior::Normal).await?;
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let tok_path = tmp.path().join("tok.txt");
        let grant_path = tmp.path().join("grant.tok");
        write_0600(&ca_path, CA_PEM)?;
        write_0600(&tok_path, TEST_AUTH_TOKEN.as_bytes())?;

        let now = wall_clock_unix()?;
        let aud = upstream.initial_audience();
        let valid_grant = make_grant(
            &upstream.issuer,
            &aud,
            &["meta-llama-3-8b"],
            "sovereign-local",
            now,
        )?;
        write_0600(&grant_path, valid_grant.as_bytes())?;

        let proxy = start_test_proxy(base_proxy_cfg(
            &upstream.base_url,
            &ca_path,
            &tok_path,
            Some(&grant_path),
            None,
        ))
        .await?;
        let host = format!("127.0.0.1:{}", proxy.addr.port());
        let auth = format!("Bearer {TEST_AUTH_TOKEN}");

        // Expire the cached session and verify pre-send expiry check triggers one refresh + succeeds.
        let attests_before = upstream.shared.attest_count.load(Ordering::SeqCst);
        proxy.state.expire_cached_session_for_test().await;
        let req_body =
            br#"{"model":"meta-llama-3-8b","messages":[{"role":"user","content":"hi"}]}"#.to_vec();
        let (ok_st, _, _) = send_local_http(
            proxy.addr,
            Method::POST,
            "/v1/chat/completions",
            vec![("host", host.clone()), ("authorization", auth.clone())],
            req_body.clone(),
        )
        .await?;
        assert_eq!(ok_st, StatusCode::OK);
        assert_eq!(
            upstream.shared.attest_count.load(Ordering::SeqCst),
            attests_before.saturating_add(1)
        );

        // Rotate grant to an already-expired window: /v1/models hides the model and POST fails 403 pre-send.
        let expired_raw = serde_json::to_vec(&json!({
            "schema_version": GRANT_SCHEMA_VERSION,
            "grant_id": "grt_expired",
            "tenant_id": "tenant-cp",
            "issuer_id": "issuer-cp",
            "audience": aud,
            "allowed_models": ["meta-llama-3-8b"],
            "min_assurance_tier": "sovereign-local",
            "max_prompt_tokens": 4096,
            "max_completion_tokens": 512,
            "max_total_tokens_budget": 10_000,
            "not_before_unix": now.saturating_sub(3600),
            "expires_at_unix": now.saturating_sub(10),
        }))?;
        let expired_grant = sign_grant_envelope(&upstream.issuer, &expired_raw)?;
        write_0600(&grant_path, expired_grant.as_bytes())?;

        let (m_st, _, m_body) = send_local_http(
            proxy.addr,
            Method::GET,
            "/v1/models",
            vec![("host", host.clone()), ("authorization", auth.clone())],
            Vec::new(),
        )
        .await?;
        assert_eq!(m_st, StatusCode::OK);
        assert_eq!(
            serde_json::from_slice::<Value>(&m_body)?,
            json!({ "object": "list", "data": [] })
        );

        let posts_before = upstream.shared.post_count.load(Ordering::SeqCst);
        let (p_st, _, _) = send_local_http(
            proxy.addr,
            Method::POST,
            "/v1/chat/completions",
            vec![("host", host), ("authorization", auth)],
            req_body,
        )
        .await?;
        assert_eq!(p_st, StatusCode::FORBIDDEN);
        assert_eq!(
            upstream.shared.post_count.load(Ordering::SeqCst),
            posts_before
        );
        Ok(())
    }

    #[test]
    fn secret_bearing_structs_redact_debug_output() -> Result<(), Box<dyn Error>> {
        let issuer = Ed25519Keypair::generate()?;
        let now = wall_clock_unix()?;
        let grant_str = make_grant(&issuer, &"a".repeat(64), &["m"], "sovereign-local", now)?;
        let loaded = parse_grant_token(Zeroizing::new(grant_str.clone()))?;
        assert!(!format!("{loaded:?}").contains(&grant_str));
        let cfg = base_proxy_cfg(
            "https://localhost:8443",
            Path::new("ca.pem"),
            Path::new("tok.txt"),
            None,
            Some(grant_str.clone()),
        );
        assert!(!format!("{cfg:?}").contains(&grant_str));
        Ok(())
    }

    fn format_unix_rfc3339_for_test(ts: u64) -> String {
        let days = i64::try_from(ts / 86_400).unwrap_or(0);
        let rem = ts % 86_400;
        let hour = rem / 3600;
        let min = (rem % 3600) / 60;
        let sec = rem % 60;
        let z = days.saturating_add(719_468);
        let era = z.div_euclid(146_097);
        let doe = z.rem_euclid(146_097);
        let yoe = (doe
            .saturating_sub(doe / 1460)
            .saturating_add(doe / 36_524)
            .saturating_sub(doe / 146_096))
            / 365;
        let y = yoe.saturating_add(era.saturating_mul(400));
        let day_of_year = doe.saturating_sub(
            yoe.saturating_mul(365)
                .saturating_add(yoe / 4)
                .saturating_sub(yoe / 100),
        );
        let mp = (day_of_year.saturating_mul(5).saturating_add(2)) / 153;
        let d = day_of_year
            .saturating_sub((mp.saturating_mul(153).saturating_add(2)) / 5)
            .saturating_add(1);
        let m = if mp < 10 {
            mp.saturating_add(3)
        } else {
            mp.saturating_sub(9)
        };
        let year = if m <= 2 { y.saturating_add(1) } else { y };
        format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn client_proxy_multi_lora_filters_models_and_verifies_adapter_receipts(
    ) -> Result<(), Box<dyn Error>> {
        use ballast_core::schema::MeasuredAdapterV1;
        use ballast_crypto::hpke::{open_once, seal_once, HPKE_INFO_V1};

        let signer = Arc::new(Ed25519Keypair::generate()?);
        let issuer = Ed25519Keypair::generate()?;
        let hpke = Arc::new(RecipientKeypair::generate()?);
        let tls = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let spki = tls.spki_sha256().to_owned();
        let adapter_1_sha = "d".repeat(64);
        let adapter_2_sha = "e".repeat(64);
        let tamper_mode = Arc::new(std::sync::atomic::AtomicBool::new(false));

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let upstream_addr = listener.local_addr()?;
        let acceptor = TlsAcceptor::from(Arc::clone(tls.config()));
        let srv_signer = Arc::clone(&signer);
        let srv_hpke = Arc::clone(&hpke);
        let srv_spki = spki.clone();
        let srv_tamper = Arc::clone(&tamper_mode);
        let a1_sha = adapter_1_sha.clone();
        let a2_sha = adapter_2_sha.clone();

        let srv_handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let acceptor = acceptor.clone();
                let signer = Arc::clone(&srv_signer);
                let hpke = Arc::clone(&srv_hpke);
                let spki = srv_spki.clone();
                let tamper = Arc::clone(&srv_tamper);
                let a1_sha = a1_sha.clone();
                let a2_sha = a2_sha.clone();
                tokio::spawn(async move {
                    let Ok(tls_stream) = acceptor.accept(stream).await else {
                        return;
                    };
                    let io = TokioIo::new(tls_stream);
                    let svc = service_fn(move |req: Request<Incoming>| {
                        let signer = Arc::clone(&signer);
                        let hpke = Arc::clone(&hpke);
                        let spki = spki.clone();
                        let tamper = Arc::clone(&tamper);
                        let a1_sha = a1_sha.clone();
                        let a2_sha = a2_sha.clone();
                        async move {
                            let path = req.uri().path().to_owned();
                            let query = req.uri().query().unwrap_or("").to_owned();
                            let now = wall_clock_unix().unwrap_or(1_765_200_000);
                            let nonce = query
                                .strip_prefix("nonce=")
                                .unwrap_or("00112233445566778899aabbccddeeff");
                            let bundle_payload = AttestationBundlePayloadV1 {
                                schema_version: ATTESTATION_SCHEMA_VERSION.to_owned(),
                                assurance_tier: AssuranceTier::SovereignLocal,
                                hardware_tee: "none".to_owned(),
                                fips_mode: false,
                                weight_verification: WeightVerificationMode::MeasuredLocalDir,
                                model_id: "meta-llama-3-8b".to_owned(),
                                image_digest: None,
                                model_manifest_sha256: "b".repeat(64),
                                tls_spki_sha256: spki,
                                mldsa87_verifying_key_base64: None,
                                mlkem1024_public_key_base64: None,
                                pq_hpke_public_key_base64: None,
                                hpke_public_key_base64: Some(hpke.public_key().public_key_base64()),
                                receipt_verifying_key_base64: signer.verifying_key_base64(),
                                nonce: nonce.to_owned(),
                                issued_at_unix: now,
                                tee_quote_base64: None,
                                gpu_attestation: None,
                                additional_gpu_attestations: None,
                                lora_adapters: vec![
                                    MeasuredAdapterV1 {
                                        adapter_id: "lora-1".to_owned(),
                                        manifest_sha256: a1_sha.clone(),
                                    },
                                    MeasuredAdapterV1 {
                                        adapter_id: "lora-2".to_owned(),
                                        manifest_sha256: a2_sha.clone(),
                                    },
                                ],
                            };
                            let b_sig =
                                sign_attestation(&signer, &bundle_payload).unwrap_or_default();
                            let bundle = bundle_payload.into_signed(b_sig);
                            if path == "/.well-known/attestation" {
                                let json = serde_json::to_vec(&bundle).unwrap_or_default();
                                return Response::builder()
                                    .status(StatusCode::OK)
                                    .header(header::CONTENT_TYPE, "application/json")
                                    .body(Full::new(Bytes::from(json)));
                            }
                            let grant_raw = req
                                .headers()
                                .get(GRANT_HEADER)
                                .and_then(|v| v.to_str().ok())
                                .unwrap_or("")
                                .to_owned();
                            let Ok(grant) = parse_grant_token(Zeroizing::new(grant_raw)) else {
                                return Response::builder()
                                    .status(StatusCode::UNAUTHORIZED)
                                    .body(Full::new(Bytes::new()));
                            };
                            let Ok(body) = req.into_body().collect().await else {
                                return Response::builder()
                                    .status(StatusCode::BAD_REQUEST)
                                    .body(Full::new(Bytes::new()));
                            };
                            let Ok(env): Result<HpkeRequestEnvelopeV1, _> =
                                parse_json_no_duplicate_keys(&body.to_bytes())
                            else {
                                return Response::builder()
                                    .status(StatusCode::BAD_REQUEST)
                                    .body(Full::new(Bytes::new()));
                            };
                            let Ok(req_enc): Result<[u8; 32], _> = STANDARD
                                .decode(&env.enc_base64)
                                .unwrap_or_default()
                                .try_into()
                            else {
                                return Response::builder()
                                    .status(StatusCode::BAD_REQUEST)
                                    .body(Full::new(Bytes::new()));
                            };
                            let Ok(resp_pk): Result<[u8; 32], _> = STANDARD
                                .decode(&env.response_enc_pubkey_base64)
                                .unwrap_or_default()
                                .try_into()
                            else {
                                return Response::builder()
                                    .status(StatusCode::BAD_REQUEST)
                                    .body(Full::new(Bytes::new()));
                            };
                            let req_ct =
                                STANDARD.decode(&env.ciphertext_base64).unwrap_or_default();
                            let aad = build_hpke_request_aad(
                                &env.request_id,
                                &grant.grant_id,
                                bundle.assurance_tier,
                                env.expires_at_unix,
                                &resp_pk,
                            )
                            .unwrap_or_default();
                            let pt =
                                open_once(hpke.secret(), &req_enc, HPKE_INFO_V1, &aad, &req_ct)
                                    .unwrap_or_default();
                            let req_val: Value = serde_json::from_slice(&pt).unwrap_or(Value::Null);
                            let req_model = req_val
                                .get("model")
                                .and_then(Value::as_str)
                                .unwrap_or("meta-llama-3-8b")
                                .to_owned();

                            let resp_json = json!({ "id": "resp-lora", "model": req_model });
                            let resp_aad = build_hpke_response_aad(
                                &env.request_id,
                                &grant.grant_id,
                                bundle.assurance_tier,
                                &req_enc,
                            )
                            .unwrap_or_default();
                            let (resp_enc, resp_ct) = seal_once(
                                &resp_pk,
                                HPKE_INFO_V1,
                                &resp_aad,
                                &serde_json::to_vec(&resp_json).unwrap_or_default(),
                            )
                            .unwrap_or((Vec::new(), Vec::new()));
                            let mut d_in = Vec::new();
                            d_in.extend_from_slice(&resp_enc);
                            d_in.extend_from_slice(&resp_ct);

                            let r_payload = InferenceReceiptPayloadV1 {
                                schema_version: RECEIPT_SCHEMA_VERSION.to_owned(),
                                seq: 1,
                                prev_receipt_sha256: None,
                                receipt_id: "rcp_cp_lora".to_owned(),
                                request_id: env.request_id.clone(),
                                grant_id: grant.grant_id,
                                tenant_id_hmac: "a".repeat(64),
                                model_id: req_model.clone(),
                                weight_verification: bundle.weight_verification,
                                model_manifest_sha256: bundle.model_manifest_sha256.clone(),
                                assurance_tier: bundle.assurance_tier,
                                fips_mode: bundle.fips_mode,
                                reserved_tokens: 512,
                                prompt_tokens: Some(10),
                                completion_tokens: Some(4),
                                outcome: ReceiptOutcome::Succeeded,
                                response_envelope_sha256: Some(sha256_hex(&d_in)),
                                issued_at_unix: now,
                                adapter_manifest_sha256: if tamper.load(Ordering::SeqCst) {
                                    None
                                } else if req_model == "lora-1" {
                                    Some(a1_sha)
                                } else {
                                    None
                                },
                            };
                            let r_sig = sign_receipt(&signer, &r_payload).unwrap_or_default();
                            let receipt = r_payload.into_signed(r_sig);
                            let receipt_encoded = URL_SAFE_NO_PAD
                                .encode(serde_json::to_vec(&receipt).unwrap_or_default());
                            let out_env = HpkeResponseEnvelopeV1 {
                                schema_version: HPKE_SCHEMA_VERSION.to_owned(),
                                request_id: env.request_id,
                                enc_base64: STANDARD.encode(resp_enc),
                                ciphertext_base64: STANDARD.encode(resp_ct),
                            };
                            Response::builder()
                                .status(StatusCode::OK)
                                .header(header::CONTENT_TYPE, HPKE_MEDIA_TYPE)
                                .header(RECEIPT_HEADER, receipt_encoded)
                                .body(Full::new(Bytes::from(
                                    serde_json::to_vec(&out_env).unwrap_or_default(),
                                )))
                        }
                    });
                    let _ = http1::Builder::new().serve_connection(io, svc).await;
                });
            }
        });

        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let tok_path = tmp.path().join("tok.txt");
        write_0600(&ca_path, CA_PEM)?;
        write_0600(&tok_path, TEST_AUTH_TOKEN.as_bytes())?;

        let now = wall_clock_unix()?;
        let aud = signer.verifying_key_sha256_hex();
        // Grant authorizes base model + lora-1, excluding lora-2.
        let grant_str = make_grant(
            &issuer,
            &aud,
            &["meta-llama-3-8b", "lora-1"],
            "sovereign-local",
            now,
        )?;
        let upstream_url = format!("https://localhost:{}", upstream_addr.port());
        let proxy = start_test_proxy(base_proxy_cfg(
            &upstream_url,
            &ca_path,
            &tok_path,
            None,
            Some(grant_str),
        ))
        .await?;
        let host = format!("localhost:{}", proxy.addr.port());
        let auth = format!("Bearer {TEST_AUTH_TOKEN}");

        let (st_models, _, body_models) = send_local_http(
            proxy.addr,
            Method::GET,
            "/v1/models",
            vec![("host", host.clone()), ("authorization", auth.clone())],
            Vec::new(),
        )
        .await?;
        assert_eq!(st_models, StatusCode::OK);
        assert_eq!(
            serde_json::from_slice::<Value>(&body_models)?,
            json!({
                "object": "list",
                "data": [
                    { "id": "meta-llama-3-8b", "object": "model" },
                    { "id": "lora-1", "object": "model" }
                ]
            })
        );

        let req_body = serde_json::to_vec(&json!({
            "model": "lora-1",
            "messages": [{ "role": "user", "content": "hi" }]
        }))?;
        let (st_ok, headers_ok, body_ok) = send_local_http(
            proxy.addr,
            Method::POST,
            "/v1/chat/completions",
            vec![
                ("host", host.clone()),
                ("authorization", auth.clone()),
                ("content-type", "application/json".to_owned()),
            ],
            req_body.clone(),
        )
        .await?;
        assert_eq!(st_ok, StatusCode::OK);
        let parsed_resp: Value = serde_json::from_slice(&body_ok)?;
        assert_eq!(
            parsed_resp.get("model").and_then(Value::as_str),
            Some("lora-1")
        );
        let receipt_b64 = headers_ok
            .get(RECEIPT_HEADER)
            .ok_or("missing receipt header")?;
        let receipt: InferenceReceiptV1 =
            parse_json_no_duplicate_keys(&URL_SAFE_NO_PAD.decode(receipt_b64)?)?;
        assert_eq!(receipt.model_id, "lora-1");
        assert_eq!(
            receipt.adapter_manifest_sha256.as_deref(),
            Some(adapter_1_sha.as_str())
        );

        // Stripped adapter_manifest_sha256 in upstream receipt fails closed at client-proxy!
        tamper_mode.store(true, Ordering::SeqCst);
        let (st_tampered, _, _) = send_local_http(
            proxy.addr,
            Method::POST,
            "/v1/chat/completions",
            vec![
                ("host", host),
                ("authorization", auth),
                ("content-type", "application/json".to_owned()),
            ],
            req_body,
        )
        .await?;
        assert_eq!(st_tampered, StatusCode::BAD_GATEWAY);

        srv_handle.abort();
        Ok(())
    }
}
