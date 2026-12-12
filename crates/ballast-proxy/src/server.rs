// SPDX-License-Identifier: Apache-2.0

//! TLS 1.3 listener: `tokio-rustls` accept, then ALPN dispatch and graceful connection drain.

use crate::router::build_router;
use crate::{ProxyError, ProxyState};
use axum::Router;
use hyper::server::conn::{http1, http2};
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::service::TowerToHyperService;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{watch, OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinSet;
use tokio::time::timeout;
use tokio_rustls::TlsAcceptor;

const H2_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
const H2_MAX_AGE: Duration = Duration::from_secs(30 * 60);

/// Deadline for the TLS handshake on one connection.
const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
/// Deadline for reading the HTTP request head. The body deadline is enforced per request.
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(5);
/// Pause after an accept error, so a persistent error does not spin the loop.
const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(10);
/// Connections allowed per unit of request concurrency, before the request permit is taken.
const CONNECTIONS_PER_CONCURRENCY_UNIT: usize = 4;
/// Floor for the connection bound, so small concurrency settings still tolerate short bursts.
const MIN_CONNECTION_SLOTS: usize = 64;

/// Returns the number of TCP connections allowed to be open at once, including the handshake.
fn connection_slots(max_concurrency: usize) -> usize {
    max_concurrency
        .saturating_mul(CONNECTIONS_PER_CONCURRENCY_UNIT)
        .clamp(MIN_CONNECTION_SLOTS, Semaphore::MAX_PERMITS)
}

/// Serves the proxy over TLS 1.3 until `shutdown` completes.
///
/// A connection that arrives when every connection slot is taken is closed at once, before any
/// TLS or HTTP work starts.
///
/// # Errors
/// Returns [`ProxyError`] if the accept loop cannot start. Per-connection errors are dropped.
pub async fn serve_tls<F>(
    listener: TcpListener,
    state: Arc<ProxyState>,
    shutdown: F,
) -> Result<(), ProxyError>
where
    F: Future<Output = ()> + Send,
{
    let probe = match state.probe_listen {
        Some(addr) if state.boot_probe.is_none() => Some(Probe::start(addr)?),
        _ => None,
    };
    if let Some(server) = state.boot_probe.as_ref().or(probe.as_ref()) {
        server
            .state
            .set(Arc::downgrade(&state))
            .map_err(|_| ProxyError::Internal("probe already active"))?;
    }
    let monitor = async {
        loop {
            tokio::time::sleep(
                state
                    .health_grace
                    .checked_div(3)
                    .unwrap_or(state.health_grace),
            )
            .await;
            if state.circuit.begin_probe() {
                let result =
                    timeout(state.health_grace, crate::verify_upstream_model(&state)).await;
                state.circuit.finish_probe(matches!(result, Ok(Ok(()))));
            }
        }
    };
    // Poll independently so a slow upstream health check cannot delay revocations.
    let watcher = async {
        if state.restrictions.path.is_none() {
            std::future::pending::<()>().await;
        }
        loop {
            let shared = state.clone();
            if tokio::task::spawn_blocking(move || shared.refresh_restrictions())
                .await
                .is_err()
            {
                return;
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    };
    tokio::pin!(monitor, watcher);
    let app: Router = build_router(Arc::clone(&state));
    let slots = Arc::new(Semaphore::new(connection_slots(state.max_concurrency)));
    let mut tasks = JoinSet::new();
    tokio::pin!(shutdown);
    loop {
        tokio::select! {
            biased;
            () = &mut shutdown => break,
            () = &mut watcher => return Err(ProxyError::Internal("restriction watcher stopped")),
            () = &mut monitor => return Err(ProxyError::Internal("health monitor stopped")),
            Some(_) = tasks.join_next(), if !tasks.is_empty() => {}
            accepted = listener.accept() => match accepted {
                Ok((tcp, _peer)) => {
                    if let Ok(permit) = Arc::clone(&slots).try_acquire_owned() {
                        // Subscribe under the trust lock so a reload cannot fall between
                        // taking the epoch snapshot and registering for changes.
                        let (epoch, config, rx) = {
                            let trust = state.trust.read().map_err(|_| ProxyError::Internal("trust lock"))?;
                            (trust.0, trust.1.clone(), state.shutdown.subscribe())
                        };
                        let service = with_epoch(app.clone(), state.clone(), epoch);
                        tasks.spawn(serve_connection(
                            TlsAcceptor::from(config), tcp, service, permit, state.tls.http2_enabled().then_some(H2_IDLE_TIMEOUT), rx,state.clone(),
                        ));
                    }
                },
                Err(_) => tokio::time::sleep(ACCEPT_ERROR_BACKOFF).await,
            },
        }
    }
    state
        .draining
        .store(true, std::sync::atomic::Ordering::Release);
    state.shutdown.send_modify(|v| v.1 = true);
    drop(listener);
    drain_connections(&state, &mut tasks).await
}

async fn drain_connections(state: &ProxyState, tasks: &mut JoinSet<()>) -> Result<(), ProxyError> {
    let deadline = tokio::time::Instant::now()
        .checked_add(state.drain_timeout)
        .ok_or(ProxyError::Internal("invalid drain deadline"))?;
    if tokio::time::timeout_at(deadline, async {
        while tasks.join_next().await.is_some() {}
        state.flush_pending_receipts().await;
    })
    .await
    .is_err()
    {
        state
            .interrupted
            .store(true, std::sync::atomic::Ordering::Release);
        tasks.abort_all();
        while tasks.join_next().await.is_some() {}
        // Hyper runs streams separately. Give their settlements time to register
        // interrupted receipts before checking the pending write count.
        if timeout(Duration::from_secs(5), async {
            while state.inflight.available_permits() != state.max_concurrency {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .is_err()
        {
            tracing::warn!("shutdown timed out waiting for in-flight requests");
        }
        if timeout(Duration::from_secs(5), state.flush_pending_receipts())
            .await
            .is_err()
        {
            tracing::warn!("shutdown timed out waiting for terminal receipts");
        }
    }
    Ok(())
}

// Count Hyper stream tasks through response body completion, including cancellation.
#[derive(Clone)]
struct StreamExecutor(watch::Sender<usize>);

struct ActiveStream(watch::Sender<usize>);

impl Drop for ActiveStream {
    fn drop(&mut self) {
        self.0.send_modify(|count| *count = count.saturating_sub(1));
    }
}

impl<F> hyper::rt::Executor<F> for StreamExecutor
where
    F: Future<Output = ()> + Send + 'static,
{
    fn execute(&self, future: F) {
        self.0.send_modify(|count| *count = count.saturating_add(1));
        let guard = ActiveStream(self.0.clone());
        tokio::spawn(async move {
            let _guard = guard;
            future.await;
        });
    }
}

async fn wait_for_idle(mut active: watch::Receiver<usize>, idle: Duration) {
    loop {
        let empty = *active.borrow_and_update() == 0;
        if empty {
            if !matches!(timeout(idle, active.changed()).await, Ok(Ok(()))) {
                return;
            }
        } else if active.changed().await.is_err() {
            return;
        }
    }
}

async fn serve_connection(
    acceptor: TlsAcceptor,
    tcp: TcpStream,
    app: Router,
    _slot: OwnedSemaphorePermit,
    h2_idle: Option<Duration>,
    mut rx: tokio::sync::watch::Receiver<(u64, bool)>,
    state: Arc<ProxyState>,
) {
    let Ok(Ok(tls)) = timeout(TLS_HANDSHAKE_TIMEOUT, acceptor.accept(tcp)).await else {
        tracing::debug!("TLS handshake did not complete; connection closed");
        return;
    };
    match ballast_crypto::tls::tls_kex_summary(tls.get_ref().1).map(|k| k.group_name) {
        Some("MLKEM1024") => {
            state
                .metrics
                .tls_l5
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Some("X25519MLKEM768") => {
            state
                .metrics
                .tls_hybrid
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        _ => {}
    }
    let service = TowerToHyperService::new(app);
    match (tls.get_ref().1.alpn_protocol(), h2_idle) {
        (Some(b"h2"), Some(idle)) => {
            let (active, changes) = watch::channel(0);
            let conn = http2::Builder::new(StreamExecutor(active))
                .timer(TokioTimer::new())
                .max_concurrent_streams(64)
                .max_pending_accept_reset_streams(Some(32))
                .max_local_error_reset_streams(Some(64))
                .max_header_list_size(16 * 1024)
                .initial_connection_window_size(1024 * 1024)
                .initial_stream_window_size(512 * 1024)
                .keep_alive_interval(Duration::from_secs(20))
                .keep_alive_timeout(Duration::from_secs(10))
                .serve_connection(TokioIo::new(tls), service);
            tokio::pin!(conn);
            tokio::select! {
                biased;
                _ = rx.changed() => {
                    conn.as_mut().graceful_shutdown();
                    let _ = conn.await;
                }
                _ = timeout(H2_MAX_AGE, wait_for_idle(changes, idle)) => {
                    conn.as_mut().graceful_shutdown();
                    // A silent peer may never acknowledge the graceful GOAWAY.
                    let _ = timeout(Duration::from_secs(10), conn).await;
                }
                _ = &mut conn => {}
            }
        }
        (Some(b"http/1.1") | None, _) => {
            let conn = http1::Builder::new()
                .timer(TokioTimer::new())
                .header_read_timeout(HEADER_READ_TIMEOUT)
                .serve_connection(TokioIo::new(tls), service);
            tokio::pin!(conn);
            tokio::select! {
                biased;
                _ = rx.changed() => {
                    conn.as_mut().graceful_shutdown();
                    let _ = conn.await;
                }
                _ = &mut conn => {}
            }
        }
        _ => {}
    }
}

fn with_epoch(app: Router, state: Arc<ProxyState>, epoch: u64) -> Router {
    app.layer(axum::middleware::from_fn(
        move |req: axum::extract::Request, next: axum::middleware::Next| {
            let state = state.clone();
            async move {
                if state
                    .trust
                    .read()
                    .map_or(true, |current| current.0 != epoch)
                {
                    return crate::router::reconnect();
                }
                next.run(req).await
            }
        },
    ))
}

pub(crate) type ProbeState = Arc<std::sync::OnceLock<std::sync::Weak<ProxyState>>>;
#[derive(Debug)]
pub(crate) struct Probe {
    state: ProbeState,
    task: tokio::task::JoinHandle<()>,
}
impl Probe {
    pub fn start(addr: std::net::SocketAddr) -> std::io::Result<Self> {
        let listener = std::net::TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        let listener = TcpListener::from_std(listener)?;
        let state = ProbeState::default();
        let app = crate::router::probe_router(state.clone());
        let task = tokio::spawn(serve_probes(listener, app, 64, HEADER_READ_TIMEOUT));
        Ok(Self { state, task })
    }
}
async fn serve_probes(listener: TcpListener, app: Router, limit: usize, header_timeout: Duration) {
    let slots = Arc::new(Semaphore::new(limit));
    let mut connections = JoinSet::new();
    loop {
        tokio::select! {
            biased;
            Some(_) = connections.join_next(), if !connections.is_empty() => {}
            accepted = listener.accept() => {
                let Ok((tcp, _)) = accepted else {
                    tokio::time::sleep(ACCEPT_ERROR_BACKOFF).await;
                    continue;
                };
                let Ok(permit) = slots.clone().try_acquire_owned() else { continue };
                let service = TowerToHyperService::new(app.clone());
                connections.spawn(async move {
                    let _permit = permit;
                    let _ = http1::Builder::new()
                        .timer(TokioTimer::new())
                        .header_read_timeout(header_timeout)
                        .keep_alive(false)
                        .serve_connection(TokioIo::new(tcp), service)
                        .await;
                });
            }
        }
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::test_support::offline_state;
    use ballast_core::BackendKind;
    use hyper_util::rt::TokioExecutor;
    use tower::ServiceExt;
    type TestResult = Result<(), Box<dyn std::error::Error>>;
    #[tokio::test]
    async fn probes_limit_connections_and_expire_idle_headers() -> TestResult {
        use tokio::io::AsyncReadExt;
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let app = crate::router::probe_router(ProbeState::default());
        let task = tokio::spawn(serve_probes(listener, app, 1, Duration::from_millis(500)));
        let mut idle = TcpStream::connect(addr).await?;
        let mut excess = TcpStream::connect(addr).await?;
        let mut byte = [0];
        assert_eq!(
            timeout(Duration::from_millis(250), excess.read(&mut byte)).await??,
            0
        );
        assert_eq!(
            timeout(Duration::from_secs(2), idle.read(&mut byte)).await??,
            0
        );
        task.abort();
        Ok(())
    }

    #[tokio::test]
    async fn detached_receipts_share_the_drain_budget() -> TestResult {
        let (state, _, _dir) = offline_state(BackendKind::Vllm, |cfg| {
            cfg.shutdown_drain_secs = 10;
        })?;
        let pending = state.begin_pending_receipt();
        let mut tasks = JoinSet::new();
        let drain = drain_connections(&state, &mut tasks);
        tokio::pin!(drain);
        assert!(timeout(Duration::from_millis(5100), &mut drain)
            .await
            .is_err());
        drop(pending);
        timeout(Duration::from_secs(1), drain).await??;
        Ok(())
    }

    #[tokio::test]
    async fn forced_drain_waits_for_pending_receipts() -> TestResult {
        let (state, _, _dir) = offline_state(BackendKind::Vllm, |cfg| cfg.shutdown_drain_secs = 1)?;
        let pending = state.begin_pending_receipt();
        let mut tasks = JoinSet::new();
        tasks.spawn(std::future::pending());
        let drain = drain_connections(&state, &mut tasks);
        tokio::pin!(drain);
        assert!(timeout(Duration::from_millis(1250), &mut drain)
            .await
            .is_err());
        assert!(state.interrupted.load(std::sync::atomic::Ordering::Acquire));
        drop(pending);
        timeout(Duration::from_secs(1), drain).await??;
        Ok(())
    }

    async fn h2_client(
        addr: std::net::SocketAddr,
    ) -> Result<tokio_rustls::client::TlsStream<TcpStream>, Box<dyn std::error::Error>> {
        use tokio_rustls::{rustls, TlsConnector};
        let mut roots = rustls::RootCertStore::empty();
        let pem = include_bytes!("../../ballast-crypto/tests/fixtures/test-ca-cert.pem");
        for cert in rustls_pemfile::certs(&mut pem.as_slice()) {
            roots.add(cert?)?;
        }
        let mut client = rustls::ClientConfig::builder_with_provider(Arc::new(
            rustls::crypto::aws_lc_rs::default_provider(),
        ))
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_root_certificates(roots)
        .with_no_client_auth();
        client.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
        let tls = TlsConnector::from(Arc::new(client))
            .connect("localhost".try_into()?, TcpStream::connect(addr).await?)
            .await?;
        assert_eq!(tls.get_ref().1.alpn_protocol(), Some(b"h2".as_slice()));
        Ok(tls)
    }

    #[tokio::test]
    async fn idle_deadline_restarts_after_last_stream_finishes() -> TestResult {
        use hyper::rt::Executor;
        let (active, changes) = watch::channel(0);
        let executor = StreamExecutor(active);
        let (finish, done) = tokio::sync::oneshot::channel();
        let idle = wait_for_idle(changes, Duration::from_millis(100));
        tokio::pin!(idle);
        assert!(timeout(Duration::from_millis(20), &mut idle).await.is_err());
        executor.execute(async move {
            let _ = done.await;
        });
        assert!(timeout(Duration::from_millis(150), &mut idle)
            .await
            .is_err());
        finish.send(()).map_err(|()| "stream stopped")?;
        assert!(timeout(Duration::from_millis(50), &mut idle).await.is_err());
        timeout(Duration::from_secs(1), idle).await?;
        Ok(())
    }

    #[tokio::test]
    async fn audit_idle_h2_connection_expires() -> TestResult {
        let (state, _, _dir) = offline_state(BackendKind::Vllm, |cfg| cfg.http2 = true)?;
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let client = tokio::spawn(async move { h2_client(addr).await.map_err(|_| "tls") });
        let (tcp, _) = listener.accept().await?;
        let slot = Arc::new(Semaphore::new(1)).acquire_owned().await?;
        let server = tokio::spawn(serve_connection(
            TlsAcceptor::from(state.tls_config()),
            tcp,
            Router::new(),
            slot,
            Some(Duration::from_millis(500)),
            state.shutdown.subscribe(),
            state.clone(),
        ));
        let tls = client.await??;
        let (sender, conn) = hyper::client::conn::http2::handshake::<
            _,
            _,
            http_body_util::Empty<bytes::Bytes>,
        >(TokioExecutor::new(), TokioIo::new(tls))
        .await?;
        let mut driver = tokio::spawn(conn);
        assert!(timeout(Duration::from_millis(100), &mut driver)
            .await
            .is_err());
        timeout(Duration::from_secs(2), driver).await???;
        assert!(sender.is_closed());
        timeout(Duration::from_secs(1), server).await??;
        Ok(())
    }

    #[tokio::test]
    async fn audit_forced_drain_waits_for_late_stream_receipt() -> TestResult {
        let (state, _, _dir) = offline_state(BackendKind::Vllm, |cfg| cfg.shutdown_drain_secs = 1)?;
        let permit = state.inflight.acquire().await?;
        let mut tasks = JoinSet::new();
        tasks.spawn(std::future::pending());
        let drain = drain_connections(&state, &mut tasks);
        tokio::pin!(drain);
        assert!(timeout(Duration::from_millis(1250), &mut drain)
            .await
            .is_err());
        assert!(state.interrupted.load(std::sync::atomic::Ordering::Acquire));
        let pending = state.begin_pending_receipt();
        drop(permit);
        assert!(timeout(Duration::from_millis(100), &mut drain)
            .await
            .is_err());
        drop(pending);
        timeout(Duration::from_secs(1), drain).await??;
        Ok(())
    }

    #[tokio::test]
    async fn active_h2_stream_drains_or_expires() -> TestResult {
        use std::sync::atomic::Ordering;
        for force in [false, true] {
            let (state, _, _dir) = offline_state(BackendKind::Vllm, |cfg| {
                cfg.http2 = true;
                cfg.max_concurrency = 1;
                cfg.shutdown_drain_secs = 1;
            })?;
            let entered = Arc::new(tokio::sync::Notify::new());
            let release = Arc::new(tokio::sync::Notify::new());
            let handler = {
                let entered = entered.clone();
                let release = release.clone();
                let state = state.clone();
                move || async move {
                    let _permit = state.inflight.acquire().await;
                    let _pending = state.begin_pending_receipt();
                    entered.notify_one();
                    release.notified().await;
                    "done"
                }
            };
            let app = Router::new().route("/", axum::routing::get(handler));
            let listener = TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let mut tasks = JoinSet::new();
            let slot = Arc::new(Semaphore::new(1)).acquire_owned().await?;
            let client = tokio::spawn(async move {
                let tls = h2_client(addr).await.map_err(|_| "tls")?;
                let (mut sender, conn) =
                    hyper::client::conn::http2::handshake(TokioExecutor::new(), TokioIo::new(tls))
                        .await
                        .map_err(|_| "handshake")?;
                tokio::spawn(conn);
                let req = hyper::Request::get("https://localhost/")
                    .body(http_body_util::Empty::<bytes::Bytes>::new())
                    .map_err(|_| "request")?;
                sender
                    .send_request(req)
                    .await
                    .map(|r| r.status())
                    .map_err(|_| "closed")
            });
            let (tcp, _) = listener.accept().await?;
            tasks.spawn(serve_connection(
                TlsAcceptor::from(state.tls_config()),
                tcp,
                app,
                slot,
                Some(H2_IDLE_TIMEOUT),
                state.shutdown.subscribe(),
                state.clone(),
            ));
            timeout(Duration::from_secs(3), entered.notified()).await?;
            state.shutdown.send_modify(|v| v.1 = true);
            let drain = drain_connections(&state, &mut tasks);
            tokio::pin!(drain);
            assert!(timeout(Duration::from_millis(50), &mut drain)
                .await
                .is_err());
            if !force {
                release.notify_one();
            }
            timeout(Duration::from_secs(3), drain).await??;
            let result = timeout(Duration::from_secs(2), client).await??;
            if force {
                assert!(result.is_err());
            } else {
                assert_eq!(result?, 200);
            }
            assert_eq!(state.interrupted.load(Ordering::Acquire), force);
            assert_eq!(state.pending_receipts.load(Ordering::Acquire), 0);
            assert_eq!(state.inflight.available_permits(), 1);
        }
        Ok(())
    }

    #[tokio::test]
    async fn rotated_client_trust_rejects_prior_h2_connections() -> TestResult {
        use http_body_util::BodyExt;
        let (mut state, _, _dir) = offline_state(BackendKind::Vllm, |cfg| cfg.http2 = true)?;
        // Epoch zero permits anonymous clients. The reload requires a client certificate.
        let ca = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../ballast-crypto/tests/fixtures/test-ca-cert.pem");
        Arc::get_mut(&mut state).ok_or("shared state")?.client_ca = Some(ca);
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let (stop, done) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(serve_tls(listener, state.clone(), async move {
            let _ = done.await;
        }));
        let tls = h2_client(addr).await?;
        let (mut sender, conn) =
            hyper::client::conn::http2::handshake(TokioExecutor::new(), TokioIo::new(tls)).await?;
        let task = tokio::spawn(conn);
        let request = || {
            hyper::Request::get("https://localhost/restriction-status")
                .body(http_body_util::Empty::<bytes::Bytes>::new())
        };
        let response = sender.send_request(request()?).await?;
        assert_eq!(response.status(), 200);
        response.into_body().collect().await?;
        state.reload_policy_and_tls()?;
        assert_eq!(
            state.tls_config().alpn_protocols,
            [b"h2".to_vec(), b"http/1.1".to_vec()]
        );
        timeout(Duration::from_secs(3), task).await???;
        assert!(sender.send_request(request()?).await.is_err());
        stop.send(()).map_err(|()| "shutdown")?;
        timeout(Duration::from_secs(3), server).await???;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn rotated_client_trust_rejects_prior_connections() -> TestResult {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("ca.pem");
        let link = dir.path().join("..data");
        std::fs::create_dir(dir.path().join("one"))?;
        std::fs::write(
            dir.path().join("one/ca.pem"),
            include_bytes!("../../ballast-crypto/tests/fixtures/test-ca-cert.pem"),
        )?;
        symlink("one", &link)?;
        symlink("..data/ca.pem", &path)?;
        let (state, _, _dir) = offline_state(BackendKind::Vllm, |cfg| {
            cfg.client_ca_file = Some(path);
            cfg.probe_listen = Some(([127, 0, 0, 1], 0).into());
        })?;
        let app = with_epoch(build_router(state.clone()), state.clone(), 0);
        state.reload_policy_and_tls()?;
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let response = rt.block_on(app.oneshot(
            axum::http::Request::post("/v1/responses").body(axum::body::Body::empty())?,
        ))?;
        assert_eq!(response.status(), 503);
        assert_eq!(response.headers()["connection"], "close");
        std::fs::remove_file(link)?;
        assert!(state.reload_policy_and_tls().is_err());
        assert_eq!(state.trust.read().map_err(|_| "trust")?.0, 1);
        Ok(())
    }
}
