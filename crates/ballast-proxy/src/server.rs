// SPDX-License-Identifier: Apache-2.0

//! TLS 1.3 listener: `tokio-rustls` accept, then HTTP/1.1 with fixed header and body deadlines.

use crate::router::build_router;
use crate::{ProxyError, ProxyState};
use axum::Router;
use hyper::server::conn::http1;
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::service::TowerToHyperService;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinSet;
use tokio::time::timeout;
use tokio_rustls::TlsAcceptor;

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
            let _ = timeout(state.health_grace, crate::verify_upstream_model(&state)).await;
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
                        let (epoch,config)=state.trust.read().map_err(|_|ProxyError::Internal("trust lock"))?.clone();
                        let service=with_epoch(app.clone(),state.clone(),epoch);
                        tasks.spawn(serve_connection(TlsAcceptor::from(config),tcp,service,permit));
                    }
                },
                Err(_) => tokio::time::sleep(ACCEPT_ERROR_BACKOFF).await,
            },
        }
    }
    state
        .draining
        .store(true, std::sync::atomic::Ordering::Release);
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
        // Settlement::drop registered the interrupted receipts before join completed.
        if timeout(Duration::from_secs(5), state.flush_pending_receipts())
            .await
            .is_err()
        {
            tracing::warn!("shutdown timed out waiting for terminal receipts");
        }
    }
    Ok(())
}

async fn serve_connection(
    acceptor: TlsAcceptor,
    tcp: TcpStream,
    app: Router,
    _slot: OwnedSemaphorePermit,
) {
    let Ok(Ok(tls)) = timeout(TLS_HANDSHAKE_TIMEOUT, acceptor.accept(tcp)).await else {
        tracing::debug!("TLS handshake did not complete; connection closed");
        return;
    };
    let mut builder = http1::Builder::new();
    builder.timer(TokioTimer::new());
    builder.header_read_timeout(HEADER_READ_TIMEOUT);
    let _ = builder
        .serve_connection(TokioIo::new(tls), TowerToHyperService::new(app))
        .await;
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
