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

/// Maximum time to wait for active connections to finish after shutdown is signaled.
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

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
    let acceptor = TlsAcceptor::from(state.tls_config());
    let app: Router = build_router(Arc::clone(&state));
    let slots = Arc::new(Semaphore::new(connection_slots(state.max_concurrency)));
    let mut tasks = JoinSet::new();
    tokio::pin!(shutdown);
    loop {
        tokio::select! {
            () = &mut shutdown => break,
            Some(_) = tasks.join_next(), if !tasks.is_empty() => {}
            accepted = listener.accept() => match accepted {
                Ok((tcp, _peer)) => match Arc::clone(&slots).try_acquire_owned() {
                    Ok(permit) => {
                        tasks.spawn(serve_connection(acceptor.clone(), tcp, app.clone(), permit));
                    }
                    Err(_) => drop(tcp),
                },
                Err(_) => tokio::time::sleep(ACCEPT_ERROR_BACKOFF).await,
            },
        }
    }
    let _ = timeout(SHUTDOWN_DRAIN_TIMEOUT, async {
        while tasks.join_next().await.is_some() {}
    })
    .await;
    tasks.abort_all();
    while tasks.join_next().await.is_some() {}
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
