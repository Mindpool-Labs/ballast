// SPDX-License-Identifier: Apache-2.0

//! Unix domain socket server for the `NvidiaCcSocketCollector` wire protocol.
//!
//! One connection collects at a time. The permit stays held until the transport returns, and
//! the transport returns only after its helper has exited and been reaped.

use std::fs::{self, File, Permissions};
use std::future::Future;
use std::io::ErrorKind;
use std::os::fd::OwnedFd;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ballast_core::schema::{
    parse_json_no_duplicate_keys, GpuAttestBatchResponseV1, GpuAttestRequestV1,
};
use rustix::fs::{fstat, openat, FlockOperation, Mode, OFlags};
use rustix::process::{geteuid, umask};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::signal::unix::{signal, SignalKind};
use tokio::sync::{oneshot, OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinSet;
use tokio::time::{sleep, timeout, timeout_at, Instant as TokioInstant};

use crate::error::{schema_code, CollectorError};
use crate::transport::{
    open_dir_path, GpuSpdmTransport, MAX_GPU_REQUEST_BYTES, MAX_GPU_RESPONSE_BYTES,
};

/// Total time allowed for one connection, inside the client's 5 s deadline.
pub const COLLECT_CONNECTION_DEADLINE: Duration = Duration::from_millis(4500);

const SOCKET_FILE: &str = "gpu-attest.sock";
const LOCK_FILE: &str = ".gpu-attest.lock";
/// Bounded probe of an existing socket. A stalled or full listener counts as live.
const CONNECT_PROBE: Duration = Duration::from_millis(100);
/// Time allowed for in-flight connections to finish after shutdown starts.
const SHUTDOWN_DRAIN: Duration = Duration::from_secs(5);

/// Serves the collector socket until `SIGINT` or `SIGTERM`.
///
/// The signal streams register before any lock or socket work starts.
///
/// # Errors
/// Returns [`CollectorError`] when the directory, lock, or socket fails a check, or when a
/// signal handler cannot be registered.
pub async fn serve_uds(
    socket_dir: &Path,
    transport: Arc<dyn GpuSpdmTransport>,
) -> Result<(), CollectorError> {
    let mut interrupt =
        signal(SignalKind::interrupt()).map_err(|_| CollectorError::Io("signal_register"))?;
    let mut terminate =
        signal(SignalKind::terminate()).map_err(|_| CollectorError::Io("signal_register"))?;
    let shutdown = async move {
        tokio::select! {
            _ = interrupt.recv() => {}
            _ = terminate.recv() => {}
        }
    };
    serve_uds_with_shutdown(socket_dir, transport, shutdown).await
}

/// Serves the collector socket until `shutdown` resolves.
///
/// # Errors
/// Returns [`CollectorError`] when the directory, lock, or socket fails a check.
pub async fn serve_uds_with_shutdown<F>(
    socket_dir: &Path,
    transport: Arc<dyn GpuSpdmTransport>,
    shutdown: F,
) -> Result<(), CollectorError>
where
    F: Future<Output = ()>,
{
    serve_inner(socket_dir, transport, shutdown, COLLECT_CONNECTION_DEADLINE).await
}

async fn serve_inner<F>(
    socket_dir: &Path,
    transport: Arc<dyn GpuSpdmTransport>,
    shutdown: F,
    connection_deadline: Duration,
) -> Result<(), CollectorError>
where
    F: Future<Output = ()>,
{
    let euid = geteuid().as_raw();
    let (dir, _stat) = open_dir_path(socket_dir, false)?;
    validate_socket_dir_mode(&dir, euid)?;
    let lock = acquire_lock(&dir, euid)?;
    let socket_path = socket_dir.join(SOCKET_FILE);
    prepare_socket_path(&socket_path, euid).await?;
    let (listener, guard) = bind_socket(&socket_path, euid)?;

    let semaphore = Arc::new(Semaphore::new(1));
    let mut connections: JoinSet<()> = JoinSet::new();
    tokio::pin!(shutdown);
    loop {
        tokio::select! {
            biased;
            () = &mut shutdown => break,
            accepted = listener.accept() => match accepted {
                Ok((stream, _)) => {
                    connections.spawn(handle_connection(
                        stream,
                        Arc::clone(&transport),
                        Arc::clone(&semaphore),
                        euid,
                        connection_deadline,
                    ));
                }
                Err(_) => sleep(Duration::from_millis(50)).await,
            },
            Some(_) = connections.join_next(), if !connections.is_empty() => {}
        }
    }
    drop(listener);
    if timeout(SHUTDOWN_DRAIN, async {
        while connections.join_next().await.is_some() {}
    })
    .await
    .is_err()
    {
        connections.abort_all();
    }
    // A detached collection holds the only permit until its helper is reaped. Taking the permit
    // here waits for that. No new collection can start while this permit is held.
    let _quiesced = semaphore.acquire().await;
    drop(guard);
    drop(lock);
    Ok(())
}

/// Checks that the socket directory is exactly `0o700` and owned by the effective uid.
fn validate_socket_dir_mode(dir: &OwnedFd, euid: u32) -> Result<(), CollectorError> {
    let stat = fstat(dir).map_err(|_| CollectorError::Io("fstat_socket_dir"))?;
    if stat.st_uid != euid {
        return Err(CollectorError::Insecure("socket_dir_owner"));
    }
    if stat.st_mode & 0o7777 != 0o700 {
        return Err(CollectorError::Insecure("socket_dir_mode"));
    }
    Ok(())
}

/// Takes an exclusive, non-blocking `flock` on the lock file in the socket directory.
fn acquire_lock(dir: &OwnedFd, euid: u32) -> Result<File, CollectorError> {
    let fd = openat(
        dir,
        LOCK_FILE,
        OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::from_raw_mode(0o600),
    )
    .map_err(|_| CollectorError::Insecure("lock_open"))?;
    let file = File::from(fd);
    let meta = file
        .metadata()
        .map_err(|_| CollectorError::Io("lock_stat"))?;
    if !meta.is_file() || meta.uid() != euid || meta.mode() & 0o077 != 0 {
        return Err(CollectorError::Insecure("lock_file"));
    }
    match rustix::fs::flock(&file, FlockOperation::NonBlockingLockExclusive) {
        Ok(()) => Ok(file),
        Err(err) if err.kind() == ErrorKind::WouldBlock => Err(CollectorError::AlreadyRunning),
        Err(_) => Err(CollectorError::Io("flock")),
    }
}

/// Returns `true` when `meta` is a non-symlink socket owned by `euid`.
fn is_owned_socket(meta: &fs::Metadata, euid: u32) -> bool {
    !meta.file_type().is_symlink() && meta.file_type().is_socket() && meta.uid() == euid
}

/// Removes a stale socket, or fails closed when the path is live or unsafe.
async fn prepare_socket_path(path: &Path, euid: u32) -> Result<(), CollectorError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
        Err(_) => return Err(CollectorError::Io("socket_stat")),
    };
    if !is_owned_socket(&meta, euid) {
        return Err(CollectorError::Insecure("socket_path"));
    }
    let identity = (meta.dev(), meta.ino());
    match timeout(CONNECT_PROBE, UnixStream::connect(path)).await {
        Ok(Ok(stream)) => {
            drop(stream);
            Err(CollectorError::AlreadyRunning)
        }
        Ok(Err(err)) if err.kind() == ErrorKind::ConnectionRefused => {
            let again = fs::symlink_metadata(path)
                .map_err(|_| CollectorError::Insecure("socket_recheck"))?;
            if !is_owned_socket(&again, euid) || (again.dev(), again.ino()) != identity {
                return Err(CollectorError::Insecure("socket_replaced"));
            }
            fs::remove_file(path).map_err(|_| CollectorError::Io("socket_unlink"))
        }
        _ => Err(CollectorError::AlreadyRunning),
    }
}

/// Unlinks the socket on drop, but only when the path still names the bound socket.
#[derive(Debug)]
struct SocketGuard {
    path: PathBuf,
    identity: (u64, u64),
    euid: u32,
}

impl Drop for SocketGuard {
    fn drop(&mut self) {
        if let Ok(meta) = fs::symlink_metadata(&self.path) {
            if is_owned_socket(&meta, self.euid) && (meta.dev(), meta.ino()) == self.identity {
                let _ = fs::remove_file(&self.path);
            }
        }
    }
}

/// Binds the socket with `umask(0o077)`, then sets mode `0o600` and records its identity.
fn bind_socket(path: &Path, euid: u32) -> Result<(UnixListener, SocketGuard), CollectorError> {
    let previous = umask(Mode::from_raw_mode(0o077));
    let bound = UnixListener::bind(path);
    umask(previous);
    let listener = bound.map_err(|_| CollectorError::Io("bind"))?;
    let meta = fs::symlink_metadata(path).map_err(|_| CollectorError::Io("bound_stat"))?;
    let guard = SocketGuard {
        path: path.to_path_buf(),
        identity: (meta.dev(), meta.ino()),
        euid,
    };
    fs::set_permissions(path, Permissions::from_mode(0o600))
        .map_err(|_| CollectorError::Io("socket_chmod"))?;
    Ok((listener, guard))
}

/// Returns `true` when the peer uid matches the server uid (`SO_PEERCRED` on Linux).
#[cfg(target_os = "linux")]
fn peer_is_same_uid(stream: &UnixStream, euid: u32) -> bool {
    rustix::net::sockopt::socket_peercred(stream).is_ok_and(|cred| cred.uid.as_raw() == euid)
}

#[cfg(not(target_os = "linux"))]
fn peer_is_same_uid(_stream: &UnixStream, _euid: u32) -> bool {
    true
}

async fn handle_connection(
    mut stream: UnixStream,
    transport: Arc<dyn GpuSpdmTransport>,
    semaphore: Arc<Semaphore>,
    euid: u32,
    connection_deadline: Duration,
) {
    if !peer_is_same_uid(&stream, euid) {
        return;
    }
    let Some(deadline) = Instant::now().checked_add(connection_deadline) else {
        return;
    };
    if let Err(err) = serve_one(&mut stream, &transport, &semaphore, deadline).await {
        tracing::warn!(error = %err, "gpu collector request ended without a response");
    }
    let _ = stream.shutdown().await;
}

async fn serve_one(
    stream: &mut UnixStream,
    transport: &Arc<dyn GpuSpdmTransport>,
    semaphore: &Arc<Semaphore>,
    deadline: Instant,
) -> Result<(), CollectorError> {
    let line = read_request_line(stream, deadline).await?;
    let nonce = decode_request(&line)?;
    let batch = collect_detached(Arc::clone(transport), semaphore, nonce, deadline).await?;
    write_response(stream, &batch, deadline).await
}

/// Reads up to the first `\n`, never waiting for EOF.
///
/// The frame may hold at most [`MAX_GPU_REQUEST_BYTES`] bytes including the newline. Bytes
/// that arrive after the newline in the same read reject the request.
async fn read_request_line(
    stream: &mut UnixStream,
    deadline: Instant,
) -> Result<Vec<u8>, CollectorError> {
    let mut frame: Vec<u8> = Vec::with_capacity(MAX_GPU_REQUEST_BYTES);
    let mut chunk = [0u8; MAX_GPU_REQUEST_BYTES];
    loop {
        let room = MAX_GPU_REQUEST_BYTES.saturating_sub(frame.len());
        if room == 0 {
            return Err(CollectorError::InvalidRequest("frame_too_large"));
        }
        let Some(destination) = chunk.get_mut(..room) else {
            return Err(CollectorError::Io("read_bounds"));
        };
        let read =
            match timeout_at(TokioInstant::from_std(deadline), stream.read(destination)).await {
                Err(_) => return Err(CollectorError::DeadlineExceeded),
                Ok(Err(_)) => return Err(CollectorError::Io("request_read")),
                Ok(Ok(count)) => count,
            };
        if read == 0 {
            return Err(CollectorError::InvalidRequest("frame_incomplete"));
        }
        let Some(received) = chunk.get(..read) else {
            return Err(CollectorError::Io("read_bounds"));
        };
        if let Some(newline) = received.iter().position(|byte| *byte == b'\n') {
            if newline.saturating_add(1) != read {
                return Err(CollectorError::InvalidRequest("trailing_bytes"));
            }
            frame.extend_from_slice(received.get(..newline).unwrap_or_default());
            return Ok(frame);
        }
        frame.extend_from_slice(received);
    }
}

/// Parses, validates, and decodes the request nonce into 32 bytes.
fn decode_request(line: &[u8]) -> Result<[u8; 32], CollectorError> {
    let request: GpuAttestRequestV1 = parse_json_no_duplicate_keys(line)
        .map_err(|err| CollectorError::InvalidRequest(schema_code(&err)))?;
    request
        .validate()
        .map_err(|err| CollectorError::InvalidRequest(schema_code(&err)))?;
    let bytes = hex::decode(&request.gpu_nonce_hex)
        .map_err(|_| CollectorError::InvalidRequest("nonce_hex"))?;
    <[u8; 32]>::try_from(bytes.as_slice())
        .map_err(|_| CollectorError::InvalidRequest("nonce_length"))
}

async fn acquire_permit(
    semaphore: &Arc<Semaphore>,
    deadline: Instant,
) -> Result<OwnedSemaphorePermit, CollectorError> {
    match timeout_at(
        TokioInstant::from_std(deadline),
        Arc::clone(semaphore).acquire_owned(),
    )
    .await
    {
        Ok(Ok(permit)) => Ok(permit),
        Ok(Err(_)) => Err(CollectorError::Io("semaphore_closed")),
        Err(_) => Err(CollectorError::DeadlineExceeded),
    }
}

/// Runs one collection in its own task and waits for the result only until `deadline`.
///
/// The spawned task owns the permit. It drops the permit only after the transport returns, and
/// the transport returns only after its helper has been reaped. A client that times out or
/// disconnects therefore does not free the permit early.
async fn collect_detached(
    transport: Arc<dyn GpuSpdmTransport>,
    semaphore: &Arc<Semaphore>,
    nonce: [u8; 32],
    deadline: Instant,
) -> Result<GpuAttestBatchResponseV1, CollectorError> {
    let permit = acquire_permit(semaphore, deadline).await?;
    let (result_tx, result_rx) = oneshot::channel();
    tokio::spawn(async move {
        let collected = transport.collect_batch(&nonce, deadline).await;
        drop(permit);
        // The client may have gone. The result is then dropped unread.
        let _ = result_tx.send(collected);
    });
    match timeout_at(TokioInstant::from_std(deadline), result_rx).await {
        Ok(Ok(result)) => result,
        Ok(Err(_)) => Err(CollectorError::Io("collection_task")),
        Err(_) => Err(CollectorError::DeadlineExceeded),
    }
}

async fn write_response(
    stream: &mut UnixStream,
    batch: &GpuAttestBatchResponseV1,
    deadline: Instant,
) -> Result<(), CollectorError> {
    batch
        .validate()
        .map_err(|err| CollectorError::HelperOutput(schema_code(&err)))?;
    let mut frame = serde_json::to_vec(batch).map_err(|_| CollectorError::Io("response_encode"))?;
    frame.push(b'\n');
    if frame.len() > MAX_GPU_RESPONSE_BYTES {
        return Err(CollectorError::HelperOutput("response_too_large"));
    }
    match timeout_at(TokioInstant::from_std(deadline), async {
        stream.write_all(&frame).await?;
        stream.flush().await?;
        stream.shutdown().await
    })
    .await
    {
        Ok(Ok(())) => Ok(()),
        Ok(Err(_)) => Err(CollectorError::Io("response_write")),
        Err(_) => Err(CollectorError::DeadlineExceeded),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::{symlink, PermissionsExt};
    use std::os::unix::net::UnixListener as StdUnixListener;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Duration;

    use ballast_core::schema::{GpuAttestBatchResponseV1, GPU_ATTEST_REQ_SCHEMA_VERSION};
    use tokio::sync::oneshot;
    use tokio::task::JoinHandle;

    use rustix::process::{test_kill_process, Pid};

    use super::*;
    use crate::transport::{sample_batch, CommandBridgeTransport, FixtureTransport};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    const SECRET: &str = "SECRET-MARKER-41c0de";
    const IO_TIMEOUT: Duration = Duration::from_secs(10);

    fn scratch() -> Result<(tempfile::TempDir, PathBuf), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let canonical = fs::canonicalize(dir.path())?;
        Ok((dir, canonical))
    }

    fn private_dir(base: &Path, name: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
        let dir = base.join(name);
        fs::create_dir(&dir)?;
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))?;
        Ok(dir)
    }

    fn request_line(nonce: u8) -> Vec<u8> {
        format!(
            "{{\"schema_version\":\"{GPU_ATTEST_REQ_SCHEMA_VERSION}\",\"gpu_nonce_hex\":\"{}\"}}\n",
            hex::encode([nonce; 32])
        )
        .into_bytes()
    }

    fn response_frame(
        batch: &GpuAttestBatchResponseV1,
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut frame = serde_json::to_vec(batch)?;
        frame.push(b'\n');
        Ok(frame)
    }

    /// A running server plus the sender that stops it.
    struct Running {
        handle: JoinHandle<Result<(), CollectorError>>,
        stop: oneshot::Sender<()>,
        socket: PathBuf,
    }

    impl Running {
        async fn stop(self) -> Result<(), CollectorError> {
            let _ = self.stop.send(());
            match timeout(IO_TIMEOUT, self.handle).await {
                Ok(Ok(result)) => result,
                _ => Err(CollectorError::Io("server_join")),
            }
        }
    }

    async fn start(
        dir: &Path,
        transport: Arc<dyn GpuSpdmTransport>,
        connection_deadline: Duration,
    ) -> Result<Running, Box<dyn std::error::Error>> {
        let (stop, stopped) = oneshot::channel::<()>();
        let owned = dir.to_path_buf();
        let socket = dir.join(SOCKET_FILE);
        let handle = tokio::spawn(async move {
            serve_inner(
                &owned,
                transport,
                async move {
                    let _ = stopped.await;
                },
                connection_deadline,
            )
            .await
        });
        // A stale socket file may already exist, so wait for a connect that the server accepts.
        for _ in 0..200 {
            if handle.is_finished() || UnixStream::connect(&socket).await.is_ok() {
                break;
            }
            sleep(Duration::from_millis(10)).await;
        }
        Ok(Running {
            handle,
            stop,
            socket,
        })
    }

    fn fixture(
        response: Result<GpuAttestBatchResponseV1, CollectorError>,
        delay_ms: u64,
    ) -> Arc<FixtureTransport> {
        Arc::new(FixtureTransport::new(
            response,
            Duration::from_millis(delay_ms),
        ))
    }

    /// Sends one frame, then reads until the server closes its write half.
    async fn exchange(socket: &Path, frame: &[u8]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut stream = UnixStream::connect(socket).await?;
        stream.write_all(frame).await?;
        let mut out = Vec::new();
        timeout(IO_TIMEOUT, stream.read_to_end(&mut out)).await??;
        Ok(out)
    }

    fn mode_of(path: &Path) -> Result<u32, Box<dyn std::error::Error>> {
        Ok(fs::metadata(path)?.permissions().mode() & 0o7777)
    }

    #[tokio::test]
    async fn socket_is_mode_0600_inside_a_0700_directory() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let running = start(
            &sock_dir,
            fixture(Ok(sample_batch()), 0),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await?;
        assert_eq!(mode_of(&running.socket)?, 0o600);
        assert_eq!(mode_of(&sock_dir)?, 0o700);
        let meta = fs::symlink_metadata(&running.socket)?;
        assert!(meta.file_type().is_socket());
        running.stop().await?;
        Ok(())
    }

    #[tokio::test]
    async fn symlink_socket_directory_is_rejected() -> TestResult {
        let (_dir, base) = scratch()?;
        let real = private_dir(&base, "real")?;
        let link = base.join("link");
        symlink(&real, &link)?;
        let result = serve_inner(
            &link,
            fixture(Ok(sample_batch()), 0),
            std::future::pending::<()>(),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await;
        assert!(matches!(result, Err(CollectorError::Insecure(_))));
        Ok(())
    }

    #[tokio::test]
    async fn permissive_socket_directory_is_rejected() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = base.join("open");
        fs::create_dir(&sock_dir)?;
        fs::set_permissions(&sock_dir, fs::Permissions::from_mode(0o755))?;
        let result = serve_inner(
            &sock_dir,
            fixture(Ok(sample_batch()), 0),
            std::future::pending::<()>(),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await;
        assert_eq!(
            result.err(),
            Some(CollectorError::Insecure("socket_dir_mode"))
        );
        Ok(())
    }

    #[tokio::test]
    async fn second_instance_fails_on_lock_contention() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let running = start(
            &sock_dir,
            fixture(Ok(sample_batch()), 0),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await?;
        let second = serve_inner(
            &sock_dir,
            fixture(Ok(sample_batch()), 0),
            std::future::pending::<()>(),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await;
        assert_eq!(second.err(), Some(CollectorError::AlreadyRunning));
        running.stop().await?;
        Ok(())
    }

    #[tokio::test]
    async fn stale_socket_is_replaced() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        drop(StdUnixListener::bind(sock_dir.join(SOCKET_FILE))?);
        let running = start(
            &sock_dir,
            fixture(Ok(sample_batch()), 0),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await?;
        let frame = exchange(&running.socket, &request_line(3)).await?;
        assert_eq!(frame, response_frame(&sample_batch())?);
        running.stop().await?;
        Ok(())
    }

    #[tokio::test]
    async fn live_socket_fails_closed() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let _live = StdUnixListener::bind(sock_dir.join(SOCKET_FILE))?;
        let result = serve_inner(
            &sock_dir,
            fixture(Ok(sample_batch()), 0),
            std::future::pending::<()>(),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await;
        assert_eq!(result.err(), Some(CollectorError::AlreadyRunning));
        Ok(())
    }

    #[tokio::test]
    async fn non_socket_and_symlink_socket_paths_are_rejected() -> TestResult {
        let (_dir, base) = scratch()?;
        let plain_dir = private_dir(&base, "plain")?;
        fs::write(plain_dir.join(SOCKET_FILE), b"not a socket")?;
        let plain = serve_inner(
            &plain_dir,
            fixture(Ok(sample_batch()), 0),
            std::future::pending::<()>(),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await;
        assert_eq!(plain.err(), Some(CollectorError::Insecure("socket_path")));

        let link_dir = private_dir(&base, "linked")?;
        let target = base.join("target");
        fs::write(&target, b"x")?;
        symlink(&target, link_dir.join(SOCKET_FILE))?;
        let linked = serve_inner(
            &link_dir,
            fixture(Ok(sample_batch()), 0),
            std::future::pending::<()>(),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await;
        assert_eq!(linked.err(), Some(CollectorError::Insecure("socket_path")));
        Ok(())
    }

    #[tokio::test]
    async fn request_without_eof_gets_response() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let running = start(
            &sock_dir,
            fixture(Ok(sample_batch()), 0),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await?;
        let frame = exchange(&running.socket, &request_line(9)).await?;
        assert_eq!(frame, response_frame(&sample_batch())?);
        running.stop().await?;
        Ok(())
    }

    #[tokio::test]
    async fn trailing_bytes_after_newline_are_rejected() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let running = start(
            &sock_dir,
            fixture(Ok(sample_batch()), 0),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await?;
        let mut frame = request_line(1);
        frame.extend_from_slice(b"extra");
        assert!(exchange(&running.socket, &frame).await?.is_empty());
        running.stop().await?;
        Ok(())
    }

    #[tokio::test]
    async fn frame_without_newline_is_rejected_at_eof() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let running = start(
            &sock_dir,
            fixture(Ok(sample_batch()), 0),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await?;
        let mut stream = UnixStream::connect(&running.socket).await?;
        stream.write_all(b"{\"schema_version\":\"x\"").await?;
        stream.shutdown().await?;
        let mut out = Vec::new();
        timeout(IO_TIMEOUT, stream.read_to_end(&mut out)).await??;
        assert!(out.is_empty());
        running.stop().await?;
        Ok(())
    }

    #[tokio::test]
    async fn oversized_frame_is_rejected() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let running = start(
            &sock_dir,
            fixture(Ok(sample_batch()), 0),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await?;
        let frame = vec![b'a'; MAX_GPU_REQUEST_BYTES];
        assert!(exchange(&running.socket, &frame).await?.is_empty());
        running.stop().await?;
        Ok(())
    }

    #[tokio::test]
    async fn wrong_schema_version_is_rejected() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let running = start(
            &sock_dir,
            fixture(Ok(sample_batch()), 0),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await?;
        let frame = format!(
            "{{\"schema_version\":\"wrong\",\"gpu_nonce_hex\":\"{}\"}}\n",
            hex::encode([2u8; 32])
        );
        assert!(exchange(&running.socket, frame.as_bytes())
            .await?
            .is_empty());
        running.stop().await?;
        Ok(())
    }

    #[tokio::test]
    async fn idle_client_is_closed_at_connection_deadline() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let running = start(
            &sock_dir,
            fixture(Ok(sample_batch()), 0),
            Duration::from_millis(300),
        )
        .await?;
        let started = Instant::now();
        let mut stream = UnixStream::connect(&running.socket).await?;
        let mut out = Vec::new();
        timeout(IO_TIMEOUT, stream.read_to_end(&mut out)).await??;
        assert!(out.is_empty());
        assert!(started.elapsed() < Duration::from_secs(5));
        running.stop().await?;
        Ok(())
    }

    #[tokio::test]
    async fn concurrent_clients_are_serialized_by_one_permit() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let transport = fixture(Ok(sample_batch()), 250);
        let running = start(&sock_dir, transport.clone(), COLLECT_CONNECTION_DEADLINE).await?;
        let frame_four = request_line(4);
        let frame_five = request_line(5);
        let (first, second) = tokio::join!(
            exchange(&running.socket, &frame_four),
            exchange(&running.socket, &frame_five),
        );
        let expected = response_frame(&sample_batch())?;
        assert_eq!(first?, expected);
        assert_eq!(second?, expected);
        assert_eq!(transport.peak(), 1);
        running.stop().await?;
        Ok(())
    }

    #[tokio::test]
    async fn transport_error_closes_without_response() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let transport = fixture(Err(CollectorError::HelperTimeout), 0);
        let running = start(&sock_dir, transport, COLLECT_CONNECTION_DEADLINE).await?;
        assert!(exchange(&running.socket, &request_line(6))
            .await?
            .is_empty());
        running.stop().await?;
        Ok(())
    }

    #[tokio::test]
    async fn shutdown_removes_the_bound_socket() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let running = start(
            &sock_dir,
            fixture(Ok(sample_batch()), 0),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await?;
        let socket = running.socket.clone();
        running.stop().await?;
        assert!(fs::symlink_metadata(&socket).is_err());
        Ok(())
    }

    /// Ignores `SIGTERM` so only the group `SIGKILL` ends it. Logs each leader pid to `$1`.
    /// Once `$2` exists it prints the response file `$3` and exits.
    const STUBBORN_HELPER: &str = "#!/bin/sh\necho $$ >> \"$1\"\nif [ -e \"$2\" ]; then cat \"$3\"; exit 0; fi\ntrap '' TERM\nsleep 30\n";

    /// Builds a real command-bridge transport over [`STUBBORN_HELPER`].
    fn stubborn_transport(
        base: &Path,
        ready: &Path,
    ) -> Result<(Arc<CommandBridgeTransport>, PathBuf), Box<dyn std::error::Error>> {
        let pids = base.join("pids.txt");
        let resp = base.join("resp.json");
        fs::write(&resp, serde_json::to_string(&sample_batch())?)?;
        let helper = base.join("helper");
        fs::write(&helper, STUBBORN_HELPER)?;
        fs::set_permissions(&helper, fs::Permissions::from_mode(0o755))?;
        let pin = {
            let mut file = fs::File::open(&helper)?;
            ballast_crypto::sha256_reader(&mut file)?
        };
        let args = vec![
            pids.to_string_lossy().into_owned(),
            ready.to_string_lossy().into_owned(),
            resp.to_string_lossy().into_owned(),
        ];
        let transport = CommandBridgeTransport::new(
            helper,
            pin,
            args,
            Vec::new(),
            Duration::from_millis(3000),
        )?;
        Ok((Arc::new(transport), pids))
    }

    /// Reads the leader pids that the stubborn helper logged, oldest first.
    fn logged_pids(path: &Path) -> Result<Vec<Pid>, Box<dyn std::error::Error>> {
        fs::read_to_string(path)?
            .lines()
            .map(|line| -> Result<Pid, Box<dyn std::error::Error>> {
                let raw: i32 = line.trim().parse()?;
                Pid::from_raw(raw).ok_or_else(|| "bad pid".into())
            })
            .collect()
    }

    #[tokio::test]
    async fn permit_outlives_a_timed_out_client_until_helper_is_reaped() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let ready = base.join("ready");
        let (transport, pids) = stubborn_transport(&base, &ready)?;
        let running = start(&sock_dir, transport, Duration::from_millis(1000)).await?;

        // The client gets no response and the connection closes at its deadline.
        let first = exchange(&running.socket, &request_line(1)).await?;
        assert!(first.is_empty());
        // The helper ignores SIGTERM and has a grace period before SIGKILL, so it still runs.
        let leader = *logged_pids(&pids)?.first().ok_or("no helper started")?;
        assert!(
            test_kill_process(leader).is_ok(),
            "helper must still run when the client is closed"
        );

        // A second helper would answer at once. It must not start before the first is reaped.
        fs::write(&ready, b"")?;
        let second = exchange(&running.socket, &request_line(2)).await?;
        assert_eq!(second, response_frame(&sample_batch())?);
        assert!(
            test_kill_process(leader).is_err(),
            "permit was released before the helper was reaped"
        );
        running.stop().await?;
        Ok(())
    }

    #[tokio::test]
    async fn shutdown_waits_for_in_flight_helper_to_be_reaped() -> TestResult {
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let ready = base.join("ready");
        let (transport, pids) = stubborn_transport(&base, &ready)?;
        let running = start(&sock_dir, transport, Duration::from_millis(1000)).await?;
        let socket = running.socket.clone();
        let client = tokio::spawn(async move {
            let _ = exchange(&socket, &request_line(3)).await;
        });
        // Stop only after the collection has started its helper.
        for _ in 0..200 {
            if logged_pids(&pids).is_ok_and(|found| !found.is_empty()) {
                break;
            }
            sleep(Duration::from_millis(10)).await;
        }
        let leader = *logged_pids(&pids)?.first().ok_or("no helper started")?;
        running.stop().await?;
        assert!(
            test_kill_process(leader).is_err(),
            "server returned before its helper was reaped"
        );
        client.await?;
        Ok(())
    }

    #[test]
    fn request_decoding_reports_static_codes_only() {
        let line = format!(
            "{{\"schema_version\":\"{SECRET}\",\"gpu_nonce_hex\":\"{}\"}}",
            hex::encode([0u8; 32])
        );
        let result = decode_request(line.as_bytes());
        assert!(matches!(result, Err(CollectorError::InvalidRequest(_))));
        let rendered = format!("{result:?}");
        assert!(!rendered.contains(SECRET));
    }

    #[test]
    fn request_decoding_accepts_a_valid_nonce() -> TestResult {
        let line = format!(
            "{{\"schema_version\":\"{GPU_ATTEST_REQ_SCHEMA_VERSION}\",\"gpu_nonce_hex\":\"{}\"}}",
            hex::encode([0xabu8; 32])
        );
        assert_eq!(decode_request(line.as_bytes())?, [0xabu8; 32]);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn nvidia_socket_collector_round_trip() -> TestResult {
        use ballast_attest::provider::{GpuEvidenceCollector, NvidiaCcSocketCollector};
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let running = start(
            &sock_dir,
            fixture(Ok(sample_batch()), 0),
            COLLECT_CONNECTION_DEADLINE,
        )
        .await?;
        let collected = tokio::task::spawn_blocking(move || -> Result<Vec<_>, String> {
            let collector =
                NvidiaCcSocketCollector::new(&sock_dir).map_err(|err| err.to_string())?;
            collector
                .collect_all(&[0x11u8; 32])
                .map_err(|err| err.to_string())
        })
        .await??;
        assert_eq!(collected, sample_batch().gpus);
        running.stop().await?;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn lock_descriptor_is_not_inherited_by_helper() -> TestResult {
        use crate::transport::CommandBridgeTransport;
        let (_dir, base) = scratch()?;
        let sock_dir = private_dir(&base, "sock")?;
        let fd_listing = base.join("fds.txt");
        let resp = base.join("resp.json");
        fs::write(&resp, serde_json::to_string(&sample_batch())?)?;
        let helper = base.join("helper");
        fs::write(
            &helper,
            "#!/bin/sh\nls -l /proc/$$/fd > \"$1\"\ncat \"$2\"\n",
        )?;
        fs::set_permissions(&helper, fs::Permissions::from_mode(0o755))?;
        let pin = {
            let mut file = fs::File::open(&helper)?;
            ballast_crypto::sha256_reader(&mut file)?
        };
        let transport = CommandBridgeTransport::new(
            helper,
            pin,
            vec![
                fd_listing.to_string_lossy().into_owned(),
                resp.to_string_lossy().into_owned(),
            ],
            Vec::new(),
            Duration::from_millis(3000),
        )?;
        let running = start(&sock_dir, Arc::new(transport), COLLECT_CONNECTION_DEADLINE).await?;
        let frame = exchange(&running.socket, &request_line(8)).await?;
        assert_eq!(frame, response_frame(&sample_batch())?);
        let listing = fs::read_to_string(&fd_listing)?;
        assert!(
            !listing.contains(LOCK_FILE),
            "lock descriptor leaked into helper"
        );
        running.stop().await?;
        Ok(())
    }
}
