// SPDX-License-Identifier: Apache-2.0

//! Opt-in `sovereign-local` backend process supervision for `ballast serve --spawn-bin`.
//!
//! The supervisor starts one local inference backend in its own process group, waits until the
//! backend binds the upstream endpoint and lists the configured model, serves the proxy, and tears
//! the whole process group down on every exit path.

use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::os::fd::OwnedFd;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::pin::pin;
use std::process::{ExitStatus, Stdio};
use std::sync::Arc;
use std::time::Duration;

use ballast_core::endpoint::{
    validate_endpoint, validate_endpoint_pre_spawn, BackendEndpoint, EndpointError,
};
use ballast_core::AssuranceTier;
use ballast_proxy::{
    serve_tls, verify_upstream_model, PendingProxyState, ProxyConfig, ProxyError, ProxyState,
};
use rustix::fs::{AtFlags, FlockOperation, Mode, OFlags};
use rustix::process::{Pid, Signal, WaitId, WaitIdOptions};
use tokio::net::{TcpListener, UnixStream};
use tokio::signal::unix::{signal, SignalKind};
use tokio::time::Instant;

/// Trusted fixed `PATH` given to every supervised backend.
pub const TRUSTED_PATH: &str = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";
/// Default `--spawn-ready-timeout-secs` value.
pub const DEFAULT_READY_TIMEOUT_SECS: u64 = 120;
/// Inclusive upper bound for `--spawn-ready-timeout-secs`.
pub const MAX_READY_TIMEOUT_SECS: u64 = 600;

const UDS_PLACEHOLDER: &str = "{BALLAST_UPSTREAM_UDS}";
const LOOPBACK_PLACEHOLDER: &str = "{BALLAST_UPSTREAM_LOOPBACK}";
const WEIGHTS_PLACEHOLDER: &str = "{BALLAST_WEIGHTS_DIR}";
const LORA_MODULES_PLACEHOLDER: &str = "{BALLAST_LORA_MODULES}";
const LOCK_FILE_NAME: &str = ".ballast-upstream.lock";
const READY_RETRY: Duration = Duration::from_millis(200);
const PROCESS_POLL: Duration = Duration::from_millis(50);
const BACKEND_GRACE: Duration = Duration::from_secs(5);
const RECEIPT_DRAIN: Duration = Duration::from_secs(2);
const SAFE_INHERITED_ENV: [&str; 3] = ["HOME", "TMPDIR", "LANG"];
const DENIED_ENV_EXACT: [&str; 6] = [
    "PATH",
    "GCONV_PATH",
    "IFS",
    "ENV",
    "BASH_ENV",
    "VLLM_ALLOW_RUNTIME_LORA_UPDATING",
];
const DENIED_ENV_PREFIX: [&str; 5] = ["LD_", "DYLD_", "PYTHON", "BALLAST_", "OAGS_"];

/// Errors raised by backend supervision. Messages are fixed and carry no untrusted input.
#[derive(Debug, thiserror::Error)]
pub enum SupervisorError {
    #[error("backend executable failed path or ownership validation")]
    InvalidExecutable,
    #[error("upstream socket path is invalid")]
    InvalidSocketPath,
    #[error("backend environment variable name is invalid")]
    InvalidEnvName,
    #[error("backend environment variable name is not permitted")]
    DeniedEnvName,
    #[error("backend argument placeholder has no configured upstream endpoint")]
    PlaceholderUnavailable,
    #[error("backend argument path is not valid UTF-8")]
    NonUtf8Path,
    #[error("backend readiness timeout is out of range")]
    InvalidTimeout,
    #[error("upstream socket lock is held by another Ballast instance")]
    LockHeld,
    #[error("upstream lock file is not a private regular file owned by this user")]
    UnsafeLockFile,
    #[error("upstream socket is in use by a live process")]
    LiveSocket,
    #[error("upstream socket path is not safe to create or replace")]
    UnsafeSocketPath,
    #[error("backend process could not be started")]
    Spawn,
    #[error("backend exited before becoming ready")]
    ExitedBeforeReady,
    #[error("backend exited unexpectedly while serving")]
    ExitedUnexpectedly,
    #[error("backend did not become ready before the readiness deadline")]
    ReadyTimeout,
    #[error("upstream endpoint rejected: {0}")]
    Endpoint(#[from] EndpointError),
    #[error("proxy startup failed: {0}")]
    Proxy(#[from] ProxyError),
    #[error("I/O failed: {0}")]
    Io(#[from] io::Error),
    #[error("system call failed: {0}")]
    Sys(#[from] rustix::io::Errno),
    #[error("internal supervisor state error")]
    Internal,
}

/// Validated `--spawn-*` configuration for one supervised backend.
#[derive(Debug, Clone)]
pub struct SpawnPlan {
    /// Absolute path to the backend executable.
    pub bin: PathBuf,
    /// Argument templates, with placeholders not yet substituted.
    pub args: Vec<String>,
    /// Parent environment variable names the backend may inherit.
    pub env_names: Vec<String>,
    /// Time allowed for the backend to become ready.
    pub ready_timeout: Duration,
}

/// Source of shutdown requests: real Unix signals in production, an injected channel in tests.
#[derive(Debug)]
pub enum ShutdownSignals {
    /// Registered `SIGINT` and `SIGTERM` streams.
    Unix {
        interrupt: tokio::signal::unix::Signal,
        terminate: tokio::signal::unix::Signal,
    },
    /// Test-only shutdown requests.
    #[cfg(test)]
    Injected(tokio::sync::mpsc::UnboundedReceiver<()>),
}

impl ShutdownSignals {
    /// Registers `SIGINT` and `SIGTERM` streams. Call before weight loading or spawning.
    ///
    /// # Errors
    /// Returns [`io::Error`] if the runtime cannot register either signal.
    pub fn register() -> io::Result<Self> {
        Ok(Self::Unix {
            interrupt: signal(SignalKind::interrupt())?,
            terminate: signal(SignalKind::terminate())?,
        })
    }

    /// Resolves when either shutdown signal arrives.
    pub async fn recv(&mut self) {
        match self {
            Self::Unix {
                interrupt,
                terminate,
            } => {
                tokio::select! {
                    _ = interrupt.recv() => {}
                    _ = terminate.recv() => {}
                }
            }
            #[cfg(test)]
            Self::Injected(receiver) => match receiver.recv().await {
                Some(()) => {}
                None => std::future::pending().await,
            },
        }
    }
}

/// Rejects a `--spawn-env` name that could alter the backend's loader, interpreter, or Ballast state.
///
/// # Errors
/// Returns [`SupervisorError::InvalidEnvName`] for empty or malformed names and
/// [`SupervisorError::DeniedEnvName`] for names on the deny list (case-insensitive).
pub fn validate_env_name(name: &str) -> Result<(), SupervisorError> {
    if name.is_empty() || name.contains('=') || name.contains('\0') {
        return Err(SupervisorError::InvalidEnvName);
    }
    let upper = name.to_ascii_uppercase();
    if DENIED_ENV_EXACT.contains(&upper.as_str())
        || DENIED_ENV_PREFIX
            .iter()
            .any(|prefix| upper.starts_with(prefix))
    {
        return Err(SupervisorError::DeniedEnvName);
    }
    Ok(())
}

/// Checks that every placeholder used in `templates` has a configured upstream endpoint.
///
/// # Errors
/// Returns [`SupervisorError::PlaceholderUnavailable`] when a UDS or loopback placeholder is used
/// without the matching `--upstream-*` value, or `{BALLAST_LORA_MODULES}` without `LoRA` adapters.
#[cfg(test)]
pub fn validate_placeholder_availability(
    templates: &[String],
    has_uds: bool,
    has_loopback: bool,
) -> Result<(), SupervisorError> {
    validate_placeholder_availability_with_lora(templates, has_uds, has_loopback, false)
}

/// Checks placeholder availability including `{BALLAST_LORA_MODULES}` when `LoRA` adapters are configured.
///
/// When `has_lora_adapters` is `true`, `{BALLAST_LORA_MODULES}` MUST appear as a standalone argument
/// and competing manual `--lora-modules` / `--lora-modules=...` flags are rejected so Ballast binds
/// the exact measured adapter directories to the supervised child process.
///
/// # Errors
/// Returns [`SupervisorError::PlaceholderUnavailable`] when any referenced placeholder is unavailable,
/// when `{BALLAST_LORA_MODULES}` is embedded in a larger argument or omitted while adapters are
/// configured, or when a competing manual `--lora-modules` flag is supplied.
pub fn validate_placeholder_availability_with_lora(
    templates: &[String],
    has_uds: bool,
    has_loopback: bool,
    has_lora_adapters: bool,
) -> Result<(), SupervisorError> {
    let uses_uds = templates.iter().any(|arg| arg.contains(UDS_PLACEHOLDER));
    let uses_loopback = templates
        .iter()
        .any(|arg| arg.contains(LOOPBACK_PLACEHOLDER));
    let mut standalone_lora_count = 0usize;
    for (idx, arg) in templates.iter().enumerate() {
        if arg == LORA_MODULES_PLACEHOLDER {
            standalone_lora_count = standalone_lora_count.saturating_add(1);
            continue;
        }
        if arg.contains(LORA_MODULES_PLACEHOLDER) {
            return Err(SupervisorError::PlaceholderUnavailable);
        }
        if has_lora_adapters
            && (arg.starts_with("--lora-modules=")
                || (arg == "--lora-modules"
                    && templates.get(idx.saturating_add(1)).map(String::as_str)
                        != Some(LORA_MODULES_PLACEHOLDER)))
        {
            return Err(SupervisorError::PlaceholderUnavailable);
        }
    }
    if (uses_uds && !has_uds)
        || (uses_loopback && !has_loopback)
        || (standalone_lora_count > 0 && !has_lora_adapters)
        || (has_lora_adapters && standalone_lora_count == 0)
    {
        return Err(SupervisorError::PlaceholderUnavailable);
    }
    Ok(())
}

/// Substitutes `{BALLAST_UPSTREAM_UDS}`, `{BALLAST_UPSTREAM_LOOPBACK}`, and `{BALLAST_WEIGHTS_DIR}`.
///
/// Substitution runs in a fixed order over each template. Unknown braces pass through unchanged.
///
/// # Errors
/// Returns [`SupervisorError::PlaceholderUnavailable`] when a referenced endpoint or `LoRA` module list
/// is absent, or [`SupervisorError::NonUtf8Path`] when a substituted path is not UTF-8.
#[cfg(test)]
pub fn expand_args(
    templates: &[String],
    uds: Option<&Path>,
    loopback: Option<SocketAddr>,
    weights_dir: &Path,
) -> Result<Vec<String>, SupervisorError> {
    expand_args_with_lora(templates, uds, loopback, weights_dir, &[])
}

/// Substitutes `{BALLAST_UPSTREAM_UDS}`, `{BALLAST_UPSTREAM_LOOPBACK}`, `{BALLAST_WEIGHTS_DIR}`,
/// and standalone `{BALLAST_LORA_MODULES}` (expanded into one `<id>=<dir>` argument per adapter).
///
/// # Errors
/// Returns [`SupervisorError::PlaceholderUnavailable`] when a referenced endpoint or adapter list is
/// absent or `{BALLAST_LORA_MODULES}` is not standalone, or [`SupervisorError::NonUtf8Path`] when a
/// substituted path is not UTF-8.
pub fn expand_args_with_lora(
    templates: &[String],
    uds: Option<&Path>,
    loopback: Option<SocketAddr>,
    weights_dir: &Path,
    lora_modules: &[(String, PathBuf)],
) -> Result<Vec<String>, SupervisorError> {
    let weights = weights_dir.to_str().ok_or(SupervisorError::NonUtf8Path)?;
    let mut lora_args = Vec::with_capacity(lora_modules.len());
    for (id, dir) in lora_modules {
        let dir_str = dir.to_str().ok_or(SupervisorError::NonUtf8Path)?;
        lora_args.push(format!("{id}={dir_str}"));
    }
    let mut expanded = Vec::with_capacity(templates.len().saturating_add(lora_args.len()));
    for template in templates {
        if template == LORA_MODULES_PLACEHOLDER {
            if lora_args.is_empty() {
                return Err(SupervisorError::PlaceholderUnavailable);
            }
            expanded.extend(lora_args.iter().cloned());
            continue;
        }
        if template.contains(LORA_MODULES_PLACEHOLDER) {
            return Err(SupervisorError::PlaceholderUnavailable);
        }
        let mut value = template.clone();
        if value.contains(UDS_PLACEHOLDER) {
            let path = uds.ok_or(SupervisorError::PlaceholderUnavailable)?;
            let text = path.to_str().ok_or(SupervisorError::NonUtf8Path)?;
            value = value.replace(UDS_PLACEHOLDER, text);
        }
        if value.contains(LOOPBACK_PLACEHOLDER) {
            let addr = loopback.ok_or(SupervisorError::PlaceholderUnavailable)?;
            value = value.replace(LOOPBACK_PLACEHOLDER, &addr.to_string());
        }
        if value.contains(WEIGHTS_PLACEHOLDER) {
            value = value.replace(WEIGHTS_PLACEHOLDER, weights);
        }
        expanded.push(value);
    }
    Ok(expanded)
}

/// Builds the backend environment from nothing: fixed `PATH`, safe inherited variables, and the
/// allowlisted `--spawn-env` names. `lookup` reads the parent environment.
#[must_use]
pub fn build_child_env(
    names: &[String],
    lookup: &dyn Fn(&str) -> Option<OsString>,
) -> Vec<(OsString, OsString)> {
    let mut env: Vec<(OsString, OsString)> = vec![("PATH".into(), TRUSTED_PATH.into())];
    for key in SAFE_INHERITED_ENV
        .iter()
        .copied()
        .chain(names.iter().map(String::as_str))
    {
        if validate_env_name(key).is_err() {
            continue;
        }
        if let Some(value) = lookup(key) {
            env.retain(|(existing, _)| existing.as_os_str() != OsStr::new(key));
            env.push((key.into(), value));
        }
    }
    env
}

/// Opens the backend executable through a component-by-component `openat` walk that refuses
/// symlinks, and verifies every directory and the leaf file.
///
/// # Errors
/// Returns [`SupervisorError::InvalidExecutable`] for a relative path, a symlink component, a
/// wrong owner, group- or world-writable directories or file, a non-regular file, or a file that
/// is not executable.
pub fn verify_executable(bin: &Path) -> Result<OwnedFd, SupervisorError> {
    if !bin.is_absolute() {
        return Err(SupervisorError::InvalidExecutable);
    }
    let mut names: Vec<&OsStr> = Vec::new();
    for component in bin.components() {
        match component {
            Component::RootDir => {}
            Component::Normal(name) => names.push(name),
            _ => return Err(SupervisorError::InvalidExecutable),
        }
    }
    let (leaf, dirs) = names
        .split_last()
        .ok_or(SupervisorError::InvalidExecutable)?;
    let euid = rustix::process::geteuid().as_raw();
    let dir_flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::DIRECTORY | OFlags::CLOEXEC;

    let root = rustix::fs::open(
        "/",
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
    )?;
    check_directory(&root, euid, dirs.is_empty())?;
    let mut parent = root;
    let count = dirs.len();
    for (index, name) in dirs.iter().enumerate() {
        let child = rustix::fs::openat(&parent, *name, dir_flags, Mode::empty())?;
        check_directory(&child, euid, index.checked_add(1) == Some(count))?;
        parent = child;
    }
    // O_NONBLOCK lets a FIFO leaf open at once, so the fstat below refuses it instead of blocking.
    let leaf_fd = rustix::fs::openat(
        &parent,
        *leaf,
        OFlags::RDONLY | OFlags::NONBLOCK | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )?;
    check_executable(&leaf_fd, euid)?;
    Ok(leaf_fd)
}

fn check_directory(fd: &OwnedFd, euid: u32, immediate_parent: bool) -> Result<(), SupervisorError> {
    let meta = File::from(fd.try_clone()?).metadata()?;
    let mode = meta.mode() & 0o7777;
    let owner_ok = meta.uid() == 0 || meta.uid() == euid;
    let perms_ok = if immediate_parent {
        (mode & 0o022) == 0
    } else {
        (mode & 0o022) == 0 || (mode & 0o1000) != 0
    };
    if meta.is_dir() && owner_ok && perms_ok {
        Ok(())
    } else {
        Err(SupervisorError::InvalidExecutable)
    }
}

fn check_executable(fd: &OwnedFd, euid: u32) -> Result<(), SupervisorError> {
    let meta = File::from(fd.try_clone()?).metadata()?;
    let mode = meta.mode() & 0o7777;
    let owner_ok = meta.uid() == 0 || meta.uid() == euid;
    if meta.is_file() && owner_ok && (mode & 0o022) == 0 && (mode & 0o111) != 0 {
        Ok(())
    } else {
        Err(SupervisorError::InvalidExecutable)
    }
}

/// Takes the exclusive, non-blocking `flock` on `<socket-dir>/.ballast-upstream.lock`.
///
/// The lock file is opened with `O_NOFOLLOW | O_CLOEXEC`, so no spawned backend inherits it.
///
/// # Errors
/// Returns [`SupervisorError::LockHeld`] when another instance holds the lock.
pub fn acquire_upstream_lock(socket_path: &Path) -> Result<OwnedFd, SupervisorError> {
    let dir = socket_path
        .parent()
        .ok_or(SupervisorError::InvalidSocketPath)?;
    let dir_fd = rustix::fs::open(
        dir,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )?;
    let lock = rustix::fs::openat(
        &dir_fd,
        LOCK_FILE_NAME,
        OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::from_raw_mode(0o600),
    )?;
    check_lock_file(&lock, euid())?;
    match rustix::fs::flock(&lock, FlockOperation::NonBlockingLockExclusive) {
        Ok(()) => Ok(lock),
        Err(err) if err == rustix::io::Errno::WOULDBLOCK => Err(SupervisorError::LockHeld),
        Err(err) => Err(err.into()),
    }
}

/// Requires the lock file to be a regular file owned by the effective UID with no group or world bits.
fn check_lock_file(fd: &OwnedFd, euid: u32) -> Result<(), SupervisorError> {
    let meta = File::from(fd.try_clone()?).metadata()?;
    // Six zero trailing bits mean no group or world permission bits are set.
    if meta.is_file() && meta.uid() == euid && meta.mode().trailing_zeros() >= 6 {
        Ok(())
    } else {
        Err(SupervisorError::UnsafeLockFile)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SocketIdentity {
    dev: u64,
    ino: u64,
}

fn euid() -> u32 {
    rustix::process::geteuid().as_raw()
}

/// Opens the parent directory of `path` and returns it with the leaf name.
///
/// The directory must be a real directory owned by the effective UID with mode `0o700`. Socket
/// calls below run relative to this descriptor, so a swapped parent path cannot redirect them.
fn open_socket_parent(path: &Path) -> Result<(OwnedFd, &OsStr), SupervisorError> {
    let parent = path.parent().ok_or(SupervisorError::InvalidSocketPath)?;
    let name = path.file_name().ok_or(SupervisorError::InvalidSocketPath)?;
    let dir = rustix::fs::open(
        parent,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )?;
    let meta = File::from(dir.try_clone()?).metadata()?;
    if !meta.is_dir() || meta.uid() != euid() || (meta.mode() & 0o7777) != 0o700 {
        return Err(SupervisorError::UnsafeSocketPath);
    }
    Ok((dir, name))
}

/// Returns the identity of a leaf that is a non-symlink Unix socket owned by the effective UID.
#[allow(
    clippy::useless_conversion,
    reason = "st_dev is i32 on Apple targets and u64 on Linux"
)]
fn owned_socket_identity(dir: &OwnedFd, name: &OsStr) -> Option<SocketIdentity> {
    let stat = rustix::fs::statat(dir, name, AtFlags::SYMLINK_NOFOLLOW).ok()?;
    if !rustix::fs::FileType::from_raw_mode(stat.st_mode).is_socket() || stat.st_uid != euid() {
        return None;
    }
    Some(SocketIdentity {
        dev: u64::try_from(stat.st_dev).ok()?,
        ino: stat.st_ino,
    })
}

/// Returns the socket identity at `path`, checked through its parent descriptor.
fn socket_identity(path: &Path) -> Result<SocketIdentity, SupervisorError> {
    let (dir, name) = open_socket_parent(path)?;
    owned_socket_identity(&dir, name).ok_or(SupervisorError::UnsafeSocketPath)
}

/// Removes a leftover socket only when a live listener is absent.
///
/// # Errors
/// Returns [`SupervisorError::LiveSocket`] when a listener accepts a connection, and
/// [`SupervisorError::UnsafeSocketPath`] for symlinks, non-sockets, foreign owners, or any other
/// connect failure.
pub async fn clear_stale_socket(path: &Path) -> Result<(), SupervisorError> {
    let (dir, name) = open_socket_parent(path)?;
    match rustix::fs::statat(&dir, name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(_) => {}
        Err(err) if err == rustix::io::Errno::NOENT => return Ok(()),
        Err(err) => return Err(err.into()),
    }
    let before = owned_socket_identity(&dir, name).ok_or(SupervisorError::UnsafeSocketPath)?;
    match UnixStream::connect(path).await {
        Ok(stream) => {
            drop(stream);
            Err(SupervisorError::LiveSocket)
        }
        Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => {
            if owned_socket_identity(&dir, name) == Some(before) {
                rustix::fs::unlinkat(&dir, name, AtFlags::empty())?;
                Ok(())
            } else {
                Err(SupervisorError::UnsafeSocketPath)
            }
        }
        Err(_) => Err(SupervisorError::UnsafeSocketPath),
    }
}

/// Tightens a backend-created `0o700` socket to `0o600` after the identity checks pass.
///
/// Linux `fchmodat` cannot refuse symlinks, so the `statat` check on the same parent descriptor
/// runs first. The parent is `0o700` and owned by the effective UID, so no other user can swap the leaf.
fn tighten_socket_mode(path: &Path) -> Result<(), SupervisorError> {
    let (dir, name) = open_socket_parent(path)?;
    let stat = match rustix::fs::statat(&dir, name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(stat) => stat,
        Err(err) if err == rustix::io::Errno::NOENT => return Ok(()),
        Err(_) => return Err(SupervisorError::UnsafeSocketPath),
    };
    if !rustix::fs::FileType::from_raw_mode(stat.st_mode).is_socket() || stat.st_uid != euid() {
        return Err(SupervisorError::UnsafeSocketPath);
    }
    let mode = stat.st_mode & 0o777;
    // The low six bits hold the group and world permissions. Six zero trailing bits clear both.
    if mode.trailing_zeros() >= 6 && mode != 0o600 {
        rustix::fs::chmodat(&dir, name, Mode::from_raw_mode(0o600), AtFlags::empty())?;
    }
    Ok(())
}

/// Unlinks the socket through its parent descriptor when its identity is unchanged.
fn remove_socket_if_unchanged(path: &Path, identity: SocketIdentity) {
    let (dir, name) = match open_socket_parent(path) {
        Ok(parent) => parent,
        Err(err) => {
            tracing::warn!(error = %err, "upstream socket parent changed during shutdown");
            return;
        }
    };
    if owned_socket_identity(&dir, name) == Some(identity) {
        if let Err(err) = rustix::fs::unlinkat(&dir, name, AtFlags::empty()) {
            tracing::warn!(error = %err, "failed to remove upstream socket during shutdown");
        }
    }
}

/// Restricts new file modes to owner-only for the supervisor lifetime and restores on drop.
struct UmaskGuard(Mode);

impl UmaskGuard {
    fn restrict() -> Self {
        Self(rustix::process::umask(Mode::from_raw_mode(0o077)))
    }
}

impl Drop for UmaskGuard {
    fn drop(&mut self) {
        let _previous = rustix::process::umask(self.0);
    }
}

/// Supervised backend leader, which leads its own process group.
struct Backend {
    child: tokio::process::Child,
    pgid: Pid,
}

impl Backend {
    fn spawn(
        executable: OwnedFd,
        bin: &Path,
        argv: &[String],
        env: &[(OsString, OsString)],
    ) -> Result<Self, SupervisorError> {
        let program = exec_program(&executable, bin)?;
        let mut command = tokio::process::Command::new(&program);
        command
            .args(argv)
            .env_clear()
            .envs(
                env.iter()
                    .map(|(key, value)| (key.as_os_str(), value.as_os_str())),
            )
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0)
            .kill_on_drop(true);
        let child = command.spawn().map_err(|_| SupervisorError::Spawn)?;
        drop(executable);
        let raw = child.id().ok_or(SupervisorError::Spawn)?;
        let leader = i32::try_from(raw).map_err(|_| SupervisorError::Spawn)?;
        let pgid = Pid::from_raw(leader).ok_or(SupervisorError::Spawn)?;
        tracing::info!("supervised backend started");
        Ok(Self { child, pgid })
    }

    /// Reports leader exit without reaping, so the process group id stays reserved.
    ///
    /// `EINTR` retries. Any other error is returned, so the caller never signals a group it cannot
    /// confirm is still owned by this supervisor.
    ///
    /// # Errors
    /// Returns [`SupervisorError::Sys`] when `waitid` fails for any reason other than `EINTR`,
    /// including `ECHILD` for a leader that is no longer a child of this process.
    fn leader_exited(&self) -> Result<bool, SupervisorError> {
        loop {
            let waited = rustix::process::waitid(
                WaitId::Pid(self.pgid),
                WaitIdOptions::EXITED | WaitIdOptions::NOWAIT | WaitIdOptions::NOHANG,
            );
            match waited {
                Ok(status) => return Ok(status.is_some()),
                Err(err) if err == rustix::io::Errno::INTR => {}
                Err(err) => return Err(err.into()),
            }
        }
    }

    /// Resolves when the leader exits, or returns the `waitid` error that prevents the check.
    async fn exited(&self) -> Result<(), SupervisorError> {
        while !self.leader_exited()? {
            tokio::time::sleep(PROCESS_POLL).await;
        }
        Ok(())
    }

    /// Sends `signal` to the process group. The leader state is read first, so no signal is sent
    /// when the state cannot be confirmed.
    ///
    /// `ESRCH` means the group is gone. On Apple targets `EPERM` also means that only zombie members
    /// remain, so it counts as sent once the leader is known to have exited.
    ///
    /// # Errors
    /// Returns [`SupervisorError::Sys`] for a leader-state error or any other `kill` error.
    fn signal_group(&self, signal: Signal) -> Result<(), SupervisorError> {
        let leader_exited = self.leader_exited()?;
        match rustix::process::kill_process_group(self.pgid, signal) {
            Ok(()) => Ok(()),
            Err(err) if err == rustix::io::Errno::SRCH => Ok(()),
            Err(err) if err == rustix::io::Errno::PERM && leader_exited => Ok(()),
            Err(err) => Err(err.into()),
        }
    }

    /// Sends `SIGTERM`, waits up to `grace` for leader exit, then `SIGKILL`s the group and reaps.
    ///
    /// # Errors
    /// Returns the first state or signal error. The group is still killed when only the `SIGTERM`
    /// send fails.
    async fn terminate(&mut self, grace: Duration) -> Result<(), SupervisorError> {
        if let Err(err) = self.signal_group(Signal::TERM) {
            self.kill_and_reap().await?;
            return Err(err);
        }
        let deadline = Instant::now()
            .checked_add(grace)
            .ok_or(SupervisorError::InvalidTimeout)?;
        while !self.leader_exited()? && Instant::now() < deadline {
            tokio::time::sleep(PROCESS_POLL).await;
        }
        self.kill_and_reap().await
    }

    /// Sends `SIGKILL` to the process group, then reaps the leader.
    ///
    /// # Errors
    /// Returns [`SupervisorError`] when the leader state, the `SIGKILL` send, or the reap fails.
    async fn kill_and_reap(&mut self) -> Result<(), SupervisorError> {
        self.signal_group(Signal::KILL)?;
        let _status: ExitStatus = self.child.wait().await?;
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn exec_program(executable: &OwnedFd, _bin: &Path) -> Result<PathBuf, SupervisorError> {
    use rustix::io::FdFlags;
    use std::os::fd::AsRawFd;

    rustix::io::fcntl_setfd(executable, FdFlags::empty())?;
    Ok(PathBuf::from(format!(
        "/proc/self/fd/{}",
        executable.as_raw_fd()
    )))
}

/// Re-walks the `openat` chain just before spawn and requires the file from the first walk.
#[cfg(not(target_os = "linux"))]
fn exec_program(executable: &OwnedFd, bin: &Path) -> Result<PathBuf, SupervisorError> {
    let fresh = verify_executable(bin)?;
    let before = File::from(executable.try_clone()?).metadata()?;
    let after = File::from(fresh).metadata()?;
    if before.dev() != after.dev() || before.ino() != after.ino() {
        return Err(SupervisorError::InvalidExecutable);
    }
    Ok(bin.to_path_buf())
}

/// Holds the backend and everything that must be released on teardown.
struct Session {
    backend: Backend,
    pending: Option<PendingProxyState>,
    ready: Option<ProxyState>,
    socket: Option<(PathBuf, SocketIdentity)>,
}

impl Session {
    /// Unlinks the socket if its identity still matches, then wipes RAM weights.
    fn release(&mut self) {
        if let Some((path, identity)) = self.socket.take() {
            remove_socket_if_unchanged(&path, identity);
        }
        if let Some(pending) = self.pending.take() {
            pending.wipe_ram_weights();
        }
        if let Some(ready) = self.ready.take() {
            ready.wipe_ram_weights();
        }
    }
}

/// Reasons the readiness phase stops before the backend is ready.
enum Abort {
    Signal,
    LeaderExited,
    ReadyTimeout,
    Failed(SupervisorError),
}

/// Races one readiness step against shutdown, backend exit, and the readiness deadline.
async fn until_event<F: Future>(
    step: F,
    signals: &mut ShutdownSignals,
    backend: &Backend,
    deadline: Instant,
) -> Result<F::Output, Abort> {
    let mut step = pin!(step);
    tokio::select! {
        biased;
        () = signals.recv() => Err(Abort::Signal),
        exited = backend.exited() => Err(match exited {
            Ok(()) => Abort::LeaderExited,
            Err(err) => Abort::Failed(err),
        }),
        () = tokio::time::sleep_until(deadline) => Err(Abort::ReadyTimeout),
        output = &mut step => Ok(output),
    }
}

fn is_transient_upstream_failure(error: &ProxyError) -> bool {
    matches!(
        error,
        ProxyError::UpstreamModel(
            "upstream is unreachable"
                | "model list could not be read"
                | "upstream returned a non-200 status"
        )
    )
}

/// Applies the endpoint policy to the socket, if any, before finalizing.
fn endpoint_verdict(
    endpoint: &BackendEndpoint,
    tier: AssuranceTier,
    allow_loopback: bool,
) -> Result<(), SupervisorError> {
    if let BackendEndpoint::UnixSocket(path) = endpoint {
        tighten_socket_mode(path)?;
    }
    validate_endpoint(endpoint, tier, allow_loopback)?;
    Ok(())
}

async fn await_ready(
    session: &mut Session,
    signals: &mut ShutdownSignals,
    endpoint: &BackendEndpoint,
    tier: AssuranceTier,
    allow_loopback: bool,
    deadline: Instant,
) -> Result<(), Abort> {
    loop {
        if session.ready.is_none() {
            match endpoint_verdict(endpoint, tier, allow_loopback) {
                Ok(()) => finalize_pending(session, endpoint)?,
                Err(SupervisorError::Endpoint(EndpointError::SocketNotFound)) => {
                    until_event(
                        tokio::time::sleep(READY_RETRY),
                        signals,
                        &session.backend,
                        deadline,
                    )
                    .await?;
                }
                Err(err) => return Err(Abort::Failed(err)),
            }
        } else if let Some(state) = session.ready.as_ref() {
            match until_event(
                verify_upstream_model(state),
                signals,
                &session.backend,
                deadline,
            )
            .await?
            {
                Ok(()) => return Ok(()),
                Err(err) if is_transient_upstream_failure(&err) => {
                    until_event(
                        tokio::time::sleep(READY_RETRY),
                        signals,
                        &session.backend,
                        deadline,
                    )
                    .await?;
                }
                Err(err) => return Err(Abort::Failed(err.into())),
            }
        }
    }
}

/// Converts the pending state into a serve-ready state.
///
/// The socket identity is recorded before finalization, so teardown unlinks the socket after any
/// failure here. A state that fails exporter setup stays in the session, so teardown wipes it.
fn finalize_pending(session: &mut Session, endpoint: &BackendEndpoint) -> Result<(), Abort> {
    if let BackendEndpoint::UnixSocket(path) = endpoint {
        let identity = socket_identity(path).map_err(Abort::Failed)?;
        session.socket = Some((path.clone(), identity));
    }
    let pending = session
        .pending
        .take()
        .ok_or(Abort::Failed(SupervisorError::Internal))?;
    // `verify_and_finalize` consumes the pending state. Its own endpoint check repeats the policy
    // that `endpoint_verdict` already applied, so this failure needs a race with the socket.
    let mut ready = pending
        .verify_and_finalize()
        .map_err(|err| Abort::Failed(err.into()))?;
    if let Err(err) = ready.spawn_configured_exporters() {
        session.ready = Some(ready);
        return Err(Abort::Failed(err.into()));
    }
    session.ready = Some(ready);
    tracing::info!("supervised backend endpoint verified");
    Ok(())
}

/// Tears down the backend after a readiness-phase stop and maps the stop to a result.
async fn finish_before_serve(mut session: Session, abort: Abort) -> Result<(), SupervisorError> {
    let (outcome, reap) = match abort {
        Abort::Signal => {
            let reap = session.backend.terminate(BACKEND_GRACE).await;
            (Ok(()), reap)
        }
        Abort::LeaderExited => {
            let reap = session.backend.kill_and_reap().await;
            (Err(SupervisorError::ExitedBeforeReady), reap)
        }
        Abort::ReadyTimeout => {
            let reap = session.backend.terminate(BACKEND_GRACE).await;
            (Err(SupervisorError::ReadyTimeout), reap)
        }
        Abort::Failed(err) => {
            let reap = session.backend.terminate(BACKEND_GRACE).await;
            (Err(err), reap)
        }
    };
    session.release();
    outcome.and(reap)
}

enum ServeEnd {
    Server(Result<(), ProxyError>),
    Signal,
    Backend(Result<(), SupervisorError>),
}

/// Spawns the sequential `SIGHUP` configuration reloader task for a running [`ProxyState`].
pub(crate) fn spawn_sighup_reloader(
    state: Arc<ProxyState>,
    mut sighup: tokio::signal::unix::Signal,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while sighup.recv().await.is_some() {
            let state_for_reload = Arc::clone(&state);
            let result =
                tokio::task::spawn_blocking(move || state_for_reload.reload_policy_and_tls()).await;
            match result {
                Ok(Ok(generation)) => {
                    tracing::info!(
                        policy_generation = generation,
                        "configuration reloaded via SIGHUP"
                    );
                }
                Ok(Err(err)) => {
                    tracing::error!(
                        error_code = err.code(),
                        "configuration reload via SIGHUP rejected"
                    );
                }
                Err(_) => {
                    state.record_reload_worker_failure();
                    tracing::error!(
                        error_code = "reload_worker_failed",
                        "configuration reload task failed"
                    );
                }
            }
        }
    })
}

/// Serves until the server ends, a shutdown signal arrives, or the backend exits. Then tears down
/// in the required order: drain the server, drain receipts, kill the group, unlink, wipe.
async fn serve_phase(
    mut session: Session,
    signals: &mut ShutdownSignals,
    listener: TcpListener,
    sighup: tokio::signal::unix::Signal,
) -> Result<(), SupervisorError> {
    let Some(ready) = session.ready.take() else {
        return Box::pin(finish_before_serve(
            session,
            Abort::Failed(SupervisorError::Internal),
        ))
        .await;
    };
    let state = Arc::new(ready);
    let reload_handle = spawn_sighup_reloader(Arc::clone(&state), sighup);
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();

    let (server_result, backend_state) = {
        let mut serve = pin!(serve_tls(listener, Arc::clone(&state), async move {
            let _ = shutdown_rx.await;
        },));
        let first = tokio::select! {
            result = &mut serve => ServeEnd::Server(result),
            () = signals.recv() => ServeEnd::Signal,
            result = session.backend.exited() => ServeEnd::Backend(result),
        };
        let mut backend_state = None;
        let server_result = match first {
            ServeEnd::Server(result) => result,
            ServeEnd::Signal => {
                let _ = shutdown_tx.send(());
                serve.await
            }
            ServeEnd::Backend(result) => {
                backend_state = Some(result);
                let _ = shutdown_tx.send(());
                serve.await
            }
        };
        (server_result, backend_state)
    };
    reload_handle.abort();

    state.wait_pending_receipts(RECEIPT_DRAIN).await;
    let reap = session.backend.terminate(BACKEND_GRACE).await;
    if let Some((path, identity)) = session.socket.take() {
        remove_socket_if_unchanged(&path, identity);
    }
    state.wipe_ram_weights();
    drop(state);

    match backend_state {
        Some(Err(err)) => return Err(err),
        Some(Ok(())) => return Err(SupervisorError::ExitedUnexpectedly),
        None => {}
    }
    server_result?;
    reap
}

/// Reports whether a shutdown request has already arrived, without waiting for one.
async fn shutdown_requested(signals: &mut ShutdownSignals) -> bool {
    tokio::select! {
        biased;
        () = signals.recv() => true,
        () = std::future::ready(()) => false,
    }
}

/// Runs the supervised `sovereign-local` serve lifecycle.
///
/// Acquires the upstream lock when the endpoint is a Unix socket, clears stale sockets, starts the
/// backend in its own process group, waits for readiness, and serves until shutdown.
///
/// # Errors
/// Returns [`SupervisorError`] for executable, lock, socket, spawn, readiness, endpoint, or serve
/// failures. A shutdown signal during readiness or serving returns `Ok(())` after teardown.
pub async fn run_supervised_serve(
    cfg: ProxyConfig,
    plan: &SpawnPlan,
    listen: SocketAddr,
    signals: &mut ShutdownSignals,
    env_lookup: &dyn Fn(&str) -> Option<OsString>,
) -> Result<(), SupervisorError> {
    let sighup = signal(SignalKind::hangup())?;
    let endpoint = cfg.upstream.clone();
    let tier = cfg.assurance_tier;
    let allow_loopback = cfg.allow_loopback_upstream;
    validate_endpoint_pre_spawn(&endpoint, tier, allow_loopback)?;
    let executable = verify_executable(&plan.bin)?;

    let socket_path = match &endpoint {
        BackendEndpoint::UnixSocket(path) => Some(path.clone()),
        BackendEndpoint::LoopbackTcp(_) => None,
    };
    let loopback = match &endpoint {
        BackendEndpoint::LoopbackTcp(addr) => Some(*addr),
        BackendEndpoint::UnixSocket(_) => None,
    };
    let _lock = match &socket_path {
        Some(path) => {
            let lock = acquire_upstream_lock(path)?;
            clear_stale_socket(path).await?;
            Some(lock)
        }
        None => None,
    };
    let _umask = UmaskGuard::restrict();

    let pending = ProxyState::new_pending_upstream(cfg)?;
    let argv = expand_args_with_lora(
        &plan.args,
        socket_path.as_deref(),
        loopback,
        pending.weights_dir(),
        pending.lora_modules(),
    )?;
    let env = build_child_env(&plan.env_names, env_lookup);
    if shutdown_requested(signals).await {
        pending.wipe_ram_weights();
        return Ok(());
    }
    // The readiness clock starts at spawn, so weight loading does not use up the timeout.
    let deadline = Instant::now()
        .checked_add(plan.ready_timeout)
        .ok_or(SupervisorError::InvalidTimeout)?;
    let backend = Backend::spawn(executable, &plan.bin, &argv, &env)?;

    let mut session = Session {
        backend,
        pending: Some(pending),
        ready: None,
        socket: None,
    };
    if let Err(abort) = await_ready(
        &mut session,
        signals,
        &endpoint,
        tier,
        allow_loopback,
        deadline,
    )
    .await
    {
        return Box::pin(finish_before_serve(session, abort)).await;
    }
    let listener = match TcpListener::bind(listen).await {
        Ok(listener) => listener,
        Err(err) => {
            return Box::pin(finish_before_serve(session, Abort::Failed(err.into()))).await;
        }
    };
    Box::pin(serve_phase(session, signals, listener, sighup)).await
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod multi_lora_tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr};

    #[test]
    fn runtime_lora_updating_env_is_denied_and_lora_modules_placeholder_expands() {
        assert!(matches!(
            validate_env_name("VLLM_ALLOW_RUNTIME_LORA_UPDATING"),
            Err(SupervisorError::DeniedEnvName)
        ));
        assert!(matches!(
            validate_env_name("vllm_allow_runtime_lora_updating"),
            Err(SupervisorError::DeniedEnvName)
        ));

        let templates = vec![
            "--enable-lora".to_string(),
            "--lora-modules".to_string(),
            "{BALLAST_LORA_MODULES}".to_string(),
            "--model".to_string(),
            "{BALLAST_WEIGHTS_DIR}".to_string(),
        ];
        assert!(matches!(
            validate_placeholder_availability_with_lora(&templates, true, false, false),
            Err(SupervisorError::PlaceholderUnavailable)
        ));
        assert!(validate_placeholder_availability_with_lora(&templates, true, false, true).is_ok());

        let missing_placeholder = vec!["--model".to_string(), "{BALLAST_WEIGHTS_DIR}".to_string()];
        assert!(matches!(
            validate_placeholder_availability_with_lora(&missing_placeholder, true, false, true),
            Err(SupervisorError::PlaceholderUnavailable)
        ));
        let competing_flag = vec![
            "--lora-modules".to_string(),
            "lora-a=/other/dir".to_string(),
            "{BALLAST_LORA_MODULES}".to_string(),
        ];
        assert!(matches!(
            validate_placeholder_availability_with_lora(&competing_flag, true, false, true),
            Err(SupervisorError::PlaceholderUnavailable)
        ));

        let loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8000);
        assert!(matches!(
            expand_args_with_lora(&templates, None, Some(loopback), Path::new("/weights"), &[]),
            Err(SupervisorError::PlaceholderUnavailable)
        ));
        let expanded = expand_args_with_lora(
            &templates,
            None,
            Some(loopback),
            Path::new("/weights"),
            &[
                ("lora-a".to_string(), PathBuf::from("/ram/lora a")),
                ("lora-b".to_string(), PathBuf::from("/ram/lora-b")),
            ],
        );
        assert!(expanded.is_ok());
        if let Ok(args) = expanded {
            assert_eq!(
                args,
                vec![
                    "--enable-lora",
                    "--lora-modules",
                    "lora-a=/ram/lora a",
                    "lora-b=/ram/lora-b",
                    "--model",
                    "/weights",
                ]
            );
        }
    }
}
