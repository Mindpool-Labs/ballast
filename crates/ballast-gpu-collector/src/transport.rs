// SPDX-License-Identifier: Apache-2.0

//! GPU SPDM transports and the fail-closed `CommandBridgeTransport`.
//!
//! The bridge runs one pinned helper executable per request. The helper runs in its own
//! process group. Every exit path signals that group before the leader is reaped.

use std::ffi::OsStr;
use std::fmt;
use std::fs::File;
use std::io::ErrorKind;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::pin::Pin;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use ballast_core::schema::{
    parse_json_no_duplicate_keys, GpuAttestBatchResponseV1, GpuAttestRequestV1,
    GPU_ATTEST_REQ_SCHEMA_VERSION,
};
use ballast_crypto::{constant_time_eq, sha256_reader};
use rustix::fs::{fstat, open, openat, FileType, Mode, OFlags, Stat};
use rustix::io::Errno;
use rustix::process::{geteuid, kill_process_group, waitid, Pid, Signal, WaitId, WaitIdOptions};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{ChildStdin, ChildStdout};
use tokio::task::spawn_blocking;
use tokio::time::{sleep, timeout_at, Instant as TokioInstant};

use crate::error::{schema_code, CollectorError};

/// Fixed search path for helper processes. Never inherited from the parent environment.
pub const FIXED_HELPER_PATH: &str = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";
/// Smallest accepted helper timeout.
pub const HELPER_TIMEOUT_MIN: Duration = Duration::from_millis(100);
/// Largest accepted helper timeout.
pub const HELPER_TIMEOUT_MAX: Duration = Duration::from_millis(4000);
/// Default helper timeout.
pub const HELPER_TIMEOUT_DEFAULT: Duration = Duration::from_millis(3500);
/// Largest accepted client request frame, including its trailing newline.
pub const MAX_GPU_REQUEST_BYTES: usize = 1024;
/// Largest accepted response frame or helper stdout, including its trailing newline.
pub const MAX_GPU_RESPONSE_BYTES: usize = 1_048_576;

/// Time the helper group gets to exit after `SIGTERM` before `SIGKILL`.
const TERM_GRACE: Duration = Duration::from_millis(300);
/// Poll interval while watching the helper leader for exit.
const EXIT_POLL: Duration = Duration::from_millis(5);
/// Environment name prefixes that a helper may never inherit.
const DENIED_ENV_PREFIXES: [&str; 5] = ["LD_", "DYLD_", "PYTHON", "BALLAST_", "OAGS_"];
/// Exact environment names that a helper may never inherit.
const DENIED_ENV_NAMES: [&str; 5] = ["PATH", "GCONV_PATH", "IFS", "ENV", "BASH_ENV"];

/// Boxed future returned by [`GpuSpdmTransport::collect_batch`].
pub type BatchFuture<'a> = Pin<
    Box<
        dyn std::future::Future<Output = Result<GpuAttestBatchResponseV1, CollectorError>>
            + Send
            + 'a,
    >,
>;

/// Source of one GPU attestation batch bound to a fresh nonce.
pub trait GpuSpdmTransport: Send + Sync + fmt::Debug {
    /// Collects one batch bound to `gpu_nonce`, finishing no later than `deadline`.
    fn collect_batch<'a>(&'a self, gpu_nonce: &'a [u8; 32], deadline: Instant) -> BatchFuture<'a>;
}

/// Production transport that runs one pinned helper executable per request.
pub struct CommandBridgeTransport {
    helper_bin: PathBuf,
    helper_sha256: String,
    helper_args: Vec<String>,
    helper_env: Vec<String>,
    timeout: Duration,
}

impl fmt::Debug for CommandBridgeTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Helper arguments and environment names are operator input. They are never printed.
        f.debug_struct("CommandBridgeTransport")
            .field("helper_bin", &self.helper_bin)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

impl CommandBridgeTransport {
    /// Validates the helper configuration and verifies the helper executable once.
    ///
    /// `helper_bin` must be an absolute path whose parent directories pass the ownership and
    /// permission checks. `helper_sha256` must be 64 lowercase hex characters.
    ///
    /// # Errors
    /// Returns [`CollectorError::Config`] for malformed configuration,
    /// [`CollectorError::Insecure`] for an unsafe directory or non-regular leaf, and
    /// [`CollectorError::Helper`] for a non-executable helper or a digest mismatch.
    pub fn new(
        helper_bin: PathBuf,
        helper_sha256: String,
        helper_args: Vec<String>,
        helper_env: Vec<String>,
        timeout: Duration,
    ) -> Result<Self, CollectorError> {
        if !helper_bin.is_absolute() {
            return Err(CollectorError::Config("helper_bin_not_absolute"));
        }
        if !is_lower_sha256_hex(&helper_sha256) {
            return Err(CollectorError::Config("helper_sha256_format"));
        }
        if !(HELPER_TIMEOUT_MIN..=HELPER_TIMEOUT_MAX).contains(&timeout) {
            return Err(CollectorError::Config("helper_timeout_range"));
        }
        validate_env_names(&helper_env)?;
        let transport = Self {
            helper_bin,
            helper_sha256,
            helper_args,
            helper_env,
            timeout,
        };
        drop(verify_helper(
            &transport.helper_bin,
            &transport.helper_sha256,
        )?);
        Ok(transport)
    }

    pub(crate) fn helper_bin(&self) -> &Path {
        &self.helper_bin
    }

    pub(crate) fn helper_args(&self) -> &[String] {
        &self.helper_args
    }

    pub(crate) fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Spawns the helper from the verified file descriptor, then guards it at once.
    ///
    /// The guard takes ownership of the child before any pipe setup can fail.
    fn spawn_helper(&self, file: File, args: &[String]) -> Result<HelperGroup, CollectorError> {
        #[cfg(target_os = "linux")]
        let mut command = {
            use std::os::fd::AsRawFd;
            rustix::io::fcntl_setfd(&file, rustix::io::FdFlags::empty())
                .map_err(|_| CollectorError::Io("fd_flags"))?;
            Command::new(format!("/proc/self/fd/{}", file.as_raw_fd()))
        };
        #[cfg(not(target_os = "linux"))]
        let mut command = Command::new(&self.helper_bin);
        self.configure(&mut command, args);
        let spawned = command.spawn();
        drop(file);
        let child = spawned.map_err(|_| CollectorError::Helper("spawn_failed"))?;
        HelperGroup::new(child)
    }

    fn configure(&self, command: &mut Command, args: &[String]) {
        command
            .args(args)
            .env_clear()
            .env("PATH", FIXED_HELPER_PATH);
        for name in &self.helper_env {
            if let Some(value) = std::env::var_os(name) {
                command.env(name, value);
            }
        }
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .process_group(0);
    }

    /// Runs one helper exchange and returns its stdout after the helper is reaped.
    async fn run_helper(
        &self,
        file: File,
        request: &[u8],
        args: &[String],
        exchange_deadline: Instant,
    ) -> Result<Vec<u8>, CollectorError> {
        let mut group = self.spawn_helper(file, args)?;
        let exchanged = group.exchange(request, exchange_deadline).await;
        let reaped = group.finish().await;
        let stdout = exchanged?;
        let status = reaped?;
        if status.success() {
            Ok(stdout)
        } else {
            Err(CollectorError::HelperFailed)
        }
    }

    /// Verifies the pinned helper, runs it with `args` and `request` on stdin, and returns stdout.
    pub(crate) async fn run_raw_helper(
        &self,
        request: &[u8],
        args: &[String],
        deadline: Instant,
    ) -> Result<Vec<u8>, CollectorError> {
        let exchange_deadline = Instant::now()
            .checked_add(self.timeout)
            .map_or(deadline, |limit| limit.min(deadline));
        if Instant::now() >= exchange_deadline {
            return Err(CollectorError::DeadlineExceeded);
        }
        // Open and hash the helper off the async workers. The file is never reused after the
        // deadline check below, so a cancelled wait only drops the descriptor.
        let helper_bin = self.helper_bin.clone();
        let pin = self.helper_sha256.clone();
        let file = spawn_blocking(move || verify_helper(&helper_bin, &pin))
            .await
            .map_err(|_| CollectorError::Io("verify_join"))??;
        if Instant::now() >= exchange_deadline {
            return Err(CollectorError::DeadlineExceeded);
        }
        self.run_helper(file, request, args, exchange_deadline)
            .await
    }

    async fn collect_inner(
        &self,
        gpu_nonce: &[u8; 32],
        deadline: Instant,
    ) -> Result<GpuAttestBatchResponseV1, CollectorError> {
        let request = encode_request(gpu_nonce)?;
        let stdout = self
            .run_raw_helper(&request, &self.helper_args, deadline)
            .await?;
        parse_batch(&stdout)
    }
}

impl GpuSpdmTransport for CommandBridgeTransport {
    fn collect_batch<'a>(&'a self, gpu_nonce: &'a [u8; 32], deadline: Instant) -> BatchFuture<'a> {
        Box::pin(self.collect_inner(gpu_nonce, deadline))
    }
}

/// Owns one helper child and its process group.
///
/// The leader is never reaped while the group may still run. Dropping the guard while it still
/// owns the leader sends `SIGKILL` to the group and reaps the leader on a detached thread.
struct HelperGroup {
    child: Child,
    pgid: Pid,
    /// `true` while the leader is ours to signal and reap. `false` after reap or when the leader
    /// is no longer a child of this process.
    owned: bool,
}

/// What the leader looks like without reaping it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeaderState {
    /// The leader has not exited.
    Running,
    /// The leader exited and waits as a zombie. Its pid and group id stay reserved.
    Exited,
    /// The leader is not our child (`ECHILD`). Its group id is not ours to signal.
    Unowned,
}

impl HelperGroup {
    fn new(mut child: Child) -> Result<Self, CollectorError> {
        let Some(pgid) = i32::try_from(child.id()).ok().and_then(Pid::from_raw) else {
            let _ = child.kill();
            return Err(CollectorError::Helper("spawn_pid"));
        };
        Ok(Self {
            child,
            pgid,
            owned: true,
        })
    }

    /// Writes the request, reads the capped stdout, and waits for leader exit without reaping.
    async fn exchange(
        &mut self,
        request: &[u8],
        deadline: Instant,
    ) -> Result<Vec<u8>, CollectorError> {
        let pid = self.pgid;
        let (Some(stdin), Some(stdout)) = (self.child.stdin.take(), self.child.stdout.take())
        else {
            return Err(CollectorError::Io("pipe_missing"));
        };
        let stdin = ChildStdin::from_std(stdin).map_err(|_| CollectorError::Io("pipe_register"))?;
        let stdout =
            ChildStdout::from_std(stdout).map_err(|_| CollectorError::Io("pipe_register"))?;
        let body = async move {
            let mut stdin = stdin;
            write_request(&mut stdin, request).await?;
            drop(stdin);
            let buf = read_capped(stdout).await?;
            wait_for_exit(pid).await;
            Ok(buf)
        };
        match timeout_at(TokioInstant::from_std(deadline), body).await {
            Ok(result) => result,
            Err(_) => Err(CollectorError::HelperTimeout),
        }
    }

    /// Signals the group `SIGTERM`, then `SIGKILL`, and only then reaps the leader.
    ///
    /// When the leader is no longer ours, no signal goes to the group and the call fails.
    async fn finish(&mut self) -> Result<ExitStatus, CollectorError> {
        let pid = self.pgid;
        if probe_leader(pid) == LeaderState::Unowned {
            self.owned = false;
            return Err(CollectorError::Io("reap_unowned"));
        }
        let _ = kill_process_group(pid, Signal::TERM);
        let grace_end = Instant::now()
            .checked_add(TERM_GRACE)
            .unwrap_or_else(Instant::now);
        let mut state = probe_leader(pid);
        while state == LeaderState::Running && Instant::now() < grace_end {
            sleep(EXIT_POLL).await;
            state = probe_leader(pid);
        }
        if state == LeaderState::Unowned {
            self.owned = false;
            return Err(CollectorError::Io("reap_unowned"));
        }
        let _ = kill_process_group(pid, Signal::KILL);
        let status = self.wait_reaped().await?;
        self.owned = false;
        Ok(status)
    }

    /// Reaps the killed leader with non-blocking polls, so no async worker blocks.
    async fn wait_reaped(&mut self) -> Result<ExitStatus, CollectorError> {
        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => return Ok(status),
                Ok(None) => sleep(EXIT_POLL).await,
                Err(_) => return Err(CollectorError::Io("reap")),
            }
        }
    }
}

impl Drop for HelperGroup {
    fn drop(&mut self) {
        if !self.owned {
            return;
        }
        let pid = self.pgid;
        let _ = kill_process_group(pid, Signal::KILL);
        // The leader is still unreaped. A detached thread waits for it so it never lingers as a
        // zombie. The thread ends as soon as the killed leader exits.
        let _ = std::thread::Builder::new()
            .name("gpu-helper-reaper".to_string())
            .spawn(move || {
                let _ = waitid(WaitId::Pid(pid), WaitIdOptions::EXITED);
            });
    }
}

/// Reports the leader state without reaping it.
///
/// A zombie leader keeps its pid, and therefore the process group id, reserved. `EINTR` retries.
/// `ECHILD` reports [`LeaderState::Unowned`]. Any other error reports [`LeaderState::Running`],
/// so the caller keeps the group under control until its grace period ends.
fn probe_leader(pid: Pid) -> LeaderState {
    loop {
        match waitid(
            WaitId::Pid(pid),
            WaitIdOptions::EXITED | WaitIdOptions::NOWAIT | WaitIdOptions::NOHANG,
        ) {
            Ok(Some(_)) => return LeaderState::Exited,
            Err(Errno::INTR) => {}
            Err(Errno::CHILD) => return LeaderState::Unowned,
            Ok(None) | Err(_) => return LeaderState::Running,
        }
    }
}

async fn wait_for_exit(pid: Pid) {
    while probe_leader(pid) == LeaderState::Running {
        sleep(EXIT_POLL).await;
    }
}

async fn write_request(stdin: &mut ChildStdin, request: &[u8]) -> Result<(), CollectorError> {
    match stdin.write_all(request).await {
        Ok(()) => Ok(()),
        // The helper may exit without reading stdin. Its exit status decides the outcome.
        Err(err) if err.kind() == ErrorKind::BrokenPipe => Ok(()),
        Err(_) => Err(CollectorError::Io("stdin_write")),
    }
}

async fn read_capped(stdout: ChildStdout) -> Result<Vec<u8>, CollectorError> {
    let limit = u64::try_from(MAX_GPU_RESPONSE_BYTES)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut buf = Vec::new();
    stdout
        .take(limit)
        .read_to_end(&mut buf)
        .await
        .map_err(|_| CollectorError::Io("stdout_read"))?;
    if buf.len() > MAX_GPU_RESPONSE_BYTES {
        return Err(CollectorError::HelperOutput("too_large"));
    }
    Ok(buf)
}

pub(crate) fn encode_request(gpu_nonce: &[u8; 32]) -> Result<Vec<u8>, CollectorError> {
    let request = GpuAttestRequestV1 {
        schema_version: GPU_ATTEST_REQ_SCHEMA_VERSION.to_string(),
        gpu_nonce_hex: hex::encode(gpu_nonce),
    };
    let mut line =
        serde_json::to_vec(&request).map_err(|_| CollectorError::Io("request_encode"))?;
    if line.len() >= MAX_GPU_REQUEST_BYTES {
        return Err(CollectorError::InvalidRequest("request_too_large"));
    }
    line.push(b'\n');
    Ok(line)
}

fn parse_batch(stdout: &[u8]) -> Result<GpuAttestBatchResponseV1, CollectorError> {
    let batch: GpuAttestBatchResponseV1 = parse_json_no_duplicate_keys(stdout)
        .map_err(|err| CollectorError::HelperOutput(schema_code(&err)))?;
    batch
        .validate()
        .map_err(|err| CollectorError::HelperOutput(schema_code(&err)))?;
    Ok(batch)
}

fn is_lower_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_denied_env_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    DENIED_ENV_NAMES.contains(&upper.as_str())
        || DENIED_ENV_PREFIXES
            .iter()
            .any(|prefix| upper.starts_with(prefix))
}

/// Validates `--helper-env` names. Rejects malformed names and every denied name.
///
/// # Errors
/// Returns [`CollectorError::Config`] for a malformed or denied name.
pub fn validate_env_names(names: &[String]) -> Result<(), CollectorError> {
    for name in names {
        let well_formed = !name.is_empty()
            && !name.starts_with(|c: char| c.is_ascii_digit())
            && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
        if !well_formed {
            return Err(CollectorError::Config("env_name_invalid"));
        }
        if is_denied_env_name(name) {
            return Err(CollectorError::Config("env_name_denied"));
        }
    }
    Ok(())
}

fn normal_components(path: &Path) -> Result<Vec<&OsStr>, CollectorError> {
    let mut names = Vec::new();
    for component in path.components() {
        match component {
            Component::RootDir => {}
            Component::Normal(name) => names.push(name),
            _ => return Err(CollectorError::Config("path_component")),
        }
    }
    Ok(names)
}

fn dir_open_flags() -> OFlags {
    OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::DIRECTORY | OFlags::CLOEXEC
}

/// Checks one directory fd. `strict` forbids any group or world write bit.
/// Otherwise a sticky directory may keep those bits.
fn check_dir(
    dir: &impl std::os::fd::AsFd,
    euid: u32,
    strict: bool,
) -> Result<Stat, CollectorError> {
    let stat = fstat(dir).map_err(|_| CollectorError::Io("fstat_dir"))?;
    if stat.st_uid != 0 && stat.st_uid != euid {
        return Err(CollectorError::Insecure("dir_owner"));
    }
    let writable = stat.st_mode & 0o022 != 0;
    let sticky = stat.st_mode & 0o1000 != 0;
    if writable && (strict || !sticky) {
        let code = if strict {
            "parent_writable"
        } else {
            "ancestor_writable"
        };
        return Err(CollectorError::Insecure(code));
    }
    Ok(stat)
}

/// Opens every directory on an absolute path from `/` without following symlinks.
///
/// Returns the fd and `fstat` result of the final directory. Every ancestor must be owned by
/// root or the effective uid, and must not be group or world writable unless sticky. When
/// `strict_final` is set, the final directory must have no group or world write bit at all.
pub(crate) fn open_dir_path(
    path: &Path,
    strict_final: bool,
) -> Result<(std::os::fd::OwnedFd, Stat), CollectorError> {
    if !path.is_absolute() {
        return Err(CollectorError::Config("path_not_absolute"));
    }
    let names = normal_components(path)?;
    let euid = geteuid().as_raw();
    let mut dir = open("/", dir_open_flags(), Mode::empty())
        .map_err(|_| CollectorError::Insecure("root_open"))?;
    let root_is_final = names.is_empty();
    let mut stat = check_dir(&dir, euid, root_is_final && strict_final)?;
    let count = names.len();
    for (index, name) in names.iter().enumerate() {
        dir = openat(&dir, *name, dir_open_flags(), Mode::empty())
            .map_err(|_| CollectorError::Insecure("dir_open"))?;
        let is_final = index.saturating_add(1) == count;
        stat = check_dir(&dir, euid, is_final && strict_final)?;
    }
    Ok((dir, stat))
}

/// Opens the helper leaf with `O_NOFOLLOW`, so a symlink leaf is rejected.
///
/// `O_NONBLOCK` keeps a FIFO leaf from blocking the open. `fstat` then rejects it as not a file.
pub(crate) fn open_helper_leaf(
    parent: &std::os::fd::OwnedFd,
    name: &OsStr,
) -> Result<File, CollectorError> {
    let fd = openat(
        parent,
        name,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|_| CollectorError::Insecure("helper_open"))?;
    Ok(File::from(fd))
}

/// Opens and verifies the helper: checked directory chain, leaf checks, and digest pin.
///
/// This blocks on file I/O and hashing. Async callers run it through `spawn_blocking`.
fn verify_helper(helper_bin: &Path, pin: &str) -> Result<File, CollectorError> {
    let parent = helper_bin
        .parent()
        .ok_or(CollectorError::Config("helper_bin_no_parent"))?;
    let name = helper_bin
        .file_name()
        .ok_or(CollectorError::Config("helper_bin_no_name"))?;
    let (dir, _stat) = open_dir_path(parent, true)?;
    let mut file = open_helper_leaf(&dir, name)?;
    verify_helper_file(&mut file, pin)?;
    Ok(file)
}

/// Checks the helper leaf and compares its streaming SHA-256 with the pin.
fn verify_helper_file(file: &mut File, pin: &str) -> Result<(), CollectorError> {
    let euid = geteuid().as_raw();
    let stat = fstat(&*file).map_err(|_| CollectorError::Io("fstat_helper"))?;
    if !FileType::from_raw_mode(stat.st_mode).is_file() {
        return Err(CollectorError::Helper("not_regular"));
    }
    if stat.st_uid != 0 && stat.st_uid != euid {
        return Err(CollectorError::Helper("owner"));
    }
    if stat.st_mode & 0o022 != 0 {
        return Err(CollectorError::Helper("writable"));
    }
    if stat.st_mode & 0o111 == 0 {
        return Err(CollectorError::Helper("not_executable"));
    }
    let digest = sha256_reader(file).map_err(|_| CollectorError::Io("hash_read"))?;
    if !constant_time_eq(digest.as_bytes(), pin.as_bytes()) {
        return Err(CollectorError::Helper("digest_mismatch"));
    }
    Ok(())
}

/// Test-only transport that returns a canned response and records peak concurrency.
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct FixtureTransport {
    response: Result<GpuAttestBatchResponseV1, CollectorError>,
    delay: Duration,
    active: std::sync::atomic::AtomicUsize,
    peak: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
impl FixtureTransport {
    pub(crate) fn new(
        response: Result<GpuAttestBatchResponseV1, CollectorError>,
        delay: Duration,
    ) -> Self {
        Self {
            response,
            delay,
            active: std::sync::atomic::AtomicUsize::new(0),
            peak: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub(crate) fn peak(&self) -> usize {
        self.peak.load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[cfg(test)]
impl GpuSpdmTransport for FixtureTransport {
    fn collect_batch<'a>(
        &'a self,
        _gpu_nonce: &'a [u8; 32],
        _deadline: Instant,
    ) -> BatchFuture<'a> {
        use std::sync::atomic::Ordering::SeqCst;
        Box::pin(async move {
            let now = self.active.fetch_add(1, SeqCst).saturating_add(1);
            self.peak.fetch_max(now, SeqCst);
            sleep(self.delay).await;
            self.active.fetch_sub(1, SeqCst);
            self.response.clone()
        })
    }
}

/// Builds one structurally valid single-GPU batch for tests. Its SPDM bytes are placeholders.
#[cfg(test)]
pub(crate) fn sample_batch() -> GpuAttestBatchResponseV1 {
    use ballast_core::schema::{
        GpuArchitecture, GpuAttestationEvidenceV1, GPU_ATTESTATION_SCHEMA_VERSION,
        GPU_ATTEST_BATCH_SCHEMA_VERSION,
    };
    let evidence = GpuAttestationEvidenceV1 {
        schema_version: GPU_ATTESTATION_SCHEMA_VERSION.to_string(),
        device_count: 1,
        gpu_architecture: GpuArchitecture::HopperH100,
        spdm_request_base64: "A".repeat(8),
        spdm_response_base64: "A".repeat(192),
        cert_chain_pem: "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n"
            .to_string(),
    };
    GpuAttestBatchResponseV1 {
        schema_version: GPU_ATTEST_BATCH_SCHEMA_VERSION.to_string(),
        gpus: vec![evidence],
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::{symlink, PermissionsExt};
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use super::*;

    const SECRET: &str = "SECRET-MARKER-7f3a9c";

    fn scratch() -> Result<(tempfile::TempDir, PathBuf), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let canonical = fs::canonicalize(dir.path())?;
        Ok((dir, canonical))
    }

    fn write_script(path: &Path, body: &str, mode: u32) -> Result<(), Box<dyn std::error::Error>> {
        fs::write(path, body)?;
        fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
        Ok(())
    }

    fn digest_of(path: &Path) -> Result<String, Box<dyn std::error::Error>> {
        let mut file = File::open(path)?;
        Ok(sha256_reader(&mut file)?)
    }

    fn good_batch_json() -> String {
        serde_json::to_string(&sample_batch()).unwrap_or_default()
    }

    fn deadline_in(ms: u64) -> Instant {
        Instant::now()
            .checked_add(Duration::from_millis(ms))
            .unwrap_or_else(Instant::now)
    }

    /// Builds a transport over `helper` with the pin computed from its current bytes.
    fn bridge(
        helper: &Path,
        args: Vec<String>,
        timeout_ms: u64,
    ) -> Result<CommandBridgeTransport, Box<dyn std::error::Error>> {
        let pin = digest_of(helper)?;
        Ok(CommandBridgeTransport::new(
            helper.to_path_buf(),
            pin,
            args,
            Vec::new(),
            Duration::from_millis(timeout_ms),
        )?)
    }

    fn nonce() -> [u8; 32] {
        [7u8; 32]
    }

    #[test]
    fn env_denylist_rejects_reserved_names_case_insensitively() {
        for name in [
            "PATH",
            "path",
            "LD_PRELOAD",
            "DYLD_INSERT",
            "PYTHONPATH",
            "BALLAST_KEY",
            "OAGS_GRANT",
            "GCONV_PATH",
            "IFS",
            "ENV",
            "BASH_ENV",
            "ld_preload",
        ] {
            assert!(
                validate_env_names(&[name.to_string()]).is_err(),
                "{name} must be denied"
            );
        }
        assert!(
            validate_env_names(&["HOME".to_string(), "NVIDIA_VISIBLE_DEVICES".to_string()]).is_ok()
        );
    }

    #[test]
    fn env_name_must_be_well_formed() {
        assert_eq!(
            validate_env_names(&["BAD=VALUE".to_string()]),
            Err(CollectorError::Config("env_name_invalid"))
        );
        assert_eq!(
            validate_env_names(&["1X".to_string()]),
            Err(CollectorError::Config("env_name_invalid"))
        );
    }

    #[test]
    fn helper_timeout_bounds_are_enforced() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, base) = scratch()?;
        let helper = base.join("helper");
        write_script(&helper, "#!/bin/sh\n", 0o755)?;
        for ms in [50, 4001] {
            let result = CommandBridgeTransport::new(
                helper.clone(),
                digest_of(&helper)?,
                Vec::new(),
                Vec::new(),
                Duration::from_millis(ms),
            );
            assert!(matches!(
                result,
                Err(CollectorError::Config("helper_timeout_range"))
            ));
        }
        Ok(())
    }

    #[test]
    fn malformed_pin_and_relative_path_are_rejected() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, base) = scratch()?;
        let helper = base.join("helper");
        write_script(&helper, "#!/bin/sh\n", 0o755)?;
        let upper = digest_of(&helper)?.to_uppercase();
        let upper_result = CommandBridgeTransport::new(
            helper.clone(),
            upper,
            Vec::new(),
            Vec::new(),
            HELPER_TIMEOUT_DEFAULT,
        );
        assert!(matches!(
            upper_result,
            Err(CollectorError::Config("helper_sha256_format"))
        ));
        let relative = CommandBridgeTransport::new(
            PathBuf::from("helper"),
            digest_of(&helper)?,
            Vec::new(),
            Vec::new(),
            HELPER_TIMEOUT_DEFAULT,
        );
        assert!(matches!(
            relative,
            Err(CollectorError::Config("helper_bin_not_absolute"))
        ));
        Ok(())
    }

    #[test]
    fn wrong_sha256_pin_is_rejected() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, base) = scratch()?;
        let helper = base.join("helper");
        write_script(&helper, "#!/bin/sh\nexit 0\n", 0o755)?;
        let result = CommandBridgeTransport::new(
            helper,
            "0".repeat(64),
            Vec::new(),
            Vec::new(),
            HELPER_TIMEOUT_DEFAULT,
        );
        assert!(matches!(
            result,
            Err(CollectorError::Helper("digest_mismatch"))
        ));
        Ok(())
    }

    #[test]
    fn insecure_helper_permissions_are_rejected() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, base) = scratch()?;
        let helper = base.join("helper");
        write_script(&helper, "#!/bin/sh\nexit 0\n", 0o777)?;
        let world_writable = CommandBridgeTransport::new(
            helper.clone(),
            digest_of(&helper)?,
            Vec::new(),
            Vec::new(),
            HELPER_TIMEOUT_DEFAULT,
        );
        assert!(matches!(
            world_writable,
            Err(CollectorError::Helper("writable"))
        ));

        write_script(&helper, "#!/bin/sh\nexit 0\n", 0o644)?;
        let not_executable = CommandBridgeTransport::new(
            helper.clone(),
            digest_of(&helper)?,
            Vec::new(),
            Vec::new(),
            HELPER_TIMEOUT_DEFAULT,
        );
        assert!(matches!(
            not_executable,
            Err(CollectorError::Helper("not_executable"))
        ));
        Ok(())
    }

    #[test]
    fn writable_parent_and_ancestor_are_rejected() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, base) = scratch()?;
        let open_parent = base.join("open-parent");
        fs::create_dir(&open_parent)?;
        fs::set_permissions(&open_parent, fs::Permissions::from_mode(0o777))?;
        let helper = open_parent.join("helper");
        write_script(&helper, "#!/bin/sh\nexit 0\n", 0o755)?;
        let direct = CommandBridgeTransport::new(
            helper.clone(),
            digest_of(&helper)?,
            Vec::new(),
            Vec::new(),
            HELPER_TIMEOUT_DEFAULT,
        );
        assert!(matches!(
            direct,
            Err(CollectorError::Insecure("parent_writable"))
        ));

        let ancestor = base.join("open-ancestor");
        let nested = ancestor.join("nested");
        fs::create_dir_all(&nested)?;
        fs::set_permissions(&ancestor, fs::Permissions::from_mode(0o777))?;
        fs::set_permissions(&nested, fs::Permissions::from_mode(0o700))?;
        let deep = nested.join("helper");
        write_script(&deep, "#!/bin/sh\nexit 0\n", 0o755)?;
        let through_ancestor = CommandBridgeTransport::new(
            deep.clone(),
            digest_of(&deep)?,
            Vec::new(),
            Vec::new(),
            HELPER_TIMEOUT_DEFAULT,
        );
        assert!(matches!(
            through_ancestor,
            Err(CollectorError::Insecure("ancestor_writable"))
        ));
        Ok(())
    }

    #[test]
    fn symlink_helper_leaf_is_rejected() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, base) = scratch()?;
        let real = base.join("real");
        write_script(&real, "#!/bin/sh\nexit 0\n", 0o755)?;
        let link = base.join("link");
        symlink(&real, &link)?;
        let result = CommandBridgeTransport::new(
            link,
            digest_of(&real)?,
            Vec::new(),
            Vec::new(),
            HELPER_TIMEOUT_DEFAULT,
        );
        assert!(matches!(
            result,
            Err(CollectorError::Insecure("helper_open"))
        ));
        Ok(())
    }

    #[test]
    fn fifo_helper_leaf_is_rejected_without_blocking() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, base) = scratch()?;
        let fifo = base.join("fifo");
        let made = std::process::Command::new("mkfifo").arg(&fifo).status()?;
        assert!(made.success(), "mkfifo failed");
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(verify_helper(&fifo, &"0".repeat(64)));
        });
        // Without O_NONBLOCK the open blocks until a writer appears, so the receive times out.
        let result = rx.recv_timeout(Duration::from_secs(5))?;
        assert!(matches!(result, Err(CollectorError::Helper("not_regular"))));
        Ok(())
    }

    #[test]
    fn debug_output_hides_arguments() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, base) = scratch()?;
        let helper = base.join("helper");
        write_script(&helper, "#!/bin/sh\nexit 0\n", 0o755)?;
        let transport = bridge(&helper, vec![SECRET.to_string()], 500)?;
        assert!(!format!("{transport:?}").contains(SECRET));
        Ok(())
    }

    #[tokio::test]
    async fn successful_helper_round_trip() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, base) = scratch()?;
        let resp = base.join("resp.json");
        fs::write(&resp, good_batch_json())?;
        let helper = base.join("helper");
        write_script(&helper, "#!/bin/sh\ncat \"$1\"\n", 0o755)?;
        let transport = bridge(&helper, vec![resp.to_string_lossy().into_owned()], 2000)?;
        let batch = transport.collect_batch(&nonce(), deadline_in(4000)).await?;
        assert_eq!(batch.gpus.len(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn digest_change_after_construction_is_rejected() -> Result<(), Box<dyn std::error::Error>>
    {
        let (_dir, base) = scratch()?;
        let helper = base.join("helper");
        write_script(&helper, "#!/bin/sh\nexit 0\n", 0o755)?;
        let transport = bridge(&helper, Vec::new(), 2000)?;
        write_script(&helper, "#!/bin/sh\necho tampered\n", 0o755)?;
        let result = transport.collect_batch(&nonce(), deadline_in(4000)).await;
        assert!(matches!(
            result,
            Err(CollectorError::Helper("digest_mismatch"))
        ));
        Ok(())
    }

    #[tokio::test]
    async fn non_zero_helper_exit_is_failure() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, base) = scratch()?;
        let helper = base.join("helper");
        write_script(&helper, "#!/bin/sh\nexit 3\n", 0o755)?;
        let transport = bridge(&helper, Vec::new(), 2000)?;
        let result = transport.collect_batch(&nonce(), deadline_in(4000)).await;
        assert_eq!(result.err(), Some(CollectorError::HelperFailed));
        Ok(())
    }

    #[tokio::test]
    async fn invalid_output_uses_static_code_and_hides_secret(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, base) = scratch()?;
        let helper = base.join("helper");
        write_script(
            &helper,
            &format!("#!/bin/sh\necho '{{\"oops\": \"{SECRET}\"'\n"),
            0o755,
        )?;
        let transport = bridge(&helper, Vec::new(), 2000)?;
        let err = transport
            .collect_batch(&nonce(), deadline_in(4000))
            .await
            .err()
            .ok_or("expected failure")?;
        assert!(matches!(err, CollectorError::HelperOutput(_)));
        assert!(!format!("{err:?} {err}").contains(SECRET));
        Ok(())
    }

    #[tokio::test]
    async fn oversized_output_is_rejected() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, base) = scratch()?;
        let helper = base.join("helper");
        write_script(&helper, "#!/bin/sh\nhead -c 1048577 /dev/zero\n", 0o755)?;
        let transport = bridge(&helper, Vec::new(), 3000)?;
        let result = transport.collect_batch(&nonce(), deadline_in(4000)).await;
        assert_eq!(
            result.err(),
            Some(CollectorError::HelperOutput("too_large"))
        );
        Ok(())
    }

    #[tokio::test]
    async fn helper_receives_fixed_path_only() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, base) = scratch()?;
        let seen = base.join("path.txt");
        let resp = base.join("resp.json");
        fs::write(&resp, good_batch_json())?;
        let helper = base.join("helper");
        write_script(
            &helper,
            "#!/bin/sh\nprintf '%s' \"$PATH\" > \"$1\"\ncat \"$2\"\n",
            0o755,
        )?;
        let args = vec![
            seen.to_string_lossy().into_owned(),
            resp.to_string_lossy().into_owned(),
        ];
        let transport = bridge(&helper, args, 2000)?;
        transport.collect_batch(&nonce(), deadline_in(4000)).await?;
        assert_eq!(fs::read_to_string(&seen)?, FIXED_HELPER_PATH);
        Ok(())
    }

    #[tokio::test]
    async fn timeout_kills_helper_group_and_reaps_orphans() -> Result<(), Box<dyn std::error::Error>>
    {
        let (_dir, base) = scratch()?;
        let leader_file = base.join("leader.pid");
        let orphan_file = base.join("orphan.pid");
        let helper = base.join("helper");
        write_script(
            &helper,
            "#!/bin/sh\necho $$ > \"$1\"\nsleep 60 >/dev/null 2>&1 &\necho $! > \"$2\"\nwait\n",
            0o755,
        )?;
        let args = vec![
            leader_file.to_string_lossy().into_owned(),
            orphan_file.to_string_lossy().into_owned(),
        ];
        let transport = bridge(&helper, args, 300)?;
        let started = Instant::now();
        let result = transport.collect_batch(&nonce(), deadline_in(5000)).await;
        assert_eq!(result.err(), Some(CollectorError::HelperTimeout));
        assert!(started.elapsed() < Duration::from_secs(3));

        let leader = read_pid(&leader_file)?;
        let orphan = read_pid(&orphan_file)?;
        assert!(
            wait_pid_gone(leader).await,
            "helper leader survived the group kill"
        );
        assert!(
            wait_pid_gone(orphan).await,
            "orphan survived the group kill"
        );
        Ok(())
    }

    fn read_pid(path: &Path) -> Result<Pid, Box<dyn std::error::Error>> {
        let text = fs::read_to_string(path)?;
        let raw: i32 = text.trim().parse()?;
        Pid::from_raw(raw).ok_or_else(|| "bad pid".into())
    }

    /// Polls until `pid` no longer answers signal 0. Returns `false` on timeout.
    async fn wait_pid_gone(pid: Pid) -> bool {
        for _ in 0..200 {
            if rustix::process::test_kill_process(pid).is_err() {
                return true;
            }
            sleep(Duration::from_millis(20)).await;
        }
        false
    }

    #[test]
    fn collector_error_debug_has_no_secret_source_text() {
        let err = CollectorError::HelperOutput("json");
        assert!(!format!("{err:?}").contains(SECRET));
    }
}
