// SPDX-License-Identifier: Apache-2.0

//! Hardware/software attestation providers and the crate-sealed [`VerifiedTee`] token.

use crate::verify::{
    derive_gpu_nonce, gpu_hardware_tee_label, parse_hardware_tee, CpuFamily,
    OfflinePkiQuoteVerifier,
};
use crate::AttestError;
use aws_lc_rs::rand::fill;
use ballast_core::schema::{
    parse_json_no_duplicate_keys, GpuAttestBatchResponseV1, GpuAttestRequestV1,
    GpuAttestationEvidenceV1, GPU_ATTEST_REQ_SCHEMA_VERSION,
};
use ballast_core::{AssuranceTier, HardwareTeeState};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
#[cfg(target_os = "linux")]
use rustix::fs::fstatfs;
#[cfg(any(target_os = "linux", test))]
use rustix::fs::open;
#[cfg(unix)]
use rustix::fs::{mkdirat, openat, Mode, OFlags};
use serde::Deserialize;
use std::collections::hash_map::RandomState;
use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::fd::{AsFd, OwnedFd};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Fixed Linux `configfs-tsm` report directory. Never configurable in production.
#[cfg(target_os = "linux")]
const TSM_REPORT_ROOT: &str = "/sys/kernel/config/tsm/report";

/// Linux `CONFIGFS_MAGIC` (`0x62656570`).
#[cfg(target_os = "linux")]
const CONFIGFS_MAGIC: rustix::fs::FsWord = 0x6265_6570;

/// Maximum `outblob` quote size accepted from `configfs-tsm` (64 KiB).
const MAX_OUTBLOB_BYTES: usize = 65_536;
/// Read cap (`MAX_OUTBLOB_BYTES + 1`) used with `Read::take` to detect oversized quotes.
const OUTBLOB_READ_CAP: u64 = 65_537;
/// Maximum attempts to create a unique report subdirectory on `EEXIST`.
const MAX_DIR_ATTEMPTS: usize = 16;

const SEV_SNP_REPORT_DATA_START: usize = 0x50;
const SEV_SNP_REPORT_DATA_END: usize = 0x90;
const TDX_QUOTE_MIN_LEN: usize = 632;
const TDX_REPORT_DATA_START: usize = 568;
const TDX_REPORT_DATA_END: usize = 632;

/// Crate-sealed evidence token produced exclusively by an [`AttestationProvider`].
///
/// Private fields guarantee external crates cannot forge or downgrade hardware TEE state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedTee {
    tier: AssuranceTier,
    hardware_tee_label: &'static str,
    state: HardwareTeeState,
    quote_base64: Option<String>,
    gpu_attestation: Option<GpuAttestationEvidenceV1>,
    additional_gpu_attestations: Option<Vec<GpuAttestationEvidenceV1>>,
}

impl VerifiedTee {
    /// Constructs a crate-sealed [`VerifiedTee`] token.
    #[must_use]
    pub(crate) const fn new(
        tier: AssuranceTier,
        hardware_tee_label: &'static str,
        state: HardwareTeeState,
        quote_base64: Option<String>,
    ) -> Self {
        Self {
            tier,
            hardware_tee_label,
            state,
            quote_base64,
            gpu_attestation: None,
            additional_gpu_attestations: None,
        }
    }

    /// Attaches a verified GPU batch to a `confidential-gpu` token.
    ///
    /// The first entry becomes the primary `gpu_attestation`. Any further entries are kept in
    /// `additional_gpu_attestations`, and only for batches of two or more GPUs.
    #[must_use]
    pub(crate) fn with_gpu_attestations(
        mut self,
        mut evidences: Vec<GpuAttestationEvidenceV1>,
    ) -> Self {
        if evidences.is_empty() {
            return self;
        }
        let rest = evidences.split_off(1);
        self.gpu_attestation = evidences.pop();
        self.additional_gpu_attestations = if rest.is_empty() { None } else { Some(rest) };
        self
    }

    /// Returns the verified GPU attestation evidence, present only for `confidential-gpu`.
    #[must_use]
    pub fn gpu_attestation(&self) -> Option<&GpuAttestationEvidenceV1> {
        self.gpu_attestation.as_ref()
    }

    /// Returns the GPUs after the primary one in a multi-GPU batch, `None` for a single GPU.
    #[must_use]
    pub fn additional_gpu_attestations(&self) -> Option<&[GpuAttestationEvidenceV1]> {
        self.additional_gpu_attestations.as_deref()
    }

    /// Returns the wire `hardware_tee` label (`"none"`, `"sev-snp"`, `"tdx"`, `"gpu-cc"`, etc.).
    #[must_use]
    pub const fn hardware_tee_label(&self) -> &'static str {
        self.hardware_tee_label
    }

    /// Returns the honest [`AssuranceTier`] backed by this evidence.
    #[must_use]
    pub const fn tier(&self) -> AssuranceTier {
        self.tier
    }

    /// Returns the detected [`HardwareTeeState`].
    #[must_use]
    pub const fn state(&self) -> HardwareTeeState {
        self.state
    }

    /// Returns the optional base64-encoded hardware TEE quote.
    #[must_use]
    pub fn quote_base64(&self) -> Option<&str> {
        self.quote_base64.as_deref()
    }
}

/// Abstracts attestation evidence collection across sovereign-local and confidential TEE tiers.
pub trait AttestationProvider: Send + Sync {
    /// Returns the [`AssuranceTier`] implemented by this provider.
    fn tier(&self) -> AssuranceTier;

    /// Returns the canonical wire `hardware_tee` label for this provider.
    fn hardware_tee_label(&self) -> &'static str;

    /// Collects attestation evidence bound to the 64-byte `report_data` digest.
    ///
    /// # Errors
    /// Returns [`AttestError::HardwareTeeUnavailable`] when hardware TEE evidence cannot be
    /// collected or fails closed, or another [`AttestError`] on provider failure.
    fn collect_evidence(&self, report_data: &[u8; 64]) -> Result<VerifiedTee, AttestError>;

    /// Collects evidence bound to the canonical v2 transcript.
    ///
    /// The default implementation hashes the transcript with SHA-512 and delegates to
    /// [`AttestationProvider::collect_evidence`]. `confidential-gpu` overrides it to run the
    /// GPU-first, CPU-second v3 chaining.
    ///
    /// # Errors
    /// Returns [`AttestError`] on any provider failure.
    fn collect_evidence_for_transcript(
        &self,
        v2_transcript: &[u8],
    ) -> Result<VerifiedTee, AttestError> {
        let report_data = ballast_crypto::receipt::sha512_chunks(&[v2_transcript]);
        self.collect_evidence(&report_data)
    }
}

/// Phase 1 `sovereign-local` provider: software manifest verification with `hardware_tee: "none"`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SovereignLocalProvider;

impl AttestationProvider for SovereignLocalProvider {
    fn tier(&self) -> AssuranceTier {
        AssuranceTier::SovereignLocal
    }

    fn hardware_tee_label(&self) -> &'static str {
        "none"
    }

    fn collect_evidence(&self, _report_data: &[u8; 64]) -> Result<VerifiedTee, AttestError> {
        Ok(VerifiedTee::new(
            AssuranceTier::SovereignLocal,
            self.hardware_tee_label(),
            HardwareTeeState::None,
            None,
        ))
    }
}

#[cfg(test)]
pub(crate) trait TsmTestReactor: Send + Sync {
    fn on_create_dir(&self, dir: &Path) -> std::io::Result<()>;
    fn on_write_inblob(&self, dir: &Path, report_data: &[u8; 64]) -> std::io::Result<()>;
    fn on_before_gen_after_read(&self, dir: &Path) -> std::io::Result<()>;
    fn on_before_rmdir(&self, dir: &Path) -> std::io::Result<()>;
}

struct DirGuard {
    path: PathBuf,
    #[cfg(test)]
    reactor: Option<Arc<dyn TsmTestReactor>>,
}

impl Drop for DirGuard {
    fn drop(&mut self) {
        #[cfg(test)]
        if let Some(reactor) = &self.reactor {
            let _ = reactor.on_before_rmdir(&self.path);
        }
        let _ = std::fs::remove_dir(&self.path);
    }
}

/// Phase 2 `confidential-cpu` provider backed by Linux `configfs-tsm` (AMD SEV-SNP & Intel TDX).
pub struct ConfigfsTsmProvider {
    root: PathBuf,
    #[cfg(unix)]
    root_fd: OwnedFd,
    hardware_tee_label: &'static str,
    lock: Mutex<()>,
    counter: AtomicU64,
    #[cfg(test)]
    reactor: Option<Arc<dyn TsmTestReactor>>,
}

impl fmt::Debug for ConfigfsTsmProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConfigfsTsmProvider")
            .field("root", &self.root)
            .field("hardware_tee_label", &self.hardware_tee_label)
            .finish_non_exhaustive()
    }
}

impl ConfigfsTsmProvider {
    /// Opens the fixed Linux `/sys/kernel/config/tsm/report` directory, verifies `CONFIGFS_MAGIC`
    /// (`0x62656570`), and probes once at startup to lock the hardware TEE label.
    ///
    /// Always fails closed with [`AttestError::HardwareTeeUnavailable`] on non-Linux hosts.
    ///
    /// # Errors
    /// Returns [`AttestError::HardwareTeeUnavailable`] when `configfs-tsm` is missing or invalid,
    /// or [`AttestError::UnsupportedTeeProvider`] when the kernel reports an unsupported TEE.
    pub fn new() -> Result<Self, AttestError> {
        #[cfg(target_os = "linux")]
        {
            let root = PathBuf::from(TSM_REPORT_ROOT);
            let root_fd = open(
                &root,
                OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(|_| AttestError::HardwareTeeUnavailable)?;

            let stat = fstatfs(&root_fd).map_err(|_| AttestError::HardwareTeeUnavailable)?;
            if stat.f_type != CONFIGFS_MAGIC {
                return Err(AttestError::HardwareTeeUnavailable);
            }

            Self::init_with_root_fd(
                root,
                root_fd,
                #[cfg(test)]
                None,
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(AttestError::HardwareTeeUnavailable)
        }
    }

    /// Test-only constructor allowing deterministic mock `configfs-tsm` directories on macOS/Linux.
    ///
    /// # Errors
    /// Returns [`AttestError`] if `root` cannot be opened or the startup provider probe fails.
    #[cfg(test)]
    pub fn new_for_test(root: PathBuf) -> Result<Self, AttestError> {
        let root_fd = open(
            &root,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|_| AttestError::HardwareTeeUnavailable)?;

        Self::init_with_root_fd(root, root_fd, None)
    }

    #[cfg(test)]
    pub(crate) fn new_for_test_with_reactor(
        root: PathBuf,
        reactor: Arc<dyn TsmTestReactor>,
    ) -> Result<Self, AttestError> {
        let root_fd = open(
            &root,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|_| AttestError::HardwareTeeUnavailable)?;

        Self::init_with_root_fd(root, root_fd, Some(reactor))
    }

    #[cfg(all(unix, any(target_os = "linux", test)))]
    fn init_with_root_fd(
        root: PathBuf,
        root_fd: OwnedFd,
        #[cfg(test)] reactor: Option<Arc<dyn TsmTestReactor>>,
    ) -> Result<Self, AttestError> {
        let counter = AtomicU64::new(0);
        let (dir_name, _guard) = create_unique_report_dir(
            &root,
            &root_fd,
            &counter,
            #[cfg(test)]
            reactor.as_ref(),
        )?;
        let dir_fd = openat(
            &root_fd,
            &dir_name,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|_| AttestError::HardwareTeeUnavailable)?;

        let raw_provider = read_small_text(&dir_fd, "provider", 128)?;
        let hardware_tee_label = map_kernel_provider(raw_provider.trim())?;

        Ok(Self {
            root,
            root_fd,
            hardware_tee_label,
            lock: Mutex::new(()),
            counter,
            #[cfg(test)]
            reactor,
        })
    }
}

impl AttestationProvider for ConfigfsTsmProvider {
    fn tier(&self) -> AssuranceTier {
        AssuranceTier::ConfidentialCpu
    }

    fn hardware_tee_label(&self) -> &'static str {
        self.hardware_tee_label
    }

    fn collect_evidence(&self, report_data: &[u8; 64]) -> Result<VerifiedTee, AttestError> {
        #[cfg(unix)]
        {
            let _serial = self.lock.lock().map_err(|_| {
                AttestError::InvalidConfig("configfs-tsm provider mutex poisoned".to_string())
            })?;

            let (dir_name, guard) = create_unique_report_dir(
                &self.root,
                &self.root_fd,
                &self.counter,
                #[cfg(test)]
                self.reactor.as_ref(),
            )?;

            let dir_fd = openat(
                &self.root_fd,
                &dir_name,
                OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(|_| AttestError::HardwareTeeUnavailable)?;

            let gen_initial = read_generation(&dir_fd)?;
            write_inblob(&dir_fd, report_data)?;

            #[cfg(test)]
            if let Some(reactor) = &self.reactor {
                reactor
                    .on_write_inblob(&guard.path, report_data)
                    .map_err(|_| AttestError::HardwareTeeUnavailable)?;
            }

            let gen_after_write = read_generation(&dir_fd)?;
            let expected_after_write = gen_initial.checked_add(1).ok_or_else(|| {
                AttestError::InvalidQuote("configfs-tsm generation counter overflow".to_string())
            })?;
            if gen_after_write != expected_after_write {
                return Err(AttestError::InvalidQuote(
                    "configfs-tsm generation did not increment by 1 after writing inblob"
                        .to_string(),
                ));
            }

            let raw_provider = read_small_text(&dir_fd, "provider", 128)?;
            let observed_label = map_kernel_provider(raw_provider.trim())?;
            if observed_label != self.hardware_tee_label {
                return Err(AttestError::InvalidQuote(
                    "configfs-tsm provider changed after startup probe".to_string(),
                ));
            }

            let outblob = read_outblob(&dir_fd)?;

            #[cfg(test)]
            if let Some(reactor) = &self.reactor {
                reactor
                    .on_before_gen_after_read(&guard.path)
                    .map_err(|_| AttestError::HardwareTeeUnavailable)?;
            }

            let gen_after_read = read_generation(&dir_fd)?;
            if gen_after_read != gen_after_write {
                return Err(AttestError::InvalidQuote(
                    "configfs-tsm generation changed during outblob read".to_string(),
                ));
            }

            verify_quote_report_data(self.hardware_tee_label, &outblob, report_data)?;

            let quote_base64 = STANDARD.encode(&outblob);
            drop(guard);

            Ok(VerifiedTee::new(
                AssuranceTier::ConfidentialCpu,
                self.hardware_tee_label,
                HardwareTeeState::CpuOnly,
                Some(quote_base64),
            ))
        }
        #[cfg(not(unix))]
        {
            let _ = report_data;
            Err(AttestError::HardwareTeeUnavailable)
        }
    }
}

/// Structurally verifies that `quote_bytes` carries `expected_report_data` at the canonical offset
/// for `hardware_tee` (`"sev-snp"` or `"tdx"`).
///
/// # Errors
/// Returns [`AttestError::UnsupportedTeeProvider`] if `hardware_tee` is unknown, or
/// [`AttestError::InvalidQuote`] if the quote is truncated or its embedded `report_data` differs.
pub fn verify_quote_report_data(
    hardware_tee: &str,
    quote_bytes: &[u8],
    expected_report_data: &[u8; 64],
) -> Result<(), AttestError> {
    let (family, _) = parse_hardware_tee(hardware_tee)?;
    match family.label() {
        "sev-snp" => {
            if quote_bytes.len() < SEV_SNP_REPORT_DATA_END {
                return Err(AttestError::InvalidQuote(
                    "SEV-SNP quote shorter than 0x90 bytes".to_string(),
                ));
            }
            if quote_bytes.get(SEV_SNP_REPORT_DATA_START..SEV_SNP_REPORT_DATA_END)
                != Some(expected_report_data.as_slice())
            {
                return Err(AttestError::InvalidQuote(
                    "SEV-SNP quote report_data mismatch".to_string(),
                ));
            }
            Ok(())
        }
        "tdx" => {
            if quote_bytes.len() < TDX_QUOTE_MIN_LEN {
                return Err(AttestError::InvalidQuote(
                    "TDX quote shorter than 632 bytes".to_string(),
                ));
            }
            if quote_bytes.get(TDX_REPORT_DATA_START..TDX_REPORT_DATA_END)
                != Some(expected_report_data.as_slice())
            {
                return Err(AttestError::InvalidQuote(
                    "TDX quote report_data mismatch".to_string(),
                ));
            }
            Ok(())
        }
        _ => Err(AttestError::UnsupportedTeeProvider),
    }
}

fn map_kernel_provider(raw: &str) -> Result<&'static str, AttestError> {
    match raw {
        "sev_guest" => Ok("sev-snp"),
        "tdx_guest" => Ok("tdx"),
        _ => Err(AttestError::UnsupportedTeeProvider),
    }
}

#[cfg(unix)]
fn create_unique_report_dir(
    root: &Path,
    root_fd: &OwnedFd,
    counter: &AtomicU64,
    #[cfg(test)] reactor: Option<&Arc<dyn TsmTestReactor>>,
) -> Result<(String, DirGuard), AttestError> {
    for _ in 0..MAX_DIR_ATTEMPTS {
        let seq = counter.fetch_add(1, Ordering::Relaxed);
        let rand = RandomState::new().build_hasher().finish();
        let name = format!("ballast-{seq}-{rand:016x}");
        match mkdirat(root_fd.as_fd(), &name, Mode::RWXU) {
            Ok(()) => {
                let guard = DirGuard {
                    path: root.join(&name),
                    #[cfg(test)]
                    reactor: reactor.cloned(),
                };
                #[cfg(test)]
                if let Some(r) = reactor {
                    r.on_create_dir(&guard.path)
                        .map_err(|_| AttestError::HardwareTeeUnavailable)?;
                }
                return Ok((name, guard));
            }
            Err(rustix::io::Errno::EXIST) => {}
            Err(_) => return Err(AttestError::HardwareTeeUnavailable),
        }
    }
    Err(AttestError::HardwareTeeUnavailable)
}

#[cfg(unix)]
fn write_inblob(dir_fd: &OwnedFd, report_data: &[u8; 64]) -> Result<(), AttestError> {
    let inblob_fd = openat(
        dir_fd.as_fd(),
        "inblob",
        OFlags::WRONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|_| AttestError::HardwareTeeUnavailable)?;
    let mut inblob_file = std::fs::File::from(inblob_fd);
    inblob_file
        .write_all(report_data)
        .and_then(|()| inblob_file.flush())
        .map_err(|_| AttestError::HardwareTeeUnavailable)
}

#[cfg(unix)]
fn read_outblob(dir_fd: &OwnedFd) -> Result<Vec<u8>, AttestError> {
    let outblob_fd = openat(
        dir_fd.as_fd(),
        "outblob",
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|_| AttestError::HardwareTeeUnavailable)?;
    let outblob_file = std::fs::File::from(outblob_fd);
    let mut buf = Vec::new();
    outblob_file
        .take(OUTBLOB_READ_CAP)
        .read_to_end(&mut buf)
        .map_err(|_| AttestError::HardwareTeeUnavailable)?;
    if buf.is_empty() || buf.len() > MAX_OUTBLOB_BYTES {
        return Err(AttestError::InvalidQuote(
            "configfs-tsm outblob must be 1-65536 bytes".to_string(),
        ));
    }
    Ok(buf)
}

#[cfg(unix)]
fn read_small_text(dir_fd: &OwnedFd, name: &str, cap: u64) -> Result<String, AttestError> {
    let fd = openat(
        dir_fd.as_fd(),
        name,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|_| AttestError::HardwareTeeUnavailable)?;
    let file = std::fs::File::from(fd);
    let mut text = String::new();
    file.take(cap)
        .read_to_string(&mut text)
        .map_err(|_| AttestError::HardwareTeeUnavailable)?;
    Ok(text)
}

#[cfg(unix)]
fn read_generation(dir_fd: &OwnedFd) -> Result<u64, AttestError> {
    let raw = read_small_text(dir_fd, "generation", 64)?;
    raw.trim()
        .parse::<u64>()
        .map_err(|_| AttestError::InvalidQuote("invalid configfs-tsm generation".to_string()))
}

/// Phase 2 `confidential-gpu` stub (`gpu-cc`) that always fails closed until Phase 3.
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuCcStubProvider;

impl AttestationProvider for GpuCcStubProvider {
    fn tier(&self) -> AssuranceTier {
        AssuranceTier::ConfidentialGpu
    }

    fn hardware_tee_label(&self) -> &'static str {
        "gpu-cc"
    }

    fn collect_evidence(&self, _report_data: &[u8; 64]) -> Result<VerifiedTee, AttestError> {
        Err(AttestError::HardwareTeeUnavailable)
    }
}

/// Collects DMTF SPDM 1.2 GPU evidence bound to a fresh 32-byte nonce.
pub trait GpuEvidenceCollector: Send + Sync {
    /// Collects one GPU evidence bundle whose SPDM request carries `gpu_nonce`.
    ///
    /// # Errors
    /// Returns [`AttestError`] when the collector is busy, times out, or returns malformed data.
    fn collect(&self, gpu_nonce: &[u8; 32]) -> Result<GpuAttestationEvidenceV1, AttestError>;

    /// Collects every GPU of the node, in collector order, each bound to `gpu_nonce`.
    ///
    /// The default implementation wraps [`GpuEvidenceCollector::collect`] for one GPU.
    ///
    /// # Errors
    /// Returns [`AttestError`] when the collector is busy, times out, or returns malformed data.
    fn collect_all(
        &self,
        gpu_nonce: &[u8; 32],
    ) -> Result<Vec<GpuAttestationEvidenceV1>, AttestError> {
        self.collect(gpu_nonce).map(|evidence| vec![evidence])
    }
}

#[cfg(any(target_os = "linux", test))]
const GPU_SOCKET_FILE: &str = "gpu-attest.sock";
#[cfg(target_os = "linux")]
const GPU_COLLECT_DEADLINE: Duration = Duration::from_secs(5);
const MAX_GPU_REQUEST_BYTES: usize = 1024;
/// Largest accepted collector frame: one `GpuAttestBatchResponseV1` of up to 16 GPUs (1 MiB).
const MAX_GPU_RESPONSE_BYTES: usize = 1_048_576;

/// GPU evidence collector that talks to a local `0o600` Unix domain socket.
///
/// The socket lives inside a `0o700` directory owned by the effective uid. Every connection must
/// present the same uid through `SO_PEERCRED` on Linux.
#[derive(Debug)]
pub struct NvidiaCcSocketCollector {
    socket_path: PathBuf,
    deadline: Duration,
    in_flight: Mutex<()>,
}

impl NvidiaCcSocketCollector {
    /// Verifies the socket directory and socket permissions and creates the collector.
    ///
    /// The socket is expected at `<socket_dir>/gpu-attest.sock`.
    ///
    /// # Errors
    /// Returns [`AttestError::InvalidConfig`] when the directory or socket is not owned by the
    /// effective uid with mode `0o700` or `0o600`, and [`AttestError::HardwareTeeUnavailable`] on
    /// non-Linux hosts.
    #[cfg(target_os = "linux")]
    pub fn new(socket_dir: &Path) -> Result<Self, AttestError> {
        let socket_path = socket_dir.join(GPU_SOCKET_FILE);
        validate_unix_socket_path(&socket_path)?;
        Ok(Self {
            socket_path,
            deadline: GPU_COLLECT_DEADLINE,
            in_flight: Mutex::new(()),
        })
    }

    /// Non-Linux hosts never provide a `confidential-gpu` collector.
    ///
    /// # Errors
    /// Always returns [`AttestError::HardwareTeeUnavailable`].
    #[cfg(not(target_os = "linux"))]
    pub fn new(_socket_dir: &Path) -> Result<Self, AttestError> {
        Err(AttestError::HardwareTeeUnavailable)
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(socket_path: PathBuf, deadline: Duration) -> Self {
        Self {
            socket_path,
            deadline,
            in_flight: Mutex::new(()),
        }
    }
}

/// Collector reply: one single-GPU evidence document or one multi-GPU batch.
#[derive(Deserialize)]
#[serde(untagged)]
enum GpuCollectorReply {
    Batch(GpuAttestBatchResponseV1),
    Single(GpuAttestationEvidenceV1),
}

/// Validates a collector reply and returns its GPUs in collector order.
fn parse_gpu_reply(bytes: &[u8]) -> Result<Vec<GpuAttestationEvidenceV1>, AttestError> {
    match parse_json_no_duplicate_keys::<GpuCollectorReply>(bytes)? {
        GpuCollectorReply::Batch(batch) => {
            batch.validate()?;
            Ok(batch.gpus)
        }
        GpuCollectorReply::Single(single) => {
            single.validate()?;
            if single.device_count != 1 {
                return Err(AttestError::InvalidQuote(
                    "a single-GPU reply must declare device_count 1".to_string(),
                ));
            }
            Ok(vec![single])
        }
    }
}

impl GpuEvidenceCollector for NvidiaCcSocketCollector {
    fn collect(&self, gpu_nonce: &[u8; 32]) -> Result<GpuAttestationEvidenceV1, AttestError> {
        let mut all = self.collect_all(gpu_nonce)?;
        if all.len() != 1 {
            return Err(AttestError::InvalidQuote(
                "the GPU collector returned a multi-GPU batch; use collect_all".to_string(),
            ));
        }
        all.pop().ok_or_else(|| {
            AttestError::InvalidQuote("the GPU collector returned no evidence".to_string())
        })
    }

    fn collect_all(
        &self,
        gpu_nonce: &[u8; 32],
    ) -> Result<Vec<GpuAttestationEvidenceV1>, AttestError> {
        let _in_flight = self.in_flight.try_lock().map_err(|err| match err {
            TryLockError::WouldBlock => AttestError::Busy,
            TryLockError::Poisoned(_) => {
                AttestError::InvalidConfig("GPU collector mutex poisoned".to_string())
            }
        })?;
        validate_unix_socket_path(&self.socket_path)?;
        let deadline = Instant::now()
            .checked_add(self.deadline)
            .ok_or(AttestError::Timeout)?;
        let mut stream = connect_before(&self.socket_path, deadline)?;
        check_peer_uid(&stream)?;
        let request = GpuAttestRequestV1 {
            schema_version: GPU_ATTEST_REQ_SCHEMA_VERSION.to_string(),
            gpu_nonce_hex: hex::encode(gpu_nonce),
        };
        let mut line = serde_json::to_vec(&request)
            .map_err(|_| AttestError::InvalidQuote("GPU request encoding failed".to_string()))?;
        if line.len() >= MAX_GPU_REQUEST_BYTES {
            return Err(AttestError::InvalidQuote(
                "GPU request is too large".to_string(),
            ));
        }
        line.push(b'\n');
        write_before(&mut stream, &line, deadline)?;
        let response = read_frame_before(&mut stream, deadline)?;
        parse_gpu_reply(&response)
    }
}

/// Dual CPU + GPU provider: GPU-first, CPU-second `report_data` v3 chaining with full PKI gates.
pub struct GpuCcProvider {
    cpu_provider: Arc<dyn AttestationProvider>,
    gpu_collector: Arc<dyn GpuEvidenceCollector>,
    verifier: OfflinePkiQuoteVerifier,
    cpu_family: CpuFamily,
    hardware_tee_label: &'static str,
}

impl fmt::Debug for GpuCcProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuCcProvider")
            .field("cpu_family", &self.cpu_family)
            .field("hardware_tee_label", &self.hardware_tee_label)
            .finish_non_exhaustive()
    }
}

impl GpuCcProvider {
    /// Creates the provider and runs a startup probe with a fresh random 64-byte challenge.
    ///
    /// # Errors
    /// Returns [`AttestError`] when the CPU provider is not a `confidential-cpu` provider of a
    /// supported family, or when the startup GPU and CPU evidence fails full verification.
    pub fn new(
        cpu_provider: Arc<dyn AttestationProvider>,
        gpu_collector: Arc<dyn GpuEvidenceCollector>,
        verifier: OfflinePkiQuoteVerifier,
    ) -> Result<Self, AttestError> {
        if cpu_provider.tier() != AssuranceTier::ConfidentialCpu {
            return Err(AttestError::InvalidConfig(
                "confidential-gpu requires a confidential-cpu quote provider".to_string(),
            ));
        }
        let (cpu_family, _) = parse_hardware_tee(cpu_provider.hardware_tee_label())?;
        let challenge = random_startup_challenge()?;
        let probe = collect_gpu_bound(
            cpu_provider.as_ref(),
            gpu_collector.as_ref(),
            &verifier,
            cpu_family,
            &challenge,
        )?;
        Ok(Self {
            cpu_provider,
            gpu_collector,
            verifier,
            cpu_family,
            hardware_tee_label: probe.hardware_tee_label(),
        })
    }
}

impl AttestationProvider for GpuCcProvider {
    fn tier(&self) -> AssuranceTier {
        AssuranceTier::ConfidentialGpu
    }

    fn hardware_tee_label(&self) -> &'static str {
        self.hardware_tee_label
    }

    fn collect_evidence(&self, _report_data: &[u8; 64]) -> Result<VerifiedTee, AttestError> {
        Err(AttestError::InvalidConfig(
            "confidential-gpu evidence requires the v2 transcript".to_string(),
        ))
    }

    fn collect_evidence_for_transcript(
        &self,
        v2_transcript: &[u8],
    ) -> Result<VerifiedTee, AttestError> {
        let tee = collect_gpu_bound(
            self.cpu_provider.as_ref(),
            self.gpu_collector.as_ref(),
            &self.verifier,
            self.cpu_family,
            v2_transcript,
        )?;
        if tee.hardware_tee_label() != self.hardware_tee_label {
            return Err(AttestError::InvalidConfig(
                "GPU architecture changed after the startup probe".to_string(),
            ));
        }
        Ok(tee)
    }
}

fn collect_gpu_bound(
    cpu: &dyn AttestationProvider,
    gpu: &dyn GpuEvidenceCollector,
    verifier: &OfflinePkiQuoteVerifier,
    family: CpuFamily,
    v2_transcript: &[u8],
) -> Result<VerifiedTee, AttestError> {
    let now = unix_now()?;
    let gpu_nonce = derive_gpu_nonce(v2_transcript);
    let evidences = gpu.collect_all(&gpu_nonce)?;
    let arch = evidences
        .first()
        .map(|evidence| evidence.gpu_architecture)
        .ok_or_else(|| {
            AttestError::InvalidQuote("the GPU collector returned no evidence".to_string())
        })?;
    let batch = verifier.verify_gpu_batch(arch, &evidences, v2_transcript, now)?;
    let report_data_v3 = batch.report_data_v3;

    let cpu_tee = cpu.collect_evidence(&report_data_v3)?;
    if cpu_tee.tier() != AssuranceTier::ConfidentialCpu
        || cpu_tee.hardware_tee_label() != family.label()
    {
        return Err(AttestError::InvalidConfig(
            "CPU provider returned mismatched evidence for confidential-gpu".to_string(),
        ));
    }
    let quote_b64 = cpu_tee
        .quote_base64()
        .ok_or_else(|| AttestError::InvalidQuote("CPU quote is missing".to_string()))?;
    let quote = STANDARD
        .decode(quote_b64)
        .map_err(|_| AttestError::InvalidQuote("CPU quote is not base64".to_string()))?;
    let label = gpu_hardware_tee_label(family, arch);
    verifier.verify_cpu_leg(family, &quote, &report_data_v3, now)?;

    Ok(VerifiedTee::new(
        AssuranceTier::ConfidentialGpu,
        label,
        HardwareTeeState::CpuAndGpu,
        Some(quote_b64.to_string()),
    )
    .with_gpu_attestations(evidences))
}

/// Draws a fresh random 64-byte startup challenge from the aws-lc-rs system RNG.
pub(crate) fn random_startup_challenge() -> Result<[u8; 64], AttestError> {
    let mut challenge = [0u8; 64];
    fill(&mut challenge)
        .map_err(|_| AttestError::InvalidConfig("system random source failed".to_string()))?;
    Ok(challenge)
}

pub(crate) fn unix_now() -> Result<u64, AttestError> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .map_err(|_| {
            AttestError::InvalidConfig("system clock is before the Unix epoch".to_string())
        })
}

/// Checks the socket directory (`0o700`) and the socket (`0o600`), both owned by the euid.
///
/// Symbolic links are not followed, so a replaced path fails the file-type check.
#[cfg(unix)]
fn validate_unix_socket_path(socket_path: &Path) -> Result<(), AttestError> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};

    let euid = rustix::process::geteuid().as_raw();
    let invalid = || {
        AttestError::InvalidConfig(
            "GPU attest socket path must be euid-owned with the required mode and type".to_string(),
        )
    };
    let dir = socket_path.parent().ok_or_else(invalid)?;
    let dir_meta = std::fs::symlink_metadata(dir).map_err(|_| invalid())?;
    if !dir_meta.file_type().is_dir() || dir_meta.mode() & 0o777 != 0o700 || dir_meta.uid() != euid
    {
        return Err(invalid());
    }
    let sock_meta = std::fs::symlink_metadata(socket_path).map_err(|_| invalid())?;
    if !sock_meta.file_type().is_socket()
        || sock_meta.mode() & 0o777 != 0o600
        || sock_meta.uid() != euid
    {
        return Err(invalid());
    }
    Ok(())
}

#[cfg(not(unix))]
fn validate_unix_socket_path(_socket_path: &Path) -> Result<(), AttestError> {
    Err(AttestError::HardwareTeeUnavailable)
}

fn remaining(deadline: Instant) -> Result<Duration, AttestError> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|left| !left.is_zero())
        .ok_or(AttestError::Timeout)
}

#[cfg(target_os = "linux")]
fn connect_before(path: &Path, deadline: Instant) -> Result<UnixStream, AttestError> {
    use rustix::io::Errno;
    use rustix::net::{socket_with, AddressFamily, SocketAddrUnix, SocketFlags, SocketType};

    let socket = socket_with(
        AddressFamily::UNIX,
        SocketType::STREAM,
        SocketFlags::CLOEXEC | SocketFlags::NONBLOCK,
        None,
    )
    .map_err(|_| AttestError::HardwareTeeUnavailable)?;
    let addr = SocketAddrUnix::new(path)
        .map_err(|_| AttestError::InvalidConfig("GPU attest socket path is invalid".to_string()))?;
    loop {
        match rustix::net::connect(&socket, &addr) {
            Ok(()) => break,
            Err(Errno::AGAIN | Errno::INPROGRESS | Errno::INTR) => {
                remaining(deadline)?;
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => return Err(AttestError::HardwareTeeUnavailable),
        }
    }
    let stream = UnixStream::from(socket);
    stream
        .set_nonblocking(false)
        .map_err(|_| AttestError::HardwareTeeUnavailable)?;
    Ok(stream)
}

#[cfg(all(unix, not(target_os = "linux")))]
fn connect_before(path: &Path, deadline: Instant) -> Result<UnixStream, AttestError> {
    remaining(deadline)?;
    UnixStream::connect(path).map_err(|_| AttestError::HardwareTeeUnavailable)
}

#[cfg(target_os = "linux")]
fn check_peer_uid(stream: &UnixStream) -> Result<(), AttestError> {
    let cred = rustix::net::sockopt::socket_peercred(stream)
        .map_err(|_| AttestError::HardwareTeeUnavailable)?;
    if cred.uid.as_raw() != rustix::process::geteuid().as_raw() {
        return Err(AttestError::InvalidConfig(
            "GPU collector peer uid does not match the enclave euid".to_string(),
        ));
    }
    Ok(())
}

#[cfg(all(unix, not(target_os = "linux")))]
#[allow(clippy::unnecessary_wraps)]
fn check_peer_uid(_stream: &UnixStream) -> Result<(), AttestError> {
    Ok(())
}

/// Writes the request before the shared deadline. A write timeout is reported as `Timeout`.
fn write_before(
    stream: &mut UnixStream,
    data: &[u8],
    deadline: Instant,
) -> Result<(), AttestError> {
    stream
        .set_write_timeout(Some(remaining(deadline)?))
        .map_err(|_| AttestError::HardwareTeeUnavailable)?;
    stream.write_all(data).map_err(|err| match err.kind() {
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => AttestError::Timeout,
        _ => AttestError::HardwareTeeUnavailable,
    })
}

/// Reads one newline-terminated response frame and returns it without the newline.
///
/// The frame, including its `\n`, may hold at most `MAX_GPU_RESPONSE_BYTES`. Bytes after the
/// newline are rejected, so the peer must send one frame and then close the connection.
fn read_frame_before(stream: &mut UnixStream, deadline: Instant) -> Result<Vec<u8>, AttestError> {
    let mut body = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut frame_complete = false;
    loop {
        let rem = remaining(deadline)?;
        if let Err(err) = stream.set_read_timeout(Some(rem)) {
            if !(frame_complete && err.kind() == std::io::ErrorKind::InvalidInput) {
                return Err(AttestError::HardwareTeeUnavailable);
            }
        }
        let read = match stream.read(&mut chunk) {
            Ok(n) => n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return Err(AttestError::Timeout)
            }
            Err(_) => {
                return Err(AttestError::InvalidQuote(
                    "GPU collector read failed".to_string(),
                ))
            }
        };
        if read == 0 {
            return if frame_complete {
                Ok(body)
            } else {
                Err(AttestError::InvalidQuote(
                    "GPU collector closed before a newline-terminated frame".to_string(),
                ))
            };
        }
        if frame_complete {
            return Err(AttestError::InvalidQuote(
                "GPU collector sent bytes after the frame newline".to_string(),
            ));
        }
        let data = chunk.get(..read).unwrap_or_default();
        if let Some(pos) = data.iter().position(|b| *b == b'\n') {
            let frame_len = body.len().checked_add(pos).and_then(|n| n.checked_add(1));
            if frame_len.is_none_or(|len| len > MAX_GPU_RESPONSE_BYTES) {
                return Err(AttestError::InvalidQuote(
                    "GPU collector response exceeds the frame limit".to_string(),
                ));
            }
            if pos.checked_add(1) != Some(data.len()) {
                return Err(AttestError::InvalidQuote(
                    "GPU collector sent bytes after the frame newline".to_string(),
                ));
            }
            body.extend_from_slice(data.get(..pos).unwrap_or_default());
            frame_complete = true;
        } else {
            let fits = body
                .len()
                .checked_add(data.len())
                .is_some_and(|total| total < MAX_GPU_RESPONSE_BYTES);
            if !fits {
                return Err(AttestError::InvalidQuote(
                    "GPU collector response exceeds the frame limit".to_string(),
                ));
            }
            body.extend_from_slice(data);
        }
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use crate::test_support::{
        crl_pem, fixture_bytes, golden_policy, golden_snp_report_data, golden_tdx_report_data,
        gpu_chain_pem, gpu_evidence, signing_key, MockSnpCpuProvider, MockTdxCpuProvider, TEST_NOW,
    };
    use crate::verify::{OfflinePkiConfig, PcsInputs, PemInputs};
    use aws_lc_rs::signature::{
        EcdsaKeyPair, ECDSA_P256_SHA256_FIXED_SIGNING, ECDSA_P384_SHA384_FIXED_SIGNING,
    };
    use ballast_core::schema::GpuArchitecture;
    use std::io::{BufRead, BufReader};
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixListener;
    use std::sync::atomic::AtomicUsize;

    const ALL_CRLS: [&str; 8] = [
        "amd-ark.crl.pem",
        "amd-ask.crl.pem",
        "intel-root.crl.pem",
        "intel-platform.crl.pem",
        "nvidia-root.crl.pem",
        "nvidia-intermediate.crl.pem",
        "amd-ask-expired.crl.pem",
        "nvidia-intermediate-expired.crl.pem",
    ];

    fn key_or_err<T>(value: Option<T>, name: &str) -> Result<T, AttestError> {
        value.ok_or_else(|| AttestError::InvalidConfig(format!("fixture key {name} missing")))
    }

    fn verifier() -> Result<OfflinePkiQuoteVerifier, AttestError> {
        let amd_chain = [
            fixture_bytes("amd-vcek-cert.pem"),
            fixture_bytes("amd-ask-cert.pem"),
        ]
        .concat();
        let intel_root = fixture_bytes("intel-root-cert.pem");
        let gpu_root = fixture_bytes("nvidia-root-cert.pem");
        let ark = fixture_bytes("amd-ark-cert.pem");
        let crls: Vec<&str> = ALL_CRLS[..6].to_vec();
        let crl = crl_pem(&crls);
        let config = OfflinePkiConfig::from_pem_with_pcs(
            PemInputs {
                amd_ark_pem: Some(&ark),
                amd_cpu_chain_pem: Some(&amd_chain),
                intel_root_pem: Some(&intel_root),
                gpu_root_pem: Some(&gpu_root),
                crl_pem: Some(&crl),
                accept_unevaluated_revocation: false,
            },
            PcsInputs {
                accept_unevaluated_tcb: true,
                ..PcsInputs::default()
            },
            golden_policy(),
        )?;
        OfflinePkiQuoteVerifier::for_confidential_gpu(config, CpuFamily::SevSnp)
    }

    fn snp_cpu(override_rd: Option<[u8; 64]>) -> Result<Arc<dyn AttestationProvider>, AttestError> {
        let vcek = key_or_err(
            signing_key("amd-vcek-key.der", &ECDSA_P384_SHA384_FIXED_SIGNING),
            "amd-vcek-key.der",
        )?;
        Ok(Arc::new(MockSnpCpuProvider {
            vcek,
            override_report_data: override_rd,
        }))
    }

    fn tdx_cpu() -> Result<Arc<dyn AttestationProvider>, AttestError> {
        let pck = key_or_err(
            signing_key("intel-pck-key.der", &ECDSA_P256_SHA256_FIXED_SIGNING),
            "intel-pck-key.der",
        )?;
        Ok(Arc::new(MockTdxCpuProvider {
            pck,
            override_report_data: None,
        }))
    }

    /// Signs GPU evidence with the NVIDIA leaf key. Later calls may bind a different nonce.
    struct TestGpu {
        leaf: EcdsaKeyPair,
        arch: GpuArchitecture,
        cc_on: bool,
        calls: AtomicUsize,
        rebind_after_first: bool,
    }

    impl GpuEvidenceCollector for TestGpu {
        fn collect(&self, gpu_nonce: &[u8; 32]) -> Result<GpuAttestationEvidenceV1, AttestError> {
            let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let bound = if self.rebind_after_first && call > 0 {
                [0x77u8; 32]
            } else {
                *gpu_nonce
            };
            Ok(gpu_evidence(
                &bound,
                self.arch,
                &self.leaf,
                self.cc_on,
                &gpu_chain_pem(),
            ))
        }
    }

    fn gpu(
        arch: GpuArchitecture,
        cc_on: bool,
        rebind: bool,
    ) -> Result<Arc<dyn GpuEvidenceCollector>, AttestError> {
        let leaf = key_or_err(
            signing_key("nvidia-leaf-key.der", &ECDSA_P384_SHA384_FIXED_SIGNING),
            "nvidia-leaf-key.der",
        )?;
        Ok(Arc::new(TestGpu {
            leaf,
            arch,
            cc_on,
            calls: AtomicUsize::new(0),
            rebind_after_first: rebind,
        }))
    }

    #[test]
    fn gpu_cc_provider_verifies_every_cpu_and_gpu_label() -> Result<(), AttestError> {
        let cases = [
            (snp_cpu(None)?, GpuArchitecture::HopperH100, "sev-snp-h100"),
            (
                snp_cpu(None)?,
                GpuArchitecture::BlackwellB200,
                "sev-snp-b200",
            ),
            (tdx_cpu()?, GpuArchitecture::HopperH100, "tdx-h100"),
            (tdx_cpu()?, GpuArchitecture::BlackwellB200, "tdx-b200"),
        ];
        for (cpu, arch, label) in cases {
            let provider = GpuCcProvider::new(cpu, gpu(arch, true, false)?, verifier()?)?;
            assert_eq!(provider.tier(), AssuranceTier::ConfidentialGpu);
            let tee = provider.collect_evidence_for_transcript(b"v2 transcript")?;
            assert_eq!(tee.hardware_tee_label(), label);
            assert_eq!(tee.state(), HardwareTeeState::CpuAndGpu);
            assert!(
                tee.gpu_attestation().is_some(),
                "{label} must carry GPU evidence"
            );
        }
        Ok(())
    }

    #[test]
    fn startup_probe_rejects_gpu_evidence_with_cc_mode_off() -> Result<(), AttestError> {
        let result = GpuCcProvider::new(
            snp_cpu(None)?,
            gpu(GpuArchitecture::HopperH100, false, false)?,
            verifier()?,
        );
        assert!(result.is_err());
        Ok(())
    }

    #[test]
    fn startup_probe_rejects_cpu_quote_bound_to_other_report_data() -> Result<(), AttestError> {
        let result = GpuCcProvider::new(
            snp_cpu(Some([0x42u8; 64]))?,
            gpu(GpuArchitecture::HopperH100, true, false)?,
            verifier()?,
        );
        assert!(result.is_err());
        Ok(())
    }

    #[test]
    fn runtime_rejects_gpu_evidence_bound_to_another_nonce() -> Result<(), AttestError> {
        let provider = GpuCcProvider::new(
            snp_cpu(None)?,
            gpu(GpuArchitecture::HopperH100, true, true)?,
            verifier()?,
        )?;
        let result = provider.collect_evidence_for_transcript(b"fresh transcript");
        assert!(
            matches!(result, Err(AttestError::InvalidQuote(_))),
            "{result:?}"
        );
        Ok(())
    }

    #[test]
    fn gpu_cc_provider_refuses_the_report_data_only_entry_point() -> Result<(), AttestError> {
        let provider = GpuCcProvider::new(
            snp_cpu(None)?,
            gpu(GpuArchitecture::HopperH100, true, false)?,
            verifier()?,
        )?;
        assert!(provider.collect_evidence(&[0u8; 64]).is_err());
        Ok(())
    }

    #[test]
    fn gpu_cc_provider_rejects_a_non_confidential_cpu_provider() -> Result<(), AttestError> {
        let stub: Arc<dyn AttestationProvider> = Arc::new(SovereignLocalProvider);
        let result = GpuCcProvider::new(
            stub,
            gpu(GpuArchitecture::HopperH100, true, false)?,
            verifier()?,
        );
        assert!(result.is_err());
        Ok(())
    }

    #[test]
    fn gpu_cc_stub_stays_fail_closed() {
        assert!(GpuCcStubProvider.collect_evidence(&[0u8; 64]).is_err());
    }

    #[test]
    fn verify_quote_report_data_accepts_gpu_labels_with_matching_family() -> Result<(), AttestError>
    {
        let snp = fixture_bytes("amd-snp-golden.bin");
        let tdx = fixture_bytes("tdx-golden.bin");
        verify_quote_report_data("sev-snp-h100", &snp, &golden_snp_report_data())?;
        verify_quote_report_data("sev-snp-b200", &snp, &golden_snp_report_data())?;
        verify_quote_report_data("tdx-h100", &tdx, &golden_tdx_report_data())?;
        verify_quote_report_data("tdx-b200", &tdx, &golden_tdx_report_data())?;
        assert!(verify_quote_report_data("tdx-b200", &snp, &golden_snp_report_data()).is_err());
        assert!(verify_quote_report_data("sev-snp-h100", &snp, &[0u8; 64]).is_err());
        Ok(())
    }

    /// Creates a `0o700` directory whose socket paths stay under the 104-byte `sun_path` limit.
    fn socket_dir(tag: &str) -> Result<PathBuf, AttestError> {
        let name = format!("ba-{tag}-{}", std::process::id());
        let mut dir = std::env::temp_dir().join(&name);
        if dir.join("gpu-attest.sock").as_os_str().len() >= 100 {
            dir = PathBuf::from("/tmp").join(&name);
        }
        std::fs::create_dir_all(&dir)
            .map_err(|_| AttestError::InvalidConfig("test dir".to_string()))?;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))
            .map_err(|_| AttestError::InvalidConfig("test dir mode".to_string()))?;
        Ok(dir)
    }

    /// Binds `path` and gives the socket the `0o600` mode the collector requires.
    fn bind_owner_socket(path: &Path) -> Result<UnixListener, AttestError> {
        let listener =
            UnixListener::bind(path).map_err(|_| AttestError::InvalidConfig("bind".to_string()))?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .map_err(|_| AttestError::InvalidConfig("socket mode".to_string()))?;
        Ok(listener)
    }

    #[test]
    fn socket_collector_reports_busy_while_a_collection_is_in_flight() {
        let collector = NvidiaCcSocketCollector::new_for_test(
            PathBuf::from("/nonexistent/x.sock"),
            Duration::from_secs(1),
        );
        let _held = collector.in_flight.lock().ok();
        let result = collector.collect(&[0u8; 32]);
        assert!(matches!(result, Err(AttestError::Busy)), "{result:?}");
    }

    #[test]
    fn socket_collector_round_trips_one_evidence_line() -> Result<(), AttestError> {
        let dir = socket_dir("rt")?;
        let path = dir.join(GPU_SOCKET_FILE);
        let listener = bind_owner_socket(&path)?;
        let leaf = key_or_err(
            signing_key("nvidia-leaf-key.der", &ECDSA_P384_SHA384_FIXED_SIGNING),
            "leaf",
        )?;
        let nonce = [0x21u8; 32];
        let evidence = gpu_evidence(
            &nonce,
            GpuArchitecture::HopperH100,
            &leaf,
            true,
            &gpu_chain_pem(),
        );
        let body = serde_json::to_vec(&evidence)
            .map_err(|_| AttestError::InvalidConfig("encode".to_string()))?;
        let server = std::thread::spawn(move || -> std::io::Result<String> {
            let (mut stream, _) = listener.accept()?;
            let mut request = String::new();
            BufReader::new(stream.try_clone()?).read_line(&mut request)?;
            stream.write_all(&body)?;
            stream.write_all(b"\n")?;
            Ok(request)
        });
        let collector = NvidiaCcSocketCollector::new_for_test(path.clone(), Duration::from_secs(5));
        let got = collector.collect(&nonce)?;
        let request = server
            .join()
            .map_err(|_| AttestError::InvalidConfig("server panicked".to_string()))?
            .map_err(|_| AttestError::InvalidConfig("server io".to_string()))?;
        assert!(request.contains(&hex::encode(nonce)));
        assert_eq!(got.device_count, 1);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    fn one_shot_server(
        path: &Path,
        reply: Vec<u8>,
        delay: Duration,
    ) -> Result<std::thread::JoinHandle<()>, AttestError> {
        let listener = bind_owner_socket(path)?;
        Ok(std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut sink = [0u8; 1024];
                let _ = stream.read(&mut sink);
                std::thread::sleep(delay);
                let _ = stream.write_all(&reply);
            }
        }))
    }

    #[test]
    fn socket_collector_rejects_overlong_and_unterminated_frames() -> Result<(), AttestError> {
        let dir = socket_dir("frames")?;
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("overlong", vec![b'a'; MAX_GPU_RESPONSE_BYTES + 1]),
            (
                "frame one byte over the cap with its newline",
                [vec![b'a'; MAX_GPU_RESPONSE_BYTES], b"\n".to_vec()].concat(),
            ),
            ("unterminated", b"{\"partial\":".to_vec()),
            ("bytes after the newline", b"{}\njunk".to_vec()),
        ];
        for (index, (name, reply)) in cases.into_iter().enumerate() {
            let path = dir.join(format!("case-{index}.sock"));
            let handle = one_shot_server(&path, reply, Duration::ZERO)?;
            let collector =
                NvidiaCcSocketCollector::new_for_test(path.clone(), Duration::from_secs(5));
            let result = collector.collect(&[0u8; 32]);
            assert!(result.is_err(), "case {name} must be rejected: {result:?}");
            let _ = handle.join();
        }
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn socket_collector_revalidates_socket_mode_on_each_connection() -> Result<(), AttestError> {
        let dir = socket_dir("revalidate")?;
        let path = dir.join(GPU_SOCKET_FILE);
        let _listener = bind_owner_socket(&path)?;
        let collector = NvidiaCcSocketCollector::new_for_test(path.clone(), Duration::from_secs(1));
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644))
            .map_err(|_| AttestError::InvalidConfig("socket mode".to_string()))?;
        let result = collector.collect(&[0u8; 32]);
        assert!(
            matches!(result, Err(AttestError::InvalidConfig(_))),
            "{result:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn socket_collector_times_out_on_a_silent_peer() -> Result<(), AttestError> {
        let dir = socket_dir("slow")?;
        let path = dir.join(GPU_SOCKET_FILE);
        let handle = one_shot_server(&path, Vec::new(), Duration::from_secs(2))?;
        let collector =
            NvidiaCcSocketCollector::new_for_test(path.clone(), Duration::from_millis(200));
        let result = collector.collect(&[0u8; 32]);
        assert!(matches!(result, Err(AttestError::Timeout)), "{result:?}");
        let _ = handle.join();
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn socket_collector_constructor_rejects_bad_directory_modes() -> Result<(), AttestError> {
        let dir = socket_dir("modes")?;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755))
            .map_err(|_| AttestError::InvalidConfig("mode".to_string()))?;
        assert!(NvidiaCcSocketCollector::new(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn freshness_clock_is_after_the_epoch() -> Result<(), AttestError> {
        assert!(unix_now()? > 0);
        assert!(
            i64::try_from(unix_now()?).unwrap_or_default()
                > i64::try_from(TEST_NOW).unwrap_or_default()
        );
        Ok(())
    }
}
