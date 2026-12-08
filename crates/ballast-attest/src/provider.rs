// SPDX-License-Identifier: Apache-2.0

//! Hardware/software attestation providers and the crate-sealed [`VerifiedTee`] token.

use crate::AttestError;
use ballast_core::{AssuranceTier, HardwareTeeState};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
#[cfg(target_os = "linux")]
use rustix::fs::fstatfs;
#[cfg(any(target_os = "linux", test))]
use rustix::fs::open;
#[cfg(unix)]
use rustix::fs::{mkdirat, openat, Mode, OFlags};
use std::collections::hash_map::RandomState;
use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::fd::{AsFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(test)]
use std::sync::Arc;
use std::sync::Mutex;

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
        }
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
    match hardware_tee {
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
