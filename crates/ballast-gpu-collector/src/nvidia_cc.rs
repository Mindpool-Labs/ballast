// SPDX-License-Identifier: Apache-2.0

//! Turnkey NVIDIA Confidential Computing hardware adapter and host preflight inspection.
//!
//! Reads Linux procfs/sysfs/dev host readiness without following symlinks and adapts
//! vendor-style NVIDIA CC JSON evidence into validated [`GpuAttestBatchResponseV1`] frames.

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ballast_core::schema::{
    parse_json_no_duplicate_keys, GpuArchitecture, GpuAttestBatchResponseV1,
    GpuAttestationEvidenceV1, GPU_ATTESTATION_SCHEMA_VERSION, GPU_ATTEST_BATCH_SCHEMA_VERSION,
    MAX_GPU_DEVICES,
};
use ballast_crypto::constant_time_eq;
use rustix::fs::{fstat, open, openat, FileType, Mode, OFlags};
use serde::{Deserialize, Serialize};

use crate::error::{schema_code, CollectorError};
use crate::transport::{
    encode_request, BatchFuture, CommandBridgeTransport, GpuSpdmTransport, MAX_GPU_RESPONSE_BYTES,
};

const PROC_NVIDIA_DIR: &str = "/proc/driver/nvidia";
const CONFIGFS_TSM_REPORT_DIR: &str = "/sys/kernel/config/tsm/report";
const DEV_DIR: &str = "/dev";
const MAX_VERSION_BYTES: u64 = 4096;
const MAX_PARAMS_BYTES: u64 = 16_384;
const GPU_NONCE_PLACEHOLDER: &str = "{GPU_NONCE_HEX}";

/// Host readiness status for NVIDIA Confidential Computing GPU attestation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct NvidiaCcHostStatus {
    pub os_linux: bool,
    pub driver_version: Option<String>,
    pub cc_mode_enabled: bool,
    pub configfs_tsm_available: bool,
    pub gpu_device_count: u8,
    pub cc_ready: bool,
}

/// Inspects the local host for NVIDIA Confidential Computing readiness.
#[must_use]
pub fn inspect_nvidia_cc_host() -> NvidiaCcHostStatus {
    inspect_nvidia_cc_host_impl(
        Path::new(PROC_NVIDIA_DIR),
        Path::new(CONFIGFS_TSM_REPORT_DIR),
        Path::new(DEV_DIR),
        cfg!(target_os = "linux"),
        false,
    )
}

#[cfg(test)]
fn inspect_nvidia_cc_host_at(
    proc_nvidia: &Path,
    tsm_dir: &Path,
    dev_dir: &Path,
    is_linux: bool,
) -> NvidiaCcHostStatus {
    inspect_nvidia_cc_host_impl(proc_nvidia, tsm_dir, dev_dir, is_linux, true)
}

fn inspect_nvidia_cc_host_impl(
    proc_nvidia: &Path,
    tsm_dir: &Path,
    dev_dir: &Path,
    is_linux: bool,
    allow_regular_dev_files: bool,
) -> NvidiaCcHostStatus {
    let (driver_version, cc_mode_enabled) = if let Some(proc_fd) = open_nofollow_dir(proc_nvidia) {
        let version = read_bounded_regular_file_at(&proc_fd, "version", MAX_VERSION_BYTES)
            .and_then(|text| parse_driver_version(&text));
        let cc_mode = read_bounded_regular_file_at(&proc_fd, "params", MAX_PARAMS_BYTES)
            .is_some_and(|text| has_cc_mode_param(&text));
        (version, cc_mode)
    } else {
        (None, false)
    };

    let configfs_tsm_available = open_nofollow_dir(tsm_dir).is_some();
    let gpu_device_count = count_gpu_devices(dev_dir, allow_regular_dev_files);
    let cc_ready = is_linux
        && driver_version.is_some()
        && cc_mode_enabled
        && configfs_tsm_available
        && gpu_device_count > 0;

    NvidiaCcHostStatus {
        os_linux: is_linux,
        driver_version,
        cc_mode_enabled,
        configfs_tsm_available,
        gpu_device_count,
        cc_ready,
    }
}

fn open_nofollow_dir(path: &Path) -> Option<OwnedFd> {
    let fd = open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::DIRECTORY | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    let stat = fstat(&fd).ok()?;
    if FileType::from_raw_mode(stat.st_mode) == FileType::Directory {
        Some(fd)
    } else {
        None
    }
}

fn read_bounded_regular_file_at(dir_fd: &OwnedFd, name: &str, max_bytes: u64) -> Option<String> {
    let fd = openat(
        dir_fd,
        name,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    let file = File::from(fd);
    let stat = fstat(&file).ok()?;
    if !FileType::from_raw_mode(stat.st_mode).is_file() {
        return None;
    }
    let limit = max_bytes.checked_add(1)?;
    let mut buf = Vec::new();
    file.take(limit).read_to_end(&mut buf).ok()?;
    if u64::try_from(buf.len()).ok()? > max_bytes {
        return None;
    }
    String::from_utf8(buf).ok()
}

fn parse_driver_version(text: &str) -> Option<String> {
    let line = text.lines().next().map(str::trim).unwrap_or_default();
    if line.is_empty() {
        None
    } else {
        Some(line.to_string())
    }
}

fn has_cc_mode_param(text: &str) -> bool {
    let mut saw_enabled = false;
    for line in text.lines() {
        let Some((key, value)) = line.trim().split_once(':') else {
            continue;
        };
        let key = key.trim();
        let value = value.trim();
        if matches!(
            key,
            "ConfidentialCompute" | "NvRegEnableConfidentialCompute" | "CCMode"
        ) {
            if value == "1" {
                saw_enabled = true;
            } else {
                // Any disabled, conflicting, or unknown CC parameter fails closed.
                return false;
            }
        }
    }
    saw_enabled
}

fn count_gpu_devices(dev_dir: &Path, allow_regular_dev_files: bool) -> u8 {
    let Some(dir_fd) = open_nofollow_dir(dev_dir) else {
        return 0;
    };
    let mut count: u8 = 0;
    for idx in 0..MAX_GPU_DEVICES {
        let dev_name = format!("nvidia{idx}");
        let Ok(fd) = openat(
            &dir_fd,
            &dev_name,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        ) else {
            continue;
        };
        let Ok(stat) = fstat(&fd) else {
            continue;
        };
        let ft = FileType::from_raw_mode(stat.st_mode);
        if ft == FileType::CharacterDevice || (allow_regular_dev_files && ft.is_file()) {
            count = count.saturating_add(1);
        }
    }
    count
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NvidiaEvidencePayloadV1 {
    nonce_hex: String,
    gpus: Vec<NvidiaGpuEvidenceItemV1>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NvidiaGpuEvidenceItemV1 {
    architecture: String,
    cc_mode: bool,
    spdm_request_base64: String,
    spdm_response_base64: String,
    cert_chain_pem: String,
}

fn parse_gpu_architecture(raw: &str) -> Result<GpuArchitecture, CollectorError> {
    match raw {
        "hopper-h100" | "GH100" | "H100" => Ok(GpuArchitecture::HopperH100),
        "blackwell-b200" | "GB200" | "B200" => Ok(GpuArchitecture::BlackwellB200),
        _ => Err(CollectorError::HelperOutput("gpu_architecture")),
    }
}

fn decode_lower_hex_32(raw: &str) -> Option<[u8; 32]> {
    if raw.len() != 64 || !raw.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let bytes = hex::decode(raw).ok()?;
    <[u8; 32]>::try_from(bytes.as_slice()).ok()
}

/// Parses vendor/NVIDIA CC JSON evidence and validates it into a [`GpuAttestBatchResponseV1`].
///
/// # Errors
/// Returns [`CollectorError::HelperOutput`] on oversized payloads, malformed JSON, duplicate keys,
/// unknown fields, missing or mismatched `nonce_hex`, disabled or missing `cc_mode`, unsupported
/// or mixed architectures, or failed batch structural validation.
pub fn parse_nvidia_evidence_json(
    bytes: &[u8],
    expected_nonce_hex: &str,
) -> Result<GpuAttestBatchResponseV1, CollectorError> {
    if bytes.len() > MAX_GPU_RESPONSE_BYTES {
        return Err(CollectorError::HelperOutput("response_too_large"));
    }
    let expected_nonce = decode_lower_hex_32(expected_nonce_hex)
        .ok_or(CollectorError::HelperOutput("nonce_mismatch"))?;

    let payload: NvidiaEvidencePayloadV1 = parse_json_no_duplicate_keys(bytes)
        .map_err(|err| CollectorError::HelperOutput(schema_code(&err)))?;

    let actual_nonce = decode_lower_hex_32(&payload.nonce_hex)
        .ok_or(CollectorError::HelperOutput("nonce_mismatch"))?;
    if !constant_time_eq(&actual_nonce, &expected_nonce) {
        return Err(CollectorError::HelperOutput("nonce_mismatch"));
    }

    let device_count = u8::try_from(payload.gpus.len())
        .map_err(|_| CollectorError::HelperOutput("device_count"))?;
    if !(1..=MAX_GPU_DEVICES).contains(&device_count) {
        return Err(CollectorError::HelperOutput("device_count"));
    }

    let mut gpus = Vec::with_capacity(payload.gpus.len());
    for item in payload.gpus {
        if !item.cc_mode {
            return Err(CollectorError::HelperOutput("cc_mode_disabled"));
        }
        let gpu_architecture = parse_gpu_architecture(&item.architecture)?;
        gpus.push(GpuAttestationEvidenceV1 {
            schema_version: GPU_ATTESTATION_SCHEMA_VERSION.to_string(),
            device_count,
            gpu_architecture,
            spdm_request_base64: item.spdm_request_base64,
            spdm_response_base64: item.spdm_response_base64,
            cert_chain_pem: item.cert_chain_pem,
        });
    }

    let batch = GpuAttestBatchResponseV1 {
        schema_version: GPU_ATTEST_BATCH_SCHEMA_VERSION.to_string(),
        gpus,
    };
    batch
        .validate()
        .map_err(|err| CollectorError::HelperOutput(schema_code(&err)))?;
    Ok(batch)
}

/// Transport that runs a pinned NVIDIA CC evidence helper and adapts its JSON output.
pub struct NvidiaCcAdapterTransport {
    inner: CommandBridgeTransport,
}

impl fmt::Debug for NvidiaCcAdapterTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Helper arguments and environment names are operator input. They are never printed.
        f.debug_struct("NvidiaCcAdapterTransport")
            .field("helper_bin", &self.inner.helper_bin())
            .field("timeout", &self.inner.timeout())
            .finish_non_exhaustive()
    }
}

impl NvidiaCcAdapterTransport {
    /// Validates the NVIDIA CC helper configuration and verifies the helper executable once.
    ///
    /// # Errors
    /// Returns [`CollectorError::HardwareTeeUnavailable`] on non-Linux hosts,
    /// [`CollectorError::Config`] for malformed configuration,
    /// [`CollectorError::Insecure`] for an unsafe directory or non-regular leaf, and
    /// [`CollectorError::Helper`] for a non-executable helper or a digest mismatch.
    pub fn new(
        helper_bin: PathBuf,
        helper_sha256: String,
        helper_args: Vec<String>,
        helper_env: Vec<String>,
        timeout: Duration,
    ) -> Result<Self, CollectorError> {
        #[cfg(all(not(target_os = "linux"), not(test)))]
        {
            let _ = (helper_bin, helper_sha256, helper_args, helper_env, timeout);
            Err(CollectorError::HardwareTeeUnavailable)
        }
        #[cfg(any(target_os = "linux", test))]
        {
            let inner = CommandBridgeTransport::new(
                helper_bin,
                helper_sha256,
                helper_args,
                helper_env,
                timeout,
            )?;
            Ok(Self { inner })
        }
    }

    async fn collect_inner(
        &self,
        gpu_nonce: &[u8; 32],
        deadline: Instant,
    ) -> Result<GpuAttestBatchResponseV1, CollectorError> {
        let gpu_nonce_hex = hex::encode(gpu_nonce);
        let request = encode_request(gpu_nonce)?;
        let resolved_args: Vec<String> = self
            .inner
            .helper_args()
            .iter()
            .map(|arg| arg.replace(GPU_NONCE_PLACEHOLDER, &gpu_nonce_hex))
            .collect();
        let stdout = self
            .inner
            .run_raw_helper(&request, &resolved_args, deadline)
            .await?;
        parse_nvidia_evidence_json(&stdout, &gpu_nonce_hex)
    }
}

impl GpuSpdmTransport for NvidiaCcAdapterTransport {
    fn collect_batch<'a>(&'a self, gpu_nonce: &'a [u8; 32], deadline: Instant) -> BatchFuture<'a> {
        Box::pin(self.collect_inner(gpu_nonce, deadline))
    }
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File};
    use std::os::unix::fs::{symlink, PermissionsExt};
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    use ballast_crypto::sha256_reader;

    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn scratch() -> Result<(tempfile::TempDir, PathBuf), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let canonical = fs::canonicalize(dir.path())?;
        Ok((dir, canonical))
    }

    fn setup_mock_host(
        base: &Path,
        params_body: &str,
        gpu_count: u8,
    ) -> Result<(PathBuf, PathBuf, PathBuf), Box<dyn std::error::Error>> {
        let proc_nvidia = base.join("proc_nvidia");
        let tsm_dir = base.join("tsm_report");
        let dev_dir = base.join("dev");
        fs::create_dir(&proc_nvidia)?;
        fs::create_dir(&tsm_dir)?;
        fs::create_dir(&dev_dir)?;
        fs::write(
            proc_nvidia.join("version"),
            "NVRM version: NVIDIA UNIX x86_64 Kernel Module  550.90.07  Tue Jun  4 17:45:43 UTC 2024\nGCC version:  gcc 12.3.0\n",
        )?;
        fs::write(proc_nvidia.join("params"), params_body)?;
        for idx in 0..gpu_count {
            fs::write(dev_dir.join(format!("nvidia{idx}")), b"")?;
        }
        Ok((proc_nvidia, tsm_dir, dev_dir))
    }

    fn sample_pem() -> &'static str {
        "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n"
    }

    fn valid_item_json(arch: &str, cc_mode_fragment: &str) -> String {
        let req = "A".repeat(8);
        let resp = "A".repeat(192);
        let pem = sample_pem().replace('\n', "\\n");
        format!(
            "{{\"architecture\":\"{arch}\"{cc_mode_fragment},\"spdm_request_base64\":\"{req}\",\"spdm_response_base64\":\"{resp}\",\"cert_chain_pem\":\"{pem}\"}}"
        )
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

    #[test]
    fn host_inspection_reports_ready_on_valid_mock_linux_dirs() -> TestResult {
        let (_dir, base) = scratch()?;
        let (proc_nvidia, tsm_dir, dev_dir) = setup_mock_host(
            &base,
            "ResmanDebugLevel: 4294967295\nConfidentialCompute: 1\n",
            2,
        )?;
        let status = inspect_nvidia_cc_host_at(&proc_nvidia, &tsm_dir, &dev_dir, true);
        assert!(status.os_linux);
        assert!(status.driver_version.is_some());
        assert!(status.cc_mode_enabled);
        assert!(status.configfs_tsm_available);
        assert_eq!(status.gpu_device_count, 2);
        assert!(status.cc_ready);

        // Alternative NVIDIA driver parameter names are also accepted.
        fs::write(
            proc_nvidia.join("params"),
            "NvRegEnableConfidentialCompute: 1\n",
        )?;
        assert!(inspect_nvidia_cc_host_at(&proc_nvidia, &tsm_dir, &dev_dir, true).cc_ready);

        fs::write(proc_nvidia.join("params"), "CCMode: 1\n")?;
        assert!(inspect_nvidia_cc_host_at(&proc_nvidia, &tsm_dir, &dev_dir, true).cc_ready);
        Ok(())
    }

    #[test]
    fn host_inspection_reports_not_ready_for_disabled_cc_missing_tsm_and_non_linux() -> TestResult {
        let (_dir, base) = scratch()?;
        let (proc_nvidia, tsm_dir, dev_dir) =
            setup_mock_host(&base, "ConfidentialCompute: 0\n", 1)?;

        let disabled = inspect_nvidia_cc_host_at(&proc_nvidia, &tsm_dir, &dev_dir, true);
        assert!(!disabled.cc_mode_enabled);
        assert!(!disabled.cc_ready);

        fs::write(proc_nvidia.join("params"), "ConfidentialCompute: 1\n")?;
        let non_linux = inspect_nvidia_cc_host_at(&proc_nvidia, &tsm_dir, &dev_dir, false);
        assert!(!non_linux.os_linux);
        assert!(!non_linux.cc_ready);

        let missing_tsm = base.join("missing_tsm");
        let no_tsm = inspect_nvidia_cc_host_at(&proc_nvidia, &missing_tsm, &dev_dir, true);
        assert!(!no_tsm.configfs_tsm_available);
        assert!(!no_tsm.cc_ready);
        Ok(())
    }

    #[test]
    fn host_inspection_rejects_symlinks() -> TestResult {
        let (_dir, base) = scratch()?;
        let (proc_nvidia, tsm_dir, dev_dir) =
            setup_mock_host(&base, "ConfidentialCompute: 1\n", 0)?;

        let real_dev = base.join("real_gpu");
        fs::write(&real_dev, b"")?;
        symlink(&real_dev, dev_dir.join("nvidia0"))?;
        let sym_dev_status = inspect_nvidia_cc_host_at(&proc_nvidia, &tsm_dir, &dev_dir, true);
        assert_eq!(sym_dev_status.gpu_device_count, 0);
        assert!(!sym_dev_status.cc_ready);

        fs::write(dev_dir.join("nvidia1"), b"")?;
        let sym_tsm = base.join("sym_tsm");
        symlink(&tsm_dir, &sym_tsm)?;
        let sym_tsm_status = inspect_nvidia_cc_host_at(&proc_nvidia, &sym_tsm, &dev_dir, true);
        assert!(!sym_tsm_status.configfs_tsm_available);
        assert!(!sym_tsm_status.cc_ready);

        let sym_params_target = base.join("real_params");
        fs::write(&sym_params_target, "ConfidentialCompute: 1\n")?;
        fs::remove_file(proc_nvidia.join("params"))?;
        symlink(&sym_params_target, proc_nvidia.join("params"))?;
        let sym_params_status = inspect_nvidia_cc_host_at(&proc_nvidia, &tsm_dir, &dev_dir, true);
        assert!(!sym_params_status.cc_mode_enabled);
        assert!(!sym_params_status.cc_ready);

        let sym_ver_target = base.join("real_version");
        fs::write(&sym_ver_target, "550.90.07\n")?;
        fs::remove_file(proc_nvidia.join("version"))?;
        symlink(&sym_ver_target, proc_nvidia.join("version"))?;
        let sym_ver_status = inspect_nvidia_cc_host_at(&proc_nvidia, &tsm_dir, &dev_dir, true);
        assert_eq!(sym_ver_status.driver_version, None);
        assert!(!sym_ver_status.cc_ready);
        Ok(())
    }

    #[test]
    fn parse_evidence_accepts_h100_and_b200_multigpu_batches() -> TestResult {
        let nonce_hex = hex::encode([0xabu8; 32]);
        let h100_item1 = valid_item_json("GH100", ",\"cc_mode\":true");
        let h100_item2 = valid_item_json("hopper-h100", ",\"cc_mode\":true");
        let h100_payload =
            format!("{{\"nonce_hex\":\"{nonce_hex}\",\"gpus\":[{h100_item1},{h100_item2}]}}");
        let h100_batch = parse_nvidia_evidence_json(h100_payload.as_bytes(), &nonce_hex)?;
        assert_eq!(h100_batch.gpus.len(), 2);
        for gpu in &h100_batch.gpus {
            assert_eq!(gpu.device_count, 2);
            assert_eq!(gpu.gpu_architecture, GpuArchitecture::HopperH100);
        }

        let b200_item1 = valid_item_json("GB200", ",\"cc_mode\":true");
        let b200_item2 = valid_item_json("blackwell-b200", ",\"cc_mode\":true");
        let b200_payload =
            format!("{{\"nonce_hex\":\"{nonce_hex}\",\"gpus\":[{b200_item1},{b200_item2}]}}");
        let b200_batch = parse_nvidia_evidence_json(b200_payload.as_bytes(), &nonce_hex)?;
        assert_eq!(b200_batch.gpus.len(), 2);
        for gpu in &b200_batch.gpus {
            assert_eq!(gpu.device_count, 2);
            assert_eq!(gpu.gpu_architecture, GpuArchitecture::BlackwellB200);
        }
        Ok(())
    }

    #[test]
    fn parse_evidence_rejects_invalid_batches() {
        let nonce_hex = hex::encode([0x11u8; 32]);
        let wrong_nonce = hex::encode([0x22u8; 32]);

        let cc_false = format!(
            "{{\"nonce_hex\":\"{nonce_hex}\",\"gpus\":[{}]}}",
            valid_item_json("GH100", ",\"cc_mode\":false")
        );
        assert_eq!(
            parse_nvidia_evidence_json(cc_false.as_bytes(), &nonce_hex).err(),
            Some(CollectorError::HelperOutput("cc_mode_disabled"))
        );

        let mismatch_nonce = format!(
            "{{\"nonce_hex\":\"{wrong_nonce}\",\"gpus\":[{}]}}",
            valid_item_json("H100", ",\"cc_mode\":true")
        );
        assert_eq!(
            parse_nvidia_evidence_json(mismatch_nonce.as_bytes(), &nonce_hex).err(),
            Some(CollectorError::HelperOutput("nonce_mismatch"))
        );

        let missing_nonce = format!(
            "{{\"gpus\":[{}]}}",
            valid_item_json("GH100", ",\"cc_mode\":true")
        );
        assert!(parse_nvidia_evidence_json(missing_nonce.as_bytes(), &nonce_hex).is_err());

        let missing_cc_mode = format!(
            "{{\"nonce_hex\":\"{nonce_hex}\",\"gpus\":[{}]}}",
            valid_item_json("GH100", "")
        );
        assert!(parse_nvidia_evidence_json(missing_cc_mode.as_bytes(), &nonce_hex).is_err());

        let mixed_arch = format!(
            "{{\"nonce_hex\":\"{nonce_hex}\",\"gpus\":[{},{}]}}",
            valid_item_json("GH100", ",\"cc_mode\":true"),
            valid_item_json("GB200", ",\"cc_mode\":true")
        );
        assert_eq!(
            parse_nvidia_evidence_json(mixed_arch.as_bytes(), &nonce_hex).err(),
            Some(CollectorError::HelperOutput("invalid_field"))
        );

        let unknown_arch = format!(
            "{{\"nonce_hex\":\"{nonce_hex}\",\"gpus\":[{}]}}",
            valid_item_json("L40S", ",\"cc_mode\":true")
        );
        assert_eq!(
            parse_nvidia_evidence_json(unknown_arch.as_bytes(), &nonce_hex).err(),
            Some(CollectorError::HelperOutput("gpu_architecture"))
        );

        let unknown_field = format!(
            "{{\"extra\":1,\"nonce_hex\":\"{nonce_hex}\",\"gpus\":[{}]}}",
            valid_item_json("GH100", ",\"cc_mode\":true")
        );
        assert_eq!(
            parse_nvidia_evidence_json(unknown_field.as_bytes(), &nonce_hex).err(),
            Some(CollectorError::HelperOutput("json"))
        );

        let dup_keys = format!(
            "{{\"nonce_hex\":\"{nonce_hex}\",\"nonce_hex\":\"{nonce_hex}\",\"gpus\":[{}]}}",
            valid_item_json("GH100", "")
        );
        assert_eq!(
            parse_nvidia_evidence_json(dup_keys.as_bytes(), &nonce_hex).err(),
            Some(CollectorError::HelperOutput("duplicate_key"))
        );

        let empty_gpus = format!("{{\"nonce_hex\":\"{nonce_hex}\",\"gpus\":[]}}");
        assert_eq!(
            parse_nvidia_evidence_json(empty_gpus.as_bytes(), &nonce_hex).err(),
            Some(CollectorError::HelperOutput("device_count"))
        );
    }

    #[tokio::test]
    async fn adapter_transport_substitutes_nonce_and_validates_batch() -> TestResult {
        let (_dir, base) = scratch()?;
        let seen_stdin = base.join("stdin.json");
        let helper = base.join("nvidia-cc-helper");
        let req = "A".repeat(8);
        let resp = "A".repeat(192);
        let pem = sample_pem().replace('\n', "\\\\n");
        let script = format!(
            "#!/bin/sh\ncat > \"$1\"\nprintf '{{\"nonce_hex\":\"%s\",\"gpus\":[{{\"architecture\":\"GH100\",\"cc_mode\":true,\"spdm_request_base64\":\"{req}\",\"spdm_response_base64\":\"{resp}\",\"cert_chain_pem\":\"{pem}\"}}]}}\\n' \"$2\"\n"
        );
        write_script(&helper, &script, 0o755)?;
        let pin = digest_of(&helper)?;
        let transport = NvidiaCcAdapterTransport::new(
            helper,
            pin,
            vec![
                seen_stdin.to_string_lossy().into_owned(),
                "{GPU_NONCE_HEX}".to_string(),
            ],
            Vec::new(),
            Duration::from_millis(2000),
        )?;

        let nonce = [0x42u8; 32];
        let expected_nonce_hex = hex::encode(nonce);
        let deadline = Instant::now()
            .checked_add(Duration::from_millis(4000))
            .unwrap_or_else(Instant::now);
        let batch = transport.collect_batch(&nonce, deadline).await?;
        assert_eq!(batch.gpus.len(), 1);
        let first = batch.gpus.first().ok_or("missing gpu evidence")?;
        assert_eq!(first.gpu_architecture, GpuArchitecture::HopperH100);
        assert_eq!(first.device_count, 1);

        let stdin_contents = fs::read_to_string(&seen_stdin)?;
        assert!(stdin_contents.contains(&expected_nonce_hex));
        Ok(())
    }

    #[test]
    fn host_inspection_caps_gpu_count_at_16_and_rejects_fifo_and_dir_symlinks() -> TestResult {
        let (_dir, base) = scratch()?;
        let (proc_nvidia, tsm_dir, dev_dir) =
            setup_mock_host(&base, "ConfidentialCompute: 1\n", 16)?;
        // nvidia16 must not be counted beyond 0..=15.
        fs::write(dev_dir.join("nvidia16"), b"")?;
        let status = inspect_nvidia_cc_host_at(&proc_nvidia, &tsm_dir, &dev_dir, true);
        assert_eq!(status.gpu_device_count, 16);
        assert!(status.cc_ready);

        // Symlinked dev_dir must report 0 GPUs.
        let sym_dev = base.join("sym_dev");
        symlink(&dev_dir, &sym_dev)?;
        let sym_dev_dir_status = inspect_nvidia_cc_host_at(&proc_nvidia, &tsm_dir, &sym_dev, true);
        assert_eq!(sym_dev_dir_status.gpu_device_count, 0);
        assert!(!sym_dev_dir_status.cc_ready);

        // FIFO at proc_nvidia/version must be rejected without blocking.
        fs::remove_file(proc_nvidia.join("version"))?;
        let made = std::process::Command::new("mkfifo")
            .arg(proc_nvidia.join("version"))
            .status()?;
        assert!(made.success(), "mkfifo failed");
        let fifo_status = inspect_nvidia_cc_host_at(&proc_nvidia, &tsm_dir, &dev_dir, true);
        assert_eq!(fifo_status.driver_version, None);
        assert!(!fifo_status.cc_ready);
        Ok(())
    }

    #[test]
    fn parse_evidence_accepts_h100_and_b200_aliases_and_rejects_over_16() -> TestResult {
        let nonce_hex = hex::encode([0x55u8; 32]);
        let h100 = format!(
            "{{\"nonce_hex\":\"{nonce_hex}\",\"gpus\":[{}]}}",
            valid_item_json("H100", ",\"cc_mode\":true")
        );
        let h100_batch = parse_nvidia_evidence_json(h100.as_bytes(), &nonce_hex)?;
        assert_eq!(
            h100_batch.gpus.first().map(|g| g.gpu_architecture),
            Some(GpuArchitecture::HopperH100)
        );

        let b200 = format!(
            "{{\"nonce_hex\":\"{nonce_hex}\",\"gpus\":[{}]}}",
            valid_item_json("B200", ",\"cc_mode\":true")
        );
        let b200_batch = parse_nvidia_evidence_json(b200.as_bytes(), &nonce_hex)?;
        assert_eq!(
            b200_batch.gpus.first().map(|g| g.gpu_architecture),
            Some(GpuArchitecture::BlackwellB200)
        );

        let item = valid_item_json("GH100", ",\"cc_mode\":true");
        let seventeen: Vec<&str> = vec![item.as_str(); 17];
        let over_cap = format!(
            "{{\"nonce_hex\":\"{nonce_hex}\",\"gpus\":[{}]}}",
            seventeen.join(",")
        );
        assert_eq!(
            parse_nvidia_evidence_json(over_cap.as_bytes(), &nonce_hex).err(),
            Some(CollectorError::HelperOutput("device_count"))
        );
        Ok(())
    }

    #[tokio::test]
    async fn adapter_transport_rejects_mismatched_nonce_and_hides_args_in_debug() -> TestResult {
        let (_dir, base) = scratch()?;
        let helper = base.join("nvidia-cc-bad-nonce");
        let wrong_nonce = hex::encode([0xffu8; 32]);
        let item = valid_item_json("GH100", ",\"cc_mode\":true");
        let script = format!(
            "#!/bin/sh\ncat <<'EOF'\n{{\"nonce_hex\":\"{wrong_nonce}\",\"gpus\":[{item}]}}\nEOF\n"
        );
        write_script(&helper, &script, 0o755)?;
        let pin = digest_of(&helper)?;
        let secret_arg = "SECRET-ARG-MARKER".to_string();
        let transport = NvidiaCcAdapterTransport::new(
            helper,
            pin,
            vec![secret_arg.clone()],
            Vec::new(),
            Duration::from_millis(2000),
        )?;
        assert!(!format!("{transport:?}").contains(&secret_arg));

        let deadline = Instant::now()
            .checked_add(Duration::from_millis(4000))
            .unwrap_or_else(Instant::now);
        let result = transport.collect_batch(&[0x11u8; 32], deadline).await;
        assert_eq!(
            result.err(),
            Some(CollectorError::HelperOutput("nonce_mismatch"))
        );
        Ok(())
    }
}
