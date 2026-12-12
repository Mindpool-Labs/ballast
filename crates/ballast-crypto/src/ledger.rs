// SPDX-License-Identifier: Apache-2.0

//! Fail-closed streaming verification for durable JSONL OAGS inference receipt ledgers.

use crate::receipt::{parse_verifying_key_base64, verify_attestation};
use crate::{constant_time_eq, sha256_hex, CryptoError, Result};
use ballast_core::schema::{parse_json_no_duplicate_keys, AttestationBundleV1, InferenceReceiptV1};
use ballast_core::AssuranceTier;
use serde::Serialize;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

/// Maximum ledger bytes accepted per segment in one verification pass (64 MiB).
pub const MAX_LEDGER_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum single JSONL line length in bytes (256 KiB).
pub const MAX_LEDGER_LINE_BYTES: usize = 256 * 1024;
/// Maximum number of ordered ledger segments accepted in one verification pass.
pub const MAX_LEDGER_SEGMENTS: usize = 10_000;

/// Verified summary returned after checking a full JSONL receipt ledger.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VerifiedLedgerSummary {
    pub verified: bool,
    pub boot_bundle_verified: bool,
    pub assurance_tier: AssuranceTier,
    pub fips_mode: bool,
    pub model_id: String,
    pub model_manifest_sha256: String,
    pub receipt_count: u64,
    pub last_seq: u64,
    pub head_sha256: Option<String>,
}

/// Optional external checkpoint assertions to detect trailing receipt truncation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LedgerCheckpoint {
    pub policy: crate::receipt::VerificationPolicy,
    /// Fail closed if `last_seq < expected_min_seq`.
    pub expected_min_seq: Option<u64>,
    /// Fail closed if `head_sha256` does not match this 64-character lowercase hex digest.
    pub expected_head_sha256: Option<String>,
}

/// Verifies a durable JSONL receipt ledger file against `pubkey_base64`.
///
/// Rejects symlinks and non-regular files fail-closed before reading. Uses `O_NONBLOCK`
/// on Unix so a replacement FIFO cannot block before descriptor validation.
///
/// # Errors
/// Returns [`CryptoError`] if the file is not a regular file, exceeds size bounds,
/// fails boot attestation verification, fails checkpoint assertions, or contains any
/// tampered or broken receipt chain link.
pub fn verify_receipt_ledger_file(
    path: &Path,
    pubkey_base64: &str,
) -> Result<VerifiedLedgerSummary> {
    verify_receipt_ledger_file_with_checkpoint(path, pubkey_base64, &LedgerCheckpoint::default())
}

/// Verifies a durable JSONL receipt ledger file against `pubkey_base64` and an external
/// [`LedgerCheckpoint`] to defeat trailing-receipt deletion.
///
/// # Errors
/// Returns [`CryptoError`] on any file, structural, cryptographic, hash-chain, or checkpoint failure.
pub fn verify_receipt_ledger_file_with_checkpoint(
    path: &Path,
    pubkey_base64: &str,
    checkpoint: &LedgerCheckpoint,
) -> Result<VerifiedLedgerSummary> {
    verify_receipt_ledger_segments_with_checkpoint(&[path], pubkey_base64, checkpoint)
}

/// Verifies an ordered slice of durable JSONL receipt ledger segments (`0..=N`) against
/// `pubkey_base64`.
///
/// When called without an external [`LedgerCheckpoint`], this verifies a **valid prefix** only;
/// truncation of trailing complete segments or trailing lines requires a checkpoint.
///
/// # Errors
/// Returns [`CryptoError`] on any file, structural, cryptographic, or hash-chain violation.
pub fn verify_receipt_ledger_segments(
    paths: &[&Path],
    pubkey_base64: &str,
) -> Result<VerifiedLedgerSummary> {
    verify_receipt_ledger_segments_with_checkpoint(
        paths,
        pubkey_base64,
        &LedgerCheckpoint::default(),
    )
}

/// Verifies an ordered slice of durable JSONL receipt ledger segments (`0..=N`) against
/// `pubkey_base64` and an external [`LedgerCheckpoint`].
///
/// Segment 0 starts at `seq = 1` with `prev_receipt_sha256 = None` and captures the exact raw
/// line-1 boot attestation bundle. Every subsequent segment `k >= 1` must have line 1 byte-for-byte
/// identical to segment 0, must contain at least one receipt line, and must continue `seq` and
/// `prev_receipt_sha256` monotonically from segment `k - 1`.
///
/// Opens each segment once without following symlinks (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` on
/// Unix) and enforces `<= MAX_LEDGER_FILE_BYTES` per segment.
///
/// # Errors
/// Returns [`CryptoError`] on any file, structural, cryptographic, hash-chain, or checkpoint failure.
pub fn verify_receipt_ledger_segments_with_checkpoint(
    paths: &[&Path],
    pubkey_base64: &str,
    checkpoint: &LedgerCheckpoint,
) -> Result<VerifiedLedgerSummary> {
    if paths.is_empty() {
        return Err(CryptoError::Ledger("no ledger segments provided"));
    }
    if paths.len() > MAX_LEDGER_SEGMENTS {
        return Err(CryptoError::Ledger("too many ledger segments"));
    }
    let mut verifier = LedgerChainVerifier::new(pubkey_base64)?;
    for path in paths {
        let file = open_ledger_file(path)?;
        verifier.verify_segment(file)?;
    }
    verifier.finish(checkpoint)
}

/// Rejects paths whose filename matches the reserved rollover temporary file pattern
/// (`.receipts-*.tmp` or `*.seg-*.tmp`), preventing unlinked crash-leftover temp files from
/// being accepted as durable ledger segments.
pub(crate) fn reject_reserved_ledger_temp_path(path: &Path) -> Result<()> {
    let Some(file_name) = path.file_name() else {
        return Ok(());
    };
    let name = file_name.to_string_lossy();
    let is_reserved_tmp =
        name.ends_with(".tmp") && (name.starts_with(".receipts-") || name.contains(".seg-"));
    if is_reserved_tmp {
        return Err(CryptoError::Ledger(
            "refusing reserved rollover temporary file as ledger segment",
        ));
    }
    Ok(())
}

/// File-descriptor-pinned handle to a validated, non-group/world-writable ledger directory owned
/// by the effective UID (`O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`).
///
/// All segment creation, `linkat`, `unlinkat`, and `fsync` operations execute relative to this
/// open directory descriptor so renaming parent paths cannot redirect writes.
#[cfg(unix)]
#[derive(Debug)]
pub struct PinnedLedgerDir {
    fd: std::os::fd::OwnedFd,
}

#[cfg(unix)]
impl PinnedLedgerDir {
    /// Opens `dir` without following symlinks and validates directory type, owner UID, and
    /// permissions (`(mode & 0o022) == 0`).
    ///
    /// # Errors
    /// Returns [`CryptoError`] if `dir` cannot be opened as a non-symlink directory, fails
    /// ownership/mode checks, or `fstat` fails.
    pub fn open(dir: &Path) -> Result<Self> {
        use rustix::fs::{fstat, open, FileType, Mode, OFlags};
        use rustix::process::geteuid;

        let fd = open(
            dir,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )?;
        let stat = fstat(&fd)?;
        if !FileType::from_raw_mode(stat.st_mode).is_dir() {
            return Err(CryptoError::Ledger(
                "receipt log directory must be a real directory",
            ));
        }
        if stat.st_uid != geteuid().as_raw() {
            return Err(CryptoError::Ledger(
                "receipt log directory must be owned by effective UID",
            ));
        }
        if (stat.st_mode & 0o022) != 0 {
            return Err(CryptoError::Ledger(
                "receipt log directory must not be group or world writable",
            ));
        }
        Ok(Self { fd })
    }

    /// Creates a new `0o600` regular file relative to the pinned directory (`O_WRONLY | O_CREAT |
    /// O_EXCL | O_NOFOLLOW | O_CLOEXEC`).
    ///
    /// # Errors
    /// Returns [`CryptoError`] if `name` is not a single filename or `openat` fails.
    pub fn create_file_0600(&self, name: &str) -> Result<File> {
        use rustix::fs::{openat, Mode, OFlags};

        validate_single_filename(name)?;
        let fd = openat(
            &self.fd,
            name,
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::RUSR | Mode::WUSR,
        )?;
        Ok(File::from(fd))
    }

    /// Checks whether `name` already exists in the pinned directory without following symlinks.
    ///
    /// # Errors
    /// Returns [`CryptoError`] if `name` is invalid or `statat` fails for reasons other than
    /// `ENOENT`.
    pub fn exists_nofollow(&self, name: &str) -> Result<bool> {
        use rustix::fs::{statat, AtFlags};
        use rustix::io::Errno;

        validate_single_filename(name)?;
        match statat(&self.fd, name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(_) => Ok(true),
            Err(Errno::NOENT) => Ok(false),
            Err(err) => Err(err.into()),
        }
    }

    /// Atomically creates a directory entry `dst_name` pointing to `src_name` within this pinned
    /// directory (`linkat` without overwriting).
    ///
    /// # Errors
    /// Returns [`CryptoError`] if either name is invalid or `linkat` fails.
    pub fn link_at(&self, src_name: &str, dst_name: &str) -> Result<()> {
        use rustix::fs::{linkat, AtFlags};

        validate_single_filename(src_name)?;
        validate_single_filename(dst_name)?;
        linkat(&self.fd, src_name, &self.fd, dst_name, AtFlags::empty())?;
        Ok(())
    }

    /// Unlinks `name` within this pinned directory (`unlinkat`).
    ///
    /// # Errors
    /// Returns [`CryptoError`] if `name` is invalid or `unlinkat` fails.
    pub fn unlink_at(&self, name: &str) -> Result<()> {
        use rustix::fs::{unlinkat, AtFlags};

        validate_single_filename(name)?;
        unlinkat(&self.fd, name, AtFlags::empty())?;
        Ok(())
    }

    /// Fsyncs the pinned directory descriptor so directory entry changes are durable.
    ///
    /// # Errors
    /// Returns [`CryptoError`] if `fsync` fails.
    pub fn fsync(&self) -> Result<()> {
        rustix::fs::fsync(&self.fd)?;
        Ok(())
    }
}

#[cfg(unix)]
fn validate_single_filename(name: &str) -> Result<()> {
    if name.is_empty() || name == "." || name == ".." || name.contains('/') || name.contains('\0') {
        return Err(CryptoError::Ledger("invalid ledger segment filename"));
    }
    Ok(())
}

fn open_ledger_file(path: &Path) -> Result<File> {
    reject_reserved_ledger_temp_path(path)?;
    let meta = std::fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(CryptoError::Ledger(
            "ledger path must be a regular non-symlink file",
        ));
    }
    #[cfg(unix)]
    let file: File = {
        use rustix::fs::{open, Mode, OFlags};
        let fd = open(
            path,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        )?;
        File::from(fd)
    };
    #[cfg(not(unix))]
    let file: File = File::open(path)?;
    let fd_meta = file.metadata()?;
    if !fd_meta.is_file() {
        return Err(CryptoError::Ledger("opened ledger is not a regular file"));
    }
    if fd_meta.len() > MAX_LEDGER_FILE_BYTES {
        return Err(CryptoError::Ledger("ledger file exceeds maximum size"));
    }
    Ok(file)
}

/// Verifies that `receipt` satisfies the Unified Receipt Verification Rule against `boot`:
/// 1. `receipt.assurance_tier`, `fips_mode`, `weight_verification`, and `model_manifest_sha256` match `boot`.
/// 2. Base model receipt: `receipt.model_id == boot.model_id && receipt.adapter_manifest_sha256.is_none()`.
/// 3. Adapter receipt: `receipt.adapter_manifest_sha256 == Some(digest)` AND `boot.lora_adapters` contains `(receipt.model_id, digest)`.
/// 4. Any other combination fails closed.
///
/// # Errors
/// Returns [`CryptoError::Ledger`] when any boot invariant or model/adapter binding fails.
pub fn verify_receipt_against_boot_bundle(
    receipt: &InferenceReceiptV1,
    boot: &AttestationBundleV1,
) -> Result<()> {
    if receipt.assurance_tier != boot.assurance_tier
        || receipt.fips_mode != boot.fips_mode
        || receipt.weight_verification != boot.weight_verification
        || receipt.model_manifest_sha256 != boot.model_manifest_sha256
    {
        return Err(CryptoError::Ledger(
            "receipt boot invariants do not match line 1 attestation bundle",
        ));
    }
    match receipt.adapter_manifest_sha256.as_deref() {
        None => {
            if receipt.model_id != boot.model_id {
                return Err(CryptoError::Ledger(
                    "receipt boot invariants do not match line 1 attestation bundle",
                ));
            }
        }
        Some(adapter_digest) => {
            let matched = boot.lora_adapters.iter().any(|adapter| {
                adapter.adapter_id == receipt.model_id && adapter.manifest_sha256 == adapter_digest
            });
            if !matched {
                return Err(CryptoError::Ledger(
                    "adapter receipt model_id or adapter_manifest_sha256 not attested in bundle",
                ));
            }
        }
    }
    Ok(())
}

/// Streams and verifies a JSONL receipt ledger from `reader` against `pubkey_base64`.
///
/// # Errors
/// Returns [`CryptoError`] on any structural, cryptographic, or hash-chain violation.
pub fn verify_receipt_ledger_reader<R: Read>(
    reader: R,
    pubkey_base64: &str,
) -> Result<VerifiedLedgerSummary> {
    verify_receipt_ledger_reader_with_checkpoint(
        reader,
        pubkey_base64,
        &LedgerCheckpoint::default(),
    )
}

/// Streams and verifies a JSONL receipt ledger from `reader` against `pubkey_base64` and an
/// external [`LedgerCheckpoint`].
///
/// Line 1 must be a signed [`AttestationBundleV1`] whose `receipt_verifying_key_base64` matches
/// `pubkey_base64`. Every subsequent line must be a signed [`InferenceReceiptV1`] with strict
/// `seq` monotonicity starting at `1`, exact `prev_receipt_sha256` chaining over the previous
/// raw receipt line bytes (excluding trailing `\n`), and matching boot-invariant fields.
/// Every record must be terminated by `\n` and must not contain `\r`.
///
/// # Errors
/// Returns [`CryptoError`] on any structural, cryptographic, hash-chain, or checkpoint violation.
pub fn verify_receipt_ledger_reader_with_checkpoint<R: Read>(
    reader: R,
    pubkey_base64: &str,
    checkpoint: &LedgerCheckpoint,
) -> Result<VerifiedLedgerSummary> {
    let mut verifier = LedgerChainVerifier::new(pubkey_base64)?;
    verifier.verify_segment(reader)?;
    verifier.finish(checkpoint)
}

/// Stateful streaming verifier across ordered receipt ledger segments `0..=N`.
pub(crate) struct LedgerChainVerifier {
    verifying_key: [u8; 32],
    segment_index: usize,
    boot_line_bytes: Vec<u8>,
    boot_bundle: Option<AttestationBundleV1>,
    expected_seq: u64,
    expected_prev: Option<String>,
    receipt_count: u64,
}

impl LedgerChainVerifier {
    pub(crate) fn new(pubkey_base64: &str) -> Result<Self> {
        let verifying_key = parse_verifying_key_base64(pubkey_base64)?;
        Ok(Self {
            verifying_key,
            segment_index: 0,
            boot_line_bytes: Vec::new(),
            boot_bundle: None,
            expected_seq: 1,
            expected_prev: None,
            receipt_count: 0,
        })
    }

    pub(crate) fn verify_segment<R: Read>(&mut self, reader: R) -> Result<()> {
        if self.segment_index >= MAX_LEDGER_SEGMENTS {
            return Err(CryptoError::Ledger("too many ledger segments"));
        }
        let mut buf_reader = BufReader::new(reader);
        let mut total_bytes: u64 = 0;

        let first_line = read_bounded_line(&mut buf_reader, &mut total_bytes)?;
        if self.segment_index == 0 {
            let Some(first_line) = first_line else {
                return Err(CryptoError::Ledger("ledger is empty"));
            };
            if first_line.is_empty() {
                return Err(CryptoError::Ledger("line 1 boot bundle is empty"));
            }
            let boot_bundle: AttestationBundleV1 = parse_json_no_duplicate_keys(&first_line)
                .map_err(|_| {
                    CryptoError::Ledger("line 1 is not a valid boot attestation bundle")
                })?;
            let bundle_key = parse_verifying_key_base64(&boot_bundle.receipt_verifying_key_base64)
                .map_err(|_| CryptoError::Ledger("boot bundle verifying key is invalid"))?;
            if !constant_time_eq(&bundle_key, &self.verifying_key) {
                return Err(CryptoError::Ledger(
                    "boot bundle verifying key does not match expected pubkey",
                ));
            }
            verify_attestation(&self.verifying_key, &boot_bundle)?;
            self.boot_line_bytes = first_line;
            self.boot_bundle = Some(boot_bundle);
        } else {
            if self.receipt_count == 0 {
                return Err(CryptoError::Ledger(
                    "boot-only segment is only permitted as the sole segment",
                ));
            }
            let Some(first_line) = first_line else {
                return Err(CryptoError::Ledger("ledger segment is empty"));
            };
            if first_line != self.boot_line_bytes {
                return Err(CryptoError::Ledger(
                    "segment line 1 does not match segment 0 boot attestation bundle",
                ));
            }
        }

        let boot_bundle = self
            .boot_bundle
            .as_ref()
            .ok_or(CryptoError::Ledger("ledger is empty"))?;

        let mut seg_receipts: u64 = 0;
        while let Some(line) = read_bounded_line(&mut buf_reader, &mut total_bytes)? {
            if line.is_empty() {
                return Err(CryptoError::Ledger("blank line in receipt ledger"));
            }
            let receipt: InferenceReceiptV1 = parse_json_no_duplicate_keys(&line)
                .map_err(|_| CryptoError::Ledger("invalid receipt JSON line"))?;

            if receipt.seq != self.expected_seq {
                return Err(CryptoError::Ledger("receipt sequence mismatch"));
            }
            match (&self.expected_prev, &receipt.prev_receipt_sha256) {
                (None, None) => {}
                (Some(exp), Some(actual))
                    if constant_time_eq(exp.as_bytes(), actual.as_bytes()) => {}
                _ => {
                    return Err(CryptoError::Ledger("prev_receipt_sha256 hash chain broken"));
                }
            }

            verify_receipt_against_boot_bundle(&receipt, boot_bundle)?;

            crate::receipt::verify_bound_receipt(
                &self.verifying_key,
                &receipt,
                boot_bundle.mldsa87_verifying_key_base64.as_deref(),
            )?;

            self.expected_prev = Some(sha256_hex(&line));
            self.receipt_count = self.expected_seq;
            self.expected_seq = self
                .expected_seq
                .checked_add(1)
                .ok_or(CryptoError::Ledger("receipt sequence overflow"))?;
            seg_receipts = seg_receipts
                .checked_add(1)
                .ok_or(CryptoError::Ledger("receipt sequence overflow"))?;
        }

        if self.segment_index >= 1 && seg_receipts == 0 {
            return Err(CryptoError::Ledger(
                "rotated ledger segment contains no receipts",
            ));
        }
        self.segment_index = self
            .segment_index
            .checked_add(1)
            .ok_or(CryptoError::Ledger("too many ledger segments"))?;
        Ok(())
    }

    pub(crate) fn finish(self, checkpoint: &LedgerCheckpoint) -> Result<VerifiedLedgerSummary> {
        if self.segment_index == 0 {
            return Err(CryptoError::Ledger("no ledger segments provided"));
        }
        let boot_bundle = self
            .boot_bundle
            .ok_or(CryptoError::Ledger("ledger is empty"))?;

        checkpoint.policy.check(&boot_bundle)?;
        if let Some(min_seq) = checkpoint.expected_min_seq {
            if self.receipt_count < min_seq {
                return Err(CryptoError::Ledger(
                    "ledger truncated below expected minimum sequence",
                ));
            }
        }
        if let Some(expected_head) = checkpoint.expected_head_sha256.as_deref() {
            if !ballast_core::is_valid_sha256_hex(expected_head) {
                return Err(CryptoError::Ledger(
                    "expected_head_sha256 must be 64 lowercase hex characters",
                ));
            }
            let Some(actual_head) = self.expected_prev.as_deref() else {
                return Err(CryptoError::Ledger(
                    "ledger has no receipts to match expected_head_sha256",
                ));
            };
            if !constant_time_eq(actual_head.as_bytes(), expected_head.as_bytes()) {
                return Err(CryptoError::Ledger(
                    "ledger head digest does not match expected_head_sha256",
                ));
            }
        }

        Ok(VerifiedLedgerSummary {
            verified: true,
            boot_bundle_verified: true,
            assurance_tier: boot_bundle.assurance_tier,
            fips_mode: boot_bundle.fips_mode,
            model_id: boot_bundle.model_id,
            model_manifest_sha256: boot_bundle.model_manifest_sha256,
            receipt_count: self.receipt_count,
            last_seq: self.receipt_count,
            head_sha256: self.expected_prev,
        })
    }
}

/// Reads one `\n`-terminated line without exceeding per-line or total file byte limits.
/// Returns `Ok(None)` on clean EOF. Fails closed on unterminated trailing records or `\r` bytes.
fn read_bounded_line<R: BufRead>(reader: &mut R, total_bytes: &mut u64) -> Result<Option<Vec<u8>>> {
    let mut line = Vec::new();
    let mut read_any = false;
    let mut saw_newline = false;
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            break;
        }
        read_any = true;
        let newline_pos = available.iter().position(|&b| b == b'\n');
        let take_len = newline_pos.map_or(available.len(), |pos| pos.saturating_add(1));

        let next_total = total_bytes
            .checked_add(u64::try_from(take_len).unwrap_or(u64::MAX))
            .ok_or(CryptoError::Ledger("ledger size overflow"))?;
        if next_total > MAX_LEDGER_FILE_BYTES {
            return Err(CryptoError::Ledger("ledger exceeds maximum size"));
        }

        let payload_len = newline_pos.unwrap_or(available.len());
        let next_line_len = line
            .len()
            .checked_add(payload_len)
            .ok_or(CryptoError::Ledger("ledger line length overflow"))?;
        if next_line_len > MAX_LEDGER_LINE_BYTES {
            return Err(CryptoError::Ledger("ledger line exceeds maximum size"));
        }

        let Some(chunk) = available.get(..payload_len) else {
            return Err(CryptoError::Ledger("internal buffer slice error"));
        };
        if chunk.contains(&b'\r') {
            return Err(CryptoError::Ledger("carriage return rejected in ledger"));
        }
        line.extend_from_slice(chunk);
        reader.consume(take_len);
        *total_bytes = next_total;

        if newline_pos.is_some() {
            saw_newline = true;
            break;
        }
    }
    if !read_any {
        return Ok(None);
    }
    if !saw_newline {
        return Err(CryptoError::Ledger("unterminated trailing line in ledger"));
    }
    Ok(Some(line))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receipt::{sign_attestation, sign_receipt, Ed25519Keypair};
    use ballast_core::schema::{
        AttestationBundlePayloadV1, InferenceReceiptPayloadV1, ReceiptOutcome,
        WeightVerificationMode, ATTESTATION_SCHEMA_VERSION, RECEIPT_SCHEMA_VERSION,
    };
    use std::io::Cursor;

    fn sample_boot_bundle(keypair: &Ed25519Keypair) -> Result<AttestationBundleV1> {
        let payload = AttestationBundlePayloadV1 {
            schema_version: ATTESTATION_SCHEMA_VERSION.to_string(),
            assurance_tier: AssuranceTier::SovereignLocal,
            hardware_tee: "none".to_string(),
            fips_mode: false,
            weight_verification: WeightVerificationMode::MeasuredLocalDir,
            model_id: "meta-llama/Llama-3.1-8B-Instruct".to_string(),
            image_digest: None,
            model_manifest_sha256: "a".repeat(64),
            tls_spki_sha256: "b".repeat(64),
            mldsa87_verifying_key_base64: None,
            mlkem1024_public_key_base64: None,
            pq_hpke_public_key_base64: None,
            hpke_public_key_base64: None,
            receipt_verifying_key_base64: keypair.verifying_key_base64(),
            nonce: "0".repeat(32),
            issued_at_unix: 1_700_000_000,
            tee_quote_base64: None,
            gpu_attestation: None,
            additional_gpu_attestations: None,
            lora_adapters: Vec::new(),
        };
        let sig = sign_attestation(keypair, &payload)?;
        Ok(payload.into_signed(sig))
    }

    fn sample_receipt(
        keypair: &Ed25519Keypair,
        seq: u64,
        prev_receipt_sha256: Option<String>,
        model_id: &str,
    ) -> Result<InferenceReceiptV1> {
        let payload = InferenceReceiptPayloadV1 {
            schema_version: RECEIPT_SCHEMA_VERSION.to_string(),
            seq,
            prev_receipt_sha256,
            receipt_id: format!("rcp_0000000000000001{seq:016x}"),
            request_id: format!("req-{seq}"),
            grant_id: "grant-1".to_string(),
            tenant_id_hmac: "c".repeat(64),
            model_id: model_id.to_string(),
            weight_verification: WeightVerificationMode::MeasuredLocalDir,
            model_manifest_sha256: "a".repeat(64),
            assurance_tier: AssuranceTier::SovereignLocal,
            fips_mode: false,
            reserved_tokens: 128,
            prompt_tokens: Some(12),
            completion_tokens: Some(24),
            outcome: ReceiptOutcome::Succeeded,
            response_envelope_sha256: None,
            issued_at_unix: 1_700_000_000_u64.saturating_add(seq),
            adapter_manifest_sha256: None,
        };
        let sig = sign_receipt(keypair, &payload)?;
        Ok(payload.into_signed(sig))
    }

    fn build_ledger(keypair: &Ed25519Keypair, count: u64) -> Result<(Vec<u8>, Option<String>)> {
        let mut out = Vec::new();
        let boot = sample_boot_bundle(keypair)?;
        let boot_line =
            serde_json::to_vec(&boot).map_err(|_| CryptoError::Ledger("serialize boot bundle"))?;
        out.extend_from_slice(&boot_line);
        out.push(b'\n');

        let mut prev: Option<String> = None;
        for seq in 1..=count {
            let receipt = sample_receipt(
                keypair,
                seq,
                prev.clone(),
                "meta-llama/Llama-3.1-8B-Instruct",
            )?;
            let line = serde_json::to_vec(&receipt)
                .map_err(|_| CryptoError::Ledger("serialize receipt"))?;
            prev = Some(sha256_hex(&line));
            out.extend_from_slice(&line);
            out.push(b'\n');
        }
        Ok((out, prev))
    }

    #[test]
    fn verifies_boot_only_and_chained_ledgers() -> Result<()> {
        let kp = Ed25519Keypair::generate()?;
        let pubkey = kp.verifying_key_base64();

        let (boot_only, _) = build_ledger(&kp, 0)?;
        let summary0 = verify_receipt_ledger_reader(Cursor::new(boot_only), &pubkey)?;
        assert!(summary0.verified);
        assert_eq!(summary0.receipt_count, 0);
        assert_eq!(summary0.last_seq, 0);
        assert_eq!(summary0.head_sha256, None);

        let (three, head) = build_ledger(&kp, 3)?;
        let summary3 = verify_receipt_ledger_reader(Cursor::new(three), &pubkey)?;
        assert!(summary3.verified);
        assert_eq!(summary3.receipt_count, 3);
        assert_eq!(summary3.last_seq, 3);
        assert_eq!(summary3.head_sha256, head);
        Ok(())
    }

    #[test]
    fn rejects_empty_ledger_and_wrong_pubkey() -> Result<()> {
        let kp1 = Ed25519Keypair::generate()?;
        let kp2 = Ed25519Keypair::generate()?;
        assert_eq!(
            verify_receipt_ledger_reader(
                Cursor::new(Vec::<u8>::new()),
                &kp1.verifying_key_base64()
            ),
            Err(CryptoError::Ledger("ledger is empty"))
        );
        let (bytes, _) = build_ledger(&kp1, 1)?;
        assert_eq!(
            verify_receipt_ledger_reader(Cursor::new(bytes), &kp2.verifying_key_base64()),
            Err(CryptoError::Ledger(
                "boot bundle verifying key does not match expected pubkey"
            ))
        );
        Ok(())
    }

    #[test]
    fn rejects_broken_hash_chain_and_sequence_gap() -> Result<()> {
        let kp = Ed25519Keypair::generate()?;
        let pubkey = kp.verifying_key_base64();
        let boot = sample_boot_bundle(&kp)?;
        let r1 = sample_receipt(&kp, 1, None, "meta-llama/Llama-3.1-8B-Instruct")?;
        let r2_bad_prev = sample_receipt(
            &kp,
            2,
            Some("f".repeat(64)),
            "meta-llama/Llama-3.1-8B-Instruct",
        )?;

        let mut bad_chain = Vec::new();
        for item in [
            serde_json::to_vec(&boot).map_err(|_| CryptoError::Ledger("ser"))?,
            serde_json::to_vec(&r1).map_err(|_| CryptoError::Ledger("ser"))?,
            serde_json::to_vec(&r2_bad_prev).map_err(|_| CryptoError::Ledger("ser"))?,
        ] {
            bad_chain.extend_from_slice(&item);
            bad_chain.push(b'\n');
        }
        assert_eq!(
            verify_receipt_ledger_reader(Cursor::new(bad_chain), &pubkey),
            Err(CryptoError::Ledger("prev_receipt_sha256 hash chain broken"))
        );

        let r1_bytes = serde_json::to_vec(&r1).map_err(|_| CryptoError::Ledger("ser"))?;
        let r3_gap = sample_receipt(
            &kp,
            3,
            Some(sha256_hex(&r1_bytes)),
            "meta-llama/Llama-3.1-8B-Instruct",
        )?;
        let mut gap = Vec::new();
        for item in [
            serde_json::to_vec(&boot).map_err(|_| CryptoError::Ledger("ser"))?,
            r1_bytes,
            serde_json::to_vec(&r3_gap).map_err(|_| CryptoError::Ledger("ser"))?,
        ] {
            gap.extend_from_slice(&item);
            gap.push(b'\n');
        }
        assert_eq!(
            verify_receipt_ledger_reader(Cursor::new(gap), &pubkey),
            Err(CryptoError::Ledger("receipt sequence mismatch"))
        );
        Ok(())
    }

    #[test]
    fn rejects_cross_boot_model_mismatch_and_blank_lines() -> Result<()> {
        let kp = Ed25519Keypair::generate()?;
        let pubkey = kp.verifying_key_base64();
        let boot = sample_boot_bundle(&kp)?;
        let r_wrong_model = sample_receipt(&kp, 1, None, "other/model")?;
        let mut mismatch = Vec::new();
        mismatch
            .extend_from_slice(&serde_json::to_vec(&boot).map_err(|_| CryptoError::Ledger("ser"))?);
        mismatch.push(b'\n');
        mismatch.extend_from_slice(
            &serde_json::to_vec(&r_wrong_model).map_err(|_| CryptoError::Ledger("ser"))?,
        );
        mismatch.push(b'\n');
        assert_eq!(
            verify_receipt_ledger_reader(Cursor::new(mismatch), &pubkey),
            Err(CryptoError::Ledger(
                "receipt boot invariants do not match line 1 attestation bundle"
            ))
        );

        let (mut with_blank, _) = build_ledger(&kp, 1)?;
        with_blank.push(b'\n');
        assert_eq!(
            verify_receipt_ledger_reader(Cursor::new(with_blank), &pubkey),
            Err(CryptoError::Ledger("blank line in receipt ledger"))
        );

        // External checkpoint defeats trailing-receipt deletion.
        let (two, head2) = build_ledger(&kp, 2)?;
        let cp_ok = LedgerCheckpoint {
            policy: crate::receipt::VerificationPolicy::default(),
            expected_min_seq: Some(2),
            expected_head_sha256: head2,
        };
        assert!(
            verify_receipt_ledger_reader_with_checkpoint(Cursor::new(two), &pubkey, &cp_ok).is_ok()
        );

        let (truncated_one, _) = build_ledger(&kp, 1)?;
        assert_eq!(
            verify_receipt_ledger_reader_with_checkpoint(
                Cursor::new(truncated_one),
                &pubkey,
                &cp_ok
            ),
            Err(CryptoError::Ledger(
                "ledger truncated below expected minimum sequence"
            ))
        );

        // Unterminated trailing line and CR are rejected.
        let (mut no_nl, _) = build_ledger(&kp, 1)?;
        no_nl.pop();
        assert_eq!(
            verify_receipt_ledger_reader(Cursor::new(no_nl), &pubkey),
            Err(CryptoError::Ledger("unterminated trailing line in ledger"))
        );
        Ok(())
    }

    struct ThreeSegmentFixture {
        paths: Vec<std::path::PathBuf>,
        head: Option<String>,
        boot_line: Vec<u8>,
    }

    fn build_three_segment_files(
        dir: &Path,
        kp: &Ed25519Keypair,
    ) -> std::result::Result<ThreeSegmentFixture, Box<dyn std::error::Error>> {
        let boot = sample_boot_bundle(kp)?;
        let boot_line = serde_json::to_vec(&boot)?;

        let mut prev: Option<String> = None;
        let mut paths = Vec::new();
        for seg_idx in 0usize..3usize {
            let mut segment_bytes = Vec::new();
            segment_bytes.extend_from_slice(&boot_line);
            segment_bytes.push(b'\n');
            for offset in 1u64..=2u64 {
                let seq = u64::try_from(seg_idx)?
                    .saturating_mul(2)
                    .saturating_add(offset);
                let receipt =
                    sample_receipt(kp, seq, prev.clone(), "meta-llama/Llama-3.1-8B-Instruct")?;
                let line = serde_json::to_vec(&receipt)?;
                prev = Some(sha256_hex(&line));
                segment_bytes.extend_from_slice(&line);
                segment_bytes.push(b'\n');
            }
            let path = if seg_idx == 0 {
                dir.join("receipts-1700000000-0123456789abcdef.jsonl")
            } else {
                dir.join(format!(
                    "receipts-1700000000-0123456789abcdef.seg-{seg_idx:06}.jsonl"
                ))
            };
            std::fs::write(&path, &segment_bytes)?;
            paths.push(path);
        }
        Ok(ThreeSegmentFixture {
            paths,
            head: prev,
            boot_line,
        })
    }

    #[test]
    fn multi_segment_verification_roundtrip_and_tamper_cases(
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let kp = Ed25519Keypair::generate()?;
        let pubkey = kp.verifying_key_base64();
        let fixture = build_three_segment_files(tmp.path(), &kp)?;
        let seg0 = fixture.paths.first().ok_or("seg0")?;
        let seg1 = fixture.paths.get(1).ok_or("seg1")?;
        let seg2 = fixture.paths.get(2).ok_or("seg2")?;

        let cp = LedgerCheckpoint {
            policy: crate::receipt::VerificationPolicy::default(),
            expected_min_seq: Some(6),
            expected_head_sha256: fixture.head,
        };
        let summary =
            verify_receipt_ledger_segments_with_checkpoint(&[seg0, seg1, seg2], &pubkey, &cp)?;
        assert!(summary.verified);
        assert_eq!(summary.receipt_count, 6);
        assert_eq!(summary.last_seq, 6);

        // Empty slice fails closed.
        assert_eq!(
            verify_receipt_ledger_segments(&[], &pubkey),
            Err(CryptoError::Ledger("no ledger segments provided"))
        );

        // Missing middle segment fails closed.
        assert_eq!(
            verify_receipt_ledger_segments(&[seg0, seg2], &pubkey),
            Err(CryptoError::Ledger("receipt sequence mismatch"))
        );

        // Removed final segment passes as valid prefix without checkpoint, fails with checkpoint.
        let prefix = verify_receipt_ledger_segments(&[seg0, seg1], &pubkey)?;
        assert_eq!(prefix.last_seq, 4);
        assert_eq!(
            verify_receipt_ledger_segments_with_checkpoint(&[seg0, seg1], &pubkey, &cp),
            Err(CryptoError::Ledger(
                "ledger truncated below expected minimum sequence"
            ))
        );

        // Swapped segment order fails closed.
        assert_eq!(
            verify_receipt_ledger_segments(&[seg0, seg2, seg1], &pubkey),
            Err(CryptoError::Ledger("receipt sequence mismatch"))
        );
        assert_eq!(
            verify_receipt_ledger_segments(&[seg1, seg0, seg2], &pubkey),
            Err(CryptoError::Ledger("receipt sequence mismatch"))
        );

        // Forged segment-1 boot line (even validly signed with a different nonce) fails closed.
        let mut forged_boot_payload = sample_boot_bundle(&kp)?.payload();
        forged_boot_payload.nonce = "f".repeat(32);
        let forged_sig = sign_attestation(&kp, &forged_boot_payload)?;
        let forged_boot = forged_boot_payload.into_signed(forged_sig);
        let forged_seg1_path = tmp.path().join("forged-seg1.jsonl");
        let seg1_raw = std::fs::read(seg1)?;
        let seg1_rest = seg1_raw
            .get(fixture.boot_line.len().saturating_add(1)..)
            .ok_or("seg1 body")?;
        let mut forged_seg1 = serde_json::to_vec(&forged_boot)?;
        forged_seg1.push(b'\n');
        forged_seg1.extend_from_slice(seg1_rest);
        std::fs::write(&forged_seg1_path, forged_seg1)?;
        assert_eq!(
            verify_receipt_ledger_segments(&[seg0, &forged_seg1_path, seg2], &pubkey),
            Err(CryptoError::Ledger(
                "segment line 1 does not match segment 0 boot attestation bundle"
            ))
        );

        // Boot-only segment 1 (no receipts) fails closed.
        let boot_only_seg1 = tmp.path().join("boot-only-seg1.jsonl");
        let mut boot_only_bytes = fixture.boot_line;
        boot_only_bytes.push(b'\n');
        std::fs::write(&boot_only_seg1, &boot_only_bytes)?;
        assert_eq!(
            verify_receipt_ledger_segments(&[seg0, &boot_only_seg1], &pubkey),
            Err(CryptoError::Ledger(
                "rotated ledger segment contains no receipts"
            ))
        );

        // Boot-only segment 0 followed by segment 1 fails closed.
        let boot_only_seg0 = tmp.path().join("boot-only-seg0.jsonl");
        std::fs::write(&boot_only_seg0, &boot_only_bytes)?;
        assert_eq!(
            verify_receipt_ledger_segments(&[&boot_only_seg0, seg1], &pubkey),
            Err(CryptoError::Ledger(
                "boot-only segment is only permitted as the sole segment"
            ))
        );

        // Symlinked segment fails closed.
        #[cfg(unix)]
        {
            let link_seg1 = tmp.path().join("link-seg1.jsonl");
            std::os::unix::fs::symlink(seg1, &link_seg1)?;
            assert_eq!(
                verify_receipt_ledger_segments(&[seg0, &link_seg1, seg2], &pubkey),
                Err(CryptoError::Ledger(
                    "ledger path must be a regular non-symlink file"
                ))
            );
        }

        // Complete, validly signed reserved rollover .tmp segment is rejected fail-closed.
        let reserved_tmp = tmp
            .path()
            .join(".receipts-1700000000-0123456789abcdef.seg-000001.tmp");
        std::fs::copy(seg1, &reserved_tmp)?;
        assert_eq!(
            verify_receipt_ledger_segments(&[seg0, &reserved_tmp, seg2], &pubkey),
            Err(CryptoError::Ledger(
                "refusing reserved rollover temporary file as ledger segment"
            ))
        );
        Ok(())
    }

    #[test]
    fn mixed_base_and_adapter_receipts_verify_across_rotated_segments_and_reject_tamper(
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        use ballast_core::schema::MeasuredAdapterV1;

        let tmp = tempfile::tempdir()?;
        let kp = Ed25519Keypair::generate()?;
        let pubkey = kp.verifying_key_base64();
        let alpha_sha = "d".repeat(64);
        let beta_sha = "e".repeat(64);

        let mut boot_payload = sample_boot_bundle(&kp)?.payload();
        boot_payload.lora_adapters = vec![
            MeasuredAdapterV1 {
                adapter_id: "lora-alpha".to_string(),
                manifest_sha256: alpha_sha.clone(),
            },
            MeasuredAdapterV1 {
                adapter_id: "lora-beta".to_string(),
                manifest_sha256: beta_sha.clone(),
            },
        ];
        let boot = boot_payload
            .clone()
            .into_signed(sign_attestation(&kp, &boot_payload)?);
        let boot_line = serde_json::to_vec(&boot)?;

        let sign_with = |seq: u64,
                         prev: Option<String>,
                         model_id: &str,
                         adapter_sha: Option<String>|
         -> Result<(Vec<u8>, String)> {
            let mut p = sample_receipt(&kp, seq, prev, model_id)?.payload();
            p.adapter_manifest_sha256 = adapter_sha;
            let r = p.clone().into_signed(sign_receipt(&kp, &p)?);
            let line =
                serde_json::to_vec(&r).map_err(|_| CryptoError::Ledger("serialize receipt"))?;
            let digest = sha256_hex(&line);
            Ok((line, digest))
        };

        // Segment 0: seq 1 (base), seq 2 (lora-alpha)
        let (r1_line, h1) = sign_with(1, None, &boot.model_id, None)?;
        let (r2_line, h2) = sign_with(2, Some(h1), "lora-alpha", Some(alpha_sha.clone()))?;
        // Segment 1: seq 3 (lora-beta), seq 4 (base)
        let (r3_line, h3) = sign_with(3, Some(h2.clone()), "lora-beta", Some(beta_sha))?;
        let (r4_line, h4) = sign_with(4, Some(h3), &boot.model_id, None)?;

        let seg0 = tmp.path().join("seg0.jsonl");
        let seg1 = tmp.path().join("seg1.jsonl");
        let write_seg = |p: &Path, lines: &[&Vec<u8>]| -> std::io::Result<()> {
            let mut raw = Vec::new();
            raw.extend_from_slice(&boot_line);
            raw.push(b'\n');
            for l in lines {
                raw.extend_from_slice(l);
                raw.push(b'\n');
            }
            std::fs::write(p, raw)
        };
        write_seg(&seg0, &[&r1_line, &r2_line])?;
        write_seg(&seg1, &[&r3_line, &r4_line])?;

        let summary = verify_receipt_ledger_segments_with_checkpoint(
            &[&seg0, &seg1],
            &pubkey,
            &LedgerCheckpoint {
                policy: crate::receipt::VerificationPolicy::default(),
                expected_min_seq: Some(4),
                expected_head_sha256: Some(h4),
            },
        )?;
        assert_eq!(summary.receipt_count, 4);
        assert_eq!(summary.model_id, boot.model_id);

        // Tampered adapter digest on seq 3 fails closed.
        let bad_digest_seg1 = tmp.path().join("bad-digest.jsonl");
        let (bad_r3, _) = sign_with(3, Some(h2.clone()), "lora-beta", Some("f".repeat(64)))?;
        write_seg(&bad_digest_seg1, &[&bad_r3])?;
        assert!(verify_receipt_ledger_segments(&[&seg0, &bad_digest_seg1], &pubkey).is_err());

        // Stripped adapter_manifest_sha256 on adapter receipt fails closed.
        let stripped_seg1 = tmp.path().join("stripped.jsonl");
        let (stripped_r3, _) = sign_with(3, Some(h2.clone()), "lora-beta", None)?;
        write_seg(&stripped_seg1, &[&stripped_r3])?;
        assert!(verify_receipt_ledger_segments(&[&seg0, &stripped_seg1], &pubkey).is_err());

        // Base model receipt carrying an adapter digest fails closed.
        let base_with_adapter_seg1 = tmp.path().join("base-with-adapter.jsonl");
        let (bad_base_r3, _) = sign_with(3, Some(h2.clone()), &boot.model_id, Some(alpha_sha))?;
        write_seg(&base_with_adapter_seg1, &[&bad_base_r3])?;
        assert!(
            verify_receipt_ledger_segments(&[&seg0, &base_with_adapter_seg1], &pubkey).is_err()
        );

        // Unattested adapter_id fails closed.
        let unattested_seg1 = tmp.path().join("unattested.jsonl");
        let (unattested_r3, _) = sign_with(3, Some(h2), "lora-unknown", Some("f".repeat(64)))?;
        write_seg(&unattested_seg1, &[&unattested_r3])?;
        assert!(verify_receipt_ledger_segments(&[&seg0, &unattested_seg1], &pubkey).is_err());
        Ok(())
    }
}
