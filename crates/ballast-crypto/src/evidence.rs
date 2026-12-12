// SPDX-License-Identifier: Apache-2.0

//! Enterprise weight manifest generation and compliance evidence bundle export/verification.
//!
//! All exported evidence is strictly content-free: no prompts, responses, raw keys,
//! or local filesystem paths are ever embedded.

use std::fmt;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use aws_lc_rs::digest::{Context, SHA256};
use ballast_core::schema::{
    parse_json_no_duplicate_keys, validate_measured_adapters, AttestationBundleV1,
    MAX_SAFE_JSON_INT,
};
use ballast_core::{is_valid_sha256_hex, AssuranceTier};
use serde::{Deserialize, Serialize};

use crate::ledger::{
    reject_reserved_ledger_temp_path, LedgerChainVerifier, LedgerCheckpoint, VerifiedLedgerSummary,
    MAX_LEDGER_FILE_BYTES, MAX_LEDGER_LINE_BYTES, MAX_LEDGER_SEGMENTS,
};
use crate::receipt::{parse_verifying_key_base64, verify_attestation};
use crate::weights::{collect_files, display, open_regular_file, ManifestFolder};
use crate::{constant_time_eq, fixed, sha256_hex, CryptoError, Result};

/// Schema version for [`WeightManifestV1`].
pub const WEIGHT_MANIFEST_SCHEMA_VERSION: &str = "ballast.weight-manifest.v1";
/// Schema version for [`EvidenceBundleV1`].
pub const EVIDENCE_BUNDLE_SCHEMA_VERSION: &str = "ballast.evidence-bundle.v1";
/// Domain separator prefix for canonical [`EvidenceBundleV1`] integrity hashing.
pub const EVIDENCE_BUNDLE_DOMAIN: &[u8] = b"ballast:evidence-bundle:v1\0";
/// Maximum number of weight files permitted in a single [`WeightManifestV1`].
pub const MAX_WEIGHT_MANIFEST_FILES: usize = 65_536;
/// Maximum total weight bytes permitted in a single [`WeightManifestV1`] (1 TiB).
pub const MAX_WEIGHT_MANIFEST_TOTAL_BYTES: u64 = 1 << 40;
/// Maximum size in bytes of an exported [`EvidenceBundleV1`] JSON file (1 MiB).
pub const MAX_EVIDENCE_BUNDLE_BYTES: u64 = 1024 * 1024;

/// Per-file entry recorded in [`WeightManifestV1`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightFileEntry {
    pub rel_path: String,
    pub bytes: u64,
    pub sha256: String,
}

/// Deterministic content-addressed manifest for a local model weight directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightManifestV1 {
    pub schema_version: String,
    pub manifest_sha256: String,
    pub file_count: u64,
    pub total_bytes: u64,
    pub files: Vec<WeightFileEntry>,
}

/// Verified ledger summary embedded in [`EvidenceBundleV1`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceLedgerSummaryV1 {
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

impl From<VerifiedLedgerSummary> for EvidenceLedgerSummaryV1 {
    fn from(summary: VerifiedLedgerSummary) -> Self {
        Self {
            verified: summary.verified,
            boot_bundle_verified: summary.boot_bundle_verified,
            assurance_tier: summary.assurance_tier,
            fips_mode: summary.fips_mode,
            model_id: summary.model_id,
            model_manifest_sha256: summary.model_manifest_sha256,
            receipt_count: summary.receipt_count,
            last_seq: summary.last_seq,
            head_sha256: summary.head_sha256,
        }
    }
}

/// Self-contained, strictly content-free compliance evidence bundle for a verified receipt ledger.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceBundleV1 {
    pub schema_version: String,
    pub exported_at_unix: u64,
    pub receipt_verifying_key_base64: String,
    pub audience_sha256: String,
    pub ledger_sha256: String,
    pub ledger_summary: EvidenceLedgerSummaryV1,
    pub boot_attestation: AttestationBundleV1,
    pub bundle_sha256: String,
}

#[derive(Serialize)]
struct EvidenceBundleCanonicalPayload<'a> {
    schema_version: &'a str,
    exported_at_unix: u64,
    receipt_verifying_key_base64: &'a str,
    audience_sha256: &'a str,
    ledger_sha256: &'a str,
    ledger_summary: &'a EvidenceLedgerSummaryV1,
    boot_attestation: &'a AttestationBundleV1,
}

/// Computes a deterministic [`WeightManifestV1`] over a local weight directory.
///
/// Uses the exact sorted-relative-path streaming SHA-256 algorithm from
/// [`crate::weights::verify_weights_path`], rejecting symlinks, non-regular files,
/// empty directories, and weight trees exceeding file count or total size caps.
///
/// # Errors
/// Returns [`CryptoError`] on I/O failure, rejected filesystem entries, or exceeded bounds.
pub fn compute_weight_manifest(path: &Path) -> Result<WeightManifestV1> {
    compute_weight_manifest_with_cap(path, MAX_WEIGHT_MANIFEST_TOTAL_BYTES)
}

fn compute_weight_manifest_with_cap(path: &Path, max_total_bytes: u64) -> Result<WeightManifestV1> {
    let root_meta = std::fs::symlink_metadata(path)?;
    if root_meta.file_type().is_symlink() {
        return Err(CryptoError::WeightsSymlink(display(path)));
    }
    if !root_meta.is_dir() {
        return Err(CryptoError::WeightsRootNotDirectory);
    }

    let mut collected = Vec::new();
    collect_files(path, "", &mut collected)?;
    if collected.len() > MAX_WEIGHT_MANIFEST_FILES {
        return Err(CryptoError::Io(
            "weight directory exceeds maximum file count".to_string(),
        ));
    }
    collected.sort_by(|a, b| a.relative.as_bytes().cmp(b.relative.as_bytes()));

    let mut folder = ManifestFolder::new();
    let mut files = Vec::with_capacity(collected.len());
    let mut total_bytes: u64 = 0;

    for entry in collected {
        let remaining_budget = max_total_bytes.checked_sub(total_bytes).ok_or_else(|| {
            CryptoError::Io("weight directory exceeds maximum total size".to_string())
        })?;
        let file = open_regular_file(&entry.absolute)?;
        if file.metadata()?.len() > remaining_budget {
            return Err(CryptoError::Io(
                "weight directory exceeds maximum total size".to_string(),
            ));
        }
        let (digest, length) = stream_sha256_reader_bounded(file, remaining_budget)?;
        total_bytes = total_bytes
            .checked_add(length)
            .filter(|sum| *sum <= max_total_bytes)
            .ok_or_else(|| {
                CryptoError::Io("weight directory exceeds maximum total size".to_string())
            })?;
        folder.add_file(entry.relative.as_bytes(), length, &digest)?;
        files.push(WeightFileEntry {
            rel_path: entry.relative,
            bytes: length,
            sha256: hex::encode(digest),
        });
    }

    let file_count = u64::try_from(files.len())
        .map_err(|_| CryptoError::Io("weight file count exceeds u64".to_string()))?;
    let manifest_sha256 = hex::encode(folder.finish());

    Ok(WeightManifestV1 {
        schema_version: WEIGHT_MANIFEST_SCHEMA_VERSION.to_string(),
        manifest_sha256,
        file_count,
        total_bytes,
        files,
    })
}

fn stream_sha256_reader_bounded<R: Read>(mut reader: R, max_bytes: u64) -> Result<([u8; 32], u64)> {
    const CHUNK_BYTES: usize = 64 * 1024;
    let mut ctx = Context::new(&SHA256);
    let mut buf = vec![0u8; CHUNK_BYTES];
    let mut total: u64 = 0;
    loop {
        let remaining = max_bytes.saturating_sub(total);
        let max_read = usize::try_from(remaining.saturating_add(1))
            .unwrap_or(buf.len())
            .min(buf.len());
        let window = buf
            .get_mut(..max_read)
            .ok_or_else(|| CryptoError::Io("read window out of range".to_string()))?;
        let read = match reader.read(window) {
            Ok(0) => break,
            Ok(n) => n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        };
        let read_u64 = u64::try_from(read)
            .map_err(|_| CryptoError::Io("read size exceeds u64".to_string()))?;
        total = total
            .checked_add(read_u64)
            .filter(|sum| *sum <= max_bytes)
            .ok_or_else(|| {
                CryptoError::Io("weight directory exceeds maximum total size".to_string())
            })?;
        let chunk = window
            .get(..read)
            .ok_or_else(|| CryptoError::Io("read length out of range".to_string()))?;
        ctx.update(chunk);
    }
    Ok((fixed(ctx.finish().as_ref()), total))
}

/// Verifies a durable receipt ledger once (with zero TOCTOU) and exports a signed-attestation
/// [`EvidenceBundleV1`] JSON file to `out_path` using an exclusive `0o600` sibling temp file
/// published atomically without overwriting (`hard_link`).
///
/// # Errors
/// Returns [`CryptoError`] if opening or verifying the ledger fails, checkpoint invariants fail,
/// `model_id` violates public-identifier hygiene, serialization fails, or writing `out_path` fails
/// (including if `out_path` exists or is a symlink).
pub fn export_evidence_bundle(
    ledger_path: &Path,
    pubkey_base64: &str,
    checkpoint: &LedgerCheckpoint,
    out_path: &Path,
) -> Result<EvidenceBundleV1> {
    export_evidence_bundle_segments(&[ledger_path], pubkey_base64, checkpoint, out_path)
}

/// Verifies an ordered multi-segment durable receipt ledger (`0..=N`) once per segment (with zero
/// TOCTOU) and exports a signed-attestation [`EvidenceBundleV1`] JSON file to `out_path`.
///
/// Computes `ledger_sha256` as the streaming SHA-256 over the ordered segment byte streams
/// concatenated (`sha256(seg0 || seg1 || ... || segN)`), matching [`export_evidence_bundle`]
/// byte-for-byte for a single-segment ledger.
///
/// # Errors
/// Returns [`CryptoError`] if opening or verifying any segment fails, checkpoint invariants fail,
/// `model_id` violates public-identifier hygiene, serialization fails, or writing `out_path` fails.
pub fn export_evidence_bundle_segments(
    ledger_paths: &[&Path],
    pubkey_base64: &str,
    checkpoint: &LedgerCheckpoint,
    out_path: &Path,
) -> Result<EvidenceBundleV1> {
    let verifying_key = parse_verifying_key_base64(pubkey_base64)?;
    let (ledger_sha256, ledger_summary, boot_attestation) =
        verify_and_hash_ledger_segments(ledger_paths, pubkey_base64, checkpoint)?;

    validate_public_model_id(&boot_attestation.model_id)?;
    validate_measured_adapters(&boot_attestation.model_id, &boot_attestation.lora_adapters)
        .map_err(|err| CryptoError::Schema(err.to_string()))?;

    let audience_sha256 = sha256_hex(&verifying_key);
    let exported_at_unix = current_unix_timestamp()?;

    let canonical_payload = EvidenceBundleCanonicalPayload {
        schema_version: EVIDENCE_BUNDLE_SCHEMA_VERSION,
        exported_at_unix,
        receipt_verifying_key_base64: pubkey_base64,
        audience_sha256: &audience_sha256,
        ledger_sha256: &ledger_sha256,
        ledger_summary: &ledger_summary,
        boot_attestation: &boot_attestation,
    };
    let bundle_sha256 = compute_bundle_sha256(&canonical_payload)?;

    let bundle = EvidenceBundleV1 {
        schema_version: EVIDENCE_BUNDLE_SCHEMA_VERSION.to_string(),
        exported_at_unix,
        receipt_verifying_key_base64: pubkey_base64.to_string(),
        audience_sha256,
        ledger_sha256,
        ledger_summary,
        boot_attestation,
        bundle_sha256,
    };

    let json_bytes = to_canonical_json(&bundle)?;
    let json_len = u64::try_from(json_bytes.len())
        .map_err(|_| CryptoError::Schema("evidence bundle size exceeds u64".to_string()))?;
    if json_len > MAX_EVIDENCE_BUNDLE_BYTES {
        return Err(CryptoError::Schema(
            "evidence bundle exceeds maximum size".to_string(),
        ));
    }
    write_exclusive_0600(out_path, &json_bytes)?;

    Ok(bundle)
}

/// Reads and verifies an exported [`EvidenceBundleV1`] JSON file against `expected_pubkey_base64`,
/// and authenticates all ledger summary, digest, and boot attestation claims against `ledger_path`
/// and `checkpoint`.
///
/// # Errors
/// Returns [`CryptoError`] on any file, structural, digest, key-binding, signature, or ledger
/// verification failure.
pub fn verify_evidence_bundle_file(
    bundle_path: &Path,
    ledger_path: &Path,
    expected_pubkey_base64: &str,
    checkpoint: &LedgerCheckpoint,
) -> Result<EvidenceBundleV1> {
    verify_evidence_bundle_segments(
        bundle_path,
        &[ledger_path],
        expected_pubkey_base64,
        checkpoint,
    )
}

/// Reads and verifies an exported [`EvidenceBundleV1`] JSON file against `expected_pubkey_base64`,
/// and authenticates all ledger summary, concatenated segment digest, and boot attestation claims
/// against ordered `ledger_paths` and `checkpoint`.
///
/// Opens the bundle and each segment once without following symlinks, enforces bounded reads,
/// rejects duplicate JSON keys and unknown fields, checks `bundle_sha256` in constant time,
/// verifies the verifying key and `audience_sha256`, re-verifies `boot_attestation`, and streams
/// `ledger_paths` through full multi-segment hash-chain and Ed25519 receipt verification.
///
/// # Errors
/// Returns [`CryptoError`] on any file, structural, digest, key-binding, signature, or ledger
/// verification failure.
pub fn verify_evidence_bundle_segments(
    bundle_path: &Path,
    ledger_paths: &[&Path],
    expected_pubkey_base64: &str,
    checkpoint: &LedgerCheckpoint,
) -> Result<EvidenceBundleV1> {
    let expected_vk = parse_verifying_key_base64(expected_pubkey_base64)?;
    let file = open_regular_readonly(bundle_path, MAX_EVIDENCE_BUNDLE_BYTES)?;
    let bytes = read_bounded_bytes(file, MAX_EVIDENCE_BUNDLE_BYTES)?;

    let bundle: EvidenceBundleV1 =
        parse_json_no_duplicate_keys(&bytes).map_err(|err| CryptoError::Schema(err.to_string()))?;

    if bundle.schema_version != EVIDENCE_BUNDLE_SCHEMA_VERSION {
        return Err(CryptoError::Schema(
            "evidence bundle schema_version mismatch".to_string(),
        ));
    }
    if bundle.exported_at_unix > MAX_SAFE_JSON_INT {
        return Err(CryptoError::Schema(
            "evidence bundle exported_at_unix exceeds JSON-safe bound".to_string(),
        ));
    }
    if !is_valid_sha256_hex(&bundle.audience_sha256)
        || !is_valid_sha256_hex(&bundle.ledger_sha256)
        || !is_valid_sha256_hex(&bundle.bundle_sha256)
        || !is_valid_sha256_hex(&bundle.ledger_summary.model_manifest_sha256)
    {
        return Err(CryptoError::Schema(
            "evidence bundle contains malformed SHA-256 hex digest".to_string(),
        ));
    }
    if let Some(ref head) = bundle.ledger_summary.head_sha256 {
        if !is_valid_sha256_hex(head) {
            return Err(CryptoError::Schema(
                "evidence bundle head_sha256 is malformed".to_string(),
            ));
        }
    }

    validate_public_model_id(&bundle.boot_attestation.model_id)?;
    validate_measured_adapters(
        &bundle.boot_attestation.model_id,
        &bundle.boot_attestation.lora_adapters,
    )
    .map_err(|err| CryptoError::Schema(err.to_string()))?;
    validate_summary_consistency(&bundle.ledger_summary, &bundle.boot_attestation)?;

    let canonical_payload = EvidenceBundleCanonicalPayload {
        schema_version: &bundle.schema_version,
        exported_at_unix: bundle.exported_at_unix,
        receipt_verifying_key_base64: &bundle.receipt_verifying_key_base64,
        audience_sha256: &bundle.audience_sha256,
        ledger_sha256: &bundle.ledger_sha256,
        ledger_summary: &bundle.ledger_summary,
        boot_attestation: &bundle.boot_attestation,
    };
    let expected_bundle_sha256 = compute_bundle_sha256(&canonical_payload)?;
    if !constant_time_eq(
        expected_bundle_sha256.as_bytes(),
        bundle.bundle_sha256.as_bytes(),
    ) {
        return Err(CryptoError::Schema(
            "evidence bundle_sha256 integrity check failed".to_string(),
        ));
    }

    let bundle_vk = parse_verifying_key_base64(&bundle.receipt_verifying_key_base64)?;
    if !constant_time_eq(
        bundle.receipt_verifying_key_base64.as_bytes(),
        expected_pubkey_base64.as_bytes(),
    ) || !constant_time_eq(&bundle_vk, &expected_vk)
    {
        return Err(CryptoError::KeyRejected);
    }

    let att_vk = parse_verifying_key_base64(&bundle.boot_attestation.receipt_verifying_key_base64)?;
    if !constant_time_eq(&att_vk, &expected_vk) {
        return Err(CryptoError::KeyRejected);
    }

    let expected_audience_sha256 = sha256_hex(&expected_vk);
    if !constant_time_eq(
        expected_audience_sha256.as_bytes(),
        bundle.audience_sha256.as_bytes(),
    ) {
        return Err(CryptoError::Schema(
            "evidence bundle audience_sha256 mismatch".to_string(),
        ));
    }

    verify_attestation(&expected_vk, &bundle.boot_attestation)?;

    let (computed_ledger_sha256, computed_summary, ledger_boot_attestation) =
        verify_and_hash_ledger_segments(ledger_paths, expected_pubkey_base64, checkpoint)?;

    if !constant_time_eq(
        computed_ledger_sha256.as_bytes(),
        bundle.ledger_sha256.as_bytes(),
    ) {
        return Err(CryptoError::Schema(
            "evidence bundle ledger_sha256 does not match verified ledger".to_string(),
        ));
    }
    if computed_summary != bundle.ledger_summary {
        return Err(CryptoError::Schema(
            "evidence bundle ledger_summary does not match verified ledger".to_string(),
        ));
    }
    if ledger_boot_attestation != bundle.boot_attestation {
        return Err(CryptoError::Schema(
            "evidence bundle boot_attestation does not match verified ledger".to_string(),
        ));
    }

    Ok(bundle)
}

fn verify_and_hash_ledger_segments(
    ledger_paths: &[&Path],
    pubkey_base64: &str,
    checkpoint: &LedgerCheckpoint,
) -> Result<(String, EvidenceLedgerSummaryV1, AttestationBundleV1)> {
    if ledger_paths.is_empty() {
        return Err(CryptoError::Ledger("no ledger segments provided"));
    }
    if ledger_paths.len() > MAX_LEDGER_SEGMENTS {
        return Err(CryptoError::Ledger("too many ledger segments"));
    }

    let mut verifier = LedgerChainVerifier::new(pubkey_base64)?;
    let mut hasher = Context::new(&SHA256);
    let mut first_line: Option<Vec<u8>> = None;

    for (idx, path) in ledger_paths.iter().enumerate() {
        reject_reserved_ledger_temp_path(path)?;
        let ledger_file = open_regular_readonly(path, MAX_LEDGER_FILE_BYTES)?;
        let mut tee = HashingSegmentTeeReader::new(ledger_file, &mut hasher, idx == 0);
        verifier.verify_segment(&mut tee)?;
        if idx == 0 {
            if tee.first_line_overflow || !tee.saw_first_newline {
                return Err(CryptoError::Ledger(
                    "line 1 boot attestation bundle exceeds bounds or lacks newline",
                ));
            }
            first_line = Some(tee.first_line);
        }
    }

    let summary = verifier.finish(checkpoint)?;
    let boot_line = first_line.ok_or(CryptoError::Ledger("ledger is empty"))?;
    let boot_attestation: AttestationBundleV1 = parse_json_no_duplicate_keys(&boot_line)
        .map_err(|_| CryptoError::Ledger("line 1 is not a valid boot attestation bundle"))?;
    let ledger_sha256 = hex::encode(fixed::<32>(hasher.finish().as_ref()));

    Ok((
        ledger_sha256,
        EvidenceLedgerSummaryV1::from(summary),
        boot_attestation,
    ))
}

fn validate_public_model_id(model_id: &str) -> Result<()> {
    if model_id.is_empty()
        || model_id.starts_with('/')
        || model_id.starts_with('\\')
        || model_id.contains('\\')
        || model_id.contains("..")
        || model_id.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return Err(CryptoError::Schema(
            "model_id must be a public identifier without local paths or control characters"
                .to_string(),
        ));
    }
    Ok(())
}

fn validate_summary_consistency(
    summary: &EvidenceLedgerSummaryV1,
    boot: &AttestationBundleV1,
) -> Result<()> {
    if !summary.verified || !summary.boot_bundle_verified {
        return Err(CryptoError::Schema(
            "evidence bundle ledger_summary is not marked verified".to_string(),
        ));
    }
    if summary.last_seq != summary.receipt_count {
        return Err(CryptoError::Schema(
            "evidence bundle ledger_summary last_seq != receipt_count".to_string(),
        ));
    }
    if (summary.receipt_count == 0) != summary.head_sha256.is_none() {
        return Err(CryptoError::Schema(
            "evidence bundle ledger_summary head_sha256 presence inconsistent with receipt_count"
                .to_string(),
        ));
    }
    if summary.assurance_tier != boot.assurance_tier
        || summary.fips_mode != boot.fips_mode
        || summary.model_id != boot.model_id
        || summary.model_manifest_sha256 != boot.model_manifest_sha256
    {
        return Err(CryptoError::Schema(
            "evidence bundle ledger_summary disagrees with boot_attestation".to_string(),
        ));
    }
    Ok(())
}

fn compute_bundle_sha256(payload: &EvidenceBundleCanonicalPayload<'_>) -> Result<String> {
    let canonical = to_canonical_json(payload)?;
    let mut ctx = Context::new(&SHA256);
    ctx.update(EVIDENCE_BUNDLE_DOMAIN);
    ctx.update(&canonical);
    Ok(hex::encode(fixed::<32>(ctx.finish().as_ref())))
}

fn current_unix_timestamp() -> Result<u64> {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| CryptoError::Io("system clock precedes unix epoch".to_string()))?;
    let secs = duration.as_secs();
    if secs > MAX_SAFE_JSON_INT {
        return Err(CryptoError::Schema(
            "system clock exceeds JSON-safe integer bound".to_string(),
        ));
    }
    Ok(secs)
}

fn open_regular_readonly(path: &Path, max_bytes: u64) -> Result<File> {
    #[cfg(unix)]
    let file: File = {
        use rustix::fs::{open, Mode, OFlags};
        use rustix::io::Errno;
        let fd = open(
            path,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|err| match err {
            Errno::LOOP => CryptoError::Io("path must not be a symlink".to_string()),
            other => CryptoError::from(other),
        })?;
        File::from(fd)
    };
    #[cfg(not(unix))]
    let file: File = {
        let meta = std::fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(CryptoError::Io(
                "path must be a regular non-symlink file".to_string(),
            ));
        }
        File::open(path)?
    };

    let fd_meta = file.metadata()?;
    if !fd_meta.is_file() {
        return Err(CryptoError::Io(
            "opened path is not a regular file".to_string(),
        ));
    }
    if fd_meta.len() > max_bytes {
        return Err(CryptoError::Io("file exceeds maximum size".to_string()));
    }
    Ok(file)
}

fn read_bounded_bytes(file: File, max_bytes: u64) -> Result<Vec<u8>> {
    let limit = max_bytes.saturating_add(1);
    let mut out = Vec::new();
    let mut reader = file.take(limit);
    reader.read_to_end(&mut out)?;
    let read_len = u64::try_from(out.len())
        .map_err(|_| CryptoError::Io("read size exceeds u64".to_string()))?;
    if read_len > max_bytes {
        return Err(CryptoError::Io("file exceeds maximum size".to_string()));
    }
    Ok(out)
}

fn parent_of(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

fn write_exclusive_0600(out_path: &Path, bytes: &[u8]) -> Result<()> {
    let file_name = out_path
        .file_name()
        .ok_or_else(|| CryptoError::Io("output path has no file name".to_string()))?;
    if std::fs::symlink_metadata(out_path).is_ok() {
        return Err(CryptoError::Io("output path already exists".to_string()));
    }

    let parent = parent_of(out_path);
    let mut suffix = [0u8; 8];
    crate::fill_random(&mut suffix)?;
    let temp_name = format!(
        ".{}.{}.tmp",
        file_name.to_string_lossy(),
        hex::encode(suffix)
    );
    let temp_path = parent.join(temp_name);

    #[cfg(unix)]
    let file: File = {
        use rustix::fs::{open, Mode, OFlags};
        let fd = open(
            &temp_path,
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::RUSR | Mode::WUSR,
        )?;
        File::from(fd)
    };
    #[cfg(not(unix))]
    let file: File = {
        use std::fs::OpenOptions;
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)?
    };

    let write_res = (|| -> Result<()> {
        let mut writer = std::io::BufWriter::new(file);
        writer.write_all(bytes)?;
        writer.flush()?;
        let inner = writer
            .into_inner()
            .map_err(|err| CryptoError::from(err.into_error()))?;
        inner.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&temp_path);
        return Err(err);
    }

    let link_res = std::fs::hard_link(&temp_path, out_path);
    let _ = std::fs::remove_file(&temp_path);
    link_res?;

    #[cfg(unix)]
    {
        File::open(parent)?.sync_all()?;
    }
    Ok(())
}

/// Streams one ledger segment while updating a shared SHA-256 context and optionally capturing line 1.
struct HashingSegmentTeeReader<'a, R> {
    inner: R,
    hasher: &'a mut Context,
    capture_first_line: bool,
    first_line: Vec<u8>,
    saw_first_newline: bool,
    first_line_overflow: bool,
}

impl<'a, R: Read> HashingSegmentTeeReader<'a, R> {
    fn new(inner: R, hasher: &'a mut Context, capture_first_line: bool) -> Self {
        Self {
            inner,
            hasher,
            capture_first_line,
            first_line: Vec::new(),
            saw_first_newline: false,
            first_line_overflow: false,
        }
    }
}

impl<R: Read> Read for HashingSegmentTeeReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n == 0 {
            return Ok(0);
        }
        let slice = buf
            .get(..n)
            .ok_or_else(|| std::io::Error::other("short read slice"))?;
        self.hasher.update(slice);

        if self.capture_first_line && !self.saw_first_newline && !self.first_line_overflow {
            if let Some(pos) = slice.iter().position(|&b| b == b'\n') {
                let head = slice
                    .get(..pos)
                    .ok_or_else(|| std::io::Error::other("line slice error"))?;
                if self.first_line.len().saturating_add(head.len()) <= MAX_LEDGER_LINE_BYTES {
                    self.first_line.extend_from_slice(head);
                } else {
                    self.first_line_overflow = true;
                }
                self.saw_first_newline = true;
            } else if self.first_line.len().saturating_add(slice.len()) <= MAX_LEDGER_LINE_BYTES {
                self.first_line.extend_from_slice(slice);
            } else {
                self.first_line_overflow = true;
            }
        }
        Ok(n)
    }
}

/// Minimal deterministic RFC 8259 JSON serializer matching `serde_json::to_vec` byte-for-byte
/// for structs, primitives, unit enums, `Option`, and sequences, without needing `serde_json`
/// in non-dev dependencies.
fn to_canonical_json<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let mut ser = CanonicalJsonSerializer { out: Vec::new() };
    value
        .serialize(&mut ser)
        .map_err(|err| CryptoError::Schema(err.to_string()))?;
    Ok(ser.out)
}

#[derive(Debug)]
enum JsonSerError {
    Custom(String),
    UnsupportedType,
    InvalidEscape,
}

impl fmt::Display for JsonSerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Custom(msg) => f.write_str(msg),
            Self::UnsupportedType => f.write_str("unsupported JSON serialization type"),
            Self::InvalidEscape => f.write_str("invalid JSON string escape"),
        }
    }
}

impl std::error::Error for JsonSerError {}

impl serde::ser::Error for JsonSerError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self::Custom(msg.to_string())
    }
}

struct CanonicalJsonSerializer {
    out: Vec<u8>,
}

fn write_json_str(out: &mut Vec<u8>, value: &str) -> std::result::Result<(), JsonSerError> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push(b'"');
    for b in value.bytes() {
        match b {
            b'"' => out.extend_from_slice(br#"\""#),
            b'\\' => out.extend_from_slice(br"\\"),
            0x08 => out.extend_from_slice(br"\b"),
            0x0c => out.extend_from_slice(br"\f"),
            b'\n' => out.extend_from_slice(br"\n"),
            b'\r' => out.extend_from_slice(br"\r"),
            b'\t' => out.extend_from_slice(br"\t"),
            0x00..=0x1f => {
                out.extend_from_slice(br"\u00");
                let hi = usize::from(b >> 4);
                let lo = usize::from(b & 0x0f);
                let hi_ch = HEX.get(hi).copied().ok_or(JsonSerError::InvalidEscape)?;
                let lo_ch = HEX.get(lo).copied().ok_or(JsonSerError::InvalidEscape)?;
                out.push(hi_ch);
                out.push(lo_ch);
            }
            _ => out.push(b),
        }
    }
    out.push(b'"');
    Ok(())
}

impl<'a> serde::Serializer for &'a mut CanonicalJsonSerializer {
    type Ok = ();
    type Error = JsonSerError;
    type SerializeSeq = SeqSerializer<'a>;
    type SerializeTuple = serde::ser::Impossible<(), JsonSerError>;
    type SerializeTupleStruct = serde::ser::Impossible<(), JsonSerError>;
    type SerializeTupleVariant = serde::ser::Impossible<(), JsonSerError>;
    type SerializeMap = serde::ser::Impossible<(), JsonSerError>;
    type SerializeStruct = StructSerializer<'a>;
    type SerializeStructVariant = serde::ser::Impossible<(), JsonSerError>;

    fn serialize_bool(self, v: bool) -> std::result::Result<Self::Ok, Self::Error> {
        self.out
            .extend_from_slice(if v { b"true" } else { b"false" });
        Ok(())
    }

    fn serialize_i8(self, v: i8) -> std::result::Result<Self::Ok, Self::Error> {
        self.out.extend_from_slice(v.to_string().as_bytes());
        Ok(())
    }

    fn serialize_i16(self, v: i16) -> std::result::Result<Self::Ok, Self::Error> {
        self.out.extend_from_slice(v.to_string().as_bytes());
        Ok(())
    }

    fn serialize_i32(self, v: i32) -> std::result::Result<Self::Ok, Self::Error> {
        self.out.extend_from_slice(v.to_string().as_bytes());
        Ok(())
    }

    fn serialize_i64(self, v: i64) -> std::result::Result<Self::Ok, Self::Error> {
        self.out.extend_from_slice(v.to_string().as_bytes());
        Ok(())
    }

    fn serialize_u8(self, v: u8) -> std::result::Result<Self::Ok, Self::Error> {
        self.out.extend_from_slice(v.to_string().as_bytes());
        Ok(())
    }

    fn serialize_u16(self, v: u16) -> std::result::Result<Self::Ok, Self::Error> {
        self.out.extend_from_slice(v.to_string().as_bytes());
        Ok(())
    }

    fn serialize_u32(self, v: u32) -> std::result::Result<Self::Ok, Self::Error> {
        self.out.extend_from_slice(v.to_string().as_bytes());
        Ok(())
    }

    fn serialize_u64(self, v: u64) -> std::result::Result<Self::Ok, Self::Error> {
        self.out.extend_from_slice(v.to_string().as_bytes());
        Ok(())
    }

    fn serialize_f32(self, _v: f32) -> std::result::Result<Self::Ok, Self::Error> {
        Err(JsonSerError::UnsupportedType)
    }

    fn serialize_f64(self, _v: f64) -> std::result::Result<Self::Ok, Self::Error> {
        Err(JsonSerError::UnsupportedType)
    }

    fn serialize_char(self, v: char) -> std::result::Result<Self::Ok, Self::Error> {
        let mut buf = [0u8; 4];
        write_json_str(&mut self.out, v.encode_utf8(&mut buf))
    }

    fn serialize_str(self, v: &str) -> std::result::Result<Self::Ok, Self::Error> {
        write_json_str(&mut self.out, v)
    }

    fn serialize_bytes(self, _v: &[u8]) -> std::result::Result<Self::Ok, Self::Error> {
        Err(JsonSerError::UnsupportedType)
    }

    fn serialize_none(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.out.extend_from_slice(b"null");
        Ok(())
    }

    fn serialize_some<T: ?Sized + Serialize>(
        self,
        value: &T,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.out.extend_from_slice(b"null");
        Ok(())
    }

    fn serialize_unit_struct(
        self,
        _name: &'static str,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.serialize_unit()
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        write_json_str(&mut self.out, variant)
    }

    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        Err(JsonSerError::UnsupportedType)
    }

    fn serialize_seq(
        self,
        _len: Option<usize>,
    ) -> std::result::Result<Self::SerializeSeq, Self::Error> {
        self.out.push(b'[');
        Ok(SeqSerializer {
            ser: self,
            first: true,
        })
    }

    fn serialize_tuple(
        self,
        _len: usize,
    ) -> std::result::Result<Self::SerializeTuple, Self::Error> {
        Err(JsonSerError::UnsupportedType)
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> std::result::Result<Self::SerializeTupleStruct, Self::Error> {
        Err(JsonSerError::UnsupportedType)
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> std::result::Result<Self::SerializeTupleVariant, Self::Error> {
        Err(JsonSerError::UnsupportedType)
    }

    fn serialize_map(
        self,
        _len: Option<usize>,
    ) -> std::result::Result<Self::SerializeMap, Self::Error> {
        Err(JsonSerError::UnsupportedType)
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> std::result::Result<Self::SerializeStruct, Self::Error> {
        self.out.push(b'{');
        Ok(StructSerializer {
            ser: self,
            first: true,
        })
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> std::result::Result<Self::SerializeStructVariant, Self::Error> {
        Err(JsonSerError::UnsupportedType)
    }
}

struct SeqSerializer<'a> {
    ser: &'a mut CanonicalJsonSerializer,
    first: bool,
}

impl serde::ser::SerializeSeq for SeqSerializer<'_> {
    type Ok = ();
    type Error = JsonSerError;

    fn serialize_element<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        if !self.first {
            self.ser.out.push(b',');
        }
        self.first = false;
        value.serialize(&mut *self.ser)
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.ser.out.push(b']');
        Ok(())
    }
}

struct StructSerializer<'a> {
    ser: &'a mut CanonicalJsonSerializer,
    first: bool,
}

impl serde::ser::SerializeStruct for StructSerializer<'_> {
    type Ok = ();
    type Error = JsonSerError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        if !self.first {
            self.ser.out.push(b',');
        }
        self.first = false;
        write_json_str(&mut self.ser.out, key)?;
        self.ser.out.push(b':');
        value.serialize(&mut *self.ser)
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.ser.out.push(b'}');
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receipt::{sign_attestation, sign_receipt, Ed25519Keypair};
    use crate::weights::verify_weights_path;
    use ballast_core::schema::{
        AttestationBundlePayloadV1, GpuArchitecture, GpuAttestationEvidenceV1,
        InferenceReceiptPayloadV1, InferenceReceiptV1, ReceiptOutcome, WeightVerificationMode,
        ATTESTATION_SCHEMA_VERSION, GPU_ATTESTATION_SCHEMA_VERSION, RECEIPT_SCHEMA_VERSION,
    };
    use base64::engine::general_purpose::STANDARD;
    use base64::Engine as _;
    use std::error::Error;
    use std::fs;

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
    ) -> Result<InferenceReceiptV1> {
        let payload = InferenceReceiptPayloadV1 {
            schema_version: RECEIPT_SCHEMA_VERSION.to_string(),
            seq,
            prev_receipt_sha256,
            receipt_id: format!("rcp_0000000000000001{seq:016x}"),
            request_id: format!("req-{seq}"),
            grant_id: "grant-1".to_string(),
            tenant_id_hmac: "c".repeat(64),
            model_id: "meta-llama/Llama-3.1-8B-Instruct".to_string(),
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

    fn write_signed_ledger_with_model(
        path: &Path,
        keypair: &Ed25519Keypair,
        count: u64,
        model_id: &str,
    ) -> std::result::Result<(Vec<u8>, Option<String>), Box<dyn Error>> {
        let mut out = Vec::new();
        let mut boot_payload = sample_boot_bundle(keypair)?.payload();
        boot_payload.model_id = model_id.to_string();
        let boot_sig = sign_attestation(keypair, &boot_payload)?;
        let boot = boot_payload.into_signed(boot_sig);
        out.extend_from_slice(&serde_json::to_vec(&boot)?);
        out.push(b'\n');

        let mut prev: Option<String> = None;
        for seq in 1..=count {
            let mut receipt_payload = sample_receipt(keypair, seq, prev.clone())?.payload();
            receipt_payload.model_id = model_id.to_string();
            let sig = sign_receipt(keypair, &receipt_payload)?;
            let receipt = receipt_payload.into_signed(sig);
            let line = serde_json::to_vec(&receipt)?;
            prev = Some(sha256_hex(&line));
            out.extend_from_slice(&line);
            out.push(b'\n');
        }
        fs::write(path, &out)?;
        Ok((out, prev))
    }

    fn write_signed_ledger(
        path: &Path,
        keypair: &Ed25519Keypair,
        count: u64,
    ) -> std::result::Result<(Vec<u8>, Option<String>), Box<dyn Error>> {
        write_signed_ledger_with_model(path, keypair, count, "meta-llama/Llama-3.1-8B-Instruct")
    }

    #[test]
    fn weight_manifest_matches_verify_weights_path_and_tracks_entries(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        fs::create_dir_all(tmp.path().join("a"))?;
        fs::write(tmp.path().join("two.txt"), b"world")?;
        fs::write(tmp.path().join("a").join("one.bin"), b"hello")?;

        let manifest = compute_weight_manifest(tmp.path())?;
        let verified = verify_weights_path(tmp.path(), Some(&manifest.manifest_sha256))?;
        assert_eq!(manifest.schema_version, WEIGHT_MANIFEST_SCHEMA_VERSION);
        assert_eq!(manifest.manifest_sha256, verified.manifest_sha256());
        assert_eq!(manifest.file_count, 2);
        assert_eq!(manifest.total_bytes, 10);
        assert_eq!(manifest.files.len(), 2);

        let first = manifest.files.first().ok_or("missing first entry")?;
        let second = manifest.files.get(1).ok_or("missing second entry")?;
        assert_eq!(first.rel_path, "a/one.bin");
        assert_eq!(first.bytes, 5);
        assert_eq!(first.sha256, sha256_hex(b"hello"));
        assert_eq!(second.rel_path, "two.txt");
        assert_eq!(second.bytes, 5);
        assert_eq!(second.sha256, sha256_hex(b"world"));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn weight_manifest_rejects_symlinks() -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        fs::write(tmp.path().join("real.bin"), b"data")?;
        std::os::unix::fs::symlink(tmp.path().join("real.bin"), tmp.path().join("link.bin"))?;
        assert!(matches!(
            compute_weight_manifest(tmp.path()),
            Err(CryptoError::WeightsSymlink(_))
        ));

        let linked_root = tmp.path().join("root_link");
        let real_dir = tmp.path().join("real_dir");
        fs::create_dir(&real_dir)?;
        fs::write(real_dir.join("w.bin"), b"x")?;
        std::os::unix::fs::symlink(&real_dir, &linked_root)?;
        assert!(matches!(
            compute_weight_manifest(&linked_root),
            Err(CryptoError::WeightsSymlink(_))
        ));
        Ok(())
    }

    #[test]
    fn canonical_json_matches_serde_json_byte_for_byte() -> std::result::Result<(), Box<dyn Error>>
    {
        let kp = Ed25519Keypair::generate()?;
        let gpu = GpuAttestationEvidenceV1 {
            schema_version: GPU_ATTESTATION_SCHEMA_VERSION.to_string(),
            device_count: 2,
            gpu_architecture: GpuArchitecture::HopperH100,
            spdm_request_base64: STANDARD.encode([0x12u8; 36]),
            spdm_response_base64: STANDARD.encode([0x60u8; 160]),
            cert_chain_pem: "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n"
                .to_string(),
        };
        let payload = AttestationBundlePayloadV1 {
            schema_version: ATTESTATION_SCHEMA_VERSION.to_string(),
            assurance_tier: AssuranceTier::ConfidentialGpu,
            hardware_tee: "sev-snp-h100".to_string(),
            fips_mode: true,
            weight_verification: WeightVerificationMode::RamOnlyUnsealed,
            model_id: "quote\"slash\\ctrl\n\t\x07".to_string(),
            image_digest: Some("sha256:deadbeef".to_string()),
            model_manifest_sha256: "a".repeat(64),
            tls_spki_sha256: "b".repeat(64),
            mldsa87_verifying_key_base64: None,
            mlkem1024_public_key_base64: None,
            pq_hpke_public_key_base64: None,
            hpke_public_key_base64: Some(STANDARD.encode([2u8; 32])),
            receipt_verifying_key_base64: kp.verifying_key_base64(),
            nonce: "0123456789abcdef".repeat(2),
            issued_at_unix: 1_765_200_000,
            tee_quote_base64: Some(STANDARD.encode([0xAAu8; 1184])),
            gpu_attestation: Some(gpu.clone()),
            additional_gpu_attestations: Some(vec![gpu]),
            lora_adapters: Vec::new(),
        };
        let sig = sign_attestation(&kp, &payload)?;
        let att = payload.into_signed(sig);

        let bundle = EvidenceBundleV1 {
            schema_version: EVIDENCE_BUNDLE_SCHEMA_VERSION.to_string(),
            exported_at_unix: 1_765_200_500,
            receipt_verifying_key_base64: kp.verifying_key_base64(),
            audience_sha256: kp.verifying_key_sha256_hex(),
            ledger_sha256: "c".repeat(64),
            ledger_summary: EvidenceLedgerSummaryV1 {
                verified: true,
                boot_bundle_verified: true,
                assurance_tier: AssuranceTier::ConfidentialGpu,
                fips_mode: true,
                model_id: "quote\"slash\\ctrl\n\t\x07".to_string(),
                model_manifest_sha256: "a".repeat(64),
                receipt_count: 1,
                last_seq: 1,
                head_sha256: Some("d".repeat(64)),
            },
            boot_attestation: att,
            bundle_sha256: "e".repeat(64),
        };

        let custom = to_canonical_json(&bundle)?;
        let serde_bytes = serde_json::to_vec(&bundle)?;
        assert_eq!(custom, serde_bytes);
        Ok(())
    }

    fn assert_no_temp_files(dir: &Path) -> std::result::Result<(), Box<dyn Error>> {
        for entry in fs::read_dir(dir)? {
            let name = entry?.file_name().to_string_lossy().into_owned();
            assert!(
                !Path::new(&name)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("tmp")),
                "unexpected temp file: {name}"
            );
        }
        Ok(())
    }

    fn recompute_bundle_sha(bundle: &mut EvidenceBundleV1) -> Result<()> {
        let canonical = EvidenceBundleCanonicalPayload {
            schema_version: &bundle.schema_version,
            exported_at_unix: bundle.exported_at_unix,
            receipt_verifying_key_base64: &bundle.receipt_verifying_key_base64,
            audience_sha256: &bundle.audience_sha256,
            ledger_sha256: &bundle.ledger_sha256,
            ledger_summary: &bundle.ledger_summary,
            boot_attestation: &bundle.boot_attestation,
        };
        bundle.bundle_sha256 = compute_bundle_sha256(&canonical)?;
        Ok(())
    }

    #[test]
    fn export_and_verify_evidence_bundle_roundtrips_and_enforces_0600(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let kp = Ed25519Keypair::generate()?;
        let pubkey = kp.verifying_key_base64();
        let ledger_path = tmp.path().join("receipts.jsonl");
        let (ledger_bytes, head) = write_signed_ledger(&ledger_path, &kp, 3)?;

        let checkpoint = LedgerCheckpoint {
            policy: crate::receipt::VerificationPolicy::default(),
            expected_min_seq: Some(3),
            expected_head_sha256: head.clone(),
        };
        let out_path = tmp.path().join("evidence.json");
        let exported = export_evidence_bundle(&ledger_path, &pubkey, &checkpoint, &out_path)?;

        assert_eq!(exported.schema_version, EVIDENCE_BUNDLE_SCHEMA_VERSION);
        assert_eq!(exported.ledger_sha256, sha256_hex(&ledger_bytes));
        assert_eq!(exported.audience_sha256, kp.verifying_key_sha256_hex());
        assert_eq!(exported.ledger_summary.receipt_count, 3);
        assert_eq!(exported.ledger_summary.last_seq, 3);
        assert_eq!(exported.ledger_summary.head_sha256, head);
        assert!(exported.ledger_summary.verified);
        assert!(exported.ledger_summary.boot_bundle_verified);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&out_path)?.permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let verified = verify_evidence_bundle_file(&out_path, &ledger_path, &pubkey, &checkpoint)?;
        assert_eq!(verified, exported);
        assert_no_temp_files(tmp.path())?;
        Ok(())
    }

    #[test]
    fn export_rejects_tampered_ledger_existing_out_and_symlink_out(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let kp = Ed25519Keypair::generate()?;
        let pubkey = kp.verifying_key_base64();
        let ledger_path = tmp.path().join("receipts.jsonl");
        let (mut bytes, _) = write_signed_ledger(&ledger_path, &kp, 2)?;
        // Tamper a byte inside the ledger.
        if let Some(last) = bytes.get_mut(10) {
            *last = if *last == b'a' { b'b' } else { b'a' };
        }
        fs::write(&ledger_path, &bytes)?;

        let out_path = tmp.path().join("evidence.json");
        assert!(export_evidence_bundle(
            &ledger_path,
            &pubkey,
            &LedgerCheckpoint::default(),
            &out_path
        )
        .is_err());
        assert!(!out_path.exists());

        // Restore valid ledger and test existing out_path refusal.
        write_signed_ledger(&ledger_path, &kp, 1)?;
        fs::write(&out_path, b"do not overwrite")?;
        assert!(export_evidence_bundle(
            &ledger_path,
            &pubkey,
            &LedgerCheckpoint::default(),
            &out_path
        )
        .is_err());
        assert_eq!(fs::read(&out_path)?, b"do not overwrite");

        // Symlink out_path refusal (both dangling and pointing to target).
        #[cfg(unix)]
        {
            let target = tmp.path().join("target.json");
            let link = tmp.path().join("link.json");
            std::os::unix::fs::symlink(&target, &link)?;
            assert!(export_evidence_bundle(
                &ledger_path,
                &pubkey,
                &LedgerCheckpoint::default(),
                &link
            )
            .is_err());
            assert!(!target.exists());
        }

        assert_no_temp_files(tmp.path())?;
        Ok(())
    }

    #[test]
    fn verify_rejects_wrong_pubkey_tampered_bundle_sha_and_tampered_attestation(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let kp = Ed25519Keypair::generate()?;
        let other_kp = Ed25519Keypair::generate()?;
        let pubkey = kp.verifying_key_base64();
        let ledger_path = tmp.path().join("receipts.jsonl");
        write_signed_ledger(&ledger_path, &kp, 1)?;

        let out_path = tmp.path().join("evidence.json");
        let cp = LedgerCheckpoint::default();
        let bundle = export_evidence_bundle(&ledger_path, &pubkey, &cp, &out_path)?;

        // Wrong pubkey fails closed.
        assert_eq!(
            verify_evidence_bundle_file(
                &out_path,
                &ledger_path,
                &other_kp.verifying_key_base64(),
                &cp
            ),
            Err(CryptoError::KeyRejected)
        );

        // Tampered bundle_sha256 fails closed.
        let mut tampered_sha = bundle.clone();
        tampered_sha.bundle_sha256 = "f".repeat(64);
        let tampered_sha_path = tmp.path().join("tampered_sha.json");
        fs::write(&tampered_sha_path, serde_json::to_vec(&tampered_sha)?)?;
        assert!(
            verify_evidence_bundle_file(&tampered_sha_path, &ledger_path, &pubkey, &cp).is_err()
        );

        // Tampered field with matching recomputed bundle_sha256 still fails boot_attestation signature.
        let mut tampered_att = bundle.clone();
        tampered_att.boot_attestation.nonce = "f".repeat(32);
        recompute_bundle_sha(&mut tampered_att)?;
        let tampered_att_path = tmp.path().join("tampered_att.json");
        fs::write(&tampered_att_path, serde_json::to_vec(&tampered_att)?)?;
        assert_eq!(
            verify_evidence_bundle_file(&tampered_att_path, &ledger_path, &pubkey, &cp),
            Err(CryptoError::SignatureInvalid)
        );

        // Tampered audience_sha256 with matching recomputed bundle_sha256 fails audience check.
        let mut tampered_aud = bundle;
        tampered_aud.audience_sha256 = "0".repeat(64);
        recompute_bundle_sha(&mut tampered_aud)?;
        let tampered_aud_path = tmp.path().join("tampered_aud.json");
        fs::write(&tampered_aud_path, serde_json::to_vec(&tampered_aud)?)?;
        assert!(
            verify_evidence_bundle_file(&tampered_aud_path, &ledger_path, &pubkey, &cp).is_err()
        );

        // Symlinked bundle_path fails closed.
        #[cfg(unix)]
        {
            let link = tmp.path().join("bundle_link.json");
            std::os::unix::fs::symlink(&out_path, &link)?;
            assert!(verify_evidence_bundle_file(&link, &ledger_path, &pubkey, &cp).is_err());
        }

        // Duplicate JSON keys and unknown fields fail closed.
        let raw_bundle = fs::read_to_string(&out_path)?;
        let dup_json = raw_bundle.replacen(
            "\"schema_version\":",
            "\"schema_version\":\"ballast.evidence-bundle.v1\",\"schema_version\":",
            1,
        );
        let dup_path = tmp.path().join("dup_keys.json");
        fs::write(&dup_path, dup_json)?;
        assert!(verify_evidence_bundle_file(&dup_path, &ledger_path, &pubkey, &cp).is_err());

        let unknown_json = raw_bundle.replacen('{', "{\"extra_field\":1,", 1);
        let unknown_path = tmp.path().join("unknown_field.json");
        fs::write(&unknown_path, unknown_json)?;
        assert!(verify_evidence_bundle_file(&unknown_path, &ledger_path, &pubkey, &cp).is_err());
        Ok(())
    }

    #[test]
    fn verify_rejects_forged_ledger_summary_sha_and_bad_checkpoint(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let kp = Ed25519Keypair::generate()?;
        let pubkey = kp.verifying_key_base64();
        let ledger_path = tmp.path().join("receipts.jsonl");
        write_signed_ledger(&ledger_path, &kp, 1)?;

        let out_path = tmp.path().join("evidence.json");
        let cp = LedgerCheckpoint::default();
        let bundle = export_evidence_bundle(&ledger_path, &pubkey, &cp, &out_path)?;

        // Forged ledger_summary (even with valid boot_attestation and recomputed bundle_sha256)
        // fails closed against the real ledger.
        let mut forged_summary = bundle.clone();
        forged_summary.ledger_summary.receipt_count = 999;
        forged_summary.ledger_summary.last_seq = 999;
        recompute_bundle_sha(&mut forged_summary)?;
        let forged_summary_path = tmp.path().join("forged_summary.json");
        fs::write(&forged_summary_path, serde_json::to_vec(&forged_summary)?)?;
        assert!(
            verify_evidence_bundle_file(&forged_summary_path, &ledger_path, &pubkey, &cp).is_err()
        );

        // Forged ledger_sha256 (even with valid boot_attestation and recomputed bundle_sha256)
        // fails closed against the real ledger.
        let mut forged_ledger_sha = bundle;
        forged_ledger_sha.ledger_sha256 = "e".repeat(64);
        recompute_bundle_sha(&mut forged_ledger_sha)?;
        let forged_lsha_path = tmp.path().join("forged_lsha.json");
        fs::write(&forged_lsha_path, serde_json::to_vec(&forged_ledger_sha)?)?;
        assert!(
            verify_evidence_bundle_file(&forged_lsha_path, &ledger_path, &pubkey, &cp).is_err()
        );

        // Checkpoint mismatch fails closed.
        let bad_cp = LedgerCheckpoint {
            policy: crate::receipt::VerificationPolicy::default(),
            expected_min_seq: Some(2),
            expected_head_sha256: None,
        };
        assert!(verify_evidence_bundle_file(&out_path, &ledger_path, &pubkey, &bad_cp).is_err());
        Ok(())
    }

    #[test]
    fn export_boot_only_ledger_and_reject_symlink_ledger_or_bad_checkpoint(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let kp = Ed25519Keypair::generate()?;
        let pubkey = kp.verifying_key_base64();
        let ledger_path = tmp.path().join("boot_only.jsonl");
        write_signed_ledger(&ledger_path, &kp, 0)?;

        let out_path = tmp.path().join("boot_evidence.json");
        let cp = LedgerCheckpoint::default();
        let exported = export_evidence_bundle(&ledger_path, &pubkey, &cp, &out_path)?;
        assert_eq!(exported.ledger_summary.receipt_count, 0);
        assert_eq!(exported.ledger_summary.head_sha256, None);
        assert_eq!(
            verify_evidence_bundle_file(&out_path, &ledger_path, &pubkey, &cp)?,
            exported
        );

        let bad_cp_out = tmp.path().join("bad_cp.json");
        let bad_cp = LedgerCheckpoint {
            policy: crate::receipt::VerificationPolicy::default(),
            expected_min_seq: Some(1),
            expected_head_sha256: None,
        };
        assert!(export_evidence_bundle(&ledger_path, &pubkey, &bad_cp, &bad_cp_out).is_err());
        assert!(!bad_cp_out.exists());

        #[cfg(unix)]
        {
            let link_ledger = tmp.path().join("link_ledger.jsonl");
            let link_out = tmp.path().join("link_out.json");
            std::os::unix::fs::symlink(&ledger_path, &link_ledger)?;
            assert!(export_evidence_bundle(&link_ledger, &pubkey, &cp, &link_out).is_err());
            assert!(!link_out.exists());
        }
        Ok(())
    }

    #[test]
    fn export_rejects_local_path_model_ids_and_preserves_registry_ids(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let kp = Ed25519Keypair::generate()?;
        let pubkey = kp.verifying_key_base64();
        let cp = LedgerCheckpoint::default();

        for bad_model in [
            "",
            "/local/models/llama",
            "\\local\\models\\llama",
            "org\\model",
            "../secret/model",
            "org/../model",
            "bad\0model",
            "bad\nmodel",
        ] {
            let ledger_path = tmp.path().join("bad_model.jsonl");
            let out_path = tmp.path().join("bad_model_out.json");
            write_signed_ledger_with_model(&ledger_path, &kp, 0, bad_model)?;
            assert!(
                export_evidence_bundle(&ledger_path, &pubkey, &cp, &out_path).is_err(),
                "expected rejection for model_id: {bad_model:?}"
            );
            assert!(!out_path.exists());
        }

        let ok_ledger = tmp.path().join("ok_model.jsonl");
        let ok_out = tmp.path().join("ok_model_out.json");
        write_signed_ledger_with_model(&ok_ledger, &kp, 0, "org/model-v1")?;
        let exported = export_evidence_bundle(&ok_ledger, &pubkey, &cp, &ok_out)?;
        assert_eq!(exported.ledger_summary.model_id, "org/model-v1");
        Ok(())
    }

    #[test]
    fn weight_manifest_rejects_empty_dir_non_directory_and_stops_early_on_size_cap(
    ) -> std::result::Result<(), Box<dyn Error>> {
        struct TrackingReader {
            remaining: usize,
            bytes_read: usize,
        }
        impl Read for TrackingReader {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                let take = buf.len().min(self.remaining);
                for slot in buf.iter_mut().take(take) {
                    *slot = 0x5a;
                }
                self.remaining = self.remaining.saturating_sub(take);
                self.bytes_read = self.bytes_read.saturating_add(take);
                Ok(take)
            }
        }

        let tmp = tempfile::tempdir()?;
        assert!(matches!(
            compute_weight_manifest(tmp.path()),
            Err(CryptoError::WeightsEmptyDirectory(_))
        ));
        let file = tmp.path().join("single.bin");
        fs::write(&file, b"abc")?;
        assert_eq!(
            compute_weight_manifest(&file).err(),
            Some(CryptoError::WeightsRootNotDirectory)
        );

        // Prove stream_sha256_reader_bounded stops reading immediately when exceeding cap.
        let mut reader = TrackingReader {
            remaining: 1024 * 1024,
            bytes_read: 0,
        };
        assert!(stream_sha256_reader_bounded(&mut reader, 10).is_err());
        assert_eq!(reader.bytes_read, 11);

        // And compute_weight_manifest_with_cap rejects directories exceeding the byte cap.
        let weights_dir = tmp.path().join("weights_capped");
        fs::create_dir(&weights_dir)?;
        fs::write(weights_dir.join("a.bin"), b"123456")?;
        fs::write(weights_dir.join("b.bin"), b"789012")?;
        assert!(compute_weight_manifest_with_cap(&weights_dir, 11).is_err());
        assert_eq!(
            compute_weight_manifest_with_cap(&weights_dir, 12)?.total_bytes,
            12
        );
        Ok(())
    }

    struct MultiSegmentFixture {
        seg_paths: Vec<std::path::PathBuf>,
        concatenated: Vec<u8>,
        head: Option<String>,
        boot: AttestationBundleV1,
        boot_line: Vec<u8>,
    }

    fn write_three_segment_ledger_fixture(
        dir: &Path,
        kp: &Ed25519Keypair,
    ) -> std::result::Result<MultiSegmentFixture, Box<dyn Error>> {
        let boot = sample_boot_bundle(kp)?;
        let boot_line = serde_json::to_vec(&boot)?;

        let mut prev: Option<String> = None;
        let mut seg_paths = Vec::new();
        let mut concatenated = Vec::new();
        for seg_idx in 0usize..3usize {
            let mut segment_bytes = Vec::new();
            segment_bytes.extend_from_slice(&boot_line);
            segment_bytes.push(b'\n');
            for offset in 1u64..=2u64 {
                let seq = u64::try_from(seg_idx)?
                    .saturating_mul(2)
                    .saturating_add(offset);
                let receipt = sample_receipt(kp, seq, prev.clone())?;
                let line = serde_json::to_vec(&receipt)?;
                prev = Some(sha256_hex(&line));
                segment_bytes.extend_from_slice(&line);
                segment_bytes.push(b'\n');
            }
            concatenated.extend_from_slice(&segment_bytes);
            let path = if seg_idx == 0 {
                dir.join("receipts.jsonl")
            } else {
                dir.join(format!("receipts.seg-{seg_idx:06}.jsonl"))
            };
            fs::write(&path, &segment_bytes)?;
            seg_paths.push(path);
        }
        Ok(MultiSegmentFixture {
            seg_paths,
            concatenated,
            head: prev,
            boot,
            boot_line,
        })
    }

    #[test]
    fn multi_segment_evidence_roundtrips_and_rejects_tampering(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let kp = Ed25519Keypair::generate()?;
        let pubkey = kp.verifying_key_base64();
        let fixture = write_three_segment_ledger_fixture(tmp.path(), &kp)?;

        let seg0 = fixture.seg_paths.first().ok_or("seg0")?.as_path();
        let seg1 = fixture.seg_paths.get(1).ok_or("seg1")?.as_path();
        let seg2 = fixture.seg_paths.get(2).ok_or("seg2")?.as_path();

        let checkpoint = LedgerCheckpoint {
            policy: crate::receipt::VerificationPolicy::default(),
            expected_min_seq: Some(6),
            expected_head_sha256: fixture.head.clone(),
        };
        let out_path = tmp.path().join("multi-evidence.json");
        let exported =
            export_evidence_bundle_segments(&[seg0, seg1, seg2], &pubkey, &checkpoint, &out_path)?;

        assert_eq!(exported.ledger_sha256, sha256_hex(&fixture.concatenated));
        assert_eq!(exported.ledger_summary.receipt_count, 6);
        assert_eq!(exported.ledger_summary.last_seq, 6);
        assert_eq!(exported.ledger_summary.head_sha256, fixture.head);
        assert_no_temp_files(tmp.path())?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&out_path)?.permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let verified =
            verify_evidence_bundle_segments(&out_path, &[seg0, seg1, seg2], &pubkey, &checkpoint)?;
        assert_eq!(verified, exported);

        // Missing middle, removed final (with/without checkpoint), and swapped order fail closed.
        for bad_order in [
            &[seg0, seg2][..],
            &[seg0, seg1][..],
            &[seg0, seg2, seg1][..],
        ] {
            assert!(verify_evidence_bundle_segments(
                &out_path,
                bad_order,
                &pubkey,
                &LedgerCheckpoint::default(),
            )
            .is_err());
        }
        assert!(
            verify_evidence_bundle_segments(&out_path, &[seg0, seg1], &pubkey, &checkpoint)
                .is_err()
        );

        // Forged segment-1 boot line fails closed on both export and verify.
        let mut forged_boot_payload = fixture.boot.payload();
        forged_boot_payload.nonce = "e".repeat(32);
        let forged_sig = sign_attestation(&kp, &forged_boot_payload)?;
        let forged_boot = forged_boot_payload.into_signed(forged_sig);
        let seg1_raw = fs::read(seg1)?;
        let seg1_rest = seg1_raw
            .get(fixture.boot_line.len().saturating_add(1)..)
            .ok_or("seg1 body")?;
        let mut forged_seg1 = serde_json::to_vec(&forged_boot)?;
        forged_seg1.push(b'\n');
        forged_seg1.extend_from_slice(seg1_rest);
        let forged_seg1_path = tmp.path().join("forged.seg-000001.jsonl");
        fs::write(&forged_seg1_path, forged_seg1)?;

        let forged_out = tmp.path().join("forged-evidence.json");
        assert!(export_evidence_bundle_segments(
            &[seg0, &forged_seg1_path, seg2],
            &pubkey,
            &LedgerCheckpoint::default(),
            &forged_out,
        )
        .is_err());
        assert!(!forged_out.exists());
        assert!(verify_evidence_bundle_segments(
            &out_path,
            &[seg0, &forged_seg1_path, seg2],
            &pubkey,
            &checkpoint,
        )
        .is_err());

        // Empty segment list fails closed.
        let empty_out = tmp.path().join("empty-evidence.json");
        assert!(export_evidence_bundle_segments(
            &[],
            &pubkey,
            &LedgerCheckpoint::default(),
            &empty_out,
        )
        .is_err());
        assert!(!empty_out.exists());

        assert_no_temp_files(tmp.path())?;
        Ok(())
    }

    #[test]
    fn evidence_rejects_complete_signed_reserved_tmp_segment(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let kp = Ed25519Keypair::generate()?;
        let pubkey = kp.verifying_key_base64();
        let fixture = write_three_segment_ledger_fixture(tmp.path(), &kp)?;

        let seg0 = fixture.seg_paths.first().ok_or("seg0")?.as_path();
        let seg1 = fixture.seg_paths.get(1).ok_or("seg1")?.as_path();
        let seg2 = fixture.seg_paths.get(2).ok_or("seg2")?.as_path();

        let cp = LedgerCheckpoint {
            policy: crate::receipt::VerificationPolicy::default(),
            expected_min_seq: Some(6),
            expected_head_sha256: fixture.head.clone(),
        };
        let valid_out = tmp.path().join("valid-evidence.json");
        export_evidence_bundle_segments(&[seg0, seg1, seg2], &pubkey, &cp, &valid_out)?;

        let reserved_tmp = tmp
            .path()
            .join(".receipts-1700000000-0123456789abcdef.seg-000001.tmp");
        fs::copy(seg1, &reserved_tmp)?;

        let tmp_export_out = tmp.path().join("tmp-evidence.json");
        assert_eq!(
            export_evidence_bundle_segments(
                &[seg0, &reserved_tmp, seg2],
                &pubkey,
                &cp,
                &tmp_export_out,
            ),
            Err(CryptoError::Ledger(
                "refusing reserved rollover temporary file as ledger segment"
            ))
        );
        assert!(!tmp_export_out.exists());

        assert_eq!(
            verify_evidence_bundle_segments(&valid_out, &[seg0, &reserved_tmp, seg2], &pubkey, &cp),
            Err(CryptoError::Ledger(
                "refusing reserved rollover temporary file as ledger segment"
            ))
        );
        Ok(())
    }

    #[test]
    fn evidence_exports_and_verifies_mixed_base_and_adapter_receipts_across_segments(
    ) -> std::result::Result<(), Box<dyn Error>> {
        use ballast_core::schema::MeasuredAdapterV1;

        let tmp = tempfile::tempdir()?;
        let kp = Ed25519Keypair::generate()?;
        let pubkey = kp.verifying_key_base64();
        let adapter_sha = "d".repeat(64);

        let mut boot_payload = sample_boot_bundle(&kp)?.payload();
        boot_payload.lora_adapters = vec![MeasuredAdapterV1 {
            adapter_id: "lora-alpha".to_string(),
            manifest_sha256: adapter_sha.clone(),
        }];
        let boot = boot_payload
            .clone()
            .into_signed(sign_attestation(&kp, &boot_payload)?);
        let boot_line = serde_json::to_vec(&boot)?;

        let mut r1_p = sample_receipt(&kp, 1, None)?.payload();
        r1_p.model_id = boot.model_id.clone();
        let r1 = r1_p.clone().into_signed(sign_receipt(&kp, &r1_p)?);
        let r1_line = serde_json::to_vec(&r1)?;
        let h1 = sha256_hex(&r1_line);

        let mut r2_p = sample_receipt(&kp, 2, Some(h1))?.payload();
        r2_p.model_id = "lora-alpha".to_string();
        r2_p.adapter_manifest_sha256 = Some(adapter_sha);
        let r2 = r2_p.clone().into_signed(sign_receipt(&kp, &r2_p)?);
        let r2_line = serde_json::to_vec(&r2)?;
        let h2 = sha256_hex(&r2_line);

        let seg0 = tmp.path().join("seg0.jsonl");
        let seg1 = tmp.path().join("seg1.jsonl");
        let write_seg = |p: &Path, lines: &[&Vec<u8>]| -> std::io::Result<()> {
            let mut raw = Vec::new();
            raw.extend_from_slice(&boot_line);
            raw.push(b'\n');
            for line in lines {
                raw.extend_from_slice(line);
                raw.push(b'\n');
            }
            fs::write(p, raw)
        };
        write_seg(&seg0, &[&r1_line])?;
        write_seg(&seg1, &[&r2_line])?;

        let cp = LedgerCheckpoint {
            policy: crate::receipt::VerificationPolicy::default(),
            expected_min_seq: Some(2),
            expected_head_sha256: Some(h2),
        };
        let out_bundle = tmp.path().join("evidence.json");
        let exported = export_evidence_bundle_segments(&[&seg0, &seg1], &pubkey, &cp, &out_bundle)?;
        assert_eq!(exported.boot_attestation.lora_adapters.len(), 1);
        assert_eq!(exported.ledger_summary.receipt_count, 2);

        let verified = verify_evidence_bundle_segments(&out_bundle, &[&seg0, &seg1], &pubkey, &cp)?;
        assert_eq!(verified, exported);
        Ok(())
    }
}
