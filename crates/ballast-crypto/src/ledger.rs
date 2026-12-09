// SPDX-License-Identifier: Apache-2.0

//! Fail-closed streaming verification for durable JSONL OAGS inference receipt ledgers.

use crate::receipt::{parse_verifying_key_base64, verify_attestation, verify_receipt};
use crate::{constant_time_eq, sha256_hex, CryptoError, Result};
use ballast_core::schema::{parse_json_no_duplicate_keys, AttestationBundleV1, InferenceReceiptV1};
use ballast_core::AssuranceTier;
use serde::Serialize;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

/// Maximum ledger bytes accepted in one verification pass (64 MiB).
pub const MAX_LEDGER_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum single JSONL line length in bytes (256 KiB).
pub const MAX_LEDGER_LINE_BYTES: usize = 256 * 1024;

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
    verify_receipt_ledger_reader_with_checkpoint(file, pubkey_base64, checkpoint)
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
    let verifying_key = parse_verifying_key_base64(pubkey_base64)?;
    let mut buf_reader = BufReader::new(reader);
    let mut total_bytes: u64 = 0;

    let Some(first_line) = read_bounded_line(&mut buf_reader, &mut total_bytes)? else {
        return Err(CryptoError::Ledger("ledger is empty"));
    };
    if first_line.is_empty() {
        return Err(CryptoError::Ledger("line 1 boot bundle is empty"));
    }

    let boot_bundle: AttestationBundleV1 = parse_json_no_duplicate_keys(&first_line)
        .map_err(|_| CryptoError::Ledger("line 1 is not a valid boot attestation bundle"))?;
    let bundle_key = parse_verifying_key_base64(&boot_bundle.receipt_verifying_key_base64)
        .map_err(|_| CryptoError::Ledger("boot bundle verifying key is invalid"))?;
    if !constant_time_eq(&bundle_key, &verifying_key) {
        return Err(CryptoError::Ledger(
            "boot bundle verifying key does not match expected pubkey",
        ));
    }
    verify_attestation(&verifying_key, &boot_bundle)?;

    let mut expected_seq: u64 = 1;
    let mut expected_prev: Option<String> = None;
    let mut receipt_count: u64 = 0;

    while let Some(line) = read_bounded_line(&mut buf_reader, &mut total_bytes)? {
        if line.is_empty() {
            return Err(CryptoError::Ledger("blank line in receipt ledger"));
        }
        let receipt: InferenceReceiptV1 = parse_json_no_duplicate_keys(&line)
            .map_err(|_| CryptoError::Ledger("invalid receipt JSON line"))?;

        if receipt.seq != expected_seq {
            return Err(CryptoError::Ledger("receipt sequence mismatch"));
        }
        match (&expected_prev, &receipt.prev_receipt_sha256) {
            (None, None) => {}
            (Some(exp), Some(actual)) if constant_time_eq(exp.as_bytes(), actual.as_bytes()) => {}
            _ => {
                return Err(CryptoError::Ledger("prev_receipt_sha256 hash chain broken"));
            }
        }

        if receipt.assurance_tier != boot_bundle.assurance_tier
            || receipt.fips_mode != boot_bundle.fips_mode
            || receipt.model_id != boot_bundle.model_id
            || receipt.model_manifest_sha256 != boot_bundle.model_manifest_sha256
            || receipt.weight_verification != boot_bundle.weight_verification
        {
            return Err(CryptoError::Ledger(
                "receipt boot invariants do not match line 1 attestation bundle",
            ));
        }

        verify_receipt(&verifying_key, &receipt)?;

        expected_prev = Some(sha256_hex(&line));
        receipt_count = expected_seq;
        expected_seq = expected_seq
            .checked_add(1)
            .ok_or(CryptoError::Ledger("receipt sequence overflow"))?;
    }

    if let Some(min_seq) = checkpoint.expected_min_seq {
        if receipt_count < min_seq {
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
        let Some(actual_head) = expected_prev.as_deref() else {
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
        receipt_count,
        last_seq: receipt_count,
        head_sha256: expected_prev,
    })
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
            hpke_public_key_base64: None,
            receipt_verifying_key_base64: keypair.verifying_key_base64(),
            nonce: "0".repeat(32),
            issued_at_unix: 1_700_000_000,
            tee_quote_base64: None,
            gpu_attestation: None,
            additional_gpu_attestations: None,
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
}
