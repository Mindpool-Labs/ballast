// SPDX-License-Identifier: Apache-2.0

//! Deterministic adversarial parser tests for `ballast-crypto`:
//! `sealed_weights` (`BLSTW01`), HPKE envelope/AAD/stream parsers, Ed25519 key parsing,
//! OAGS grant/receipt/ledger/evidence parsers.

use std::error::Error;
#[cfg(unix)]
use std::fs;
use std::io::Cursor;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

use ballast_core::schema::{
    build_hpke_request_aad, build_hpke_request_aad_v2, AttestationBundlePayloadV1,
    InferenceReceiptPayloadV1, ReceiptOutcome, WeightVerificationMode, ATTESTATION_SCHEMA_VERSION,
    GRANT_SCHEMA_VERSION, RECEIPT_SCHEMA_VERSION,
};
use ballast_core::AssuranceTier;
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;

use crate::evidence::{verify_evidence_bundle_file, EvidenceBundleV1};
use crate::hpke::{
    open_once, seal_once, setup_base_stream_recipient, setup_base_stream_sender, RecipientKeypair,
    StreamStatus, HPKE_INFO_V1,
};
use crate::ledger::{verify_receipt_ledger_reader, LedgerCheckpoint, MAX_LEDGER_LINE_BYTES};
use crate::receipt::{
    parse_verifying_key_base64, sign_attestation, sign_grant_envelope, sign_receipt,
    verify_grant_envelope, Ed25519Keypair, MAX_GRANT_ENVELOPE_BYTES,
};
#[cfg(unix)]
use crate::sealed_weights::{
    unseal_weights_unchecked_for_test, write_archive, ArchiveEntry, EntrySource, WeightDek,
    WeightKeyProvider, ARCHIVE_MAGIC, MAX_FILE_COUNT, MAX_PATH_BYTES, MAX_TOTAL_PLAIN_BYTES,
};
use crate::{parse_strict_ed25519_verifying_key_base64, CryptoError, ED25519_SMALL_ORDER_POINTS};

#[cfg(unix)]
struct FixedDek([u8; 32]);

#[cfg(unix)]
impl WeightKeyProvider for FixedDek {
    fn load_dek(&self) -> crate::Result<WeightDek> {
        WeightDek::from_slice(&self.0)
    }
}

#[cfg(unix)]
fn run_unseal_bytes(
    archive_bytes: &[u8],
    dek: &[u8; 32],
    expected_sha256: &str,
) -> crate::Result<()> {
    let dir = tempfile::tempdir().map_err(|err| CryptoError::Io(err.to_string()))?;
    let archive_path = dir.path().join("model.blstw");
    let ram_dir = dir.path().join("ram");
    fs::create_dir(&ram_dir).map_err(|err| CryptoError::Io(err.to_string()))?;
    fs::set_permissions(&ram_dir, fs::Permissions::from_mode(0o700))
        .map_err(|err| CryptoError::Io(err.to_string()))?;
    fs::write(&archive_path, archive_bytes).map_err(|err| CryptoError::Io(err.to_string()))?;
    let provider = FixedDek(*dek);
    let _guard =
        unseal_weights_unchecked_for_test(&archive_path, &ram_dir, &provider, expected_sha256)?;
    Ok(())
}

#[cfg(unix)]
#[test]
fn sealed_weights_rejects_truncated_headers_and_corrupt_lengths() -> Result<(), Box<dyn Error>> {
    let dek = [0x5au8; 32];
    let provider = FixedDek(dek);
    let dek_loaded = provider.load_dek()?;

    let mut valid_archive = Vec::new();
    let digest = write_archive(
        &mut valid_archive,
        &dek_loaded,
        &[ArchiveEntry {
            path: b"config.json".to_vec(),
            source: EntrySource::Memory(b"{}".to_vec()),
        }],
    )?;
    let expected_hex = hex::encode(digest);

    // Truncate at every byte prefix of a valid archive: every prefix must fail closed.
    for len in 0..valid_archive.len() {
        let prefix = valid_archive.get(..len).ok_or("prefix out of bounds")?;
        assert!(
            run_unseal_bytes(prefix, &dek, &expected_hex).is_err(),
            "truncated archive at len {len} must fail"
        );
    }

    // Wrong magic.
    let mut bad_magic = valid_archive.clone();
    if let Some(byte) = bad_magic.get_mut(6) {
        *byte = b'2';
    }
    assert!(run_unseal_bytes(&bad_magic, &dek, &expected_hex).is_err());

    // Trailing garbage after final record.
    let mut trailing = valid_archive.clone();
    trailing.push(0x00);
    assert!(run_unseal_bytes(&trailing, &dek, &expected_hex).is_err());

    // Corrupt file_count = 0 and file_count = MAX_FILE_COUNT + 1.
    for count in [0u32, MAX_FILE_COUNT.saturating_add(1)] {
        let mut corrupt = valid_archive.clone();
        if let Some(slot) = corrupt.get_mut(40..44) {
            slot.copy_from_slice(&count.to_be_bytes());
        }
        assert!(run_unseal_bytes(&corrupt, &dek, &expected_hex).is_err());
    }

    // Hostile header with oversized path_len and oversized plain_len.
    let mut bad_path_len = Vec::new();
    bad_path_len.extend_from_slice(ARCHIVE_MAGIC);
    bad_path_len.extend_from_slice(&[0u8; 32]);
    bad_path_len.extend_from_slice(&1u32.to_be_bytes());
    bad_path_len.extend_from_slice(&u32::try_from(MAX_PATH_BYTES.saturating_add(1))?.to_be_bytes());
    assert!(run_unseal_bytes(&bad_path_len, &dek, &expected_hex).is_err());

    let mut bad_plain_len = Vec::new();
    bad_plain_len.extend_from_slice(ARCHIVE_MAGIC);
    bad_plain_len.extend_from_slice(&[0u8; 32]);
    bad_plain_len.extend_from_slice(&1u32.to_be_bytes());
    bad_plain_len.extend_from_slice(&4u32.to_be_bytes());
    bad_plain_len.extend_from_slice(b"a.pt");
    bad_plain_len.extend_from_slice(&MAX_TOTAL_PLAIN_BYTES.saturating_add(1).to_be_bytes());
    assert!(run_unseal_bytes(&bad_plain_len, &dek, &expected_hex).is_err());
    Ok(())
}

#[cfg(unix)]
#[test]
fn sealed_weights_rejects_hostile_paths_and_collisions() -> Result<(), Box<dyn Error>> {
    let dek = [0x5au8; 32];
    let provider = FixedDek(dek);
    let dek_loaded = provider.load_dek()?;

    // Hostile paths inside an otherwise authenticated archive (write_archive skips path validation).
    let hostile_paths: &[&[u8]] = &[
        b"",
        b"/abs/path",
        b"trailing/",
        b"../escape",
        b"dir/../escape",
        b"a\\b",
        b"a\0b",
        b"\xff\xfe",
        b"a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/q", // depth 17 > 16
    ];
    for hostile in hostile_paths {
        let mut buf = Vec::new();
        let h_digest = write_archive(
            &mut buf,
            &dek_loaded,
            &[ArchiveEntry {
                path: (*hostile).to_vec(),
                source: EntrySource::Memory(b"x".to_vec()),
            }],
        )?;
        assert!(run_unseal_bytes(&buf, &dek, &hex::encode(h_digest)).is_err());
    }

    // Unsorted / duplicate paths and file-vs-dir collision.
    let mut dup_buf = Vec::new();
    let dup_digest = write_archive(
        &mut dup_buf,
        &dek_loaded,
        &[
            ArchiveEntry {
                path: b"b.bin".to_vec(),
                source: EntrySource::Memory(b"1".to_vec()),
            },
            ArchiveEntry {
                path: b"a.bin".to_vec(),
                source: EntrySource::Memory(b"2".to_vec()),
            },
        ],
    )?;
    assert!(run_unseal_bytes(&dup_buf, &dek, &hex::encode(dup_digest)).is_err());

    let mut collide_buf = Vec::new();
    let collide_digest = write_archive(
        &mut collide_buf,
        &dek_loaded,
        &[
            ArchiveEntry {
                path: b"a".to_vec(),
                source: EntrySource::Memory(b"1".to_vec()),
            },
            ArchiveEntry {
                path: b"a/b".to_vec(),
                source: EntrySource::Memory(b"2".to_vec()),
            },
        ],
    )?;
    assert!(run_unseal_bytes(&collide_buf, &dek, &hex::encode(collide_digest)).is_err());
    Ok(())
}

#[test]
fn hpke_rejects_malformed_enc_aad_mismatch_and_stream_truncation() -> Result<(), Box<dyn Error>> {
    let kp = RecipientKeypair::generate()?;
    let pub_bytes = kp.public_key().public_key_bytes();

    // Weak / wrong-length recipient public keys rejected.
    assert!(seal_once(&[0u8; 31], HPKE_INFO_V1, b"aad", b"pt").is_err());
    assert!(seal_once(&[0u8; 33], HPKE_INFO_V1, b"aad", b"pt").is_err());
    assert!(seal_once(&[0u8; 32], HPKE_INFO_V1, b"aad", b"pt").is_err());

    let aad_v1 = build_hpke_request_aad(
        "req_1",
        "grt_1",
        AssuranceTier::ConfidentialCpu,
        2000,
        &pub_bytes,
    )?;
    let aad_v2 = build_hpke_request_aad_v2(
        "/v1/responses",
        "req_1",
        "grt_1",
        AssuranceTier::ConfidentialCpu,
        2000,
        &pub_bytes,
    )?;

    let (enc, ct) = seal_once(&pub_bytes, HPKE_INFO_V1, &aad_v1, b"secret")?;

    // Cross-AAD v1/v2 confusion must fail closed.
    assert_eq!(
        open_once(kp.secret(), &enc, HPKE_INFO_V1, &aad_v2, &ct).err(),
        Some(CryptoError::HpkeOpen)
    );
    // Low-order / wrong-length enc rejected.
    assert!(open_once(kp.secret(), &[0u8; 32], HPKE_INFO_V1, &aad_v1, &ct).is_err());
    assert!(open_once(kp.secret(), &[1u8; 31], HPKE_INFO_V1, &aad_v1, &ct).is_err());
    // Truncated ciphertext rejected.
    let truncated_ct = ct
        .get(..ct.len().saturating_sub(1))
        .ok_or("ct slice out of bounds")?;
    assert!(open_once(kp.secret(), &enc, HPKE_INFO_V1, &aad_v1, truncated_ct).is_err());

    // Stream truncation, fin-flag mismatch, and post-completion reuse rejected.
    let (s_enc, mut sender) = setup_base_stream_sender(&pub_bytes)?;
    let mut recip = setup_base_stream_recipient(&s_enc, kp.secret())?;
    let (seq0, c0) = sender.seal_chunk(b"prefix", b"frame-0", false)?;
    assert_eq!(seq0, 0);
    // Opening a non-final chunk with fin=true fails and transitions to Failed.
    assert_eq!(
        recip.open_chunk(b"prefix", &c0, true).err(),
        Some(CryptoError::HpkeOpen)
    );
    assert_eq!(recip.status(), StreamStatus::Failed);
    assert!(!recip.is_completed());
    assert_eq!(
        recip.open_chunk(b"prefix", &c0, false).err(),
        Some(CryptoError::HpkeStreamFinished)
    );
    Ok(())
}

#[test]
fn ed25519_key_and_grant_envelope_parsers_reject_adversarial_inputs() -> Result<(), Box<dyn Error>>
{
    // Weak small-order points, non-canonical Y, non-canonical base64, invalid UTF-8.
    for weak in ED25519_SMALL_ORDER_POINTS {
        assert_eq!(
            parse_strict_ed25519_verifying_key_base64(&STANDARD.encode(weak)).err(),
            Some(CryptoError::KeyRejected)
        );
    }
    assert!(parse_strict_ed25519_verifying_key_base64("not-base64!!!").is_err());
    assert!(parse_verifying_key_base64("AAAA").is_err());
    let kp = Ed25519Keypair::generate()?;
    let b64 = kp.verifying_key_base64();
    let url_safe = b64.replace('+', "-").replace('/', "_");
    if url_safe != b64 {
        assert!(parse_strict_ed25519_verifying_key_base64(&url_safe).is_err());
    }
    assert!(parse_strict_ed25519_verifying_key_base64(&format!("{b64}\n")).is_err());

    // Grant envelope boundary & malformed encoding checks.
    let vk = kp.verifying_key_bytes();
    assert!(verify_grant_envelope(&vk, "").is_err());
    assert!(verify_grant_envelope(&vk, "onlyonepart").is_err());
    assert!(verify_grant_envelope(&vk, "a.b.c").is_err());
    assert!(verify_grant_envelope(&vk, "ab==.cd==").is_err());
    assert!(
        verify_grant_envelope(&vk, &"a".repeat(MAX_GRANT_ENVELOPE_BYTES.saturating_add(1)),)
            .is_err()
    );

    let invalid_utf8_env = sign_grant_envelope(&kp, b"\xff\xfe\xfd")?;
    let verified = verify_grant_envelope(&vk, &invalid_utf8_env)?;
    assert_eq!(verified, b"\xff\xfe\xfd");
    assert!(ballast_core::schema::parse_json_no_duplicate_keys::<
        ballast_core::schema::OagsInferenceGrantV1,
    >(&verified)
    .is_err());
    Ok(())
}

#[test]
fn ledger_and_evidence_parsers_reject_adversarial_inputs() -> Result<(), Box<dyn Error>> {
    let kp = Ed25519Keypair::generate()?;
    let vk_b64 = kp.verifying_key_base64();
    let hex_a = "a".repeat(64);
    let hex_b = "b".repeat(64);

    let att_payload = AttestationBundlePayloadV1 {
        schema_version: ATTESTATION_SCHEMA_VERSION.to_string(),
        assurance_tier: AssuranceTier::SovereignLocal,
        hardware_tee: "none".to_string(),
        fips_mode: false,
        weight_verification: WeightVerificationMode::PinnedLocalDir,
        model_id: "m".to_string(),
        image_digest: None,
        model_manifest_sha256: hex_b.clone(),
        lora_adapters: Vec::new(),
        tls_spki_sha256: hex_a.clone(),
        mldsa87_verifying_key_base64: None,
        mlkem1024_public_key_base64: None,
        pq_hpke_public_key_base64: None,
        hpke_public_key_base64: None,
        receipt_verifying_key_base64: vk_b64.clone(),
        nonce: "00".repeat(16),
        issued_at_unix: 1_765_200_000,
        tee_quote_base64: None,
        gpu_attestation: None,
        additional_gpu_attestations: None,
    };
    let att_sig = sign_attestation(&kp, &att_payload)?;
    let att_line = serde_json::to_string(&att_payload.into_signed(att_sig))?;

    let rcp_payload = InferenceReceiptPayloadV1 {
        schema_version: RECEIPT_SCHEMA_VERSION.to_string(),
        seq: 1,
        prev_receipt_sha256: None,
        receipt_id: "rcp_1".to_string(),
        request_id: "req_1".to_string(),
        grant_id: "grt_1".to_string(),
        tenant_id_hmac: hex_a,
        model_id: "m".to_string(),
        weight_verification: WeightVerificationMode::PinnedLocalDir,
        model_manifest_sha256: hex_b,
        adapter_manifest_sha256: None,
        assurance_tier: AssuranceTier::SovereignLocal,
        fips_mode: false,
        reserved_tokens: 100,
        prompt_tokens: Some(10),
        completion_tokens: Some(5),
        outcome: ReceiptOutcome::Succeeded,
        response_envelope_sha256: None,
        issued_at_unix: 1_765_200_001,
    };
    let rcp_sig = sign_receipt(&kp, &rcp_payload)?;
    let rcp_line = serde_json::to_string(&rcp_payload.into_signed(rcp_sig))?;

    // Empty, CR/LF, missing trailing newline, blank line, oversized line, invalid UTF-8.
    assert!(verify_receipt_ledger_reader(Cursor::new(b""), &vk_b64).is_err());
    assert!(verify_receipt_ledger_reader(
        Cursor::new(format!("{att_line}\r\n{rcp_line}\r\n").into_bytes()),
        &vk_b64,
    )
    .is_err());
    assert!(verify_receipt_ledger_reader(
        Cursor::new(format!("{att_line}\n{rcp_line}").into_bytes()),
        &vk_b64,
    )
    .is_err());
    assert!(verify_receipt_ledger_reader(
        Cursor::new(format!("{att_line}\n\n{rcp_line}\n").into_bytes()),
        &vk_b64,
    )
    .is_err());
    assert!(verify_receipt_ledger_reader(Cursor::new(b"\xff\xfe\n"), &vk_b64,).is_err());
    let oversized_line = vec![b'x'; MAX_LEDGER_LINE_BYTES.saturating_add(2)];
    assert!(verify_receipt_ledger_reader(Cursor::new(oversized_line), &vk_b64).is_err());

    // Duplicate JSON key on receipt line.
    let dup_rcp = format!(
        "{{\"schema_version\":\"{GRANT_SCHEMA_VERSION}\",\"schema_version\":\"{RECEIPT_SCHEMA_VERSION}\"}}"
    );
    assert!(verify_receipt_ledger_reader(
        Cursor::new(format!("{att_line}\n{dup_rcp}\n").into_bytes()),
        &vk_b64,
    )
    .is_err());

    // Evidence bundle parser rejects unknown fields, duplicate keys, and invalid UTF-8.
    let dir = tempfile::tempdir()?;
    let ledger_path = dir.path().join("ledger.jsonl");
    std::fs::write(&ledger_path, format!("{att_line}\n{rcp_line}\n"))?;
    let bad_bundle_path = dir.path().join("bad-evidence.json");
    for bad in [
        br#"{"schema_version":"ballast.evidence-bundle.v1","extra":1}"#.as_slice(),
        br#"{"schema_version":"ballast.evidence-bundle.v1","schema_version":"ballast.evidence-bundle.v1"}"#.as_slice(),
        b"\xff\xfe\xfd".as_slice(),
    ] {
        std::fs::write(&bad_bundle_path, bad)?;
        assert!(
            verify_evidence_bundle_file(
                &bad_bundle_path,
                &ledger_path,
                &vk_b64,
                &LedgerCheckpoint::default(),
            )
            .is_err()
        );
        assert!(serde_json::from_slice::<EvidenceBundleV1>(bad).is_err());
    }
    Ok(())
}
