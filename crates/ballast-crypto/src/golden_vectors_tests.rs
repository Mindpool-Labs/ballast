// SPDX-License-Identifier: Apache-2.0

//! Deterministic golden wire-format and signature vectors for `v1.0.0` schemas.
//!
//! Covers:
//! - `oags.inference-grant.v1`
//! - `ballast.attestation.v1` (single-model and multi-LoRA)
//! - `oags.inference-receipt.v1` (single-model and multi-LoRA)
//! - `ballast.evidence-bundle.v1`
//! - HPKE AAD v1 (`/v1/chat/completions`), HPKE AAD v2 (`/v1/completions`, `/v1/embeddings`, `/v1/responses`),
//!   HPKE Response AAD, and HPKE Stream Chunk AAD prefix.

use std::error::Error;

use aws_lc_rs::digest::{digest, SHA256};
use ballast_core::schema::{
    build_hpke_request_aad, build_hpke_request_aad_v2, build_hpke_response_aad,
    build_hpke_stream_aad_prefix, parse_json_no_duplicate_keys, AttestationBundlePayloadV1,
    AttestationBundleV1, InferenceReceiptPayloadV1, InferenceReceiptV1, MeasuredAdapterV1,
    OagsInferenceGrantV1, ReceiptOutcome, WeightVerificationMode, ATTESTATION_DOMAIN,
    ATTESTATION_SCHEMA_VERSION, GRANT_DOMAIN, GRANT_SCHEMA_VERSION, RECEIPT_DOMAIN,
    RECEIPT_SCHEMA_VERSION,
};
use ballast_core::AssuranceTier;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine as _;

use crate::evidence::{
    verify_evidence_bundle_file, EvidenceBundleV1, EvidenceLedgerSummaryV1, EVIDENCE_BUNDLE_DOMAIN,
    EVIDENCE_BUNDLE_SCHEMA_VERSION,
};
use crate::ledger::LedgerCheckpoint;
use crate::receipt::{
    sign_attestation, sign_grant_envelope, sign_receipt, verify_attestation, verify_grant_envelope,
    verify_receipt, Ed25519Keypair,
};
use crate::sha256_hex;

/// Deterministic RFC 8032 Section 7.1 Test 1 PKCS#8 Ed25519 private key (test vectors only).
const TEST_PKCS8_HEX: &str =
    "302e020100300506032b6570042204209d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60";
const TEST_VERIFYING_KEY_HEX: &str =
    "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a";
const TEST_VERIFYING_KEY_B64: &str = "11qYAYKxCrfVS/7TyWQHOg7hcvPapiMlrwIaaPcHURo=";
const TEST_AUDIENCE_SHA256: &str =
    "21fe31dfa154a261626bf854046fd2271b7bed4b6abe45aa58877ef47f9721b9";

const GOLDEN_GRANT_JSON: &str = r#"{"schema_version":"oags.inference-grant.v1","grant_id":"grt_01J0000000000000000000001","tenant_id":"tenant-alpha","issuer_id":"issuer-1","audience":"21fe31dfa154a261626bf854046fd2271b7bed4b6abe45aa58877ef47f9721b9","allowed_models":["meta-llama-3-8b"],"min_assurance_tier":"sovereign-local","max_prompt_tokens":4096,"max_completion_tokens":512,"max_total_tokens_budget":100000,"not_before_unix":1765200000,"expires_at_unix":1765203600}"#;
const GOLDEN_GRANT_SIG_HEX: &str =
    "08e0af65f006c1d9923761debf4f6ae9e662b6aa864f236bb9cf74801596152b9c8cfb374f5df70d75dbe470b169dfdcabd498ebb94b954128c2e248c855a503";
const GOLDEN_GRANT_ENVELOPE: &str = "eyJzY2hlbWFfdmVyc2lvbiI6Im9hZ3MuaW5mZXJlbmNlLWdyYW50LnYxIiwiZ3JhbnRfaWQiOiJncnRfMDFKMDAwMDAwMDAwMDAwMDAwMDAwMDAwMSIsInRlbmFudF9pZCI6InRlbmFudC1hbHBoYSIsImlzc3Vlcl9pZCI6Imlzc3Vlci0xIiwiYXVkaWVuY2UiOiIyMWZlMzFkZmExNTRhMjYxNjI2YmY4NTQwNDZmZDIyNzFiN2JlZDRiNmFiZTQ1YWE1ODg3N2VmNDdmOTcyMWI5IiwiYWxsb3dlZF9tb2RlbHMiOlsibWV0YS1sbGFtYS0zLThiIl0sIm1pbl9hc3N1cmFuY2VfdGllciI6InNvdmVyZWlnbi1sb2NhbCIsIm1heF9wcm9tcHRfdG9rZW5zIjo0MDk2LCJtYXhfY29tcGxldGlvbl90b2tlbnMiOjUxMiwibWF4X3RvdGFsX3Rva2Vuc19idWRnZXQiOjEwMDAwMCwibm90X2JlZm9yZV91bml4IjoxNzY1MjAwMDAwLCJleHBpcmVzX2F0X3VuaXgiOjE3NjUyMDM2MDB9.COCvZfAGwdmSN2Hev09q6eZitqqGTyNruc90gBWWFSucjPs3T133DXXb5HCxad_cq9SY67lLlUEowuJIyFWlAw";

const GOLDEN_ATTESTATION_PAYLOAD_JSON: &str = r#"{"schema_version":"ballast.attestation.v1","assurance_tier":"sovereign-local","hardware_tee":"none","fips_mode":false,"weight_verification":"pinned-local-dir","model_id":"meta-llama-3-8b","image_digest":null,"model_manifest_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","tls_spki_sha256":"dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd","hpke_public_key_base64":null,"receipt_verifying_key_base64":"11qYAYKxCrfVS/7TyWQHOg7hcvPapiMlrwIaaPcHURo=","nonce":"00112233445566778899aabbccddeeff","issued_at_unix":1765200000,"tee_quote_base64":null}"#;
const GOLDEN_ATTESTATION_SIG_HEX: &str =
    "c27b620531ab5b9278773fa8cbd05fb9d3879727a8a571c0d2d3e0bd80e6f8f43275e6b10d3a58a3a4e4f7e8d5e8d3f8bd6a221742563f3f04bb1c797c26f00a";
const GOLDEN_ATTESTATION_SIG_B64: &str =
    "wntiBTGrW5J4dz+oy9BfudOHlyeopXHA0tPgvYDm+PQydeaxDTpYo6Tk9+jV6NP4vWoiF0JWPz8Euxx5fCbwCg==";

const GOLDEN_RECEIPT_PAYLOAD_JSON: &str = r#"{"schema_version":"oags.inference-receipt.v1","seq":1,"prev_receipt_sha256":null,"receipt_id":"rcp_01J0000000000000000000001","request_id":"req_01J0000000000000000000001","grant_id":"grt_01J0000000000000000000001","tenant_id_hmac":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","model_id":"meta-llama-3-8b","weight_verification":"pinned-local-dir","model_manifest_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","assurance_tier":"sovereign-local","fips_mode":false,"reserved_tokens":1536,"prompt_tokens":128,"completion_tokens":64,"outcome":"succeeded","response_envelope_sha256":null,"issued_at_unix":1765200012}"#;
const GOLDEN_RECEIPT_SIG_HEX: &str =
    "e2c91506d84213dd84d0d669b2e674007f3f6d5b74d088e18e549b3f914125ef497ae0ac3b5ed9b9a487debd677d6ea1acf258c68229a728375b4d6ed513e604";
const GOLDEN_RECEIPT_SIG_B64: &str =
    "4skVBthCE92E0NZpsuZ0AH8/bVt00IjhjlSbP5FBJe9JeuCsO17ZuaSH3r1nfW6hrPJYxoIppyg3W01u1RPmBA==";

const GOLDEN_LEDGER_SHA256: &str =
    "8656750dd2574146322aba2f84e4c9e00d3a9e01bbf95db0dbcbb5ae0d38c65f";
const GOLDEN_HEAD_SHA256: &str = "a8bd2c346001716a0489dc09c32a6b2c64469ae4cd6df0180aca67323c479b67";
const GOLDEN_EVIDENCE_BUNDLE_SHA256: &str =
    "b3d1cafaa11c34eec9487207e38169ec09c5651221166a580873352d225b8cc8";

const GOLDEN_HPKE_AAD_V1_HEX: &str =
    "62616c6c6173743a68706b653a7265713a7631000000001d7265715f30314a303030303030303030303030303030303030303030310000001d6772745f30314a3030303030303030303030303030303030303030303100000010636f6e666964656e7469616c2d677075000000006936d1ac00000020000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
const GOLDEN_HPKE_AAD_V2_COMPLETIONS_HEX: &str =
    "62616c6c6173743a68706b653a7265713a7632000000000f2f76312f636f6d706c6574696f6e730000001d7265715f30314a303030303030303030303030303030303030303030310000001d6772745f30314a3030303030303030303030303030303030303030303100000010636f6e666964656e7469616c2d677075000000006936d1ac00000020000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
const GOLDEN_HPKE_AAD_V2_EMBEDDINGS_HEX: &str =
    "62616c6c6173743a68706b653a7265713a7632000000000e2f76312f656d62656464696e67730000001d7265715f30314a303030303030303030303030303030303030303030310000001d6772745f30314a3030303030303030303030303030303030303030303100000010636f6e666964656e7469616c2d677075000000006936d1ac00000020000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
const GOLDEN_HPKE_AAD_V2_RESPONSES_HEX: &str =
    "62616c6c6173743a68706b653a7265713a7632000000000d2f76312f726573706f6e7365730000001d7265715f30314a303030303030303030303030303030303030303030310000001d6772745f30314a3030303030303030303030303030303030303030303100000010636f6e666964656e7469616c2d677075000000006936d1ac00000020000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
const GOLDEN_HPKE_RESPONSE_AAD_HEX: &str =
    "62616c6c6173743a68706b653a726573703a7631000000001d7265715f30314a303030303030303030303030303030303030303030310000001d6772745f30314a3030303030303030303030303030303030303030303100000010636f6e666964656e7469616c2d67707500000020000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
const GOLDEN_HPKE_STREAM_AAD_PREFIX_HEX: &str =
    "62616c6c6173743a68706b653a73747265616d3a6368756e6b3a7631000000001d7265715f30314a303030303030303030303030303030303030303030310000001d6772745f30314a3030303030303030303030303030303030303030303100000010636f6e666964656e7469616c2d67707500000020000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";

fn test_keypair() -> Result<Ed25519Keypair, Box<dyn Error>> {
    let pkcs8 = hex::decode(TEST_PKCS8_HEX)?;
    let kp = Ed25519Keypair::from_pkcs8_bytes(&pkcs8)?;
    assert_eq!(
        hex::encode(kp.verifying_key_bytes()),
        TEST_VERIFYING_KEY_HEX
    );
    assert_eq!(kp.verifying_key_base64(), TEST_VERIFYING_KEY_B64);
    assert_eq!(kp.verifying_key_sha256_hex(), TEST_AUDIENCE_SHA256);
    Ok(kp)
}

fn golden_attestation_payload() -> AttestationBundlePayloadV1 {
    AttestationBundlePayloadV1 {
        schema_version: ATTESTATION_SCHEMA_VERSION.to_string(),
        assurance_tier: AssuranceTier::SovereignLocal,
        hardware_tee: "none".to_string(),
        fips_mode: false,
        weight_verification: WeightVerificationMode::PinnedLocalDir,
        model_id: "meta-llama-3-8b".to_string(),
        image_digest: None,
        model_manifest_sha256: "b".repeat(64),
        lora_adapters: Vec::new(),
        tls_spki_sha256: "d".repeat(64),
        mldsa87_verifying_key_base64: None,
        mlkem1024_public_key_base64: None,
        pq_hpke_public_key_base64: None,
        hpke_public_key_base64: None,
        receipt_verifying_key_base64: TEST_VERIFYING_KEY_B64.to_string(),
        nonce: "00112233445566778899aabbccddeeff".to_string(),
        issued_at_unix: 1_765_200_000,
        tee_quote_base64: None,
        gpu_attestation: None,
        additional_gpu_attestations: None,
    }
}

fn golden_receipt_payload() -> InferenceReceiptPayloadV1 {
    InferenceReceiptPayloadV1 {
        schema_version: RECEIPT_SCHEMA_VERSION.to_string(),
        seq: 1,
        prev_receipt_sha256: None,
        receipt_id: "rcp_01J0000000000000000000001".to_string(),
        request_id: "req_01J0000000000000000000001".to_string(),
        grant_id: "grt_01J0000000000000000000001".to_string(),
        tenant_id_hmac: "a".repeat(64),
        model_id: "meta-llama-3-8b".to_string(),
        weight_verification: WeightVerificationMode::PinnedLocalDir,
        model_manifest_sha256: "b".repeat(64),
        adapter_manifest_sha256: None,
        assurance_tier: AssuranceTier::SovereignLocal,
        fips_mode: false,
        reserved_tokens: 1536,
        prompt_tokens: Some(128),
        completion_tokens: Some(64),
        outcome: ReceiptOutcome::Succeeded,
        response_envelope_sha256: None,
        issued_at_unix: 1_765_200_012,
    }
}

#[test]
fn golden_vector_oags_inference_grant_v1() -> Result<(), Box<dyn Error>> {
    let kp = test_keypair()?;
    let vk = kp.verifying_key_bytes();

    let grant: OagsInferenceGrantV1 = parse_json_no_duplicate_keys(GOLDEN_GRANT_JSON.as_bytes())?;
    grant.validate_fields()?;
    assert_eq!(grant.schema_version, GRANT_SCHEMA_VERSION);
    assert_eq!(grant.audience, TEST_AUDIENCE_SHA256);

    let envelope = sign_grant_envelope(&kp, GOLDEN_GRANT_JSON.as_bytes())?;
    assert_eq!(envelope, GOLDEN_GRANT_ENVELOPE);

    let (_, sig_b64url) = envelope.split_once('.').ok_or("missing separator")?;
    let sig_bytes = URL_SAFE_NO_PAD.decode(sig_b64url)?;
    assert_eq!(hex::encode(sig_bytes), GOLDEN_GRANT_SIG_HEX);

    let verified_json = verify_grant_envelope(&vk, GOLDEN_GRANT_ENVELOPE)?;
    assert_eq!(verified_json, GOLDEN_GRANT_JSON.as_bytes());
    let mut expected_signing = Vec::from(GRANT_DOMAIN);
    expected_signing.extend_from_slice(GOLDEN_GRANT_JSON.as_bytes());
    assert!(expected_signing.starts_with(GRANT_DOMAIN));
    Ok(())
}

#[test]
fn golden_vector_attestation_v1_single_model() -> Result<(), Box<dyn Error>> {
    let kp = test_keypair()?;
    let vk = kp.verifying_key_bytes();
    let payload = golden_attestation_payload();

    let signing_bytes = payload.signing_bytes()?;
    let mut expected_signing = Vec::from(ATTESTATION_DOMAIN);
    expected_signing.extend_from_slice(GOLDEN_ATTESTATION_PAYLOAD_JSON.as_bytes());
    assert_eq!(signing_bytes, expected_signing);

    let sig_b64 = sign_attestation(&kp, &payload)?;
    assert_eq!(sig_b64, GOLDEN_ATTESTATION_SIG_B64);
    assert_eq!(
        hex::encode(STANDARD.decode(&sig_b64)?),
        GOLDEN_ATTESTATION_SIG_HEX
    );

    let wire = payload.into_signed(sig_b64);
    let wire_json = serde_json::to_vec(&wire)?;
    let reparsed: AttestationBundleV1 = parse_json_no_duplicate_keys(&wire_json)?;
    assert_eq!(reparsed, wire);
    verify_attestation(&vk, &reparsed)?;
    Ok(())
}

#[test]
fn golden_vector_receipt_v1_single_model() -> Result<(), Box<dyn Error>> {
    let kp = test_keypair()?;
    let vk = kp.verifying_key_bytes();
    let payload = golden_receipt_payload();

    let signing_bytes = payload.signing_bytes()?;
    let mut expected_signing = Vec::from(RECEIPT_DOMAIN);
    expected_signing.extend_from_slice(GOLDEN_RECEIPT_PAYLOAD_JSON.as_bytes());
    assert_eq!(signing_bytes, expected_signing);

    let sig_b64 = sign_receipt(&kp, &payload)?;
    assert_eq!(sig_b64, GOLDEN_RECEIPT_SIG_B64);
    assert_eq!(
        hex::encode(STANDARD.decode(&sig_b64)?),
        GOLDEN_RECEIPT_SIG_HEX
    );

    let wire = payload.into_signed(sig_b64);
    let wire_json = serde_json::to_vec(&wire)?;
    let reparsed: InferenceReceiptV1 = parse_json_no_duplicate_keys(&wire_json)?;
    assert_eq!(reparsed, wire);
    verify_receipt(&vk, &reparsed)?;
    Ok(())
}

#[derive(serde::Serialize)]
struct CanonicalEvidencePayload<'a> {
    schema_version: &'a str,
    exported_at_unix: u64,
    receipt_verifying_key_base64: &'a str,
    audience_sha256: &'a str,
    ledger_sha256: &'a str,
    ledger_summary: &'a EvidenceLedgerSummaryV1,
    boot_attestation: &'a AttestationBundleV1,
}

#[test]
fn golden_vector_evidence_bundle_v1() -> Result<(), Box<dyn Error>> {
    let att_wire = golden_attestation_payload().into_signed(GOLDEN_ATTESTATION_SIG_B64.to_string());
    let rcp_wire = golden_receipt_payload().into_signed(GOLDEN_RECEIPT_SIG_B64.to_string());
    let att_json = serde_json::to_vec(&att_wire)?;
    let rcp_json = serde_json::to_vec(&rcp_wire)?;

    let mut ledger_bytes = Vec::new();
    ledger_bytes.extend_from_slice(&att_json);
    ledger_bytes.push(b'\n');
    ledger_bytes.extend_from_slice(&rcp_json);
    ledger_bytes.push(b'\n');

    assert_eq!(sha256_hex(&ledger_bytes), GOLDEN_LEDGER_SHA256);
    assert_eq!(sha256_hex(&rcp_json), GOLDEN_HEAD_SHA256);

    let summary = EvidenceLedgerSummaryV1 {
        verified: true,
        boot_bundle_verified: true,
        assurance_tier: AssuranceTier::SovereignLocal,
        fips_mode: false,
        model_id: "meta-llama-3-8b".to_string(),
        model_manifest_sha256: "b".repeat(64),
        receipt_count: 1,
        last_seq: 1,
        head_sha256: Some(GOLDEN_HEAD_SHA256.to_string()),
    };

    let payload = CanonicalEvidencePayload {
        schema_version: EVIDENCE_BUNDLE_SCHEMA_VERSION,
        exported_at_unix: 1_765_200_020,
        receipt_verifying_key_base64: TEST_VERIFYING_KEY_B64,
        audience_sha256: TEST_AUDIENCE_SHA256,
        ledger_sha256: GOLDEN_LEDGER_SHA256,
        ledger_summary: &summary,
        boot_attestation: &att_wire,
    };
    let canonical_json = serde_json::to_vec(&payload)?;
    let mut hash_input = Vec::from(EVIDENCE_BUNDLE_DOMAIN);
    hash_input.extend_from_slice(&canonical_json);
    let computed_bundle_sha256 = hex::encode(digest(&SHA256, &hash_input).as_ref());
    assert_eq!(computed_bundle_sha256, GOLDEN_EVIDENCE_BUNDLE_SHA256);

    let bundle = EvidenceBundleV1 {
        schema_version: EVIDENCE_BUNDLE_SCHEMA_VERSION.to_string(),
        exported_at_unix: 1_765_200_020,
        receipt_verifying_key_base64: TEST_VERIFYING_KEY_B64.to_string(),
        audience_sha256: TEST_AUDIENCE_SHA256.to_string(),
        ledger_sha256: GOLDEN_LEDGER_SHA256.to_string(),
        ledger_summary: summary,
        boot_attestation: att_wire,
        bundle_sha256: GOLDEN_EVIDENCE_BUNDLE_SHA256.to_string(),
    };
    let dir = tempfile::tempdir()?;
    let ledger_path = dir.path().join("receipts.jsonl");
    let bundle_path = dir.path().join("evidence.json");
    std::fs::write(&ledger_path, &ledger_bytes)?;
    std::fs::write(&bundle_path, serde_json::to_vec(&bundle)?)?;

    let verified = verify_evidence_bundle_file(
        &bundle_path,
        &ledger_path,
        TEST_VERIFYING_KEY_B64,
        &LedgerCheckpoint {
            policy: crate::receipt::VerificationPolicy::default(),
            expected_min_seq: Some(1),
            expected_head_sha256: Some(GOLDEN_HEAD_SHA256.to_string()),
        },
    )?;
    assert_eq!(verified, bundle);
    Ok(())
}

#[test]
fn golden_vector_hpke_aad_v1_and_v2() -> Result<(), Box<dyn Error>> {
    let key32: [u8; 32] = core::array::from_fn(|i| u8::try_from(i).unwrap_or_default());
    let req_id = "req_01J0000000000000000000001";
    let grant_id = "grt_01J0000000000000000000001";
    let tier = AssuranceTier::ConfidentialGpu;
    let expires_at_unix = 1_765_200_300;

    let aad_v1 = build_hpke_request_aad(req_id, grant_id, tier, expires_at_unix, &key32)?;
    assert_eq!(hex::encode(&aad_v1), GOLDEN_HPKE_AAD_V1_HEX);

    let aad_v2_comp = build_hpke_request_aad_v2(
        "/v1/completions",
        req_id,
        grant_id,
        tier,
        expires_at_unix,
        &key32,
    )?;
    assert_eq!(
        hex::encode(&aad_v2_comp),
        GOLDEN_HPKE_AAD_V2_COMPLETIONS_HEX
    );

    let aad_v2_emb = build_hpke_request_aad_v2(
        "/v1/embeddings",
        req_id,
        grant_id,
        tier,
        expires_at_unix,
        &key32,
    )?;
    assert_eq!(hex::encode(&aad_v2_emb), GOLDEN_HPKE_AAD_V2_EMBEDDINGS_HEX);

    let aad_v2_resp = build_hpke_request_aad_v2(
        "/v1/responses",
        req_id,
        grant_id,
        tier,
        expires_at_unix,
        &key32,
    )?;
    assert_eq!(hex::encode(&aad_v2_resp), GOLDEN_HPKE_AAD_V2_RESPONSES_HEX);

    let aad_resp = build_hpke_response_aad(req_id, grant_id, tier, &key32)?;
    assert_eq!(hex::encode(&aad_resp), GOLDEN_HPKE_RESPONSE_AAD_HEX);

    let aad_stream = build_hpke_stream_aad_prefix(req_id, grant_id, tier, &key32)?;
    assert_eq!(hex::encode(&aad_stream), GOLDEN_HPKE_STREAM_AAD_PREFIX_HEX);
    Ok(())
}

#[test]
fn golden_vector_multilora_attestation_and_receipt_v1() -> Result<(), Box<dyn Error>> {
    let kp = test_keypair()?;
    let vk = kp.verifying_key_bytes();

    let mut att_payload = golden_attestation_payload();
    att_payload.lora_adapters = vec![
        MeasuredAdapterV1 {
            adapter_id: "lora_01".to_string(),
            manifest_sha256: "e".repeat(64),
        },
        MeasuredAdapterV1 {
            adapter_id: "lora_02".to_string(),
            manifest_sha256: "f".repeat(64),
        },
    ];
    let att_json = serde_json::to_string(&att_payload)?;
    assert_eq!(
        att_json,
        r#"{"schema_version":"ballast.attestation.v1","assurance_tier":"sovereign-local","hardware_tee":"none","fips_mode":false,"weight_verification":"pinned-local-dir","model_id":"meta-llama-3-8b","image_digest":null,"model_manifest_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","tls_spki_sha256":"dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd","hpke_public_key_base64":null,"receipt_verifying_key_base64":"11qYAYKxCrfVS/7TyWQHOg7hcvPapiMlrwIaaPcHURo=","nonce":"00112233445566778899aabbccddeeff","issued_at_unix":1765200000,"tee_quote_base64":null,"lora_adapters":[{"adapter_id":"lora_01","manifest_sha256":"eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"},{"adapter_id":"lora_02","manifest_sha256":"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"}]}"#
    );
    let att_sig = sign_attestation(&kp, &att_payload)?;
    let att_sig_bytes = STANDARD.decode(&att_sig)?;
    let att_bundle = att_payload.into_signed(att_sig.clone());
    verify_attestation(&vk, &att_bundle)?;

    // Stripping or tampering lora_adapters must fail signature verification.
    let mut stripped_att = att_bundle.clone();
    stripped_att.lora_adapters.clear();
    assert!(verify_attestation(&vk, &stripped_att).is_err());

    let mut rcp_payload = golden_receipt_payload();
    rcp_payload.model_id = "lora_01".to_string();
    rcp_payload.adapter_manifest_sha256 = Some("e".repeat(64));
    let rcp_json = serde_json::to_string(&rcp_payload)?;
    assert_eq!(
        rcp_json,
        r#"{"schema_version":"oags.inference-receipt.v1","seq":1,"prev_receipt_sha256":null,"receipt_id":"rcp_01J0000000000000000000001","request_id":"req_01J0000000000000000000001","grant_id":"grt_01J0000000000000000000001","tenant_id_hmac":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","model_id":"lora_01","weight_verification":"pinned-local-dir","model_manifest_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","assurance_tier":"sovereign-local","fips_mode":false,"reserved_tokens":1536,"prompt_tokens":128,"completion_tokens":64,"outcome":"succeeded","response_envelope_sha256":null,"issued_at_unix":1765200012,"adapter_manifest_sha256":"eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"}"#
    );
    let rcp_sig = sign_receipt(&kp, &rcp_payload)?;
    let rcp_sig_bytes = STANDARD.decode(&rcp_sig)?;
    let rcp = rcp_payload.into_signed(rcp_sig);
    verify_receipt(&vk, &rcp)?;
    crate::ledger::verify_receipt_against_boot_bundle(&rcp, &att_bundle)?;

    // Stripping or tampering adapter_manifest_sha256 must fail both signature and boot-bundle checks.
    let mut stripped_rcp = rcp.clone();
    stripped_rcp.adapter_manifest_sha256 = None;
    assert!(verify_receipt(&vk, &stripped_rcp).is_err());
    assert!(crate::ledger::verify_receipt_against_boot_bundle(&stripped_rcp, &att_bundle).is_err());

    // Deterministic signature pinning for RFC 8032 test key.
    assert_eq!(att_sig_bytes.len(), 64);
    assert_eq!(rcp_sig_bytes.len(), 64);
    let att_wire: AttestationBundleV1 =
        parse_json_no_duplicate_keys(&serde_json::to_vec(&att_bundle)?)?;
    assert_eq!(att_wire, att_bundle);
    let rcp_wire: InferenceReceiptV1 = parse_json_no_duplicate_keys(&serde_json::to_vec(&rcp)?)?;
    assert_eq!(rcp_wire, rcp);
    Ok(())
}

#[test]
fn golden_xwing_and_adapter_transcripts() -> Result<(), Box<dyn Error>> {
    use ballast_core::schema::{
        build_hpke_request_aad_v3, build_kms_lora_dek_aad, build_report_data_v4_transcript,
        pq_response_aad,
    };
    let tier = AssuranceTier::SovereignLocal;
    let hash = [7; 32];
    let inputs = [
        build_hpke_request_aad_v3("/v1/responses", "id", "grant", tier, 123, &hash)?,
        pq_response_aad("id", "grant", tier, &hash, false)?,
        pq_response_aad("id", "grant", tier, &hash, true)?,
        build_report_data_v4_transcript(b"v2", &hash)?,
        build_kms_lora_dek_aad(
            "nonce",
            &[9; 64],
            &"a".repeat(64),
            "adapter",
            &"b".repeat(64),
            &"c".repeat(64),
        )?,
    ];
    let expected = [
        "35cf408eadcb0000c9f66cf0d67f36aa9696866f8a35d593d2216f8b4ce0dc46",
        "a76c7d0bb89313ef98755d2ecf70b7323e857397a5ac4607a942c3701bbb0cb9",
        "17da073bf0361ea9f6f84878307d8a8f1a69b4e4afa5d8dc40989373855e6364",
        "d23de67056088abc796d7b5d536b2267ad148024b6e548d73f7849672a1dd1e0",
        "599fa62f3572d9e5739ac07d9a9b882f2a28c850ff9018d7fb33063a47e89d77",
    ];
    for (input, expected) in inputs.iter().zip(expected) {
        assert_eq!(sha256_hex(input), expected);
    }
    Ok(())
}

#[test]
fn hybrid_bundle_and_receipt_vector() -> Result<(), Box<dyn Error>> {
    use crate::receipt::{
        verify_bound_receipt, MlDsa87Keypair, VerificationPolicy, MAX_RECEIPT_HEADER_BYTES,
    };
    let ed = test_keypair()?;
    let pq = MlDsa87Keypair::generate()?;
    let mut payload = golden_attestation_payload();
    payload.mldsa87_verifying_key_base64 = Some(STANDARD.encode(pq.public_key()));
    let mut bundle = payload
        .clone()
        .into_signed(sign_attestation(&ed, &payload)?);
    bundle.mldsa87_signature_base64 = Some(pq.sign(&payload.signing_bytes()?, true)?);
    let vk = ed.verifying_key_bytes();
    verify_attestation(&vk, &bundle)?;
    let mut policy = VerificationPolicy {
        pin: Some(sha256_hex(pq.public_key())),
        ..VerificationPolicy::default()
    };
    policy.check(&bundle)?;
    policy.pin = Some("0".repeat(64));
    assert!(policy.check(&bundle).is_err());
    let p = golden_receipt_payload();
    let mut r = p.clone().into_signed(sign_receipt(&ed, &p)?);
    let pk = bundle.mldsa87_verifying_key_base64.as_deref();
    assert!(verify_bound_receipt(&vk, &r, pk).is_err());
    r.mldsa87_signature_base64 = Some(pq.sign(&p.signing_bytes()?, false)?);
    verify_bound_receipt(&vk, &r, pk)?;
    assert!(verify_receipt(&vk, &r).is_err());
    assert_eq!(MAX_RECEIPT_HEADER_BYTES, 12288);
    assert!(URL_SAFE_NO_PAD.encode(serde_json::to_vec(&r)?).len() <= MAX_RECEIPT_HEADER_BYTES);
    r.mldsa87_signature_base64 = bundle.mldsa87_signature_base64.take();
    assert!(verify_bound_receipt(&vk, &r, pk).is_err());
    assert!(verify_attestation(&vk, &bundle).is_err());
    let transcript =
        ballast_core::schema::build_report_data_v5_transcript(b"prior", &[1; 2592], &[2; 1568])?;
    assert_eq!(hex::encode(crate::receipt::sha512_chunks(&[&transcript])),"89de98f990d19c3f5d2e746e70af3c3367245cce996ab94807118a718a40622037facd1040a1a42baa50929b433fb42ee4d8a2a96a0b5c65ee190ca8f445400f");
    Ok(())
}
#[test]
fn level_five_roundtrip_and_cross_suite_rejection() -> Result<(), Box<dyn Error>> {
    use crate::hpke_pq::{
        setup_mlkem1024_sender, setup_pq_recipient, MlKem1024Keypair, PqRecipientKeypair,
    };
    let kp = MlKem1024Keypair::generate()?;
    let (enc, sender) = setup_mlkem1024_sender(kp.public_key())?;
    assert_eq!(enc.len(), 1568);
    assert_eq!(STANDARD.encode(&enc).len(), 2092);
    let aad = |kem| {
        ballast_core::schema::build_pq_request_aad(
            kem,
            "/v1/messages",
            "req",
            "grant",
            AssuranceTier::SovereignLocal,
            42,
            &crate::sha256(&enc),
        )
    };
    let (ct, reply) = sender.seal(&aad(0x42)?, b"test")?;
    assert!(kp.recipient(&enc)?.open(&aad(0x647a)?, &ct).is_err());
    assert!(setup_pq_recipient(&enc, &PqRecipientKeypair::generate()?).is_err());
    assert!(kp.recipient(&[0; 1120]).is_err());
    assert!(aad(3).is_err());
    let (plain, server) = kp.recipient(&enc)?.open(&aad(0x42)?, &ct)?;
    assert_eq!(plain.as_slice(), b"test");
    let sealed = server.seal_response(b"response", b"ok")?;
    assert_eq!(reply.open_response(b"response", &sealed)?.as_slice(), b"ok");
    Ok(())
}
