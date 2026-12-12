// SPDX-License-Identifier: Apache-2.0

//! Deterministic adversarial parser tests for `ballast-core` wire schemas and JSON guards.

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;

use crate::schema::{
    build_hpke_request_aad_v2, parse_json_no_duplicate_keys, AttestationBundlePayloadV1,
    ChatCompletionRequestV1, CompletionRequestV1, EmbeddingRequestV1, GpuArchitecture,
    GpuAttestBatchResponseV1, GpuAttestationEvidenceV1, HpkeRequestEnvelopeV1,
    HpkeResponseEnvelopeV1, HpkeStreamChunkV1, InferenceReceiptPayloadV1, KmsChallengeResponseV1,
    OagsInferenceGrantV1, ReceiptOutcome, ResponsesRequestV1, SchemaError, WeightVerificationMode,
    ATTESTATION_SCHEMA_VERSION, GPU_ATTESTATION_SCHEMA_VERSION, GPU_ATTEST_BATCH_SCHEMA_VERSION,
    GRANT_SCHEMA_VERSION, HPKE_SCHEMA_VERSION, HPKE_STREAM_SCHEMA_VERSION,
    KMS_CHALLENGE_SCHEMA_VERSION, MAX_GPU_DEVICES, MAX_SAFE_JSON_INT, RECEIPT_SCHEMA_VERSION,
};
use crate::AssuranceTier;

fn hex64(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn valid_grant() -> OagsInferenceGrantV1 {
    OagsInferenceGrantV1 {
        schema_version: GRANT_SCHEMA_VERSION.to_string(),
        grant_id: "grt_1".to_string(),
        tenant_id: "tenant-alpha".to_string(),
        issuer_id: "issuer-1".to_string(),
        audience: hex64('a'),
        allowed_models: vec!["llama-3".to_string()],
        min_assurance_tier: AssuranceTier::SovereignLocal,
        max_prompt_tokens: 4096,
        max_completion_tokens: 512,
        max_total_tokens_budget: 100_000,
        not_before_unix: 1000,
        expires_at_unix: 2000,
    }
}

#[test]
fn json_parser_rejects_malformed_utf8_control_chars_and_trailing_garbage() {
    let invalid_utf8: &[&[u8]] = &[
        b"{\"model\":\"\xff\",\"messages\":[]}",
        b"{\"model\":\"\xc3\x28\",\"messages\":[]}",
        b"{\"model\":\"\xe2\x82\",\"messages\":[]}",
        b"{\"model\":\"\xed\xa0\x80\",\"messages\":[]}",
    ];
    for raw in invalid_utf8 {
        assert!(matches!(
            parse_json_no_duplicate_keys::<ChatCompletionRequestV1>(raw),
            Err(SchemaError::Json(_))
        ));
    }

    // Raw unescaped control characters inside strings are forbidden by RFC 8259.
    for ctrl in [0x00u8, 0x0au8, 0x1fu8] {
        let mut raw = br#"{"model":"abc"#.to_vec();
        raw.push(ctrl);
        raw.extend_from_slice(br#"","messages":[]}"#);
        assert!(matches!(
            parse_json_no_duplicate_keys::<ChatCompletionRequestV1>(&raw),
            Err(SchemaError::Json(_))
        ));
    }

    // Trailing garbage and concatenated JSON values must fail.
    for trailing in [
        br#"{"model":"m","messages":[]} trailing"#.as_slice(),
        br#"{"model":"m","messages":[]}{}"#.as_slice(),
        br#"{"model":"m","messages":[]},"#.as_slice(),
        b"",
        b"   \t\n ",
    ] {
        assert!(matches!(
            parse_json_no_duplicate_keys::<ChatCompletionRequestV1>(trailing),
            Err(SchemaError::Json(_))
        ));
    }
}

#[test]
fn json_parser_rejects_duplicate_keys_across_root_nested_arrays_and_escapes() {
    let cases: &[(&[u8], &str)] = &[
        (br#"{"a":1,"a":2}"#, "a"),
        (br#"{"outer":{"inner":1,"inner":2}}"#, "inner"),
        (br#"{"arr":[{"k":1,"k":2}]}"#, "k"),
        (br#"{"\u0061":1,"a":2}"#, "a"),
        (br#"{"a":[1,{"deep":{"x":true,"x":false}}]}"#, "x"),
    ];
    for (raw, expected_key) in cases {
        let err = parse_json_no_duplicate_keys::<serde_json::Value>(raw);
        assert_eq!(
            err,
            Err(SchemaError::DuplicateKey((*expected_key).to_string()))
        );
    }
}

#[test]
fn json_parser_rejects_deep_nesting_and_huge_numbers_without_panicking() {
    // Exceed serde_json recursion depth limit (128).
    let depth: usize = 200;
    let mut deep = Vec::with_capacity(depth.saturating_mul(6));
    for _ in 0..depth {
        deep.extend_from_slice(br#"{"a":"#);
    }
    deep.extend_from_slice(b"1");
    deep.extend(std::iter::repeat_n(b'}', depth));
    assert!(matches!(
        parse_json_no_duplicate_keys::<serde_json::Value>(&deep),
        Err(SchemaError::Json(_))
    ));

    // Array deep nesting.
    let mut deep_arr = vec![b'['; depth];
    deep_arr.push(b'1');
    deep_arr.extend(std::iter::repeat_n(b']', depth));
    assert!(matches!(
        parse_json_no_duplicate_keys::<serde_json::Value>(&deep_arr),
        Err(SchemaError::Json(_))
    ));

    // Huge integer overflowing u64 and huge float overflowing f64.
    let huge_u64 = br#"{"schema_version":"ballast.hpke.stream.v1","seq":18446744073709551616,"fin":true,"ciphertext_base64":"AAAA"}"#;
    assert!(matches!(
        parse_json_no_duplicate_keys::<HpkeStreamChunkV1>(huge_u64),
        Err(SchemaError::Json(_))
    ));

    let neg_u64 = br#"{"schema_version":"ballast.hpke.stream.v1","seq":-1,"fin":true,"ciphertext_base64":"AAAA"}"#;
    assert!(matches!(
        parse_json_no_duplicate_keys::<HpkeStreamChunkV1>(neg_u64),
        Err(SchemaError::Json(_))
    ));

    let huge_float =
        br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":1e99999}"#;
    assert!(matches!(
        parse_json_no_duplicate_keys::<ChatCompletionRequestV1>(huge_float),
        Err(SchemaError::Json(_))
    ));
}

#[test]
fn schema_parsers_reject_unknown_fields_and_enforce_boundary_sizes() {
    // Unknown fields rejected on every strict schema.
    assert!(matches!(
        parse_json_no_duplicate_keys::<CompletionRequestV1>(
            br#"{"model":"m","prompt":"hi","best_of":2}"#,
        ),
        Err(SchemaError::Json(_))
    ));
    assert!(matches!(
        parse_json_no_duplicate_keys::<EmbeddingRequestV1>(
            br#"{"model":"m","input":"hi","user":"u"}"#,
        ),
        Err(SchemaError::Json(_))
    ));
    assert!(matches!(
        parse_json_no_duplicate_keys::<ResponsesRequestV1>(
            br#"{"model":"m","input":"hi","previous_response_id":"resp_1"}"#,
        ),
        Err(SchemaError::Json(_))
    ));

    // Grant boundary checks.
    let mut grant = valid_grant();
    grant.grant_id = String::new();
    assert!(grant.validate_fields().is_err());
    grant.grant_id = "g".repeat(128);
    assert_eq!(grant.validate_fields(), Ok(()));
    grant.grant_id = "g".repeat(129);
    assert!(grant.validate_fields().is_err());
    grant.grant_id = "grt_1".to_string();

    grant.tenant_id = "bad/tenant".to_string();
    assert!(grant.validate_fields().is_err());
    grant.tenant_id = "t".repeat(129);
    assert!(grant.validate_fields().is_err());
    grant.tenant_id = "tenant-1".to_string();

    grant.allowed_models = Vec::new();
    assert!(grant.validate_fields().is_err());
    grant.allowed_models = vec!["llama-3".to_string()];

    grant.max_prompt_tokens = 0;
    assert!(grant.validate_fields().is_err());
    grant.max_prompt_tokens = MAX_SAFE_JSON_INT;
    assert_eq!(grant.validate_fields(), Ok(()));
    grant.max_prompt_tokens = MAX_SAFE_JSON_INT.saturating_add(1);
    assert_eq!(
        grant.validate_fields(),
        Err(SchemaError::IntegerOutOfRange {
            field: "max_prompt_tokens"
        })
    );

    // HPKE envelope & stream chunk boundary checks.
    let hpke_req = HpkeRequestEnvelopeV1 {
        schema_version: HPKE_SCHEMA_VERSION.to_string(),
        request_id: "r".repeat(128),
        expires_at_unix: MAX_SAFE_JSON_INT,
        enc_base64: "AAAA".to_string(),
        ciphertext_base64: "BBBB".to_string(),
        response_enc_pubkey_base64: "CCCC".to_string(),
    };
    assert_eq!(hpke_req.validate(), Ok(()));
    let mut bad_req = hpke_req.clone();
    bad_req.request_id = "r".repeat(129);
    assert!(bad_req.validate().is_err());
    let mut bad_exp = hpke_req;
    bad_exp.expires_at_unix = MAX_SAFE_JSON_INT.saturating_add(1);
    assert!(bad_exp.validate().is_err());

    let hpke_resp = HpkeResponseEnvelopeV1 {
        schema_version: HPKE_SCHEMA_VERSION.to_string(),
        request_id: "req_1".to_string(),
        enc_base64: String::new(),
        ciphertext_base64: "BBBB".to_string(),
    };
    assert!(hpke_resp.validate().is_err());

    let stream_chunk = HpkeStreamChunkV1 {
        schema_version: HPKE_STREAM_SCHEMA_VERSION.to_string(),
        seq: MAX_SAFE_JSON_INT.saturating_add(1),
        fin: false,
        ciphertext_base64: "AAAA".to_string(),
    };
    assert!(stream_chunk.validate().is_err());

    // KMS challenge boundary checks.
    let kms_ok = KmsChallengeResponseV1 {
        schema_version: KMS_CHALLENGE_SCHEMA_VERSION.to_string(),
        challenge_nonce_hex: "0a".repeat(16),
        key_id: "key-1".to_string(),
        expires_at_unix: MAX_SAFE_JSON_INT,
    };
    assert_eq!(kms_ok.validate(), Ok(()));
    let mut kms_short_nonce = kms_ok;
    kms_short_nonce.challenge_nonce_hex = "0a".repeat(15);
    assert!(kms_short_nonce.validate().is_err());

    // Empty endpoint_path in HPKE AAD v2 must fail closed.
    assert!(build_hpke_request_aad_v2(
        "",
        "req_1",
        "grt_1",
        AssuranceTier::ConfidentialCpu,
        1000,
        &[0u8; 32],
    )
    .is_err());
}

#[test]
fn gpu_evidence_and_receipt_and_attestation_boundary_checks() {
    let valid_pem = "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n".to_string();
    let valid_gpu = GpuAttestationEvidenceV1 {
        schema_version: GPU_ATTESTATION_SCHEMA_VERSION.to_string(),
        device_count: 1,
        gpu_architecture: GpuArchitecture::HopperH100,
        spdm_request_base64: STANDARD.encode([1u8; 4]),
        spdm_response_base64: STANDARD.encode([2u8; 140]),
        cert_chain_pem: valid_pem.clone(),
    };
    assert_eq!(valid_gpu.validate(), Ok(()));

    // Boundary failures on SPDM lengths, PEM length, and device_count.
    let mut short_req = valid_gpu.clone();
    short_req.spdm_request_base64 = STANDARD.encode([1u8; 3]);
    assert!(short_req.validate().is_err());

    let mut long_req = valid_gpu.clone();
    long_req.spdm_request_base64 = STANDARD.encode([1u8; 257]);
    assert!(long_req.validate().is_err());

    let mut short_resp = valid_gpu.clone();
    short_resp.spdm_response_base64 = STANDARD.encode([2u8; 139]);
    assert!(short_resp.validate().is_err());

    let mut long_resp = valid_gpu.clone();
    long_resp.spdm_response_base64 = STANDARD.encode(vec![2u8; 49_153]);
    assert!(long_resp.validate().is_err());

    let mut bad_pem = valid_gpu.clone();
    bad_pem.cert_chain_pem = "not a cert".to_string();
    assert!(bad_pem.validate().is_err());

    let mut oversized_pem = valid_gpu.clone();
    oversized_pem.cert_chain_pem = format!("{valid_pem}{}", "A".repeat(32_768));
    assert!(oversized_pem.validate().is_err());

    let mut batch = GpuAttestBatchResponseV1 {
        schema_version: GPU_ATTEST_BATCH_SCHEMA_VERSION.to_string(),
        gpus: Vec::new(),
    };
    assert!(batch.validate().is_err());
    batch.gpus = vec![valid_gpu; usize::from(MAX_GPU_DEVICES).saturating_add(1)];
    assert!(batch.validate().is_err());

    // Receipt seq == 0 and prev_receipt_sha256 invariants.
    let mut rcp = InferenceReceiptPayloadV1 {
        schema_version: RECEIPT_SCHEMA_VERSION.to_string(),
        seq: 0,
        prev_receipt_sha256: None,
        receipt_id: "rcp_1".to_string(),
        request_id: "req_1".to_string(),
        grant_id: "grt_1".to_string(),
        tenant_id_hmac: hex64('a'),
        model_id: "m".to_string(),
        weight_verification: WeightVerificationMode::PinnedLocalDir,
        model_manifest_sha256: hex64('b'),
        adapter_manifest_sha256: None,
        assurance_tier: AssuranceTier::SovereignLocal,
        fips_mode: false,
        reserved_tokens: 100,
        prompt_tokens: None,
        completion_tokens: None,
        outcome: ReceiptOutcome::UpstreamError,
        response_envelope_sha256: None,
        issued_at_unix: 1000,
    };
    assert!(rcp.validate().is_err());
    rcp.seq = 1;
    rcp.prev_receipt_sha256 = Some(hex64('c'));
    assert!(rcp.validate().is_err());
    rcp.seq = 2;
    rcp.prev_receipt_sha256 = None;
    assert!(rcp.validate().is_err());

    // Attestation bundle forbids GPU attestation outside confidential-gpu.
    let att = AttestationBundlePayloadV1 {
        schema_version: ATTESTATION_SCHEMA_VERSION.to_string(),
        assurance_tier: AssuranceTier::ConfidentialCpu,
        hardware_tee: "sev-snp".to_string(),
        fips_mode: true,
        weight_verification: WeightVerificationMode::PinnedLocalDir,
        model_id: "m".to_string(),
        image_digest: None,
        model_manifest_sha256: hex64('b'),
        lora_adapters: Vec::new(),
        tls_spki_sha256: hex64('c'),
        mldsa87_verifying_key_base64: None,
        mlkem1024_public_key_base64: None,
        pq_hpke_public_key_base64: None,
        hpke_public_key_base64: Some("AAAA".to_string()),
        receipt_verifying_key_base64: "BBBB".to_string(),
        nonce: "00".repeat(16),
        issued_at_unix: 1000,
        tee_quote_base64: Some("CCCC".to_string()),
        gpu_attestation: Some(short_req),
        additional_gpu_attestations: None,
    };
    assert!(att.validate().is_err());
}
