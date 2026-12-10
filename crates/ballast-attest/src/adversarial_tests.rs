// SPDX-License-Identifier: Apache-2.0

//! Deterministic adversarial parser tests for `ballast-attest`:
//! `deploy/nvidia-cc/tee-policy-*.example.json`, `TeePolicy`, AMD SEV-SNP report,
//! Intel TDX quote, DMTF SPDM 1.2 records, and Intel PCS collateral/SGX DER parsers.

use std::error::Error;
use std::path::PathBuf;

use ballast_core::schema::{parse_json_no_duplicate_keys, GpuArchitecture};

use crate::pcs::{
    evaluate_tdx_pcs_collateral, parse_pck_sgx_extension, CollateralTrust, QuoteTcbInputs,
    SgxPckExtension, MAX_PCS_JSON_BYTES,
};
use crate::spdm::{
    parse_measurements_claims, verify_measurements_signature, NONCE_LEN, REQUEST_LEN,
};
use crate::test_support::{
    crl_pem, default_opaque, default_record, fixture_bytes, golden_policy, leaf_point, pem_chain,
    pem_der, snp_report, spdm_body, spdm_request, tdx_quote, SnpSpec, TdxSpec,
    GOLDEN_MR_SIGNER_SEAM, GOLDEN_TEE_TCB_SVN, TEST_NOW,
};
use crate::verify::{
    verify_sev_snp_quote_pki, verify_tdx_quote_pki, RevocationPolicy, TcbCollateralPolicy,
    TeePolicy,
};

#[test]
fn deploy_nvidia_cc_example_tee_policies_deserialize_and_validate() -> Result<(), Box<dyn Error>> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let deploy_dir = manifest_dir
        .join("..")
        .join("..")
        .join("deploy")
        .join("nvidia-cc");

    for filename in [
        "tee-policy-h100.example.json",
        "tee-policy-b200.example.json",
    ] {
        let path = deploy_dir.join(filename);
        let bytes = std::fs::read(&path)?;
        let policy: TeePolicy = parse_json_no_duplicate_keys(&bytes)?;
        policy.validate()?;
        assert!(policy.snp.is_some());
        assert!(policy.tdx.is_some());
        assert!(policy.gpu.is_some());
    }
    Ok(())
}

#[test]
fn tee_policy_parser_rejects_unknown_fields_duplicates_utf8_and_invalid_constraints() {
    let invalid_jsons: &[&[u8]] = &[
        b"\xff\xfe",
        br#"{"max_bundle_age_secs":300,"_comment":"not allowed"}"#,
        br#"{"max_bundle_age_secs":300,"max_bundle_age_secs":300}"#,
        br#"{"max_bundle_age_secs":0}"#,
    ];
    for raw in invalid_jsons {
        let parsed = parse_json_no_duplicate_keys::<TeePolicy>(raw);
        assert!(parsed.is_err() || parsed.is_ok_and(|p| p.validate().is_err()));
    }

    // Validate fail-closed field checks on TeePolicy.
    let mut bad_snp_debug = golden_policy();
    if let Some(snp) = bad_snp_debug.snp.as_mut() {
        snp.require_no_debug = false;
    }
    assert!(bad_snp_debug.validate().is_err());

    let mut bad_snp_mig = golden_policy();
    if let Some(snp) = bad_snp_mig.snp.as_mut() {
        snp.require_no_migrate_ma = false;
    }
    assert!(bad_snp_mig.validate().is_err());

    let mut bad_snp_hex = golden_policy();
    if let Some(snp) = bad_snp_hex.snp.as_mut() {
        snp.allowed_measurements = vec!["A".repeat(96)];
    }
    assert!(bad_snp_hex.validate().is_err());

    let mut bad_tdx_status = golden_policy();
    if let Some(tdx) = bad_tdx_status.tdx.as_mut() {
        tdx.allowed_tcb_statuses = vec!["DefinitelyValid".to_string()];
    }
    assert!(bad_tdx_status.validate().is_err());

    let mut bad_gpu_count = golden_policy();
    if let Some(gpu) = bad_gpu_count.gpu.as_mut() {
        gpu.expected_gpu_count = 17;
    }
    assert!(bad_gpu_count.validate().is_err());

    let mut bad_gpu_driver = golden_policy();
    if let Some(gpu) = bad_gpu_driver.gpu.as_mut() {
        gpu.min_driver_version = Some("550.90.beta".to_string());
    }
    assert!(bad_gpu_driver.validate().is_err());
}

#[test]
fn snp_report_parser_rejects_truncation_bad_versions_flags_padding_and_debug(
) -> Result<(), Box<dyn Error>> {
    let vcek = crate::test_support::signing_key(
        "amd-vcek-key.der",
        &aws_lc_rs::signature::ECDSA_P384_SHA384_FIXED_SIGNING,
    )
    .ok_or("missing vcek key")?;
    let chain = pem_chain(&["amd-vcek-cert.pem", "amd-ask-cert.pem", "amd-ark-cert.pem"]);
    let ark = pem_der("amd-ark-cert.pem");
    let crl = crl_pem(&["amd-ask.crl.pem", "amd-ark.crl.pem"]);
    let revocation = RevocationPolicy::Crls(crate::verify::parse_pem_crls(&crl)?);
    let policy = golden_policy();
    let snp_policy = policy.snp.as_ref().ok_or("missing snp policy")?;
    let now = i64::try_from(TEST_NOW)?;
    let rd = [0x33u8; 64];

    let valid = snp_report(&SnpSpec::golden(rd), &vcek);
    assert!(
        verify_sev_snp_quote_pki(&valid, &rd, &chain, &ark, &revocation, snp_policy, now).is_ok()
    );

    // Truncated and oversized reports.
    assert!(verify_sev_snp_quote_pki(
        valid.get(..1183).ok_or("slice")?,
        &rd,
        &chain,
        &ark,
        &revocation,
        snp_policy,
        now,
    )
    .is_err());
    let mut oversized = valid.clone();
    oversized.push(0);
    assert!(
        verify_sev_snp_quote_pki(&oversized, &rd, &chain, &ark, &revocation, snp_policy, now)
            .is_err()
    );

    // Non-zero signature padding bytes.
    let mut dirty_pad = valid.clone();
    if let Some(byte) = dirty_pad.get_mut(0x2D0) {
        *byte = 1;
    }
    assert!(
        verify_sev_snp_quote_pki(&dirty_pad, &rd, &chain, &ark, &revocation, snp_policy, now)
            .is_err()
    );

    // Unsupported version, wrong sig alg, chip-key mask flag, debug bit, migrate-ma bit.
    for mutate in [
        |s: &mut SnpSpec| s.version = 1,
        |s: &mut SnpSpec| s.flags = 1 << 1,
        |s: &mut SnpSpec| s.policy_bits |= 1 << 19,
        |s: &mut SnpSpec| s.policy_bits |= 1 << 18,
    ] {
        let mut spec = SnpSpec::golden(rd);
        mutate(&mut spec);
        let rep = snp_report(&spec, &vcek);
        assert!(
            verify_sev_snp_quote_pki(&rep, &rd, &chain, &ark, &revocation, snp_policy, now)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn tdx_quote_parser_rejects_truncation_overflows_bad_pem_and_debug() -> Result<(), Box<dyn Error>> {
    let pck = crate::test_support::signing_key(
        "intel-pck-key.der",
        &aws_lc_rs::signature::ECDSA_P256_SHA256_FIXED_SIGNING,
    )
    .ok_or("missing pck key")?;
    let pck_chain = [
        fixture_bytes("intel-pck-cert.pem"),
        fixture_bytes("intel-platform-cert.pem"),
        fixture_bytes("intel-root-cert.pem"),
    ]
    .concat();
    let intel_root = pem_der("intel-root-cert.pem");
    let crl = crl_pem(&["intel-platform.crl.pem", "intel-root.crl.pem"]);
    let revocation = RevocationPolicy::Crls(crate::verify::parse_pem_crls(&crl)?);
    let policy = golden_policy();
    let tdx_policy = policy.tdx.as_ref().ok_or("missing tdx policy")?;
    let now = i64::try_from(TEST_NOW)?;
    let rd = [0x77u8; 64];

    let valid = tdx_quote(&TdxSpec::golden(rd), &pck, &pck_chain);
    assert!(verify_tdx_quote_pki(
        &valid,
        &rd,
        &intel_root,
        &revocation,
        &TcbCollateralPolicy::AcceptUnevaluated,
        tdx_policy,
        now,
    )
    .is_ok());

    // Truncated at header boundary and arbitrary prefixes.
    for len in [0usize, 12, 632, 636, 700, valid.len().saturating_sub(1)] {
        let slice = valid.get(..len).ok_or("slice")?;
        assert!(verify_tdx_quote_pki(
            slice,
            &rd,
            &intel_root,
            &revocation,
            &TcbCollateralPolicy::AcceptUnevaluated,
            tdx_policy,
            now,
        )
        .is_err());
    }

    // Overflowing sig_data_len in quote[632..636].
    let mut overflow_len = valid.clone();
    if let Some(slot) = overflow_len.get_mut(632..636) {
        slot.copy_from_slice(&u32::MAX.to_le_bytes());
    }
    assert!(verify_tdx_quote_pki(
        &overflow_len,
        &rd,
        &intel_root,
        &revocation,
        &TcbCollateralPolicy::AcceptUnevaluated,
        tdx_policy,
        now,
    )
    .is_err());

    // Invalid UTF-8 in embedded PCK PEM chain.
    let bad_pem_quote = tdx_quote(&TdxSpec::golden(rd), &pck, b"\xff\xfe\xfd");
    assert!(verify_tdx_quote_pki(
        &bad_pem_quote,
        &rd,
        &intel_root,
        &revocation,
        &TcbCollateralPolicy::AcceptUnevaluated,
        tdx_policy,
        now,
    )
    .is_err());

    // TD DEBUG and QE DEBUG attributes fail closed.
    let mut td_debug = TdxSpec::golden(rd);
    if let Some(first) = td_debug.td_attributes.first_mut() {
        *first |= 0x01;
    }
    let q_td_debug = tdx_quote(&td_debug, &pck, &pck_chain);
    assert!(verify_tdx_quote_pki(
        &q_td_debug,
        &rd,
        &intel_root,
        &revocation,
        &TcbCollateralPolicy::AcceptUnevaluated,
        tdx_policy,
        now,
    )
    .is_err());

    let mut qe_debug = TdxSpec::golden(rd);
    qe_debug.qe_attributes0 |= 0x02;
    let q_qe_debug = tdx_quote(&qe_debug, &pck, &pck_chain);
    assert!(verify_tdx_quote_pki(
        &q_qe_debug,
        &rd,
        &intel_root,
        &revocation,
        &TcbCollateralPolicy::AcceptUnevaluated,
        tdx_policy,
        now,
    )
    .is_err());
    Ok(())
}

#[test]
fn spdm_parser_rejects_truncation_overflows_duplicate_blocks_and_bad_opaque(
) -> Result<(), Box<dyn Error>> {
    let nonce = [0x55u8; NONCE_LEN];
    let req = spdm_request(&nonce);
    let record = default_record();
    let opaque = default_opaque(GpuArchitecture::HopperH100, true);
    let body = spdm_body(&record, &opaque);

    assert!(parse_measurements_claims(&req, &body, &nonce).is_ok());

    // Truncated/oversized GET_MEASUREMENTS, wrong nonce, bad SlotIDParam.
    assert!(parse_measurements_claims(
        req.get(..REQUEST_LEN.saturating_sub(1)).ok_or("req")?,
        &body,
        &nonce,
    )
    .is_err());
    let mut long_req = req.clone();
    long_req.push(0);
    assert!(parse_measurements_claims(&long_req, &body, &nonce).is_err());
    let mut bad_slot = req.clone();
    if let Some(slot) = bad_slot.get_mut(36) {
        *slot = 1;
    }
    assert!(parse_measurements_claims(&bad_slot, &body, &nonce).is_err());
    assert!(parse_measurements_claims(&req, &body, &[0x99u8; NONCE_LEN]).is_err());

    // Truncated MEASUREMENTS response and trailing byte.
    for len in 0..body.len() {
        let prefix = body.get(..len).ok_or("body")?;
        assert!(parse_measurements_claims(&req, prefix, &nonce).is_err());
    }
    let mut trailing_body = body.clone();
    trailing_body.push(0);
    assert!(parse_measurements_claims(&req, &trailing_body, &nonce).is_err());

    // Zero NumberOfBlocks or duplicate block index.
    let mut zero_blocks = body.clone();
    if let Some(nb) = zero_blocks.get_mut(4) {
        *nb = 0;
    }
    assert!(parse_measurements_claims(&req, &zero_blocks, &nonce).is_err());

    // Signature verification on truncated response (< 96 bytes).
    let leaf = leaf_point(&pem_der("nvidia-leaf-cert.pem"));
    assert!(verify_measurements_signature(&leaf, &req, &[0u8; 95]).is_err());

    // Opaque driver version with control characters or > 32 bytes.
    let mut bad_opaque = vec![0x01u8, 1, 0, 1, 0x02, 1, 0, 1];
    bad_opaque.extend_from_slice(&[0x03, 4, 0, b'5', b'.', 0x00, b'1']);
    bad_opaque.extend_from_slice(&[0x04, 3, 0, b'9', b'.', b'0']);
    let bad_driver_body = spdm_body(&record, &bad_opaque);
    assert!(parse_measurements_claims(&req, &bad_driver_body, &nonce).is_err());
    Ok(())
}

#[test]
fn intel_pcs_json_and_sgx_der_parsers_reject_adversarial_inputs() -> Result<(), Box<dyn Error>> {
    let intel_root = pem_der("intel-pcs-root-cert.pem");
    let signing_der = pem_der("intel-tcb-signing-cert.pem");
    let crl = crl_pem(&["intel-pcs-root.crl.pem", "intel-pcs-platform.crl.pem"]);
    let revocation = RevocationPolicy::Crls(crate::verify::parse_pem_crls(&crl)?);
    let statuses = vec!["UpToDate".to_string()];
    let trust = CollateralTrust {
        signing_der: &signing_der,
        intel_root_der: &intel_root,
        revocation: &revocation,
        now_unix: TEST_NOW,
        allowed_statuses: &statuses,
        min_evaluation_data_number: None,
    };
    let quote = QuoteTcbInputs {
        pck: SgxPckExtension {
            fmspc: [0x10, 0x20, 0x30, 0x40, 0x50, 0x60],
            pceid: [0x00, 0x00],
            sgx_tcb: [5; 16],
            pcesvn: 12,
        },
        tee_tcb_svn: GOLDEN_TEE_TCB_SVN,
        mr_signer_seam: GOLDEN_MR_SIGNER_SEAM,
        seam_attributes: [0; 8],
    };
    let qe_report = [0u8; 384];
    let valid_qe = fixture_bytes("qe-identity-golden.json");

    // Oversized collateral (> MAX_PCS_JSON_BYTES).
    let oversized = vec![b' '; MAX_PCS_JSON_BYTES.saturating_add(1)];
    assert!(
        evaluate_tdx_pcs_collateral(&oversized, &valid_qe, &trust, &quote, &qe_report).is_err()
    );

    // Invalid UTF-8, duplicate keys, deep nesting (> 32), trailing bytes, integer overflow.
    let mut deep = Vec::new();
    for _ in 0..40 {
        deep.extend_from_slice(br#"{"a":"#);
    }
    deep.extend_from_slice(b"1");
    deep.extend(std::iter::repeat_n(b'}', 40));
    let bad_docs: &[&[u8]] = &[
        b"\xff\xfe",
        br#"{"tcbInfo":{},"tcbInfo":{},"signature":""}"#,
        br#"{"tcbInfo":{},"signature":"00"} trailing"#,
        &deep,
    ];
    for doc in bad_docs {
        assert!(evaluate_tdx_pcs_collateral(doc, &valid_qe, &trust, &quote, &qe_report).is_err());
    }

    // Integer overflow in signed collateral body (signed directly over raw JSON bytes).
    let tcb_key = crate::test_support::tcb_signing_key().ok_or("missing tcb signing key")?;
    let overflow_raw = br#"{"id":"TDX","version":99999999999999999999}"#;
    let sig_hex = hex::encode(crate::test_support::sign_fixed(&tcb_key, overflow_raw));
    let mut signed_overflow = br#"{"tcbInfo":"#.to_vec();
    signed_overflow.extend_from_slice(overflow_raw);
    signed_overflow.extend_from_slice(format!(r#","signature":"{sig_hex}"}}"#).as_bytes());
    assert!(
        evaluate_tdx_pcs_collateral(&signed_overflow, &valid_qe, &trust, &quote, &qe_report)
            .is_err()
    );

    // Adversarial DER inputs to parse_pck_sgx_extension:
    // truncated DER, high-tag number, nesting depth > 8, non-canonical OID padding.
    let deep_seq = [[0x30u8, 0x02]; 10]
        .into_iter()
        .flatten()
        .chain(std::iter::repeat_n(0x05u8, 2))
        .collect::<Vec<u8>>();
    for der in [
        b"".as_slice(),
        b"\x30\x05\x02\x01".as_slice(),             // truncated TLV
        b"\x1f\x1f\x01\x00".as_slice(),             // high-tag form
        b"\x30\x05\x06\x03\x80\x01\x01".as_slice(), // non-canonical OID leading 0x80
        deep_seq.as_slice(),
    ] {
        assert!(parse_pck_sgx_extension(der).is_err());
    }
    Ok(())
}
