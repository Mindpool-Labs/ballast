// SPDX-License-Identifier: Apache-2.0

//! Unit tests for the offline Intel PCS collateral verifier.
//!
//! Positive cases use the signed golden fixtures. Negative cases re-sign a modified body with
//! the committed TCB Signing test key, so each rejection depends on exactly one field.

use super::*;
use crate::test_support::{
    fixture_bytes, golden_collateral_body, pcs_crl_pem, pcs_pck_key, pem_der, signed_collateral,
    GOLDEN_MR_SIGNER_SEAM, GOLDEN_TEE_TCB_SVN, TEST_NOW,
};
use crate::verify::{parse_pem_crls, RevocationPolicy};
use serde_json::{json, Value};

/// Owns the trust inputs so a test can borrow a [`CollateralTrust`] from them.
struct Trust {
    signing: Vec<u8>,
    root: Vec<u8>,
    revocation: RevocationPolicy,
    statuses: Vec<String>,
}

impl Trust {
    fn golden() -> Self {
        Self {
            signing: pem_der("intel-tcb-signing-cert.pem"),
            root: pem_der("intel-pcs-root-cert.pem"),
            revocation: RevocationPolicy::Crls(parse_pem_crls(&pcs_crl_pem()).unwrap_or_default()),
            statuses: vec!["UpToDate".to_string()],
        }
    }

    fn view(&self, min: Option<u32>) -> CollateralTrust<'_> {
        CollateralTrust {
            signing_der: &self.signing,
            intel_root_der: &self.root,
            revocation: &self.revocation,
            now_unix: TEST_NOW,
            allowed_statuses: &self.statuses,
            min_evaluation_data_number: min,
        }
    }
}

fn golden_tcb_info() -> Vec<u8> {
    fixture_bytes("tcb-info-golden.json")
}

fn golden_qe_identity() -> Vec<u8> {
    fixture_bytes("qe-identity-golden.json")
}

/// The TCB body that `tcb-info-golden.json` signs.
fn tcb_body() -> Value {
    golden_collateral_body("tcb-info-golden.json", "tcbInfo")
}

/// The QE identity body that `qe-identity-golden.json` signs.
fn qe_body() -> Value {
    golden_collateral_body("qe-identity-golden.json", "enclaveIdentity")
}

fn set(body: &mut Value, key: &str, value: Value) {
    if let Some(object) = body.as_object_mut() {
        object.insert(key.to_string(), value);
    }
}

/// Re-signs a modified `TCBInfo` body.
fn tcb_signed(body: &Value) -> Vec<u8> {
    signed_collateral("tcbInfo", body)
}

fn qe_signed(body: &Value) -> Vec<u8> {
    signed_collateral("enclaveIdentity", body)
}

/// Returns the golden PCK SGX extension values from the PCS PCK fixture.
fn golden_pck() -> Result<SgxPckExtension, AttestError> {
    pck_sgx_extension(&pem_der("intel-pcs-pck-cert.pem"))
}

/// Quote TCB inputs that the golden `TCBInfo` and `TD_QE` identity accept.
fn golden_quote() -> Result<QuoteTcbInputs, AttestError> {
    Ok(QuoteTcbInputs {
        pck: golden_pck()?,
        tee_tcb_svn: GOLDEN_TEE_TCB_SVN,
        mr_signer_seam: GOLDEN_MR_SIGNER_SEAM,
        seam_attributes: [0; 8],
    })
}

/// A 384-byte `TD_QE` report with the fields the PCS identity compares.
fn qe_report(mrsigner: [u8; 32], isvsvn: u16, attributes0: u8) -> Vec<u8> {
    let mut report = vec![0u8; 384];
    if let Some(slot) = report.get_mut(48) {
        *slot = attributes0;
    }
    if let Some(dst) = report.get_mut(128..160) {
        dst.copy_from_slice(&mrsigner);
    }
    if let Some(dst) = report.get_mut(256..258) {
        dst.copy_from_slice(&2u16.to_le_bytes());
    }
    if let Some(dst) = report.get_mut(258..260) {
        dst.copy_from_slice(&isvsvn.to_le_bytes());
    }
    report
}

fn golden_qe_report() -> Vec<u8> {
    qe_report([0x33; 32], 3, 0x04)
}

/// Asserts that `result` is rejected with a reason that contains `needle`.
fn expect_err<T: std::fmt::Debug>(result: Result<T, AttestError>, needle: &str) {
    let reason = match result {
        Err(AttestError::InvalidQuote(reason) | AttestError::InvalidConfig(reason)) => reason,
        other => format!("not rejected: {other:?}"),
    };
    assert!(
        !needle.is_empty() && reason.contains(needle),
        "expected `{needle}`, got `{reason}`"
    );
}

// ---- JSON scanner -------------------------------------------------------------------------

fn scan(text: &[u8]) -> Result<Json<'_>, AttestError> {
    Scanner::parse_document(text)
}

#[test]
fn json_scanner_accepts_the_golden_collateral() -> Result<(), AttestError> {
    let bytes = golden_tcb_info();
    let root = scan(&bytes)?;
    assert!(root.field("tcbInfo")?.field("tcbLevels")?.array().is_ok());
    Ok(())
}

#[test]
fn json_scanner_rejects_duplicate_keys_at_every_depth() {
    let cases = [
        r#"{"a":1,"a":2}"#,
        r#"{"x":{"a":1,"a":2}}"#,
        r#"{"x":[{"a":1,"a":2}]}"#,
        r#"{"a":{"b":{"c":{"d":1,"d":2}}}}"#,
        r#"{"a":{"b":1},"a":{"b":2}}"#,
        r#"{"a":1,"a":2}"#,
    ];
    for case in cases {
        expect_err(scan(case.as_bytes()), "duplicate");
    }
}

#[test]
fn json_scanner_enforces_the_depth_bound() -> Result<(), AttestError> {
    let ok = format!(
        "{}{}",
        "[".repeat(MAX_JSON_DEPTH),
        "]".repeat(MAX_JSON_DEPTH)
    );
    scan(ok.as_bytes())?;
    let too_deep = format!(
        "{}{}",
        "[".repeat(MAX_JSON_DEPTH.saturating_add(1)),
        "]".repeat(MAX_JSON_DEPTH.saturating_add(1))
    );
    expect_err(scan(too_deep.as_bytes()), "depth");
    Ok(())
}

#[test]
fn json_scanner_enforces_the_size_bound() -> Result<(), AttestError> {
    let mut at_limit = b"{}".to_vec();
    at_limit.resize(MAX_PCS_JSON_BYTES, b' ');
    scan(&at_limit)?;
    let mut over = b"{}".to_vec();
    over.resize(MAX_PCS_JSON_BYTES.saturating_add(1), b' ');
    expect_err(scan(&over), "512 KiB");
    Ok(())
}

#[test]
fn json_strings_follow_the_escape_rules() -> Result<(), AttestError> {
    let ok = scan(br#""\u00e9\n\"\\\/\ud83d\ude00""#)?;
    assert_eq!(ok.text()?, "\u{e9}\n\"\\/\u{1F600}");
    expect_err(scan(b"\"\x01\""), "control");
    expect_err(scan(br#""\x""#), "escape");
    expect_err(scan(br#""\ud800""#), "surrogate");
    expect_err(scan(br#""\udc00""#), "surrogate");
    expect_err(scan(br#""\ud800A""#), "surrogate");
    expect_err(scan(br#""\u12""#), "unicode");
    Ok(())
}

#[test]
fn json_numbers_follow_the_strict_grammar() -> Result<(), AttestError> {
    for ok in ["0", "-1", "1.5e3", "2E+2", "10"] {
        scan(ok.as_bytes())?;
    }
    for bad in ["01", "1.", "+1", ".5", "1e", "-", "1.2.3"] {
        assert!(scan(bad.as_bytes()).is_err(), "accepted `{bad}`");
    }
    Ok(())
}

#[test]
fn json_structure_is_strict() {
    for bad in [
        "{} {}",
        r#"{"a" 1}"#,
        "[1,]",
        r#"{"a":1,}"#,
        "tru",
        "nul",
        "{\"a\":1",
        "",
        "   ",
    ] {
        assert!(scan(bad.as_bytes()).is_err(), "accepted `{bad}`");
    }
}

#[test]
fn json_rejects_invalid_utf8() {
    assert!(scan(b"\"\xff\"").is_err());
}

// ---- Signed collateral --------------------------------------------------------------------

#[test]
fn golden_tcb_info_verifies_and_returns_the_evaluation_number() -> Result<(), AttestError> {
    let trust = Trust::golden();
    let number = verify_intel_tcb_info(&golden_tcb_info(), &trust.view(None), &golden_quote()?)?;
    assert_eq!(number, 17);
    Ok(())
}

#[test]
fn golden_qe_identity_verifies_and_returns_the_evaluation_number() -> Result<(), AttestError> {
    let trust = Trust::golden();
    let number = verify_intel_qe_identity(
        &golden_qe_identity(),
        &trust.view(None),
        &golden_qe_report(),
    )?;
    assert_eq!(number, 17);
    Ok(())
}

#[test]
fn tampered_signed_body_fails_the_signature() -> Result<(), AttestError> {
    let trust = Trust::golden();
    let mut bytes = golden_tcb_info();
    let needle = br#""tcbEvaluationDataNumber":17"#;
    let at = bytes
        .windows(needle.len())
        .position(|window| window == needle)
        .ok_or_else(|| AttestError::InvalidConfig("fixture drifted".to_string()))?;
    let digit = at.saturating_add(needle.len()).saturating_sub(1);
    if let Some(byte) = bytes.get_mut(digit) {
        *byte = b'8';
    }
    expect_err(
        verify_intel_tcb_info(&bytes, &trust.view(None), &golden_quote()?),
        "signature",
    );
    Ok(())
}

#[test]
fn signature_must_be_exactly_128_hex_characters() -> Result<(), AttestError> {
    let point = pem_der("intel-tcb-signing-cert.pem");
    let key = crate::verify::verify_x509_chain(
        CertRole::IntelTcbSigning,
        &[point],
        &pem_der("intel-pcs-root-cert.pem"),
        &RevocationPolicy::Crls(parse_pem_crls(&pcs_crl_pem()).unwrap_or_default()),
        TEST_NOW,
    )?;
    let good = golden_tcb_info();
    let text = String::from_utf8(good.clone()).unwrap_or_default();
    let sig_start = text
        .find("\"signature\":\"")
        .ok_or_else(|| AttestError::InvalidConfig("fixture drifted".to_string()))?
        .saturating_add("\"signature\":\"".len());
    let sig_end = text.len().saturating_sub("\"}\n".len());
    let head = text.get(..sig_start).unwrap_or_default();
    let tail = text.get(sig_end..).unwrap_or_default();
    let short = format!("{head}ab{tail}");
    expect_err(
        open_signed(short.as_bytes(), "tcbInfo", &key.public_point),
        "128 hex",
    );
    let nonhex = format!("{head}{}{tail}", "g".repeat(SIGNATURE_HEX_LEN));
    expect_err(
        open_signed(nonhex.as_bytes(), "tcbInfo", &key.public_point),
        "not hex",
    );
    Ok(())
}

#[test]
fn collateral_with_an_unexpected_member_is_rejected() -> Result<(), AttestError> {
    let trust = Trust::golden();
    let body = tcb_body();
    let mut doc = serde_json::Map::new();
    doc.insert("tcbInfo".to_string(), body);
    doc.insert("extra".to_string(), json!(1));
    doc.insert("signature".to_string(), json!("00"));
    let bytes = serde_json::to_vec(&Value::Object(doc)).unwrap_or_default();
    expect_err(
        verify_intel_tcb_info(&bytes, &trust.view(None), &golden_quote()?),
        "unexpected member",
    );
    Ok(())
}

// ---- TCBInfo ------------------------------------------------------------------------------

#[test]
fn tcb_info_rejects_a_quote_fmspc_mismatch() -> Result<(), AttestError> {
    let trust = Trust::golden();
    let mut quote = golden_quote()?;
    quote.pck.fmspc = [0; 6];
    expect_err(
        verify_intel_tcb_info(&golden_tcb_info(), &trust.view(None), &quote),
        "FMSPC",
    );
    Ok(())
}

#[test]
fn tcb_info_rejects_an_expired_next_update() -> Result<(), AttestError> {
    let trust = Trust::golden();
    let mut body = tcb_body();
    set(&mut body, "nextUpdate", json!("2026-02-01T00:00:00Z"));
    expect_err(
        verify_intel_tcb_info(&tcb_signed(&body), &trust.view(None), &golden_quote()?),
        "window",
    );
    Ok(())
}

#[test]
fn tcb_info_rejects_a_document_not_yet_issued() -> Result<(), AttestError> {
    let trust = Trust::golden();
    let mut body = tcb_body();
    set(&mut body, "issueDate", json!("2026-09-01T00:00:00Z"));
    expect_err(
        verify_intel_tcb_info(&tcb_signed(&body), &trust.view(None), &golden_quote()?),
        "window",
    );
    Ok(())
}

#[test]
fn tcb_info_rejects_a_rolled_back_evaluation_number() -> Result<(), AttestError> {
    let trust = Trust::golden();
    expect_err(
        verify_intel_tcb_info(&golden_tcb_info(), &trust.view(Some(18)), &golden_quote()?),
        "policy floor",
    );
    let number =
        verify_intel_tcb_info(&golden_tcb_info(), &trust.view(Some(17)), &golden_quote()?)?;
    assert_eq!(number, 17);
    Ok(())
}

#[test]
fn tcb_info_rejects_wrong_identity_and_version() -> Result<(), AttestError> {
    let trust = Trust::golden();
    let mut body = tcb_body();
    set(&mut body, "id", json!("SGX"));
    expect_err(
        verify_intel_tcb_info(&tcb_signed(&body), &trust.view(None), &golden_quote()?),
        "TDX version 3",
    );
    let mut body = tcb_body();
    set(&mut body, "version", json!(2));
    expect_err(
        verify_intel_tcb_info(&tcb_signed(&body), &trust.view(None), &golden_quote()?),
        "TDX version 3",
    );
    Ok(())
}

#[test]
fn first_matching_revoked_level_is_not_rescued_by_a_lower_uptodate_level() -> Result<(), AttestError>
{
    let trust = Trust::golden();
    let mut body = tcb_body();
    let revoked = json!({
        "tcb": {
            "sgxtcbcomponents": vec![json!({"svn": 0}); 16],
            "pcesvn": 0,
            "tdxtcbcomponents": vec![json!({"svn": 0}); 16]
        },
        "tcbDate": "2020-01-01T00:00:00Z",
        "tcbStatus": "Revoked"
    });
    if let Some(levels) = body.get_mut("tcbLevels").and_then(Value::as_array_mut) {
        levels.insert(0, revoked);
    }
    expect_err(
        verify_intel_tcb_info(&tcb_signed(&body), &trust.view(None), &golden_quote()?),
        "not allowed",
    );
    Ok(())
}

#[test]
fn first_matching_outofdate_level_is_not_rescued_by_a_later_uptodate_match(
) -> Result<(), AttestError> {
    let trust = Trust::golden();
    let mut quote = golden_quote()?;
    quote.tee_tcb_svn = [0; 16];
    quote.pck.sgx_tcb = [9; 16];
    // With TEE_TCB_SVN zero, the first level (tdx 4,3,...) does not match; the second level
    // (all zero, OutOfDate) matches and is first, so the lower status decides the result.
    expect_err(
        verify_intel_tcb_info(&golden_tcb_info(), &trust.view(None), &quote),
        "not allowed",
    );
    let statuses = vec!["UpToDate".to_string(), "OutOfDate".to_string()];
    let allowed = CollateralTrust {
        allowed_statuses: &statuses,
        ..trust.view(None)
    };
    assert_eq!(
        verify_intel_tcb_info(&golden_tcb_info(), &allowed, &quote)?,
        17
    );
    Ok(())
}

#[test]
fn no_matching_tcb_level_is_rejected() -> Result<(), AttestError> {
    let trust = Trust::golden();
    let mut body = tcb_body();
    if let Some(levels) = body.get_mut("tcbLevels").and_then(Value::as_array_mut) {
        levels.retain(|level| {
            level
                .get("tcbStatus")
                .and_then(Value::as_str)
                .is_some_and(|status| status == "UpToDate")
        });
    }
    let mut quote = golden_quote()?;
    quote.tee_tcb_svn = [0; 16];
    expect_err(
        verify_intel_tcb_info(&tcb_signed(&body), &trust.view(None), &quote),
        "no TCB level matches",
    );
    Ok(())
}

#[test]
fn tdx_module_identity_is_checked_when_the_module_svn_is_set() -> Result<(), AttestError> {
    let trust = Trust::golden();
    // TEE_TCB_SVN[1] = 3 selects `TDX_03`, which the fixture holds.
    assert!(verify_intel_tcb_info(&golden_tcb_info(), &trust.view(None), &golden_quote()?).is_ok());

    let mut quote = golden_quote()?;
    quote.tee_tcb_svn[1] = 4;
    expect_err(
        verify_intel_tcb_info(&golden_tcb_info(), &trust.view(None), &quote),
        "module identity is absent",
    );

    let mut quote = golden_quote()?;
    quote.mr_signer_seam = [0x24; 48];
    expect_err(
        verify_intel_tcb_info(&golden_tcb_info(), &trust.view(None), &quote),
        "MRSIGNERSEAM",
    );

    let mut quote = golden_quote()?;
    quote.seam_attributes = [0x01, 0, 0, 0, 0, 0, 0, 0];
    expect_err(
        verify_intel_tcb_info(&golden_tcb_info(), &trust.view(None), &quote),
        "SEAMATTRIBUTES",
    );

    // Without a versioned module (`TEE_TCB_SVN[1] == 0`) the module identity is not consulted.
    // A level that needs only TEE_TCB_SVN[0] lets the quote match without a module minor.
    let mut body = tcb_body();
    if let Some(level) = body
        .get_mut("tcbLevels")
        .and_then(Value::as_array_mut)
        .and_then(|levels| levels.first_mut())
    {
        if let Some(tdx) = level
            .get_mut("tcb")
            .and_then(|tcb| tcb.get_mut("tdxtcbcomponents"))
            .and_then(Value::as_array_mut)
        {
            for (idx, item) in tdx.iter_mut().enumerate() {
                set(item, "svn", json!(if idx == 0 { 4 } else { 0 }));
            }
        }
    }
    let mut quote = golden_quote()?;
    quote.tee_tcb_svn[1] = 0;
    // Version 0 enforces base `tdxModule.mrsigner` (`0x23`).
    assert!(verify_intel_tcb_info(&tcb_signed(&body), &trust.view(None), &quote).is_ok());
    quote.mr_signer_seam = [0x24; 48];
    expect_err(
        verify_intel_tcb_info(&tcb_signed(&body), &trust.view(None), &quote),
        "MRSIGNER",
    );
    Ok(())
}

#[test]
fn tdx_module_level_isvsvn_is_enforced() -> Result<(), AttestError> {
    let trust = Trust::golden();
    let mut body = tcb_body();
    let module = body
        .get_mut("tdxModuleIdentities")
        .and_then(Value::as_array_mut)
        .and_then(|items| items.first_mut());
    if let Some(level) = module
        .and_then(|item| item.get_mut("tcbLevels"))
        .and_then(Value::as_array_mut)
        .and_then(|levels| levels.first_mut())
    {
        if let Some(tcb) = level.get_mut("tcb") {
            set(tcb, "isvsvn", json!(5));
        }
    }
    expect_err(
        verify_intel_tcb_info(&tcb_signed(&body), &trust.view(None), &golden_quote()?),
        "TDX module",
    );
    Ok(())
}

// ---- TD_QE identity -----------------------------------------------------------------------

#[test]
fn qe_identity_rejects_an_mrsigner_mismatch() {
    let trust = Trust::golden();
    let report = qe_report([0x44; 32], 3, 0x04);
    expect_err(
        verify_intel_qe_identity(&golden_qe_identity(), &trust.view(None), &report),
        "MRSIGNER",
    );
}

#[test]
fn qe_identity_rejects_a_masked_attribute_mismatch() {
    let trust = Trust::golden();
    let report = qe_report([0x33; 32], 3, 0x00);
    expect_err(
        verify_intel_qe_identity(&golden_qe_identity(), &trust.view(None), &report),
        "ATTRIBUTES",
    );
}

#[test]
fn qe_identity_rejects_a_report_below_every_level() {
    let trust = Trust::golden();
    // The fixture's first level needs ISVSVN 3 and `OutOfDate` is the second level, so ISVSVN 0
    // reaches the OutOfDate level, which the policy refuses.
    let report = qe_report([0x33; 32], 0, 0x04);
    expect_err(
        verify_intel_qe_identity(&golden_qe_identity(), &trust.view(None), &report),
        "not allowed",
    );
}

#[test]
fn qe_identity_rejects_a_wrong_isvprodid_and_a_rolled_back_number() {
    let trust = Trust::golden();
    let mut report = golden_qe_report();
    if let Some(dst) = report.get_mut(256..258) {
        dst.copy_from_slice(&3u16.to_le_bytes());
    }
    expect_err(
        verify_intel_qe_identity(&golden_qe_identity(), &trust.view(None), &report),
        "ISVPRODID",
    );
    expect_err(
        verify_intel_qe_identity(
            &golden_qe_identity(),
            &trust.view(Some(18)),
            &golden_qe_report(),
        ),
        "policy floor",
    );
}

#[test]
fn qe_identity_rejects_an_expired_document() {
    let trust = Trust::golden();
    let mut body = qe_body();
    set(&mut body, "nextUpdate", json!("2026-02-01T00:00:00Z"));
    expect_err(
        verify_intel_qe_identity(&qe_signed(&body), &trust.view(None), &golden_qe_report()),
        "window",
    );
}

#[test]
fn evaluate_accepts_both_golden_documents_and_enforces_the_floor_on_both() -> Result<(), AttestError>
{
    let trust = Trust::golden();
    let quote = golden_quote()?;
    evaluate_tdx_pcs_collateral(
        &golden_tcb_info(),
        &golden_qe_identity(),
        &trust.view(Some(17)),
        &quote,
        &golden_qe_report(),
    )?;
    expect_err(
        evaluate_tdx_pcs_collateral(
            &golden_tcb_info(),
            &golden_qe_identity(),
            &trust.view(Some(18)),
            &quote,
            &golden_qe_report(),
        ),
        "policy floor",
    );
    Ok(())
}

// ---- Intel TCB Signing chain --------------------------------------------------------------

#[test]
fn tcb_signing_certificate_verifies_under_the_pinned_root_only() -> Result<(), AttestError> {
    let signing = pem_der("intel-tcb-signing-cert.pem");
    let root = pem_der("intel-pcs-root-cert.pem");
    let revocation = RevocationPolicy::Crls(parse_pem_crls(&pcs_crl_pem()).unwrap_or_default());
    let key = crate::verify::verify_x509_chain(
        CertRole::IntelTcbSigning,
        std::slice::from_ref(&signing),
        &root,
        &revocation,
        TEST_NOW,
    )?;
    assert_eq!(key.public_point.len(), 65);
    assert!(crate::verify::verify_x509_chain(
        CertRole::IntelTcbSigning,
        std::slice::from_ref(&signing),
        &pem_der("other-root-cert.pem"),
        &revocation,
        TEST_NOW,
    )
    .is_err());
    Ok(())
}

#[test]
fn pck_certificate_is_refused_as_the_tcb_signing_role() {
    let pck = pem_der("intel-pcs-pck-cert.pem");
    let platform = pem_der("intel-pcs-platform-cert.pem");
    let revocation = RevocationPolicy::Crls(parse_pem_crls(&pcs_crl_pem()).unwrap_or_default());
    assert!(crate::verify::verify_x509_chain(
        CertRole::IntelTcbSigning,
        std::slice::from_ref(&pck),
        &platform,
        &revocation,
        TEST_NOW,
    )
    .is_err());
}

#[test]
fn tcb_signing_role_requires_a_depth_of_exactly_two() {
    let signing = pem_der("intel-tcb-signing-cert.pem");
    let platform = pem_der("intel-pcs-platform-cert.pem");
    let root = pem_der("intel-pcs-root-cert.pem");
    let revocation = RevocationPolicy::Crls(parse_pem_crls(&pcs_crl_pem()).unwrap_or_default());
    // The leaf under the platform CA, then the root, is depth three.
    assert!(crate::verify::verify_x509_chain(
        CertRole::IntelTcbSigning,
        &[signing, platform],
        &root,
        &revocation,
        TEST_NOW,
    )
    .is_err());
}

#[test]
fn revocation_of_the_tcb_signing_chain_is_enforced() {
    let signing = pem_der("intel-tcb-signing-cert.pem");
    let root = pem_der("intel-pcs-root-cert.pem");
    // Without a CRL covering the root, the TCB Signing certificate has no current revocation
    // evidence and must be refused.
    let platform_only = RevocationPolicy::Crls(
        parse_pem_crls(&fixture_bytes("intel-pcs-platform.crl.pem")).unwrap_or_default(),
    );
    assert!(crate::verify::verify_x509_chain(
        CertRole::IntelTcbSigning,
        &[signing],
        &root,
        &platform_only,
        TEST_NOW,
    )
    .is_err());
}

// ---- SGX extension DER --------------------------------------------------------------------

fn der(tag: u8, content: &[u8]) -> Vec<u8> {
    let mut out = vec![tag];
    if content.len() < 0x80 {
        out.push(u8::try_from(content.len()).unwrap_or_default());
    } else {
        let raw = content.len().to_be_bytes();
        let start = raw
            .iter()
            .position(|b| *b != 0)
            .unwrap_or(raw.len().saturating_sub(1));
        let len_bytes = raw.get(start..).unwrap_or_default();
        out.push(0x80 | u8::try_from(len_bytes.len()).unwrap_or_default());
        out.extend_from_slice(len_bytes);
    }
    out.extend_from_slice(content);
    out
}

fn oid_der(dotted: &str) -> Vec<u8> {
    let arcs: Vec<u64> = dotted.split('.').filter_map(|p| p.parse().ok()).collect();
    let mut body = Vec::new();
    if let [a, b, rest @ ..] = arcs.as_slice() {
        body.push(u8::try_from(a.saturating_mul(40).saturating_add(*b)).unwrap_or_default());
        for arc in rest {
            let mut chunks = vec![u8::try_from(arc & 0x7f).unwrap_or_default()];
            let mut value = arc >> 7;
            while value > 0 {
                chunks.push(u8::try_from((value & 0x7f) | 0x80).unwrap_or_default());
                value >>= 7;
            }
            chunks.reverse();
            body.extend(chunks);
        }
    }
    der(0x06, &body)
}

fn int_der(value: u32) -> Vec<u8> {
    let mut bytes = value.to_be_bytes().to_vec();
    while bytes.len() > 1
        && bytes.first() == Some(&0)
        && bytes.get(1).is_some_and(|b| b & 0x80 == 0)
    {
        bytes.remove(0);
    }
    if bytes.first().is_some_and(|b| b & 0x80 != 0) {
        bytes.insert(0, 0);
    }
    der(0x02, &bytes)
}

fn seq(items: &[Vec<u8>]) -> Vec<u8> {
    der(0x30, &items.concat())
}

const SGX_PREFIX: &str = "1.2.840.113741.1.13.1";

/// Builds the SGX extension with the given TCB children and the top-level values.
fn sgx_ext(tcb: &[Vec<u8>], pceid: &[u8], fmspc: &[u8], extra: Vec<Vec<u8>>) -> Vec<u8> {
    let mut top = vec![seq(&[
        oid_der(&format!("{SGX_PREFIX}.1")),
        der(0x04, &[7; 16]),
    ])];
    top.push(seq(&[oid_der(&format!("{SGX_PREFIX}.2")), seq(tcb)]));
    top.push(seq(&[
        oid_der(&format!("{SGX_PREFIX}.3")),
        der(0x04, pceid),
    ]));
    top.push(seq(&[
        oid_der(&format!("{SGX_PREFIX}.4")),
        der(0x04, fmspc),
    ]));
    top.extend(extra);
    seq(&top)
}

/// The 17 TCB children with the golden values: 16 components then PCESVN 13.
fn golden_tcb_children() -> Vec<Vec<u8>> {
    let components = [3u32, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut children: Vec<Vec<u8>> = components
        .iter()
        .enumerate()
        .map(|(i, v)| {
            seq(&[
                oid_der(&format!("{SGX_PREFIX}.2.{}", i.saturating_add(1))),
                int_der(*v),
            ])
        })
        .collect();
    children.push(seq(&[oid_der(&format!("{SGX_PREFIX}.2.17")), int_der(13)]));
    children
}

#[test]
fn sgx_extension_parses_the_unique_values() -> Result<(), AttestError> {
    let ext = sgx_ext(
        &golden_tcb_children(),
        &[0, 0],
        &[0, 0x90, 0x6e, 0xd5, 0, 0],
        Vec::new(),
    );
    let parsed = parse_pck_sgx_extension(&ext)?;
    assert_eq!(parsed.fmspc, [0, 0x90, 0x6e, 0xd5, 0, 0]);
    assert_eq!(parsed.pceid, [0, 0]);
    assert_eq!(parsed.pcesvn, 13);
    assert_eq!(parsed.sgx_tcb.first(), Some(&3));
    Ok(())
}

#[test]
fn sgx_extension_from_the_fixture_matches_the_golden_values() -> Result<(), AttestError> {
    let parsed = golden_pck()?;
    assert_eq!(parsed.fmspc, [0x00, 0x90, 0x6e, 0xd5, 0x00, 0x00]);
    assert_eq!(parsed.pceid, [0, 0]);
    assert_eq!(parsed.pcesvn, 13);
    Ok(())
}

#[test]
fn sgx_extension_rejects_duplicate_fmspc_and_pceid() {
    let dup_fmspc = sgx_ext(
        &golden_tcb_children(),
        &[0, 0],
        &[0; 6],
        vec![seq(&[
            oid_der(&format!("{SGX_PREFIX}.4")),
            der(0x04, &[0; 6]),
        ])],
    );
    expect_err(parse_pck_sgx_extension(&dup_fmspc), "duplicate FMSPC");
    let dup_pceid = sgx_ext(
        &golden_tcb_children(),
        &[0, 0],
        &[0; 6],
        vec![seq(&[
            oid_der(&format!("{SGX_PREFIX}.3")),
            der(0x04, &[0; 2]),
        ])],
    );
    expect_err(parse_pck_sgx_extension(&dup_pceid), "duplicate PCEID");
}

#[test]
fn sgx_extension_rejects_missing_duplicate_and_out_of_range_components() {
    let mut missing = golden_tcb_children();
    missing.remove(0);
    expect_err(
        parse_pck_sgx_extension(&sgx_ext(&missing, &[0, 0], &[0; 6], Vec::new())),
        "missing a TCB component",
    );
    let mut duplicate = golden_tcb_children();
    duplicate.push(seq(&[oid_der(&format!("{SGX_PREFIX}.2.1")), int_der(3)]));
    expect_err(
        parse_pck_sgx_extension(&sgx_ext(&duplicate, &[0, 0], &[0; 6], Vec::new())),
        "duplicate SGX TCB",
    );
    let mut with_cpusvn = golden_tcb_children();
    with_cpusvn.push(seq(&[
        oid_der(&format!("{SGX_PREFIX}.2.18")),
        der(0x04, &[0x42; 16]),
    ]));
    assert!(parse_pck_sgx_extension(&sgx_ext(&with_cpusvn, &[0, 0], &[0; 6], Vec::new())).is_ok());

    let mut dup_cpusvn = with_cpusvn;
    dup_cpusvn.push(seq(&[
        oid_der(&format!("{SGX_PREFIX}.2.18")),
        der(0x04, &[0x42; 16]),
    ]));
    expect_err(
        parse_pck_sgx_extension(&sgx_ext(&dup_cpusvn, &[0, 0], &[0; 6], Vec::new())),
        "duplicate CPUSVN",
    );

    let mut out_of_range = golden_tcb_children();
    out_of_range.push(seq(&[oid_der(&format!("{SGX_PREFIX}.2.19")), int_der(1)]));
    expect_err(
        parse_pck_sgx_extension(&sgx_ext(&out_of_range, &[0, 0], &[0; 6], Vec::new())),
        "out of range",
    );
}

#[test]
fn sgx_extension_rejects_non_canonical_and_negative_integers() {
    let mut padded = golden_tcb_children();
    let padded_first = seq(&[
        oid_der(&format!("{SGX_PREFIX}.2.1")),
        der(0x02, &[0x00, 0x03]),
    ]);
    if let Some(first) = padded.first_mut() {
        *first = padded_first;
    }
    expect_err(
        parse_pck_sgx_extension(&sgx_ext(&padded, &[0, 0], &[0; 6], Vec::new())),
        "INTEGER is malformed",
    );
    let mut negative = golden_tcb_children();
    let negative_first = seq(&[oid_der(&format!("{SGX_PREFIX}.2.1")), der(0x02, &[0x80])]);
    if let Some(first) = negative.first_mut() {
        *first = negative_first;
    }
    expect_err(
        parse_pck_sgx_extension(&sgx_ext(&negative, &[0, 0], &[0; 6], Vec::new())),
        "INTEGER is malformed",
    );
}

#[test]
fn sgx_extension_rejects_wrong_lengths_and_deep_nesting() {
    expect_err(
        parse_pck_sgx_extension(&sgx_ext(
            &golden_tcb_children(),
            &[0, 0, 0],
            &[0; 6],
            Vec::new(),
        )),
        "octet string has the wrong length",
    );
    expect_err(
        parse_pck_sgx_extension(&sgx_ext(
            &golden_tcb_children(),
            &[0, 0],
            &[0; 5],
            Vec::new(),
        )),
        "octet string has the wrong length",
    );
    let mut deep = int_der(1);
    for _ in 0..=MAX_ASN1_DEPTH {
        deep = seq(&[deep]);
    }
    expect_err(parse_pck_sgx_extension(&deep), "nesting depth");
}

#[test]
fn sgx_extension_rejects_a_truncated_oid_and_trailing_bytes() {
    let mut trailing = sgx_ext(&golden_tcb_children(), &[0, 0], &[0; 6], Vec::new());
    trailing.push(0x00);
    expect_err(parse_pck_sgx_extension(&trailing), "malformed");
    expect_err(
        parse_pck_sgx_extension(&der(0x30, &[0x06, 0x01, 0x80, 0x05, 0x00])),
        "OID",
    );
}

// ---- RFC 3339 -----------------------------------------------------------------------------

#[test]
fn rfc3339_accepts_only_the_utc_form_with_checked_fields() -> Result<(), AttestError> {
    assert_eq!(parse_rfc3339_utc("1970-01-01T00:00:00Z")?, 0);
    assert_eq!(parse_rfc3339_utc("2000-02-29T12:00:00Z")?, 951_825_600);
    assert_eq!(parse_rfc3339_utc("2026-01-15T00:00:00Z")?, 1_768_435_200);
    assert_eq!(parse_rfc3339_utc("2024-02-29T00:00:00Z")?, 1_709_164_800);
    for bad in [
        "2023-02-29T00:00:00Z",
        "2100-02-29T00:00:00Z",
        "2026-04-31T00:00:00Z",
        "2026-13-01T00:00:00Z",
        "2026-00-01T00:00:00Z",
        "2026-01-15T24:00:00Z",
        "2026-01-15T23:60:00Z",
        "2026-01-15T23:59:60Z",
        "2026-01-15 00:00:00Z",
        "2026-01-15t00:00:00Z",
        "2026-01-15T00:00:00z",
        "2026-01-15T00:00:00+00:00",
        "2026-01-15T00:00:00.000Z",
        "2026-1-15T00:00:00Z",
        "",
    ] {
        assert!(parse_rfc3339_utc(bad).is_err(), "accepted `{bad}`");
    }
    Ok(())
}

// ---- Public decoder surface ---------------------------------------------------------------

#[test]
fn tcb_status_round_trips_only_intel_strings() {
    for text in [
        "UpToDate",
        "SWHardeningNeeded",
        "ConfigurationNeeded",
        "ConfigurationAndSWHardeningNeeded",
        "OutOfDate",
        "OutOfDateConfigurationNeeded",
        "Revoked",
    ] {
        assert_eq!(TcbStatus::parse(text).map(TcbStatus::as_str), Some(text));
    }
    assert!(TcbStatus::parse("uptodate").is_none());
    assert!(TcbStatus::parse("").is_none());
}

#[test]
fn pcs_signing_key_fixture_loads() {
    assert!(pcs_pck_key().is_some());
}
