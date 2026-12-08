// SPDX-License-Identifier: Apache-2.0

//! Test-only fixture loaders and quote/evidence builders for the offline PKI tests.
//!
//! Builders sign with the committed test-only private keys in `tests/fixtures/`. They are compiled
//! only for `cfg(test)` and never reach a production build.

use crate::provider::VerifiedTee;
use crate::spdm::build_m_sign;
use crate::verify::{parse_pem_certificates, TeePolicy};
use crate::{AttestError, AttestationProvider};
use aws_lc_rs::digest::{digest, SHA256};
use aws_lc_rs::rand::SystemRandom;
use aws_lc_rs::signature::{EcdsaKeyPair, KeyPair as _, ECDSA_P256_SHA256_FIXED_SIGNING};
use ballast_core::schema::{GpuArchitecture, GpuAttestationEvidenceV1};
use ballast_core::{AssuranceTier, HardwareTeeState};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use std::path::PathBuf;
use x509_parser::certificate::X509Certificate;
use x509_parser::prelude::FromDer;

/// Deterministic verification clock used by offline PKI tests (2026-05-28 UTC).
pub const TEST_NOW: u64 = 1_780_000_000;

/// Golden SEV-SNP launch measurement (48 bytes) shared with `tee-policy-golden.json`.
pub fn golden_snp_measurement() -> [u8; 48] {
    let mut out = [0u8; 48];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = pattern_byte(i, 0x11, 7);
    }
    out
}

/// Golden SEV-SNP chip identifier shared with the VCEK `hwID` extension.
pub fn golden_chip_id() -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = pattern_byte(i, 1, 0x40);
    }
    out
}

/// Golden reported TCB matching the VCEK TCB OIDs.
pub const GOLDEN_TCB: [u8; 8] = [4, 1, 0, 0, 0, 0, 8, 0x49];

/// Golden TDX `MRTD` (48 bytes) shared with `tee-policy-golden.json`.
pub const GOLDEN_MR_TD: [u8; 48] = [0x21; 48];
/// Golden TDX `MRSEAM` (48 bytes) shared with `tee-policy-golden.json`.
pub const GOLDEN_MR_SEAM: [u8; 48] = [0x22; 48];
/// Golden `TD_QE` `MRSIGNER` (32 bytes) shared with `tee-policy-golden.json`.
pub const GOLDEN_QE_MRSIGNER: [u8; 32] = [0x33; 32];
/// Golden `MRSIGNERSEAM` (48 bytes), matching the `TDX_03` module identity in the PCS fixture.
pub const GOLDEN_MR_SIGNER_SEAM: [u8; 48] = [0x23; 48];
/// Golden `TEE_TCB_SVN`: module minor 4, module major 3 (selects `TDX_03`), zero elsewhere.
pub const GOLDEN_TEE_TCB_SVN: [u8; 16] = [4, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

fn pattern_byte(index: usize, multiplier: usize, offset: usize) -> u8 {
    let value = index
        .checked_mul(multiplier)
        .and_then(|v| v.checked_add(offset))
        .unwrap_or_default();
    u8::try_from(value % 256).unwrap_or_default()
}

/// Golden 64-byte report data used by the SEV-SNP golden report.
pub fn golden_snp_report_data() -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = pattern_byte(i, 1, 0x30);
    }
    out
}

/// Golden 64-byte report data used by the TDX golden quote.
pub fn golden_tdx_report_data() -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = pattern_byte(i, 1, 0x70);
    }
    out
}

/// Reads a fixture file, returning an empty buffer when it is missing (tests then fail closed).
pub fn fixture_bytes(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name);
    std::fs::read(path).unwrap_or_default()
}

/// Returns the single DER certificate held by a PEM fixture.
pub fn pem_der(name: &str) -> Vec<u8> {
    parse_pem_certificates(&fixture_bytes(name))
        .ok()
        .and_then(|mut certs| certs.pop())
        .unwrap_or_default()
}

/// Returns every DER certificate in the named PEM fixtures, in argument order.
pub fn pem_chain(names: &[&str]) -> Vec<Vec<u8>> {
    names.iter().map(|name| pem_der(name)).collect()
}

/// Concatenates the named CRL fixtures into one PEM input.
pub fn crl_pem(names: &[&str]) -> Vec<u8> {
    names.iter().flat_map(|name| fixture_bytes(name)).collect()
}

/// Returns the uncompressed EC public point of a DER certificate.
pub fn leaf_point(der: &[u8]) -> Vec<u8> {
    X509Certificate::from_der(der)
        .ok()
        .map(|(_, cert)| {
            cert.tbs_certificate
                .subject_pki
                .subject_public_key
                .data
                .to_vec()
        })
        .unwrap_or_default()
}

/// Returns the golden [`TeePolicy`] loaded from `tee-policy-golden.json`.
pub fn golden_policy() -> TeePolicy {
    serde_json::from_slice(&fixture_bytes("tee-policy-golden.json")).unwrap_or(TeePolicy {
        max_bundle_age_secs: 300,
        snp: None,
        tdx: None,
        gpu: None,
    })
}

/// Loads a PKCS#8 test-only private key fixture for the given ECDSA signing algorithm.
pub fn signing_key(
    name: &str,
    alg: &'static aws_lc_rs::signature::EcdsaSigningAlgorithm,
) -> Option<EcdsaKeyPair> {
    EcdsaKeyPair::from_pkcs8(alg, &fixture_bytes(name)).ok()
}

/// Signs `msg` with a fixed-format ECDSA key and returns the raw `r || s` bytes.
pub fn sign_fixed(key: &EcdsaKeyPair, msg: &[u8]) -> Vec<u8> {
    key.sign(&SystemRandom::new(), msg)
        .map(|sig| sig.as_ref().to_vec())
        .unwrap_or_default()
}

fn put(buf: &mut [u8], start: usize, data: &[u8]) {
    if let Some(end) = start.checked_add(data.len()) {
        if let Some(dst) = buf.get_mut(start..end) {
            dst.copy_from_slice(data);
        }
    }
}

/// Field values for a synthetic SEV-SNP attestation report.
#[derive(Debug, Clone)]
pub struct SnpSpec {
    /// Report version field.
    pub version: u32,
    /// Guest policy bits.
    pub policy_bits: u64,
    /// Signer-info flags (`MASK_CHIP_KEY` and `SIGNING_KEY` bits).
    pub flags: u32,
    /// Transcript-bound report data.
    pub report_data: [u8; 64],
    /// Launch measurement.
    pub measurement: [u8; 48],
    /// Chip identifier.
    pub chip_id: [u8; 64],
    /// Reported TCB bytes.
    pub tcb: [u8; 8],
}

impl SnpSpec {
    /// Returns the golden, policy-compliant SEV-SNP specification.
    pub fn golden(report_data: [u8; 64]) -> Self {
        Self {
            version: 3,
            policy_bits: 0x0003_0000,
            flags: 0,
            report_data,
            measurement: golden_snp_measurement(),
            chip_id: golden_chip_id(),
            tcb: GOLDEN_TCB,
        }
    }
}

/// Builds a 1184-byte SEV-SNP report signed by the VCEK test key.
pub fn snp_report(spec: &SnpSpec, vcek: &EcdsaKeyPair) -> Vec<u8> {
    let mut buf = vec![0u8; 1184];
    put(&mut buf, 0x00, &spec.version.to_le_bytes());
    put(&mut buf, 0x08, &spec.policy_bits.to_le_bytes());
    put(&mut buf, 0x34, &1u32.to_le_bytes());
    put(&mut buf, 0x48, &spec.flags.to_le_bytes());
    put(&mut buf, 0x50, &spec.report_data);
    put(&mut buf, 0x90, &spec.measurement);
    put(&mut buf, 0x180, &spec.tcb);
    put(&mut buf, 0x188, &[0x19, 0x11, 0x01]);
    put(&mut buf, 0x1A0, &spec.chip_id);
    let signed = buf.get(..0x2A0).unwrap_or_default().to_vec();
    let sig = sign_fixed(vcek, &signed);
    let r_le: Vec<u8> = sig
        .get(..48)
        .unwrap_or_default()
        .iter()
        .rev()
        .copied()
        .collect();
    let s_le: Vec<u8> = sig
        .get(48..96)
        .unwrap_or_default()
        .iter()
        .rev()
        .copied()
        .collect();
    put(&mut buf, 0x2A0, &r_le);
    put(&mut buf, 0x2E8, &s_le);
    buf
}

/// Field values for a synthetic Intel TDX v4 quote.
#[derive(Debug, Clone)]
pub struct TdxSpec {
    /// Transcript-bound report data.
    pub report_data: [u8; 64],
    /// `MRTD`.
    pub mr_td: [u8; 48],
    /// `MRSEAM`.
    pub mr_seam: [u8; 48],
    /// TD attributes (first byte carries `DEBUG`).
    pub td_attributes: [u8; 8],
    /// `TEE_TCB_SVN` (`quote[48..64]`).
    pub tee_tcb_svn: [u8; 16],
    /// `MRSIGNERSEAM` (`quote[112..160]`).
    pub mr_signer_seam: [u8; 48],
    /// `SEAMATTRIBUTES` (`quote[160..168]`).
    pub seam_attributes: [u8; 8],
    /// `TD_QE` `ISVPRODID`.
    pub qe_prod_id: u16,
    /// `TD_QE` `MRSIGNER`.
    pub qe_mrsigner: [u8; 32],
    /// `TD_QE` `ISVSVN`.
    pub qe_svn: u16,
    /// `TD_QE` attributes first byte (`DEBUG` is `0x02`).
    pub qe_attributes0: u8,
}

impl TdxSpec {
    /// Returns the golden, policy-compliant TDX specification.
    pub fn golden(report_data: [u8; 64]) -> Self {
        Self {
            report_data,
            mr_td: GOLDEN_MR_TD,
            mr_seam: GOLDEN_MR_SEAM,
            td_attributes: [0; 8],
            tee_tcb_svn: GOLDEN_TEE_TCB_SVN,
            mr_signer_seam: GOLDEN_MR_SIGNER_SEAM,
            seam_attributes: [0; 8],
            qe_prod_id: 2,
            qe_mrsigner: GOLDEN_QE_MRSIGNER,
            qe_svn: 3,
            qe_attributes0: 0x04,
        }
    }
}

/// Builds an Intel TDX v4 quote with a fresh attestation key and the PCK-signed QE report.
pub fn tdx_quote(spec: &TdxSpec, pck: &EcdsaKeyPair, pck_chain_pem: &[u8]) -> Vec<u8> {
    let Ok(att) = EcdsaKeyPair::generate(&ECDSA_P256_SHA256_FIXED_SIGNING) else {
        return Vec::new();
    };
    let att_point = att.public_key().as_ref().to_vec();
    let att_xy = att_point.get(1..65).unwrap_or_default().to_vec();

    let mut head = vec![0u8; 632];
    put(&mut head, 0, &4u16.to_le_bytes());
    put(&mut head, 2, &2u16.to_le_bytes());
    put(&mut head, 4, &0x81u32.to_le_bytes());
    put(
        &mut head,
        12,
        &[
            0x93, 0x9a, 0x72, 0x33, 0xf7, 0x9c, 0x4c, 0xa9, 0x94, 0x0a, 0x0d, 0xb3, 0x95, 0x7f,
            0x06, 0x07,
        ],
    );
    put(&mut head, 48, &spec.tee_tcb_svn);
    put(&mut head, 64, &spec.mr_seam);
    put(&mut head, 112, &spec.mr_signer_seam);
    put(&mut head, 160, &spec.seam_attributes);
    put(&mut head, 168, &spec.td_attributes);
    put(&mut head, 184, &spec.mr_td);
    put(&mut head, 568, &spec.report_data);
    let att_sig = sign_fixed(&att, &head);

    let auth = [0x60u8, 0x61, 0x62, 0x63];
    let mut binding = att_xy.clone();
    binding.extend_from_slice(&auth);
    let mut qe = vec![0u8; 384];
    put(&mut qe, 48, &[spec.qe_attributes0]);
    put(&mut qe, 128, &spec.qe_mrsigner);
    put(&mut qe, 256, &spec.qe_prod_id.to_le_bytes());
    put(&mut qe, 258, &spec.qe_svn.to_le_bytes());
    put(&mut qe, 320, digest(&SHA256, &binding).as_ref());
    let qe_sig = sign_fixed(pck, &qe);

    let mut qe_cert = qe.clone();
    qe_cert.extend_from_slice(&qe_sig);
    qe_cert.extend_from_slice(&u16::try_from(auth.len()).unwrap_or_default().to_le_bytes());
    qe_cert.extend_from_slice(&auth);
    qe_cert.extend_from_slice(&5u16.to_le_bytes());
    qe_cert.extend_from_slice(
        &u32::try_from(pck_chain_pem.len())
            .unwrap_or_default()
            .to_le_bytes(),
    );
    qe_cert.extend_from_slice(pck_chain_pem);

    let mut sig_data = att_sig;
    sig_data.extend_from_slice(&att_xy);
    sig_data.extend_from_slice(&6u16.to_le_bytes());
    sig_data.extend_from_slice(
        &u32::try_from(qe_cert.len())
            .unwrap_or_default()
            .to_le_bytes(),
    );
    sig_data.extend_from_slice(&qe_cert);

    let mut quote = head;
    quote.extend_from_slice(
        &u32::try_from(sig_data.len())
            .unwrap_or_default()
            .to_le_bytes(),
    );
    quote.extend_from_slice(&sig_data);
    quote
}

/// Returns the golden 55-byte DMTF measurement record.
pub fn default_record() -> Vec<u8> {
    [
        vec![0x01u8, 0x01],
        51u16.to_le_bytes().to_vec(),
        vec![0x00],
        48u16.to_le_bytes().to_vec(),
        (0xA0u8..0xD0).collect(),
    ]
    .concat()
}

/// Returns the lowercase hex SHA-256 digest of the golden measurement record.
pub fn golden_gpu_record_sha256() -> String {
    hex::encode(digest(&SHA256, &default_record()).as_ref())
}

/// Returns the golden NVIDIA opaque data for the architecture and `CC_MODE` state.
pub fn default_opaque(arch: GpuArchitecture, cc_on: bool) -> Vec<u8> {
    let arch_value = match arch {
        GpuArchitecture::HopperH100 => 0x01u8,
        GpuArchitecture::BlackwellB200 => 0x02u8,
    };
    let driver = b"535.86.10".to_vec();
    let vbios = b"96.00.5E.00.01".to_vec();
    [
        vec![0x01u8, 1, 0, u8::from(cc_on)],
        vec![0x02u8, 1, 0, arch_value],
        element(0x03, &driver),
        element(0x04, &vbios),
    ]
    .concat()
}

/// Encodes one opaque data element as `id || u16_le(len) || value`.
pub fn element(id: u8, value: &[u8]) -> Vec<u8> {
    let mut out = vec![id];
    out.extend_from_slice(&u16::try_from(value.len()).unwrap_or_default().to_le_bytes());
    out.extend_from_slice(value);
    out
}

/// Returns the 37-byte signed `GET_MEASUREMENTS` request bound to `nonce`.
///
/// Layout: version, code, `Param1` (signature requested), `Param2` (all measurements), nonce,
/// and a zero `SlotIDParam`.
pub fn spdm_request(nonce: &[u8; 32]) -> Vec<u8> {
    [vec![0x12u8, 0xE0, 0x01, 0xFF], nonce.to_vec(), vec![0x00]].concat()
}

/// Returns a `MEASUREMENTS` response body wrapping `record` and `opaque` (without signature).
pub fn spdm_body(record: &[u8], opaque: &[u8]) -> Vec<u8> {
    let mut body = vec![0x12u8, 0x60, 0x00, 0x00, 0x01];
    body.extend_from_slice(
        &u32::try_from(record.len())
            .unwrap_or_default()
            .to_le_bytes()[..3],
    );
    body.extend_from_slice(record);
    body.extend((0..32u8).map(|i| 0x40u8.wrapping_add(i)));
    body.extend_from_slice(
        &u16::try_from(opaque.len())
            .unwrap_or_default()
            .to_le_bytes(),
    );
    body.extend_from_slice(opaque);
    body
}

/// Signs `request || body` with the GPU leaf key and returns the complete evidence bundle.
pub fn gpu_evidence_from_parts(
    request: &[u8],
    body: &[u8],
    leaf: &EcdsaKeyPair,
    arch: GpuArchitecture,
    chain_pem: &str,
) -> GpuAttestationEvidenceV1 {
    let m_sign = build_m_sign(request, body);
    let mut response = body.to_vec();
    response.extend_from_slice(&sign_fixed(leaf, &m_sign));
    GpuAttestationEvidenceV1 {
        schema_version: ballast_core::schema::GPU_ATTESTATION_SCHEMA_VERSION.to_string(),
        device_count: 1,
        gpu_architecture: arch,
        spdm_request_base64: STANDARD.encode(request),
        spdm_response_base64: STANDARD.encode(&response),
        cert_chain_pem: chain_pem.to_string(),
    }
}

/// Builds a signed, policy-compliant GPU evidence bundle bound to `nonce`.
pub fn gpu_evidence(
    nonce: &[u8; 32],
    arch: GpuArchitecture,
    leaf: &EcdsaKeyPair,
    cc_on: bool,
    chain_pem: &str,
) -> GpuAttestationEvidenceV1 {
    gpu_evidence_from_parts(
        &spdm_request(nonce),
        &spdm_body(&default_record(), &default_opaque(arch, cc_on)),
        leaf,
        arch,
        chain_pem,
    )
}

/// Returns the GPU leaf certificate PEM followed by the intermediate PEM.
pub fn gpu_chain_pem() -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&fixture_bytes("nvidia-leaf-cert.pem")),
        String::from_utf8_lossy(&fixture_bytes("nvidia-intermediate-cert.pem"))
    )
}

/// Mock `confidential-cpu` provider that signs SEV-SNP reports with the VCEK test key.
pub struct MockSnpCpuProvider {
    /// VCEK test key that signs each generated report.
    pub vcek: EcdsaKeyPair,
    /// Optional fixed report data used instead of the requested data (splicing tests).
    pub override_report_data: Option<[u8; 64]>,
}

impl AttestationProvider for MockSnpCpuProvider {
    fn tier(&self) -> AssuranceTier {
        AssuranceTier::ConfidentialCpu
    }

    fn hardware_tee_label(&self) -> &'static str {
        "sev-snp"
    }

    fn collect_evidence(&self, report_data: &[u8; 64]) -> Result<VerifiedTee, AttestError> {
        let bound = self.override_report_data.unwrap_or(*report_data);
        let quote = snp_report(&SnpSpec::golden(bound), &self.vcek);
        Ok(VerifiedTee::new(
            AssuranceTier::ConfidentialCpu,
            "sev-snp",
            HardwareTeeState::CpuOnly,
            Some(STANDARD.encode(quote)),
        ))
    }
}

/// Mock `confidential-cpu` provider that signs TDX quotes with the PCK test key.
pub struct MockTdxCpuProvider {
    /// PCK leaf test key that signs the QE report.
    pub pck: EcdsaKeyPair,
    /// Optional fixed report data used instead of the requested data (splicing tests).
    pub override_report_data: Option<[u8; 64]>,
}

impl AttestationProvider for MockTdxCpuProvider {
    fn tier(&self) -> AssuranceTier {
        AssuranceTier::ConfidentialCpu
    }

    fn hardware_tee_label(&self) -> &'static str {
        "tdx"
    }

    fn collect_evidence(&self, report_data: &[u8; 64]) -> Result<VerifiedTee, AttestError> {
        let bound = self.override_report_data.unwrap_or(*report_data);
        let chain = fixture_bytes("intel-pck-cert.pem");
        let chain = [
            chain,
            fixture_bytes("intel-platform-cert.pem"),
            fixture_bytes("intel-root-cert.pem"),
        ]
        .concat();
        let quote = tdx_quote(&TdxSpec::golden(bound), &self.pck, &chain);
        Ok(VerifiedTee::new(
            AssuranceTier::ConfidentialCpu,
            "tdx",
            HardwareTeeState::CpuOnly,
            Some(STANDARD.encode(quote)),
        ))
    }
}

/// Loads the `PCS` trust domain PCK leaf key (PKCS#8 DER) for TDX quotes.
pub fn pcs_pck_key() -> Option<EcdsaKeyPair> {
    signing_key("intel-pcs-pck-key.der", &ECDSA_P256_SHA256_FIXED_SIGNING)
}

/// Returns the `PCS` trust domain PCK chain, leaf first, ending at the `PCS` root.
pub fn pcs_chain_pem() -> Vec<u8> {
    [
        fixture_bytes("intel-pcs-pck-cert.pem"),
        fixture_bytes("intel-pcs-platform-cert.pem"),
        fixture_bytes("intel-pcs-root-cert.pem"),
    ]
    .concat()
}

/// Returns the empty CRLs that cover the `PCS` chain issuers (root and platform).
pub fn pcs_crl_pem() -> Vec<u8> {
    crl_pem(&["intel-pcs-root.crl.pem", "intel-pcs-platform.crl.pem"])
}

/// Loads the Intel TCB Signing test key (PKCS#8 DER) that signs the collateral fixtures.
pub fn tcb_signing_key() -> Option<EcdsaKeyPair> {
    signing_key(
        "intel-tcb-signing-key.der",
        &ECDSA_P256_SHA256_FIXED_SIGNING,
    )
}

/// Parses a golden collateral fixture and returns its signed member value.
pub fn golden_collateral_body(fixture: &str, member: &str) -> serde_json::Value {
    serde_json::from_slice::<serde_json::Value>(&fixture_bytes(fixture))
        .ok()
        .and_then(|doc| doc.get(member).cloned())
        .unwrap_or_default()
}

/// Signs `body` with the TCB Signing key and wraps it as `{"member": body, "signature": hex}`.
pub fn signed_collateral(member: &str, body: &serde_json::Value) -> Vec<u8> {
    let Some(key) = tcb_signing_key() else {
        return Vec::new();
    };
    let body_bytes = serde_json::to_vec(body).unwrap_or_default();
    let signature = hex::encode(sign_fixed(&key, &body_bytes));
    let mut out = format!("{{\"{member}\":").into_bytes();
    out.extend_from_slice(&body_bytes);
    out.extend_from_slice(format!(",\"signature\":\"{signature}\"}}").as_bytes());
    out
}

/// Mock `confidential-cpu` TDX provider whose PCK chain is the `PCS` trust domain.
pub struct MockPcsTdxCpuProvider {
    /// `PCS` PCK leaf key that signs the QE report.
    pub pck: EcdsaKeyPair,
    /// Optional fixed report data used instead of the requested data.
    pub override_report_data: Option<[u8; 64]>,
    /// Quote `TEE_TCB_SVN` override; the golden value is used when `None`.
    pub tee_tcb_svn: Option<[u8; 16]>,
}

impl AttestationProvider for MockPcsTdxCpuProvider {
    fn tier(&self) -> AssuranceTier {
        AssuranceTier::ConfidentialCpu
    }

    fn hardware_tee_label(&self) -> &'static str {
        "tdx"
    }

    fn collect_evidence(&self, report_data: &[u8; 64]) -> Result<VerifiedTee, AttestError> {
        let bound = self.override_report_data.unwrap_or(*report_data);
        let mut spec = TdxSpec::golden(bound);
        if let Some(svn) = self.tee_tcb_svn {
            spec.tee_tcb_svn = svn;
        }
        let quote = tdx_quote(&spec, &self.pck, &pcs_chain_pem());
        Ok(VerifiedTee::new(
            AssuranceTier::ConfidentialCpu,
            "tdx",
            HardwareTeeState::CpuOnly,
            Some(STANDARD.encode(quote)),
        ))
    }
}
