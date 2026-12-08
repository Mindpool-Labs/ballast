// SPDX-License-Identifier: Apache-2.0

//! DMTF SPDM 1.2 `GET_MEASUREMENTS` / `MEASUREMENTS` handling for NVIDIA GPU Confidential Computing.
//!
//! The verifier builds the 148-byte `M_sign` input, checks the ECDSA P-384 SHA-384 signature over
//! it with the GPU leaf key, and extracts the measurement claims with strict, exact-length parsing.

use crate::AttestError;
use aws_lc_rs::digest::{Context, SHA256, SHA384};
use aws_lc_rs::signature::{UnparsedPublicKey, ECDSA_P384_SHA384_FIXED};
use ballast_core::schema::GpuArchitecture;

/// SPDM protocol version byte for SPDM 1.2 messages.
pub const SPDM_VERSION_1_2: u8 = 0x12;
/// `RequestResponseCode` of `GET_MEASUREMENTS`.
pub const GET_MEASUREMENTS_CODE: u8 = 0xE0;
/// `RequestResponseCode` of `MEASUREMENTS`.
pub const MEASUREMENTS_CODE: u8 = 0x60;
/// Byte range of the requester nonce inside a `GET_MEASUREMENTS` request.
pub const REQUEST_NONCE_RANGE: std::ops::Range<usize> = 4..36;
/// Length of the requester nonce in bytes.
pub const NONCE_LEN: usize = 32;
/// Exact length of a signed `GET_MEASUREMENTS` request: header, nonce, and `SlotIDParam`.
pub const REQUEST_LEN: usize = 37;
/// `Param1` bit 0 requests a signature (`SignatureRequested`).
const PARAM1_SIGNATURE_REQUESTED: u8 = 0x01;
/// `Param2` value that selects every measurement block (`MeasurementIndex` 0xFF).
const PARAM2_ALL_MEASUREMENTS: u8 = 0xFF;
/// Length of an ECDSA P-384 fixed-format signature (`r || s`).
pub const SIGNATURE_LEN: usize = 96;
/// Length of the DMTF `M_sign` signing input.
pub const M_SIGN_LEN: usize = 148;

/// Measurement block specification identifier for DMTF measurements.
const DMTF_MEASUREMENT_SPEC: u8 = 0x01;
/// Opaque data element identifiers used by Ballast's NVIDIA GPU evidence profile.
const OPAQUE_CC_MODE: u8 = 0x01;
const OPAQUE_GPU_ARCH: u8 = 0x02;
const OPAQUE_DRIVER_VERSION: u8 = 0x03;
const OPAQUE_VBIOS_VERSION: u8 = 0x04;
/// Value of the `CC_MODE` element when confidential computing is enabled.
const CC_MODE_ON: u8 = 0x01;
const CC_MODE_OFF: u8 = 0x00;
/// Value of the `GPU_ARCH` element for Hopper H100.
const GPU_ARCH_HOPPER: u8 = 0x01;
/// Value of the `GPU_ARCH` element for Blackwell B200.
const GPU_ARCH_BLACKWELL: u8 = 0x02;
const MAX_VERSION_STRING_LEN: usize = 32;

const SIGNING_CONTEXT: &[u8] = b"dmtf-spdm-v1.2.*";
const RESPONDER_SIGNING_PAD: usize = 6;
const RESPONDER_SIGNING_LABEL: &[u8] = b"responder-measurements signing";

/// Measurement claims extracted from an authenticated SPDM `MEASUREMENTS` response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuMeasurementClaims {
    /// GPU architecture reported inside the signed opaque data.
    pub gpu_architecture: GpuArchitecture,
    /// `true` only when the signed `CC_MODE` element is `On`.
    pub cc_mode_on: bool,
    /// Driver version reported inside the signed opaque data.
    pub driver_version: String,
    /// VBIOS version reported inside the signed opaque data.
    pub vbios_version: String,
    /// SHA-256 digest of the exact signed measurement record bytes.
    pub measurements_sha256: [u8; 32],
}

/// Builds the DMTF SPDM 1.2 `M_sign` signing input for a `MEASUREMENTS` response.
///
/// The input is 64 bytes of signing context, 6 zero pad bytes, the 30-byte responder label, and
/// `SHA-384(request || response_body)`. The label carries no trailing NUL.
#[must_use]
pub fn build_m_sign(request: &[u8], response_body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(M_SIGN_LEN);
    for _ in 0..4 {
        out.extend_from_slice(SIGNING_CONTEXT);
    }
    out.extend(std::iter::repeat_n(0u8, RESPONDER_SIGNING_PAD));
    out.extend_from_slice(RESPONDER_SIGNING_LABEL);
    let mut ctx = Context::new(&SHA384);
    ctx.update(request);
    ctx.update(response_body);
    out.extend_from_slice(ctx.finish().as_ref());
    out
}

/// Verifies the ECDSA P-384 SHA-384 signature over `M_sign` for a `MEASUREMENTS` response.
///
/// `leaf_point` is the uncompressed SEC1 public point of the GPU leaf certificate key.
///
/// # Errors
/// Returns [`AttestError::InvalidQuote`] when the response is shorter than the signature or the
/// signature does not verify.
pub fn verify_measurements_signature(
    leaf_point: &[u8],
    request: &[u8],
    response: &[u8],
) -> Result<(), AttestError> {
    let body_len = response
        .len()
        .checked_sub(SIGNATURE_LEN)
        .ok_or_else(|| spdm_error("MEASUREMENTS response shorter than the signature"))?;
    let (body, signature) = response
        .split_at_checked(body_len)
        .ok_or_else(|| spdm_error("MEASUREMENTS response split out of bounds"))?;
    let m_sign = build_m_sign(request, body);
    UnparsedPublicKey::new(&ECDSA_P384_SHA384_FIXED, leaf_point)
        .verify(&m_sign, signature)
        .map_err(|_| spdm_error("M_sign ECDSA P-384 signature did not verify"))
}

/// Parses an authenticated `MEASUREMENTS` response body and extracts the GPU claims.
///
/// The request must carry `expected_nonce` at [`REQUEST_NONCE_RANGE`]. Every byte of the response
/// body must be consumed exactly.
///
/// # Errors
/// Returns [`AttestError::InvalidQuote`] on any header, length, element, or nonce mismatch.
pub fn parse_measurements_claims(
    request: &[u8],
    response_body: &[u8],
    expected_nonce: &[u8; NONCE_LEN],
) -> Result<GpuMeasurementClaims, AttestError> {
    check_request(request, expected_nonce)?;

    let mut reader = Reader::new(response_body);
    let version = reader.u8()?;
    let code = reader.u8()?;
    if version != SPDM_VERSION_1_2 || code != MEASUREMENTS_CODE {
        return Err(spdm_error(
            "MEASUREMENTS header is not SPDM 1.2 MEASUREMENTS",
        ));
    }
    let _param1 = reader.u8()?;
    let _param2 = reader.u8()?;
    let num_blocks = reader.u8()?;
    let record_len = reader.u24_le()?;
    let record = reader.take(record_len)?;
    let _responder_nonce = reader.take(NONCE_LEN)?;
    let opaque_len = usize::from(reader.u16_le()?);
    let opaque = reader.take(opaque_len)?;
    reader.finish()?;

    parse_record(record, num_blocks)?;
    let opaque = parse_opaque_data(opaque)?;

    Ok(GpuMeasurementClaims {
        gpu_architecture: opaque.gpu_architecture,
        cc_mode_on: opaque.cc_mode_on,
        driver_version: opaque.driver_version,
        vbios_version: opaque.vbios_version,
        measurements_sha256: digest_sha256(record),
    })
}

/// Checks the exact `GET_MEASUREMENTS` layout: version, code, signature request, all-measurements
/// operation, the nonce, and a zero `SlotIDParam`, with no bytes after them.
fn check_request(request: &[u8], expected_nonce: &[u8; NONCE_LEN]) -> Result<(), AttestError> {
    if request.len() != REQUEST_LEN {
        return Err(spdm_error(
            "GET_MEASUREMENTS request must be exactly 37 bytes",
        ));
    }
    if request.first() != Some(&SPDM_VERSION_1_2) || request.get(1) != Some(&GET_MEASUREMENTS_CODE)
    {
        return Err(spdm_error("request is not an SPDM 1.2 GET_MEASUREMENTS"));
    }
    let param1_ok = request
        .get(2)
        .is_some_and(|p| p & PARAM1_SIGNATURE_REQUESTED != 0);
    if !param1_ok {
        return Err(spdm_error("GET_MEASUREMENTS must request a signature"));
    }
    if request.get(3) != Some(&PARAM2_ALL_MEASUREMENTS) {
        return Err(spdm_error("GET_MEASUREMENTS must select all measurements"));
    }
    let nonce = request
        .get(REQUEST_NONCE_RANGE)
        .ok_or_else(|| spdm_error("GET_MEASUREMENTS request shorter than the nonce"))?;
    if nonce != expected_nonce.as_slice() {
        return Err(spdm_error(
            "GET_MEASUREMENTS nonce does not match the challenge",
        ));
    }
    if request.get(36) != Some(&0x00) {
        return Err(spdm_error("GET_MEASUREMENTS SlotIDParam must be 0"));
    }
    Ok(())
}

/// Checks that every measurement block has a unique, non-zero index and that their count
/// matches `NumberOfBlocks`.
fn parse_record(record: &[u8], num_blocks: u8) -> Result<(), AttestError> {
    let mut reader = Reader::new(record);
    let mut seen: u8 = 0;
    let mut indices: Vec<u8> = Vec::new();
    while !reader.is_empty() {
        let index = reader.u8()?;
        if index == 0 || indices.contains(&index) {
            return Err(spdm_error(
                "measurement block index must be non-zero and unique",
            ));
        }
        indices.push(index);
        if reader.u8()? != DMTF_MEASUREMENT_SPEC {
            return Err(spdm_error("measurement block is not a DMTF measurement"));
        }
        let size = usize::from(reader.u16_le()?);
        let value = reader.take(size)?;
        let Some([value_type, len_lo, len_hi, ..]) = value.get(..3) else {
            return Err(spdm_error("DMTF measurement value header is truncated"));
        };
        if value_type & 0x80 != 0 {
            return Err(spdm_error(
                "DMTF measurement must be a digest representation",
            ));
        }
        let value_len = usize::from(u16::from_le_bytes([*len_lo, *len_hi]));
        let payload = value.get(3..).unwrap_or_default();
        if payload.len() != value_len {
            return Err(spdm_error("DMTF measurement value size mismatch"));
        }
        seen = seen
            .checked_add(1)
            .ok_or_else(|| spdm_error("measurement block count overflow"))?;
    }
    if seen != num_blocks || seen == 0 {
        return Err(spdm_error(
            "measurement block count does not match NumberOfBlocks",
        ));
    }
    Ok(())
}

struct OpaqueFields {
    gpu_architecture: GpuArchitecture,
    cc_mode_on: bool,
    driver_version: String,
    vbios_version: String,
}

fn parse_opaque_data(opaque: &[u8]) -> Result<OpaqueFields, AttestError> {
    let mut reader = Reader::new(opaque);
    let mut cc_mode: Option<bool> = None;
    let mut gpu_arch: Option<GpuArchitecture> = None;
    let mut driver: Option<String> = None;
    let mut vbios: Option<String> = None;
    while !reader.is_empty() {
        let id = reader.u8()?;
        let len = usize::from(reader.u16_le()?);
        let data = reader.take(len)?;
        match id {
            OPAQUE_CC_MODE => {
                let value = single_byte(data, "CC_MODE")?;
                let on = match value {
                    CC_MODE_ON => true,
                    CC_MODE_OFF => false,
                    _ => return Err(spdm_error("CC_MODE has an unknown value")),
                };
                set_once(&mut cc_mode, on, "CC_MODE")?;
            }
            OPAQUE_GPU_ARCH => {
                let arch = match single_byte(data, "GPU_ARCH")? {
                    GPU_ARCH_HOPPER => GpuArchitecture::HopperH100,
                    GPU_ARCH_BLACKWELL => GpuArchitecture::BlackwellB200,
                    _ => return Err(spdm_error("GPU_ARCH has an unknown value")),
                };
                set_once(&mut gpu_arch, arch, "GPU_ARCH")?;
            }
            OPAQUE_DRIVER_VERSION => {
                set_once(&mut driver, version_string(data)?, "DRIVER_VERSION")?;
            }
            OPAQUE_VBIOS_VERSION => set_once(&mut vbios, version_string(data)?, "VBIOS_VERSION")?,
            _ => return Err(spdm_error("unknown opaque data element")),
        }
    }
    Ok(OpaqueFields {
        gpu_architecture: gpu_arch.ok_or_else(|| spdm_error("GPU_ARCH element missing"))?,
        cc_mode_on: cc_mode.ok_or_else(|| spdm_error("CC_MODE element missing"))?,
        driver_version: driver.ok_or_else(|| spdm_error("DRIVER_VERSION element missing"))?,
        vbios_version: vbios.ok_or_else(|| spdm_error("VBIOS_VERSION element missing"))?,
    })
}

fn single_byte(data: &[u8], name: &'static str) -> Result<u8, AttestError> {
    match data {
        [value] => Ok(*value),
        _ => Err(spdm_error(match name {
            "CC_MODE" => "CC_MODE must be exactly one byte",
            _ => "GPU_ARCH must be exactly one byte",
        })),
    }
}

fn version_string(data: &[u8]) -> Result<String, AttestError> {
    let valid = (1..=MAX_VERSION_STRING_LEN).contains(&data.len())
        && data.iter().all(|b| (0x21..=0x7E).contains(b));
    if !valid {
        return Err(spdm_error(
            "version element must be 1-32 printable ASCII bytes",
        ));
    }
    String::from_utf8(data.to_vec()).map_err(|_| spdm_error("version element is not ASCII"))
}

fn set_once<T>(slot: &mut Option<T>, value: T, name: &'static str) -> Result<(), AttestError> {
    if slot.is_some() {
        return Err(AttestError::InvalidQuote(format!(
            "GPU SPDM evidence: duplicate {name} element"
        )));
    }
    *slot = Some(value);
    Ok(())
}

fn digest_sha256(data: &[u8]) -> [u8; 32] {
    let mut ctx = Context::new(&SHA256);
    ctx.update(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(ctx.finish().as_ref());
    out
}

fn spdm_error(reason: &str) -> AttestError {
    AttestError::InvalidQuote(format!("GPU SPDM evidence: {reason}"))
}

/// Bounds-checked cursor over an SPDM byte buffer with exact-consumption helpers.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], AttestError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| spdm_error("length overflow"))?;
        let out = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| spdm_error("message truncated"))?;
        self.pos = end;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, AttestError> {
        self.take(1)?
            .first()
            .copied()
            .ok_or_else(|| spdm_error("message truncated"))
    }

    fn u16_le(&mut self) -> Result<u16, AttestError> {
        match self.take(2)? {
            [a, b] => Ok(u16::from_le_bytes([*a, *b])),
            _ => Err(spdm_error("message truncated")),
        }
    }

    fn u24_le(&mut self) -> Result<usize, AttestError> {
        match self.take(3)? {
            [a, b, c] => usize::try_from(u32::from_le_bytes([*a, *b, *c, 0]))
                .map_err(|_| spdm_error("length overflow")),
            _ => Err(spdm_error("message truncated")),
        }
    }

    const fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn finish(&self) -> Result<(), AttestError> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(spdm_error("trailing bytes after MEASUREMENTS"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{
        default_opaque, default_record, element, fixture_bytes, golden_gpu_record_sha256,
        gpu_chain_pem, gpu_evidence_from_parts, leaf_point, sign_fixed, signing_key, spdm_body,
        spdm_request,
    };
    use aws_lc_rs::signature::ECDSA_P384_SHA384_FIXED_SIGNING;
    use ballast_core::schema::GpuAttestationEvidenceV1;
    use base64::engine::general_purpose::STANDARD;
    use base64::Engine as _;

    fn golden_nonce() -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, slot) in out.iter_mut().enumerate() {
            let i = u8::try_from(i).unwrap_or_default();
            *slot = i.wrapping_mul(7).wrapping_add(3);
        }
        out
    }

    fn golden_evidence(name: &str) -> Option<GpuAttestationEvidenceV1> {
        serde_json::from_slice(&fixture_bytes(name)).ok()
    }

    fn golden_parts(evidence: &GpuAttestationEvidenceV1) -> Option<(Vec<u8>, Vec<u8>)> {
        let request = STANDARD.decode(&evidence.spdm_request_base64).ok()?;
        let response = STANDARD.decode(&evidence.spdm_response_base64).ok()?;
        Some((request, response))
    }

    fn set_byte(mut buf: Vec<u8>, idx: usize, value: u8) -> Vec<u8> {
        if let Some(slot) = buf.get_mut(idx) {
            *slot = value;
        }
        buf
    }

    fn block(value_type: u8, declared_value_len: u16, payload: &[u8]) -> Vec<u8> {
        let size = u16::try_from(payload.len().saturating_add(3)).unwrap_or_default();
        let mut out = vec![0x01, 0x01];
        out.extend_from_slice(&size.to_le_bytes());
        out.push(value_type);
        out.extend_from_slice(&declared_value_len.to_le_bytes());
        out.extend_from_slice(payload);
        out
    }

    fn leaf_key() -> Option<aws_lc_rs::signature::EcdsaKeyPair> {
        signing_key("nvidia-leaf-key.der", &ECDSA_P384_SHA384_FIXED_SIGNING)
    }

    fn signed_bundle(request: &[u8], body: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
        let key = leaf_key()?;
        let response = [
            body.to_vec(),
            sign_fixed(&key, &build_m_sign(request, body)),
        ]
        .concat();
        Some((request.to_vec(), response))
    }

    #[test]
    fn m_sign_has_spec_layout_and_hashes_request_and_body() {
        let request = [1u8, 2, 3, 4];
        let body = [5u8, 6, 7];
        let m_sign = build_m_sign(&request, &body);
        assert_eq!(m_sign.len(), M_SIGN_LEN);
        let context = b"dmtf-spdm-v1.2.*".repeat(4);
        assert_eq!(m_sign.get(..64), Some(context.as_slice()));
        assert_eq!(m_sign.get(64..70), Some([0u8; 6].as_slice()));
        assert_eq!(
            m_sign.get(70..100),
            Some(b"responder-measurements signing".as_slice())
        );
        let digest = {
            let mut ctx = Context::new(&SHA384);
            ctx.update(&request);
            ctx.update(&body);
            ctx.finish()
        };
        assert_eq!(m_sign.get(100..148), Some(digest.as_ref()));
    }

    #[test]
    fn golden_hopper_vector_verifies_signature_and_claims() -> Result<(), AttestError> {
        let evidence =
            golden_evidence("gpu-hopper-golden.json").unwrap_or_else(unreachable_fixture);
        let (request, response) = golden_parts(&evidence).unwrap_or_default();
        let leaf = leaf_point(&crate::test_support::pem_der("nvidia-leaf-cert.pem"));
        verify_measurements_signature(&leaf, &request, &response)?;
        let body = response
            .get(..response.len().saturating_sub(SIGNATURE_LEN))
            .unwrap_or_default();
        let claims = parse_measurements_claims(&request, body, &golden_nonce())?;
        assert_eq!(claims.gpu_architecture, GpuArchitecture::HopperH100);
        assert!(claims.cc_mode_on);
        assert_eq!(claims.driver_version, "535.86.10");
        assert_eq!(claims.vbios_version, "96.00.5E.00.01");
        assert_eq!(
            hex::encode(claims.measurements_sha256),
            golden_gpu_record_sha256()
        );
        Ok(())
    }

    #[test]
    fn golden_blackwell_vector_reports_blackwell_architecture() -> Result<(), AttestError> {
        let evidence =
            golden_evidence("gpu-blackwell-golden.json").unwrap_or_else(unreachable_fixture);
        let (request, response) = golden_parts(&evidence).unwrap_or_default();
        let leaf = leaf_point(&crate::test_support::pem_der("nvidia-leaf-cert.pem"));
        verify_measurements_signature(&leaf, &request, &response)?;
        let body = response
            .get(..response.len().saturating_sub(SIGNATURE_LEN))
            .unwrap_or_default();
        let claims = parse_measurements_claims(&request, body, &golden_nonce())?;
        assert_eq!(claims.gpu_architecture, GpuArchitecture::BlackwellB200);
        Ok(())
    }

    #[test]
    fn tampered_transcript_fails_signature() {
        let evidence =
            golden_evidence("gpu-hopper-golden.json").unwrap_or_else(unreachable_fixture);
        let (request, response) = golden_parts(&evidence).unwrap_or_default();
        let leaf = leaf_point(&crate::test_support::pem_der("nvidia-leaf-cert.pem"));
        let flipped = set_byte(
            response.clone(),
            60,
            response.get(60).copied().unwrap_or(0) ^ 0x01,
        );
        assert!(verify_measurements_signature(&leaf, &request, &flipped).is_err());
        let truncated = response.get(..40).unwrap_or_default().to_vec();
        assert!(verify_measurements_signature(&leaf, &request, &truncated).is_err());
    }

    #[test]
    fn request_nonce_must_match_the_challenge() {
        let other = [0x77u8; 32];
        let request = spdm_request(&other);
        let body = spdm_body(
            &default_record(),
            &default_opaque(GpuArchitecture::HopperH100, true),
        );
        let result = parse_measurements_claims(&request, &body, &golden_nonce());
        assert!(matches!(result, Err(AttestError::InvalidQuote(_))));
    }

    #[test]
    fn cc_mode_off_is_parsed_as_not_on() -> Result<(), AttestError> {
        let request = spdm_request(&golden_nonce());
        let body = spdm_body(
            &default_record(),
            &default_opaque(GpuArchitecture::HopperH100, false),
        );
        let claims = parse_measurements_claims(&request, &body, &golden_nonce())?;
        assert!(!claims.cc_mode_on);
        Ok(())
    }

    #[test]
    fn malformed_opaque_data_is_rejected() {
        let request = spdm_request(&golden_nonce());
        let record = default_record();
        let good = default_opaque(GpuArchitecture::HopperH100, true);
        let cases: Vec<(&str, Vec<u8>)> = vec![
            (
                "unknown cc value",
                [
                    element(0x01, &[0x02]),
                    good.get(4..).unwrap_or_default().to_vec(),
                ]
                .concat(),
            ),
            (
                "unknown gpu arch",
                [
                    element(0x02, &[0x09]),
                    good.get(4..).unwrap_or_default().to_vec(),
                ]
                .concat(),
            ),
            (
                "duplicate gpu arch",
                [good.clone(), element(0x02, &[0x01])].concat(),
            ),
            (
                "unknown element",
                [good.clone(), element(0x7f, &[0x01])].concat(),
            ),
            ("empty version", [element(0x03, &[])].concat()),
            (
                "missing vbios",
                good.get(..good.len().saturating_sub(16))
                    .unwrap_or_default()
                    .to_vec(),
            ),
            ("trailing byte", [good.clone(), vec![0x00]].concat()),
        ];
        for (name, opaque) in cases {
            let body = spdm_body(&record, &opaque);
            assert!(
                parse_measurements_claims(&request, &body, &golden_nonce()).is_err(),
                "case {name} must be rejected"
            );
        }
    }

    #[test]
    fn malformed_record_is_rejected() {
        let request = spdm_request(&golden_nonce());
        let opaque = default_opaque(GpuArchitecture::HopperH100, true);
        let good_record = default_record();

        let digest_bit = block(0x80, 48, &[0x11; 48]);
        let value_mismatch = block(0x00, 49, &[0x11; 48]);
        let not_dmtf = set_byte(good_record.clone(), 1, 0x02);
        let cases: Vec<(&str, Vec<u8>, u8)> = vec![
            ("two blocks declared, one present", good_record.clone(), 2),
            ("non-digest representation", digest_bit, 1),
            ("value size mismatch", value_mismatch, 1),
            ("non-DMTF spec", not_dmtf, 1),
        ];
        for (name, record, blocks) in cases {
            let body = build_body_with_blocks(&record, &opaque, blocks);
            assert!(
                parse_measurements_claims(&request, &body, &golden_nonce()).is_err(),
                "case {name} must be rejected"
            );
        }
    }

    #[test]
    fn wrong_response_code_and_trailing_body_are_rejected() {
        let request = spdm_request(&golden_nonce());
        let opaque = default_opaque(GpuArchitecture::HopperH100, true);
        let body = spdm_body(&default_record(), &opaque);
        let wrong_version = set_byte(body.clone(), 0, 0x11);
        let wrong_code = set_byte(body.clone(), 1, 0x61);
        let trailing = [body.clone(), vec![0x00]].concat();
        for bad in [wrong_version, wrong_code, trailing] {
            assert!(parse_measurements_claims(&request, &bad, &golden_nonce()).is_err());
        }
    }

    #[test]
    fn signed_synthetic_bundle_round_trips_through_verification() -> Result<(), AttestError> {
        let key =
            leaf_key().ok_or_else(|| AttestError::InvalidConfig("fixture key".to_string()))?;
        let nonce = [0x13u8; 32];
        let request = spdm_request(&nonce);
        let body = spdm_body(
            &default_record(),
            &default_opaque(GpuArchitecture::BlackwellB200, true),
        );
        let (request, response) = signed_bundle(&request, &body)
            .ok_or_else(|| AttestError::InvalidConfig("signing".to_string()))?;
        let leaf = leaf_point(&crate::test_support::pem_der("nvidia-leaf-cert.pem"));
        verify_measurements_signature(&leaf, &request, &response)?;
        let _ = gpu_evidence_from_parts(
            &request,
            &body,
            &key,
            GpuArchitecture::BlackwellB200,
            &gpu_chain_pem(),
        );
        Ok(())
    }

    #[test]
    fn request_layout_is_checked_exactly() {
        let nonce = golden_nonce();
        let body = spdm_body(
            &default_record(),
            &default_opaque(GpuArchitecture::HopperH100, true),
        );
        let good = spdm_request(&nonce);
        assert!(parse_measurements_claims(&good, &body, &nonce).is_ok());
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("signature not requested", set_byte(good.clone(), 2, 0x00)),
            ("not all measurements", set_byte(good.clone(), 3, 0x01)),
            ("non-zero slot id", set_byte(good.clone(), 36, 0x01)),
            (
                "36-byte request without slot id",
                good.get(..36).unwrap_or_default().to_vec(),
            ),
            ("trailing byte", [good.clone(), vec![0x00]].concat()),
        ];
        for (name, request) in cases {
            assert!(
                parse_measurements_claims(&request, &body, &nonce).is_err(),
                "case {name} must be rejected"
            );
        }
    }

    #[test]
    fn block_indices_must_be_unique_and_non_zero() {
        let request = spdm_request(&golden_nonce());
        let opaque = default_opaque(GpuArchitecture::HopperH100, true);
        let first = default_record();
        let second = set_byte(first.clone(), 0, 0x02);
        let two_distinct = [first.clone(), second].concat();
        let body = build_body_with_blocks(&two_distinct, &opaque, 2);
        assert!(parse_measurements_claims(&request, &body, &golden_nonce()).is_ok());

        let zero_index = set_byte(first.clone(), 0, 0x00);
        let duplicate = [first.clone(), first.clone()].concat();
        let cases: Vec<(&str, Vec<u8>, u8)> = vec![
            ("zero index", zero_index, 1),
            ("duplicate index", duplicate, 2),
        ];
        for (name, record, blocks) in cases {
            let body = build_body_with_blocks(&record, &opaque, blocks);
            assert!(
                parse_measurements_claims(&request, &body, &golden_nonce()).is_err(),
                "case {name} must be rejected"
            );
        }
    }

    fn build_body_with_blocks(record: &[u8], opaque: &[u8], num_blocks: u8) -> Vec<u8> {
        let mut body = spdm_body(record, opaque);
        if let Some(slot) = body.get_mut(4) {
            *slot = num_blocks;
        }
        body
    }

    fn unreachable_fixture() -> GpuAttestationEvidenceV1 {
        GpuAttestationEvidenceV1 {
            schema_version: String::new(),
            device_count: 0,
            gpu_architecture: GpuArchitecture::HopperH100,
            spdm_request_base64: String::new(),
            spdm_response_base64: String::new(),
            cert_chain_pem: String::new(),
        }
    }
}
