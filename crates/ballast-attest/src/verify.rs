// SPDX-License-Identifier: Apache-2.0

//! Offline vendor PKI verification for `confidential-cpu` and `confidential-gpu` evidence.
//!
//! Covers strict PEM and DER parsing, role-specific X.509 chains with RSASSA-PSS and ECDSA
//! signatures, CRL coverage, AMD SEV-SNP and Intel TDX quote checks, NVIDIA GPU SPDM evidence,
//! and the fail-closed [`TeePolicy`] gate. No network access and no new crates are used.

use crate::pcs::{self, CollateralTrust, QuoteTcbInputs, TcbStatus};
use crate::spdm;
use crate::AttestError;
use aws_lc_rs::digest::{digest, SHA256};
use aws_lc_rs::signature::{
    UnparsedPublicKey, VerificationAlgorithm, ECDSA_P256_SHA256_ASN1, ECDSA_P256_SHA256_FIXED,
    ECDSA_P384_SHA384_ASN1, ECDSA_P384_SHA384_FIXED, RSA_PKCS1_2048_8192_SHA256,
    RSA_PKCS1_2048_8192_SHA384, RSA_PSS_2048_8192_SHA256, RSA_PSS_2048_8192_SHA384,
};
use ballast_core::schema::GpuArchitecture;
use ballast_core::schema::{
    build_gpu_binding_input, build_gpu_binding_multi_input, build_gpu_nonce_input,
    build_report_data_v3_transcript, GpuAttestationEvidenceV1, MAX_GPU_DEVICES,
};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use x509_parser::asn1_rs::Tag;
use x509_parser::certificate::X509Certificate;
use x509_parser::prelude::{FromDer, X509Version};
use x509_parser::revocation_list::CertificateRevocationList;
use x509_parser::x509::{AlgorithmIdentifier, SubjectPublicKeyInfo};

const MAX_CHAIN_DEPTH: usize = 4;
const MAX_PEM_BLOCKS: usize = 8;
const MAX_CRLS: usize = 16;

const OID_RSA_ENCRYPTION: &str = "1.2.840.113549.1.1.1";
const OID_EC_PUBLIC_KEY: &str = "1.2.840.10045.2.1";
const OID_RSASSA_PSS: &str = "1.2.840.113549.1.1.10";
const OID_SHA256_WITH_RSA: &str = "1.2.840.113549.1.1.11";
const OID_SHA384_WITH_RSA: &str = "1.2.840.113549.1.1.12";
const OID_ECDSA_SHA256: &str = "1.2.840.10045.4.3.2";
const OID_ECDSA_SHA384: &str = "1.2.840.10045.4.3.3";
const OID_BASIC_CONSTRAINTS: &str = "2.5.29.19";
const OID_KEY_USAGE: &str = "2.5.29.15";
const OID_CRL_NUMBER: &str = "2.5.29.20";
const OID_AUTHORITY_KEY_ID: &str = "2.5.29.35";
const OID_CRL_DELTA_INDICATOR: &str = "2.5.29.27";
const OID_ISSUING_DISTRIBUTION_POINT: &str = "2.5.29.28";
pub(crate) const OID_INTEL_SGX_PCK: &str = "1.2.840.113741.1.13.1";
const OID_NVIDIA_GPU_LEAF: &str = "1.3.6.1.4.1.5703.1.1";
const OID_AMD_HW_ID: &str = "1.3.6.1.4.1.3704.1.4";
const OID_AMD_TCB_BOOT_LOADER: &str = "1.3.6.1.4.1.3704.1.3.1";
const OID_AMD_TCB_TEE: &str = "1.3.6.1.4.1.3704.1.3.2";
const OID_AMD_TCB_SNP: &str = "1.3.6.1.4.1.3704.1.3.3";
const OID_AMD_TCB_MICROCODE: &str = "1.3.6.1.4.1.3704.1.3.8";

const SNP_REPORT_LEN: usize = 1184;
const SNP_SIGNED_END: usize = 0x2A0;
const SNP_VERSIONS: [u32; 3] = [2, 3, 5];
const SNP_POLICY_MIGRATE_MA: u64 = 1 << 18;
const SNP_POLICY_DEBUG: u64 = 1 << 19;
const SNP_FLAG_MASK_CHIP_KEY: u32 = 1 << 1;
const SNP_FLAG_SIGNING_KEY_MASK: u32 = 0x7 << 2;

const TDX_QUOTE_HEAD_LEN: usize = 632;
const TDX_VERSION: u16 = 4;
const TDX_ATT_KEY_TYPE_ECDSA_P256: u16 = 2;
const TDX_TEE_TYPE: u32 = 0x81;
const TDX_QE_CERT_TYPE: u16 = 6;
const TDX_PCK_CHAIN_CERT_TYPE: u16 = 5;
const TDX_QE_REPORT_LEN: usize = 384;
const TDX_QE_SIG_LEN: usize = 64;
const TDX_QE_PRODUCT_ID: u16 = 2;
const INTEL_QE_VENDOR_ID: [u8; 16] = [
    0x93, 0x9a, 0x72, 0x33, 0xf7, 0x9c, 0x4c, 0xa9, 0x94, 0x0a, 0x0d, 0xb3, 0x95, 0x7f, 0x06, 0x07,
];

/// Certificate roles accepted by the role-specific X.509 chain verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CertRole {
    /// AMD SEV-SNP VCEK leaf (ECDSA P-384, signed by ASK).
    AmdVcek,
    /// Intel TDX PCK leaf (ECDSA P-256, signed by the platform CA).
    IntelPck,
    /// NVIDIA GPU attestation leaf (ECDSA P-384, signed by the GPU intermediate).
    NvidiaGpuLeaf,
    /// Intel TCB Signing leaf (ECDSA P-256, signed directly by the pinned Intel root).
    IntelTcbSigning,
}

impl CertRole {
    const fn leaf_point_len(self) -> usize {
        match self {
            Self::AmdVcek | Self::NvidiaGpuLeaf => 97,
            Self::IntelPck | Self::IntelTcbSigning => 65,
        }
    }

    /// Returns the extension OID that a leaf of this role must carry, if the role pins one.
    const fn required_leaf_oid(self) -> Option<&'static str> {
        match self {
            Self::AmdVcek | Self::IntelTcbSigning => None,
            Self::IntelPck => Some(OID_INTEL_SGX_PCK),
            Self::NvidiaGpuLeaf => Some(OID_NVIDIA_GPU_LEAF),
        }
    }
}

/// Leaf key and certificate returned by a successful role-specific chain verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedRoleKey {
    /// Role the leaf certificate was verified for.
    pub role: CertRole,
    /// DER bytes of the verified leaf certificate.
    pub leaf_der: Vec<u8>,
    /// Uncompressed SEC1 public point of the leaf key.
    pub public_point: Vec<u8>,
}

/// Revocation policy applied to every non-anchor certificate in a verified chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RevocationPolicy {
    /// Current, signature-verified CRLs DER-encoded from the `--crl-pem` input.
    Crls(Vec<Vec<u8>>),
    /// Revocation was not evaluated; allowed only with an explicit operator override.
    Unevaluated,
}

/// CPU hardware TEE family selected from a `hardware_tee` label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuFamily {
    /// AMD SEV-SNP (`sev-snp`).
    SevSnp,
    /// Intel TDX (`tdx`).
    Tdx,
}

impl CpuFamily {
    /// Returns the bare CPU `hardware_tee` label for this family.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SevSnp => "sev-snp",
            Self::Tdx => "tdx",
        }
    }
}

/// Parses a `hardware_tee` label into its CPU family and optional GPU architecture.
///
/// # Errors
/// Returns [`AttestError::UnsupportedTeeProvider`] for any label outside the six Phase 3 labels.
pub fn parse_hardware_tee(
    label: &str,
) -> Result<(CpuFamily, Option<GpuArchitecture>), AttestError> {
    match label {
        "sev-snp" => Ok((CpuFamily::SevSnp, None)),
        "tdx" => Ok((CpuFamily::Tdx, None)),
        "sev-snp-h100" => Ok((CpuFamily::SevSnp, Some(GpuArchitecture::HopperH100))),
        "tdx-h100" => Ok((CpuFamily::Tdx, Some(GpuArchitecture::HopperH100))),
        "sev-snp-b200" => Ok((CpuFamily::SevSnp, Some(GpuArchitecture::BlackwellB200))),
        "tdx-b200" => Ok((CpuFamily::Tdx, Some(GpuArchitecture::BlackwellB200))),
        _ => Err(AttestError::UnsupportedTeeProvider),
    }
}

/// Parses a bare `confidential-cpu` label. GPU labels are rejected.
///
/// # Errors
/// Returns [`AttestError::UnsupportedTeeProvider`] for any label other than `sev-snp` or `tdx`.
fn parse_cpu_label(label: &str) -> Result<CpuFamily, AttestError> {
    match label {
        "sev-snp" => Ok(CpuFamily::SevSnp),
        "tdx" => Ok(CpuFamily::Tdx),
        _ => Err(AttestError::UnsupportedTeeProvider),
    }
}

/// Returns the unambiguous `confidential-gpu` label for a CPU family and GPU architecture.
#[must_use]
pub const fn gpu_hardware_tee_label(family: CpuFamily, arch: GpuArchitecture) -> &'static str {
    match (family, arch) {
        (CpuFamily::SevSnp, GpuArchitecture::HopperH100) => "sev-snp-h100",
        (CpuFamily::Tdx, GpuArchitecture::HopperH100) => "tdx-h100",
        (CpuFamily::SevSnp, GpuArchitecture::BlackwellB200) => "sev-snp-b200",
        (CpuFamily::Tdx, GpuArchitecture::BlackwellB200) => "tdx-b200",
    }
}

fn default_max_bundle_age_secs() -> u64 {
    300
}

const fn default_true() -> bool {
    true
}

fn default_allowed_tcb_statuses() -> Vec<String> {
    vec!["UpToDate".to_string()]
}

const fn default_expected_gpu_count() -> u8 {
    1
}

/// Fail-closed measurement and revocation policy loaded from `--policy-file`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TeePolicy {
    /// Maximum accepted age of a signed attestation bundle, in seconds.
    #[serde(default = "default_max_bundle_age_secs")]
    pub max_bundle_age_secs: u64,
    /// AMD SEV-SNP policy section.
    #[serde(default)]
    pub snp: Option<SnpPolicy>,
    /// Intel TDX policy section.
    #[serde(default)]
    pub tdx: Option<TdxPolicy>,
    /// NVIDIA GPU policy section.
    #[serde(default)]
    pub gpu: Option<GpuPolicy>,
}

/// AMD SEV-SNP measurement and TCB policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnpPolicy {
    /// Lowercase hex launch measurements (48 bytes each) that are accepted.
    pub allowed_measurements: Vec<String>,
    /// Must be `true`. SEV-SNP debug guests are rejected whatever this field says.
    #[serde(default = "default_true")]
    pub require_no_debug: bool,
    /// Must be `true`. Guests that allow a migration agent are rejected whatever this field says.
    #[serde(default = "default_true")]
    pub require_no_migrate_ma: bool,
    /// Optional minimum reported TCB component values.
    #[serde(default)]
    pub min_tcb: Option<SnpTcbFloor>,
}

/// Minimum SEV-SNP TCB component values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnpTcbFloor {
    /// Minimum boot loader SVN.
    pub boot_loader: u8,
    /// Minimum TEE SVN.
    pub tee: u8,
    /// Minimum SNP firmware SVN.
    pub snp: u8,
    /// Minimum microcode SVN.
    pub microcode: u8,
}

/// Intel TDX measurement, `TD_QE`, and TCB status policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TdxPolicy {
    /// Lowercase hex `MRTD` values (48 bytes each).
    pub allowed_mr_td: Vec<String>,
    /// Lowercase hex `MRSEAM` values (48 bytes each).
    pub allowed_mr_seam: Vec<String>,
    /// Optional allowlist for `RTMR0`.
    #[serde(default)]
    pub allowed_rtmr0: Option<Vec<String>>,
    /// Optional allowlist for `RTMR1`.
    #[serde(default)]
    pub allowed_rtmr1: Option<Vec<String>>,
    /// Optional allowlist for `RTMR2`.
    #[serde(default)]
    pub allowed_rtmr2: Option<Vec<String>>,
    /// Optional allowlist for `RTMR3`.
    #[serde(default)]
    pub allowed_rtmr3: Option<Vec<String>>,
    /// Must be `true`. TDs and `TD_QE`s with the debug attribute are rejected whatever this field says.
    #[serde(default = "default_true")]
    pub require_no_debug: bool,
    /// Expected `MRSIGNER` of the Intel `TD_QE` (32 bytes, lowercase hex).
    pub expected_qe_mrsigner: String,
    /// Minimum `TD_QE` `ISVSVN`.
    #[serde(default)]
    pub min_qe_isvsvn: u16,
    /// Intel `tcbStatus` values that the policy accepts. Defaults to `["UpToDate"]`.
    #[serde(default = "default_allowed_tcb_statuses")]
    pub allowed_tcb_statuses: Vec<String>,
    /// Minimum `tcbEvaluationDataNumber` for both `TCBInfo` and `QEIdentity`, when set.
    #[serde(default)]
    pub min_tcb_evaluation_data_number: Option<u32>,
}

/// NVIDIA GPU measurement and driver policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuPolicy {
    /// Lowercase hex SHA-256 digests of accepted measurement records (32 bytes each).
    pub allowed_measurements: Vec<String>,
    /// Optional minimum dotted-numeric driver version (for example `535.86.10`).
    #[serde(default)]
    pub min_driver_version: Option<String>,
    /// Exact number of GPUs in one `confidential-gpu` evidence set (`1..=16`, default `1`).
    #[serde(default = "default_expected_gpu_count")]
    pub expected_gpu_count: u8,
}

impl TeePolicy {
    /// Validates that every present policy section is complete and fail-closed.
    ///
    /// # Errors
    /// Returns [`AttestError::InvalidConfig`] for empty allowlists, malformed hex, weak flags, or
    /// an invalid driver version floor.
    pub fn validate(&self) -> Result<(), AttestError> {
        if self.max_bundle_age_secs == 0 {
            return Err(config_error("max_bundle_age_secs must be non-zero"));
        }
        if let Some(snp) = &self.snp {
            check_hex_list(&snp.allowed_measurements, 48, "snp.allowed_measurements")?;
            require_flag(snp.require_no_debug, "snp.require_no_debug")?;
            require_flag(snp.require_no_migrate_ma, "snp.require_no_migrate_ma")?;
        }
        if let Some(tdx) = &self.tdx {
            check_hex_list(&tdx.allowed_mr_td, 48, "tdx.allowed_mr_td")?;
            check_hex_list(&tdx.allowed_mr_seam, 48, "tdx.allowed_mr_seam")?;
            for (name, list) in [
                ("tdx.allowed_rtmr0", &tdx.allowed_rtmr0),
                ("tdx.allowed_rtmr1", &tdx.allowed_rtmr1),
                ("tdx.allowed_rtmr2", &tdx.allowed_rtmr2),
                ("tdx.allowed_rtmr3", &tdx.allowed_rtmr3),
            ] {
                if let Some(values) = list {
                    check_hex_list(values, 48, name)?;
                }
            }
            check_hex_value(&tdx.expected_qe_mrsigner, 32, "tdx.expected_qe_mrsigner")?;
            require_flag(tdx.require_no_debug, "tdx.require_no_debug")?;
            if tdx.allowed_tcb_statuses.is_empty() {
                return Err(config_error("tdx.allowed_tcb_statuses must not be empty"));
            }
            for status in &tdx.allowed_tcb_statuses {
                if TcbStatus::parse(status).is_none() {
                    return Err(config_error(
                        "tdx.allowed_tcb_statuses holds an unknown status",
                    ));
                }
            }
        }
        if let Some(gpu) = &self.gpu {
            check_hex_list(&gpu.allowed_measurements, 32, "gpu.allowed_measurements")?;
            if !(1..=MAX_GPU_DEVICES).contains(&gpu.expected_gpu_count) {
                return Err(config_error("gpu.expected_gpu_count must be in 1..=16"));
            }
            if let Some(min) = &gpu.min_driver_version {
                parse_dotted_version(min).ok_or_else(|| {
                    config_error("gpu.min_driver_version must be dotted decimal numbers")
                })?;
            }
        }
        Ok(())
    }
}

fn require_flag(value: bool, field: &str) -> Result<(), AttestError> {
    if value {
        Ok(())
    } else {
        Err(config_error(&format!("{field} must be true (fail-closed)")))
    }
}

fn check_hex_list(values: &[String], bytes: usize, field: &str) -> Result<(), AttestError> {
    if values.is_empty() {
        return Err(config_error(&format!("{field} must not be empty")));
    }
    values
        .iter()
        .try_for_each(|value| check_hex_value(value, bytes, field))
}

fn check_hex_value(value: &str, bytes: usize, field: &str) -> Result<(), AttestError> {
    let expected_len = bytes.checked_mul(2);
    let lowercase = value
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if expected_len != Some(value.len()) || !lowercase {
        return Err(config_error(&format!(
            "{field} entries must be {bytes}-byte lowercase hex"
        )));
    }
    Ok(())
}

/// Parses a dotted-numeric version into comparable components.
fn parse_dotted_version(value: &str) -> Option<Vec<u64>> {
    value
        .split('.')
        .map(|part| {
            if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
                None
            } else {
                part.parse::<u64>().ok()
            }
        })
        .collect()
}

/// Checks that a signed bundle is fresh under `policy.max_bundle_age_secs`.
///
/// # Errors
/// Returns [`AttestError::InvalidQuote`] when the bundle is from the future or too old.
pub fn check_bundle_freshness(
    issued_at_unix: u64,
    now_unix: u64,
    policy: &TeePolicy,
) -> Result<(), AttestError> {
    let age = now_unix
        .checked_sub(issued_at_unix)
        .ok_or_else(|| invalid("bundle issued_at_unix is in the future"))?;
    if age > policy.max_bundle_age_secs {
        return Err(invalid("bundle is older than max_bundle_age_secs"));
    }
    Ok(())
}

/// Parses every strict `CERTIFICATE` PEM block in `pem`.
///
/// # Errors
/// Returns [`AttestError::InvalidConfig`] on any stray text, bad base64, or missing terminator.
pub fn parse_pem_certificates(pem: &[u8]) -> Result<Vec<Vec<u8>>, AttestError> {
    parse_pem_blocks(pem, "CERTIFICATE")
}

/// Parses every strict `X509 CRL` PEM block in `pem`.
///
/// # Errors
/// Returns [`AttestError::InvalidConfig`] on any stray text, bad base64, or missing terminator.
pub fn parse_pem_crls(pem: &[u8]) -> Result<Vec<Vec<u8>>, AttestError> {
    parse_pem_blocks(pem, "X509 CRL")
}

fn parse_pem_blocks(pem: &[u8], label: &str) -> Result<Vec<Vec<u8>>, AttestError> {
    let text = std::str::from_utf8(pem).map_err(|_| config_error("PEM input is not UTF-8"))?;
    if !text.ends_with('\n') {
        return Err(config_error("PEM input must end with a newline"));
    }
    let begin = format!("-----BEGIN {label}-----");
    let end = format!("-----END {label}-----");
    let mut blocks = Vec::new();
    let mut in_block = false;
    let mut encoded = String::new();
    for line in text.split_terminator('\n') {
        if !in_block {
            if line != begin {
                return Err(config_error("PEM input contains unexpected text"));
            }
            in_block = true;
            encoded.clear();
        } else if line == end {
            let der = STANDARD
                .decode(&encoded)
                .map_err(|_| config_error("PEM body is not valid base64"))?;
            if der.is_empty() {
                return Err(config_error("PEM block is empty"));
            }
            blocks.push(der);
            if blocks.len() > MAX_PEM_BLOCKS {
                return Err(config_error("PEM input has too many blocks"));
            }
            in_block = false;
        } else {
            let valid_line = !line.is_empty()
                && line.len() <= 64
                && line
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='));
            if !valid_line {
                return Err(config_error("PEM body line is malformed"));
            }
            encoded.push_str(line);
        }
    }
    if in_block || blocks.is_empty() {
        return Err(config_error("PEM input is unterminated or empty"));
    }
    Ok(blocks)
}

/// Inputs for [`OfflinePkiConfig::from_pem`], one optional PEM input per trust anchor.
#[derive(Debug, Clone, Copy, Default)]
pub struct PemInputs<'a> {
    /// AMD ARK root certificate PEM (exactly one certificate).
    pub amd_ark_pem: Option<&'a [u8]>,
    /// AMD CPU chain PEM, leaf first (VCEK then ASK).
    pub amd_cpu_chain_pem: Option<&'a [u8]>,
    /// Intel SGX root certificate PEM (exactly one certificate).
    pub intel_root_pem: Option<&'a [u8]>,
    /// NVIDIA GPU root certificate PEM (exactly one certificate).
    pub gpu_root_pem: Option<&'a [u8]>,
    /// CRL PEM containing every revocation list used for the chains.
    pub crl_pem: Option<&'a [u8]>,
    /// Explicit operator override that allows verification without CRLs.
    pub accept_unevaluated_revocation: bool,
}

/// Optional Intel PCS collateral inputs for TDX evidence, passed beside [`PemInputs`].
///
/// The three files are all-or-nothing. `accept_unevaluated_tcb` is the explicit override that
/// skips TCB status evaluation. It conflicts with any file.
#[derive(Debug, Clone, Copy, Default)]
pub struct PcsInputs<'a> {
    /// Signed Intel `TCBInfo` v3 JSON (`{"tcbInfo": ..., "signature": ...}`).
    pub tcb_info_json: Option<&'a [u8]>,
    /// Signed Intel `enclaveIdentity` v2 JSON for `TD_QE`.
    pub qe_identity_json: Option<&'a [u8]>,
    /// PEM holding exactly one Intel TCB Signing certificate.
    pub tcb_signing_chain_pem: Option<&'a [u8]>,
    /// Explicit operator override: TDX TCB status is not evaluated.
    pub accept_unevaluated_tcb: bool,
}

/// TCB collateral policy for TDX evidence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TcbCollateralPolicy {
    /// Signed Intel PCS collateral, verified offline against the pinned Intel root.
    EnforcePcs(IntelCollateral),
    /// Explicit operator override. Intel TCB status is not evaluated.
    AcceptUnevaluated,
}

/// Signed Intel PCS collateral held as raw bytes until a verification clock is available.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntelCollateral {
    tcb_info_json: Vec<u8>,
    qe_identity_json: Vec<u8>,
    tcb_signing_der: Vec<u8>,
}

/// Trust anchors, revocation inputs, and policy for offline quote verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OfflinePkiConfig {
    amd_ark_der: Option<Vec<u8>>,
    amd_cpu_chain_der: Vec<Vec<u8>>,
    intel_root_der: Option<Vec<u8>>,
    gpu_root_der: Option<Vec<u8>>,
    revocation: RevocationPolicy,
    tcb: Option<TcbCollateralPolicy>,
    policy: TeePolicy,
}

impl OfflinePkiConfig {
    /// Builds a verifier configuration from PEM inputs and a [`TeePolicy`], without PCS files.
    ///
    /// # Errors
    /// Returns [`AttestError::InvalidConfig`] for malformed PEM, anchors with the wrong certificate
    /// count, a conflicting or missing revocation input, or an invalid policy.
    pub fn from_pem(inputs: PemInputs<'_>, policy: TeePolicy) -> Result<Self, AttestError> {
        Self::from_pem_with_pcs(inputs, PcsInputs::default(), policy)
    }

    /// Builds a verifier configuration from PEM inputs, PCS collateral inputs, and a [`TeePolicy`].
    ///
    /// The PCS files are all-or-nothing. Passing one or two of them, or combining any file with
    /// `accept_unevaluated_tcb`, fails closed here.
    ///
    /// # Errors
    /// Returns [`AttestError::InvalidConfig`] for malformed PEM, a partial or conflicting PCS
    /// input, an oversized collateral file, or an invalid policy.
    pub fn from_pem_with_pcs(
        inputs: PemInputs<'_>,
        pcs: PcsInputs<'_>,
        policy: TeePolicy,
    ) -> Result<Self, AttestError> {
        policy.validate()?;
        let revocation = match (inputs.crl_pem, inputs.accept_unevaluated_revocation) {
            (Some(pem), false) => {
                let crls = parse_pem_crls(pem)?;
                if crls.is_empty() || crls.len() > MAX_CRLS {
                    return Err(config_error("CRL input must hold 1-16 CRLs"));
                }
                RevocationPolicy::Crls(crls)
            }
            (None, true) => RevocationPolicy::Unevaluated,
            (Some(_), true) => {
                return Err(config_error(
                    "--accept-unevaluated-revocation conflicts with --crl-pem",
                ))
            }
            (None, false) => return Err(config_error(
                "revocation is not evaluated: provide --crl-pem or accept unevaluated revocation",
            )),
        };
        let tcb = tcb_policy_from(pcs)?;
        Ok(Self {
            amd_ark_der: optional_single_cert(inputs.amd_ark_pem, "amd_ark")?,
            amd_cpu_chain_der: match inputs.amd_cpu_chain_pem {
                Some(pem) => parse_pem_certificates(pem)?,
                None => Vec::new(),
            },
            intel_root_der: optional_single_cert(inputs.intel_root_pem, "intel_root")?,
            gpu_root_der: optional_single_cert(inputs.gpu_root_pem, "gpu_root")?,
            revocation,
            tcb,
            policy,
        })
    }

    /// Returns the configured revocation policy.
    #[must_use]
    pub const fn revocation(&self) -> &RevocationPolicy {
        &self.revocation
    }

    /// Returns `true` when Intel PCS collateral was supplied and TDX TCB status is evaluated.
    #[must_use]
    pub const fn tcb_evaluated(&self) -> bool {
        matches!(self.tcb, Some(TcbCollateralPolicy::EnforcePcs(_)))
    }

    /// Returns the configured TCB collateral policy, `None` when neither PCS files nor the
    /// explicit override were supplied.
    #[must_use]
    pub const fn tcb(&self) -> Option<&TcbCollateralPolicy> {
        self.tcb.as_ref()
    }

    /// Returns the configured [`TeePolicy`].
    #[must_use]
    pub const fn policy(&self) -> &TeePolicy {
        &self.policy
    }
}

/// Maps the PCS inputs to a TCB policy. The three files are all-or-nothing.
fn tcb_policy_from(pcs: PcsInputs<'_>) -> Result<Option<TcbCollateralPolicy>, AttestError> {
    let present = [
        pcs.tcb_info_json.is_some(),
        pcs.qe_identity_json.is_some(),
        pcs.tcb_signing_chain_pem.is_some(),
    ]
    .iter()
    .filter(|set| **set)
    .count();
    match (present, pcs.accept_unevaluated_tcb) {
        (0, false) => Ok(None),
        (0, true) => Ok(Some(TcbCollateralPolicy::AcceptUnevaluated)),
        (3, false) => {
            let tcb_info = pcs.tcb_info_json.unwrap_or_default();
            let identity = pcs.qe_identity_json.unwrap_or_default();
            let signing_pem = pcs.tcb_signing_chain_pem.unwrap_or_default();
            if tcb_info.len() > pcs::MAX_PCS_JSON_BYTES || identity.len() > pcs::MAX_PCS_JSON_BYTES {
                return Err(config_error("Intel PCS collateral exceeds the 512 KiB bound"));
            }
            let mut certs = parse_pem_certificates(signing_pem)?;
            if certs.len() != 1 {
                return Err(config_error(
                    "--intel-tcb-signing-chain-pem must hold exactly one certificate",
                ));
            }
            let signing = certs
                .pop()
                .ok_or_else(|| config_error("--intel-tcb-signing-chain-pem is empty"))?;
            Ok(Some(TcbCollateralPolicy::EnforcePcs(IntelCollateral {
                tcb_info_json: tcb_info.to_vec(),
                qe_identity_json: identity.to_vec(),
                tcb_signing_der: signing,
            })))
        }
        (_, true) => Err(config_error(
            "--accept-unevaluated-tcb conflicts with the Intel PCS collateral files",
        )),
        _ => Err(config_error(
            "Intel PCS collateral is partial: provide all three of tcb-info, qe-identity, and tcb-signing-chain",
        )),
    }
}

fn optional_single_cert(pem: Option<&[u8]>, name: &str) -> Result<Option<Vec<u8>>, AttestError> {
    match pem {
        None => Ok(None),
        Some(bytes) => {
            let mut certs = parse_pem_certificates(bytes)?;
            if certs.len() != 1 {
                return Err(config_error(&format!(
                    "{name} must hold exactly one certificate"
                )));
            }
            let cert = certs.pop().ok_or_else(|| {
                config_error(&format!("{name} must hold exactly one certificate"))
            })?;
            parse_cert(&cert)?;
            Ok(Some(cert))
        }
    }
}

/// GPU evidence accepted by the SPDM, chain, and policy checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedGpuEvidence {
    /// GPU architecture from the signed opaque data.
    pub gpu_architecture: GpuArchitecture,
    /// SHA-256 digest of the signed measurement record.
    pub measurements_sha256: [u8; 32],
    /// Driver version from the signed opaque data.
    pub driver_version: String,
    /// DER bytes of the verified GPU leaf certificate.
    pub leaf_der: Vec<u8>,
    /// `GET_MEASUREMENTS` request bytes followed by the `MEASUREMENTS` response bytes.
    pub spdm_l1_l2: Vec<u8>,
}

/// Confidential-GPU evidence verified with the full v3 transcript recomputation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedConfidentialGpu {
    /// First verified GPU in canonical order (`gpus[0]`), kept for single-GPU callers.
    pub gpu: VerifiedGpuEvidence,
    /// Every verified GPU in canonical order, sorted by ascending leaf certificate DER.
    pub gpus: Vec<VerifiedGpuEvidence>,
    /// `report_data_v3` that the CPU quote must carry.
    pub report_data_v3: [u8; 64],
}

/// SEV-SNP quote fields accepted by [`verify_sev_snp_quote_pki`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSnpQuote {
    /// Launch measurement from the authenticated report.
    pub measurement: [u8; 48],
    /// Reported TCB bytes from the authenticated report.
    pub reported_tcb: [u8; 8],
}

/// TDX quote fields accepted by [`verify_tdx_quote_pki`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedTdxQuote {
    /// `MRTD` from the authenticated TD report.
    pub mr_td: [u8; 48],
    /// `MRSEAM` from the authenticated TD report.
    pub mr_seam: [u8; 48],
    /// `ISVSVN` of the `TD_QE` that signed the quote.
    pub qe_isv_svn: u16,
}

/// Offline verifier for `confidential-cpu` and `confidential-gpu` evidence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OfflinePkiQuoteVerifier {
    config: OfflinePkiConfig,
}

impl OfflinePkiQuoteVerifier {
    /// Creates a verifier for `confidential-cpu` evidence of the given family.
    ///
    /// # Errors
    /// Returns [`AttestError::InvalidConfig`] when the family's anchors or policy section are absent.
    pub fn for_confidential_cpu(
        config: OfflinePkiConfig,
        family: CpuFamily,
    ) -> Result<Self, AttestError> {
        require_cpu_inputs(&config, family)?;
        Ok(Self { config })
    }

    /// Creates a verifier for `confidential-gpu` evidence of the given CPU family.
    ///
    /// # Errors
    /// Returns [`AttestError::InvalidConfig`] when the GPU root, GPU policy, or the CPU family
    /// inputs are absent.
    pub fn for_confidential_gpu(
        config: OfflinePkiConfig,
        family: CpuFamily,
    ) -> Result<Self, AttestError> {
        require_cpu_inputs(&config, family)?;
        if config.gpu_root_der.is_none() {
            return Err(config_error("confidential-gpu requires --gpu-root-pem"));
        }
        if config.policy.gpu.is_none() {
            return Err(config_error(
                "confidential-gpu requires a gpu policy section",
            ));
        }
        Ok(Self { config })
    }

    /// Returns `true` when CRL revocation was evaluated, `false` for an explicit override.
    #[must_use]
    pub const fn revocation_evaluated(&self) -> bool {
        matches!(self.config.revocation, RevocationPolicy::Crls(_))
    }

    /// Returns the configured [`TeePolicy`].
    #[must_use]
    pub const fn policy(&self) -> &TeePolicy {
        &self.config.policy
    }

    /// Verifies a CPU quote's PKI chain, CRLs, and policy against `report_data`.
    ///
    /// # Errors
    /// Returns [`AttestError`] for any chain, CRL, quote, or policy failure.
    pub fn verify_cpu_quote(
        &self,
        hardware_tee: &str,
        quote: &[u8],
        report_data: &[u8; 64],
        now_unix: u64,
    ) -> Result<(), AttestError> {
        let family = parse_cpu_label(hardware_tee)?;
        self.verify_cpu_leg(family, quote, report_data, now_unix)
    }

    /// Verifies the CPU quote of one family. Shared by the public verifier and the GPU path.
    pub(crate) fn verify_cpu_leg(
        &self,
        family: CpuFamily,
        quote: &[u8],
        report_data: &[u8; 64],
        now_unix: u64,
    ) -> Result<(), AttestError> {
        let now = to_i64(now_unix)?;
        match family {
            CpuFamily::SevSnp => {
                let policy = self.snp_policy()?;
                let ark = self.ark()?;
                verify_sev_snp_quote_pki(
                    quote,
                    report_data,
                    &self.config.amd_cpu_chain_der,
                    ark,
                    &self.config.revocation,
                    policy,
                    now,
                )
                .map(|_| ())
            }
            CpuFamily::Tdx => {
                let policy = self.tdx_policy()?;
                let root = self.intel_root()?;
                let tcb = self.config.tcb.as_ref().ok_or_else(|| {
                    config_error("TDX requires Intel PCS collateral or --accept-unevaluated-tcb")
                })?;
                verify_tdx_quote_pki(
                    quote,
                    report_data,
                    root,
                    &self.config.revocation,
                    tcb,
                    policy,
                    now,
                )
                .map(|_| ())
            }
        }
    }

    /// Verifies GPU SPDM evidence bound to `gpu_nonce` for the expected architecture.
    ///
    /// # Errors
    /// Returns [`AttestError`] for any chain, CRL, SPDM, nonce, architecture, or policy failure.
    pub fn verify_gpu_evidence(
        &self,
        expected_arch: GpuArchitecture,
        evidence: &GpuAttestationEvidenceV1,
        gpu_nonce: &[u8; 32],
        now_unix: u64,
    ) -> Result<VerifiedGpuEvidence, AttestError> {
        if evidence.gpu_architecture != expected_arch {
            return Err(invalid("GPU architecture does not match the CPU label"));
        }
        let policy = self
            .config
            .policy
            .gpu
            .as_ref()
            .ok_or_else(|| config_error("confidential-gpu requires a gpu policy section"))?;
        let root = self
            .config
            .gpu_root_der
            .as_deref()
            .ok_or_else(|| config_error("confidential-gpu requires --gpu-root-pem"))?;
        verify_gpu_evidence_pki(
            evidence,
            gpu_nonce,
            root,
            &self.config.revocation,
            policy,
            to_i64(now_unix)?,
        )
    }

    /// Recomputes the full v3 transcript chain and verifies both GPU and CPU evidence for one GPU.
    ///
    /// # Errors
    /// Returns [`AttestError`] when any recomputed binding or PKI check fails.
    pub fn verify_confidential_gpu(
        &self,
        hardware_tee: &str,
        v2_transcript: &[u8],
        cpu_quote: &[u8],
        evidence: &GpuAttestationEvidenceV1,
        now_unix: u64,
    ) -> Result<VerifiedConfidentialGpu, AttestError> {
        self.verify_confidential_gpus(
            hardware_tee,
            v2_transcript,
            cpu_quote,
            std::slice::from_ref(evidence),
            now_unix,
        )
    }

    /// Verifies a 1..=16 GPU evidence set and the CPU quote that binds all of it.
    ///
    /// The batch must hold exactly `gpu.expected_gpu_count` GPUs. Each entry declares the same
    /// `device_count`. Every GPU must pass the SPDM, chain, and policy checks. Their leaf
    /// certificate serials, leaf keys, leaf DER, and SPDM transcripts must be pairwise distinct.
    ///
    /// # Errors
    /// Returns [`AttestError`] for any count, uniqueness, binding, PKI, or policy failure.
    pub fn verify_confidential_gpus(
        &self,
        hardware_tee: &str,
        v2_transcript: &[u8],
        cpu_quote: &[u8],
        evidences: &[GpuAttestationEvidenceV1],
        now_unix: u64,
    ) -> Result<VerifiedConfidentialGpu, AttestError> {
        let (family, arch) = parse_hardware_tee(hardware_tee)?;
        let arch = arch.ok_or(AttestError::UnsupportedTeeProvider)?;
        let verified = self.verify_gpu_batch(arch, evidences, v2_transcript, now_unix)?;
        self.verify_cpu_leg(family, cpu_quote, &verified.report_data_v3, now_unix)?;
        Ok(verified)
    }

    /// Verifies the GPU half of a batch and derives `report_data_v3`. It does not check the CPU.
    pub(crate) fn verify_gpu_batch(
        &self,
        arch: GpuArchitecture,
        evidences: &[GpuAttestationEvidenceV1],
        v2_transcript: &[u8],
        now_unix: u64,
    ) -> Result<VerifiedConfidentialGpu, AttestError> {
        let expected = self
            .config
            .policy
            .gpu
            .as_ref()
            .map(|gpu| gpu.expected_gpu_count)
            .ok_or_else(|| config_error("confidential-gpu requires a gpu policy section"))?;
        let count = evidences.len();
        if count == 0 || count > usize::from(MAX_GPU_DEVICES) {
            return Err(invalid("GPU batch must hold 1..=16 GPUs"));
        }
        if usize::from(expected) != count {
            return Err(invalid(
                "GPU count does not match the expected_gpu_count policy",
            ));
        }
        let batch_len = u8::try_from(count).map_err(|_| invalid("GPU batch is too large"))?;
        if evidences
            .iter()
            .any(|evidence| evidence.device_count != batch_len)
        {
            return Err(invalid("device_count does not match the GPU batch size"));
        }
        let nonce = derive_gpu_nonce(v2_transcript);
        let mut gpus = evidences
            .iter()
            .map(|evidence| self.verify_gpu_evidence(arch, evidence, &nonce, now_unix))
            .collect::<Result<Vec<_>, _>>()?;
        gpus.sort_by(|a, b| a.leaf_der.cmp(&b.leaf_der));
        check_unique_gpus(&gpus)?;
        let report_data_v3 = bound_report_data(v2_transcript, &gpus)?;
        let first = gpus
            .first()
            .cloned()
            .ok_or_else(|| invalid("GPU batch must not be empty"))?;
        Ok(VerifiedConfidentialGpu {
            gpu: first,
            gpus,
            report_data_v3,
        })
    }

    fn ark(&self) -> Result<&[u8], AttestError> {
        self.config
            .amd_ark_der
            .as_deref()
            .ok_or_else(|| config_error("SEV-SNP requires --amd-ark-pem"))
    }

    fn intel_root(&self) -> Result<&[u8], AttestError> {
        self.config
            .intel_root_der
            .as_deref()
            .ok_or_else(|| config_error("TDX requires --intel-root-pem"))
    }

    fn snp_policy(&self) -> Result<&SnpPolicy, AttestError> {
        self.config
            .policy
            .snp
            .as_ref()
            .ok_or_else(|| config_error("SEV-SNP requires a snp policy section"))
    }

    fn tdx_policy(&self) -> Result<&TdxPolicy, AttestError> {
        self.config
            .policy
            .tdx
            .as_ref()
            .ok_or_else(|| config_error("TDX requires a tdx policy section"))
    }
}

fn require_cpu_inputs(config: &OfflinePkiConfig, family: CpuFamily) -> Result<(), AttestError> {
    match family {
        CpuFamily::SevSnp => {
            if config.amd_ark_der.is_none() || config.amd_cpu_chain_der.is_empty() {
                return Err(config_error(
                    "SEV-SNP requires --amd-ark-pem and --cpu-cert-chain-pem",
                ));
            }
            if config.policy.snp.is_none() {
                return Err(config_error("SEV-SNP requires a snp policy section"));
            }
        }
        CpuFamily::Tdx => {
            if config.intel_root_der.is_none() {
                return Err(config_error("TDX requires --intel-root-pem"));
            }
            if config.policy.tdx.is_none() {
                return Err(config_error("TDX requires a tdx policy section"));
            }
            if config.tcb.is_none() {
                return Err(config_error(
                    "TDX requires Intel PCS collateral or --accept-unevaluated-tcb",
                ));
            }
        }
    }
    Ok(())
}

/// Derives the 32-byte GPU SPDM challenge nonce from the v2 transcript.
#[must_use]
pub fn derive_gpu_nonce(v2_transcript: &[u8]) -> [u8; 32] {
    let v2_digest = ballast_crypto::receipt::sha512_chunks(&[v2_transcript]);
    sha256_array(&build_gpu_nonce_input(&v2_digest))
}

/// Derives `report_data_v3` from the v2 transcript and verified GPU evidence.
///
/// # Errors
/// Returns [`AttestError::Schema`] if an input exceeds the `u32` length prefix.
pub fn gpu_bound_report_data(
    v2_transcript: &[u8],
    gpu: &VerifiedGpuEvidence,
) -> Result<[u8; 64], AttestError> {
    bound_report_data(v2_transcript, std::slice::from_ref(gpu))
}

/// Derives `report_data_v3` for one or more GPUs.
///
/// One GPU uses `build_gpu_binding_input`. Two to sixteen GPUs use `build_gpu_binding_multi_input`
/// over the slice in its given order, so callers must pass the canonical sorted order.
fn bound_report_data(
    v2_transcript: &[u8],
    gpus: &[VerifiedGpuEvidence],
) -> Result<[u8; 64], AttestError> {
    let binding_input = if let [single] = gpus {
        build_gpu_binding_input(&single.spdm_l1_l2, &single.leaf_der)?
    } else {
        let entries: Vec<(&[u8], &[u8])> = gpus
            .iter()
            .map(|gpu| (gpu.spdm_l1_l2.as_slice(), gpu.leaf_der.as_slice()))
            .collect();
        build_gpu_binding_multi_input(&entries)?
    };
    let binding = sha256_array(&binding_input);
    let v3 = build_report_data_v3_transcript(v2_transcript, &binding)?;
    Ok(ballast_crypto::receipt::sha512_chunks(&[&v3]))
}

/// Identity fields of one GPU leaf certificate used for the batch uniqueness check.
struct GpuLeafIdentity {
    issuer: Vec<u8>,
    serial: Vec<u8>,
    spki: Vec<u8>,
}

fn gpu_leaf_identity(leaf_der: &[u8]) -> Result<GpuLeafIdentity, AttestError> {
    let cert = parse_cert(leaf_der)?;
    Ok(GpuLeafIdentity {
        issuer: cert.tbs_certificate.issuer.as_raw().to_vec(),
        serial: cert.raw_serial().to_vec(),
        spki: cert.tbs_certificate.subject_pki.raw.to_vec(),
    })
}

/// Requires every GPU in a batch to have a distinct serial under its issuer, leaf key, leaf
/// certificate, and SPDM transcript.
fn check_unique_gpus(gpus: &[VerifiedGpuEvidence]) -> Result<(), AttestError> {
    let identities = gpus
        .iter()
        .map(|gpu| gpu_leaf_identity(&gpu.leaf_der))
        .collect::<Result<Vec<_>, _>>()?;
    for (idx, (gpu_a, id_a)) in gpus.iter().zip(identities.iter()).enumerate() {
        for (gpu_b, id_b) in gpus
            .iter()
            .zip(identities.iter())
            .skip(idx.saturating_add(1))
        {
            if id_a.issuer == id_b.issuer && id_a.serial == id_b.serial {
                return Err(invalid("duplicate GPU certificate serial under one issuer"));
            }
            if id_a.spki == id_b.spki {
                return Err(invalid("duplicate GPU leaf public key in the batch"));
            }
            if gpu_a.leaf_der == gpu_b.leaf_der {
                return Err(invalid("duplicate GPU leaf certificate in the batch"));
            }
            if gpu_a.spdm_l1_l2 == gpu_b.spdm_l1_l2 {
                return Err(invalid("duplicate GPU SPDM transcript in the batch"));
            }
        }
    }
    Ok(())
}

/// Verifies a role-specific X.509 chain against a trust anchor, CRLs, and the leaf profile.
///
/// `chain` is leaf-first. The anchor is appended unless it is already the last element.
///
/// # Errors
/// Returns [`AttestError::InvalidQuote`] for any parse, profile, signature, validity, or
/// revocation failure.
pub fn verify_x509_chain(
    role: CertRole,
    chain: &[Vec<u8>],
    anchor_der: &[u8],
    revocation: &RevocationPolicy,
    now_unix: u64,
) -> Result<VerifiedRoleKey, AttestError> {
    verify_chain_at(role, chain, anchor_der, revocation, to_i64(now_unix)?)
}

fn verify_chain_at(
    role: CertRole,
    chain: &[Vec<u8>],
    anchor_der: &[u8],
    revocation: &RevocationPolicy,
    now: i64,
) -> Result<VerifiedRoleKey, AttestError> {
    let leaf_der = chain
        .first()
        .ok_or_else(|| invalid("certificate chain is empty"))?;
    let mut path: Vec<&[u8]> = chain.iter().map(Vec::as_slice).collect();
    if path.last() != Some(&anchor_der) {
        path.push(anchor_der);
    }
    if !(2..=MAX_CHAIN_DEPTH).contains(&path.len()) {
        return Err(invalid("certificate chain depth is out of bounds"));
    }
    let certs = path
        .iter()
        .map(|der| parse_cert(der).map(|cert| (*der, cert)))
        .collect::<Result<Vec<_>, _>>()?;
    for (idx, (_, cert)) in certs.iter().enumerate() {
        check_validity(cert, now)?;
        check_cert_profile(cert, idx == 0)?;
    }
    check_path_lengths(&certs)?;
    for pair in certs.windows(2) {
        let [(child_der, child), (_, parent)] = pair else {
            return Err(invalid("certificate chain link is malformed"));
        };
        verify_link(child_der, child, parent)?;
        check_revocation(child, parent, revocation, now)?;
    }
    let (_, leaf) = certs
        .first()
        .ok_or_else(|| invalid("certificate chain is empty"))?;
    let key = &leaf.tbs_certificate.subject_pki;
    if key.algorithm.algorithm.to_id_string() != OID_EC_PUBLIC_KEY {
        return Err(invalid("leaf key is not an EC public key"));
    }
    let public_point = key.subject_public_key.data.to_vec();
    if public_point.len() != role.leaf_point_len() {
        return Err(invalid(
            "leaf key curve does not match the certificate role",
        ));
    }
    if let Some(oid) = role.required_leaf_oid() {
        unique_extension(leaf, oid)?
            .ok_or_else(|| invalid("leaf certificate lacks the role profile extension"))?;
    }
    check_role_subject(role, leaf, path.len())?;
    Ok(VerifiedRoleKey {
        role,
        leaf_der: leaf_der.clone(),
        public_point,
    })
}

/// Returns every subject common name of a certificate as UTF-8 text.
fn common_names(cert: &X509Certificate<'_>) -> Result<Vec<String>, AttestError> {
    cert.tbs_certificate
        .subject
        .iter_common_name()
        .map(|attr| {
            attr.as_str()
                .map(str::to_string)
                .map_err(|_| invalid("subject common name is not UTF-8"))
        })
        .collect()
}

/// Enforces the subject and path rules that distinguish the Intel roles.
///
/// The `IntelTcbSigning` leaf must be signed directly by the anchor (`path_len == 2`), must hold
/// exactly one CN equal to `Intel SGX TCB Signing`, must not carry the PCK extension, and must
/// carry `digitalSignature`. Any leaf with that CN is refused as an `IntelPck` leaf.
fn check_role_subject(
    role: CertRole,
    leaf: &X509Certificate<'_>,
    path_len: usize,
) -> Result<(), AttestError> {
    let names = common_names(leaf)?;
    let has_tcb_cn = names.iter().any(|name| name == pcs::INTEL_TCB_SIGNING_CN);
    match role {
        CertRole::IntelPck => {
            if has_tcb_cn {
                return Err(invalid(
                    "PCK leaf must not carry the Intel TCB Signing subject",
                ));
            }
        }
        CertRole::IntelTcbSigning => {
            if path_len != 2 {
                return Err(invalid(
                    "Intel TCB Signing certificate must be signed directly by the Intel root",
                ));
            }
            let exact_cn = names.len() == 1 && has_tcb_cn;
            if !exact_cn {
                return Err(invalid(
                    "Intel TCB Signing subject must hold exactly one CN 'Intel SGX TCB Signing'",
                ));
            }
            if leaf
                .extensions()
                .iter()
                .any(|ext| ext.oid.to_id_string() == OID_INTEL_SGX_PCK)
            {
                return Err(invalid(
                    "Intel TCB Signing certificate must not carry the PCK extension",
                ));
            }
            let key_usage = leaf
                .key_usage()
                .map_err(|_| invalid("keyUsage does not parse"))?;
            if !key_usage.is_some_and(|ku| ku.value.digital_signature()) {
                return Err(invalid(
                    "Intel TCB Signing certificate lacks digitalSignature",
                ));
            }
        }
        CertRole::AmdVcek | CertRole::NvidiaGpuLeaf => {}
    }
    Ok(())
}

/// Enforces each CA `basicConstraints.pathLenConstraint` from the trust anchor toward the leaf.
///
/// `certs` is leaf-first and ends with the anchor. The limit of a CA counts the non-self-issued
/// certificates between that CA and the leaf, as RFC 5280 section 6.1.4 requires.
fn check_path_lengths(certs: &[(&[u8], X509Certificate<'_>)]) -> Result<(), AttestError> {
    for (idx, (_, cert)) in certs.iter().enumerate().skip(1) {
        let limit = cert
            .basic_constraints()
            .map_err(|_| invalid("basicConstraints does not parse"))?
            .and_then(|bc| bc.value.path_len_constraint);
        let Some(limit) = limit else {
            continue;
        };
        let below = certs
            .get(1..idx)
            .unwrap_or_default()
            .iter()
            .filter(|(_, below)| !is_self_issued(below))
            .count();
        if u32::try_from(below).unwrap_or(u32::MAX) > limit {
            return Err(invalid("certificate chain exceeds a CA pathLenConstraint"));
        }
    }
    Ok(())
}

fn is_self_issued(cert: &X509Certificate<'_>) -> bool {
    cert.tbs_certificate.subject.as_raw() == cert.tbs_certificate.issuer.as_raw()
}

pub(crate) fn parse_cert(der: &[u8]) -> Result<X509Certificate<'_>, AttestError> {
    let (rest, cert) =
        X509Certificate::from_der(der).map_err(|_| invalid("certificate DER does not parse"))?;
    if !rest.is_empty() {
        return Err(invalid("trailing bytes after certificate DER"));
    }
    if cert.tbs_certificate.version != X509Version::V3 {
        return Err(invalid("certificate must be X.509 version 3"));
    }
    Ok(cert)
}

fn check_validity(cert: &X509Certificate<'_>, now: i64) -> Result<(), AttestError> {
    let validity = &cert.tbs_certificate.validity;
    if now < validity.not_before.timestamp() || now > validity.not_after.timestamp() {
        return Err(invalid("certificate is outside its validity window"));
    }
    Ok(())
}

fn check_cert_profile(cert: &X509Certificate<'_>, is_leaf: bool) -> Result<(), AttestError> {
    for ext in cert.extensions() {
        let oid = ext.oid.to_id_string();
        if ext.critical && oid != OID_BASIC_CONSTRAINTS && oid != OID_KEY_USAGE {
            return Err(invalid("certificate has an unknown critical extension"));
        }
    }
    let is_ca = cert
        .basic_constraints()
        .map_err(|_| invalid("basicConstraints does not parse"))?
        .is_some_and(|bc| bc.value.ca);
    let key_usage = cert
        .key_usage()
        .map_err(|_| invalid("keyUsage does not parse"))?;
    if is_leaf {
        if is_ca {
            return Err(invalid("leaf certificate must not be a CA"));
        }
        if key_usage.is_some_and(|ku| !ku.value.digital_signature()) {
            return Err(invalid("leaf keyUsage lacks digitalSignature"));
        }
    } else {
        if !is_ca {
            return Err(invalid("intermediate or root certificate is not a CA"));
        }
        if !key_usage.is_some_and(|ku| ku.value.key_cert_sign()) {
            return Err(invalid("CA keyUsage lacks keyCertSign"));
        }
    }
    Ok(())
}

fn verify_link(
    child_der: &[u8],
    child: &X509Certificate<'_>,
    parent: &X509Certificate<'_>,
) -> Result<(), AttestError> {
    if child.tbs_certificate.issuer.as_raw() != parent.tbs_certificate.subject.as_raw() {
        return Err(invalid(
            "certificate issuer does not match the parent subject",
        ));
    }
    if !same_raw_signature_algorithm(child_der, child.tbs_certificate.as_ref()) {
        return Err(invalid(
            "tbs.signature does not match the outer signature algorithm",
        ));
    }
    verify_signature_value(
        &child.signature_algorithm,
        &parent.tbs_certificate.subject_pki,
        child.tbs_certificate.as_ref(),
        child.signature_value.data.as_ref(),
    )
}

fn check_revocation(
    child: &X509Certificate<'_>,
    parent: &X509Certificate<'_>,
    revocation: &RevocationPolicy,
    now: i64,
) -> Result<(), AttestError> {
    let crls = match revocation {
        RevocationPolicy::Unevaluated => return Ok(()),
        RevocationPolicy::Crls(list) => list,
    };
    let mut covered = false;
    for der in crls {
        let (rest, crl) = CertificateRevocationList::from_der(der)
            .map_err(|_| invalid("CRL DER does not parse"))?;
        if !rest.is_empty() {
            return Err(invalid("trailing bytes after CRL DER"));
        }
        if crl.tbs_cert_list.issuer.as_raw() != parent.tbs_certificate.subject.as_raw() {
            continue;
        }
        verify_crl(der, &crl, parent, now)?;
        covered = true;
        if crl
            .iter_revoked_certificates()
            .any(|revoked| revoked.raw_serial() == child.raw_serial())
        {
            return Err(invalid("certificate is revoked by its issuer CRL"));
        }
    }
    if !covered {
        return Err(invalid("no current CRL covers the certificate issuer"));
    }
    Ok(())
}

/// Verifies one issuer CRL: profile, issuer `cRLSign`, signature, and freshness.
///
/// Delta CRLs, `IssuingDistributionPoint`, and any unhandled critical extension fail closed.
fn verify_crl(
    crl_der: &[u8],
    crl: &CertificateRevocationList<'_>,
    issuer: &X509Certificate<'_>,
    now: i64,
) -> Result<(), AttestError> {
    if !same_raw_signature_algorithm(crl_der, crl.tbs_cert_list.as_ref()) {
        return Err(invalid(
            "CRL tbs signature does not match the outer algorithm",
        ));
    }
    check_crl_profile(crl)?;
    let issuer_ku = issuer
        .key_usage()
        .map_err(|_| invalid("keyUsage does not parse"))?;
    if issuer_ku.is_some_and(|ku| !ku.value.crl_sign()) {
        return Err(invalid("CRL issuer keyUsage lacks cRLSign"));
    }
    verify_signature_value(
        &crl.signature_algorithm,
        &issuer.tbs_certificate.subject_pki,
        crl.tbs_cert_list.as_ref(),
        crl.signature_value.data.as_ref(),
    )?;
    if now < crl.tbs_cert_list.this_update.timestamp() {
        return Err(invalid("CRL thisUpdate is in the future"));
    }
    let next = crl
        .tbs_cert_list
        .next_update
        .ok_or_else(|| invalid("CRL is missing nextUpdate"))?;
    if now > next.timestamp() {
        return Err(invalid("CRL nextUpdate has passed"));
    }
    Ok(())
}

/// Rejects CRL extensions and entry extensions that this verifier does not implement.
fn check_crl_profile(crl: &CertificateRevocationList<'_>) -> Result<(), AttestError> {
    for ext in crl.extensions() {
        let oid = ext.oid.to_id_string();
        if oid == OID_CRL_DELTA_INDICATOR {
            return Err(invalid("delta CRLs are not supported"));
        }
        if oid == OID_ISSUING_DISTRIBUTION_POINT {
            return Err(invalid("CRL IssuingDistributionPoint is not supported"));
        }
        let known = oid == OID_CRL_NUMBER || oid == OID_AUTHORITY_KEY_ID;
        if ext.critical && !known {
            return Err(invalid("CRL has an unhandled critical extension"));
        }
    }
    for revoked in crl.iter_revoked_certificates() {
        if revoked.extensions().iter().any(|ext| ext.critical) {
            return Err(invalid("CRL entry has an unhandled critical extension"));
        }
    }
    Ok(())
}

fn verify_signature_value(
    alg: &AlgorithmIdentifier<'_>,
    issuer_key: &SubjectPublicKeyInfo<'_>,
    message: &[u8],
    signature: &[u8],
) -> Result<(), AttestError> {
    let oid = alg.algorithm.to_id_string();
    let key_oid = issuer_key.algorithm.algorithm.to_id_string();
    let key = issuer_key.subject_public_key.data.as_ref();
    let verifier: &'static dyn VerificationAlgorithm = match oid.as_str() {
        OID_RSASSA_PSS => {
            require_key_oid(&key_oid, OID_RSA_ENCRYPTION)?;
            let params = alg
                .parameters
                .as_ref()
                .ok_or_else(|| invalid("RSASSA-PSS parameters are missing"))?;
            if params.header.tag() != Tag::Sequence || !params.header.is_constructed() {
                return Err(invalid("RSASSA-PSS parameters must be a DER SEQUENCE"));
            }
            if params.data == pss_params_content(PssHash::Sha384).as_slice() {
                &RSA_PSS_2048_8192_SHA384
            } else if params.data == pss_params_content(PssHash::Sha256).as_slice() {
                &RSA_PSS_2048_8192_SHA256
            } else {
                return Err(invalid("RSASSA-PSS parameters are not an allowed profile"));
            }
        }
        OID_SHA384_WITH_RSA | OID_SHA256_WITH_RSA => {
            require_key_oid(&key_oid, OID_RSA_ENCRYPTION)?;
            require_null_params(alg)?;
            if oid == OID_SHA384_WITH_RSA {
                &RSA_PKCS1_2048_8192_SHA384
            } else {
                &RSA_PKCS1_2048_8192_SHA256
            }
        }
        OID_ECDSA_SHA384 => {
            require_key_oid(&key_oid, OID_EC_PUBLIC_KEY)?;
            require_absent_params(alg)?;
            if key.len() != 97 {
                return Err(invalid("ecdsa-with-SHA384 requires a P-384 key"));
            }
            &ECDSA_P384_SHA384_ASN1
        }
        OID_ECDSA_SHA256 => {
            require_key_oid(&key_oid, OID_EC_PUBLIC_KEY)?;
            require_absent_params(alg)?;
            if key.len() != 65 {
                return Err(invalid("ecdsa-with-SHA256 requires a P-256 key"));
            }
            &ECDSA_P256_SHA256_ASN1
        }
        _ => return Err(invalid("signature algorithm is not allowed")),
    };
    UnparsedPublicKey::new(verifier, key)
        .verify(message, signature)
        .map_err(|_| invalid("signature does not verify"))
}

fn require_key_oid(actual: &str, expected: &str) -> Result<(), AttestError> {
    if actual == expected {
        Ok(())
    } else {
        Err(invalid(
            "issuer key type does not match the signature algorithm",
        ))
    }
}

fn require_absent_params(alg: &AlgorithmIdentifier<'_>) -> Result<(), AttestError> {
    if alg.parameters.is_some() {
        return Err(invalid("signature algorithm must not carry parameters"));
    }
    Ok(())
}

/// Requires the universal `NULL` (`05 00`) parameter that RFC 4055 mandates for PKCS#1 v1.5.
fn require_null_params(alg: &AlgorithmIdentifier<'_>) -> Result<(), AttestError> {
    match &alg.parameters {
        Some(p) if p.header.is_universal() && p.header.tag() == Tag::Null && p.data.is_empty() => {
            Ok(())
        }
        _ => Err(invalid("RSA signature parameters must be a DER NULL")),
    }
}

/// Compares the complete DER signature `AlgorithmIdentifier` in the TBS and the outer structure.
fn same_raw_signature_algorithm(der: &[u8], tbs_raw: &[u8]) -> bool {
    match (
        tbs_signature_algorithm_der(tbs_raw),
        outer_signature_algorithm_der(der),
    ) {
        (Some(inner), Some(outer)) => inner == outer,
        _ => false,
    }
}

/// Returns the raw bytes of the signature `AlgorithmIdentifier` inside a TBS structure.
///
/// Skips the optional `[0]` version and the `INTEGER` serial or version that precede it.
fn tbs_signature_algorithm_der(tbs: &[u8]) -> Option<&[u8]> {
    let (tbs_tlv, _) = read_der_tlv(tbs)?;
    if tbs_tlv.tag != 0x30 {
        return None;
    }
    let mut rest = tbs_tlv.content;
    loop {
        let (tlv, next) = read_der_tlv(rest)?;
        match tlv.tag {
            0xa0 | 0x02 => rest = next,
            0x30 => return Some(tlv.whole),
            _ => return None,
        }
    }
}

/// Returns the raw bytes of the outer signature `AlgorithmIdentifier` of a certificate or CRL.
fn outer_signature_algorithm_der(der: &[u8]) -> Option<&[u8]> {
    let (outer, _) = read_der_tlv(der)?;
    if outer.tag != 0x30 {
        return None;
    }
    let (_tbs, rest) = read_der_tlv(outer.content)?;
    let (alg, _) = read_der_tlv(rest)?;
    Some(alg.whole)
}

/// One DER element: its tag, its complete bytes, and its content bytes.
pub(crate) struct DerTlv<'a> {
    pub(crate) tag: u8,
    pub(crate) whole: &'a [u8],
    pub(crate) content: &'a [u8],
}

/// Reads the first DER element of `buf` with a single-byte tag and a definite length.
pub(crate) fn read_der_tlv(buf: &[u8]) -> Option<(DerTlv<'_>, &[u8])> {
    let tag = *buf.first()?;
    let len_byte = *buf.get(1)?;
    let (header_len, content_len) = if len_byte < 0x80 {
        (2usize, usize::from(len_byte))
    } else {
        let width = usize::from(len_byte & 0x7f);
        if width == 0 || width > 4 {
            return None;
        }
        let end = 2usize.checked_add(width)?;
        let mut len = 0usize;
        for byte in buf.get(2..end)? {
            len = len.checked_mul(256)?.checked_add(usize::from(*byte))?;
        }
        (end, len)
    };
    let total = header_len.checked_add(content_len)?;
    let whole = buf.get(..total)?;
    let content = buf.get(header_len..total)?;
    let rest = buf.get(total..)?;
    Some((
        DerTlv {
            tag,
            whole,
            content,
        },
        rest,
    ))
}

#[derive(Debug, Clone, Copy)]
enum PssHash {
    Sha256,
    Sha384,
}

/// Returns the DER content bytes of RSASSA-PSS parameters with MGF1 using the same hash and the
/// salt length equal to the hash length.
fn pss_params_content(hash: PssHash) -> Vec<u8> {
    let (oid_last, salt) = match hash {
        PssHash::Sha256 => (0x01u8, 0x20u8),
        PssHash::Sha384 => (0x02u8, 0x30u8),
    };
    let hash_alg: [u8; 15] = [
        0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, oid_last, 0x05,
        0x00,
    ];
    let mut out = vec![0xa0, 0x0f];
    out.extend_from_slice(&hash_alg);
    out.extend_from_slice(&[
        0xa1, 0x1c, 0x30, 0x1a, 0x06, 0x09, 0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x08,
    ]);
    out.extend_from_slice(&hash_alg);
    out.extend_from_slice(&[0xa2, 0x03, 0x02, 0x01, salt]);
    out
}

/// Verifies an AMD SEV-SNP attestation report with VCEK PKI, `hwID`, TCB OIDs, and `SnpPolicy`.
///
/// # Errors
/// Returns [`AttestError::InvalidQuote`] for any layout, chain, signature, binding, or policy
/// failure.
pub fn verify_sev_snp_quote_pki(
    quote: &[u8],
    report_data: &[u8; 64],
    cpu_chain: &[Vec<u8>],
    ark_der: &[u8],
    revocation: &RevocationPolicy,
    policy: &SnpPolicy,
    now: i64,
) -> Result<VerifiedSnpQuote, AttestError> {
    if quote.len() != SNP_REPORT_LEN {
        return Err(invalid("SEV-SNP report must be exactly 1184 bytes"));
    }
    if !SNP_VERSIONS.contains(&le_u32(quote, 0x00)?) {
        return Err(invalid("SEV-SNP report version is not allowlisted"));
    }
    if le_u32(quote, 0x34)? != 1 {
        return Err(invalid(
            "SEV-SNP signature algorithm must be ECDSA P-384 SHA-384",
        ));
    }
    let flags = le_u32(quote, 0x48)?;
    if flags & SNP_FLAG_MASK_CHIP_KEY != 0 || flags & SNP_FLAG_SIGNING_KEY_MASK != 0 {
        return Err(invalid(
            "SEV-SNP report must be signed by a VCEK without chip-key masking",
        ));
    }
    let zero_ranges = [(0x2D0, 0x2E8), (0x318, 0x4A0)];
    for (start, end) in zero_ranges {
        if slice(quote, start, end)?.iter().any(|b| *b != 0) {
            return Err(invalid("SEV-SNP signature padding is not zero"));
        }
    }
    if slice(quote, 0x50, 0x90)? != report_data.as_slice() {
        return Err(invalid("SEV-SNP report_data does not match the transcript"));
    }

    let vcek = verify_chain_at(CertRole::AmdVcek, cpu_chain, ark_der, revocation, now)?;
    let vcek_cert = parse_cert(&vcek.leaf_der)?;
    let chip_id = slice(quote, 0x1A0, 0x1E0)?;
    let hw_id = unique_extension(&vcek_cert, OID_AMD_HW_ID)?
        .ok_or_else(|| invalid("VCEK hwID extension is missing"))?;
    let hw_id = unwrap_octet_string(hw_id)
        .filter(|value| value.len() == 64)
        .ok_or_else(|| invalid("VCEK hwID must be a 64-byte OCTET STRING"))?;
    if hw_id != chip_id {
        return Err(invalid("VCEK hwID does not match the report chip_id"));
    }
    let tcb = slice(quote, 0x180, 0x188)?;
    check_tcb_oids(&vcek_cert, tcb)?;

    let r_be: Vec<u8> = slice(quote, SNP_SIGNED_END, 0x2D0)?
        .iter()
        .rev()
        .copied()
        .collect();
    let s_be: Vec<u8> = slice(quote, 0x2E8, 0x318)?.iter().rev().copied().collect();
    let signature = [r_be, s_be].concat();
    UnparsedPublicKey::new(&ECDSA_P384_SHA384_FIXED, &vcek.public_point)
        .verify(slice(quote, 0, SNP_SIGNED_END)?, &signature)
        .map_err(|_| invalid("SEV-SNP report signature does not verify"))?;

    // Debug and migration-agent guests are rejected here, whatever the policy booleans say.
    let policy_bits = le_u64(quote, 0x08)?;
    if policy_bits & SNP_POLICY_DEBUG != 0 {
        return Err(invalid("SEV-SNP guest policy has the debug bit set"));
    }
    if policy_bits & SNP_POLICY_MIGRATE_MA != 0 {
        return Err(invalid("SEV-SNP guest policy allows a migration agent"));
    }
    let measurement_slice = slice(quote, 0x90, 0xC0)?;
    if !policy
        .allowed_measurements
        .contains(&hex::encode(measurement_slice))
    {
        return Err(invalid("SEV-SNP measurement is not allowlisted"));
    }
    if let Some(floor) = &policy.min_tcb {
        check_tcb_floor(tcb, *floor)?;
    }

    let measurement = <[u8; 48]>::try_from(measurement_slice)
        .map_err(|_| invalid("SEV-SNP measurement has the wrong length"))?;
    let reported_tcb = <[u8; 8]>::try_from(tcb).map_err(|_| invalid("reported_tcb length"))?;
    Ok(VerifiedSnpQuote {
        measurement,
        reported_tcb,
    })
}

/// Checks the four VCEK TCB component OIDs against the reported TCB bytes.
///
/// AMD encodes each component as a canonical DER `INTEGER` in `0..=255`.
fn check_tcb_oids(cert: &X509Certificate<'_>, tcb: &[u8]) -> Result<(), AttestError> {
    let expected = [
        (OID_AMD_TCB_BOOT_LOADER, 0usize),
        (OID_AMD_TCB_TEE, 1),
        (OID_AMD_TCB_SNP, 6),
        (OID_AMD_TCB_MICROCODE, 7),
    ];
    for (oid, idx) in expected {
        let value = unique_extension(cert, oid)?
            .and_then(parse_der_svn)
            .ok_or_else(|| invalid("VCEK TCB extension is missing or malformed"))?;
        if tcb.get(idx) != Some(&value) {
            return Err(invalid("VCEK TCB does not match the reported TCB"));
        }
    }
    Ok(())
}

/// Decodes a canonical DER `INTEGER` holding a value in `0..=255`, with no extra bytes.
fn parse_der_svn(value: &[u8]) -> Option<u8> {
    match value {
        [0x02, 0x01, v] if *v < 0x80 => Some(*v),
        [0x02, 0x02, 0x00, v] if *v >= 0x80 => Some(*v),
        _ => None,
    }
}

fn check_tcb_floor(tcb: &[u8], floor: SnpTcbFloor) -> Result<(), AttestError> {
    let minimums = [
        (0usize, floor.boot_loader),
        (1, floor.tee),
        (6, floor.snp),
        (7, floor.microcode),
    ];
    for (idx, min) in minimums {
        let actual = tcb
            .get(idx)
            .copied()
            .ok_or_else(|| invalid("reported TCB is truncated"))?;
        if actual < min {
            return Err(invalid("reported TCB is below the policy floor"));
        }
    }
    Ok(())
}

/// Verifies an Intel TDX v4 quote with the embedded PCK chain, QE report, and `TdxPolicy`.
///
/// # Errors
/// Returns [`AttestError::InvalidQuote`] for any layout, chain, signature, binding, or policy
/// failure.
pub fn verify_tdx_quote_pki(
    quote: &[u8],
    report_data: &[u8; 64],
    intel_root_der: &[u8],
    revocation: &RevocationPolicy,
    tcb: &TcbCollateralPolicy,
    policy: &TdxPolicy,
    now: i64,
) -> Result<VerifiedTdxQuote, AttestError> {
    if quote.len() < TDX_QUOTE_HEAD_LEN + 4 {
        return Err(invalid("TDX quote is truncated"));
    }
    if le_u16(quote, 0)? != TDX_VERSION
        || le_u16(quote, 2)? != TDX_ATT_KEY_TYPE_ECDSA_P256
        || le_u32(quote, 4)? != TDX_TEE_TYPE
        || slice(quote, 12, 28)? != INTEL_QE_VENDOR_ID.as_slice()
    {
        return Err(invalid(
            "TDX quote header is not an Intel TDX v4 ECDSA P-256 quote",
        ));
    }
    let sig_data_len = usize::try_from(le_u32(quote, TDX_QUOTE_HEAD_LEN)?)
        .map_err(|_| invalid("TDX signature data length overflow"))?;
    let sig_start = TDX_QUOTE_HEAD_LEN + 4;
    let sig_end = sig_start
        .checked_add(sig_data_len)
        .ok_or_else(|| invalid("TDX signature data length overflow"))?;
    if sig_end != quote.len() {
        return Err(invalid("TDX quote length does not match signature data"));
    }
    let mut sig_data = ByteCursor::new(slice(quote, sig_start, sig_end)?);
    let att_sig = sig_data.take(64)?;
    let att_pub = sig_data.take(64)?;
    if sig_data.u16_le()? != TDX_QE_CERT_TYPE {
        return Err(invalid("TDX quote is missing QE certification data"));
    }
    let qe_len = sig_data.u32_le_usize()?;
    let qe_data = sig_data.take(qe_len)?;
    sig_data.finish()?;

    let mut att_point = Vec::with_capacity(65);
    att_point.push(0x04);
    att_point.extend_from_slice(att_pub);
    UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, &att_point)
        .verify(slice(quote, 0, TDX_QUOTE_HEAD_LEN)?, att_sig)
        .map_err(|_| invalid("TDX attestation key signature does not verify"))?;

    let (qe_report, qe_sig, auth, pck_chain) = split_qe_cert_data(qe_data)?;
    let certs = parse_pem_certificates(pck_chain)?;
    let pck = verify_chain_at(CertRole::IntelPck, &certs, intel_root_der, revocation, now)?;
    UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, &pck.public_point)
        .verify(qe_report, qe_sig)
        .map_err(|_| invalid("TD_QE report signature does not verify"))?;

    let mut binding = Vec::with_capacity(64usize.saturating_add(auth.len()));
    binding.extend_from_slice(att_pub);
    binding.extend_from_slice(auth);
    let expected_qe_data = digest(&SHA256, &binding);
    let qe_report_data = slice(qe_report, 320, 384)?;
    if slice(qe_report_data, 0, 32)? != expected_qe_data.as_ref()
        || slice(qe_report_data, 32, 64)?.iter().any(|b| *b != 0)
    {
        return Err(invalid(
            "TD_QE report_data does not bind the attestation key",
        ));
    }
    check_qe_identity(qe_report, policy)?;

    check_td_report(quote, report_data, policy)?;
    if let TcbCollateralPolicy::EnforcePcs(collateral) = tcb {
        let inputs = QuoteTcbInputs {
            pck: pcs::pck_sgx_extension(&pck.leaf_der)?,
            tee_tcb_svn: fixed::<16>(quote, 48)?,
            mr_signer_seam: fixed::<48>(quote, 112)?,
            seam_attributes: fixed::<8>(quote, 160)?,
        };
        let now_unix = u64::try_from(now).map_err(|_| config_error("clock value out of range"))?;
        let trust = CollateralTrust {
            signing_der: &collateral.tcb_signing_der,
            intel_root_der,
            revocation,
            now_unix,
            allowed_statuses: &policy.allowed_tcb_statuses,
            min_evaluation_data_number: policy.min_tcb_evaluation_data_number,
        };
        pcs::evaluate_tdx_pcs_collateral(
            &collateral.tcb_info_json,
            &collateral.qe_identity_json,
            &trust,
            &inputs,
            qe_report,
        )?;
    }
    Ok(VerifiedTdxQuote {
        mr_td: <[u8; 48]>::try_from(slice(quote, 184, 232)?).map_err(|_| invalid("MRTD length"))?,
        mr_seam: <[u8; 48]>::try_from(slice(quote, 64, 112)?)
            .map_err(|_| invalid("MRSEAM length"))?,
        qe_isv_svn: le_u16(qe_report, 258)?,
    })
}

type QeCertData<'a> = (&'a [u8], &'a [u8], &'a [u8], &'a [u8]);

fn split_qe_cert_data(data: &[u8]) -> Result<QeCertData<'_>, AttestError> {
    let mut cursor = ByteCursor::new(data);
    let qe_report = cursor.take(TDX_QE_REPORT_LEN)?;
    let qe_sig = cursor.take(TDX_QE_SIG_LEN)?;
    let auth_len = usize::from(cursor.u16_le()?);
    let auth = cursor.take(auth_len)?;
    if cursor.u16_le()? != TDX_PCK_CHAIN_CERT_TYPE {
        return Err(invalid("TD_QE certification data must embed a PCK chain"));
    }
    let chain_len = cursor.u32_le_usize()?;
    let chain = cursor.take(chain_len)?;
    cursor.finish()?;
    Ok((qe_report, qe_sig, auth, chain))
}

fn check_qe_identity(qe_report: &[u8], policy: &TdxPolicy) -> Result<(), AttestError> {
    if le_u16(qe_report, 256)? != TDX_QE_PRODUCT_ID {
        return Err(invalid("TD_QE ISVPRODID is not 2"));
    }
    if hex::encode(slice(qe_report, 128, 160)?) != policy.expected_qe_mrsigner {
        return Err(invalid("TD_QE MRSIGNER is not the expected Intel signer"));
    }
    if slice(qe_report, 48, 64)?
        .first()
        .is_some_and(|b| b & 0x02 != 0)
    {
        return Err(invalid("TD_QE has the DEBUG attribute set"));
    }
    if le_u16(qe_report, 258)? < policy.min_qe_isvsvn {
        return Err(invalid("TD_QE ISVSVN is below the policy minimum"));
    }
    Ok(())
}

fn check_td_report(
    quote: &[u8],
    report_data: &[u8; 64],
    policy: &TdxPolicy,
) -> Result<(), AttestError> {
    if slice(quote, 568, 632)? != report_data.as_slice() {
        return Err(invalid("TDX report_data does not match the transcript"));
    }
    if slice(quote, 168, 176)?
        .first()
        .is_some_and(|b| b & 0x01 != 0)
    {
        return Err(invalid("TD attributes have the DEBUG bit set"));
    }
    if !policy
        .allowed_mr_td
        .contains(&hex::encode(slice(quote, 184, 232)?))
    {
        return Err(invalid("MRTD is not allowlisted"));
    }
    if !policy
        .allowed_mr_seam
        .contains(&hex::encode(slice(quote, 64, 112)?))
    {
        return Err(invalid("MRSEAM is not allowlisted"));
    }
    let rtmr_ranges = [
        (376usize, &policy.allowed_rtmr0),
        (424, &policy.allowed_rtmr1),
        (472, &policy.allowed_rtmr2),
        (520, &policy.allowed_rtmr3),
    ];
    for (start, allowed) in rtmr_ranges {
        if let Some(values) = allowed {
            let rtmr = hex::encode(slice(quote, start, start.saturating_add(48))?);
            if !values.contains(&rtmr) {
                return Err(invalid("RTMR is not allowlisted"));
            }
        }
    }
    Ok(())
}

/// Verifies NVIDIA GPU SPDM 1.2 evidence: chain, CRLs, `M_sign`, claims, nonce, and policy.
///
/// # Errors
/// Returns [`AttestError`] for any schema, chain, SPDM, nonce, claim, or policy failure.
pub fn verify_gpu_evidence_pki(
    evidence: &GpuAttestationEvidenceV1,
    nonce: &[u8; 32],
    gpu_root_der: &[u8],
    revocation: &RevocationPolicy,
    policy: &GpuPolicy,
    now: i64,
) -> Result<VerifiedGpuEvidence, AttestError> {
    evidence.validate()?;
    let request = STANDARD
        .decode(&evidence.spdm_request_base64)
        .map_err(|_| invalid("SPDM request is not base64"))?;
    let response = STANDARD
        .decode(&evidence.spdm_response_base64)
        .map_err(|_| invalid("SPDM response is not base64"))?;
    let certs = parse_pem_certificates(evidence.cert_chain_pem.as_bytes())?;
    let leaf = verify_chain_at(
        CertRole::NvidiaGpuLeaf,
        &certs,
        gpu_root_der,
        revocation,
        now,
    )?;
    spdm::verify_measurements_signature(&leaf.public_point, &request, &response)?;
    let body_len = response
        .len()
        .checked_sub(spdm::SIGNATURE_LEN)
        .ok_or_else(|| invalid("SPDM response is shorter than its signature"))?;
    let body = response
        .get(..body_len)
        .ok_or_else(|| invalid("SPDM response split out of bounds"))?;
    let claims = spdm::parse_measurements_claims(&request, body, nonce)?;
    if claims.gpu_architecture != evidence.gpu_architecture {
        return Err(invalid("SPDM GPU_ARCH does not match gpu_architecture"));
    }
    if !claims.cc_mode_on {
        return Err(invalid("GPU confidential computing mode is not On"));
    }
    if !policy
        .allowed_measurements
        .contains(&hex::encode(claims.measurements_sha256))
    {
        return Err(invalid("GPU measurement is not allowlisted"));
    }
    if let Some(min) = &policy.min_driver_version {
        let floor = parse_dotted_version(min).ok_or_else(|| invalid("driver floor is invalid"))?;
        let actual = parse_dotted_version(&claims.driver_version)
            .ok_or_else(|| invalid("GPU driver version is not dotted decimal"))?;
        if actual < floor {
            return Err(invalid("GPU driver version is below the policy floor"));
        }
    }
    let spdm_l1_l2 = [request, response].concat();
    Ok(VerifiedGpuEvidence {
        gpu_architecture: claims.gpu_architecture,
        measurements_sha256: claims.measurements_sha256,
        driver_version: claims.driver_version,
        leaf_der: leaf.leaf_der,
        spdm_l1_l2,
    })
}

/// Returns the value of the single extension `oid`, `None` if absent, or an error if repeated.
pub(crate) fn unique_extension<'a>(
    cert: &X509Certificate<'a>,
    oid: &str,
) -> Result<Option<&'a [u8]>, AttestError> {
    select_unique(
        cert.extensions()
            .iter()
            .map(|ext| (ext.oid.to_id_string(), ext.value)),
        oid,
    )
}

/// Selects the single value whose OID equals `oid`, rejecting any repeated OID.
fn select_unique<'a>(
    items: impl IntoIterator<Item = (String, &'a [u8])>,
    oid: &str,
) -> Result<Option<&'a [u8]>, AttestError> {
    let mut found = None;
    for (item_oid, value) in items {
        if item_oid == oid {
            if found.is_some() {
                return Err(invalid("duplicate certificate extension"));
            }
            found = Some(value);
        }
    }
    Ok(found)
}

fn unwrap_octet_string(value: &[u8]) -> Option<&[u8]> {
    match value {
        [0x04, len, body @ ..] if *len < 0x80 && usize::from(*len) == body.len() => Some(body),
        _ => None,
    }
}

fn sha256_array(data: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(digest(&SHA256, data).as_ref());
    out
}

fn to_i64(now_unix: u64) -> Result<i64, AttestError> {
    i64::try_from(now_unix).map_err(|_| config_error("clock value out of range"))
}

fn slice(buf: &[u8], start: usize, end: usize) -> Result<&[u8], AttestError> {
    buf.get(start..end)
        .ok_or_else(|| invalid("quote is truncated"))
}

fn fixed<const N: usize>(buf: &[u8], start: usize) -> Result<[u8; N], AttestError> {
    let end = start
        .checked_add(N)
        .ok_or_else(|| invalid("quote is truncated"))?;
    <[u8; N]>::try_from(slice(buf, start, end)?).map_err(|_| invalid("quote is truncated"))
}

fn le_u16(buf: &[u8], start: usize) -> Result<u16, AttestError> {
    match slice(buf, start, start.saturating_add(2))? {
        [a, b] => Ok(u16::from_le_bytes([*a, *b])),
        _ => Err(invalid("quote is truncated")),
    }
}

fn le_u32(buf: &[u8], start: usize) -> Result<u32, AttestError> {
    let bytes = <[u8; 4]>::try_from(slice(buf, start, start.saturating_add(4))?)
        .map_err(|_| invalid("quote is truncated"))?;
    Ok(u32::from_le_bytes(bytes))
}

fn le_u64(buf: &[u8], start: usize) -> Result<u64, AttestError> {
    let bytes = <[u8; 8]>::try_from(slice(buf, start, start.saturating_add(8))?)
        .map_err(|_| invalid("quote is truncated"))?;
    Ok(u64::from_le_bytes(bytes))
}

/// Bounds-checked little-endian cursor used for TDX certification data.
struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], AttestError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| invalid("TDX field length overflow"))?;
        let out = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| invalid("TDX field is truncated"))?;
        self.pos = end;
        Ok(out)
    }

    fn u16_le(&mut self) -> Result<u16, AttestError> {
        match self.take(2)? {
            [a, b] => Ok(u16::from_le_bytes([*a, *b])),
            _ => Err(invalid("TDX field is truncated")),
        }
    }

    fn u32_le_usize(&mut self) -> Result<usize, AttestError> {
        let bytes =
            <[u8; 4]>::try_from(self.take(4)?).map_err(|_| invalid("TDX field is truncated"))?;
        usize::try_from(u32::from_le_bytes(bytes)).map_err(|_| invalid("TDX length overflow"))
    }

    fn finish(&self) -> Result<(), AttestError> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(invalid("trailing bytes in TDX certification data"))
        }
    }
}

fn invalid(reason: &str) -> AttestError {
    AttestError::InvalidQuote(reason.to_string())
}

fn config_error(reason: &str) -> AttestError {
    AttestError::InvalidConfig(reason.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{
        crl_pem, fixture_bytes, golden_gpu_record_sha256, golden_policy, golden_snp_measurement,
        golden_snp_report_data, golden_tdx_report_data, gpu_chain_pem, gpu_evidence, leaf_point,
        pem_chain, pem_der, signing_key, snp_report, tdx_quote, SnpSpec, TdxSpec, GOLDEN_MR_SEAM,
        GOLDEN_MR_TD, GOLDEN_QE_MRSIGNER, TEST_NOW,
    };
    use aws_lc_rs::signature::{ECDSA_P256_SHA256_FIXED_SIGNING, ECDSA_P384_SHA384_FIXED_SIGNING};
    use ballast_core::schema::GpuArchitecture;

    fn now() -> i64 {
        i64::try_from(TEST_NOW).unwrap_or_default()
    }

    fn reason<T: std::fmt::Debug>(result: Result<T, AttestError>) -> String {
        match result {
            Ok(value) => format!("OK: {value:?}"),
            Err(AttestError::InvalidQuote(msg) | AttestError::InvalidConfig(msg)) => msg,
            Err(other) => format!("{other:?}"),
        }
    }

    fn crl(name: &str) -> Vec<u8> {
        parse_pem_crls(&fixture_bytes(name))
            .ok()
            .and_then(|mut list| list.pop())
            .unwrap_or_default()
    }

    fn crls(names: &[&str]) -> RevocationPolicy {
        RevocationPolicy::Crls(names.iter().map(|name| crl(name)).collect())
    }

    fn amd_chain() -> Vec<Vec<u8>> {
        pem_chain(&["amd-vcek-cert.pem", "amd-ask-cert.pem"])
    }

    fn amd_crls() -> RevocationPolicy {
        crls(&["amd-ark.crl.pem", "amd-ask.crl.pem"])
    }

    fn nvidia_chain() -> Vec<Vec<u8>> {
        pem_chain(&["nvidia-leaf-cert.pem", "nvidia-intermediate-cert.pem"])
    }

    fn nvidia_crls() -> RevocationPolicy {
        crls(&["nvidia-root.crl.pem", "nvidia-intermediate.crl.pem"])
    }

    fn intel_chain() -> Vec<Vec<u8>> {
        pem_chain(&["intel-pck-cert.pem", "intel-platform-cert.pem"])
    }

    fn intel_crls() -> RevocationPolicy {
        crls(&["intel-root.crl.pem", "intel-platform.crl.pem"])
    }

    fn gpu_policy() -> GpuPolicy {
        golden_policy().gpu.unwrap_or(GpuPolicy {
            allowed_measurements: Vec::new(),
            min_driver_version: None,
            expected_gpu_count: 1,
        })
    }

    fn snp_policy() -> SnpPolicy {
        golden_policy().snp.unwrap_or(SnpPolicy {
            allowed_measurements: Vec::new(),
            require_no_debug: true,
            require_no_migrate_ma: true,
            min_tcb: None,
        })
    }

    fn tdx_policy() -> TdxPolicy {
        golden_policy().tdx.unwrap_or(TdxPolicy {
            allowed_mr_td: Vec::new(),
            allowed_mr_seam: Vec::new(),
            allowed_rtmr0: None,
            allowed_rtmr1: None,
            allowed_rtmr2: None,
            allowed_rtmr3: None,
            require_no_debug: true,
            expected_qe_mrsigner: String::new(),
            min_qe_isvsvn: 0,
            allowed_tcb_statuses: vec!["UpToDate".to_string()],
            min_tcb_evaluation_data_number: None,
        })
    }

    fn replace_last(der: &[u8], pattern: &[u8], replacement: &[u8]) -> Vec<u8> {
        let mut out = der.to_vec();
        let found = der.windows(pattern.len()).rposition(|w| w == pattern);
        if let Some(pos) = found {
            out.splice(
                pos..pos.saturating_add(pattern.len()),
                replacement.iter().copied(),
            );
        }
        out
    }

    fn flip_last_byte(mut bytes: Vec<u8>) -> Vec<u8> {
        if let Some(last) = bytes.last_mut() {
            *last ^= 0x01;
        }
        bytes
    }

    // ---- strict PEM ----

    #[test]
    fn strict_pem_parses_fixture_certificates_and_crls() {
        assert_eq!(
            parse_pem_certificates(&fixture_bytes("amd-ask-cert.pem")).map(|v| v.len()),
            Ok(1)
        );
        assert_eq!(
            parse_pem_crls(&fixture_bytes("amd-ask.crl.pem")).map(|v| v.len()),
            Ok(1)
        );
        assert!(parse_pem_certificates(&fixture_bytes("amd-ask.crl.pem")).is_err());
    }

    #[test]
    fn strict_pem_rejects_malformed_inputs() {
        let good = fixture_bytes("amd-ask-cert.pem");
        let text = String::from_utf8_lossy(&good).to_string();
        let end_line = "-----END CERTIFICATE-----";
        let cases = [
            ("trailing text", format!("{text}junk\n")),
            ("no final newline", text.trim_end().to_string()),
            ("crlf endings", text.replace('\n', "\r\n")),
            ("bad base64", text.replacen('A', "!", 1)),
            ("missing end", text.replace(end_line, "")),
            ("blank body line", text.replacen('\n', "\n\n", 2)),
            ("wrong label", text.replace("CERTIFICATE", "PRIVATE KEY")),
        ];
        for (name, input) in cases {
            assert!(
                parse_pem_certificates(input.as_bytes()).is_err(),
                "case {name} must be rejected"
            );
        }
    }

    // ---- X.509 chains ----

    #[test]
    fn amd_intel_and_nvidia_chains_verify_with_role_profiles() {
        let amd = verify_chain_at(
            CertRole::AmdVcek,
            &amd_chain(),
            &pem_der("amd-ark-cert.pem"),
            &amd_crls(),
            now(),
        );
        assert!(amd.is_ok(), "{}", reason(amd));
        let intel = verify_chain_at(
            CertRole::IntelPck,
            &intel_chain(),
            &pem_der("intel-root-cert.pem"),
            &intel_crls(),
            now(),
        );
        assert!(intel.is_ok(), "{}", reason(intel));
        let nvidia = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &nvidia_chain(),
            &pem_der("nvidia-root-cert.pem"),
            &nvidia_crls(),
            now(),
        );
        assert!(nvidia.is_ok(), "{}", reason(nvidia));
    }

    #[test]
    fn chain_including_its_anchor_verifies() {
        let mut chain = intel_chain();
        chain.push(pem_der("intel-root-cert.pem"));
        let result = verify_chain_at(
            CertRole::IntelPck,
            &chain,
            &pem_der("intel-root-cert.pem"),
            &intel_crls(),
            now(),
        );
        assert!(result.is_ok(), "{}", reason(result));
    }

    #[test]
    fn trailing_der_bytes_are_rejected() {
        let mut chain = nvidia_chain();
        if let Some(leaf) = chain.first_mut() {
            leaf.push(0x00);
        }
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &chain,
            &pem_der("nvidia-root-cert.pem"),
            &nvidia_crls(),
            now(),
        );
        assert!(reason(result).contains("trailing bytes"));
    }

    #[test]
    fn tbs_signature_must_match_outer_algorithm() {
        let ecdsa_sha384 = [0x06u8, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x03];
        let ecdsa_sha256 = [0x06u8, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02];
        let leaf = replace_last(
            &pem_der("nvidia-leaf-cert.pem"),
            &ecdsa_sha384,
            &ecdsa_sha256,
        );
        let chain = vec![leaf, pem_der("nvidia-intermediate-cert.pem")];
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &chain,
            &pem_der("nvidia-root-cert.pem"),
            &nvidia_crls(),
            now(),
        );
        assert!(reason(result).contains("tbs.signature"));
    }

    #[test]
    fn unknown_critical_extension_is_rejected() {
        let chain = vec![
            pem_der("nvidia-leaf-critical-unknown-cert.pem"),
            pem_der("nvidia-intermediate-cert.pem"),
        ];
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &chain,
            &pem_der("nvidia-root-cert.pem"),
            &nvidia_crls(),
            now(),
        );
        assert!(reason(result).contains("unknown critical extension"));
    }

    #[test]
    fn rsassa_pss_salt_mismatch_is_rejected() {
        let chain = vec![
            pem_der("amd-vcek-wrong-pss-salt-cert.pem"),
            pem_der("amd-ask-cert.pem"),
        ];
        let result = verify_chain_at(
            CertRole::AmdVcek,
            &chain,
            &pem_der("amd-ark-cert.pem"),
            &amd_crls(),
            now(),
        );
        assert!(reason(result).contains("allowed profile"));
    }

    #[test]
    fn untrusted_self_signed_root_is_rejected() {
        let other = pem_der("other-root-cert.pem");
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &nvidia_chain(),
            &other,
            &nvidia_crls(),
            now(),
        );
        assert!(reason(result).contains("issuer does not match"));
        let forged_chain = [nvidia_chain(), vec![other]].concat();
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &forged_chain,
            &pem_der("nvidia-root-cert.pem"),
            &nvidia_crls(),
            now(),
        );
        assert!(reason(result).contains("issuer does not match"));
    }

    #[test]
    fn non_ca_intermediate_is_rejected() {
        let chain = vec![
            pem_der("nvidia-leaf-via-noca-cert.pem"),
            pem_der("nvidia-intermediate-noca-cert.pem"),
        ];
        let crl_set = crls(&["nvidia-root.crl.pem"]);
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &chain,
            &pem_der("nvidia-root-cert.pem"),
            &crl_set,
            now(),
        );
        assert!(reason(result).contains("not a CA"));
    }

    #[test]
    fn expired_leaf_is_rejected() {
        let chain = vec![
            pem_der("nvidia-leaf-expired-cert.pem"),
            pem_der("nvidia-intermediate-cert.pem"),
        ];
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &chain,
            &pem_der("nvidia-root-cert.pem"),
            &nvidia_crls(),
            now(),
        );
        assert!(reason(result).contains("validity window"));
    }

    #[test]
    fn leaf_that_is_a_ca_is_rejected() {
        let chain = vec![pem_der("nvidia-intermediate-cert.pem")];
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &chain,
            &pem_der("nvidia-root-cert.pem"),
            &crls(&["nvidia-root.crl.pem"]),
            now(),
        );
        assert!(reason(result).contains("must not be a CA"));
    }

    #[test]
    fn role_key_curve_must_match_the_role() {
        let result = verify_chain_at(
            CertRole::IntelPck,
            &nvidia_chain(),
            &pem_der("nvidia-root-cert.pem"),
            &nvidia_crls(),
            now(),
        );
        assert!(reason(result).contains("does not match the certificate role"));
    }

    #[test]
    fn chain_depth_is_bounded() {
        let root = pem_der("nvidia-root-cert.pem");
        let chain = vec![
            pem_der("nvidia-leaf-cert.pem"),
            pem_der("nvidia-intermediate-cert.pem"),
            root.clone(),
            root.clone(),
            root.clone(),
        ];
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &chain,
            &root,
            &nvidia_crls(),
            now(),
        );
        assert!(reason(result).contains("depth"));
        let empty: Vec<Vec<u8>> = Vec::new();
        assert!(verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &empty,
            &root,
            &nvidia_crls(),
            now()
        )
        .is_err());
    }

    // ---- CRLs ----

    #[test]
    fn revoked_leaf_is_rejected_by_issuer_crl() {
        let policy = crls(&[
            "nvidia-root.crl.pem",
            "nvidia-intermediate-revoked-leaf.crl.pem",
        ]);
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &nvidia_chain(),
            &pem_der("nvidia-root-cert.pem"),
            &policy,
            now(),
        );
        assert!(reason(result).contains("revoked"));
        let vcek = verify_chain_at(
            CertRole::AmdVcek,
            &amd_chain(),
            &pem_der("amd-ark-cert.pem"),
            &crls(&["amd-ark.crl.pem", "amd-ask-revoked-vcek.crl.pem"]),
            now(),
        );
        assert!(reason(vcek).contains("revoked"));
    }

    #[test]
    fn expired_crl_is_rejected() {
        let policy = crls(&["nvidia-root.crl.pem", "nvidia-intermediate-expired.crl.pem"]);
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &nvidia_chain(),
            &pem_der("nvidia-root-cert.pem"),
            &policy,
            now(),
        );
        assert!(reason(result).contains("nextUpdate"));
    }

    #[test]
    fn future_crl_is_rejected() {
        let policy = crls(&["amd-ark.crl.pem", "amd-ask-future.crl.pem"]);
        let result = verify_chain_at(
            CertRole::AmdVcek,
            &amd_chain(),
            &pem_der("amd-ark-cert.pem"),
            &policy,
            now(),
        );
        assert!(reason(result).contains("thisUpdate"));
    }

    #[test]
    fn missing_crl_coverage_is_rejected() {
        let only_root = crls(&["nvidia-root.crl.pem"]);
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &nvidia_chain(),
            &pem_der("nvidia-root-cert.pem"),
            &only_root,
            now(),
        );
        assert!(reason(result).contains("no current CRL covers"));
        let empty = RevocationPolicy::Crls(Vec::new());
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &nvidia_chain(),
            &pem_der("nvidia-root-cert.pem"),
            &empty,
            now(),
        );
        assert!(reason(result).contains("no current CRL covers"));
    }

    #[test]
    fn tampered_crl_signature_is_rejected() {
        let policy = RevocationPolicy::Crls(vec![
            crl("nvidia-root.crl.pem"),
            flip_last_byte(crl("nvidia-intermediate.crl.pem")),
        ]);
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &nvidia_chain(),
            &pem_der("nvidia-root-cert.pem"),
            &policy,
            now(),
        );
        assert!(reason(result).contains("signature does not verify"));
    }

    #[test]
    fn unevaluated_revocation_skips_crl_checks_only_when_explicit() {
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &nvidia_chain(),
            &pem_der("nvidia-root-cert.pem"),
            &RevocationPolicy::Unevaluated,
            now(),
        );
        assert!(result.is_ok(), "{}", reason(result));
        let bad = OfflinePkiConfig::from_pem(
            PemInputs {
                gpu_root_pem: Some(&fixture_bytes("nvidia-root-cert.pem")),
                ..PemInputs::default()
            },
            golden_policy(),
        );
        assert!(bad.is_err());
        let ok = OfflinePkiConfig::from_pem(
            PemInputs {
                gpu_root_pem: Some(&fixture_bytes("nvidia-root-cert.pem")),
                accept_unevaluated_revocation: true,
                ..PemInputs::default()
            },
            golden_policy(),
        );
        assert!(ok.is_ok());
    }

    // ---- policy ----

    #[test]
    fn golden_policy_validates_and_rejects_weak_forms() -> Result<(), AttestError> {
        let policy = golden_policy();
        policy.validate()?;

        let mut empty = policy.clone();
        if let Some(snp) = empty.snp.as_mut() {
            snp.allowed_measurements.clear();
        }
        assert!(empty.validate().is_err());

        let mut upper = policy.clone();
        if let Some(snp) = upper.snp.as_mut() {
            snp.allowed_measurements = vec![hex::encode_upper(golden_snp_measurement())];
        }
        assert!(upper.validate().is_err());

        let mut debug_allowed = policy.clone();
        if let Some(snp) = debug_allowed.snp.as_mut() {
            snp.require_no_debug = false;
        }
        assert!(debug_allowed.validate().is_err());

        let mut bad_driver = policy.clone();
        if let Some(gpu) = bad_driver.gpu.as_mut() {
            gpu.min_driver_version = Some("535.x".to_string());
        }
        assert!(bad_driver.validate().is_err());
        Ok(())
    }

    #[test]
    fn policy_rejects_unknown_fields() {
        let mut value: serde_json::Value =
            serde_json::from_slice(&fixture_bytes("tee-policy-golden.json")).unwrap_or_default();
        if let Some(map) = value.as_object_mut() {
            map.insert("unexpected".to_string(), serde_json::json!(true));
        }
        let parsed: Result<TeePolicy, _> = serde_json::from_value(value);
        assert!(parsed.is_err());
    }

    #[test]
    fn bundle_freshness_is_bounded() -> Result<(), AttestError> {
        let policy = golden_policy();
        check_bundle_freshness(TEST_NOW, TEST_NOW, &policy)?;
        assert!(check_bundle_freshness(TEST_NOW + 1, TEST_NOW, &policy).is_err());
        assert!(check_bundle_freshness(TEST_NOW - 301, TEST_NOW, &policy).is_err());
        Ok(())
    }

    // ---- AMD SEV-SNP ----

    fn snp_check(
        report: &[u8],
        report_data: &[u8; 64],
        policy: &SnpPolicy,
        chain: &[Vec<u8>],
    ) -> String {
        reason(verify_sev_snp_quote_pki(
            report,
            report_data,
            chain,
            &pem_der("amd-ark-cert.pem"),
            &amd_crls(),
            policy,
            now(),
        ))
    }

    fn vcek_key() -> aws_lc_rs::signature::EcdsaKeyPair {
        signing_key("amd-vcek-key.der", &ECDSA_P384_SHA384_FIXED_SIGNING).unwrap_or_else(|| {
            signing_key("missing", &ECDSA_P384_SHA384_FIXED_SIGNING)
                .unwrap_or_else(|| unreachable_key())
        })
    }

    fn unreachable_key() -> ! {
        panic_free_abort()
    }

    fn panic_free_abort() -> ! {
        loop {
            std::thread::park();
        }
    }

    #[test]
    fn sev_snp_golden_fixture_verifies_with_vcek_pki() -> Result<(), AttestError> {
        let report = fixture_bytes("amd-snp-golden.bin");
        let verified = verify_sev_snp_quote_pki(
            &report,
            &golden_snp_report_data(),
            &amd_chain(),
            &pem_der("amd-ark-cert.pem"),
            &amd_crls(),
            &snp_policy(),
            now(),
        )?;
        assert_eq!(verified.measurement, golden_snp_measurement());
        assert_eq!(verified.reported_tcb, crate::test_support::GOLDEN_TCB);
        Ok(())
    }

    #[test]
    fn sev_snp_builder_rejects_each_forbidden_field() {
        let chain = amd_chain();
        let base = SnpSpec::golden(golden_snp_report_data());
        let key = vcek_key();
        let rd = golden_snp_report_data();
        let policy = snp_policy();

        let ok = snp_check(&snp_report(&base, &key), &rd, &policy, &chain);
        assert!(ok.starts_with("OK"), "{ok}");

        let mut debug = base.clone();
        debug.policy_bits |= 1 << 19;
        assert!(snp_check(&snp_report(&debug, &key), &rd, &policy, &chain).contains("debug bit"));

        let mut migrate = base.clone();
        migrate.policy_bits |= 1 << 18;
        assert!(snp_check(&snp_report(&migrate, &key), &rd, &policy, &chain)
            .contains("migration agent"));

        let mut version = base.clone();
        version.version = 1;
        assert!(snp_check(&snp_report(&version, &key), &rd, &policy, &chain).contains("version"));

        let mut vlek = base.clone();
        vlek.flags = 1 << 2;
        assert!(snp_check(&snp_report(&vlek, &key), &rd, &policy, &chain).contains("VCEK"));

        let mut masked = base.clone();
        masked.flags = 1 << 1;
        assert!(snp_check(&snp_report(&masked, &key), &rd, &policy, &chain).contains("VCEK"));

        let mut tcb = base.clone();
        tcb.tcb[6] = 9;
        assert!(snp_check(&snp_report(&tcb, &key), &rd, &policy, &chain).contains("reported TCB"));

        let mut floor = policy.clone();
        floor.min_tcb = Some(SnpTcbFloor {
            boot_loader: 4,
            tee: 1,
            snp: 9,
            microcode: 0x49,
        });
        assert!(snp_check(&snp_report(&base, &key), &rd, &floor, &chain).contains("policy floor"));

        let mut measurement = base.clone();
        measurement.measurement = [0u8; 48];
        assert!(
            snp_check(&snp_report(&measurement, &key), &rd, &policy, &chain)
                .contains("allowlisted")
        );

        let mut chip = base.clone();
        chip.chip_id = [0u8; 64];
        assert!(snp_check(&snp_report(&chip, &key), &rd, &policy, &chain).contains("hwID"));

        assert!(
            snp_check(&snp_report(&base, &key), &[0u8; 64], &policy, &chain)
                .contains("report_data")
        );
        assert!(snp_check(
            &snp_report(&base, &key),
            &rd,
            &policy,
            &[
                pem_der("amd-vcek-wrong-pss-salt-cert.pem"),
                pem_der("amd-ask-cert.pem")
            ]
        )
        .contains("allowed profile"));
    }

    #[test]
    fn sev_snp_rejects_layout_and_signature_tampering() {
        let chain = amd_chain();
        let rd = golden_snp_report_data();
        let policy = snp_policy();
        let report = fixture_bytes("amd-snp-golden.bin");
        assert!(
            snp_check(report.get(..1183).unwrap_or_default(), &rd, &policy, &chain)
                .contains("1184 bytes")
        );
        let mut padded = report.clone();
        if let Some(byte) = padded.get_mut(0x2D0) {
            *byte = 1;
        }
        assert!(snp_check(&padded, &rd, &policy, &chain).contains("padding"));
        let mut signed = report.clone();
        if let Some(byte) = signed.get_mut(0x10) {
            *byte ^= 0x01;
        }
        assert!(snp_check(&signed, &rd, &policy, &chain).contains("signature does not verify"));
    }

    // ---- Intel TDX ----

    fn pck_key() -> Option<aws_lc_rs::signature::EcdsaKeyPair> {
        signing_key("intel-pck-key.der", &ECDSA_P256_SHA256_FIXED_SIGNING)
    }

    fn tdx_chain_pem() -> Vec<u8> {
        [
            fixture_bytes("intel-pck-cert.pem"),
            fixture_bytes("intel-platform-cert.pem"),
            fixture_bytes("intel-root-cert.pem"),
        ]
        .concat()
    }

    fn tdx_check(quote: &[u8], rd: &[u8; 64], policy: &TdxPolicy) -> String {
        reason(verify_tdx_quote_pki(
            quote,
            rd,
            &pem_der("intel-root-cert.pem"),
            &intel_crls(),
            &TcbCollateralPolicy::AcceptUnevaluated,
            policy,
            now(),
        ))
    }

    #[test]
    fn tdx_golden_fixture_verifies_with_intel_pki() -> Result<(), AttestError> {
        let quote = fixture_bytes("tdx-golden.bin");
        let verified = verify_tdx_quote_pki(
            &quote,
            &golden_tdx_report_data(),
            &pem_der("intel-root-cert.pem"),
            &intel_crls(),
            &TcbCollateralPolicy::AcceptUnevaluated,
            &tdx_policy(),
            now(),
        )?;
        assert_eq!(verified.mr_td, GOLDEN_MR_TD);
        assert_eq!(verified.mr_seam, GOLDEN_MR_SEAM);
        assert_eq!(verified.qe_isv_svn, 3);
        Ok(())
    }

    #[test]
    fn tdx_builder_rejects_each_forbidden_field() -> Result<(), AttestError> {
        let pck = pck_key().ok_or_else(|| AttestError::InvalidConfig("pck key".to_string()))?;
        let rd = golden_tdx_report_data();
        let policy = tdx_policy();
        let spec = TdxSpec::golden(rd);
        let good = tdx_quote(&spec, &pck, &tdx_chain_pem());
        assert!(tdx_check(&good, &rd, &policy).starts_with("OK"));

        let mut prod = spec.clone();
        prod.qe_prod_id = 1;
        assert!(
            tdx_check(&tdx_quote(&prod, &pck, &tdx_chain_pem()), &rd, &policy)
                .contains("ISVPRODID")
        );

        let mut signer = spec.clone();
        signer.qe_mrsigner = [0x44; 32];
        assert!(
            tdx_check(&tdx_quote(&signer, &pck, &tdx_chain_pem()), &rd, &policy)
                .contains("MRSIGNER")
        );

        let mut qe_debug = spec.clone();
        qe_debug.qe_attributes0 = 0x06;
        assert!(
            tdx_check(&tdx_quote(&qe_debug, &pck, &tdx_chain_pem()), &rd, &policy)
                .contains("TD_QE has the DEBUG")
        );

        let mut td_debug = spec.clone();
        td_debug.td_attributes[0] = 0x01;
        assert!(
            tdx_check(&tdx_quote(&td_debug, &pck, &tdx_chain_pem()), &rd, &policy)
                .contains("TD attributes")
        );

        let mut svn = spec.clone();
        svn.qe_svn = 0;
        let mut strict = policy.clone();
        strict.min_qe_isvsvn = 4;
        assert!(
            tdx_check(&tdx_quote(&svn, &pck, &tdx_chain_pem()), &rd, &strict).contains("ISVSVN")
        );

        let mut mr_td = policy.clone();
        mr_td.allowed_mr_td = vec![hex::encode([0x55u8; 48])];
        assert!(tdx_check(&good, &rd, &mr_td).contains("MRTD"));

        let mut rtmr = policy.clone();
        rtmr.allowed_rtmr0 = Some(vec![hex::encode([0x66u8; 48])]);
        assert!(tdx_check(&good, &rd, &rtmr).contains("RTMR"));

        assert!(tdx_check(&good, &[0u8; 64], &policy).contains("report_data"));
        Ok(())
    }

    #[test]
    fn tdx_rejects_tampering_and_wrong_anchors() {
        let quote = fixture_bytes("tdx-golden.bin");
        let rd = golden_tdx_report_data();
        let policy = tdx_policy();
        let mut report_flip = quote.clone();
        if let Some(byte) = report_flip.get_mut(600) {
            *byte ^= 0x01;
        }
        assert!(tdx_check(&report_flip, &rd, &policy).contains("attestation key signature"));
        let mut qe_flip = quote.clone();
        if let Some(byte) = qe_flip.get_mut(800) {
            *byte ^= 0x01;
        }
        assert!(tdx_check(&qe_flip, &rd, &policy).contains("TD_QE report signature"));
        let trailing = [quote.clone(), vec![0]].concat();
        assert!(tdx_check(&trailing, &rd, &policy).contains("length"));
        let mut version = quote.clone();
        if let Some(byte) = version.get_mut(0) {
            *byte = 5;
        }
        assert!(tdx_check(&version, &rd, &policy).contains("header"));
        let wrong_anchor = verify_tdx_quote_pki(
            &quote,
            &rd,
            &pem_der("nvidia-root-cert.pem"),
            &intel_crls(),
            &TcbCollateralPolicy::AcceptUnevaluated,
            &policy,
            now(),
        );
        assert!(wrong_anchor.is_err());
    }

    // ---- Intel PCS collateral through the TDX verifier ----

    fn pcs_only_config(
        tcb: Option<&[u8]>,
        qe: Option<&[u8]>,
        signing: Option<&[u8]>,
        accept_tcb: bool,
    ) -> Result<OfflinePkiConfig, AttestError> {
        let root = fixture_bytes("intel-pcs-root-cert.pem");
        let crl = crate::test_support::pcs_crl_pem();
        OfflinePkiConfig::from_pem_with_pcs(
            PemInputs {
                amd_ark_pem: None,
                amd_cpu_chain_pem: None,
                intel_root_pem: Some(&root),
                gpu_root_pem: None,
                crl_pem: Some(&crl),
                accept_unevaluated_revocation: false,
            },
            PcsInputs {
                tcb_info_json: tcb,
                qe_identity_json: qe,
                tcb_signing_chain_pem: signing,
                accept_unevaluated_tcb: accept_tcb,
            },
            golden_policy(),
        )
    }

    fn pcs_mock_quote(rd: &[u8; 64]) -> Result<Vec<u8>, AttestError> {
        use crate::provider::AttestationProvider;
        use base64::Engine as _;
        let pck =
            crate::test_support::pcs_pck_key().ok_or_else(|| invalid("PCS PCK key is missing"))?;
        let mock = crate::test_support::MockPcsTdxCpuProvider {
            pck,
            override_report_data: None,
            tee_tcb_svn: None,
        };
        let tee = mock.collect_evidence(rd)?;
        let encoded = tee
            .quote_base64()
            .ok_or_else(|| invalid("mock TDX provider returned no quote"))?;
        base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .map_err(|_| invalid("mock TDX quote is not base64"))
    }

    fn pcs_inputs() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        (
            fixture_bytes("tcb-info-golden.json"),
            fixture_bytes("qe-identity-golden.json"),
            fixture_bytes("intel-tcb-signing-cert.pem"),
        )
    }

    fn pcs_revocation() -> Result<RevocationPolicy, AttestError> {
        Ok(RevocationPolicy::Crls(parse_pem_crls(
            &crate::test_support::pcs_crl_pem(),
        )?))
    }

    #[test]
    fn pcs_enforced_tdx_quote_verifies_against_signed_collateral() -> Result<(), AttestError> {
        let (tcb, qe, signing) = pcs_inputs();
        let config = pcs_only_config(Some(&tcb), Some(&qe), Some(&signing), false)?;
        assert!(config.tcb_evaluated());
        let rd = golden_tdx_report_data();
        let quote = pcs_mock_quote(&rd)?;
        let tcb_policy = config
            .tcb()
            .ok_or_else(|| invalid("TCB policy is absent"))?;
        verify_tdx_quote_pki(
            &quote,
            &rd,
            &pem_der("intel-pcs-root-cert.pem"),
            &pcs_revocation()?,
            tcb_policy,
            &tdx_policy(),
            now(),
        )?;
        Ok(())
    }

    #[test]
    fn pcs_enforced_tdx_applies_the_evaluation_floor() -> Result<(), AttestError> {
        let (tcb, qe, signing) = pcs_inputs();
        let config = pcs_only_config(Some(&tcb), Some(&qe), Some(&signing), false)?;
        let rd = golden_tdx_report_data();
        let quote = pcs_mock_quote(&rd)?;
        let tcb_policy = config
            .tcb()
            .ok_or_else(|| invalid("TCB policy is absent"))?;
        let policy = TdxPolicy {
            min_tcb_evaluation_data_number: Some(18),
            ..tdx_policy()
        };
        let message = reason(verify_tdx_quote_pki(
            &quote,
            &rd,
            &pem_der("intel-pcs-root-cert.pem"),
            &pcs_revocation()?,
            tcb_policy,
            &policy,
            now(),
        ));
        assert!(message.contains("policy floor"), "{message}");
        Ok(())
    }

    #[test]
    fn partial_or_conflicting_pcs_inputs_fail_closed() {
        let (tcb, qe, signing) = pcs_inputs();
        assert!(pcs_only_config(Some(&tcb), None, Some(&signing), false).is_err());
        assert!(pcs_only_config(None, Some(&qe), Some(&signing), false).is_err());
        assert!(pcs_only_config(Some(&tcb), Some(&qe), None, false).is_err());
        assert!(pcs_only_config(Some(&tcb), Some(&qe), Some(&signing), true).is_err());
    }

    #[test]
    fn accept_unevaluated_tcb_is_an_explicit_override() -> Result<(), AttestError> {
        let config = pcs_only_config(None, None, None, true)?;
        assert!(!config.tcb_evaluated());
        assert!(matches!(
            config.tcb(),
            Some(TcbCollateralPolicy::AcceptUnevaluated)
        ));
        Ok(())
    }

    #[test]
    fn tdx_verifier_requires_a_tcb_policy() -> Result<(), AttestError> {
        let config = pcs_only_config(None, None, None, false)?;
        assert!(OfflinePkiQuoteVerifier::for_confidential_cpu(config, CpuFamily::Tdx).is_err());
        Ok(())
    }

    // ---- NVIDIA GPU ----

    fn gpu_check(
        evidence: &GpuAttestationEvidenceV1,
        nonce: &[u8; 32],
        policy: &GpuPolicy,
    ) -> String {
        reason(verify_gpu_evidence_pki(
            evidence,
            nonce,
            &pem_der("nvidia-root-cert.pem"),
            &nvidia_crls(),
            policy,
            now(),
        ))
    }

    fn golden_nonce() -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, slot) in out.iter_mut().enumerate() {
            let i = u8::try_from(i).unwrap_or_default();
            *slot = i.wrapping_mul(7).wrapping_add(3);
        }
        out
    }

    fn golden_gpu(name: &str) -> Option<GpuAttestationEvidenceV1> {
        serde_json::from_slice(&fixture_bytes(name)).ok()
    }

    #[test]
    fn gpu_golden_vectors_verify_for_both_architectures() -> Result<(), AttestError> {
        let hopper = golden_gpu("gpu-hopper-golden.json")
            .ok_or_else(|| AttestError::InvalidConfig("fixture".to_string()))?;
        let verified = verify_gpu_evidence_pki(
            &hopper,
            &golden_nonce(),
            &pem_der("nvidia-root-cert.pem"),
            &nvidia_crls(),
            &gpu_policy(),
            now(),
        )?;
        assert_eq!(verified.gpu_architecture, GpuArchitecture::HopperH100);
        assert_eq!(
            hex::encode(verified.measurements_sha256),
            golden_gpu_record_sha256()
        );
        assert_eq!(verified.driver_version, "535.86.10");
        assert_eq!(verified.leaf_der, pem_der("nvidia-leaf-cert.pem"));

        let blackwell = golden_gpu("gpu-blackwell-golden.json")
            .ok_or_else(|| AttestError::InvalidConfig("fixture".to_string()))?;
        let verified = verify_gpu_evidence_pki(
            &blackwell,
            &golden_nonce(),
            &pem_der("nvidia-root-cert.pem"),
            &nvidia_crls(),
            &gpu_policy(),
            now(),
        )?;
        assert_eq!(verified.gpu_architecture, GpuArchitecture::BlackwellB200);
        Ok(())
    }

    #[test]
    fn gpu_policy_and_binding_failures_are_rejected() -> Result<(), AttestError> {
        let hopper = golden_gpu("gpu-hopper-golden.json")
            .ok_or_else(|| AttestError::InvalidConfig("fixture".to_string()))?;
        let policy = gpu_policy();
        assert!(gpu_check(&hopper, &[0x99u8; 32], &policy).contains("nonce"));

        let mut measurement = policy.clone();
        measurement.allowed_measurements = vec![hex::encode([0u8; 32])];
        assert!(gpu_check(&hopper, &golden_nonce(), &measurement).contains("allowlisted"));

        let mut driver = policy.clone();
        driver.min_driver_version = Some("536.0.0".to_string());
        assert!(gpu_check(&hopper, &golden_nonce(), &driver).contains("policy floor"));

        let mut wrong_arch = hopper.clone();
        wrong_arch.gpu_architecture = GpuArchitecture::BlackwellB200;
        assert!(gpu_check(&wrong_arch, &golden_nonce(), &policy).contains("GPU_ARCH"));

        let mut tampered = hopper.clone();
        let mut response = STANDARD_DECODE(&tampered.spdm_response_base64);
        if let Some(byte) = response.get_mut(60) {
            *byte ^= 0x01;
        }
        tampered.spdm_response_base64 = base64::engine::general_purpose::STANDARD.encode(response);
        assert!(gpu_check(&tampered, &golden_nonce(), &policy).contains("signature"));

        Ok(())
    }

    #[allow(non_snake_case)]
    fn STANDARD_DECODE(text: &str) -> Vec<u8> {
        base64::engine::general_purpose::STANDARD
            .decode(text)
            .unwrap_or_default()
    }

    #[test]
    fn gpu_certificate_and_mode_failures_are_rejected() {
        let policy = gpu_policy();
        let nonce = golden_nonce();
        let key = signing_key("nvidia-leaf-key.der", &ECDSA_P384_SHA384_FIXED_SIGNING);
        let Some(key) = key else {
            panic_free_abort();
        };
        let off = gpu_evidence(
            &nonce,
            GpuArchitecture::HopperH100,
            &key,
            false,
            &gpu_chain_pem(),
        );
        assert!(gpu_check(&off, &nonce, &policy).contains("not On"));

        let expired_pem = format!(
            "{}{}",
            String::from_utf8_lossy(&fixture_bytes("nvidia-leaf-expired-cert.pem")),
            String::from_utf8_lossy(&fixture_bytes("nvidia-intermediate-cert.pem"))
        );
        let expired = gpu_evidence(
            &nonce,
            GpuArchitecture::HopperH100,
            &key,
            true,
            &expired_pem,
        );
        assert!(gpu_check(&expired, &nonce, &policy).contains("validity window"));

        let critical_pem = format!(
            "{}{}",
            String::from_utf8_lossy(&fixture_bytes("nvidia-leaf-critical-unknown-cert.pem")),
            String::from_utf8_lossy(&fixture_bytes("nvidia-intermediate-cert.pem"))
        );
        let critical = gpu_evidence(
            &nonce,
            GpuArchitecture::HopperH100,
            &key,
            true,
            &critical_pem,
        );
        assert!(gpu_check(&critical, &nonce, &policy).contains("critical"));

        let noca_pem = format!(
            "{}{}",
            String::from_utf8_lossy(&fixture_bytes("nvidia-leaf-via-noca-cert.pem")),
            String::from_utf8_lossy(&fixture_bytes("nvidia-intermediate-noca-cert.pem"))
        );
        let noca = gpu_evidence(&nonce, GpuArchitecture::HopperH100, &key, true, &noca_pem);
        assert!(gpu_check(&noca, &nonce, &policy).contains("not a CA"));
    }

    #[test]
    fn leaf_point_and_fixture_keys_are_consistent() {
        let point = leaf_point(&pem_der("nvidia-leaf-cert.pem"));
        assert_eq!(point.len(), 97);
        assert_eq!(point.first(), Some(&0x04));
        assert!(crl_pem(&["nvidia-root.crl.pem"]).len() > 100);
        let _ = ECDSA_P384_SHA384_FIXED_SIGNING;
        let _ = (
            GOLDEN_QE_MRSIGNER,
            tdx_quote as fn(&TdxSpec, &aws_lc_rs::signature::EcdsaKeyPair, &[u8]) -> Vec<u8>,
            snp_report as fn(&SnpSpec, &aws_lc_rs::signature::EcdsaKeyPair) -> Vec<u8>,
        );
    }

    #[test]
    fn verifier_configuration_gates_each_confidential_family() -> Result<(), AttestError> {
        let config = OfflinePkiConfig::from_pem(
            PemInputs {
                amd_ark_pem: Some(&fixture_bytes("amd-ark-cert.pem")),
                amd_cpu_chain_pem: Some(
                    &[
                        fixture_bytes("amd-vcek-cert.pem"),
                        fixture_bytes("amd-ask-cert.pem"),
                    ]
                    .concat(),
                ),
                gpu_root_pem: Some(&fixture_bytes("nvidia-root-cert.pem")),
                crl_pem: Some(&crl_pem(&[
                    "amd-ark.crl.pem",
                    "amd-ask.crl.pem",
                    "nvidia-root.crl.pem",
                    "nvidia-intermediate.crl.pem",
                ])),
                ..PemInputs::default()
            },
            golden_policy(),
        )?;
        let verifier =
            OfflinePkiQuoteVerifier::for_confidential_gpu(config.clone(), CpuFamily::SevSnp)?;
        assert!(verifier.revocation_evaluated());
        assert!(
            OfflinePkiQuoteVerifier::for_confidential_gpu(config.clone(), CpuFamily::Tdx).is_err()
        );
        assert!(OfflinePkiQuoteVerifier::for_confidential_cpu(config, CpuFamily::SevSnp).is_ok());

        let report = fixture_bytes("amd-snp-golden.bin");
        verifier.verify_cpu_quote("sev-snp", &report, &golden_snp_report_data(), TEST_NOW)?;
        for label in [
            "sev-snp-h100",
            "sev-snp-b200",
            "tdx-h100",
            "tdx-b200",
            "unknown",
        ] {
            let result =
                verifier.verify_cpu_quote(label, &report, &golden_snp_report_data(), TEST_NOW);
            assert!(
                matches!(result, Err(AttestError::UnsupportedTeeProvider)),
                "{label} must be rejected by the public CPU verifier: {result:?}"
            );
        }
        Ok(())
    }

    // ---- CRL profile (H1) ----

    #[test]
    fn delta_crl_is_rejected() {
        let policy = crls(&["nvidia-root.crl.pem", "nvidia-intermediate-delta.crl.pem"]);
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &nvidia_chain(),
            &pem_der("nvidia-root-cert.pem"),
            &policy,
            now(),
        );
        assert!(reason(result).contains("delta CRLs"));
    }

    #[test]
    fn crl_issuing_distribution_point_is_rejected() {
        let policy = crls(&["nvidia-root.crl.pem", "nvidia-intermediate-idp.crl.pem"]);
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &nvidia_chain(),
            &pem_der("nvidia-root-cert.pem"),
            &policy,
            now(),
        );
        assert!(reason(result).contains("IssuingDistributionPoint"));
    }

    #[test]
    fn crl_critical_unknown_extension_is_rejected() {
        let policy = crls(&[
            "nvidia-root.crl.pem",
            "nvidia-intermediate-critical-ext.crl.pem",
        ]);
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &nvidia_chain(),
            &pem_der("nvidia-root-cert.pem"),
            &policy,
            now(),
        );
        assert!(reason(result).contains("unhandled critical extension"));
    }

    #[test]
    fn crl_entry_critical_extension_is_rejected() {
        let policy = crls(&[
            "nvidia-root.crl.pem",
            "nvidia-intermediate-critical-entry.crl.pem",
        ]);
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &nvidia_chain(),
            &pem_der("nvidia-root-cert.pem"),
            &policy,
            now(),
        );
        assert!(reason(result).contains("CRL entry"));
    }

    #[test]
    fn crl_issuer_without_crl_sign_is_rejected() -> Result<(), AttestError> {
        let leaf_der = pem_der("nvidia-leaf-cert.pem");
        let leaf = parse_cert(&leaf_der)?;
        let ca_der = pem_der("nvidia-crl-nosign-ca-cert.pem");
        let ca = parse_cert(&ca_der)?;
        let policy = RevocationPolicy::Crls(vec![crl("nvidia-crl-nosign-ca.crl.pem")]);
        let result = check_revocation(&leaf, &ca, &policy, now());
        assert!(reason(result).contains("cRLSign"));
        Ok(())
    }

    // ---- CA path length (H2) ----

    #[test]
    fn path_length_zero_ca_cannot_sign_an_intermediate_ca() {
        let chain = vec![
            pem_der("nvidia-leaf-via-subca-cert.pem"),
            pem_der("nvidia-subca-cert.pem"),
            pem_der("nvidia-intermediate-cert.pem"),
        ];
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &chain,
            &pem_der("nvidia-root-cert.pem"),
            &nvidia_crls(),
            now(),
        );
        assert!(reason(result).contains("pathLenConstraint"));
    }

    // ---- role-specific leaf profile (H3) ----

    #[test]
    fn generic_signing_leaf_is_rejected_for_each_pinned_role() {
        let nvidia = vec![
            pem_der("nvidia-leaf-generic-cert.pem"),
            pem_der("nvidia-intermediate-cert.pem"),
        ];
        let result = verify_chain_at(
            CertRole::NvidiaGpuLeaf,
            &nvidia,
            &pem_der("nvidia-root-cert.pem"),
            &nvidia_crls(),
            now(),
        );
        assert!(reason(result).contains("role profile"));
        let intel = vec![
            pem_der("intel-pck-generic-cert.pem"),
            pem_der("intel-platform-cert.pem"),
        ];
        let result = verify_chain_at(
            CertRole::IntelPck,
            &intel,
            &pem_der("intel-root-cert.pem"),
            &intel_crls(),
            now(),
        );
        assert!(reason(result).contains("role profile"));
    }

    // ---- policy-independent debug and migration rejection (H6) ----

    #[test]
    fn snp_debug_and_migration_bits_fail_closed_without_policy_flags() {
        let chain = amd_chain();
        let rd = golden_snp_report_data();
        let key = vcek_key();
        let mut policy = snp_policy();
        policy.require_no_debug = false;
        policy.require_no_migrate_ma = false;
        let mut debug = SnpSpec::golden(rd);
        debug.policy_bits |= 1 << 19;
        assert!(snp_check(&snp_report(&debug, &key), &rd, &policy, &chain).contains("debug bit"));
        let mut migrate = SnpSpec::golden(rd);
        migrate.policy_bits |= 1 << 18;
        assert!(snp_check(&snp_report(&migrate, &key), &rd, &policy, &chain)
            .contains("migration agent"));
    }

    #[test]
    fn tdx_debug_bits_fail_closed_without_policy_flags() -> Result<(), AttestError> {
        let pck = pck_key().ok_or_else(|| AttestError::InvalidConfig("pck key".to_string()))?;
        let rd = golden_tdx_report_data();
        let mut policy = tdx_policy();
        policy.require_no_debug = false;
        let mut td_debug = TdxSpec::golden(rd);
        td_debug.td_attributes[0] = 0x01;
        assert!(
            tdx_check(&tdx_quote(&td_debug, &pck, &tdx_chain_pem()), &rd, &policy)
                .contains("TD attributes")
        );
        let mut qe_debug = TdxSpec::golden(rd);
        qe_debug.qe_attributes0 = 0x06;
        assert!(
            tdx_check(&tdx_quote(&qe_debug, &pck, &tdx_chain_pem()), &rd, &policy)
                .contains("TD_QE has the DEBUG")
        );
        Ok(())
    }

    // ---- VCEK TCB and hwID encoding (H5) ----

    #[test]
    fn vcek_tcb_components_are_canonical_der_integers() {
        assert_eq!(parse_der_svn(&[0x02, 0x01, 0x04]), Some(4));
        assert_eq!(parse_der_svn(&[0x02, 0x01, 0x00]), Some(0));
        assert_eq!(parse_der_svn(&[0x02, 0x02, 0x00, 0x80]), Some(0x80));
        assert_eq!(parse_der_svn(&[0x02, 0x02, 0x00, 0xff]), Some(0xff));
        let rejected: [&[u8]; 6] = [
            &[0x04, 0x01, 0x04],
            &[0x02, 0x01, 0x80],
            &[0x02, 0x02, 0x00, 0x7f],
            &[0x02, 0x03, 0x00, 0x00, 0x04],
            &[0x02, 0x01, 0x04, 0x00],
            &[0x02, 0x00],
        ];
        for bytes in rejected {
            assert_eq!(parse_der_svn(bytes), None, "{bytes:?} must be rejected");
        }
    }

    #[test]
    fn vcek_with_octet_string_tcb_encoding_is_rejected() {
        let chain = vec![
            pem_der("amd-vcek-octet-tcb-cert.pem"),
            pem_der("amd-ask-cert.pem"),
        ];
        let report = fixture_bytes("amd-snp-golden.bin");
        let result = reason(verify_sev_snp_quote_pki(
            &report,
            &golden_snp_report_data(),
            &chain,
            &pem_der("amd-ark-cert.pem"),
            &amd_crls(),
            &snp_policy(),
            now(),
        ));
        assert!(result.contains("TCB extension"), "{result}");
    }

    #[test]
    fn repeated_extension_oids_are_rejected() -> Result<(), AttestError> {
        let value: &[u8] = &[0x02, 0x01, 0x04];
        assert_eq!(
            select_unique(vec![("1.2.3".to_string(), value)], "1.2.3")?,
            Some(value)
        );
        assert_eq!(
            select_unique(vec![("1.2.4".to_string(), value)], "1.2.3")?,
            None
        );
        let twice = vec![("1.2.3".to_string(), value), ("1.2.3".to_string(), value)];
        assert!(select_unique(twice, "1.2.3").is_err());
        Ok(())
    }

    // ---- strict algorithm parameters (M1) ----

    fn alg_id_der(oid: &[u8], params: &[u8]) -> Vec<u8> {
        let body = [oid, params].concat();
        let len = u8::try_from(body.len()).unwrap_or_default();
        [vec![0x30, len], body].concat()
    }

    fn parse_alg(der: &[u8]) -> Result<AlgorithmIdentifier<'_>, AttestError> {
        AlgorithmIdentifier::from_der(der)
            .map(|(_, alg)| alg)
            .map_err(|_| AttestError::InvalidConfig("algorithm identifier".to_string()))
    }

    #[test]
    fn rsa_pkcs1_parameters_must_be_der_null() -> Result<(), AttestError> {
        let issuer_der = pem_der("amd-ark-cert.pem");
        let issuer = parse_cert(&issuer_der)?;
        let spki = &issuer.tbs_certificate.subject_pki;
        let sha256_rsa = [
            0x06, 0x09, 0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x0b,
        ];
        let sig = [0u8; 512];
        let cases: [(&[u8], &str); 3] = [
            (&[], "must be a DER NULL"),
            (&[0x04, 0x00], "must be a DER NULL"),
            (&[0x05, 0x00], "signature does not verify"),
        ];
        for (params, expect) in cases {
            let der = alg_id_der(&sha256_rsa, params);
            let alg = parse_alg(&der)?;
            let got = reason(verify_signature_value(&alg, spki, b"message", &sig));
            assert!(got.contains(expect), "{params:?}: {got}");
        }
        Ok(())
    }

    #[test]
    fn rsassa_pss_parameters_must_be_a_der_sequence() -> Result<(), AttestError> {
        let issuer_der = pem_der("amd-ark-cert.pem");
        let issuer = parse_cert(&issuer_der)?;
        let rsa_pss = [
            0x06, 0x09, 0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x0a,
        ];
        let der = alg_id_der(&rsa_pss, &[0x31, 0x00]);
        let alg = parse_alg(&der)?;
        let got = reason(verify_signature_value(
            &alg,
            &issuer.tbs_certificate.subject_pki,
            b"message",
            &[0u8; 512],
        ));
        assert!(got.contains("must be a DER SEQUENCE"), "{got}");
        Ok(())
    }

    // ---- public CPU verifier label scope (M3) ----

    #[test]
    fn parse_cpu_label_accepts_only_bare_labels() {
        assert_eq!(parse_cpu_label("sev-snp").ok(), Some(CpuFamily::SevSnp));
        assert_eq!(parse_cpu_label("tdx").ok(), Some(CpuFamily::Tdx));
        for label in ["sev-snp-h100", "tdx-h100", "sev-snp-b200", "tdx-b200"] {
            assert!(parse_cpu_label(label).is_err(), "{label} must be rejected");
        }
    }
}
