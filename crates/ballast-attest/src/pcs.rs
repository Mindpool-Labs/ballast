// SPDX-License-Identifier: Apache-2.0

//! Offline Intel PCS collateral for `confidential-cpu` TDX and `confidential-gpu` TDX evidence.
//!
//! Verifies the signed `TCBInfo` (`id == "TDX"`, `version == 3`) and `enclaveIdentity`
//! (`id == "TD_QE"`, `version == 2`) documents with the Intel TCB Signing certificate, then
//! selects the TCB status for the quote. The module contains a strict bounded JSON scanner, a
//! strict RFC 3339 UTC parser, and a bounded DER walker for the PCK SGX extension. It uses no
//! network access and no new crates.

use crate::verify::{parse_cert, read_der_tlv, unique_extension, CertRole, RevocationPolicy};
use crate::verify::{verify_x509_chain, OID_INTEL_SGX_PCK};
use crate::AttestError;
use aws_lc_rs::signature::{UnparsedPublicKey, ECDSA_P256_SHA256_FIXED};
use std::collections::BTreeSet;

/// Maximum size of one signed Intel collateral document (512 KiB).
pub const MAX_PCS_JSON_BYTES: usize = 512 * 1024;
/// Maximum nesting depth of a collateral JSON document.
const MAX_JSON_DEPTH: usize = 32;
/// Maximum nesting depth of the PCK SGX extension DER structure.
const MAX_ASN1_DEPTH: usize = 8;
/// Exact subject common name of the Intel TCB Signing certificate.
pub const INTEL_TCB_SIGNING_CN: &str = "Intel SGX TCB Signing";
/// Length of the Intel collateral ECDSA P-256 signature (`r || s`) in hex characters.
const SIGNATURE_HEX_LEN: usize = 128;
/// Dotted OID prefix of the Intel SGX extension (`1.2.840.113741.1.13.1`).
const SGX_EXTENSION_PREFIX: &str = "1.2.840.113741.1.13.1";

/// TCB status values that Intel PCS may assign to a TCB level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TcbStatus {
    /// The platform is fully patched.
    UpToDate,
    /// Software hardening is required; accepted only when a policy lists it.
    SwHardeningNeeded,
    /// Platform configuration is required.
    ConfigurationNeeded,
    /// Both configuration and software hardening are required.
    ConfigurationAndSwHardeningNeeded,
    /// The platform is out of date.
    OutOfDate,
    /// The platform is out of date and needs configuration.
    OutOfDateConfigurationNeeded,
    /// The TCB level is revoked.
    Revoked,
}

impl TcbStatus {
    /// Parses one Intel `tcbStatus` string. Unknown strings return `None`.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "UpToDate" => Some(Self::UpToDate),
            "SWHardeningNeeded" => Some(Self::SwHardeningNeeded),
            "ConfigurationNeeded" => Some(Self::ConfigurationNeeded),
            "ConfigurationAndSWHardeningNeeded" => Some(Self::ConfigurationAndSwHardeningNeeded),
            "OutOfDate" => Some(Self::OutOfDate),
            "OutOfDateConfigurationNeeded" => Some(Self::OutOfDateConfigurationNeeded),
            "Revoked" => Some(Self::Revoked),
            _ => None,
        }
    }

    /// Returns the exact Intel `tcbStatus` string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UpToDate => "UpToDate",
            Self::SwHardeningNeeded => "SWHardeningNeeded",
            Self::ConfigurationNeeded => "ConfigurationNeeded",
            Self::ConfigurationAndSwHardeningNeeded => "ConfigurationAndSWHardeningNeeded",
            Self::OutOfDate => "OutOfDate",
            Self::OutOfDateConfigurationNeeded => "OutOfDateConfigurationNeeded",
            Self::Revoked => "Revoked",
        }
    }
}

/// Values taken from the PCK leaf `SGX` extension (`1.2.840.113741.1.13.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SgxPckExtension {
    /// Platform family and model identifier (`13.1.4`, 6 bytes).
    pub fmspc: [u8; 6],
    /// Provisioning certification enclave identifier (`13.1.3`, 2 bytes).
    pub pceid: [u8; 2],
    /// The 16 SGX TCB component SVNs (`13.1.2.1` to `13.1.2.16`).
    pub sgx_tcb: [u8; 16],
    /// Platform-cert-enclave SVN (`13.1.2.17`).
    pub pcesvn: u16,
}

/// Quote-derived TCB values compared against Intel collateral.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuoteTcbInputs {
    /// Values parsed from the PCK leaf extension.
    pub pck: SgxPckExtension,
    /// The quote `TEE_TCB_SVN` (`quote[48..64]`).
    pub tee_tcb_svn: [u8; 16],
    /// The quote `MRSIGNERSEAM` (`quote[112..160]`).
    pub mr_signer_seam: [u8; 48],
    /// The quote `SEAMATTRIBUTES` (`quote[160..168]`).
    pub seam_attributes: [u8; 8],
}

/// Trust inputs and policy for one Intel collateral evaluation.
#[derive(Debug, Clone, Copy)]
pub struct CollateralTrust<'a> {
    /// DER of the Intel TCB Signing certificate that signed the collateral.
    pub signing_der: &'a [u8],
    /// DER of the pinned Intel SGX root certificate.
    pub intel_root_der: &'a [u8],
    /// CRL policy applied to the TCB Signing chain.
    pub revocation: &'a RevocationPolicy,
    /// Verification clock, in Unix seconds.
    pub now_unix: u64,
    /// `tcbStatus` values the policy accepts.
    pub allowed_statuses: &'a [String],
    /// Minimum accepted `tcbEvaluationDataNumber` for both documents.
    pub min_evaluation_data_number: Option<u32>,
}

/// Returns the lowercase reason text used for every collateral failure.
fn invalid(reason: &str) -> AttestError {
    AttestError::InvalidQuote(reason.to_string())
}

/// One JSON object member. `raw` holds the exact UTF-8 bytes of the member value.
#[derive(Debug)]
struct Member<'a> {
    key: String,
    raw: &'a [u8],
    value: Json<'a>,
}

/// A JSON value from the strict scanner.
#[derive(Debug)]
enum Json<'a> {
    Object(Vec<Member<'a>>),
    Array(Vec<Json<'a>>),
    Text(String),
    Number(&'a str),
    Scalar,
}

impl<'a> Json<'a> {
    fn object(&self) -> Result<&[Member<'a>], AttestError> {
        match self {
            Self::Object(members) => Ok(members),
            _ => Err(invalid("collateral value must be a JSON object")),
        }
    }

    fn array(&self) -> Result<&[Json<'a>], AttestError> {
        match self {
            Self::Array(items) => Ok(items),
            _ => Err(invalid("collateral value must be a JSON array")),
        }
    }

    fn text(&self) -> Result<&str, AttestError> {
        match self {
            Self::Text(text) => Ok(text),
            _ => Err(invalid("collateral value must be a JSON string")),
        }
    }

    fn uint(&self) -> Result<u64, AttestError> {
        let Self::Number(raw) = self else {
            return Err(invalid("collateral value must be a JSON integer"));
        };
        let mut value: u64 = 0;
        for byte in raw.bytes() {
            let digit = char::from(byte)
                .to_digit(10)
                .ok_or_else(|| invalid("collateral integer is malformed"))?;
            value = value
                .checked_mul(10)
                .and_then(|v| v.checked_add(u64::from(digit)))
                .ok_or_else(|| invalid("collateral integer overflows"))?;
        }
        Ok(value)
    }

    fn field(&self, key: &str) -> Result<&Json<'a>, AttestError> {
        self.object()?
            .iter()
            .find(|member| member.key == key)
            .map(|member| &member.value)
            .ok_or_else(|| invalid("collateral is missing a required field"))
    }
}

/// Strict bounded JSON scanner. It rejects duplicate keys at every depth.
struct Scanner<'a> {
    input: &'a [u8],
    pos: usize,
}

impl<'a> Scanner<'a> {
    fn parse_document(input: &'a [u8]) -> Result<Json<'a>, AttestError> {
        if input.len() > MAX_PCS_JSON_BYTES {
            return Err(invalid("collateral exceeds the 512 KiB bound"));
        }
        std::str::from_utf8(input).map_err(|_| invalid("collateral is not UTF-8"))?;
        let mut scanner = Self { input, pos: 0 };
        scanner.skip_ws();
        let value = scanner.value(0)?;
        scanner.skip_ws();
        if scanner.pos != input.len() {
            return Err(invalid("trailing bytes after the collateral document"));
        }
        Ok(value)
    }

    fn peek(&self) -> Option<u8> {
        self.input.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.pos = self.pos.saturating_add(1);
        Some(byte)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos = self.pos.saturating_add(1);
        }
    }

    fn value(&mut self, depth: usize) -> Result<Json<'a>, AttestError> {
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(Json::Text(self.string()?)),
            Some(b't') => self.literal(b"true"),
            Some(b'f') => self.literal(b"false"),
            Some(b'n') => self.literal(b"null"),
            Some(b'-' | b'0'..=b'9') => Ok(Json::Number(self.number()?)),
            _ => Err(invalid("unexpected token in collateral JSON")),
        }
    }

    fn enter(depth: usize) -> Result<usize, AttestError> {
        let next = depth.saturating_add(1);
        if next > MAX_JSON_DEPTH {
            return Err(invalid("collateral JSON exceeds the nesting depth bound"));
        }
        Ok(next)
    }

    fn object(&mut self, depth: usize) -> Result<Json<'a>, AttestError> {
        let depth = Self::enter(depth)?;
        self.next_byte();
        self.skip_ws();
        let mut members = Vec::new();
        let mut keys = BTreeSet::new();
        if self.peek() == Some(b'}') {
            self.next_byte();
            return Ok(Json::Object(members));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(invalid("collateral object key must be a string"));
            }
            let key = self.string()?;
            if !keys.insert(key.clone()) {
                return Err(invalid("collateral JSON contains a duplicate object key"));
            }
            self.skip_ws();
            if self.next_byte() != Some(b':') {
                return Err(invalid("collateral object member is missing a colon"));
            }
            self.skip_ws();
            let start = self.pos;
            let value = self.value(depth)?;
            let raw = self
                .input
                .get(start..self.pos)
                .ok_or_else(|| invalid("collateral member bounds are invalid"))?;
            members.push(Member { key, raw, value });
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => self.skip_ws(),
                Some(b'}') => return Ok(Json::Object(members)),
                _ => return Err(invalid("collateral object is malformed")),
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Json<'a>, AttestError> {
        let depth = Self::enter(depth)?;
        self.next_byte();
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.next_byte();
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value(depth)?);
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => self.skip_ws(),
                Some(b']') => return Ok(Json::Array(items)),
                _ => return Err(invalid("collateral array is malformed")),
            }
        }
    }

    fn literal(&mut self, word: &[u8]) -> Result<Json<'a>, AttestError> {
        for expected in word {
            if self.next_byte() != Some(*expected) {
                return Err(invalid("collateral literal is malformed"));
            }
        }
        Ok(Json::Scalar)
    }

    fn string(&mut self) -> Result<String, AttestError> {
        if self.next_byte() != Some(b'"') {
            return Err(invalid("collateral string must start with a quote"));
        }
        let mut out: Vec<u8> = Vec::new();
        loop {
            let byte = self
                .next_byte()
                .ok_or_else(|| invalid("collateral string is unterminated"))?;
            match byte {
                b'"' => break,
                0x00..=0x1F => return Err(invalid("control character in collateral string")),
                b'\\' => self.escape(&mut out)?,
                _ => out.push(byte),
            }
        }
        String::from_utf8(out).map_err(|_| invalid("collateral string is not UTF-8"))
    }

    fn escape(&mut self, out: &mut Vec<u8>) -> Result<(), AttestError> {
        let code = match self.next_byte() {
            Some(b @ (b'"' | b'\\' | b'/')) => {
                out.push(b);
                return Ok(());
            }
            Some(b'b') => 0x08,
            Some(b'f') => 0x0C,
            Some(b'n') => 0x0A,
            Some(b'r') => 0x0D,
            Some(b't') => 0x09,
            Some(b'u') => self.unicode_escape()?,
            _ => return Err(invalid("invalid escape in collateral string")),
        };
        let ch = char::from_u32(code).ok_or_else(|| invalid("invalid unicode escape"))?;
        let mut buf = [0u8; 4];
        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        Ok(())
    }

    fn hex4(&mut self) -> Result<u32, AttestError> {
        let mut value: u32 = 0;
        for _ in 0..4 {
            let digit = self
                .next_byte()
                .and_then(|b| char::from(b).to_digit(16))
                .ok_or_else(|| invalid("invalid unicode escape digits"))?;
            value = value
                .checked_mul(16)
                .and_then(|v| v.checked_add(digit))
                .ok_or_else(|| invalid("invalid unicode escape digits"))?;
        }
        Ok(value)
    }

    fn unicode_escape(&mut self) -> Result<u32, AttestError> {
        let high = self.hex4()?;
        if (0xDC00..=0xDFFF).contains(&high) {
            return Err(invalid("lone low surrogate in collateral string"));
        }
        if !(0xD800..=0xDBFF).contains(&high) {
            return Ok(high);
        }
        if self.next_byte() != Some(b'\\') || self.next_byte() != Some(b'u') {
            return Err(invalid("high surrogate is not followed by a low surrogate"));
        }
        let low = self.hex4()?;
        if !(0xDC00..=0xDFFF).contains(&low) {
            return Err(invalid("high surrogate is not followed by a low surrogate"));
        }
        let joined = high
            .checked_sub(0xD800)
            .and_then(|h| h.checked_mul(0x400))
            .and_then(|h| h.checked_add(low.checked_sub(0xDC00)?))
            .and_then(|h| h.checked_add(0x1_0000))
            .ok_or_else(|| invalid("surrogate pair overflows"))?;
        Ok(joined)
    }

    fn digits(&mut self) -> usize {
        let mut count = 0usize;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos = self.pos.saturating_add(1);
            count = count.saturating_add(1);
        }
        count
    }

    fn number(&mut self) -> Result<&'a str, AttestError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.next_byte();
        }
        match self.peek() {
            Some(b'0') => {
                self.next_byte();
            }
            Some(b'1'..=b'9') => {
                self.digits();
            }
            _ => return Err(invalid("collateral number is malformed")),
        }
        if self.peek() == Some(b'.') {
            self.next_byte();
            if self.digits() == 0 {
                return Err(invalid("collateral number is malformed"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.next_byte();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.next_byte();
            }
            if self.digits() == 0 {
                return Err(invalid("collateral number is malformed"));
            }
        }
        let raw = self
            .input
            .get(start..self.pos)
            .ok_or_else(|| invalid("collateral number bounds are invalid"))?;
        std::str::from_utf8(raw).map_err(|_| invalid("collateral number is not UTF-8"))
    }
}

/// Parses `YYYY-MM-DDTHH:MM:SSZ` (UTC, exactly 20 bytes) into Unix seconds.
///
/// Month, day, leap years, hour, minute, and second are range checked. Epoch arithmetic is
/// checked, so no input can overflow.
///
/// # Errors
/// Returns [`AttestError::InvalidQuote`] for any other format or an out-of-range field.
pub fn parse_rfc3339_utc(text: &str) -> Result<i64, AttestError> {
    let bytes = text.as_bytes();
    let shape_ok = bytes.len() == 20
        && bytes.get(4) == Some(&b'-')
        && bytes.get(7) == Some(&b'-')
        && bytes.get(10) == Some(&b'T')
        && bytes.get(13) == Some(&b':')
        && bytes.get(16) == Some(&b':')
        && bytes.get(19) == Some(&b'Z');
    if !shape_ok {
        return Err(invalid("timestamp must be YYYY-MM-DDTHH:MM:SSZ"));
    }
    let year = digits_at(bytes, 0, 4)?;
    let month = digits_at(bytes, 5, 2)?;
    let day = digits_at(bytes, 8, 2)?;
    let hour = digits_at(bytes, 11, 2)?;
    let minute = digits_at(bytes, 14, 2)?;
    let second = digits_at(bytes, 17, 2)?;
    if !(1..=12).contains(&month)
        || day < 1
        || day > days_in_month(year, month)
        || hour > 23
        || minute > 59
        || second > 59
    {
        return Err(invalid("timestamp field is out of range"));
    }
    let days = days_from_civil(year, month, day)
        .ok_or_else(|| invalid("timestamp overflows the epoch range"))?;
    let clock = hour
        .checked_mul(3600)
        .and_then(|h| minute.checked_mul(60).and_then(|m| h.checked_add(m)))
        .and_then(|hm| hm.checked_add(second))
        .ok_or_else(|| invalid("timestamp overflows the epoch range"))?;
    days.checked_mul(86_400)
        .and_then(|d| d.checked_add(clock))
        .ok_or_else(|| invalid("timestamp overflows the epoch range"))
}

fn digits_at(bytes: &[u8], start: usize, len: usize) -> Result<i64, AttestError> {
    let end = start
        .checked_add(len)
        .ok_or_else(|| invalid("timestamp bounds are invalid"))?;
    let slice = bytes
        .get(start..end)
        .ok_or_else(|| invalid("timestamp bounds are invalid"))?;
    let mut value: i64 = 0;
    for byte in slice {
        let digit = char::from(*byte)
            .to_digit(10)
            .ok_or_else(|| invalid("timestamp digits are malformed"))?;
        value = value
            .checked_mul(10)
            .and_then(|v| v.checked_add(i64::from(digit)))
            .ok_or_else(|| invalid("timestamp digits overflow"))?;
    }
    Ok(value)
}

fn is_leap_year(year: i64) -> bool {
    let divisible = |d: i64| year.checked_rem(d) == Some(0);
    divisible(4) && (!divisible(100) || divisible(400))
}

fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        _ => 28,
    }
}

/// Days from 1970-01-01 to the given civil date (Howard Hinnant's algorithm, checked).
fn days_from_civil(year: i64, month: i64, day: i64) -> Option<i64> {
    let y = if month <= 2 {
        year.checked_sub(1)?
    } else {
        year
    };
    let era = y.div_euclid(400);
    let yoe = y.checked_sub(era.checked_mul(400)?)?;
    let mp = if month > 2 {
        month.checked_sub(3)?
    } else {
        month.checked_add(9)?
    };
    let day_of_year = mp
        .checked_mul(153)?
        .checked_add(2)?
        .div_euclid(5)
        .checked_add(day.checked_sub(1)?)?;
    let doe = yoe
        .checked_mul(365)?
        .checked_add(yoe.div_euclid(4))?
        .checked_sub(yoe.div_euclid(100))?
        .checked_add(day_of_year)?;
    era.checked_mul(146_097)?
        .checked_add(doe)?
        .checked_sub(719_468)
}

/// One decoded DER node of the bounded walker.
#[derive(Debug)]
enum Asn1<'a> {
    Sequence(Vec<Asn1<'a>>),
    Oid(String),
    Primitive(u8, &'a [u8]),
    Other,
}

/// Decodes every DER element in `buf`, descending into SEQUENCEs up to `MAX_ASN1_DEPTH`.
fn parse_asn1_nodes(buf: &[u8], depth: usize) -> Result<Vec<Asn1<'_>>, AttestError> {
    let mut out = Vec::new();
    let mut rest = buf;
    while !rest.is_empty() {
        let (tlv, next) = read_der_tlv(rest).ok_or_else(|| invalid("SGX DER is malformed"))?;
        if tlv.tag & 0x1F == 0x1F {
            return Err(invalid("SGX DER uses an unsupported tag form"));
        }
        let node = match tlv.tag {
            0x30 => {
                if depth >= MAX_ASN1_DEPTH {
                    return Err(invalid("SGX DER exceeds the nesting depth bound"));
                }
                Asn1::Sequence(parse_asn1_nodes(tlv.content, depth.saturating_add(1))?)
            }
            0x06 => Asn1::Oid(decode_oid(tlv.content)?),
            0x02 | 0x04 | 0x0A => Asn1::Primitive(tlv.tag, tlv.content),
            _ => Asn1::Other,
        };
        out.push(node);
        rest = next;
    }
    Ok(out)
}

/// Decodes the content bytes of an OBJECT IDENTIFIER into dotted form.
fn decode_oid(content: &[u8]) -> Result<String, AttestError> {
    if content.last().is_none_or(|b| b & 0x80 != 0) {
        return Err(invalid("SGX OID is malformed"));
    }
    let mut arcs: Vec<u64> = Vec::new();
    let mut acc: u64 = 0;
    let mut at_start = true;
    for byte in content {
        if at_start && *byte == 0x80 {
            return Err(invalid("SGX OID uses non-canonical leading zero padding"));
        }
        at_start = false;
        acc = acc
            .checked_mul(128)
            .and_then(|a| a.checked_add(u64::from(byte & 0x7F)))
            .ok_or_else(|| invalid("SGX OID arc overflows"))?;
        if byte & 0x80 == 0 {
            arcs.push(acc);
            acc = 0;
            at_start = true;
        }
    }
    let (first, rest) = arcs
        .split_first()
        .ok_or_else(|| invalid("SGX OID is empty"))?;
    let (head, second) = if *first < 40 {
        (0, *first)
    } else if *first < 80 {
        (1, first.checked_sub(40).unwrap_or_default())
    } else {
        (2, first.checked_sub(80).unwrap_or_default())
    };
    let mut text = format!("{head}.{second}");
    for arc in rest {
        text.push('.');
        text.push_str(&arc.to_string());
    }
    Ok(text)
}

/// Decodes a canonical unsigned DER `INTEGER` content (no sign bit, no extra leading zero).
fn der_unsigned(content: &[u8]) -> Option<u64> {
    let (first, _) = content.split_first()?;
    if first & 0x80 != 0 || content.len() > 9 {
        return None;
    }
    if content.len() > 1 && *first == 0 && content.get(1).is_some_and(|b| b & 0x80 == 0) {
        return None;
    }
    content.iter().try_fold(0u64, |acc, b| {
        acc.checked_mul(256)?.checked_add(u64::from(*b))
    })
}

fn sgx_oid(suffix: &str) -> String {
    format!("{SGX_EXTENSION_PREFIX}.{suffix}")
}

/// Parses the DER value of the PCK `SGX` extension (`1.2.840.113741.1.13.1`).
///
/// Extracts the unique `FMSPC` (`13.1.4`), `PCEID` (`13.1.3`), the 16 SGX TCB components
/// (`13.1.2.1` to `13.1.2.16`), and the `PCESVN` (`13.1.2.17`). A repeated or missing value
/// fails closed.
///
/// # Errors
/// Returns [`AttestError::InvalidQuote`] for malformed DER, a bound violation, a duplicate OID,
/// a missing field, or an out-of-range value.
pub fn parse_pck_sgx_extension(value: &[u8]) -> Result<SgxPckExtension, AttestError> {
    let nodes = parse_asn1_nodes(value, 0)?;
    let [Asn1::Sequence(entries)] = nodes.as_slice() else {
        return Err(invalid("SGX extension must be one DER SEQUENCE"));
    };
    let mut fmspc: Option<[u8; 6]> = None;
    let mut pceid: Option<[u8; 2]> = None;
    let mut sgx_tcb: [Option<u8>; 16] = [None; 16];
    let mut pcesvn: Option<u16> = None;
    let mut seen_tcb = false;
    for entry in entries {
        let Asn1::Sequence(pair) = entry else {
            return Err(invalid("SGX extension entry must be a SEQUENCE"));
        };
        let [Asn1::Oid(oid), body] = pair.as_slice() else {
            return Err(invalid("SGX extension entry must hold an OID and a value"));
        };
        if oid == &sgx_oid("2") {
            if seen_tcb {
                return Err(invalid("duplicate SGX TCB extension"));
            }
            seen_tcb = true;
            parse_sgx_tcb(body, &mut sgx_tcb, &mut pcesvn)?;
        } else if oid == &sgx_oid("3") {
            if pceid.is_some() {
                return Err(invalid("duplicate PCEID in the SGX extension"));
            }
            pceid = Some(octets_exact(body)?);
        } else if oid == &sgx_oid("4") {
            if fmspc.is_some() {
                return Err(invalid("duplicate FMSPC in the SGX extension"));
            }
            fmspc = Some(octets_exact(body)?);
        }
    }
    let mut sgx_components = [0u8; 16];
    for (slot, value) in sgx_components.iter_mut().zip(sgx_tcb.iter()) {
        *slot = value.ok_or_else(|| invalid("SGX extension is missing a TCB component"))?;
    }
    Ok(SgxPckExtension {
        fmspc: fmspc.ok_or_else(|| invalid("SGX extension is missing FMSPC"))?,
        pceid: pceid.ok_or_else(|| invalid("SGX extension is missing PCEID"))?,
        sgx_tcb: sgx_components,
        pcesvn: pcesvn.ok_or_else(|| invalid("SGX extension is missing PCESVN"))?,
    })
}

fn parse_sgx_tcb(
    body: &Asn1<'_>,
    components: &mut [Option<u8>; 16],
    pcesvn: &mut Option<u16>,
) -> Result<(), AttestError> {
    let Asn1::Sequence(items) = body else {
        return Err(invalid("SGX TCB must be a SEQUENCE"));
    };
    let mut cpusvn_seen = false;
    for item in items {
        let Asn1::Sequence(pair) = item else {
            return Err(invalid("SGX TCB entry must be a SEQUENCE"));
        };
        let [Asn1::Oid(oid), value_node] = pair.as_slice() else {
            return Err(invalid("SGX TCB entry must hold an OID and a value"));
        };
        let index = oid
            .strip_prefix(&sgx_oid("2."))
            .and_then(|s| s.parse::<u8>().ok())
            .ok_or_else(|| invalid("SGX TCB entry has an unexpected OID"))?;
        if index == 18 {
            if cpusvn_seen {
                return Err(invalid("duplicate CPUSVN in the SGX TCB"));
            }
            let _ = octets_exact::<16>(value_node)?;
            cpusvn_seen = true;
            continue;
        }
        let Asn1::Primitive(0x02, content) = value_node else {
            return Err(invalid("SGX TCB component must be an INTEGER"));
        };
        let value = der_unsigned(content).ok_or_else(|| invalid("SGX TCB INTEGER is malformed"))?;
        if index == 17 {
            if pcesvn.is_some() {
                return Err(invalid("duplicate PCESVN in the SGX TCB"));
            }
            *pcesvn = Some(u16::try_from(value).map_err(|_| invalid("PCESVN exceeds 16 bits"))?);
        } else {
            let slot = components
                .get_mut(usize::from(index).saturating_sub(1))
                .filter(|_| (1..=16).contains(&index))
                .ok_or_else(|| invalid("SGX TCB component index is out of range"))?;
            if slot.is_some() {
                return Err(invalid("duplicate SGX TCB component"));
            }
            *slot = Some(u8::try_from(value).map_err(|_| invalid("SGX TCB exceeds 8 bits"))?);
        }
    }
    Ok(())
}

fn octets_exact<const N: usize>(body: &Asn1<'_>) -> Result<[u8; N], AttestError> {
    match body {
        Asn1::Primitive(0x04, content) => <[u8; N]>::try_from(*content)
            .map_err(|_| invalid("SGX octet string has the wrong length")),
        _ => Err(invalid("SGX value must be an OCTET STRING")),
    }
}

/// Extracts the PCK SGX extension from a verified PCK leaf certificate DER.
///
/// # Errors
/// Returns [`AttestError::InvalidQuote`] when the certificate or the extension is malformed.
pub fn pck_sgx_extension(pck_der: &[u8]) -> Result<SgxPckExtension, AttestError> {
    let cert = parse_cert(pck_der)?;
    let value = unique_extension(&cert, OID_INTEL_SGX_PCK)?
        .ok_or_else(|| invalid("PCK leaf lacks the SGX extension"))?;
    parse_pck_sgx_extension(value)
}

/// Splits a signed collateral document, verifies its ECDSA P-256 signature over the exact raw
/// member bytes, and returns the verified member value.
fn open_signed<'a>(
    json: &'a [u8],
    member: &str,
    signer_point: &[u8],
) -> Result<Json<'a>, AttestError> {
    let Json::Object(members) = Scanner::parse_document(json)? else {
        return Err(invalid("collateral must be a JSON object"));
    };
    let mut body: Option<Member<'a>> = None;
    let mut signature: Option<String> = None;
    for item in members {
        if item.key == member {
            body = Some(item);
        } else if item.key == "signature" {
            let Json::Text(text) = item.value else {
                return Err(invalid("collateral signature must be a JSON string"));
            };
            signature = Some(text);
        } else {
            return Err(invalid("collateral holds an unexpected member"));
        }
    }
    let body = body.ok_or_else(|| invalid("collateral is missing its signed member"))?;
    let signature = signature.ok_or_else(|| invalid("collateral is missing its signature"))?;
    if signature.len() != SIGNATURE_HEX_LEN {
        return Err(invalid("collateral signature must be 128 hex characters"));
    }
    let raw_signature =
        hex::decode(&signature).map_err(|_| invalid("collateral signature is not hex"))?;
    UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, signer_point)
        .verify(body.raw, &raw_signature)
        .map_err(|_| invalid("collateral signature does not verify"))?;
    Ok(body.value)
}

/// Verifies the TCB Signing certificate under the pinned Intel root and returns its key point.
fn signing_point(trust: &CollateralTrust<'_>) -> Result<Vec<u8>, AttestError> {
    let key = verify_x509_chain(
        CertRole::IntelTcbSigning,
        &[trust.signing_der.to_vec()],
        trust.intel_root_der,
        trust.revocation,
        trust.now_unix,
    )?;
    Ok(key.public_point)
}

fn to_unix(now_unix: u64) -> Result<i64, AttestError> {
    i64::try_from(now_unix).map_err(|_| invalid("verification clock is out of range"))
}

/// Requires `issueDate <= now <= nextUpdate` for one collateral document.
fn check_window(body: &Json<'_>, now: i64) -> Result<(), AttestError> {
    let issue = parse_rfc3339_utc(body.field("issueDate")?.text()?)?;
    let next = parse_rfc3339_utc(body.field("nextUpdate")?.text()?)?;
    if issue > next || issue > now || now > next {
        return Err(invalid(
            "collateral is outside its issueDate and nextUpdate window",
        ));
    }
    Ok(())
}

fn evaluation_number(body: &Json<'_>, trust: &CollateralTrust<'_>) -> Result<u32, AttestError> {
    let number = u32::try_from(body.field("tcbEvaluationDataNumber")?.uint()?)
        .map_err(|_| invalid("tcbEvaluationDataNumber exceeds 32 bits"))?;
    if trust
        .min_evaluation_data_number
        .is_some_and(|floor| number < floor)
    {
        return Err(invalid("tcbEvaluationDataNumber is below the policy floor"));
    }
    Ok(number)
}

fn check_status(status: TcbStatus, trust: &CollateralTrust<'_>) -> Result<(), AttestError> {
    if trust
        .allowed_statuses
        .iter()
        .any(|allowed| allowed == status.as_str())
    {
        Ok(())
    } else {
        Err(invalid("TCB status is not allowed by the policy"))
    }
}

fn hex_field<const N: usize>(body: &Json<'_>, key: &str) -> Result<[u8; N], AttestError> {
    let text = body.field(key)?.text()?;
    if text.len() != N.checked_mul(2).unwrap_or_default() {
        return Err(invalid("collateral hex field has the wrong length"));
    }
    let bytes = hex::decode(text).map_err(|_| invalid("collateral hex field is malformed"))?;
    <[u8; N]>::try_from(bytes.as_slice()).map_err(|_| invalid("collateral hex field is malformed"))
}

fn svn_components(body: &Json<'_>, key: &str) -> Result<[u8; 16], AttestError> {
    let items = body.field(key)?.array()?;
    if items.len() != 16 {
        return Err(invalid("TCB level must hold 16 components"));
    }
    let mut out = [0u8; 16];
    for (slot, item) in out.iter_mut().zip(items.iter()) {
        *slot = u8::try_from(item.field("svn")?.uint()?)
            .map_err(|_| invalid("TCB component exceeds 8 bits"))?;
    }
    Ok(out)
}

struct TcbLevel {
    sgx: [u8; 16],
    pcesvn: u16,
    tdx: [u8; 16],
    status: TcbStatus,
}

fn parse_status(level: &Json<'_>) -> Result<TcbStatus, AttestError> {
    TcbStatus::parse(level.field("tcbStatus")?.text()?)
        .ok_or_else(|| invalid("collateral holds an unknown tcbStatus"))
}

fn parse_tdx_level(level: &Json<'_>) -> Result<TcbLevel, AttestError> {
    let tcb = level.field("tcb")?;
    Ok(TcbLevel {
        sgx: svn_components(tcb, "sgxtcbcomponents")?,
        pcesvn: u16::try_from(tcb.field("pcesvn")?.uint()?)
            .map_err(|_| invalid("PCESVN level exceeds 16 bits"))?,
        tdx: svn_components(tcb, "tdxtcbcomponents")?,
        status: parse_status(level)?,
    })
}

/// Verifies a signed Intel `TCBInfo` v3 (`id == "TDX"`) for one quote.
///
/// Checks the signature, the issue window, the evaluation floor, `fmspc`, and `pceId`. It then
/// selects the first `tcbLevel` that the PCK and the quote TCB both meet, and requires that
/// level's status to be allowed. For a versioned TDX module (`TEE_TCB_SVN[1] > 0`), it also
/// matches the module identity and its first matching `tcbLevel`.
///
/// # Errors
/// Returns [`AttestError::InvalidQuote`] when any signature, window, identity, or status check
/// fails. A later lower level never rescues a failing first match.
pub fn verify_intel_tcb_info(
    tcb_info_json: &[u8],
    trust: &CollateralTrust<'_>,
    quote: &QuoteTcbInputs,
) -> Result<u32, AttestError> {
    let point = signing_point(trust)?;
    let body = open_signed(tcb_info_json, "tcbInfo", &point)?;
    check_window(&body, to_unix(trust.now_unix)?)?;
    if body.field("id")?.text()? != "TDX" || body.field("version")?.uint()? != 3 {
        return Err(invalid("TCBInfo must be id TDX version 3"));
    }
    if body.field("tcbType")?.uint()? != 0 {
        return Err(invalid("TCBInfo tcbType must be 0"));
    }
    if hex_field::<6>(&body, "fmspc")? != quote.pck.fmspc
        || hex_field::<2>(&body, "pceId")? != quote.pck.pceid
    {
        return Err(invalid("TCBInfo FMSPC or PCEID does not match the PCK"));
    }
    let number = evaluation_number(&body, trust)?;

    let levels = body.field("tcbLevels")?.array()?;
    let first = levels
        .iter()
        .map(parse_tdx_level)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .find(|level| tcb_level_matches(level, quote))
        .ok_or_else(|| invalid("no TCB level matches the PCK and the quote"))?;
    check_status(first.status, trust)?;

    if quote.tee_tcb_svn.get(1).is_some_and(|svn| *svn > 0) {
        verify_tdx_module(&body, quote, trust)?;
    } else {
        let base_module = body.field("tdxModule")?;
        check_tdx_module_fields(base_module, quote)?;
    }
    Ok(number)
}

fn tcb_level_matches(level: &TcbLevel, quote: &QuoteTcbInputs) -> bool {
    let sgx_ok = quote
        .pck
        .sgx_tcb
        .iter()
        .zip(level.sgx.iter())
        .all(|(have, need)| have >= need);
    let tdx_start = if quote.tee_tcb_svn.get(1).is_some_and(|v| *v > 0) {
        2
    } else {
        0
    };
    let tdx_ok = quote
        .tee_tcb_svn
        .get(tdx_start..)
        .zip(level.tdx.get(tdx_start..))
        .is_some_and(|(have, need)| have.iter().zip(need.iter()).all(|(h, n)| h >= n));
    sgx_ok && tdx_ok && quote.pck.pcesvn >= level.pcesvn
}

fn check_tdx_module_fields(module: &Json<'_>, quote: &QuoteTcbInputs) -> Result<(), AttestError> {
    let mrsigner: [u8; 48] = hex_field(module, "mrsigner")?;
    if mrsigner != quote.mr_signer_seam {
        return Err(invalid("TDX module MRSIGNER does not match MRSIGNERSEAM"));
    }
    let attributes: [u8; 8] = hex_field(module, "attributes")?;
    let mask: [u8; 8] = hex_field(module, "attributesMask")?;
    for ((have, want), bits) in quote
        .seam_attributes
        .iter()
        .zip(attributes.iter())
        .zip(mask.iter())
    {
        if (have & bits) != (want & bits) {
            return Err(invalid("TDX module attributes do not match SEAMATTRIBUTES"));
        }
    }
    Ok(())
}

fn verify_tdx_module(
    body: &Json<'_>,
    quote: &QuoteTcbInputs,
    trust: &CollateralTrust<'_>,
) -> Result<(), AttestError> {
    let wanted = format!(
        "TDX_{:02X}",
        quote.tee_tcb_svn.get(1).copied().unwrap_or_default()
    );
    let identities = body.field("tdxModuleIdentities")?.array()?;
    let identity = identities
        .iter()
        .find(|item| {
            item.field("id")
                .and_then(Json::text)
                .is_ok_and(|id| id == wanted)
        })
        .ok_or_else(|| invalid("TDX module identity is absent from TCBInfo"))?;
    let mrsigner: [u8; 48] = hex_field(identity, "mrsigner")?;
    if mrsigner != quote.mr_signer_seam {
        return Err(invalid("TDX module MRSIGNER does not match MRSIGNERSEAM"));
    }
    let attributes: [u8; 8] = hex_field(identity, "attributes")?;
    let mask: [u8; 8] = hex_field(identity, "attributesMask")?;
    for ((have, want), bits) in quote
        .seam_attributes
        .iter()
        .zip(attributes.iter())
        .zip(mask.iter())
    {
        if have & bits != want & bits {
            return Err(invalid("TDX module attributes do not match SEAMATTRIBUTES"));
        }
    }
    let levels = identity.field("tcbLevels")?.array()?;
    let module_svn = quote.tee_tcb_svn.first().copied().unwrap_or_default();
    let mut selected = None;
    for level in levels {
        let isvsvn = u8::try_from(level.field("tcb")?.field("isvsvn")?.uint()?)
            .map_err(|_| invalid("TDX module isvsvn exceeds 8 bits"))?;
        if selected.is_none() && module_svn >= isvsvn {
            selected = Some(parse_status(level)?);
        }
    }
    let status = selected.ok_or_else(|| invalid("no TDX module level matches TEE_TCB_SVN"))?;
    check_status(status, trust)
}

/// Verifies a signed Intel `enclaveIdentity` v2 (`id == "TD_QE"`) for the quote's `TD_QE`.
///
/// Checks the signature, the issue window, the evaluation floor, `MRSIGNER`, the masked
/// `MISCSELECT` and `ATTRIBUTES`, `ISVPRODID == 2`, and the first `tcbLevel` whose `isvsvn` the
/// `TD_QE` meets, which must carry an allowed status.
///
/// # Errors
/// Returns [`AttestError::InvalidQuote`] when any check fails.
pub fn verify_intel_qe_identity(
    qe_identity_json: &[u8],
    trust: &CollateralTrust<'_>,
    qe_report: &[u8],
) -> Result<u32, AttestError> {
    let point = signing_point(trust)?;
    let body = open_signed(qe_identity_json, "enclaveIdentity", &point)?;
    check_window(&body, to_unix(trust.now_unix)?)?;
    if body.field("id")?.text()? != "TD_QE" || body.field("version")?.uint()? != 2 {
        return Err(invalid("enclaveIdentity must be id TD_QE version 2"));
    }
    let number = evaluation_number(&body, trust)?;
    let mrsigner: [u8; 32] = hex_field(&body, "mrsigner")?;
    let report_mrsigner = report_bytes::<32>(qe_report, 128)?;
    if mrsigner != report_mrsigner {
        return Err(invalid(
            "PCS QE identity MRSIGNER does not match the TD_QE report",
        ));
    }
    let misc: [u8; 4] = hex_field(&body, "miscselect")?;
    let misc_mask: [u8; 4] = hex_field(&body, "miscselectMask")?;
    if masked_differs(&misc, &report_bytes::<4>(qe_report, 16)?, &misc_mask) {
        return Err(invalid("TD_QE MISCSELECT does not match the PCS identity"));
    }
    let attributes: [u8; 16] = hex_field(&body, "attributes")?;
    let attr_mask: [u8; 16] = hex_field(&body, "attributesMask")?;
    if masked_differs(&attributes, &report_bytes::<16>(qe_report, 48)?, &attr_mask) {
        return Err(invalid("TD_QE ATTRIBUTES do not match the PCS identity"));
    }
    let product = u16::try_from(body.field("isvprodid")?.uint()?)
        .map_err(|_| invalid("enclaveIdentity isvprodid exceeds 16 bits"))?;
    if product != 2 || u16::from_le_bytes(report_bytes::<2>(qe_report, 256)?) != product {
        return Err(invalid("TD_QE ISVPRODID does not match the PCS identity"));
    }
    let svn = u16::from_le_bytes(report_bytes::<2>(qe_report, 258)?);
    let mut selected = None;
    for level in body.field("tcbLevels")?.array()? {
        let isvsvn = u16::try_from(level.field("tcb")?.field("isvsvn")?.uint()?)
            .map_err(|_| invalid("TD_QE isvsvn exceeds 16 bits"))?;
        if selected.is_none() && svn >= isvsvn {
            selected = Some(parse_status(level)?);
        }
    }
    check_status(
        selected.ok_or_else(|| invalid("no TD_QE level matches the report ISVSVN"))?,
        trust,
    )?;
    Ok(number)
}

fn masked_differs<const N: usize>(a: &[u8; N], b: &[u8; N], mask: &[u8; N]) -> bool {
    a.iter()
        .zip(b.iter())
        .zip(mask.iter())
        .any(|((x, y), m)| x & m != y & m)
}

fn report_bytes<const N: usize>(buf: &[u8], start: usize) -> Result<[u8; N], AttestError> {
    let end = start
        .checked_add(N)
        .ok_or_else(|| invalid("TD_QE report bounds are invalid"))?;
    let slice = buf
        .get(start..end)
        .ok_or_else(|| invalid("TD_QE report is truncated"))?;
    <[u8; N]>::try_from(slice).map_err(|_| invalid("TD_QE report is truncated"))
}

/// Verifies both Intel collateral documents for one TDX quote.
///
/// # Errors
/// Returns [`AttestError::InvalidQuote`] when either document fails. The `TCBInfo` check runs
/// first, then the `enclaveIdentity` check.
pub fn evaluate_tdx_pcs_collateral(
    tcb_info_json: &[u8],
    qe_identity_json: &[u8],
    trust: &CollateralTrust<'_>,
    quote: &QuoteTcbInputs,
    qe_report: &[u8],
) -> Result<(), AttestError> {
    verify_intel_tcb_info(tcb_info_json, trust, quote)?;
    verify_intel_qe_identity(qe_identity_json, trust, qe_report)?;
    Ok(())
}

#[cfg(test)]
mod tests;
