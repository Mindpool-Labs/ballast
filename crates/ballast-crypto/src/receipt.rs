// SPDX-License-Identifier: Apache-2.0

//! Ed25519 instance keys, receipt and attestation signing, and OAGS grant envelopes.
//!
//! Signed bytes come from the `ballast-core` payload types. Each payload adds its
//! own domain prefix. This module only signs and verifies those bytes.

use aws_lc_rs::digest::{Context, SHA512};
use aws_lc_rs::rand::SystemRandom;
use aws_lc_rs::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};
use ballast_core::schema::{
    AttestationBundlePayloadV1, AttestationBundleV1, InferenceReceiptPayloadV1, InferenceReceiptV1,
    GRANT_DOMAIN,
};
use ballast_core::secrets::SecretBytes;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine as _;

use crate::{fixed, sha256, CryptoError, Result};

const PUBLIC_KEY_LEN: usize = 32;
const SIGNATURE_LEN: usize = 64;
/// Maximum `X-OAGS-Grant` header size in bytes.
pub const MAX_GRANT_ENVELOPE_BYTES: usize = 8 * 1024;

/// Ed25519 signing key with its PKCS#8 encoding kept in a zeroized buffer.
pub struct Ed25519Keypair {
    pub hybrid: Option<MlDsa87Keypair>,
    pkcs8: SecretBytes,
    pair: Ed25519KeyPair,
    verifying_key: [u8; PUBLIC_KEY_LEN],
}

impl Ed25519Keypair {
    /// Generates a fresh keypair from the operating system random source.
    ///
    /// # Errors
    /// Returns [`CryptoError::KeyRejected`] when generation or parsing fails.
    pub fn generate() -> Result<Self> {
        let document = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new())
            .map_err(|_| CryptoError::KeyRejected)?;
        Self::from_pkcs8_bytes(document.as_ref())
    }

    /// Loads a keypair from PKCS#8 v2 bytes.
    ///
    /// # Errors
    /// Returns [`CryptoError::KeyRejected`] when the bytes are not a valid Ed25519 PKCS#8 key.
    pub fn from_pkcs8_bytes(pkcs8: &[u8]) -> Result<Self> {
        let pair = Ed25519KeyPair::from_pkcs8(pkcs8).map_err(|_| CryptoError::KeyRejected)?;
        let verifying_key = {
            let public = pair.public_key().as_ref();
            if public.len() != PUBLIC_KEY_LEN {
                return Err(CryptoError::KeyRejected);
            }
            fixed(public)
        };
        Ok(Self {
            hybrid: None,
            pkcs8: SecretBytes::new(pkcs8.to_vec()),
            pair,
            verifying_key,
        })
    }

    /// Returns the PKCS#8 encoding of the signing key.
    #[must_use]
    pub fn pkcs8_bytes(&self) -> &[u8] {
        self.pkcs8.as_slice()
    }

    /// Returns the 32-byte Ed25519 verifying key.
    #[must_use]
    pub const fn verifying_key_bytes(&self) -> [u8; PUBLIC_KEY_LEN] {
        self.verifying_key
    }

    /// Returns the standard base64 encoding of the verifying key.
    #[must_use]
    pub fn verifying_key_base64(&self) -> String {
        STANDARD.encode(self.verifying_key)
    }

    /// Returns the lowercase hex SHA-256 of the raw verifying key.
    ///
    /// This value is the grant `audience` for this boot's instance key.
    #[must_use]
    pub fn verifying_key_sha256_hex(&self) -> String {
        hex::encode(sha256(&self.verifying_key))
    }

    fn sign_message(&self, message: &[u8]) -> [u8; SIGNATURE_LEN] {
        fixed(self.pair.sign(message).as_ref())
    }
}

impl std::fmt::Debug for Ed25519Keypair {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ed25519Keypair")
            .field("verifying_key_sha256", &self.verifying_key_sha256_hex())
            .finish_non_exhaustive()
    }
}

/// Parses a standard base64 Ed25519 verifying key into 32 bytes.
///
/// # Errors
/// Returns [`CryptoError::Base64`] when the input is not 32 bytes of standard base64.
pub fn parse_verifying_key_base64(value: &str) -> Result<[u8; PUBLIC_KEY_LEN]> {
    let bytes = STANDARD
        .decode(value)
        .map_err(|_| CryptoError::Base64("verifying key"))?;
    <[u8; PUBLIC_KEY_LEN]>::try_from(bytes.as_slice())
        .map_err(|_| CryptoError::Base64("verifying key length"))
}

/// Signs an unsigned receipt payload and returns the standard base64 signature.
///
/// # Errors
/// Returns [`CryptoError::Schema`] when the payload fails validation.
pub fn sign_receipt(
    keypair: &Ed25519Keypair,
    payload: &InferenceReceiptPayloadV1,
) -> Result<String> {
    let message = payload
        .signing_bytes()
        .map_err(|err| CryptoError::Schema(err.to_string()))?;
    Ok(STANDARD.encode(keypair.sign_message(&message)))
}

/// Verifies a signed receipt against a raw 32-byte Ed25519 verifying key.
///
/// # Errors
/// Returns [`CryptoError`] when the key or signature is malformed, or the signature does not verify.
pub fn verify_receipt(verifying_key: &[u8], receipt: &InferenceReceiptV1) -> Result<()> {
    verify_bound_receipt(verifying_key, receipt, None)
}
/// # Errors
/// Rejects missing, unexpected, or invalid signatures.
pub fn verify_bound_receipt(
    verifying_key: &[u8],
    receipt: &InferenceReceiptV1,
    pq: Option<&str>,
) -> Result<()> {
    let message = receipt
        .payload()
        .signing_bytes()
        .map_err(|err| CryptoError::Schema(err.to_string()))?;
    verify_pq(
        pq,
        receipt.mldsa87_signature_base64.as_deref(),
        &pq_message(&message, false)?,
    )?;
    verify_message(
        verifying_key,
        &message,
        &decode_signature(&receipt.signature_base64)?,
    )
}

/// Signs an unsigned attestation payload and returns the standard base64 signature.
///
/// # Errors
/// Returns [`CryptoError::Schema`] when the payload fails validation.
pub fn sign_attestation(
    keypair: &Ed25519Keypair,
    payload: &AttestationBundlePayloadV1,
) -> Result<String> {
    let message = payload
        .signing_bytes()
        .map_err(|err| CryptoError::Schema(err.to_string()))?;
    Ok(STANDARD.encode(keypair.sign_message(&message)))
}

/// Verifies a signed attestation bundle against a raw 32-byte Ed25519 verifying key.
///
/// # Errors
/// Returns [`CryptoError`] when the key or signature is malformed, or the signature does not verify.
pub fn verify_attestation(verifying_key: &[u8], bundle: &AttestationBundleV1) -> Result<()> {
    let message = bundle
        .payload()
        .signing_bytes()
        .map_err(|err| CryptoError::Schema(err.to_string()))?;
    verify_pq(
        bundle.mldsa87_verifying_key_base64.as_deref(),
        bundle.mldsa87_signature_base64.as_deref(),
        &pq_message(&message, true)?,
    )?;
    verify_message(
        verifying_key,
        &message,
        &decode_signature(&bundle.signature_base64)?,
    )?;
    if bundle.mldsa87_verifying_key_base64.is_some() {
        verify_report_binding(bundle)?;
    }
    Ok(())
}

/// Builds an `X-OAGS-Grant` envelope: `b64url(raw_json).b64url(signature)`.
///
/// The signature covers `GRANT_DOMAIN || raw_json`. The bytes are signed as given, so
/// the verifier never re-serializes the grant.
///
/// # Errors
/// Returns [`CryptoError::GrantEnvelope`] when the envelope would exceed the header cap.
pub fn sign_grant_envelope(issuer: &Ed25519Keypair, raw_json: &[u8]) -> Result<String> {
    let mut message = Vec::with_capacity(GRANT_DOMAIN.len().saturating_add(raw_json.len()));
    message.extend_from_slice(GRANT_DOMAIN);
    message.extend_from_slice(raw_json);
    let signature = issuer.sign_message(&message);
    let envelope = format!(
        "{}.{}",
        URL_SAFE_NO_PAD.encode(raw_json),
        URL_SAFE_NO_PAD.encode(signature)
    );
    if envelope.len() > MAX_GRANT_ENVELOPE_BYTES {
        return Err(CryptoError::GrantEnvelope("exceeds 8 KiB header cap"));
    }
    Ok(envelope)
}

/// Verifies an `X-OAGS-Grant` envelope and returns the raw grant JSON bytes.
///
/// The caller parses the returned bytes strictly. This function checks only the envelope
/// shape, the header size cap, and the Ed25519 signature.
///
/// # Errors
/// Returns [`CryptoError`] when the envelope is malformed, oversized, or not signed by `issuer_key`.
pub fn verify_grant_envelope(issuer_key: &[u8], envelope: &str) -> Result<Vec<u8>> {
    if envelope.len() > MAX_GRANT_ENVELOPE_BYTES {
        return Err(CryptoError::GrantEnvelope("exceeds 8 KiB header cap"));
    }
    let mut parts = envelope.split('.');
    let (Some(payload_b64), Some(signature_b64), None) = (parts.next(), parts.next(), parts.next())
    else {
        return Err(CryptoError::GrantEnvelope("expected exactly two segments"));
    };
    let payload = URL_SAFE_NO_PAD
        .decode(payload_b64)
        .map_err(|_| CryptoError::GrantEnvelope("payload is not unpadded base64url"))?;
    let signature = URL_SAFE_NO_PAD
        .decode(signature_b64)
        .map_err(|_| CryptoError::GrantEnvelope("signature is not unpadded base64url"))?;

    let mut message = Vec::with_capacity(GRANT_DOMAIN.len().saturating_add(payload.len()));
    message.extend_from_slice(GRANT_DOMAIN);
    message.extend_from_slice(&payload);
    verify_message(issuer_key, &message, &signature)?;
    Ok(payload)
}

/// Computes SHA-512 over the concatenation of `chunks`, without copying them together.
///
/// Used for the attestation `report_data` binding.
#[must_use]
pub fn sha512_chunks(chunks: &[&[u8]]) -> [u8; 64] {
    let mut ctx = Context::new(&SHA512);
    for chunk in chunks {
        ctx.update(chunk);
    }
    fixed(ctx.finish().as_ref())
}

fn decode_signature(value: &str) -> Result<Vec<u8>> {
    STANDARD
        .decode(value)
        .map_err(|_| CryptoError::Base64("signature"))
}

fn clearance_message(audience: &str, digest: &str) -> Vec<u8> {
    format!("ballast:restriction-clearance:v1\0{audience}\0{digest}").into_bytes()
}
/// Signs a local decision to discard older restrictions for this boot and exact snapshot.
#[must_use]
pub fn sign_restriction_clearance(
    owner: &Ed25519Keypair,
    audience: &str,
    digest: &str,
) -> [u8; 64] {
    owner.sign_message(&clearance_message(audience, digest))
}
/// # Errors
/// Rejects a signature from another owner, snapshot or boot.
pub fn verify_restriction_clearance(
    key: &[u8; 32],
    audience: &str,
    digest: &str,
    signature: &[u8],
) -> Result<()> {
    verify_message(key, &clearance_message(audience, digest), signature)
}

fn verify_message(verifying_key: &[u8], message: &[u8], signature: &[u8]) -> Result<()> {
    if verifying_key.len() != PUBLIC_KEY_LEN {
        return Err(CryptoError::KeyRejected);
    }
    if signature.len() != SIGNATURE_LEN {
        return Err(CryptoError::SignatureInvalid);
    }
    UnparsedPublicKey::new(&ED25519, verifying_key)
        .verify(message, signature)
        .map_err(|_| CryptoError::SignatureInvalid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ballast_core::schema::{
        InferenceReceiptPayloadV1, ReceiptOutcome, WeightVerificationMode,
        ATTESTATION_SCHEMA_VERSION, RECEIPT_SCHEMA_VERSION,
    };
    use ballast_core::AssuranceTier;
    use std::error::Error;

    /// RFC 8032 section 7.1, test 1 (empty message). PKCS#8 wrapper prefix plus seed.
    const RFC8032_SEED_HEX: &str =
        "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60";
    const RFC8032_PUBLIC_HEX: &str =
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a";
    const RFC8032_SIGNATURE_HEX: &str = "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b";
    const PKCS8_PREFIX_HEX: &str = "302e020100300506032b657004220420";

    fn hex64(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn rfc8032_keypair() -> std::result::Result<Ed25519Keypair, Box<dyn Error>> {
        let pkcs8 = hex::decode(format!("{PKCS8_PREFIX_HEX}{RFC8032_SEED_HEX}"))?;
        Ok(Ed25519Keypair::from_pkcs8_bytes(&pkcs8)?)
    }

    fn receipt_payload() -> InferenceReceiptPayloadV1 {
        InferenceReceiptPayloadV1 {
            schema_version: RECEIPT_SCHEMA_VERSION.to_owned(),
            seq: 1,
            prev_receipt_sha256: None,
            receipt_id: "rcp_01J0000000000000000000000".to_owned(),
            request_id: "req_01J0000000000000000000000".to_owned(),
            grant_id: "grt_01J0000000000000000000000".to_owned(),
            tenant_id_hmac: hex64('a'),
            model_id: "meta-llama-3-8b".to_owned(),
            weight_verification: WeightVerificationMode::PinnedLocalDir,
            model_manifest_sha256: hex64('b'),
            assurance_tier: AssuranceTier::SovereignLocal,
            fips_mode: false,
            reserved_tokens: 1536,
            prompt_tokens: Some(128),
            completion_tokens: Some(64),
            outcome: ReceiptOutcome::Succeeded,
            response_envelope_sha256: None,
            issued_at_unix: 1_765_200_012,
            adapter_manifest_sha256: None,
        }
    }

    fn attestation_payload(verifying_key_base64: String) -> AttestationBundlePayloadV1 {
        AttestationBundlePayloadV1 {
            schema_version: ATTESTATION_SCHEMA_VERSION.to_owned(),
            assurance_tier: AssuranceTier::SovereignLocal,
            hardware_tee: "none".to_owned(),
            fips_mode: false,
            weight_verification: WeightVerificationMode::MeasuredLocalDir,
            model_id: "meta-llama-3-8b".to_owned(),
            image_digest: None,
            model_manifest_sha256: hex64('c'),
            tls_spki_sha256: hex64('d'),
            mldsa87_verifying_key_base64: None,
            mlkem1024_public_key_base64: None,
            pq_hpke_public_key_base64: None,
            hpke_public_key_base64: None,
            receipt_verifying_key_base64: verifying_key_base64,
            nonce: "00112233445566778899aabbccddeeff".to_owned(),
            issued_at_unix: 1_765_200_000,
            tee_quote_base64: None,
            gpu_attestation: None,
            additional_gpu_attestations: None,
            lora_adapters: Vec::new(),
        }
    }

    #[test]
    fn rfc8032_vector_signs_and_verifies() -> std::result::Result<(), Box<dyn Error>> {
        let keypair = rfc8032_keypair()?;
        assert_eq!(
            hex::encode(keypair.verifying_key_bytes()),
            RFC8032_PUBLIC_HEX
        );
        let signature = keypair.sign_message(b"");
        assert_eq!(hex::encode(signature), RFC8032_SIGNATURE_HEX);
        verify_message(&keypair.verifying_key_bytes(), b"", &signature)?;
        Ok(())
    }

    #[test]
    fn keypair_roundtrips_through_pkcs8_and_exposes_encodings(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let generated = Ed25519Keypair::generate()?;
        let restored = Ed25519Keypair::from_pkcs8_bytes(generated.pkcs8_bytes())?;
        assert_eq!(
            restored.verifying_key_bytes(),
            generated.verifying_key_bytes()
        );
        assert_eq!(
            parse_verifying_key_base64(&generated.verifying_key_base64())?,
            generated.verifying_key_bytes()
        );
        assert_eq!(generated.verifying_key_sha256_hex().len(), 64);
        assert!(format!("{generated:?}").contains("verifying_key_sha256"));
        assert!(!format!("{generated:?}").contains("pkcs8"));
        Ok(())
    }

    #[test]
    fn receipt_signature_roundtrips_and_rejects_tampering(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let keypair = Ed25519Keypair::generate()?;
        let vk = keypair.verifying_key_bytes();
        let payload = receipt_payload();
        let signature = sign_receipt(&keypair, &payload)?;
        let receipt = payload.clone().into_signed(signature);
        verify_receipt(&vk, &receipt)?;

        let mut tampered = receipt.clone();
        tampered.reserved_tokens = 1537;
        assert_eq!(
            verify_receipt(&vk, &tampered),
            Err(CryptoError::SignatureInvalid)
        );

        let other = Ed25519Keypair::generate()?;
        assert_eq!(
            verify_receipt(&other.verifying_key_bytes(), &receipt),
            Err(CryptoError::SignatureInvalid)
        );
        Ok(())
    }

    #[test]
    fn attestation_signature_roundtrips_and_rejects_tampering(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let keypair = Ed25519Keypair::generate()?;
        let vk = keypair.verifying_key_bytes();
        let payload = attestation_payload(keypair.verifying_key_base64());
        let signature = sign_attestation(&keypair, &payload)?;
        let bundle = payload.into_signed(signature);
        verify_attestation(&vk, &bundle)?;

        let mut tampered = bundle;
        tampered.nonce = "ffeeddccbbaa99887766554433221100".to_owned();
        assert_eq!(
            verify_attestation(&vk, &tampered),
            Err(CryptoError::SignatureInvalid)
        );
        Ok(())
    }

    #[test]
    fn grant_envelope_roundtrips_and_rejects_tampering() -> std::result::Result<(), Box<dyn Error>>
    {
        let issuer = Ed25519Keypair::generate()?;
        let raw = br#"{"schema_version":"oags.inference-grant.v1"}"#;
        let envelope = sign_grant_envelope(&issuer, raw)?;
        assert_eq!(
            verify_grant_envelope(&issuer.verifying_key_bytes(), &envelope)?,
            raw
        );

        let (payload_b64, sig_b64) = envelope.split_once('.').ok_or("missing separator")?;
        let altered = URL_SAFE_NO_PAD.encode(br#"{"schema_version":"oags.inference-grant.v2"}"#);
        let forged = format!("{altered}.{sig_b64}");
        assert_eq!(
            verify_grant_envelope(&issuer.verifying_key_bytes(), &forged),
            Err(CryptoError::SignatureInvalid)
        );
        assert!(verify_grant_envelope(&issuer.verifying_key_bytes(), payload_b64).is_err());
        assert!(
            verify_grant_envelope(&issuer.verifying_key_bytes(), &format!("{envelope}.x")).is_err()
        );
        assert!(verify_grant_envelope(&issuer.verifying_key_bytes(), "a.b").is_err());
        assert!(verify_grant_envelope(
            &issuer.verifying_key_bytes(),
            &"A".repeat(MAX_GRANT_ENVELOPE_BYTES.saturating_add(1))
        )
        .is_err());

        let other = Ed25519Keypair::generate()?;
        assert_eq!(
            verify_grant_envelope(&other.verifying_key_bytes(), &envelope),
            Err(CryptoError::SignatureInvalid)
        );
        Ok(())
    }

    #[test]
    fn sha512_chunks_matches_single_buffer_and_fips_vector() {
        assert_eq!(
            hex::encode(sha512_chunks(&[b"abc"])),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );
        assert_eq!(sha512_chunks(&[b"ab", b"c"]), sha512_chunks(&[b"abc"]));
    }
}

use aws_lc_rs::signature::{ParsedPublicKey, PqdsaKeyPair, ML_DSA_87, ML_DSA_87_SIGNING};
pub const MAX_RECEIPT_HEADER_BYTES: usize = 12 * 1024;

pub struct MlDsa87Keypair(PqdsaKeyPair);
impl std::fmt::Debug for MlDsa87Keypair {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MlDsa87Keypair([REDACTED])")
    }
}
fn pq_message(bytes: &[u8], bundle: bool) -> Result<Vec<u8>> {
    let (ed, pq): (&[u8], &[u8]) = if bundle {
        (
            ballast_core::schema::ATTESTATION_DOMAIN,
            b"ballast:attest:mldsa87:v1\0",
        )
    } else {
        (
            ballast_core::schema::RECEIPT_DOMAIN,
            b"ballast:receipt:mldsa87:v1\0",
        )
    };
    Ok([
        pq,
        bytes
            .strip_prefix(ed)
            .ok_or(CryptoError::SignatureInvalid)?,
    ]
    .concat())
}
impl MlDsa87Keypair {
    /// # Errors
    /// Fails if key generation fails.
    pub fn generate() -> Result<Self> {
        PqdsaKeyPair::generate(&ML_DSA_87_SIGNING)
            .map(Self)
            .map_err(|_| CryptoError::KeyRejected)
    }
    #[must_use]
    pub fn public_key(&self) -> &[u8] {
        self.0.public_key().as_ref()
    }
    /// # Errors
    /// Rejects malformed domain prefixes or signing failure.
    pub fn sign(&self, bytes: &[u8], bundle: bool) -> Result<String> {
        let mut sig = vec![0; 4627];
        if self
            .0
            .sign(&pq_message(bytes, bundle)?, &mut sig)
            .map_err(|_| CryptoError::SignatureInvalid)?
            != 4627
        {
            return Err(CryptoError::SignatureInvalid);
        }
        Ok(STANDARD.encode(sig))
    }
}
fn verify_pq(pk: Option<&str>, sig: Option<&str>, msg: &[u8]) -> Result<()> {
    let bad = CryptoError::SignatureInvalid;
    match (pk, sig) {
        (None, None) => Ok(()),
        (Some(key), Some(signature)) => {
            let key = STANDARD.decode(key).map_err(|_| CryptoError::KeyRejected)?;
            let sig = STANDARD
                .decode(signature)
                .map_err(|_| CryptoError::SignatureInvalid)?;
            if key.len() != 2592 || sig.len() != 4627 {
                return Err(bad);
            }
            ParsedPublicKey::new(&ML_DSA_87, key)
                .map_err(|_| CryptoError::KeyRejected)?
                .verify_sig(msg, &sig)
                .map_err(|_| bad)
        }
        _ => Err(bad),
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VerificationPolicy {
    pub require_hybrid: bool,
    pub pin: Option<String>,
    pub tls: crate::tls::PqTlsPolicy,
}
impl VerificationPolicy {
    /// # Errors
    /// Rejects a missing or mismatched authenticated key.
    pub fn check(&self, b: &AttestationBundleV1) -> Result<()> {
        let l5 = self.tls == crate::tls::PqTlsPolicy::RequirePqL5;
        if l5 && b.mlkem1024_public_key_base64.is_none() {
            return Err(CryptoError::KeyRejected);
        }
        if self.require_hybrid || self.pin.is_some() || l5 {
            let pk = STANDARD
                .decode(
                    b.mldsa87_verifying_key_base64
                        .as_deref()
                        .ok_or(CryptoError::KeyRejected)?,
                )
                .map_err(|_| CryptoError::KeyRejected)?;
            if b.mldsa87_signature_base64.is_none()
                || self
                    .pin
                    .as_ref()
                    .is_some_and(|p| !p.eq_ignore_ascii_case(&hex::encode(sha256(&pk))))
            {
                return Err(CryptoError::KeyRejected);
            }
        }
        Ok(())
    }
}

// Offline ledgers carry the signed quote but no trust anchors. Check its binding
// here. Live clients additionally verify the quote chain and policy.
fn verify_report_binding(b: &AttestationBundleV1) -> Result<()> {
    use ballast_core::{schema, AssuranceTier};
    let decode = |s: &str| STANDARD.decode(s).map_err(|_| CryptoError::KeyRejected);
    let invalid = |_: schema::SchemaError| CryptoError::KeyRejected;
    let nonce = hex::decode(&b.nonce).map_err(|_| CryptoError::KeyRejected)?;
    let hpke = b
        .hpke_public_key_base64
        .as_deref()
        .map(parse_verifying_key_base64)
        .transpose()?;
    let mut prior = schema::build_report_data_v2_transcript(
        &nonce,
        &b.tls_spki_sha256,
        &b.model_manifest_sha256,
        &parse_verifying_key_base64(&b.receipt_verifying_key_base64)?,
        hpke.as_ref(),
    )
    .map_err(invalid)?;
    if let Some(pk) = &b.pq_hpke_public_key_base64 {
        let key = crate::hpke_pq::PqRecipientPublicKey::from_bytes(&decode(pk)?)?;
        prior = schema::build_report_data_v4_transcript(
            &prior,
            &crate::hpke_pq::pq_hpke_key_binding_digest_from_public(&key),
        )
        .map_err(invalid)?;
    }
    let mut transcript = schema::build_report_data_v5_transcript(
        &prior,
        &decode(
            b.mldsa87_verifying_key_base64
                .as_deref()
                .ok_or(CryptoError::KeyRejected)?,
        )?,
        &decode(b.mlkem1024_public_key_base64.as_deref().unwrap_or_default())?,
    )
    .map_err(invalid)?;
    if b.assurance_tier == AssuranceTier::SovereignLocal {
        return if b.tee_quote_base64.is_none() && b.hardware_tee == "none" {
            Ok(())
        } else {
            Err(CryptoError::KeyRejected)
        };
    }
    let gpu = b.assurance_tier == AssuranceTier::ConfidentialGpu;
    if gpu {
        let mut entries = Vec::new();
        for e in b
            .gpu_attestation
            .iter()
            .chain(b.additional_gpu_attestations.iter().flatten())
        {
            let mut spdm = decode(&e.spdm_request_base64)?;
            spdm.extend_from_slice(&decode(&e.spdm_response_base64)?);
            let leaf = rustls_pemfile::certs(&mut e.cert_chain_pem.as_bytes())
                .next()
                .transpose()?
                .ok_or(CryptoError::KeyRejected)?;
            entries.push((spdm, leaf));
        }
        let refs = entries
            .iter()
            .map(|(s, l)| (s.as_slice(), l.as_ref()))
            .collect::<Vec<_>>();
        let binding = if let [(s, l)] = refs.as_slice() {
            schema::build_gpu_binding_input(s, l)
        } else {
            schema::build_gpu_binding_multi_input(&refs)
        }
        .map_err(invalid)?;
        transcript = schema::build_report_data_v3_transcript(&transcript, &sha256(&binding))
            .map_err(invalid)?;
    }
    let range = match (b.hardware_tee.as_str(), gpu) {
        ("sev-snp", false) | ("sev-snp-h100" | "sev-snp-b200", true) => 0x50..0x90,
        ("tdx", false) | ("tdx-h100" | "tdx-b200", true) => 568..632,
        _ => return Err(CryptoError::KeyRejected),
    };
    let quote = decode(
        b.tee_quote_base64
            .as_deref()
            .ok_or(CryptoError::KeyRejected)?,
    )?;
    if quote.get(range) != Some(sha512_chunks(&[&transcript]).as_slice()) {
        return Err(CryptoError::KeyRejected);
    }
    Ok(())
}

/// Incremental digest of the sanitized plaintext SSE bytes, including the terminal frame.
pub struct PlainStreamDigest(Context);
impl std::fmt::Debug for PlainStreamDigest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PlainStreamDigest([REDACTED])")
    }
}
impl Default for PlainStreamDigest {
    fn default() -> Self {
        Self(Context::new(&aws_lc_rs::digest::SHA256))
    }
}
impl PlainStreamDigest {
    pub fn update(&mut self, frame: &[u8]) {
        self.0.update(frame);
    }
    #[must_use]
    pub fn finish(self) -> String {
        hex::encode(self.0.finish().as_ref())
    }
}
