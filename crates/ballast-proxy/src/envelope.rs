// SPDX-License-Identifier: Apache-2.0

//! HPKE envelope handling for `POST /v1/chat/completions`.
//!
//! The request is opened with the proxy's ephemeral recipient key. The response is sealed with
//! a sender context that is built before any upstream work, so a bad response key fails early.
//! Error values here carry no plaintext and no key material.

use crate::receipt::sha256_hex;
use crate::ProxyError;
use ballast_core::schema::{
    build_hpke_request_aad, build_hpke_request_aad_v2, build_hpke_response_aad,
    parse_json_no_duplicate_keys, HpkeRequestEnvelopeV1, HpkeResponseEnvelopeV1,
    OipsLocalitySignalV1, HPKE_SCHEMA_VERSION,
};
use ballast_core::AssuranceTier;
use ballast_crypto::hpke::{
    open_once, setup_base_sender, setup_base_stream_sender, RecipientSecretKey, SenderContext,
    StreamSenderContext, HPKE_INFO_V1,
};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use zeroize::Zeroizing;

/// Longest allowed gap between the effective time and `expires_at_unix`.
pub(crate) const HPKE_MAX_TTL_SECS: u64 = 300;
/// Grace period after `expires_at_unix` during which an envelope is still accepted.
pub(crate) const HPKE_EXPIRY_GRACE_SECS: u64 = 30;

/// Reasons an HPKE envelope is refused. Each maps to one fixed status code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EnvelopeRejection {
    /// Envelope shape, base64, or key length is invalid.
    Malformed,
    /// `expires_at_unix` is outside the allowed window.
    Expired,
    /// Decrypted plaintext is larger than the request body cap.
    PlaintextTooLarge,
    /// AEAD authentication failed.
    DecryptFailed,
    /// `response_enc_pubkey` is not a usable X25519 key.
    InvalidResponseKey,
}

/// A parsed request envelope with its binary fields decoded.
#[derive(Debug)]
pub(crate) struct ParsedEnvelope {
    pub(crate) request_id: String,
    pub(crate) expires_at_unix: u64,
    pub(crate) request_enc: [u8; 32],
    pub(crate) response_enc_pubkey: [u8; 32],
    pub(crate) ciphertext: Vec<u8>,
}

/// Parses and validates the outer envelope JSON, then decodes its base64 fields.
///
/// # Errors
/// Returns [`EnvelopeRejection::Malformed`] for invalid JSON, schema, base64, or key length.
pub(crate) fn parse_envelope(bytes: &[u8]) -> Result<ParsedEnvelope, EnvelopeRejection> {
    let envelope: HpkeRequestEnvelopeV1 =
        parse_json_no_duplicate_keys(bytes).map_err(|_| EnvelopeRejection::Malformed)?;
    envelope
        .validate()
        .map_err(|_| EnvelopeRejection::Malformed)?;
    let request_enc = decode_key32(&envelope.enc_base64)?;
    let response_enc_pubkey = decode_key32(&envelope.response_enc_pubkey_base64)?;
    let ciphertext = STANDARD
        .decode(&envelope.ciphertext_base64)
        .map_err(|_| EnvelopeRejection::Malformed)?;
    Ok(ParsedEnvelope {
        request_id: envelope.request_id,
        expires_at_unix: envelope.expires_at_unix,
        request_enc,
        response_enc_pubkey,
        ciphertext,
    })
}

fn decode_key32(value: &str) -> Result<[u8; 32], EnvelopeRejection> {
    let bytes = STANDARD
        .decode(value)
        .map_err(|_| EnvelopeRejection::Malformed)?;
    <[u8; 32]>::try_from(bytes.as_slice()).map_err(|_| EnvelopeRejection::Malformed)
}

/// Checks the expiry window against the effective (monotonic) time.
///
/// # Errors
/// Returns [`EnvelopeRejection::Expired`] when the envelope is past its grace period or asks for
/// a lifetime longer than [`HPKE_MAX_TTL_SECS`].
pub(crate) fn check_window(
    expires_at_unix: u64,
    effective_now: u64,
) -> Result<(), EnvelopeRejection> {
    let within_grace = effective_now <= expires_at_unix.saturating_add(HPKE_EXPIRY_GRACE_SECS);
    let within_ttl = expires_at_unix.saturating_sub(effective_now) <= HPKE_MAX_TTL_SECS;
    if within_grace && within_ttl {
        Ok(())
    } else {
        Err(EnvelopeRejection::Expired)
    }
}

/// Request AAD version for one route. `V1` is the chat route. `V2` binds the route path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RequestAad {
    V1,
    V2(&'static str),
}

/// Opens the request ciphertext and binds it to the envelope fields, the grant, and the route.
///
/// # Errors
/// Returns [`EnvelopeRejection::DecryptFailed`] on any AEAD or key failure, or
/// [`EnvelopeRejection::PlaintextTooLarge`] when the plaintext exceeds `max_plaintext_bytes`.
pub(crate) fn open_request(
    secret: &RecipientSecretKey,
    parsed: &ParsedEnvelope,
    grant_id: &str,
    tier: AssuranceTier,
    max_plaintext_bytes: usize,
    aad_version: RequestAad,
) -> Result<Zeroizing<Vec<u8>>, EnvelopeRejection> {
    let aad = match aad_version {
        RequestAad::V1 => build_hpke_request_aad(
            &parsed.request_id,
            grant_id,
            tier,
            parsed.expires_at_unix,
            &parsed.response_enc_pubkey,
        ),
        RequestAad::V2(path) => build_hpke_request_aad_v2(
            path,
            &parsed.request_id,
            grant_id,
            tier,
            parsed.expires_at_unix,
            &parsed.response_enc_pubkey,
        ),
    }
    .map_err(|_| EnvelopeRejection::Malformed)?;
    let plaintext = open_once(
        secret,
        &parsed.request_enc,
        HPKE_INFO_V1,
        &aad,
        &parsed.ciphertext,
    )
    .map_err(|_| EnvelopeRejection::DecryptFailed)?;
    if plaintext.len() > max_plaintext_bytes {
        return Err(EnvelopeRejection::PlaintextTooLarge);
    }
    Ok(plaintext)
}

/// Builds the response sender context for `response_enc_pubkey`, before any upstream work.
///
/// # Errors
/// Returns [`EnvelopeRejection::InvalidResponseKey`] for a malformed or all-zero key.
pub(crate) fn prepare_response(
    response_enc_pubkey: &[u8; 32],
) -> Result<([u8; 32], SenderContext), EnvelopeRejection> {
    setup_base_sender(response_enc_pubkey).map_err(|_| EnvelopeRejection::InvalidResponseKey)
}

/// Builds the response sender context for a streaming response, before any upstream work.
///
/// # Errors
/// Returns [`EnvelopeRejection::InvalidResponseKey`] for a malformed or all-zero key.
pub(crate) fn prepare_stream_response(
    response_enc_pubkey: &[u8; 32],
) -> Result<([u8; 32], StreamSenderContext), EnvelopeRejection> {
    setup_base_stream_sender(response_enc_pubkey).map_err(|_| EnvelopeRejection::InvalidResponseKey)
}

#[derive(Debug)]
pub(crate) enum ReplyKey {
    Classical(SenderContext),
    Pq(
        ballast_crypto::hpke_pq::PqResponseKey<ballast_crypto::hpke_pq::ResponseSealer>,
        String,
        u64,
        u16,
    ),
}
/// Everything the response sealer needs. Built once per admitted HPKE request.
#[derive(Debug)]
pub(crate) struct HpkeReply {
    pub(crate) request_id: String,
    pub(crate) grant_id: String,
    pub(crate) tier: AssuranceTier,
    pub(crate) request_enc: [u8; 32],
    pub(crate) response_enc: [u8; 32],
    pub(crate) sender: ReplyKey,
    pub(crate) observed_at_unix: u64,
}

/// A sealed response envelope and its receipt digest.
#[derive(Debug)]
pub(crate) struct SealedResponse {
    pub(crate) envelope_json: Vec<u8>,
    pub(crate) envelope_sha256: String,
}

impl HpkeReply {
    /// Seals the sanitized response JSON and computes `SHA-256(resp_enc || resp_ciphertext)`.
    /// The sender context is single-use, so this consumes the reply.
    ///
    /// # Errors
    /// Returns [`ProxyError`] when AAD construction, sealing, or serialization fails.
    pub(crate) fn seal(self, plaintext: &[u8]) -> Result<SealedResponse, ProxyError> {
        let mut sender = match self.sender {
            ReplyKey::Classical(sender) => sender,
            ReplyKey::Pq(key, enc_base64, exp_unix, kem_id) => {
                let aad = ballast_core::schema::pq_response_aad(
                    &self.request_id,
                    &self.grant_id,
                    self.tier,
                    &self.request_enc,
                    false,
                )?;
                let ciphertext = key.seal_response(&aad, plaintext)?;
                let mut input = self.request_enc.to_vec();
                input.extend_from_slice(&ciphertext);
                let envelope = ballast_core::schema::HpkeResponseEnvelopeV2 {
                    schema_version: ballast_core::schema::HPKE_SCHEMA_VERSION_V2.to_owned(),
                    kem_id,
                    request_id: self.request_id,
                    exp_unix,
                    enc_base64,
                    ciphertext_base64: STANDARD.encode(ciphertext),
                };
                return Ok(SealedResponse {
                    envelope_json: serde_json::to_vec(&envelope)?,
                    envelope_sha256: sha256_hex(&input)?,
                });
            }
        };
        let aad = build_hpke_response_aad(
            &self.request_id,
            &self.grant_id,
            self.tier,
            &self.request_enc,
        )?;
        let ciphertext = sender.seal(&aad, plaintext)?;
        let mut digest_input =
            Vec::with_capacity(self.response_enc.len().saturating_add(ciphertext.len()));
        digest_input.extend_from_slice(&self.response_enc);
        digest_input.extend_from_slice(&ciphertext);
        let envelope_sha256 = sha256_hex(&digest_input)?;
        let envelope = HpkeResponseEnvelopeV1 {
            schema_version: HPKE_SCHEMA_VERSION.to_string(),
            request_id: self.request_id,
            enc_base64: STANDARD.encode(self.response_enc),
            ciphertext_base64: STANDARD.encode(&ciphertext),
        };
        let envelope_json = serde_json::to_vec(&envelope)?;
        Ok(SealedResponse {
            envelope_json,
            envelope_sha256,
        })
    }
}

/// Builds the content-free locality signal that accompanies an HPKE response.
#[must_use]
pub(crate) fn locality_header_value(signal: &OipsLocalitySignalV1) -> Option<String> {
    serde_json::to_vec(signal)
        .ok()
        .map(|json| base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(json))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ballast_crypto::hpke::{seal_once, RecipientKeypair};

    const GRANT: &str = "grt_1";

    fn request_envelope(
        keypair: &RecipientKeypair,
        response_pub: &[u8; 32],
        expires: u64,
        plaintext: &[u8],
        aad_pub: &[u8; 32],
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let aad = build_hpke_request_aad(
            "req.1",
            GRANT,
            AssuranceTier::ConfidentialCpu,
            expires,
            aad_pub,
        )?;
        let (enc, ciphertext) = seal_once(
            &keypair.public_key().public_key_bytes(),
            HPKE_INFO_V1,
            &aad,
            plaintext,
        )?;
        let envelope = HpkeRequestEnvelopeV1 {
            schema_version: HPKE_SCHEMA_VERSION.to_string(),
            request_id: "req.1".to_string(),
            expires_at_unix: expires,
            enc_base64: STANDARD.encode(enc),
            ciphertext_base64: STANDARD.encode(ciphertext),
            response_enc_pubkey_base64: STANDARD.encode(response_pub),
        };
        Ok(serde_json::to_vec(&envelope)?)
    }

    #[test]
    fn window_accepts_grace_and_rejects_long_ttl() {
        assert!(check_window(1_000, 1_000).is_ok());
        assert!(check_window(1_000, 1_030).is_ok());
        assert_eq!(check_window(1_000, 1_031), Err(EnvelopeRejection::Expired));
        assert_eq!(check_window(1_301, 1_000), Err(EnvelopeRejection::Expired));
        assert!(check_window(1_300, 1_000).is_ok());
    }

    #[test]
    fn v2_request_aad_is_bound_to_the_route_path() -> Result<(), Box<dyn std::error::Error>> {
        let keypair = RecipientKeypair::generate()?;
        let (_, response_pub) = ballast_crypto::hpke::generate_recipient_key()?;
        let aad = build_hpke_request_aad_v2(
            "/v1/completions",
            "req.1",
            GRANT,
            AssuranceTier::ConfidentialCpu,
            2_000,
            &response_pub,
        )?;
        let (enc, ciphertext) = seal_once(
            &keypair.public_key().public_key_bytes(),
            HPKE_INFO_V1,
            &aad,
            b"hello",
        )?;
        let envelope = HpkeRequestEnvelopeV1 {
            schema_version: HPKE_SCHEMA_VERSION.to_string(),
            request_id: "req.1".to_string(),
            expires_at_unix: 2_000,
            enc_base64: STANDARD.encode(enc),
            ciphertext_base64: STANDARD.encode(ciphertext),
            response_enc_pubkey_base64: STANDARD.encode(response_pub),
        };
        let parsed =
            parse_envelope(&serde_json::to_vec(&envelope)?).map_err(|e| format!("{e:?}"))?;
        let ok = open_request(
            keypair.secret(),
            &parsed,
            GRANT,
            AssuranceTier::ConfidentialCpu,
            64,
            RequestAad::V2("/v1/completions"),
        );
        assert!(ok.is_ok());
        let swapped = open_request(
            keypair.secret(),
            &parsed,
            GRANT,
            AssuranceTier::ConfidentialCpu,
            64,
            RequestAad::V2("/v1/embeddings"),
        );
        assert_eq!(swapped.err(), Some(EnvelopeRejection::DecryptFailed));
        let chat = open_request(
            keypair.secret(),
            &parsed,
            GRANT,
            AssuranceTier::ConfidentialCpu,
            64,
            RequestAad::V1,
        );
        assert_eq!(chat.err(), Some(EnvelopeRejection::DecryptFailed));
        Ok(())
    }

    #[test]
    fn all_zero_and_short_response_keys_are_refused_before_sealing() {
        assert_eq!(
            prepare_response(&[0u8; 32]).err(),
            Some(EnvelopeRejection::InvalidResponseKey)
        );
        assert_eq!(
            prepare_stream_response(&[0u8; 32]).err(),
            Some(EnvelopeRejection::InvalidResponseKey)
        );
    }

    #[test]
    fn request_round_trips_and_swapped_response_key_fails_aad(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let keypair = RecipientKeypair::generate()?;
        let (_, response_pub) = ballast_crypto::hpke::generate_recipient_key()?;
        let (_, other_pub) = ballast_crypto::hpke::generate_recipient_key()?;
        let raw = request_envelope(&keypair, &response_pub, 2_000, b"hello", &response_pub)?;
        let parsed = parse_envelope(&raw).map_err(|e| format!("{e:?}"))?;
        let opened = open_request(
            keypair.secret(),
            &parsed,
            GRANT,
            AssuranceTier::ConfidentialCpu,
            64,
            RequestAad::V1,
        )
        .map_err(|e| format!("{e:?}"))?;
        assert_eq!(opened.as_slice(), b"hello");

        let mut swapped = parsed;
        swapped.response_enc_pubkey = other_pub;
        assert_eq!(
            open_request(
                keypair.secret(),
                &swapped,
                GRANT,
                AssuranceTier::ConfidentialCpu,
                64,
                RequestAad::V1,
            )
            .err(),
            Some(EnvelopeRejection::DecryptFailed)
        );
        Ok(())
    }

    #[test]
    fn plaintext_over_cap_is_refused() -> Result<(), Box<dyn std::error::Error>> {
        let keypair = RecipientKeypair::generate()?;
        let (_, response_pub) = ballast_crypto::hpke::generate_recipient_key()?;
        let raw = request_envelope(&keypair, &response_pub, 2_000, &[7u8; 100], &response_pub)?;
        let parsed = parse_envelope(&raw).map_err(|e| format!("{e:?}"))?;
        assert_eq!(
            open_request(
                keypair.secret(),
                &parsed,
                GRANT,
                AssuranceTier::ConfidentialCpu,
                64,
                RequestAad::V1,
            )
            .err(),
            Some(EnvelopeRejection::PlaintextTooLarge)
        );
        Ok(())
    }

    #[test]
    fn sealed_response_opens_with_the_client_key_and_hash_matches(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let client = RecipientKeypair::generate()?;
        let proxy = RecipientKeypair::generate()?;
        let request_enc = [9u8; 32];
        let (response_enc, sender) = prepare_response(&client.public_key().public_key_bytes())
            .map_err(|e| format!("{e:?}"))?;
        let reply = HpkeReply {
            request_id: "req.1".to_string(),
            grant_id: GRANT.to_string(),
            tier: AssuranceTier::ConfidentialCpu,
            request_enc,
            response_enc,
            sender: ReplyKey::Classical(sender),
            observed_at_unix: 0,
        };
        let sealed = reply.seal(br#"{"ok":true}"#)?;
        let envelope: HpkeResponseEnvelopeV1 = parse_json_no_duplicate_keys(&sealed.envelope_json)?;
        let enc = STANDARD.decode(&envelope.enc_base64)?;
        let ct = STANDARD.decode(&envelope.ciphertext_base64)?;
        let mut digest_input = enc.clone();
        digest_input.extend_from_slice(&ct);
        assert_eq!(sealed.envelope_sha256, sha256_hex(&digest_input)?);

        let aad =
            build_hpke_response_aad("req.1", GRANT, AssuranceTier::ConfidentialCpu, &request_enc)?;
        let opened = open_once(client.secret(), &enc, HPKE_INFO_V1, &aad, &ct)?;
        assert_eq!(opened.as_slice(), br#"{"ok":true}"#);
        let wrong_aad =
            build_hpke_response_aad("req.1", GRANT, AssuranceTier::ConfidentialCpu, &[1u8; 32])?;
        assert!(open_once(client.secret(), &enc, HPKE_INFO_V1, &wrong_aad, &ct).is_err());
        assert!(open_once(proxy.secret(), &enc, HPKE_INFO_V1, &aad, &ct).is_err());
        Ok(())
    }

    #[test]
    fn sealing_error_names_no_plaintext() -> Result<(), Box<dyn std::error::Error>> {
        let client = RecipientKeypair::generate()?;
        let (response_enc, sender) = prepare_response(&client.public_key().public_key_bytes())
            .map_err(|e| format!("{e:?}"))?;
        let mut reply = HpkeReply {
            request_id: "req.1".to_string(),
            grant_id: GRANT.to_string(),
            tier: AssuranceTier::ConfidentialCpu,
            request_enc: [9u8; 32],
            response_enc,
            sender: ReplyKey::Classical(sender),
            observed_at_unix: 0,
        };
        // Spend the single-use sender context, so the next seal fails.
        if let ReplyKey::Classical(sender) = &mut reply.sender {
            let _ = sender.seal(b"", b"first")?;
        }
        let canary = b"CANARY-SEAL-6f1a";
        let Err(err) = reply.seal(canary) else {
            return Err("second seal must fail".into());
        };
        assert!(!format!("{err}").contains("CANARY"));
        Ok(())
    }
}
