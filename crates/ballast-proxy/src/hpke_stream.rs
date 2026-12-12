// SPDX-License-Identifier: Apache-2.0

//! Encrypted SSE transport for HPKE streaming responses (`event: hpke_chunk`).
//!
//! One [`HpkeStreamSealer`] owns the sender context, the chunk AAD prefix, and the transcript
//! digest for a single stream. Every sealed chunk updates the digest in sequence order.

use crate::envelope::prepare_stream_response;
use crate::sse::MAX_STREAM_PLAINTEXT_FRAME;
use crate::ProxyError;
use ballast_core::schema::{
    build_hpke_stream_aad_prefix, HpkeStreamChunkV1, HPKE_STREAM_SCHEMA_VERSION,
};
use ballast_core::AssuranceTier;
use ballast_crypto::hpke::{HpkeStreamDigest, StreamSenderContext};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use zeroize::Zeroizing;

/// Plaintext padding bucket. Non-final frames are padded up to a multiple of this size.
const PAD_BUCKET: usize = 64;

#[derive(Debug)]
pub(crate) enum StreamKey {
    Classical(StreamSenderContext),
    Pq(ballast_crypto::hpke_pq::PqStreamSealer),
}
/// Admitted response key and sender context for one HPKE stream. Built before replay admission.
#[derive(Debug)]
pub(crate) struct HpkeStreamReply {
    pub(crate) request_id: String,
    pub(crate) grant_id: String,
    pub(crate) tier: AssuranceTier,
    pub(crate) request_enc: [u8; 32],
    pub(crate) response_enc: [u8; 32],
    pub(crate) sender: StreamKey,
    pub(crate) observed_at_unix: u64,
}

impl HpkeStreamReply {
    /// Validates the response key and builds the stream sender for `response_enc_pubkey`.
    ///
    /// # Errors
    /// Returns [`crate::envelope::EnvelopeRejection::InvalidResponseKey`] for a malformed or
    /// low-order key.
    pub(crate) fn new(
        request_id: String,
        grant_id: String,
        tier: AssuranceTier,
        request_enc: [u8; 32],
        response_enc_pubkey: &[u8; 32],
        observed_at_unix: u64,
    ) -> Result<Self, crate::envelope::EnvelopeRejection> {
        let (response_enc, sender) = prepare_stream_response(response_enc_pubkey)?;
        Ok(Self {
            request_id,
            grant_id,
            tier,
            request_enc,
            response_enc,
            sender: StreamKey::Classical(sender),
            observed_at_unix,
        })
    }
}

/// Pads one sanitized frame with a leading SSE comment so its length reaches a 64-byte bucket.
///
/// The comment is `:` followed by spaces and a newline. An SSE client ignores it. The padded
/// length never exceeds [`MAX_STREAM_PLAINTEXT_FRAME`]. When no comment fits, the frame is
/// returned unpadded.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn pad_frame(frame: &[u8]) -> Zeroizing<Vec<u8>> {
    pad_frame_with_limit(frame, MAX_STREAM_PLAINTEXT_FRAME)
}

/// Pads one sanitized frame up to `max_frame` bytes using a leading SSE comment.
pub(crate) fn pad_frame_with_limit(frame: &[u8], max_frame: usize) -> Zeroizing<Vec<u8>> {
    let len = frame.len();
    let target = len.div_ceil(PAD_BUCKET).saturating_mul(PAD_BUCKET);
    let pad = target.saturating_sub(len);
    // A comment needs at least `:` and `\n`, so a one-byte gap becomes one full bucket more.
    let comment = if pad == 0 {
        0
    } else if pad >= 2 {
        pad
    } else {
        pad.saturating_add(PAD_BUCKET)
    };
    let mut out = Zeroizing::new(Vec::with_capacity(len.saturating_add(comment)));
    if comment > 0 && len.saturating_add(comment) <= max_frame {
        out.push(b':');
        out.extend(std::iter::repeat_n(b' ', comment.saturating_sub(2)));
        out.push(b'\n');
    }
    out.extend_from_slice(frame);
    out
}

/// Seals the chunks of one HPKE stream and tracks its transcript digest.
#[derive(Debug)]
pub(crate) struct HpkeStreamSealer {
    sender: StreamKey,
    aad_prefix: Vec<u8>,
    digest: HpkeStreamDigest,
}

impl HpkeStreamSealer {
    /// Builds the chunk AAD prefix and the transcript digest for one admitted stream.
    ///
    /// # Errors
    /// Returns [`ProxyError`] when a bound identifier cannot be length-prefixed.
    pub(crate) fn new(reply: HpkeStreamReply) -> Result<Self, ProxyError> {
        let aad_prefix = if matches!(reply.sender, StreamKey::Pq(_)) {
            ballast_core::schema::pq_response_aad(
                &reply.request_id,
                &reply.grant_id,
                reply.tier,
                &reply.request_enc,
                true,
            )?
        } else {
            build_hpke_stream_aad_prefix(
                &reply.request_id,
                &reply.grant_id,
                reply.tier,
                &reply.request_enc,
            )?
        };
        Ok(Self {
            sender: reply.sender,
            aad_prefix,
            digest: HpkeStreamDigest::new(&reply.response_enc),
        })
    }

    /// Seals one plaintext frame and returns the complete `event: hpke_chunk` bytes.
    ///
    /// # Errors
    /// Returns [`ProxyError`] when the context is finished, exhausted, or fails to seal.
    pub(crate) fn seal(
        &mut self,
        plaintext: &[u8],
        fin: bool,
    ) -> Result<Zeroizing<Vec<u8>>, ProxyError> {
        let (seq, ciphertext) = match &mut self.sender {
            StreamKey::Classical(s) => s.seal_chunk(&self.aad_prefix, plaintext, fin)?,
            StreamKey::Pq(s) => s.seal_chunk(&self.aad_prefix, plaintext, fin)?,
        };
        self.digest.update(seq, fin, &ciphertext)?;
        let chunk = HpkeStreamChunkV1 {
            schema_version: HPKE_STREAM_SCHEMA_VERSION.to_string(),
            seq,
            fin,
            ciphertext_base64: STANDARD.encode(&ciphertext),
        };
        let json = Zeroizing::new(serde_json::to_vec(&chunk)?);
        let mut event = Zeroizing::new(Vec::with_capacity(json.len().saturating_add(32)));
        event.extend_from_slice(b"event: hpke_chunk\ndata: ");
        event.extend_from_slice(&json);
        event.extend_from_slice(b"\n\n");
        Ok(event)
    }

    /// Consumes the sealer and returns the digest over every chunk sealed so far.
    ///
    /// # Errors
    /// Returns [`ProxyError`] when no `fin = true` chunk was recorded.
    pub(crate) fn finish(self) -> Result<String, ProxyError> {
        Ok(self.digest.finalize_hex()?)
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::arithmetic_side_effects)]
mod tests {
    use super::*;
    use ballast_crypto::hpke::{
        generate_recipient_key, setup_base_stream_recipient, RecipientKeypair,
    };
    use ballast_crypto::hpke::{setup_base_stream_sender, StreamStatus};
    use std::error::Error;

    #[test]
    #[allow(clippy::naive_bytecount)]
    fn padding_lands_on_a_bucket_and_uses_one_leading_comment() {
        for len in [1usize, 2, 62, 63, 65, 200, 1000] {
            let frame = vec![b'd'; len];
            let padded = pad_frame(&frame);
            assert_eq!(padded.len() % PAD_BUCKET, 0, "len {len}");
            assert!(padded.len() <= MAX_STREAM_PLAINTEXT_FRAME);
            assert!(padded.starts_with(b":"));
            assert!(padded.ends_with(&frame));
            let comment_end = padded.iter().position(|b| *b == b'\n').unwrap_or(0);
            assert_eq!(
                padded[..comment_end].iter().filter(|b| **b == b':').count(),
                1
            );
        }
    }

    #[test]
    fn exact_bucket_frames_are_not_padded_and_the_limit_is_respected() {
        let exact = vec![b'd'; 128];
        assert_eq!(pad_frame(&exact).as_slice(), exact.as_slice());

        let at_limit = vec![b'd'; MAX_STREAM_PLAINTEXT_FRAME];
        let padded = pad_frame(&at_limit);
        assert_eq!(padded.as_slice(), at_limit.as_slice());
    }

    #[test]
    fn sealed_chunks_open_in_order_and_the_digest_matches_the_transcript(
    ) -> Result<(), Box<dyn Error>> {
        let client = RecipientKeypair::generate()?;
        let response_pub = client.public_key().public_key_bytes();
        let request_enc = [5u8; 32];
        let reply = HpkeStreamReply::new(
            "req.seal".to_string(),
            "grt_seal".to_string(),
            AssuranceTier::SovereignLocal,
            request_enc,
            &response_pub,
            0,
        )
        .map_err(|e| format!("{e:?}"))?;
        let response_enc = reply.response_enc;
        let mut sealer = HpkeStreamSealer::new(reply)?;

        let mut recipient = setup_base_stream_recipient(&response_enc, client.secret())?;
        let aad = build_hpke_stream_aad_prefix(
            "req.seal",
            "grt_seal",
            AssuranceTier::SovereignLocal,
            &request_enc,
        )?;

        let mut transcript = HpkeStreamDigest::new(&response_enc);
        let mut event_bytes = Vec::new();
        for (index, plaintext) in [b"frame-0".as_slice(), b"frame-1".as_slice()]
            .iter()
            .enumerate()
        {
            let event = sealer.seal(plaintext, false)?;
            let json = event
                .split(|b| *b == b'\n')
                .find_map(|line| line.strip_prefix(b"data: "))
                .ok_or("missing data line")?;
            let chunk: HpkeStreamChunkV1 = serde_json::from_slice(json)?;
            assert_eq!(chunk.seq, u64::try_from(index)?);
            let ciphertext = STANDARD.decode(&chunk.ciphertext_base64)?;
            transcript.update(chunk.seq, false, &ciphertext)?;
            let opened = recipient.open_chunk(&aad, &ciphertext, false)?;
            assert_eq!(opened.as_slice(), *plaintext);
            event_bytes.extend_from_slice(&event);
        }
        let fin = sealer.seal(b"data: [DONE]\n\n", true)?;
        let json = fin
            .split(|b| *b == b'\n')
            .find_map(|line| line.strip_prefix(b"data: "))
            .ok_or("missing data line")?;
        let chunk: HpkeStreamChunkV1 = serde_json::from_slice(json)?;
        assert!(chunk.fin);
        let ciphertext = STANDARD.decode(&chunk.ciphertext_base64)?;
        transcript.update(chunk.seq, true, &ciphertext)?;
        let opened = recipient.open_chunk(&aad, &ciphertext, true)?;
        assert_eq!(opened.as_slice(), b"data: [DONE]\n\n");
        assert_eq!(recipient.status(), StreamStatus::Completed);

        let digest = sealer.finish()?;
        assert_eq!(digest, transcript.finalize_hex()?);
        Ok(())
    }

    #[test]
    fn an_all_zero_response_key_is_refused_before_any_chunk_is_sealed() {
        let reply = HpkeStreamReply::new(
            "req.zero".to_string(),
            "grt_zero".to_string(),
            AssuranceTier::SovereignLocal,
            [1u8; 32],
            &[0u8; 32],
            0,
        );
        assert!(reply.is_err());
    }

    #[test]
    fn a_fresh_stream_keypair_round_trips_through_the_stream_helpers() -> Result<(), Box<dyn Error>>
    {
        let (secret, public) = generate_recipient_key()?;
        let (enc, mut sender) = setup_base_stream_sender(&public)?;
        let mut recipient = setup_base_stream_recipient(&enc, &secret)?;
        let aad =
            build_hpke_stream_aad_prefix("r", "g", AssuranceTier::SovereignLocal, &[2u8; 32])?;
        let (seq, ct) = sender.seal_chunk(&aad, b"x", true)?;
        assert_eq!(seq, 0);
        assert_eq!(recipient.open_chunk(&aad, &ct, true)?.as_slice(), b"x");
        Ok(())
    }
}
