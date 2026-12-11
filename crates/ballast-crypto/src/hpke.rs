// SPDX-License-Identifier: Apache-2.0

//! RFC 9180 HPKE Base mode with DHKEM(X25519, HKDF-SHA256), HKDF-SHA256, and AES-256-GCM.
//!
//! Ballast uses one fixed application `info` value, [`HPKE_INFO_V1`]. Each sender or
//! recipient context seals or opens exactly one message. A second call on the same
//! context fails with [`CryptoError::HpkeContextReused`]. Multi-message sequences
//! from RFC 9180 section 5.2 are not exposed.
//!
//! Phase 1 does not use this module on the wire. It is ready for Phase 2.

use std::fmt;

use aws_lc_rs::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM};
use aws_lc_rs::agreement::{self, PrivateKey, UnparsedPublicKey, X25519};
use aws_lc_rs::digest::{Context as DigestContext, SHA256};
use aws_lc_rs::rand::fill;
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::keys::{hkdf_expand, hkdf_extract};
use crate::{fixed, CryptoError, Result};

/// Versioned application `info` bound into every single-shot Ballast HPKE key schedule.
pub const HPKE_INFO_V1: &[u8] = b"ballast:hpke:v1";

/// Versioned application `info` bound into every streaming Ballast HPKE key schedule.
pub const HPKE_STREAM_INFO_V1: &[u8] = b"ballast:hpke:stream:v1";

/// Domain separator prefix for incremental streaming transcript digests (`response_envelope_sha256`).
pub const HPKE_STREAM_DIGEST_DOMAIN: &[u8] = b"ballast:hpke:stream:digest:v1\0";

/// Maximum total chunks per HPKE stream (`0..MAX_HPKE_STREAM_CHUNKS`).
///
/// Sequence index `MAX_HPKE_STREAM_CHUNKS - 1` is reserved exclusively for a terminal `fin = true`
/// chunk so a stream that reaches the non-final limit can still seal a terminal error frame.
pub const MAX_HPKE_STREAM_CHUNKS: u64 = 1_048_576;

const MAX_NON_FINAL_STREAM_SEQ: u64 = MAX_HPKE_STREAM_CHUNKS.saturating_sub(1);

/// Length of an X25519 public key, and of the encapsulated key `enc`.
pub const PUBLIC_KEY_LEN: usize = 32;

const KEY_LEN: usize = 32;
const NONCE_LEN: usize = 12;
const SECRET_LEN: usize = 32;
const MODE_BASE: u8 = 0x00;
const KEM_SUITE_ID: &[u8] = b"KEM\x00\x20";
const HPKE_SUITE_ID: &[u8] = b"HPKE\x00\x20\x00\x01\x00\x02";
const HPKE_V1: &[u8] = b"HPKE-v1";

/// X25519 recipient private key, zeroized on drop with redacted `Debug` output.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct RecipientSecretKey([u8; SECRET_LEN]);

impl fmt::Debug for RecipientSecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RecipientSecretKey([REDACTED])")
    }
}

/// Recipient public key that only this crate can construct.
///
/// Attestation code accepts this type, so a key that never came from a
/// [`RecipientKeypair`] cannot reach a quote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedHpkeKey([u8; PUBLIC_KEY_LEN]);

impl VerifiedHpkeKey {
    /// Wraps raw public key bytes. Only this crate may mint the token.
    pub(crate) const fn new(bytes: [u8; PUBLIC_KEY_LEN]) -> Self {
        Self(bytes)
    }

    /// Returns the raw 32-byte X25519 public key.
    #[must_use]
    pub const fn public_key_bytes(&self) -> [u8; PUBLIC_KEY_LEN] {
        self.0
    }

    /// Returns the standard base64 encoding of the public key.
    #[must_use]
    pub fn public_key_base64(&self) -> String {
        STANDARD.encode(self.0)
    }
}

/// Recipient key pair whose public half is a [`VerifiedHpkeKey`].
#[derive(Debug)]
pub struct RecipientKeypair {
    secret: RecipientSecretKey,
    public: VerifiedHpkeKey,
}

impl RecipientKeypair {
    /// Generates a fresh recipient key pair from the operating system random source.
    ///
    /// # Errors
    /// Returns [`CryptoError`] when the random source or key parsing fails.
    pub fn generate() -> Result<Self> {
        let (secret, public) = generate_recipient_key()?;
        Ok(Self {
            secret,
            public: VerifiedHpkeKey::new(public),
        })
    }

    /// Returns the secret half. Keep it inside the process.
    #[must_use]
    pub const fn secret(&self) -> &RecipientSecretKey {
        &self.secret
    }

    /// Returns the verified public half.
    #[must_use]
    pub const fn public_key(&self) -> &VerifiedHpkeKey {
        &self.public
    }
}

/// Generates a recipient X25519 key pair and returns the secret key with its public key.
///
/// # Errors
/// Returns [`CryptoError`] when the random source or key parsing fails.
pub fn generate_recipient_key() -> Result<(RecipientSecretKey, [u8; PUBLIC_KEY_LEN])> {
    let mut bytes = Zeroizing::new([0u8; SECRET_LEN]);
    fill(&mut *bytes).map_err(|_| CryptoError::Random)?;
    let key = RecipientSecretKey(*bytes);
    let public = public_key_of(&key.0)?;
    Ok((key, public))
}

/// Returns the X25519 public key that matches a recipient secret key.
///
/// # Errors
/// Returns [`CryptoError::Hpke`] when the secret key is rejected.
pub fn recipient_public_key(key: &RecipientSecretKey) -> Result<[u8; PUBLIC_KEY_LEN]> {
    public_key_of(&key.0)
}

/// Sender context for one HPKE message. Dropping it zeroizes the key material.
pub struct SenderContext(AeadContext);

impl SenderContext {
    /// Seals one message. The AAD binds the ciphertext to caller context.
    ///
    /// # Errors
    /// Returns [`CryptoError::HpkeContextReused`] on a second call, or [`CryptoError::Hpke`] on AEAD failure.
    pub fn seal(&mut self, aad: &[u8], plaintext: &[u8]) -> Result<Vec<u8>> {
        self.0.seal(aad, plaintext)
    }
}

impl fmt::Debug for SenderContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SenderContext([REDACTED])")
    }
}

/// Recipient context for one HPKE message. Dropping it zeroizes the key material.
pub struct RecipientContext(AeadContext);

impl RecipientContext {
    /// Opens one message. The AAD must equal the sender's AAD.
    ///
    /// # Errors
    /// Returns [`CryptoError::HpkeContextReused`] on a second call, or [`CryptoError::HpkeOpen`] when authentication fails.
    pub fn open(&mut self, aad: &[u8], ciphertext: &[u8]) -> Result<Zeroizing<Vec<u8>>> {
        self.0.open(aad, ciphertext)
    }
}

impl fmt::Debug for RecipientContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RecipientContext([REDACTED])")
    }
}

/// Starts a sender context for the recipient public key under [`HPKE_INFO_V1`].
///
/// Returns the encapsulated key that the recipient needs, plus the sender context.
///
/// # Errors
/// Returns [`CryptoError`] when the public key is malformed or key agreement fails.
pub fn setup_base_sender(
    recipient_public_key: &[u8],
) -> Result<([u8; PUBLIC_KEY_LEN], SenderContext)> {
    start_sender(recipient_public_key, HPKE_INFO_V1)
}

fn start_sender(
    recipient_public_key: &[u8],
    info: &[u8],
) -> Result<([u8; PUBLIC_KEY_LEN], SenderContext)> {
    let recipient = parse_key(recipient_public_key)?;
    let mut ephemeral = Zeroizing::new([0u8; SECRET_LEN]);
    fill(&mut *ephemeral).map_err(|_| CryptoError::Random)?;
    let setup = sender_setup(&ephemeral, &recipient, info)?;
    Ok((setup.enc, SenderContext(setup.context)))
}

/// Seals one message under [`HPKE_INFO_V1`] in a single call.
///
/// Returns the encapsulated key `enc` and the ciphertext with its tag.
///
/// # Errors
/// Returns [`CryptoError`] when the public key is malformed or sealing fails.
pub fn seal_once(
    recipient_public_key: &[u8],
    info: &[u8],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<(Vec<u8>, Vec<u8>)> {
    let (enc, mut context) = start_sender(recipient_public_key, info)?;
    let ciphertext = context.seal(aad, plaintext)?;
    Ok((enc.to_vec(), ciphertext))
}

/// Opens one message sealed by [`seal_once`] in a single call.
///
/// # Errors
/// Returns [`CryptoError`] when `enc` is malformed, or [`CryptoError::HpkeOpen`]
/// when authentication fails under the given `info`, `aad`, or recipient key.
pub fn open_once(
    recipient_secret: &RecipientSecretKey,
    enc: &[u8],
    info: &[u8],
    aad: &[u8],
    ciphertext: &[u8],
) -> Result<Zeroizing<Vec<u8>>> {
    let enc = parse_key(enc)?;
    let mut context = recipient_setup(&enc, &recipient_secret.0, info).map(RecipientContext)?;
    context.open(aad, ciphertext)
}

/// Starts a recipient context from an encapsulated key under [`HPKE_INFO_V1`].
///
/// # Errors
/// Returns [`CryptoError`] when `enc` is malformed or key agreement fails.
pub fn setup_base_recipient(
    enc: &[u8],
    recipient: &RecipientSecretKey,
) -> Result<RecipientContext> {
    let enc = parse_key(enc)?;
    let context = recipient_setup(&enc, &recipient.0, HPKE_INFO_V1)?;
    Ok(RecipientContext(context))
}

/// Lifecycle state of an HPKE streaming AEAD context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamStatus {
    /// Context is active and accepts the next sequential chunk.
    Active,
    /// An authenticated `fin = true` chunk was sealed or opened and keys were wiped.
    Completed,
    /// A failure occurred (or the context was dropped early) and keys were wiped.
    Failed,
}

/// Multi-chunk HPKE sender context under [`HPKE_STREAM_INFO_V1`].
///
/// Dropping it zeroizes all key material. Cannot be cloned or reset.
pub struct StreamSenderContext(StreamAeadContext);

impl StreamSenderContext {
    /// Seals the next sequential chunk, appending `seq_be || fin` internally to `aad_prefix`.
    ///
    /// Returns `(seq, ciphertext)`. On `fin == true`, wipes key material and transitions to
    /// [`StreamStatus::Completed`].
    ///
    /// # Errors
    /// Returns [`CryptoError::HpkeStreamFinished`] if not active,
    /// [`CryptoError::HpkeStreamExhausted`] if a non-final chunk reaches the reserved final slot
    /// (leaving the context active so a terminal `fin = true` chunk can still be sealed),
    /// or [`CryptoError::Hpke`] on AEAD failure (wiping keys and marking [`StreamStatus::Failed`]).
    pub fn seal_chunk(
        &mut self,
        aad_prefix: &[u8],
        plaintext: &[u8],
        fin: bool,
    ) -> Result<(u64, Vec<u8>)> {
        self.0.seal_chunk(aad_prefix, plaintext, fin)
    }

    /// Returns the next sequence number that will be sealed.
    #[must_use]
    pub const fn next_seq(&self) -> u64 {
        self.0.next_seq
    }

    /// Returns the current lifecycle status.
    #[must_use]
    pub const fn status(&self) -> StreamStatus {
        self.0.status
    }
}

impl fmt::Debug for StreamSenderContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StreamSenderContext([REDACTED])")
    }
}

/// Multi-chunk HPKE recipient context under [`HPKE_STREAM_INFO_V1`].
///
/// Dropping it zeroizes all key material. Callers MUST verify [`Self::is_completed`] at EOF to
/// detect stream truncation.
pub struct StreamRecipientContext(StreamAeadContext);

impl StreamRecipientContext {
    /// Authenticates and decrypts the next sequential chunk, appending `next_seq_be || fin`
    /// internally to `aad_prefix`.
    ///
    /// On AEAD failure, immediately wipes key material and transitions to [`StreamStatus::Failed`].
    /// On `fin == true` success, wipes key material and transitions to [`StreamStatus::Completed`].
    ///
    /// # Errors
    /// Returns [`CryptoError::HpkeStreamFinished`] if not active,
    /// [`CryptoError::HpkeStreamExhausted`] if the sequence limit is exceeded,
    /// or [`CryptoError::HpkeOpen`] when AEAD authentication fails.
    pub fn open_chunk(
        &mut self,
        aad_prefix: &[u8],
        ciphertext: &[u8],
        fin: bool,
    ) -> Result<Zeroizing<Vec<u8>>> {
        self.0.open_chunk(aad_prefix, ciphertext, fin)
    }

    /// Returns the next expected sequence number.
    #[must_use]
    pub const fn next_seq(&self) -> u64 {
        self.0.next_seq
    }

    /// Returns the current lifecycle status.
    #[must_use]
    pub const fn status(&self) -> StreamStatus {
        self.0.status
    }

    /// Returns `true` ONLY after an authenticated `fin == true` chunk has been opened.
    #[must_use]
    pub const fn is_completed(&self) -> bool {
        matches!(self.0.status, StreamStatus::Completed)
    }
}

impl fmt::Debug for StreamRecipientContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StreamRecipientContext([REDACTED])")
    }
}

/// Starts a multi-chunk sender context for `recipient_public_key` under [`HPKE_STREAM_INFO_V1`].
///
/// # Errors
/// Returns [`CryptoError`] when `recipient_public_key` is malformed, low-order, or key agreement fails.
pub fn setup_base_stream_sender(
    recipient_public_key: &[u8],
) -> Result<([u8; PUBLIC_KEY_LEN], StreamSenderContext)> {
    let recipient = parse_key(recipient_public_key)?;
    let mut ephemeral = Zeroizing::new([0u8; SECRET_LEN]);
    fill(&mut *ephemeral).map_err(|_| CryptoError::Random)?;
    let setup = sender_setup(&ephemeral, &recipient, HPKE_STREAM_INFO_V1)?;
    Ok((
        setup.enc,
        StreamSenderContext(StreamAeadContext::from_keys(
            setup.context.key,
            setup.context.base_nonce,
        )),
    ))
}

/// Starts a multi-chunk recipient context from `enc` under [`HPKE_STREAM_INFO_V1`].
///
/// # Errors
/// Returns [`CryptoError`] when `enc` is malformed or key agreement fails.
pub fn setup_base_stream_recipient(
    enc: &[u8],
    recipient: &RecipientSecretKey,
) -> Result<StreamRecipientContext> {
    let enc = parse_key(enc)?;
    let context = recipient_setup(&enc, &recipient.0, HPKE_STREAM_INFO_V1)?;
    Ok(StreamRecipientContext(StreamAeadContext::from_keys(
        context.key,
        context.base_nonce,
    )))
}

/// Incremental SHA-256 transcript digest over an HPKE stream's `(response_enc, chunks...)`.
///
/// Computes `SHA-256(HPKE_STREAM_DIGEST_DOMAIN || response_enc || for each chunk: seq_be || fin || len_be || ct)`.
pub struct HpkeStreamDigest {
    ctx: DigestContext,
    expected_seq: u64,
    finished: bool,
}

impl fmt::Debug for HpkeStreamDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HpkeStreamDigest")
            .field("expected_seq", &self.expected_seq)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl HpkeStreamDigest {
    /// Initializes a fresh streaming digest bound to `response_enc`.
    #[must_use]
    pub fn new(response_enc: &[u8; PUBLIC_KEY_LEN]) -> Self {
        let mut ctx = DigestContext::new(&SHA256);
        ctx.update(HPKE_STREAM_DIGEST_DOMAIN);
        ctx.update(response_enc);
        Self {
            ctx,
            expected_seq: 0,
            finished: false,
        }
    }

    /// Feeds one encrypted chunk into the digest in strict sequential order.
    ///
    /// # Errors
    /// Returns [`CryptoError::HpkeStreamDigest`] if already finished, out of order, or chunk exceeds `u32::MAX`.
    pub fn update(&mut self, seq: u64, fin: bool, ciphertext: &[u8]) -> Result<()> {
        if self.finished {
            return Err(CryptoError::HpkeStreamDigest(
                "digest already recorded terminal chunk",
            ));
        }
        if seq != self.expected_seq {
            return Err(CryptoError::HpkeStreamDigest("chunk sequence out of order"));
        }
        let ct_len = u32::try_from(ciphertext.len())
            .map_err(|_| CryptoError::HpkeStreamDigest("chunk ciphertext exceeds u32"))?;
        self.expected_seq = self
            .expected_seq
            .checked_add(1)
            .ok_or(CryptoError::HpkeStreamDigest("sequence overflow"))?;
        self.ctx.update(&seq.to_be_bytes());
        self.ctx.update(&[u8::from(fin)]);
        self.ctx.update(&ct_len.to_be_bytes());
        self.ctx.update(ciphertext);
        if fin {
            self.finished = true;
        }
        Ok(())
    }

    /// Finalizes the streaming digest as 64 lowercase hex characters.
    ///
    /// # Errors
    /// Returns [`CryptoError::HpkeStreamDigest`] if no `fin == true` chunk was recorded.
    pub fn finalize_hex(self) -> Result<String> {
        if !self.finished {
            return Err(CryptoError::HpkeStreamDigest(
                "cannot finalize digest before terminal fin chunk",
            ));
        }
        Ok(hex::encode(self.ctx.finish().as_ref()))
    }
}

/// Multi-message RFC 9180 §5.2 AEAD state with monotonic `u64` sequence and explicit terminal state.
pub(crate) struct StreamAeadContext {
    key: [u8; KEY_LEN],
    base_nonce: [u8; NONCE_LEN],
    next_seq: u64,
    status: StreamStatus,
}

impl StreamAeadContext {
    pub(crate) const fn from_keys(key: [u8; KEY_LEN], base_nonce: [u8; NONCE_LEN]) -> Self {
        Self {
            key,
            base_nonce,
            next_seq: 0,
            status: StreamStatus::Active,
        }
    }

    fn wipe(&mut self, final_status: StreamStatus) {
        self.key.zeroize();
        self.base_nonce.zeroize();
        self.status = final_status;
    }

    fn compute_nonce(&self, seq: u64) -> [u8; NONCE_LEN] {
        let mut nonce = self.base_nonce;
        let seq_bytes = seq.to_be_bytes();
        // RFC 9180 §5.2: xor(base_nonce, I2OSP(seq, 12)) leaves bytes 0..4 untouched and XORs
        // the big-endian u64 into bytes 4..12.
        for (dst, src) in nonce.iter_mut().skip(4).zip(seq_bytes.iter()) {
            *dst ^= *src;
        }
        nonce
    }

    fn build_chunk_aad(aad_prefix: &[u8], seq: u64, fin: bool) -> Vec<u8> {
        let mut aad = Vec::with_capacity(aad_prefix.len().saturating_add(9));
        aad.extend_from_slice(aad_prefix);
        aad.extend_from_slice(&seq.to_be_bytes());
        aad.push(u8::from(fin));
        aad
    }

    pub(crate) const fn next_seq(&self) -> u64 {
        self.next_seq
    }

    pub(crate) const fn status(&self) -> StreamStatus {
        self.status
    }

    pub(crate) fn seal_chunk(
        &mut self,
        aad_prefix: &[u8],
        plaintext: &[u8],
        fin: bool,
    ) -> Result<(u64, Vec<u8>)> {
        if self.status != StreamStatus::Active {
            return Err(CryptoError::HpkeStreamFinished);
        }
        if self.next_seq >= MAX_HPKE_STREAM_CHUNKS {
            self.wipe(StreamStatus::Failed);
            return Err(CryptoError::HpkeStreamExhausted);
        }
        if !fin && self.next_seq >= MAX_NON_FINAL_STREAM_SEQ {
            // Keep context active so caller can seal the reserved terminal fin=true chunk.
            return Err(CryptoError::HpkeStreamExhausted);
        }
        let seq = self.next_seq;
        let nonce = self.compute_nonce(seq);
        let aad = Self::build_chunk_aad(aad_prefix, seq, fin);
        let Ok(key) = aead_key(&self.key) else {
            self.wipe(StreamStatus::Failed);
            return Err(CryptoError::Hpke("AEAD key rejected"));
        };
        let mut buffer = Zeroizing::new(plaintext.to_vec());
        if key
            .seal_in_place_append_tag(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(aad.as_slice()),
                &mut *buffer,
            )
            .is_err()
        {
            self.wipe(StreamStatus::Failed);
            return Err(CryptoError::Hpke("AEAD seal failed"));
        }
        self.next_seq = seq.saturating_add(1);
        if fin {
            self.wipe(StreamStatus::Completed);
        }
        Ok((seq, std::mem::take(&mut *buffer)))
    }

    pub(crate) fn open_chunk(
        &mut self,
        aad_prefix: &[u8],
        ciphertext: &[u8],
        fin: bool,
    ) -> Result<Zeroizing<Vec<u8>>> {
        if self.status != StreamStatus::Active {
            return Err(CryptoError::HpkeStreamFinished);
        }
        if self.next_seq >= MAX_HPKE_STREAM_CHUNKS
            || (!fin && self.next_seq >= MAX_NON_FINAL_STREAM_SEQ)
        {
            self.wipe(StreamStatus::Failed);
            return Err(CryptoError::HpkeStreamExhausted);
        }
        let seq = self.next_seq;
        let nonce = self.compute_nonce(seq);
        let aad = Self::build_chunk_aad(aad_prefix, seq, fin);
        let Ok(key) = aead_key(&self.key) else {
            self.wipe(StreamStatus::Failed);
            return Err(CryptoError::HpkeOpen);
        };
        let mut buffer = Zeroizing::new(ciphertext.to_vec());
        let Ok(opened) = key.open_in_place(
            Nonce::assume_unique_for_key(nonce),
            Aad::from(aad.as_slice()),
            buffer.as_mut_slice(),
        ) else {
            self.wipe(StreamStatus::Failed);
            return Err(CryptoError::HpkeOpen);
        };
        let plaintext_len = opened.len();
        buffer.truncate(plaintext_len);
        self.next_seq = seq.saturating_add(1);
        if fin {
            self.wipe(StreamStatus::Completed);
        }
        Ok(buffer)
    }
}

impl Drop for StreamAeadContext {
    fn drop(&mut self) {
        let next_status = if self.status == StreamStatus::Completed {
            StreamStatus::Completed
        } else {
            StreamStatus::Failed
        };
        self.wipe(next_status);
    }
}

/// Single-message AEAD state. Each context uses one nonce, `base_nonce`, and then stops.
///
/// No public `Zeroize` impl exists. A public reset would clear `used` and reopen the
/// context for reuse. [`AeadContext::wipe`] keeps `used` set.
pub(crate) struct AeadContext {
    key: [u8; KEY_LEN],
    base_nonce: [u8; NONCE_LEN],
    used: bool,
}

impl AeadContext {
    /// Starts an unused single-message context from a derived key and base nonce.
    pub(crate) const fn new(key: [u8; KEY_LEN], base_nonce: [u8; NONCE_LEN]) -> Self {
        Self {
            key,
            base_nonce,
            used: false,
        }
    }

    /// Zeroizes the key and nonce and keeps `used` set, so a wiped context stays spent.
    fn wipe(&mut self) {
        self.key.zeroize();
        self.base_nonce.zeroize();
        self.used = true;
    }

    fn take_nonce(&mut self) -> Result<[u8; NONCE_LEN]> {
        if self.used {
            return Err(CryptoError::HpkeContextReused);
        }
        self.used = true;
        Ok(self.base_nonce)
    }

    pub(crate) fn seal(&mut self, aad: &[u8], plaintext: &[u8]) -> Result<Vec<u8>> {
        let nonce = self.take_nonce()?;
        let key = aead_key(&self.key)?;
        let mut buffer = Zeroizing::new(plaintext.to_vec());
        key.seal_in_place_append_tag(
            Nonce::assume_unique_for_key(nonce),
            Aad::from(aad),
            &mut *buffer,
        )
        .map_err(|_| CryptoError::Hpke("AEAD seal failed"))?;
        Ok(std::mem::take(&mut *buffer))
    }

    pub(crate) fn open(&mut self, aad: &[u8], ciphertext: &[u8]) -> Result<Zeroizing<Vec<u8>>> {
        let nonce = self.take_nonce()?;
        let key = aead_key(&self.key)?;
        let mut buffer = Zeroizing::new(ciphertext.to_vec());
        let plaintext_len = key
            .open_in_place(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(aad),
                buffer.as_mut_slice(),
            )
            .map_err(|_| CryptoError::HpkeOpen)?
            .len();
        buffer.truncate(plaintext_len);
        Ok(buffer)
    }
}

impl Drop for AeadContext {
    fn drop(&mut self) {
        self.wipe();
    }
}

/// Output of the sender key agreement and key schedule.
struct SenderSetup {
    enc: [u8; PUBLIC_KEY_LEN],
    #[cfg(test)]
    shared_secret: Zeroizing<[u8; SECRET_LEN]>,
    context: AeadContext,
}

/// RFC 9180 `SetupBaseS` with a caller-supplied ephemeral key. Tests use this to match vectors.
fn sender_setup(
    ephemeral_secret: &[u8; SECRET_LEN],
    recipient_public: &[u8; PUBLIC_KEY_LEN],
    info: &[u8],
) -> Result<SenderSetup> {
    let ephemeral = private_key(ephemeral_secret)?;
    let enc = public_key_of_private(&ephemeral)?;
    let dh = diffie_hellman(&ephemeral, recipient_public)?;
    let mut kem_context = Vec::with_capacity(PUBLIC_KEY_LEN.saturating_mul(2));
    kem_context.extend_from_slice(&enc);
    kem_context.extend_from_slice(recipient_public);
    let shared_secret = extract_and_expand(&dh, &kem_context)?;
    let context = key_schedule(shared_secret.as_slice(), info)?;
    Ok(SenderSetup {
        enc,
        #[cfg(test)]
        shared_secret,
        context,
    })
}

/// RFC 9180 `SetupBaseR`.
fn recipient_setup(
    enc: &[u8; PUBLIC_KEY_LEN],
    recipient_secret: &[u8; SECRET_LEN],
    info: &[u8],
) -> Result<AeadContext> {
    let recipient = private_key(recipient_secret)?;
    let recipient_public = public_key_of_private(&recipient)?;
    let dh = diffie_hellman(&recipient, enc)?;
    let mut kem_context = Vec::with_capacity(PUBLIC_KEY_LEN.saturating_mul(2));
    kem_context.extend_from_slice(enc);
    kem_context.extend_from_slice(&recipient_public);
    let shared_secret = extract_and_expand(&dh, &kem_context)?;
    key_schedule(shared_secret.as_slice(), info)
}

/// RFC 9180 section 4.1 `ExtractAndExpand`.
fn extract_and_expand(dh: &[u8], kem_context: &[u8]) -> Result<Zeroizing<[u8; SECRET_LEN]>> {
    let eae_prk = labeled_extract(&[], KEM_SUITE_ID, b"eae_prk", dh);
    let mut shared = Zeroizing::new([0u8; SECRET_LEN]);
    labeled_expand(
        eae_prk.as_slice(),
        KEM_SUITE_ID,
        b"shared_secret",
        kem_context,
        &mut *shared,
    )?;
    Ok(shared)
}

/// RFC 9180 section 5.1 base-mode key schedule (`mode = 0x00`, empty PSK).
fn key_schedule(shared_secret: &[u8], info: &[u8]) -> Result<AeadContext> {
    let psk_id_hash = labeled_extract(&[], HPKE_SUITE_ID, b"psk_id_hash", &[]);
    let info_hash = labeled_extract(&[], HPKE_SUITE_ID, b"info_hash", info);
    let mut context_info = Zeroizing::new(Vec::with_capacity(1 + 2 * SECRET_LEN));
    context_info.push(MODE_BASE);
    context_info.extend_from_slice(&psk_id_hash[..]);
    context_info.extend_from_slice(&info_hash[..]);

    let secret = labeled_extract(shared_secret, HPKE_SUITE_ID, b"secret", &[]);
    let mut key = Zeroizing::new([0u8; KEY_LEN]);
    labeled_expand(
        secret.as_slice(),
        HPKE_SUITE_ID,
        b"key",
        &context_info,
        &mut *key,
    )?;
    let mut base_nonce = Zeroizing::new([0u8; NONCE_LEN]);
    labeled_expand(
        secret.as_slice(),
        HPKE_SUITE_ID,
        b"base_nonce",
        &context_info,
        &mut *base_nonce,
    )?;
    Ok(AeadContext {
        key: *key,
        base_nonce: *base_nonce,
        used: false,
    })
}

/// `LabeledExtract(salt, label, ikm)` with the `HPKE-v1` prefix and the given suite id.
pub(crate) fn labeled_extract(
    salt: &[u8],
    suite_id: &[u8],
    label: &[u8],
    ikm: &[u8],
) -> Zeroizing<[u8; SECRET_LEN]> {
    let mut labeled_ikm = Zeroizing::new(Vec::with_capacity(
        HPKE_V1
            .len()
            .saturating_add(suite_id.len())
            .saturating_add(label.len())
            .saturating_add(ikm.len()),
    ));
    labeled_ikm.extend_from_slice(HPKE_V1);
    labeled_ikm.extend_from_slice(suite_id);
    labeled_ikm.extend_from_slice(label);
    labeled_ikm.extend_from_slice(ikm);
    hkdf_extract(salt, &labeled_ikm)
}

/// `LabeledExpand(prk, label, info, L)` with `L = out.len()`.
pub(crate) fn labeled_expand(
    prk: &[u8],
    suite_id: &[u8],
    label: &[u8],
    info: &[u8],
    out: &mut [u8],
) -> Result<()> {
    let length = u16::try_from(out.len()).map_err(|_| CryptoError::Hpke("output length"))?;
    let length_bytes = length.to_be_bytes();
    let parts: [&[u8]; 5] = [&length_bytes, HPKE_V1, suite_id, label, info];
    hkdf_expand(prk, &parts, out)
}

fn private_key(secret: &[u8; SECRET_LEN]) -> Result<PrivateKey> {
    PrivateKey::from_private_key(&X25519, secret)
        .map_err(|_| CryptoError::Hpke("X25519 private key rejected"))
}

fn public_key_of_private(key: &PrivateKey) -> Result<[u8; PUBLIC_KEY_LEN]> {
    let public = key
        .compute_public_key()
        .map_err(|_| CryptoError::Hpke("X25519 public key derivation failed"))?;
    Ok(fixed(public.as_ref()))
}

fn public_key_of(secret: &[u8; SECRET_LEN]) -> Result<[u8; PUBLIC_KEY_LEN]> {
    public_key_of_private(&private_key(secret)?)
}

fn diffie_hellman(
    private: &PrivateKey,
    peer_public: &[u8; PUBLIC_KEY_LEN],
) -> Result<Zeroizing<Vec<u8>>> {
    agreement::agree(
        private,
        UnparsedPublicKey::new(&X25519, peer_public),
        CryptoError::Hpke("X25519 agreement failed"),
        |material| Ok(Zeroizing::new(material.to_vec())),
    )
}

fn aead_key(key: &[u8; KEY_LEN]) -> Result<LessSafeKey> {
    let unbound = UnboundKey::new(&AES_256_GCM, key)
        .map_err(|_| CryptoError::Hpke("AES-256-GCM key rejected"))?;
    Ok(LessSafeKey::new(unbound))
}

fn parse_key(bytes: &[u8]) -> Result<[u8; PUBLIC_KEY_LEN]> {
    <[u8; PUBLIC_KEY_LEN]>::try_from(bytes).map_err(|_| CryptoError::Hpke("X25519 key length"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    /// RFC 9180 Appendix A.1.1, `(0x0020, 0x0001, 0x0002)`, mode 0 (Base), first encryption.
    /// Source: `test-vectors.json` (`origrfc-5f503c5`) as shipped by the `hpke` crate 0.14.0.
    const SKE_M: &str = "179d4b53b6365c45b600c4163b61d95cbc2f4d9e36f1695558dce265ab8bab11";
    const PKE_M: &str = "6c93e09869df3402d7bf231bf540fadd35cd56be14f97178f0954db94b7fc256";
    const SKR_M: &str = "497b4502664cfea5d5af0b39934dac72242a74f8480451e1aee7d6a53320333d";
    const PKR_M: &str = "430f4b9859665145a6b1ba274024487bd66f03a2dd577d7753c68d7d7d00c00c";
    const INFO: &str = "4f6465206f6e2061204772656369616e2055726e";
    const SHARED_SECRET: &str = "3101c54c3a4f87439eaac080699ed9bbcc726ffe44e860c0424ccb7e3e2ead7b";
    const KEY: &str = "f50b0609186798729ed0564b36ef2ef8044f1f9d05636874d1f46c819c7a669f";
    const BASE_NONCE: &str = "151d9929e2449747889bc923";
    const AAD: &str = "436f756e742d30";
    const PLAINTEXT: &str = "4265617574792069732074727574682c20747275746820626561757479";
    const CIPHERTEXT: &str = "e5d84cd531cfb583096e7cfa9641bd3079cf3a91cda813c52deb5f512be9931980a41de125a925cdad859d5b7a";

    fn hex_array<const N: usize>(value: &str) -> std::result::Result<[u8; N], Box<dyn Error>> {
        let bytes = hex::decode(value)?;
        Ok(<[u8; N]>::try_from(bytes.as_slice())?)
    }

    fn hex_vec(value: &str) -> std::result::Result<Vec<u8>, Box<dyn Error>> {
        Ok(hex::decode(value)?)
    }

    #[test]
    fn rfc9180_a1_base_mode_vector_matches() -> std::result::Result<(), Box<dyn Error>> {
        let ephemeral_secret: [u8; 32] = hex_array(SKE_M)?;
        let recipient_secret: [u8; 32] = hex_array(SKR_M)?;
        let ephemeral_public: [u8; 32] = hex_array(PKE_M)?;
        let recipient_public: [u8; 32] = hex_array(PKR_M)?;
        let info = hex_vec(INFO)?;

        assert_eq!(public_key_of(&ephemeral_secret)?, ephemeral_public);
        assert_eq!(public_key_of(&recipient_secret)?, recipient_public);

        let setup = sender_setup(&ephemeral_secret, &recipient_public, &info)?;
        assert_eq!(setup.enc, ephemeral_public);
        assert_eq!(&setup.shared_secret[..], &hex_vec(SHARED_SECRET)?[..]);
        assert_eq!(setup.context.key.as_slice(), hex_vec(KEY)?.as_slice());
        assert_eq!(
            setup.context.base_nonce.as_slice(),
            hex_vec(BASE_NONCE)?.as_slice()
        );

        let mut sender = setup.context;
        let aad = hex_vec(AAD)?;
        let plaintext = hex_vec(PLAINTEXT)?;
        assert_eq!(sender.seal(&aad, &plaintext)?, hex_vec(CIPHERTEXT)?);

        let mut recipient = recipient_setup(&ephemeral_public, &recipient_secret, &info)?;
        assert_eq!(
            recipient.open(&aad, &hex_vec(CIPHERTEXT)?)?.as_slice(),
            plaintext.as_slice()
        );
        Ok(())
    }

    #[test]
    fn aad_mismatch_fails_authentication() -> std::result::Result<(), Box<dyn Error>> {
        let setup = sender_setup(&hex_array(SKE_M)?, &hex_array(PKR_M)?, &hex_vec(INFO)?)?;
        let mut sender = setup.context;
        let ciphertext = sender.seal(b"bound-aad", b"secret prompt")?;

        let mut recipient =
            recipient_setup(&hex_array(PKE_M)?, &hex_array(SKR_M)?, &hex_vec(INFO)?)?;
        assert_eq!(
            recipient.open(b"other-aad", &ciphertext).err(),
            Some(CryptoError::HpkeOpen)
        );
        Ok(())
    }

    #[test]
    fn sender_context_rejects_reuse() -> std::result::Result<(), Box<dyn Error>> {
        let (secret, public) = generate_recipient_key()?;
        let (_enc, mut sender) = setup_base_sender(&public)?;
        sender.seal(b"aad", b"first")?;
        assert_eq!(
            sender.seal(b"aad", b"second").err(),
            Some(CryptoError::HpkeContextReused)
        );
        drop(secret);
        Ok(())
    }

    #[test]
    fn recipient_context_rejects_reuse() -> std::result::Result<(), Box<dyn Error>> {
        let (secret, public) = generate_recipient_key()?;
        let (enc, mut sender) = setup_base_sender(&public)?;
        let ciphertext = sender.seal(b"aad", b"message")?;
        let mut recipient = setup_base_recipient(&enc, &secret)?;
        assert_eq!(recipient.open(b"aad", &ciphertext)?.as_slice(), b"message");
        assert_eq!(
            recipient.open(b"aad", &ciphertext).err(),
            Some(CryptoError::HpkeContextReused)
        );
        Ok(())
    }

    #[test]
    fn zeroizing_a_spent_sender_keeps_it_spent() -> std::result::Result<(), Box<dyn Error>> {
        let (_secret, public) = generate_recipient_key()?;
        let (_enc, mut sender) = setup_base_sender(&public)?;
        sender.seal(b"aad", b"first")?;
        sender.0.wipe();
        assert_eq!(
            sender.seal(b"aad", b"second").err(),
            Some(CryptoError::HpkeContextReused)
        );
        Ok(())
    }

    #[test]
    fn public_api_roundtrips_and_rejects_wrong_recipient() -> std::result::Result<(), Box<dyn Error>>
    {
        let (secret, public) = generate_recipient_key()?;
        assert_eq!(recipient_public_key(&secret)?, public);
        let (enc, mut sender) = setup_base_sender(&public)?;
        let ciphertext = sender.seal(b"tenant-aad", b"prompt bytes")?;

        let mut right = setup_base_recipient(&enc, &secret)?;
        assert_eq!(
            right.open(b"tenant-aad", &ciphertext)?.as_slice(),
            b"prompt bytes"
        );

        let (wrong_secret, _) = generate_recipient_key()?;
        let mut wrong = setup_base_recipient(&enc, &wrong_secret)?;
        assert_eq!(
            wrong.open(b"tenant-aad", &ciphertext).err(),
            Some(CryptoError::HpkeOpen)
        );
        Ok(())
    }

    #[test]
    fn malformed_key_lengths_are_rejected() -> std::result::Result<(), Box<dyn Error>> {
        assert!(setup_base_sender(&[0u8; 31]).is_err());
        let (secret, _) = generate_recipient_key()?;
        assert!(setup_base_recipient(&[0u8; 33], &secret).is_err());
        Ok(())
    }

    #[test]
    fn recipient_secret_debug_is_redacted() -> std::result::Result<(), Box<dyn Error>> {
        let (secret, _) = generate_recipient_key()?;
        assert_eq!(format!("{secret:?}"), "RecipientSecretKey([REDACTED])");
        Ok(())
    }

    #[test]
    fn recipient_keypair_exposes_matching_verified_key() -> std::result::Result<(), Box<dyn Error>>
    {
        let keypair = RecipientKeypair::generate()?;
        let expected = recipient_public_key(keypair.secret())?;
        assert_eq!(keypair.public_key().public_key_bytes(), expected);
        let encoded = keypair.public_key().public_key_base64();
        assert_eq!(encoded.len(), 44);
        assert_eq!(
            base64::engine::general_purpose::STANDARD.decode(encoded)?,
            expected.to_vec()
        );
        Ok(())
    }

    #[test]
    fn seal_once_and_open_once_roundtrip() -> std::result::Result<(), Box<dyn Error>> {
        let keypair = RecipientKeypair::generate()?;
        let public = keypair.public_key().public_key_bytes();
        let (enc, ciphertext) = seal_once(&public, HPKE_INFO_V1, b"aad", b"prompt bytes")?;
        let plaintext = open_once(keypair.secret(), &enc, HPKE_INFO_V1, b"aad", &ciphertext)?;
        assert_eq!(plaintext.as_slice(), b"prompt bytes");
        Ok(())
    }

    #[test]
    fn open_once_rejects_wrong_info_aad_and_recipient() -> std::result::Result<(), Box<dyn Error>> {
        let keypair = RecipientKeypair::generate()?;
        let other = RecipientKeypair::generate()?;
        let public = keypair.public_key().public_key_bytes();
        let (enc, ciphertext) = seal_once(&public, b"ballast:other", b"aad", b"message")?;
        assert_eq!(
            open_once(keypair.secret(), &enc, HPKE_INFO_V1, b"aad", &ciphertext).err(),
            Some(CryptoError::HpkeOpen)
        );
        assert_eq!(
            open_once(
                keypair.secret(),
                &enc,
                b"ballast:other",
                b"other",
                &ciphertext
            )
            .err(),
            Some(CryptoError::HpkeOpen)
        );
        assert_eq!(
            open_once(other.secret(), &enc, b"ballast:other", b"aad", &ciphertext).err(),
            Some(CryptoError::HpkeOpen)
        );
        Ok(())
    }

    #[test]
    fn stream_sender_and_recipient_roundtrip_and_digest() -> std::result::Result<(), Box<dyn Error>>
    {
        let keypair = RecipientKeypair::generate()?;
        let pubkey = keypair.public_key().public_key_bytes();
        let (enc, mut sender) = setup_base_stream_sender(&pubkey)?;
        let mut recipient = setup_base_stream_recipient(&enc, keypair.secret())?;
        let aad_prefix = b"ballast:hpke:stream:chunk:v1\0test-prefix";

        let mut sender_digest = HpkeStreamDigest::new(&enc);
        let mut recipient_digest = HpkeStreamDigest::new(&enc);

        let (seq0, ct0) = sender.seal_chunk(aad_prefix, b"data: {\"a\":1}\n\n", false)?;
        assert_eq!(seq0, 0);
        assert_eq!(sender.status(), StreamStatus::Active);
        sender_digest.update(seq0, false, &ct0)?;

        let (seq1, ct1) = sender.seal_chunk(aad_prefix, b"data: {\"a\":2}\n\n", false)?;
        assert_eq!(seq1, 1);
        sender_digest.update(seq1, false, &ct1)?;

        let (seq2, ct2) = sender.seal_chunk(aad_prefix, b"data: [DONE]\n\n", true)?;
        assert_eq!(seq2, 2);
        assert_eq!(sender.status(), StreamStatus::Completed);
        sender_digest.update(seq2, true, &ct2)?;

        // Post-fin reuse fails closed.
        assert_eq!(
            sender.seal_chunk(aad_prefix, b"extra", false).err(),
            Some(CryptoError::HpkeStreamFinished)
        );

        let pt0 = recipient.open_chunk(aad_prefix, &ct0, false)?;
        assert_eq!(pt0.as_slice(), b"data: {\"a\":1}\n\n");
        assert!(!recipient.is_completed());
        recipient_digest.update(0, false, &ct0)?;

        let pt1 = recipient.open_chunk(aad_prefix, &ct1, false)?;
        assert_eq!(pt1.as_slice(), b"data: {\"a\":2}\n\n");
        recipient_digest.update(1, false, &ct1)?;

        let pt2 = recipient.open_chunk(aad_prefix, &ct2, true)?;
        assert_eq!(pt2.as_slice(), b"data: [DONE]\n\n");
        assert!(recipient.is_completed());
        assert_eq!(recipient.status(), StreamStatus::Completed);
        recipient_digest.update(2, true, &ct2)?;

        assert_eq!(
            recipient.open_chunk(aad_prefix, &ct2, true).err(),
            Some(CryptoError::HpkeStreamFinished)
        );

        let d1 = sender_digest.finalize_hex()?;
        let d2 = recipient_digest.finalize_hex()?;
        assert_eq!(d1, d2);
        assert_eq!(d1.len(), 64);
        assert_eq!(
            crate::sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        Ok(())
    }

    #[test]
    fn stream_rejects_fin_flip_reorder_failed_open_and_cross_domain(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let keypair = RecipientKeypair::generate()?;
        let pubkey = keypair.public_key().public_key_bytes();
        let aad_prefix = b"prefix";

        // 1. Cross-domain: single-shot ciphertext cannot open under stream context.
        let (single_enc, single_ct) = seal_once(&pubkey, HPKE_INFO_V1, aad_prefix, b"msg")?;
        let mut stream_rec = setup_base_stream_recipient(&single_enc, keypair.secret())?;
        assert_eq!(
            stream_rec.open_chunk(aad_prefix, &single_ct, true).err(),
            Some(CryptoError::HpkeOpen)
        );
        assert_eq!(stream_rec.status(), StreamStatus::Failed);
        assert!(!stream_rec.is_completed());

        // 2. Fin bit flip fails AEAD and permanently fails context (no oracle retries).
        let (enc, mut sender) = setup_base_stream_sender(&pubkey)?;
        let (_, ct0) = sender.seal_chunk(aad_prefix, b"chunk0", false)?;
        let (_, ct1) = sender.seal_chunk(aad_prefix, b"chunk1", true)?;
        let mut rec = setup_base_stream_recipient(&enc, keypair.secret())?;
        assert_eq!(
            rec.open_chunk(aad_prefix, &ct0, true).err(),
            Some(CryptoError::HpkeOpen)
        );
        assert_eq!(rec.status(), StreamStatus::Failed);
        assert!(!rec.is_completed());
        // Even passing the valid chunk0 with fin=false now fails with HpkeStreamFinished.
        assert_eq!(
            rec.open_chunk(aad_prefix, &ct0, false).err(),
            Some(CryptoError::HpkeStreamFinished)
        );

        // 3. Reordering (passing ct1 at seq 0) fails AEAD.
        let mut rec2 = setup_base_stream_recipient(&enc, keypair.secret())?;
        assert_eq!(
            rec2.open_chunk(aad_prefix, &ct1, true).err(),
            Some(CryptoError::HpkeOpen)
        );
        assert_eq!(rec2.status(), StreamStatus::Failed);

        // 4. Digest rejects finalize without fin and out-of-order seq.
        let mut digest = HpkeStreamDigest::new(&enc);
        assert!(digest.update(1, false, &ct1).is_err());
        digest.update(0, false, &ct0)?;
        assert!(digest.finalize_hex().is_err());
        Ok(())
    }

    #[test]
    fn stream_reserves_final_slot_for_terminal_chunk() -> std::result::Result<(), Box<dyn Error>> {
        let keypair = RecipientKeypair::generate()?;
        let pubkey = keypair.public_key().public_key_bytes();
        let (enc, mut sender) = setup_base_stream_sender(&pubkey)?;
        let mut recipient = setup_base_stream_recipient(&enc, keypair.secret())?;
        sender.0.next_seq = MAX_NON_FINAL_STREAM_SEQ;
        recipient.0.next_seq = MAX_NON_FINAL_STREAM_SEQ;

        // Non-final chunk at reserved slot returns HpkeStreamExhausted but keeps sender Active.
        assert_eq!(
            sender.seal_chunk(b"p", b"data", false).err(),
            Some(CryptoError::HpkeStreamExhausted)
        );
        assert_eq!(sender.status(), StreamStatus::Active);

        // Terminal fin=true chunk succeeds at the reserved slot.
        let (seq, ct) = sender.seal_chunk(b"p", b"err", true)?;
        assert_eq!(seq, MAX_NON_FINAL_STREAM_SEQ);
        assert_eq!(sender.status(), StreamStatus::Completed);

        let pt = recipient.open_chunk(b"p", &ct, true)?;
        assert_eq!(pt.as_slice(), b"err");
        assert!(recipient.is_completed());
        Ok(())
    }
}
