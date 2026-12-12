// SPDX-License-Identifier: Apache-2.0

//! RFC 9180 HPKE Base mode with the X-Wing hybrid KEM (ML-KEM-768 + X25519), HKDF-SHA256, and
//! AES-256-GCM.
//!
//! The suite is `(KEM 0x647a, KDF 0x0001, AEAD 0x0002)`, mode Base (`0x00`). The KEM follows
//! `draft-connolly-cfrg-xwing-kem` as used by `draft-ietf-hpke-pq`: the public key is
//! `pk_M || pk_X` ([`PQ_PUBLIC_KEY_LEN`] bytes), the encapsulated key is `ct_M || ct_X`
//! ([`PQ_ENC_LEN`] bytes), and the shared secret is
//! `SHA3-256(ss_M || ss_X || ct_X || pk_X || XWingLabel)`. HPKE uses that shared secret
//! directly in its key schedule.
//!
//! The recipient private key stays inside the process as an expanded ML-KEM-768 decapsulation
//! key plus an X25519 private key. The 32-byte X-Wing seed encoding is not exposed, because
//! `aws-lc-rs` does not offer seeded ML-KEM key generation.
//!
//! A request context seals or opens exactly one message, and the type system enforces it:
//! [`PqSenderContext::seal`] and [`PqRecipientContext::open`] consume the context. Both return a
//! [`PqResponseKey`], derived through the RFC 9180 secret export, for the response direction.
//! The recipient's key can only seal and the sender's key can only open, so the two peers never
//! seal under the same key and nonce. A response key handles one response or one bounded stream.
//!
//! A request context cannot seal twice:
//!
//! ```compile_fail
//! use ballast_crypto::hpke_pq::PqSenderContext;
//! fn twice(ctx: PqSenderContext) {
//!     let _first = ctx.seal(b"aad", b"one");
//!     let _second = ctx.seal(b"aad", b"two");
//! }
//! ```
//!
//! The sender's response key cannot seal:
//!
//! ```compile_fail
//! use ballast_crypto::hpke_pq::{PqResponseKey, ResponseOpener};
//! fn reply(key: PqResponseKey<ResponseOpener>) {
//!     let _ = key.seal_response(b"aad", b"reply");
//! }
//! ```

use std::fmt;
use std::marker::PhantomData;

use aws_lc_rs::agreement::{self, PrivateKey, UnparsedPublicKey, X25519};
use aws_lc_rs::digest::{Context as DigestContext, SHA256, SHA3_256};
use aws_lc_rs::kem::{AlgorithmId, Ciphertext, DecapsulationKey, EncapsulationKey, ML_KEM_768};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use zeroize::Zeroizing;

use crate::hpke::{labeled_expand, labeled_extract, AeadContext, StreamAeadContext, StreamStatus};
use crate::{constant_time_eq, fixed, CryptoError, Result};

/// HPKE KEM identifier for X-Wing (`MLKEM768-X25519`).
pub const HPKE_PQ_KEM_ID: u16 = 0x647a;

/// HPKE KDF identifier for HKDF-SHA256.
pub const HPKE_PQ_KDF_ID: u16 = 0x0001;

/// HPKE AEAD identifier for AES-256-GCM.
pub const HPKE_PQ_AEAD_ID: u16 = 0x0002;

/// RFC 9180 `suite_id = "HPKE" || I2OSP(kem_id, 2) || I2OSP(kdf_id, 2) || I2OSP(aead_id, 2)`.
pub const HPKE_PQ_SUITE_ID: &[u8] = b"HPKE\x64\x7a\x00\x01\x00\x02";

/// Versioned application `info` bound into every Ballast X-Wing HPKE key schedule.
pub const HPKE_PQ_INFO_V1: &[u8] = b"ballast:hpke:xwing:v1";

/// X-Wing combiner label, the ASCII string `\.//^\`.
pub const XWING_LABEL: [u8; 6] = [0x5c, 0x2e, 0x2f, 0x2f, 0x5e, 0x5c];

/// Length of an ML-KEM-768 encapsulation key (`pk_M`).
pub const MLKEM768_PUBLIC_KEY_LEN: usize = 1184;

/// Length of an ML-KEM-768 ciphertext (`ct_M`).
pub const MLKEM768_CIPHERTEXT_LEN: usize = 1088;

/// Length of an X25519 public key, ephemeral share, or shared secret.
pub const X25519_LEN: usize = 32;

/// Length of an X-Wing public key, `pk_M || pk_X`.
pub const PQ_PUBLIC_KEY_LEN: usize = MLKEM768_PUBLIC_KEY_LEN + X25519_LEN;

/// Length of an X-Wing encapsulated key, `ct_M || ct_X`.
pub const PQ_ENC_LEN: usize = MLKEM768_CIPHERTEXT_LEN + X25519_LEN;

/// Domain separator for [`pq_hpke_key_binding_digest`].
pub const PQ_HPKE_KEY_BINDING_DOMAIN: &[u8] = b"ballast:attest:hpke-key:v2\0";

/// RFC 9180 export context for the single-shot response AEAD key.
const RESPONSE_KEY_CONTEXT: &[u8] = b"ballast:hpke:xwing:response:key:v1";

/// RFC 9180 export context for the single-shot response AEAD base nonce.
const RESPONSE_NONCE_CONTEXT: &[u8] = b"ballast:hpke:xwing:response:nonce:v1";

/// RFC 9180 export context for the streaming response AEAD key (disjoint from single-shot).
const STREAM_KEY_CONTEXT: &[u8] = b"ballast:hpke:xwing:stream:key:v1";

/// RFC 9180 export context for the streaming response AEAD base nonce (disjoint from single-shot).
const STREAM_NONCE_CONTEXT: &[u8] = b"ballast:hpke:xwing:stream:nonce:v1";

/// [`PQ_PUBLIC_KEY_LEN`] as the `u32` length field of the binding digest.
const PQ_PUBLIC_KEY_LEN_U32: u32 = 1216;

const SECRET_LEN: usize = 32;
const KEY_LEN: usize = 32;
const NONCE_LEN: usize = 12;
const MODE_BASE: u8 = 0x00;
/// ML-KEM modulus `q` (FIPS 203).
const MLKEM_Q: u16 = 3329;
/// Length of the encoded vector `t_hat` at the start of an ML-KEM-768 encapsulation key.
const MLKEM768_T_HAT_LEN: usize = 1152;

/// Recipient X-Wing public key that only this crate can construct.
///
/// Attestation code accepts this type, so a key that never came from a
/// [`PqRecipientKeypair`] cannot reach a quote.
#[derive(Clone, PartialEq, Eq)]
pub struct VerifiedPqHpkeKey(Box<[u8; PQ_PUBLIC_KEY_LEN]>);

impl VerifiedPqHpkeKey {
    /// Returns the raw `pk_M || pk_X` public key bytes.
    #[must_use]
    pub fn public_key_bytes(&self) -> &[u8; PQ_PUBLIC_KEY_LEN] {
        &self.0
    }

    /// Returns the standard base64 encoding of the public key.
    #[must_use]
    pub fn public_key_base64(&self) -> String {
        STANDARD.encode(self.0.as_slice())
    }
}

impl fmt::Debug for VerifiedPqHpkeKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VerifiedPqHpkeKey")
            .field("sha256", &crate::sha256_hex(self.0.as_slice()))
            .finish()
    }
}

/// Validated X-Wing recipient public key for the sender side.
///
/// Construction checks the length, applies the FIPS 203 section 7.2 modulus check, parses the
/// key with `aws-lc-rs`, and rejects an X25519 share that yields the all-zero shared secret.
/// `aws-lc-rs` 1.19 applies the modulus check only at encapsulation, so this type applies it at
/// parse time.
pub struct PqRecipientPublicKey {
    binding: [u8; 32],
    ek_m: EncapsulationKey<AlgorithmId>,
    pk_x: [u8; X25519_LEN],
}

impl PqRecipientPublicKey {
    /// Parses and validates a `pk_M || pk_X` public key.
    ///
    /// # Errors
    /// Returns [`CryptoError::Hpke`] when the length is wrong, the ML-KEM-768 key fails the
    /// FIPS 203 modulus check, or the X25519 share is a low-order point.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (pk_m, pk_x) = split_public_key(bytes)?;
        if !mlkem768_modulus_check(pk_m) {
            return Err(CryptoError::Hpke(
                "ML-KEM-768 public key is not reduced modulo q",
            ));
        }
        let ek_m = EncapsulationKey::new(&ML_KEM_768, pk_m)
            .map_err(|_| CryptoError::Hpke("ML-KEM-768 public key rejected"))?;
        let probe = generate_x25519()?;
        x25519(&probe, pk_x)?;
        Ok(Self {
            binding: binding_digest(bytes),
            ek_m,
            pk_x: *pk_x,
        })
    }

    /// Validates a crate-minted [`VerifiedPqHpkeKey`] for the sender side.
    ///
    /// # Errors
    /// Returns [`CryptoError::Hpke`] when validation fails.
    pub fn from_verified(key: &VerifiedPqHpkeKey) -> Result<Self> {
        Self::from_bytes(key.0.as_slice())
    }
}

impl fmt::Debug for PqRecipientPublicKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PqRecipientPublicKey")
            .finish_non_exhaustive()
    }
}

/// X-Wing recipient key pair whose public half is a [`VerifiedPqHpkeKey`].
///
/// The private halves stay inside `aws-lc-rs`, which frees them with cleansing.
pub struct PqRecipientKeypair {
    dk_m: DecapsulationKey<AlgorithmId>,
    sk_x: PrivateKey,
    pk_x: [u8; X25519_LEN],
    public: VerifiedPqHpkeKey,
}

impl PqRecipientKeypair {
    /// Generates a fresh recipient key pair from the operating system random source.
    ///
    /// # Errors
    /// Returns [`CryptoError`] when key generation or encoding fails.
    pub fn generate() -> Result<Self> {
        let dk_m = DecapsulationKey::generate(&ML_KEM_768)
            .map_err(|_| CryptoError::Hpke("ML-KEM-768 key generation failed"))?;
        let pk_m_bytes = dk_m
            .encapsulation_key()
            .and_then(|ek| ek.key_bytes())
            .map_err(|_| CryptoError::Hpke("ML-KEM-768 public key encoding failed"))?;
        let sk_x = generate_x25519()?;
        let pk_x = x25519_public(&sk_x)?;
        let mut public = Box::new([0u8; PQ_PUBLIC_KEY_LEN]);
        let (dst_m, dst_x) = public.split_at_mut(MLKEM768_PUBLIC_KEY_LEN);
        if pk_m_bytes.as_ref().len() != dst_m.len() {
            return Err(CryptoError::Hpke("ML-KEM-768 public key length"));
        }
        dst_m.copy_from_slice(pk_m_bytes.as_ref());
        dst_x.copy_from_slice(&pk_x);
        Ok(Self {
            dk_m,
            sk_x,
            pk_x,
            public: VerifiedPqHpkeKey(public),
        })
    }

    /// Returns the verified public half.
    #[must_use]
    pub const fn public_key(&self) -> &VerifiedPqHpkeKey {
        &self.public
    }
}

impl fmt::Debug for PqRecipientKeypair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PqRecipientKeypair")
            .field("public", &self.public)
            .finish_non_exhaustive()
    }
}

/// Returns the attestation binding digest of a verified X-Wing public key:
/// `SHA-256(PQ_HPKE_KEY_BINDING_DOMAIN || I2OSP(0x647a, 2) || I2OSP(1216, 4) || pk)`.
#[must_use]
pub fn pq_hpke_key_binding_digest(pk: &VerifiedPqHpkeKey) -> [u8; 32] {
    binding_digest(pk.0.as_slice())
}
/// Returns the binding of a validated client-side public key.
#[must_use]
pub fn pq_hpke_key_binding_digest_from_public(pk: &PqRecipientPublicKey) -> [u8; 32] {
    pk.binding
}
fn binding_digest(bytes: &[u8]) -> [u8; 32] {
    let mut ctx = DigestContext::new(&SHA256);
    ctx.update(PQ_HPKE_KEY_BINDING_DOMAIN);
    ctx.update(&HPKE_PQ_KEM_ID.to_be_bytes());
    ctx.update(&PQ_PUBLIC_KEY_LEN_U32.to_be_bytes());
    ctx.update(bytes);
    fixed(ctx.finish().as_ref())
}

/// Sender-side HPKE KEM policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HpkePolicy {
    /// Use X-Wing when the recipient attests an X-Wing key; otherwise accept DHKEM(X25519).
    #[default]
    PreferPq,
    /// Use X-Wing only. Refuse a recipient that attests only a classical key.
    RequirePq,
}

/// KEM chosen by [`select_recipient_kem`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecipientKem {
    /// X-Wing (`0x647a`) through this module.
    XWing,
    /// DHKEM(X25519, HKDF-SHA256) (`0x0020`) through [`crate::hpke`].
    DhKemX25519,
}

/// Chooses the recipient KEM from the attested key kinds under `policy`.
///
/// An attested X-Wing key always wins. Under [`HpkePolicy::RequirePq`], a recipient without one
/// is refused, so a stripped PQ key cannot downgrade the sender.
///
/// # Errors
/// Returns [`CryptoError::Hpke`] when the policy requires X-Wing and none is attested, or when
/// no attested key exists.
pub fn select_recipient_kem(
    policy: HpkePolicy,
    has_attested_pq: bool,
    has_attested_classical: bool,
) -> Result<RecipientKem> {
    if has_attested_pq {
        return Ok(RecipientKem::XWing);
    }
    match policy {
        HpkePolicy::RequirePq => Err(CryptoError::Hpke(
            "policy requires a post-quantum recipient key",
        )),
        HpkePolicy::PreferPq if has_attested_classical => Ok(RecipientKem::DhKemX25519),
        HpkePolicy::PreferPq => Err(CryptoError::Hpke("no attested recipient key")),
    }
}

/// Sender context for one X-Wing HPKE request. Not `Clone`; dropping it zeroizes key material.
pub struct PqSenderContext {
    aead: AeadContext,
    exporter_secret: Exporter,
}

impl PqSenderContext {
    /// Seals the request and returns the ciphertext with the response key.
    ///
    /// # Errors
    /// Returns [`CryptoError::Hpke`] when AEAD sealing or the export fails.
    pub fn seal(
        self,
        aad: &[u8],
        plaintext: &[u8],
    ) -> Result<(Vec<u8>, PqResponseKey<ResponseOpener>)> {
        let Self {
            mut aead,
            exporter_secret,
        } = self;
        let ciphertext = aead.seal(aad, plaintext)?;
        let response = PqResponseKey::derive(&exporter_secret)?;
        Ok((ciphertext, response))
    }
}

impl fmt::Debug for PqSenderContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PqSenderContext([REDACTED])")
    }
}

/// Recipient context for one X-Wing HPKE request. Not `Clone`; dropping it zeroizes key material.
pub struct PqRecipientContext {
    aead: AeadContext,
    exporter_secret: Exporter,
}

impl PqRecipientContext {
    /// Opens the request and returns the plaintext with the response key.
    ///
    /// # Errors
    /// Returns [`CryptoError::HpkeOpen`] when authentication fails, or [`CryptoError::Hpke`]
    /// when the export fails.
    pub fn open(
        self,
        aad: &[u8],
        ciphertext: &[u8],
    ) -> Result<(Zeroizing<Vec<u8>>, PqResponseKey<ResponseSealer>)> {
        let Self {
            mut aead,
            exporter_secret,
        } = self;
        let plaintext = aead.open(aad, ciphertext)?;
        let response = PqResponseKey::derive(&exporter_secret)?;
        Ok((plaintext, response))
    }
}

impl fmt::Debug for PqRecipientContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PqRecipientContext([REDACTED])")
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Direction marker for a [`PqResponseKey`]. Only this crate implements it.
pub trait ResponseRole: sealed::Sealed {}

/// Role of the recipient's response key: it seals the response.
#[derive(Debug)]
pub enum ResponseSealer {}

/// Role of the sender's response key: it opens the response.
#[derive(Debug)]
pub enum ResponseOpener {}

impl sealed::Sealed for ResponseSealer {}
impl sealed::Sealed for ResponseOpener {}
impl ResponseRole for ResponseSealer {}
impl ResponseRole for ResponseOpener {}

/// Response-direction AEAD key exported from the request key schedule.
///
/// Both peers derive the same keys and nonces, with strictly disjoint key/nonce pairs for
/// single-shot responses vs. streaming responses so a single-shot ciphertext can never
/// authenticate as stream chunk 0. The role parameter lets only the recipient seal and only
/// the sender open. Every operation consumes the key, so its nonce space is used once.
///
/// **Replay note:** Callers sharing a recipient key across requests MUST atomically deduplicate
/// the encapsulation (`enc`) or request ID before sealing a response so a replayed request
/// cannot mint a second response under the same key/nonce.
pub struct PqResponseKey<R: ResponseRole> {
    key: Zeroizing<[u8; KEY_LEN]>,
    base_nonce: Zeroizing<[u8; NONCE_LEN]>,
    stream_key: Zeroizing<[u8; KEY_LEN]>,
    stream_base_nonce: Zeroizing<[u8; NONCE_LEN]>,
    role: PhantomData<R>,
}

impl<R: ResponseRole> PqResponseKey<R> {
    fn derive(exporter_secret: &Exporter) -> Result<Self> {
        let mut key = Zeroizing::new([0u8; KEY_LEN]);
        export(exporter_secret, RESPONSE_KEY_CONTEXT, &mut *key)?;
        let mut base_nonce = Zeroizing::new([0u8; NONCE_LEN]);
        export(exporter_secret, RESPONSE_NONCE_CONTEXT, &mut *base_nonce)?;
        let mut stream_key = Zeroizing::new([0u8; KEY_LEN]);
        export(exporter_secret, STREAM_KEY_CONTEXT, &mut *stream_key)?;
        let mut stream_base_nonce = Zeroizing::new([0u8; NONCE_LEN]);
        export(
            exporter_secret,
            STREAM_NONCE_CONTEXT,
            &mut *stream_base_nonce,
        )?;
        Ok(Self {
            key,
            base_nonce,
            stream_key,
            stream_base_nonce,
            role: PhantomData,
        })
    }
}

impl PqResponseKey<ResponseSealer> {
    /// Seals one response message.
    ///
    /// # Errors
    /// Returns [`CryptoError::Hpke`] when AEAD sealing fails.
    pub fn seal_response(self, aad: &[u8], plaintext: &[u8]) -> Result<Vec<u8>> {
        AeadContext::new(*self.key, *self.base_nonce).seal(aad, plaintext)
    }

    /// Turns the key into a bounded response stream sealer using its disjoint stream key/nonce.
    #[must_use]
    pub fn into_stream_sealer(self) -> PqStreamSealer {
        PqStreamSealer(StreamAeadContext::from_keys(
            *self.stream_key,
            *self.stream_base_nonce,
        ))
    }
}

impl PqResponseKey<ResponseOpener> {
    /// Opens one response message.
    ///
    /// # Errors
    /// Returns [`CryptoError::HpkeOpen`] when authentication fails.
    pub fn open_response(self, aad: &[u8], ciphertext: &[u8]) -> Result<Zeroizing<Vec<u8>>> {
        AeadContext::new(*self.key, *self.base_nonce).open(aad, ciphertext)
    }

    /// Turns the key into a bounded response stream opener using its disjoint stream key/nonce.
    #[must_use]
    pub fn into_stream_opener(self) -> PqStreamOpener {
        PqStreamOpener(StreamAeadContext::from_keys(
            *self.stream_key,
            *self.stream_base_nonce,
        ))
    }
}

impl<R: ResponseRole> fmt::Debug for PqResponseKey<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PqResponseKey([REDACTED])")
    }
}

/// Response stream sealer. Chunk `seq` uses nonce `base_nonce XOR I2OSP(seq, 12)` and AAD
/// `aad_prefix || I2OSP(seq, 8) || fin`, for at most
/// [`crate::hpke::MAX_HPKE_STREAM_CHUNKS`] chunks.
pub struct PqStreamSealer(StreamAeadContext);

impl PqStreamSealer {
    /// Seals the next chunk. A `fin = true` chunk ends the stream and wipes the key.
    ///
    /// # Errors
    /// Returns [`CryptoError::HpkeStreamFinished`] when the stream is not active,
    /// [`CryptoError::HpkeStreamExhausted`] at the chunk limit, or [`CryptoError::Hpke`] on AEAD
    /// failure.
    pub fn seal_chunk(
        &mut self,
        aad_prefix: &[u8],
        plaintext: &[u8],
        fin: bool,
    ) -> Result<(u64, Vec<u8>)> {
        self.0.seal_chunk(aad_prefix, plaintext, fin)
    }

    /// Returns the next sequence number.
    #[must_use]
    pub const fn next_seq(&self) -> u64 {
        self.0.next_seq()
    }

    /// Returns the lifecycle status.
    #[must_use]
    pub const fn status(&self) -> StreamStatus {
        self.0.status()
    }
}

impl fmt::Debug for PqStreamSealer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PqStreamSealer([REDACTED])")
    }
}

/// Response stream opener. Callers MUST check [`Self::is_completed`] at EOF to detect truncation.
pub struct PqStreamOpener(StreamAeadContext);

impl PqStreamOpener {
    /// Opens the next chunk. Any authentication failure ends the stream.
    ///
    /// # Errors
    /// Returns [`CryptoError::HpkeStreamFinished`] when the stream is not active,
    /// [`CryptoError::HpkeStreamExhausted`] at the chunk limit, or [`CryptoError::HpkeOpen`] when
    /// authentication fails.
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
        self.0.next_seq()
    }

    /// Returns the lifecycle status.
    #[must_use]
    pub const fn status(&self) -> StreamStatus {
        self.0.status()
    }

    /// Returns `true` only after an authenticated `fin = true` chunk.
    #[must_use]
    pub const fn is_completed(&self) -> bool {
        matches!(self.0.status(), StreamStatus::Completed)
    }
}

impl fmt::Debug for PqStreamOpener {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PqStreamOpener([REDACTED])")
    }
}

/// Starts a sender context for `recipient` under [`HPKE_PQ_INFO_V1`].
///
/// Returns the encapsulated key `ct_M || ct_X` and the single-use sender context.
///
/// # Errors
/// Returns [`CryptoError`] when encapsulation, key agreement, or the key schedule fails.
pub fn setup_pq_sender(
    recipient: &PqRecipientPublicKey,
) -> Result<([u8; PQ_ENC_LEN], PqSenderContext)> {
    let (enc, shared_secret) = xwing_encapsulate(recipient)?;
    let schedule = key_schedule_base(HPKE_PQ_SUITE_ID, shared_secret.as_slice(), HPKE_PQ_INFO_V1)?;
    Ok((
        enc,
        PqSenderContext {
            aead: AeadContext::new(*schedule.key, *schedule.base_nonce),
            exporter_secret: schedule.exporter_secret,
        },
    ))
}

/// Starts a recipient context from an encapsulated key under [`HPKE_PQ_INFO_V1`].
///
/// A tampered `ct_M` does not fail here: ML-KEM implicit rejection yields an unrelated shared
/// secret, and [`PqRecipientContext::open`] then fails with [`CryptoError::HpkeOpen`]. A
/// low-order `ct_X` fails here with the same [`CryptoError::HpkeOpen`].
///
/// # Errors
/// Returns [`CryptoError::Hpke`] when `enc` has the wrong length, or [`CryptoError::HpkeOpen`]
/// when decapsulation fails.
pub fn setup_pq_recipient(
    enc: &[u8],
    recipient: &PqRecipientKeypair,
) -> Result<PqRecipientContext> {
    let shared_secret = xwing_decapsulate(recipient, enc)?;
    let schedule = key_schedule_base(HPKE_PQ_SUITE_ID, shared_secret.as_slice(), HPKE_PQ_INFO_V1)?;
    Ok(PqRecipientContext {
        aead: AeadContext::new(*schedule.key, *schedule.base_nonce),
        exporter_secret: schedule.exporter_secret,
    })
}

/// X-Wing `Encapsulate(pk)`.
fn xwing_encapsulate(
    recipient: &PqRecipientPublicKey,
) -> Result<([u8; PQ_ENC_LEN], Zeroizing<[u8; SECRET_LEN]>)> {
    let (ct_m, ss_m) = recipient
        .ek_m
        .encapsulate()
        .map_err(|_| CryptoError::Hpke("ML-KEM-768 encapsulation failed"))?;
    let ss_m = shared_secret_32(ss_m.as_ref())
        .ok_or(CryptoError::Hpke("ML-KEM-768 shared secret length"))?;
    let ek_x = generate_x25519()?;
    let ct_x = x25519_public(&ek_x)?;
    let ss_x = x25519(&ek_x, &recipient.pk_x)?;
    let shared_secret = xwing_combiner(&ss_m, &ss_x, &ct_x, &recipient.pk_x);

    let mut enc = [0u8; PQ_ENC_LEN];
    let (dst_m, dst_x) = enc.split_at_mut(MLKEM768_CIPHERTEXT_LEN);
    if ct_m.as_ref().len() != dst_m.len() {
        return Err(CryptoError::Hpke("ML-KEM-768 ciphertext length"));
    }
    dst_m.copy_from_slice(ct_m.as_ref());
    dst_x.copy_from_slice(&ct_x);
    Ok((enc, shared_secret))
}

/// X-Wing `Decapsulate(sk, ct)`. Every failure after the length check is [`CryptoError::HpkeOpen`].
fn xwing_decapsulate(
    recipient: &PqRecipientKeypair,
    enc: &[u8],
) -> Result<Zeroizing<[u8; SECRET_LEN]>> {
    let (ct_m, ct_x) = enc
        .split_first_chunk::<MLKEM768_CIPHERTEXT_LEN>()
        .ok_or(CryptoError::Hpke("X-Wing encapsulated key length"))?;
    let ct_x = <&[u8; X25519_LEN]>::try_from(ct_x)
        .map_err(|_| CryptoError::Hpke("X-Wing encapsulated key length"))?;
    let ss_m = recipient
        .dk_m
        .decapsulate(Ciphertext::from(ct_m.as_slice()))
        .map_err(|_| CryptoError::HpkeOpen)?;
    let ss_m = shared_secret_32(ss_m.as_ref()).ok_or(CryptoError::HpkeOpen)?;
    let ss_x = x25519(&recipient.sk_x, ct_x).map_err(|_| CryptoError::HpkeOpen)?;
    Ok(xwing_combiner(&ss_m, &ss_x, ct_x, &recipient.pk_x))
}

/// X-Wing combiner: `SHA3-256(ss_M || ss_X || ct_X || pk_X || XWingLabel)`.
fn xwing_combiner(
    ss_m: &[u8; SECRET_LEN],
    ss_x: &[u8; X25519_LEN],
    ct_x: &[u8; X25519_LEN],
    pk_x: &[u8; X25519_LEN],
) -> Zeroizing<[u8; SECRET_LEN]> {
    let mut hasher = DigestContext::new(&SHA3_256);
    hasher.update(ss_m);
    hasher.update(ss_x);
    hasher.update(ct_x);
    hasher.update(pk_x);
    hasher.update(&XWING_LABEL);
    Zeroizing::new(fixed(hasher.finish().as_ref()))
}

/// Base-mode key schedule output.
struct KeySchedule {
    key: Zeroizing<[u8; KEY_LEN]>,
    base_nonce: Zeroizing<[u8; NONCE_LEN]>,
    exporter_secret: Exporter,
}

/// RFC 9180 section 5.1 `KeySchedule` for mode Base (`0x00`) with empty `psk` and `psk_id`.
fn key_schedule_base(suite_id: &[u8], shared_secret: &[u8], info: &[u8]) -> Result<KeySchedule> {
    let psk_id_hash = labeled_extract(&[], suite_id, b"psk_id_hash", &[]);
    let info_hash = labeled_extract(&[], suite_id, b"info_hash", info);
    let mut context = Zeroizing::new(Vec::with_capacity(1 + 2 * SECRET_LEN));
    context.push(MODE_BASE);
    context.extend_from_slice(psk_id_hash.as_slice());
    context.extend_from_slice(info_hash.as_slice());

    let secret = labeled_extract(shared_secret, suite_id, b"secret", &[]);
    let mut key = Zeroizing::new([0u8; KEY_LEN]);
    labeled_expand(secret.as_slice(), suite_id, b"key", &context, &mut *key)?;
    let mut base_nonce = Zeroizing::new([0u8; NONCE_LEN]);
    labeled_expand(
        secret.as_slice(),
        suite_id,
        b"base_nonce",
        &context,
        &mut *base_nonce,
    )?;
    let mut exporter_secret = Zeroizing::new([0u8; SECRET_LEN]);
    labeled_expand(
        secret.as_slice(),
        suite_id,
        b"exp",
        &context,
        &mut *exporter_secret,
    )?;
    Ok(KeySchedule {
        key,
        base_nonce,
        exporter_secret: Exporter::XWing(exporter_secret),
    })
}

enum Exporter {
    XWing(Zeroizing<[u8; 32]>),
    MlKem(Zeroizing<[u8; 48]>),
}
/// RFC 9180 section 5.3 `Export(exporter_context, L)`.
fn export(secret: &Exporter, context: &[u8], out: &mut [u8]) -> Result<()> {
    match secret {
        Exporter::XWing(key) => {
            labeled_expand(key.as_slice(), HPKE_PQ_SUITE_ID, b"sec", context, out)
        }
        Exporter::MlKem(key) => {
            let label: &[u8] = match context {
                RESPONSE_KEY_CONTEXT => b"ballast:hpke:mlkem1024:response:key:v1",
                RESPONSE_NONCE_CONTEXT => b"ballast:hpke:mlkem1024:response:nonce:v1",
                STREAM_KEY_CONTEXT => b"ballast:hpke:mlkem1024:stream:key:v1",
                STREAM_NONCE_CONTEXT => b"ballast:hpke:mlkem1024:stream:nonce:v1",
                _ => return Err(CryptoError::HpkeOpen),
            };
            expand384(key.as_slice(), b"sec", label, out)
        }
    }
}

fn split_public_key(bytes: &[u8]) -> Result<(&[u8; MLKEM768_PUBLIC_KEY_LEN], &[u8; X25519_LEN])> {
    let (pk_m, pk_x) = bytes
        .split_first_chunk::<MLKEM768_PUBLIC_KEY_LEN>()
        .ok_or(CryptoError::Hpke("X-Wing public key length"))?;
    let pk_x = <&[u8; X25519_LEN]>::try_from(pk_x)
        .map_err(|_| CryptoError::Hpke("X-Wing public key length"))?;
    Ok((pk_m, pk_x))
}

/// FIPS 203 section 7.2 modulus check: `ByteEncode12(ByteDecode12(t_hat)) == t_hat`, which holds
/// exactly when every 12-bit coefficient of `t_hat` is below `q`.
fn mlkem768_modulus_check(pk_m: &[u8; MLKEM768_PUBLIC_KEY_LEN]) -> bool {
    let Some((t_hat, _rho)) = pk_m.split_first_chunk::<MLKEM768_T_HAT_LEN>() else {
        return false;
    };
    t_hat.as_chunks::<3>().0.iter().all(|&[b0, b1, b2]| {
        let low = u16::from_le_bytes([b0, b1]) & 0x0fff;
        let high = u16::from_le_bytes([b1, b2]).wrapping_shr(4);
        low < MLKEM_Q && high < MLKEM_Q
    })
}

fn shared_secret_32(bytes: &[u8]) -> Option<Zeroizing<[u8; SECRET_LEN]>> {
    <[u8; SECRET_LEN]>::try_from(bytes).ok().map(Zeroizing::new)
}

fn generate_x25519() -> Result<PrivateKey> {
    PrivateKey::generate(&X25519).map_err(|_| CryptoError::Random)
}

fn x25519_public(key: &PrivateKey) -> Result<[u8; X25519_LEN]> {
    let public = key
        .compute_public_key()
        .map_err(|_| CryptoError::Hpke("X25519 public key derivation failed"))?;
    <[u8; X25519_LEN]>::try_from(public.as_ref())
        .map_err(|_| CryptoError::Hpke("X25519 public key length"))
}

/// X25519 with the RFC 7748 section 6.1 all-zero output check. Every low-order input,
/// in canonical or non-canonical encoding, yields the all-zero output and is rejected.
fn x25519(private: &PrivateKey, peer: &[u8; X25519_LEN]) -> Result<Zeroizing<[u8; X25519_LEN]>> {
    let shared = agreement::agree(
        private,
        UnparsedPublicKey::new(&X25519, peer),
        CryptoError::Hpke("X25519 agreement failed"),
        |material| {
            <[u8; X25519_LEN]>::try_from(material)
                .map(Zeroizing::new)
                .map_err(|_| CryptoError::Hpke("X25519 shared secret length"))
        },
    )?;
    if constant_time_eq(shared.as_slice(), &[0u8; X25519_LEN]) {
        return Err(CryptoError::Hpke("X25519 low-order point"));
    }
    Ok(shared)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    type TestResult = std::result::Result<(), Box<dyn Error>>;

    fn hex_vec(value: &str) -> std::result::Result<Vec<u8>, Box<dyn Error>> {
        Ok(hex::decode(value)?)
    }

    /// Low-order Curve25519 u-coordinates (RFC 7748 section 6.1): 0, 1, the two order-8
    /// points, p-1, p, p+1, and each with the ignored top bit set.
    const LOW_ORDER_X25519: [&str; 14] = [
        "0000000000000000000000000000000000000000000000000000000000000000",
        "0100000000000000000000000000000000000000000000000000000000000000",
        "e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800",
        "5f9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f1157",
        "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "eeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "0000000000000000000000000000000000000000000000000000000000000080",
        "0100000000000000000000000000000000000000000000000000000000000080",
        "e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b880",
        "5f9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f11d7",
        "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "eeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
    ];

    /// Golden values below come from an independent Python 3 standard-library implementation
    /// (`hashlib.sha3_256`, `hmac`), which also reproduces the RFC 9180 A.1.1 key and nonce.
    #[test]
    fn xwing_combiner_matches_independent_vector() -> TestResult {
        assert_eq!(&XWING_LABEL, br"\.//^\");
        let out = xwing_combiner(&[0x01; 32], &[0x02; 32], &[0x03; 32], &[0x04; 32]);
        assert_eq!(
            out.as_slice(),
            hex_vec("5c6bfaf8c3ec48ab3cee7c12129b39913b8a7fa1234115da7e1c55608ad19fb6")?
        );
        // Every input is bound: changing any one changes the output.
        let other = xwing_combiner(&[0x01; 32], &[0x02; 32], &[0x03; 32], &[0x05; 32]);
        assert_ne!(out.as_slice(), other.as_slice());
        Ok(())
    }

    #[test]
    fn key_schedule_matches_rfc9180_a1_base_vector() -> TestResult {
        let schedule = key_schedule_base(
            b"HPKE\x00\x20\x00\x01\x00\x02",
            &hex_vec("3101c54c3a4f87439eaac080699ed9bbcc726ffe44e860c0424ccb7e3e2ead7b")?,
            &hex_vec("4f6465206f6e2061204772656369616e2055726e")?,
        )?;
        assert_eq!(
            schedule.key.as_slice(),
            hex_vec("f50b0609186798729ed0564b36ef2ef8044f1f9d05636874d1f46c819c7a669f")?
        );
        assert_eq!(
            schedule.base_nonce.as_slice(),
            hex_vec("151d9929e2449747889bc923")?
        );
        Ok(())
    }

    #[test]
    fn mlkem1024_schedule_matches_independent_vector() -> TestResult {
        let schedule = schedule384(&[0x11; 32])?;
        assert_eq!(
            hex::encode(schedule.key.as_slice()),
            "5a35f0815030adcdcbd33af3adc803c9d7cc794bf067185b7b34092b5c622691"
        );
        assert_eq!(
            hex::encode(schedule.base_nonce.as_slice()),
            "ae2939bfe02de88c5ef57f9c"
        );
        Ok(())
    }
    #[test]
    fn key_schedule_matches_independent_xwing_suite_vector() -> TestResult {
        assert_eq!(
            HPKE_PQ_SUITE_ID,
            [
                b"HPKE".as_slice(),
                &HPKE_PQ_KEM_ID.to_be_bytes(),
                &HPKE_PQ_KDF_ID.to_be_bytes(),
                &HPKE_PQ_AEAD_ID.to_be_bytes()
            ]
            .concat()
            .as_slice()
        );
        let schedule = key_schedule_base(HPKE_PQ_SUITE_ID, &[0x11; 32], HPKE_PQ_INFO_V1)?;
        assert_eq!(
            schedule.key.as_slice(),
            hex_vec("05d20bc4e2b07461fe94223d09cabf6cc6d1bfae62c39b059f71e8fdd9ebfbb4")?
        );
        assert_eq!(
            schedule.base_nonce.as_slice(),
            hex_vec("76d63334327bef53c045794d")?
        );
        assert_eq!(
            match &schedule.exporter_secret {
                Exporter::XWing(s) => s.as_slice(),
                Exporter::MlKem(_) => return Err("wrong suite".into()),
            },
            hex_vec("17349a5aa094f951e49a7f3c4f33791229c8ecbe6e7304eb123843505ac64831")?
        );
        let response = PqResponseKey::<ResponseSealer>::derive(&schedule.exporter_secret)?;
        assert_eq!(
            response.key.as_slice(),
            hex_vec("19ccd49e23f49c975e6dad49d86452b7c326c83e011ae7c9f23ef192674e81b2")?
        );
        assert_eq!(
            response.base_nonce.as_slice(),
            hex_vec("596061f7ac5144afe758692d")?
        );
        Ok(())
    }

    #[test]
    fn wire_sizes_and_binding_digest() -> TestResult {
        assert_eq!(PQ_PUBLIC_KEY_LEN, 1216);
        assert_eq!(PQ_ENC_LEN, 1120);
        assert_eq!(usize::try_from(PQ_PUBLIC_KEY_LEN_U32)?, PQ_PUBLIC_KEY_LEN);
        let keypair = PqRecipientKeypair::generate()?;
        assert_eq!(keypair.public_key().public_key_bytes().len(), 1216);
        let recipient = PqRecipientPublicKey::from_verified(keypair.public_key())?;
        assert_eq!(
            pq_hpke_key_binding_digest_from_public(&recipient),
            pq_hpke_key_binding_digest(keypair.public_key())
        );
        let (enc, _sender) = setup_pq_sender(&recipient)?;
        assert_eq!(enc.len(), 1120);

        let mut fixed_bytes = [0u8; PQ_PUBLIC_KEY_LEN];
        for (index, byte) in fixed_bytes.iter_mut().enumerate() {
            *byte = u8::try_from(index % 251)?;
        }
        let pk = VerifiedPqHpkeKey(Box::new(fixed_bytes));
        assert_eq!(
            pq_hpke_key_binding_digest(&pk).as_slice(),
            hex_vec("168468a8ca7ccdecc649c04bc557d18cd15a4ceb7e2ce5cb3a22ac000b304ee5")?
        );
        Ok(())
    }

    #[test]
    fn bidirectional_request_response_and_stream_roundtrip() -> TestResult {
        let keypair = PqRecipientKeypair::generate()?;
        let recipient = PqRecipientPublicKey::from_bytes(keypair.public_key().public_key_bytes())?;

        // Request plus single-shot response.
        let (enc, sender) = setup_pq_sender(&recipient)?;
        let (request_ct, sender_response) = sender.seal(b"req-aad", b"prompt bytes")?;
        let recipient_ctx = setup_pq_recipient(&enc, &keypair)?;
        let (request_plain, recipient_response) = recipient_ctx.open(b"req-aad", &request_ct)?;
        assert_eq!(request_plain.as_slice(), b"prompt bytes");
        let response_ct = recipient_response.seal_response(b"resp-aad", b"completion")?;
        assert_eq!(
            sender_response
                .open_response(b"resp-aad", &response_ct)?
                .as_slice(),
            b"completion"
        );

        // Request plus streamed response.
        let (enc, sender) = setup_pq_sender(&recipient)?;
        let (request_ct, sender_response) = sender.seal(b"req-aad", b"stream please")?;
        let (_, recipient_response) =
            setup_pq_recipient(&enc, &keypair)?.open(b"req-aad", &request_ct)?;
        let mut sealer = recipient_response.into_stream_sealer();
        let mut opener = sender_response.into_stream_opener();
        let (seq0, ct0) = sealer.seal_chunk(b"p", b"chunk-0", false)?;
        let (seq1, ct1) = sealer.seal_chunk(b"p", b"chunk-1", true)?;
        assert_eq!((seq0, seq1), (0, 1));
        assert_eq!(sealer.status(), StreamStatus::Completed);
        assert_eq!(opener.open_chunk(b"p", &ct0, false)?.as_slice(), b"chunk-0");
        assert!(!opener.is_completed());
        assert_eq!(opener.open_chunk(b"p", &ct1, true)?.as_slice(), b"chunk-1");
        assert!(opener.is_completed());
        assert_eq!(opener.next_seq(), 2);
        assert_eq!(
            sealer.seal_chunk(b"p", b"late", false).err(),
            Some(CryptoError::HpkeStreamFinished)
        );
        Ok(())
    }

    #[test]
    fn response_key_is_independent_of_request_key() -> TestResult {
        let keypair = PqRecipientKeypair::generate()?;
        let recipient = PqRecipientPublicKey::from_verified(keypair.public_key())?;
        let (enc, sender) = setup_pq_sender(&recipient)?;
        let (request_ct, sender_response) = sender.seal(b"aad", b"same")?;
        let (_, recipient_response) =
            setup_pq_recipient(&enc, &keypair)?.open(b"aad", &request_ct)?;
        // A request ciphertext does not open under the response key, even with equal inputs.
        assert_eq!(
            sender_response.open_response(b"aad", &request_ct).err(),
            Some(CryptoError::HpkeOpen)
        );
        // The recipient's sealed response differs from the request for the same plaintext and AAD.
        assert_ne!(
            recipient_response.seal_response(b"aad", b"same")?,
            request_ct
        );
        Ok(())
    }

    #[test]
    fn tampered_aad_ct_m_ct_x_and_body_fail_with_opaque_error() -> TestResult {
        let keypair = PqRecipientKeypair::generate()?;
        let recipient = PqRecipientPublicKey::from_verified(keypair.public_key())?;
        let (enc, sender) = setup_pq_sender(&recipient)?;
        let (ct, _) = sender.seal(b"aad", b"secret")?;

        // Wrong AAD.
        let opened = setup_pq_recipient(&enc, &keypair)?.open(b"other", &ct);
        assert_eq!(opened.err(), Some(CryptoError::HpkeOpen));

        // Tampered ct_M: implicit rejection gives a wrong secret, so only AEAD open fails.
        let mut bad_m = enc;
        if let Some(byte) = bad_m.get_mut(17) {
            *byte ^= 0x01;
        }
        let ctx = setup_pq_recipient(&bad_m, &keypair)?;
        assert_eq!(ctx.open(b"aad", &ct).err(), Some(CryptoError::HpkeOpen));

        // Tampered ct_X (still a valid point).
        let mut bad_x = enc;
        if let Some(byte) = bad_x.get_mut(MLKEM768_CIPHERTEXT_LEN.saturating_add(3)) {
            *byte ^= 0x01;
        }
        let opened = setup_pq_recipient(&bad_x, &keypair).and_then(|ctx| ctx.open(b"aad", &ct));
        assert_eq!(opened.err(), Some(CryptoError::HpkeOpen));

        // Tampered ciphertext body.
        let mut bad_ct = ct.clone();
        if let Some(byte) = bad_ct.first_mut() {
            *byte ^= 0x80;
        }
        let opened = setup_pq_recipient(&enc, &keypair)?.open(b"aad", &bad_ct);
        assert_eq!(opened.err(), Some(CryptoError::HpkeOpen));

        // Wrong recipient.
        let other = PqRecipientKeypair::generate()?;
        let opened = setup_pq_recipient(&enc, &other)?.open(b"aad", &ct);
        assert_eq!(opened.err(), Some(CryptoError::HpkeOpen));

        // Wrong length is a framing error, not an open failure.
        assert!(matches!(
            setup_pq_recipient(
                enc.get(..PQ_ENC_LEN.saturating_sub(1)).ok_or("slice")?,
                &keypair
            )
            .err(),
            Some(CryptoError::Hpke(_))
        ));
        Ok(())
    }

    #[test]
    fn low_order_x25519_points_are_rejected_on_both_sides() -> TestResult {
        let keypair = PqRecipientKeypair::generate()?;
        let valid = keypair.public_key().public_key_bytes();
        let recipient = PqRecipientPublicKey::from_bytes(valid)?;
        let (enc, sender) = setup_pq_sender(&recipient)?;
        let (ct, _) = sender.seal(b"aad", b"m")?;

        for point in LOW_ORDER_X25519 {
            let point = hex_vec(point)?;

            // Sender side: recipient public key with a low-order pk_X.
            let mut pk = *valid;
            pk.get_mut(MLKEM768_PUBLIC_KEY_LEN..)
                .ok_or("slice")?
                .copy_from_slice(&point);
            assert!(
                matches!(
                    PqRecipientPublicKey::from_bytes(&pk).err(),
                    Some(CryptoError::Hpke(_))
                ),
                "pk_X {} accepted",
                hex::encode(&point)
            );

            // Recipient side: encapsulated key with a low-order ct_X.
            let mut bad_enc = enc;
            bad_enc
                .get_mut(MLKEM768_CIPHERTEXT_LEN..)
                .ok_or("slice")?
                .copy_from_slice(&point);
            let opened =
                setup_pq_recipient(&bad_enc, &keypair).and_then(|ctx| ctx.open(b"aad", &ct));
            assert_eq!(opened.err(), Some(CryptoError::HpkeOpen));
        }
        Ok(())
    }

    #[test]
    fn non_reduced_mlkem_public_key_is_rejected() -> TestResult {
        let keypair = PqRecipientKeypair::generate()?;
        let mut pk = *keypair.public_key().public_key_bytes();
        // Coefficient 0 is the low 12 bits of bytes 0..2; set it to 0xFFF >= q.
        let first = pk.first_mut().ok_or("byte")?;
        *first = 0xff;
        let second = pk.get_mut(1).ok_or("byte")?;
        *second |= 0x0f;
        assert!(matches!(
            PqRecipientPublicKey::from_bytes(&pk).err(),
            Some(CryptoError::Hpke(_))
        ));
        // Coefficient q itself is also out of range.
        let mut pk_q = *keypair.public_key().public_key_bytes();
        let q = MLKEM_Q.to_le_bytes();
        *pk_q.first_mut().ok_or("byte")? = *q.first().ok_or("byte")?;
        let b1 = pk_q.get_mut(1).ok_or("byte")?;
        *b1 = (*b1 & 0xf0) | (*q.get(1).ok_or("byte")? & 0x0f);
        assert!(matches!(
            PqRecipientPublicKey::from_bytes(&pk_q).err(),
            Some(CryptoError::Hpke(_))
        ));
        // Coefficient q - 1 is the largest reduced value and is accepted.
        let mut pk_max = *keypair.public_key().public_key_bytes();
        let q_minus_one = MLKEM_Q.saturating_sub(1).to_le_bytes();
        *pk_max.first_mut().ok_or("byte")? = *q_minus_one.first().ok_or("byte")?;
        let b1 = pk_max.get_mut(1).ok_or("byte")?;
        *b1 = (*b1 & 0xf0) | (*q_minus_one.get(1).ok_or("byte")? & 0x0f);
        assert!(PqRecipientPublicKey::from_bytes(&pk_max).is_ok());
        // The odd coefficient of the last triple in t_hat (bytes 1150..1152) set to 0xFFF.
        let mut pk_last = *keypair.public_key().public_key_bytes();
        *pk_last.get_mut(1150).ok_or("byte")? |= 0xf0;
        *pk_last.get_mut(1151).ok_or("byte")? = 0xff;
        assert!(matches!(
            PqRecipientPublicKey::from_bytes(&pk_last).err(),
            Some(CryptoError::Hpke(_))
        ));
        // Wrong lengths.
        let short = pk
            .get(..PQ_PUBLIC_KEY_LEN.saturating_sub(1))
            .ok_or("slice")?;
        assert!(PqRecipientPublicKey::from_bytes(short).is_err());
        assert!(PqRecipientPublicKey::from_bytes(&[pk.as_slice(), &[0]].concat()).is_err());
        Ok(())
    }

    #[test]
    fn sender_policy_refuses_downgrade_and_prefers_pq() {
        assert_eq!(HpkePolicy::default(), HpkePolicy::PreferPq);
        assert_eq!(
            select_recipient_kem(HpkePolicy::PreferPq, true, true),
            Ok(RecipientKem::XWing)
        );
        assert_eq!(
            select_recipient_kem(HpkePolicy::PreferPq, false, true),
            Ok(RecipientKem::DhKemX25519)
        );
        assert_eq!(
            select_recipient_kem(HpkePolicy::RequirePq, true, true),
            Ok(RecipientKem::XWing)
        );
        assert!(matches!(
            select_recipient_kem(HpkePolicy::RequirePq, false, true),
            Err(CryptoError::Hpke(_))
        ));
        assert!(matches!(
            select_recipient_kem(HpkePolicy::RequirePq, false, false),
            Err(CryptoError::Hpke(_))
        ));
        assert!(matches!(
            select_recipient_kem(HpkePolicy::PreferPq, false, false),
            Err(CryptoError::Hpke(_))
        ));
    }

    #[test]
    fn debug_output_is_redacted() -> TestResult {
        let keypair = PqRecipientKeypair::generate()?;
        let recipient = PqRecipientPublicKey::from_verified(keypair.public_key())?;
        let (_, sender) = setup_pq_sender(&recipient)?;
        assert_eq!(format!("{sender:?}"), "PqSenderContext([REDACTED])");
        let rendered = format!("{keypair:?}");
        assert!(rendered.starts_with("PqRecipientKeypair"));
        assert!(rendered.len() < 200);
        Ok(())
    }
}

const L5_SUITE: &[u8] = b"HPKE\x00\x42\x00\x02\x00\x02";
use aws_lc_rs::{hmac, kem::ML_KEM_1024};
fn mac384(key: &[u8], parts: &[&[u8]]) -> Zeroizing<Vec<u8>> {
    let mut ctx = hmac::Context::with_key(&hmac::Key::new(hmac::HMAC_SHA384, key));
    for part in parts {
        ctx.update(part);
    }
    Zeroizing::new(ctx.sign().as_ref().to_vec())
}
// All outputs fit one HKDF block.
fn expand384(key: &[u8], label: &[u8], info: &[u8], out: &mut [u8]) -> Result<()> {
    let len = u16::try_from(out.len()).map_err(|_| CryptoError::HpkeOpen)?;
    let block = mac384(
        key,
        &[&len.to_be_bytes(), b"HPKE-v1", L5_SUITE, label, info, &[1]],
    );
    out.copy_from_slice(block.get(..out.len()).ok_or(CryptoError::HpkeOpen)?);
    Ok(())
}
fn schedule384(ss: &[u8]) -> Result<KeySchedule> {
    if ss.len() != 32 {
        return Err(CryptoError::HpkeOpen);
    }
    let extract =
        |salt: &[u8], label: &[u8], ikm: &[u8]| mac384(salt, &[b"HPKE-v1", L5_SUITE, label, ikm]);
    let mut ctx = vec![0];
    ctx.extend_from_slice(&extract(&[], b"psk_id_hash", &[]));
    ctx.extend_from_slice(&extract(&[], b"info_hash", b"ballast:hpke:mlkem1024:v1"));
    let secret = extract(ss, b"secret", &[]);
    let mut key = Zeroizing::new([0; 32]);
    let mut base_nonce = Zeroizing::new([0; 12]);
    let mut exporter_secret = Zeroizing::new([0; 48]);
    expand384(&secret, b"key", &ctx, &mut *key)?;
    expand384(&secret, b"base_nonce", &ctx, &mut *base_nonce)?;
    expand384(&secret, b"exp", &ctx, &mut *exporter_secret)?;
    Ok(KeySchedule {
        key,
        base_nonce,
        exporter_secret: Exporter::MlKem(exporter_secret),
    })
}
#[derive(Debug)]
pub struct MlKem1024Keypair {
    private: DecapsulationKey<AlgorithmId>,
    public: Vec<u8>,
}
impl MlKem1024Keypair {
    #[must_use]
    pub fn public_key(&self) -> &[u8] {
        &self.public
    }
    /// # Errors
    /// Fails on key generation or encoding failure.
    pub fn generate() -> Result<Self> {
        let private =
            DecapsulationKey::generate(&ML_KEM_1024).map_err(|_| CryptoError::KeyRejected)?;
        let public = private
            .encapsulation_key()
            .and_then(|k| k.key_bytes())
            .map_err(|_| CryptoError::KeyRejected)?
            .as_ref()
            .to_vec();
        Ok(Self { private, public })
    }
    /// # Errors
    /// Rejects malformed encapsulations.
    pub fn recipient(&self, enc: &[u8]) -> Result<PqRecipientContext> {
        if enc.len() != 1568 {
            return Err(CryptoError::HpkeOpen);
        }
        let ss = self
            .private
            .decapsulate(Ciphertext::from(enc))
            .map_err(|_| CryptoError::HpkeOpen)?;
        let s = schedule384(ss.as_ref())?;
        Ok(PqRecipientContext {
            aead: AeadContext::new(*s.key, *s.base_nonce),
            exporter_secret: s.exporter_secret,
        })
    }
}
/// # Errors
/// Rejects invalid recipient keys or encapsulation failure.
pub fn setup_mlkem1024_sender(pk: &[u8]) -> Result<(Vec<u8>, PqSenderContext)> {
    let (ct, ss) = EncapsulationKey::new(&ML_KEM_1024, pk)
        .map_err(|_| CryptoError::KeyRejected)?
        .encapsulate()
        .map_err(|_| CryptoError::KeyRejected)?;
    let s = schedule384(ss.as_ref())?;
    Ok((
        ct.as_ref().to_vec(),
        PqSenderContext {
            aead: AeadContext::new(*s.key, *s.base_nonce),
            exporter_secret: s.exporter_secret,
        },
    ))
}
