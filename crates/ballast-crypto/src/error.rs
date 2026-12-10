// SPDX-License-Identifier: Apache-2.0

//! Error type shared by every `ballast-crypto` module.

use thiserror::Error;

/// Failure reported by a `ballast-crypto` operation.
///
/// Messages name the failed check only. They never include key material,
/// plaintext, or signed payload bytes.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CryptoError {
    #[error("invalid PEM input: {0}")]
    InvalidPem(&'static str),
    #[error("TLS server configuration rejected: {0}")]
    TlsConfig(String),
    #[error("TLS reload rejected: leaf SPKI digest changed")]
    TlsSpkiMismatch,
    #[error("private file rejected: {0}")]
    PrivateFile(&'static str),
    #[error("invalid X.509 certificate: {0}")]
    Certificate(String),
    #[error("FIPS mode is required but rustls reports it inactive")]
    FipsNotActive,
    #[error("weights path is a symlink: {0}")]
    WeightsSymlink(String),
    #[error("weights path is not a regular file or directory: {0}")]
    WeightsNonRegular(String),
    #[error("weights path changed between the identity check and open: {0}")]
    WeightsIdentityChanged(String),
    #[error("weights directory is empty: {0}")]
    WeightsEmptyDirectory(String),
    #[error("weights root is not a directory")]
    WeightsRootNotDirectory,
    #[error("weights path is not valid UTF-8")]
    WeightsNonUtf8Path,
    #[error("expected weights digest must be 64 lowercase hex characters")]
    InvalidExpectedDigest,
    #[error("weights digest does not match the expected pin")]
    WeightsDigestMismatch,
    #[error("I/O failed: {0}")]
    Io(String),
    #[error("random number generation failed")]
    Random,
    #[error("boot secret must be exactly 32 bytes")]
    InvalidBootSecretLength,
    #[error("HKDF output length is out of range")]
    KdfLength,
    #[error("Ed25519 key rejected")]
    KeyRejected,
    #[error("Ed25519 signature is invalid")]
    SignatureInvalid,
    #[error("invalid base64 field: {0}")]
    Base64(&'static str),
    #[error("signed payload is invalid: {0}")]
    Schema(String),
    #[error("grant envelope is malformed: {0}")]
    GrantEnvelope(&'static str),
    #[error("HPKE operation failed: {0}")]
    Hpke(&'static str),
    #[error("HPKE AEAD authentication failed")]
    HpkeOpen,
    #[error("HPKE context was already used")]
    HpkeContextReused,
    #[error("HPKE stream context is no longer active")]
    HpkeStreamFinished,
    #[error("HPKE stream sequence limit reached")]
    HpkeStreamExhausted,
    #[error("HPKE stream digest error: {0}")]
    HpkeStreamDigest(&'static str),
    #[error("weight key file is invalid: {0}")]
    WeightKeyFile(&'static str),
    #[error("sealed weights archive is malformed: {0}")]
    SealedArchive(&'static str),
    #[error("sealed weights path is rejected: {0}")]
    SealedPath(&'static str),
    #[error("sealed weights chunk failed authentication")]
    SealedAuthentication,
    #[error("sealed weights manifest does not match the extracted bytes")]
    SealedManifestMismatch,
    #[error("sealed weights archive already exists: {0}")]
    SealedArchiveExists(String),
    #[error("RAM weights directory is invalid: {0}")]
    RamDir(&'static str),
    #[error("RAM weights directory is not on ramfs")]
    RamDirNotRamfs,
    #[error("operation requires Linux ramfs and is unavailable on this platform")]
    UnsupportedPlatform,
    #[error("receipt ledger verification failed: {0}")]
    Ledger(&'static str),
}

impl From<rustix::io::Errno> for CryptoError {
    fn from(err: rustix::io::Errno) -> Self {
        Self::from(std::io::Error::from(err))
    }
}

impl From<std::io::Error> for CryptoError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.kind().to_string())
    }
}
