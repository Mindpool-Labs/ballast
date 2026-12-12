// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

//! FIPS 140-3 TLS 1.3, streaming weight verification, HKDF key derivation,
//! Ed25519 receipts, and RFC 9180 HPKE primitives for Ballast.

pub mod error;
pub mod evidence;
pub mod hpke;
pub mod hpke_pq;
pub mod keys;
pub mod ledger;
pub mod receipt;
#[cfg(unix)]
pub mod sealed_weights;
pub mod tls;
pub mod weights;

#[cfg(test)]
mod adversarial_tests;
#[cfg(test)]
mod golden_vectors_tests;

pub use error::CryptoError;
pub use tls::{
    read_private_0600_file_zeroizing, read_regular_file_zeroizing, server_config_with_resolver,
    server_config_with_resolver_with_pq_policy, tls_kex_summary, PqTlsPolicy,
    ReloadableCertResolver, StagedTlsCert, TlsKexSummary, MAX_TLS_PEM_BYTES,
};

/// The 8 small-order torsion points on Ed25519 (weak keys rejected by `is_weak`).
const ED25519_SMALL_ORDER_POINTS: [[u8; 32]; 8] = [
    [
        1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0,
    ],
    [
        236, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
        255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 127,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 128,
    ],
    [
        38, 232, 149, 143, 194, 178, 39, 176, 69, 195, 244, 137, 242, 239, 152, 240, 213, 223, 172,
        5, 211, 198, 51, 57, 177, 56, 2, 136, 109, 83, 252, 5,
    ],
    [
        38, 232, 149, 143, 194, 178, 39, 176, 69, 195, 244, 137, 242, 239, 152, 240, 213, 223, 172,
        5, 211, 198, 51, 57, 177, 56, 2, 136, 109, 83, 252, 133,
    ],
    [
        199, 23, 106, 112, 61, 77, 216, 79, 186, 60, 11, 118, 13, 16, 103, 15, 42, 32, 83, 250, 44,
        57, 204, 198, 78, 199, 253, 119, 146, 172, 3, 250,
    ],
    [
        199, 23, 106, 112, 61, 77, 216, 79, 186, 60, 11, 118, 13, 16, 103, 15, 42, 32, 83, 250, 44,
        57, 204, 198, 78, 199, 253, 119, 146, 172, 3, 122,
    ],
];

fn has_canonical_curve25519_y(key: &[u8; 32]) -> bool {
    let [b0, mid @ .., b31] = key;
    !(*b0 >= 0xed && (*b31 & 0x7f) == 0x7f && mid.iter().all(|b| *b == 0xff))
}

/// Validates a raw 32-byte Ed25519 verifying key, rejecting non-canonical Y-coordinates,
/// small-order torsion points, and any key rejected by `aws-lc-rs`.
///
/// # Errors
/// Returns [`CryptoError::KeyRejected`] when the key is weak, non-canonical, or invalid.
pub fn validate_ed25519_verifying_key_bytes(key: &[u8; 32]) -> Result<()> {
    if !has_canonical_curve25519_y(key) {
        return Err(CryptoError::KeyRejected);
    }
    if ED25519_SMALL_ORDER_POINTS
        .iter()
        .any(|weak| constant_time_eq(key, weak))
    {
        return Err(CryptoError::KeyRejected);
    }
    aws_lc_rs::signature::ParsedPublicKey::new(&aws_lc_rs::signature::ED25519, *key)
        .map_err(|_| CryptoError::KeyRejected)?;
    Ok(())
}

/// Parses a canonical standard-base64 32-byte Ed25519 verifying key and rejects weak/small-order keys.
///
/// # Errors
/// Returns [`CryptoError::Base64`] when the encoding is non-canonical or not 32 bytes, or
/// [`CryptoError::KeyRejected`] when `aws-lc-rs` rejects the key or it is a small-order/non-canonical point.
pub fn parse_strict_ed25519_verifying_key_base64(value: &str) -> Result<[u8; 32]> {
    use base64::engine::general_purpose::STANDARD;
    use base64::Engine as _;

    let bytes = STANDARD
        .decode(value)
        .map_err(|_| CryptoError::Base64("verifying key"))?;
    let key = <[u8; 32]>::try_from(bytes.as_slice())
        .map_err(|_| CryptoError::Base64("verifying key length"))?;
    if STANDARD.encode(key) != value {
        return Err(CryptoError::Base64("non-canonical base64 verifying key"));
    }
    validate_ed25519_verifying_key_bytes(&key)?;
    Ok(key)
}

/// Convenience result alias for every fallible function in this crate.
pub type Result<T> = std::result::Result<T, CryptoError>;

/// Copies a digest or signature into a fixed array.
///
/// Used only for outputs whose length the algorithm fixes. Extra bytes in `src`
/// are ignored and missing bytes leave zeros, so callers pass exact-length slices.
pub(crate) fn fixed<const N: usize>(src: &[u8]) -> [u8; N] {
    let mut out = [0u8; N];
    for (dst, byte) in out.iter_mut().zip(src) {
        *dst = *byte;
    }
    out
}

/// Computes SHA-256 over one byte slice.
#[must_use]
pub fn sha256(data: &[u8]) -> [u8; 32] {
    fixed(aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, data).as_ref())
}

/// Computes lowercase hex-encoded SHA-256 over one byte slice.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    hex::encode(sha256(data))
}

/// Computes lowercase hex-encoded SHA-256 by streaming from a [`std::io::Read`] source.
///
/// # Errors
/// Returns [`CryptoError::Io`] if reading from `reader` fails.
pub fn sha256_reader<R: std::io::Read>(reader: &mut R) -> Result<String> {
    let mut ctx = aws_lc_rs::digest::Context::new(&aws_lc_rs::digest::SHA256);
    let mut buf = [0u8; 8 * 1024];
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|err| CryptoError::Io(err.to_string()))?;
        if n == 0 {
            break;
        }
        let Some(slice) = buf.get(..n) else {
            return Err(CryptoError::Io("short read buffer slice".to_string()));
        };
        ctx.update(slice);
    }
    Ok(hex::encode(fixed::<32>(ctx.finish().as_ref())))
}

/// Fills `dest` with cryptographically secure random bytes from the OS CSPRNG.
///
/// # Errors
/// Returns [`CryptoError::Random`] when the system random source fails.
pub fn fill_random(dest: &mut [u8]) -> Result<()> {
    aws_lc_rs::rand::fill(dest).map_err(|_| CryptoError::Random)
}

/// Compares two byte slices in constant time via `aws-lc-rs`.
#[must_use]
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    aws_lc_rs::constant_time::verify_slices_are_equal(a, b).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::engine::general_purpose::STANDARD;
    use base64::Engine as _;

    #[test]
    fn strict_ed25519_key_parser_rejects_weak_non_canonical_and_malformed_keys() -> Result<()> {
        let kp = receipt::Ed25519Keypair::generate()?;
        let parsed = parse_strict_ed25519_verifying_key_base64(&kp.verifying_key_base64())?;
        assert_eq!(parsed, kp.verifying_key_bytes());

        // Reject all 8 small-order torsion points.
        for weak in ED25519_SMALL_ORDER_POINTS {
            let encoded = STANDARD.encode(weak);
            assert_eq!(
                parse_strict_ed25519_verifying_key_base64(&encoded).err(),
                Some(CryptoError::KeyRejected)
            );
        }

        // Reject non-canonical y >= 2^255 - 19.
        let mut non_canonical_y = [0xffu8; 32];
        non_canonical_y[0] = 0xed;
        non_canonical_y[31] = 0x7f;
        assert_eq!(
            parse_strict_ed25519_verifying_key_base64(&STANDARD.encode(non_canonical_y)).err(),
            Some(CryptoError::KeyRejected)
        );

        // Reject non-canonical base64 (missing '=' padding or whitespace).
        let valid_b64 = kp.verifying_key_base64();
        let unpadded = valid_b64.trim_end_matches('=');
        assert!(parse_strict_ed25519_verifying_key_base64(unpadded).is_err());
        assert!(parse_strict_ed25519_verifying_key_base64(&format!(" {valid_b64}")).is_err());

        // Reject wrong length.
        assert!(parse_strict_ed25519_verifying_key_base64(&STANDARD.encode([5u8; 31])).is_err());
        Ok(())
    }
}
