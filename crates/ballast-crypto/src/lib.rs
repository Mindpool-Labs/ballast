// SPDX-License-Identifier: Apache-2.0

//! FIPS 140-3 TLS 1.3, streaming weight verification, HKDF key derivation,
//! Ed25519 receipts, and RFC 9180 HPKE primitives for Ballast.

pub mod error;
pub mod evidence;
pub mod hpke;
pub mod keys;
pub mod ledger;
pub mod receipt;
#[cfg(unix)]
pub mod sealed_weights;
pub mod tls;
pub mod weights;

pub use error::CryptoError;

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
pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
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
