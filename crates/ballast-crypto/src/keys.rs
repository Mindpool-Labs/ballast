// SPDX-License-Identifier: Apache-2.0

//! Boot master secret, HKDF-SHA256 subkey derivation, and keyed HMAC-SHA-256 helpers.
//!
//! One 32-byte boot secret derives three independent subkeys. Each label
//! separates one use. The HMAC helpers then bind tenant identifiers or block bytes.

use std::fmt;

use aws_lc_rs::hmac;
use aws_lc_rs::rand;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::{CryptoError, Result};

const SECRET_LEN: usize = 32;
const HASH_LEN: usize = 32;
/// RFC 5869 limit: at most 255 blocks of `HashLen` bytes.
const MAX_EXPAND_LEN: usize = 255 * HASH_LEN;

const LABEL_CACHE_SALT: &[u8] = b"ballast:key:cache-salt:v1";
const LABEL_TENANT_HMAC: &[u8] = b"ballast:key:tenant-hmac:v1";
const LABEL_OIPS_PREFIX: &[u8] = b"ballast:key:oips-prefix:v1";

/// Per-boot 32-byte master secret, zeroized on drop with redacted `Debug` output.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct BootSecret([u8; SECRET_LEN]);

impl BootSecret {
    /// Draws a fresh boot secret from the operating system random source.
    ///
    /// # Errors
    /// Returns [`CryptoError::Random`] when the system random source fails.
    pub fn generate() -> Result<Self> {
        let mut bytes = [0u8; SECRET_LEN];
        rand::fill(&mut bytes).map_err(|_| CryptoError::Random)?;
        Ok(Self(bytes))
    }

    /// Copies a 32-byte boot secret from a slice.
    ///
    /// # Errors
    /// Returns [`CryptoError::InvalidBootSecretLength`] when the slice is not 32 bytes.
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        let array = <[u8; SECRET_LEN]>::try_from(bytes)
            .map_err(|_| CryptoError::InvalidBootSecretLength)?;
        Ok(Self(array))
    }
}

impl fmt::Debug for BootSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BootSecret([REDACTED])")
    }
}

/// Derived 32-byte subkey, zeroized on drop.
#[derive(Zeroize, ZeroizeOnDrop)]
struct SubKey([u8; HASH_LEN]);

/// Derives one subkey from the boot secret for one label.
fn derive_subkey(secret: &BootSecret, label: &[u8]) -> Result<SubKey> {
    let prk = hkdf_extract(&[], &secret.0);
    let mut out = [0u8; HASH_LEN];
    hkdf_expand(prk.as_slice(), &[label], &mut out)?;
    Ok(SubKey(out))
}

/// Returns the lowercase hex cache salt for a tenant, sent to a backend that isolates KV cache by salt.
///
/// # Errors
/// Returns [`CryptoError::KdfLength`] when an internal derivation fails.
pub fn derive_cache_salt(secret: &BootSecret, tenant_id: &str) -> Result<String> {
    let key = derive_subkey(secret, LABEL_CACHE_SALT)?;
    Ok(hex::encode(hmac_sha256(&key.0, tenant_id.as_bytes())))
}

/// Returns the lowercase hex keyed tenant identifier used in receipts as `tenant_id_hmac`.
///
/// # Errors
/// Returns [`CryptoError::KdfLength`] when an internal derivation fails.
pub fn derive_tenant_hmac(secret: &BootSecret, tenant_id: &str) -> Result<String> {
    let key = derive_subkey(secret, LABEL_TENANT_HMAC)?;
    Ok(hex::encode(hmac_sha256(&key.0, tenant_id.as_bytes())))
}

/// Returns one lowercase hex keyed digest per prefix block.
///
/// Digests are keyed, so a holder of the output cannot test guessed prompts without the secret.
///
/// # Errors
/// Returns [`CryptoError::KdfLength`] when an internal derivation fails.
pub fn derive_prefix_block_digests(secret: &BootSecret, blocks: &[&[u8]]) -> Result<Vec<String>> {
    let key = derive_subkey(secret, LABEL_OIPS_PREFIX)?;
    Ok(blocks
        .iter()
        .map(|block| hex::encode(hmac_sha256(&key.0, block)))
        .collect())
}

/// HKDF-Extract with HMAC-SHA-256 (RFC 5869 section 2.2). An empty salt means 32 zero bytes.
pub(crate) fn hkdf_extract(salt: &[u8], ikm: &[u8]) -> Zeroizing<[u8; HASH_LEN]> {
    const ZERO_SALT: [u8; HASH_LEN] = [0u8; HASH_LEN];
    let salt = if salt.is_empty() {
        &ZERO_SALT[..]
    } else {
        salt
    };
    let key = hmac::Key::new(hmac::HMAC_SHA256, salt);
    Zeroizing::new(crate::fixed(hmac::sign(&key, ikm).as_ref()))
}

/// HKDF-Expand with HMAC-SHA-256 (RFC 5869 section 2.3). Fills `out` from the concatenated `info` parts.
pub(crate) fn hkdf_expand(prk: &[u8], info: &[&[u8]], out: &mut [u8]) -> Result<()> {
    if out.len() > MAX_EXPAND_LEN {
        return Err(CryptoError::KdfLength);
    }
    let key = hmac::Key::new(hmac::HMAC_SHA256, prk);
    let total = out.len();
    let mut filled = 0usize;
    let mut previous: Zeroizing<Vec<u8>> = Zeroizing::new(Vec::new());
    let mut counter: u8 = 1;
    for chunk in out.chunks_mut(HASH_LEN) {
        let mut ctx = hmac::Context::with_key(&key);
        ctx.update(&previous);
        for part in info {
            ctx.update(part);
        }
        ctx.update(&[counter]);
        let block = ctx.sign();
        for (dst, src) in chunk.iter_mut().zip(block.as_ref()) {
            *dst = *src;
        }
        previous = Zeroizing::new(block.as_ref().to_vec());
        filled = filled.saturating_add(chunk.len());
        // Advance only when another block follows. Block 255 is the last valid one.
        if filled < total {
            counter = counter.checked_add(1).ok_or(CryptoError::KdfLength)?;
        }
    }
    Ok(())
}

/// HMAC-SHA-256 over `message`, returned as a fixed 32-byte tag.
pub(crate) fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; HASH_LEN] {
    let key = hmac::Key::new(hmac::HMAC_SHA256, key);
    crate::fixed(hmac::sign(&key, message).as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    fn reference_secret() -> std::result::Result<BootSecret, CryptoError> {
        let bytes: Vec<u8> = (0u8..32).collect();
        BootSecret::from_slice(&bytes)
    }

    /// Golden values from an independent Python `hmac`/`hashlib` HKDF reference with secret `0x00..0x1f`.
    #[test]
    fn golden_derivations_match_reference() -> std::result::Result<(), Box<dyn Error>> {
        let secret = reference_secret()?;
        assert_eq!(
            derive_cache_salt(&secret, "tenant-alpha")?,
            "62cd9096ff1fe79c3ec99d07afff7f2085ad8602b108382f7e5efa31f4496c66"
        );
        assert_eq!(
            derive_tenant_hmac(&secret, "tenant-alpha")?,
            "53f4f2db0e80f5414330fc8fcba4ce46ad0f64d5c8be92713ec278e4c3996173"
        );
        assert_eq!(
            derive_prefix_block_digests(&secret, &[b"block-0".as_slice()])?,
            vec!["07edf986df147ab8c2e8a59c1ab7728385b6d7214613cd0cb36aa796f01d2e62".to_owned()]
        );
        Ok(())
    }

    #[test]
    fn subkeys_are_separated_by_label() -> std::result::Result<(), Box<dyn Error>> {
        let secret = reference_secret()?;
        let cache = derive_cache_salt(&secret, "tenant-alpha")?;
        let tenant = derive_tenant_hmac(&secret, "tenant-alpha")?;
        let prefix = derive_prefix_block_digests(&secret, &[b"tenant-alpha".as_slice()])?;
        assert_ne!(cache, tenant);
        assert_ne!(Some(&tenant), prefix.first());
        assert_ne!(Some(&cache), prefix.first());
        Ok(())
    }

    #[test]
    fn different_tenants_and_secrets_yield_different_values(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let secret = reference_secret()?;
        let other = BootSecret::from_slice(&[7u8; 32])?;
        assert_ne!(
            derive_tenant_hmac(&secret, "tenant-a")?,
            derive_tenant_hmac(&secret, "tenant-b")?
        );
        assert_ne!(
            derive_tenant_hmac(&secret, "tenant-a")?,
            derive_tenant_hmac(&other, "tenant-a")?
        );
        Ok(())
    }

    #[test]
    fn boot_secret_rejects_wrong_length_and_redacts_debug(
    ) -> std::result::Result<(), Box<dyn Error>> {
        assert_eq!(
            BootSecret::from_slice(&[0u8; 31]).err(),
            Some(CryptoError::InvalidBootSecretLength)
        );
        let secret = BootSecret::generate()?;
        assert_eq!(format!("{secret:?}"), "BootSecret([REDACTED])");
        Ok(())
    }

    #[test]
    fn hkdf_expand_accepts_outputs_up_to_the_maximum() -> std::result::Result<(), Box<dyn Error>> {
        let prk = [0u8; HASH_LEN];
        for len in [8129usize, MAX_EXPAND_LEN] {
            let mut out = vec![0u8; len];
            hkdf_expand(&prk, &[b"x"], &mut out)?;
        }
        let mut max = vec![0u8; MAX_EXPAND_LEN];
        hkdf_expand(&prk, &[b"x"], &mut max)?;
        assert_eq!(
            hex::encode(crate::sha256(&max)),
            "e61d139ed2892946116ec45adc90952c2523905622fea2c4a65dd9e25754e966"
        );
        Ok(())
    }

    #[test]
    fn hkdf_expand_rejects_oversized_output() {
        let prk = [0u8; HASH_LEN];
        let mut out = vec![0u8; MAX_EXPAND_LEN.saturating_add(1)];
        assert_eq!(
            hkdf_expand(&prk, &[b"x"], &mut out),
            Err(CryptoError::KdfLength)
        );
    }
}
