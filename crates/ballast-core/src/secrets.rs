// SPDX-License-Identifier: Apache-2.0

//! Zeroized secret wrappers with redacted `Debug` formatting.

use std::fmt;
use zeroize::{Zeroize, ZeroizeOnDrop};

/// Sensitive byte buffer zeroized automatically on drop with redacted `Debug` output.
#[derive(Clone, PartialEq, Eq, Zeroize, ZeroizeOnDrop)]
pub struct SecretBytes(Vec<u8>);

impl SecretBytes {
    /// Wraps a byte vector in a zeroizing container.
    #[must_use]
    pub const fn new(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    /// Borrows the underlying sensitive bytes.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }

    /// Returns the byte length without exposing contents.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl fmt::Debug for SecretBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecretBytes([REDACTED])")
    }
}

/// Sensitive UTF-8 string zeroized automatically on drop with redacted `Debug` output.
#[derive(Clone, PartialEq, Eq, Zeroize, ZeroizeOnDrop)]
pub struct SecretString(String);

impl SecretString {
    /// Wraps a string in a zeroizing container.
    #[must_use]
    pub const fn new(value: String) -> Self {
        Self(value)
    }

    /// Borrows the underlying sensitive string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns the byte length without exposing contents.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl fmt::Debug for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecretString([REDACTED])")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_redacts_secret_bytes_and_strings() {
        let bytes = SecretBytes::new(b"top-secret-key-material".to_vec());
        let text = SecretString::new("bearer-secret-token".to_string());

        let bytes_dbg = format!("{bytes:?}");
        let text_dbg = format!("{text:?}");

        assert_eq!(bytes_dbg, "SecretBytes([REDACTED])");
        assert_eq!(text_dbg, "SecretString([REDACTED])");
        assert!(!bytes_dbg.contains("top-secret"));
        assert!(!text_dbg.contains("bearer-secret"));
        assert_eq!(bytes.len(), 23);
        assert_eq!(text.len(), 19);
    }
}
