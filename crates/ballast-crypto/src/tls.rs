// SPDX-License-Identifier: Apache-2.0

//! TLS 1.3-only server configuration on `aws-lc-rs`, with FIPS status read from rustls.

use std::fmt;
use std::sync::Arc;

use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::ServerConfig;

use crate::{sha256, CryptoError, Result};

/// Proof that `ServerConfig::fips()` returned `true` for a config built in this crate.
///
/// Only [`build_tls_server_config`] creates this token. External crates cannot
/// construct it because the field is private.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedFips(());

impl VerifiedFips {
    /// Creates the token after rustls confirmed FIPS mode.
    pub(crate) const fn new() -> Self {
        Self(())
    }
}

/// Built TLS server configuration with its honest FIPS status and leaf SPKI digest.
///
/// Fields are private. Read them through the getters, so callers cannot pair a
/// config with a FIPS token or SPKI digest that the build did not produce.
#[derive(Clone)]
pub struct TlsServerConfig {
    config: Arc<ServerConfig>,
    fips: Option<VerifiedFips>,
    tls_spki_sha256: String,
}

impl TlsServerConfig {
    /// Returns the shared rustls configuration that allows only TLS 1.3.
    #[must_use]
    pub fn config(&self) -> &Arc<ServerConfig> {
        &self.config
    }

    /// Returns the FIPS token, or `None` when rustls reports FIPS mode inactive.
    #[must_use]
    pub fn fips(&self) -> Option<&VerifiedFips> {
        self.fips.as_ref()
    }

    /// Returns `true` only when rustls reports FIPS mode on [`Self::config`].
    #[must_use]
    pub fn fips_active(&self) -> bool {
        self.fips.is_some()
    }

    /// Returns the lowercase hex SHA-256 of the leaf certificate `SubjectPublicKeyInfo` DER.
    #[must_use]
    pub fn spki_sha256(&self) -> &str {
        &self.tls_spki_sha256
    }
}

impl fmt::Debug for TlsServerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TlsServerConfig")
            .field("fips", &self.fips)
            .field("tls_spki_sha256", &self.tls_spki_sha256)
            .finish_non_exhaustive()
    }
}

/// Builds a TLS 1.3-only server configuration from PEM certificate chain and key.
///
/// When `require_fips` is `true`, the call fails unless `ServerConfig::fips()`
/// reports FIPS mode on the built config.
///
/// # Errors
/// Returns [`CryptoError`] when PEM parsing fails, rustls rejects the material,
/// or `require_fips` is set and rustls reports FIPS mode inactive.
pub fn build_tls_server_config(
    cert_pem: &[u8],
    key_pem: &[u8],
    require_fips: bool,
) -> Result<TlsServerConfig> {
    let certs = parse_certificates(cert_pem)?;
    let leaf = certs
        .first()
        .ok_or(CryptoError::InvalidPem("no certificate found"))?;
    let tls_spki_sha256 = compute_spki_sha256_from_der(leaf.as_ref())?;
    let key = parse_private_key(key_pem)?;

    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let config = ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|err| CryptoError::TlsConfig(err.to_string()))?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|err| CryptoError::TlsConfig(err.to_string()))?;

    let fips = config.fips().then(VerifiedFips::new);
    if require_fips && fips.is_none() {
        return Err(CryptoError::FipsNotActive);
    }
    Ok(TlsServerConfig {
        config: Arc::new(config),
        fips,
        tls_spki_sha256,
    })
}

/// Computes the SHA-256 digest of a certificate's `SubjectPublicKeyInfo` DER.
///
/// The digest covers the complete SPKI structure exactly as encoded in the certificate.
///
/// # Errors
/// Returns [`CryptoError::Certificate`] when the input is not one DER certificate.
pub fn compute_spki_sha256_from_der(cert_der: &[u8]) -> Result<String> {
    let (rest, cert) = x509_parser::parse_x509_certificate(cert_der)
        .map_err(|err| CryptoError::Certificate(err.to_string()))?;
    if !rest.is_empty() {
        return Err(CryptoError::Certificate(
            "trailing bytes after certificate".to_owned(),
        ));
    }
    Ok(hex::encode(sha256(cert.tbs_certificate.subject_pki.raw)))
}

fn parse_certificates(cert_pem: &[u8]) -> Result<Vec<CertificateDer<'static>>> {
    let mut reader = cert_pem;
    let certs = rustls_pemfile::certs(&mut reader)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| CryptoError::InvalidPem("malformed certificate block"))?;
    if certs.is_empty() {
        return Err(CryptoError::InvalidPem("no certificate found"));
    }
    Ok(certs)
}

fn parse_private_key(key_pem: &[u8]) -> Result<PrivateKeyDer<'static>> {
    let mut reader = key_pem;
    rustls_pemfile::private_key(&mut reader)
        .map_err(|_| CryptoError::InvalidPem("malformed private key block"))?
        .ok_or(CryptoError::InvalidPem("no private key found"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustls::client::ClientConnection;
    use rustls::pki_types::ServerName;
    use rustls::{ClientConfig, RootCertStore, ServerConnection};
    use std::error::Error;

    const CA_PEM: &[u8] = include_bytes!("../tests/fixtures/test-ca-cert.pem");
    const LEAF_PEM: &[u8] = include_bytes!("../tests/fixtures/test-leaf-cert.pem");
    const LEAF_KEY_PEM: &[u8] = include_bytes!("../tests/fixtures/test-leaf-key.pem");

    /// `openssl x509 -pubkey | openssl pkey -pubin -outform DER | openssl dgst -sha256`
    const LEAF_SPKI_SHA256: &str =
        "8b3d82147e3072feb733bcf14273f6534b70d1a52e6ea17d8e27f7b7df52f52d";

    #[test]
    fn spki_digest_matches_openssl_reference() -> std::result::Result<(), Box<dyn Error>> {
        let certs = parse_certificates(LEAF_PEM)?;
        let leaf = certs.first().ok_or("missing leaf")?;
        assert_eq!(
            compute_spki_sha256_from_der(leaf.as_ref())?,
            LEAF_SPKI_SHA256
        );
        Ok(())
    }

    #[test]
    fn spki_digest_rejects_trailing_bytes_and_garbage() -> std::result::Result<(), Box<dyn Error>> {
        let certs = parse_certificates(LEAF_PEM)?;
        let leaf = certs.first().ok_or("missing leaf")?;
        let mut with_trailer = leaf.as_ref().to_vec();
        with_trailer.push(0);
        assert!(compute_spki_sha256_from_der(&with_trailer).is_err());
        assert!(compute_spki_sha256_from_der(b"not a certificate").is_err());
        Ok(())
    }

    #[test]
    #[cfg_attr(feature = "fips", allow(clippy::unnecessary_wraps))]
    fn non_fips_config_reports_no_fips_token_when_not_required(
    ) -> std::result::Result<(), Box<dyn Error>> {
        #[cfg(not(feature = "fips"))]
        {
            let built = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
            assert!(built.fips().is_none());
            assert_eq!(built.spki_sha256(), LEAF_SPKI_SHA256);
        }
        Ok(())
    }

    #[test]
    fn getters_expose_the_built_material() -> std::result::Result<(), Box<dyn Error>> {
        let built = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        assert_eq!(built.spki_sha256(), LEAF_SPKI_SHA256);
        assert_eq!(built.fips_active(), built.fips().is_some());
        assert_eq!(built.fips_active(), built.config().fips());
        Ok(())
    }

    #[cfg(not(feature = "fips"))]
    #[test]
    fn fips_required_fails_closed_without_fips_feature() {
        let result = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, true);
        assert_eq!(result.err(), Some(CryptoError::FipsNotActive));
    }

    #[cfg(feature = "fips")]
    #[test]
    fn fips_mode_active_when_enabled() -> std::result::Result<(), Box<dyn Error>> {
        let built = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, true)?;
        assert!(built.fips().is_some());
        assert!(built.config().fips());
        Ok(())
    }

    #[test]
    fn tls13_client_completes_handshake() -> std::result::Result<(), Box<dyn Error>> {
        let server_cfg = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let client_cfg = client_config(&[&rustls::version::TLS13])?;
        let mut client = ClientConnection::new(client_cfg, ServerName::try_from("localhost")?)?;
        let mut server = ServerConnection::new(Arc::clone(server_cfg.config()))?;
        pump_handshake(&mut client, &mut server)?;
        assert_eq!(
            client.protocol_version(),
            Some(rustls::ProtocolVersion::TLSv1_3)
        );
        Ok(())
    }

    #[test]
    fn tls12_only_client_is_rejected() -> std::result::Result<(), Box<dyn Error>> {
        let server_cfg = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let client_cfg = client_config(&[&rustls::version::TLS12])?;
        let mut client = ClientConnection::new(client_cfg, ServerName::try_from("localhost")?)?;
        let mut server = ServerConnection::new(Arc::clone(server_cfg.config()))?;
        assert!(pump_handshake(&mut client, &mut server).is_err());
        Ok(())
    }

    fn client_config(
        versions: &[&'static rustls::SupportedProtocolVersion],
    ) -> std::result::Result<Arc<ClientConfig>, Box<dyn Error>> {
        let mut roots = RootCertStore::empty();
        for ca in parse_certificates(CA_PEM)? {
            roots.add(ca)?;
        }
        let cfg = ClientConfig::builder_with_provider(Arc::new(
            rustls::crypto::aws_lc_rs::default_provider(),
        ))
        .with_protocol_versions(versions)?
        .with_root_certificates(roots)
        .with_no_client_auth();
        Ok(Arc::new(cfg))
    }

    /// Moves handshake bytes between two in-memory endpoints until both finish or one fails.
    fn pump_handshake(
        client: &mut ClientConnection,
        server: &mut ServerConnection,
    ) -> std::result::Result<(), Box<dyn Error>> {
        for _ in 0..32 {
            while client.wants_write() {
                let mut wire = Vec::new();
                client.write_tls(&mut wire)?;
                server.read_tls(&mut wire.as_slice())?;
                server.process_new_packets()?;
            }
            while server.wants_write() {
                let mut wire = Vec::new();
                server.write_tls(&mut wire)?;
                client.read_tls(&mut wire.as_slice())?;
                client.process_new_packets()?;
            }
            if !client.is_handshaking() && !server.is_handshaking() {
                return Ok(());
            }
        }
        Err("handshake did not finish".into())
    }
}
