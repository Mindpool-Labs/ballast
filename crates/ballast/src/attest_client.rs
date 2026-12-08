// SPDX-License-Identifier: Apache-2.0

//! Fail-closed TLS 1.3 attestation client for `GET /.well-known/attestation`.

use ballast_core::schema::{parse_json_no_duplicate_keys, AttestationBundleV1, SchemaError};
use ballast_core::{is_valid_nonce_hex, is_valid_sha256_hex};
use ballast_crypto::receipt::{parse_verifying_key_base64, verify_attestation};
use ballast_crypto::tls::compute_spki_sha256_from_der;
use ballast_crypto::CryptoError;
use http_body_util::{BodyExt, Empty, Limited};
use hyper::body::Bytes;
use hyper::client::conn::http1;
use hyper::{header, Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use rustls::pki_types::ServerName;
use rustls::{ClientConfig, RootCertStore};
use std::io::Read as _;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;

/// Maximum CLI input file size read into memory (1 MiB).
pub(crate) const MAX_CLI_FILE_BYTES: u64 = 1024 * 1024;
/// Maximum attestation response payload accepted by the client (1 MiB).
const MAX_ATTESTATION_RESPONSE_BYTES: usize = 1024 * 1024;
/// Network I/O timeout for the attestation request.
const ATTEST_IO_TIMEOUT: Duration = Duration::from_secs(10);
/// Default attestation endpoint path.
const DEFAULT_ATTEST_PATH: &str = "/.well-known/attestation";

/// Errors returned by [`fetch_and_verify_attestation`].
#[derive(Debug, Error)]
pub enum AttestClientError {
    #[error("attestation URL must use https:// scheme")]
    NonHttpsUrl,
    #[error("invalid attestation URL: {0}")]
    InvalidUrl(&'static str),
    #[error("invalid nonce: expected 32-128 lowercase hex characters (even length)")]
    InvalidNonce,
    #[error("invalid --pin-spki: expected 64 lowercase hex characters")]
    InvalidPinSpki,
    #[error("--ca-cert <PEM_PATH> is required to verify the server TLS certificate")]
    MissingCaCert,
    #[error("failed to read CA certificate file: {0}")]
    CaCertIo(String),
    #[error("invalid CA certificate PEM: {0}")]
    InvalidCaCert(&'static str),
    #[error("random number generation failed")]
    RandomFailed,
    #[error("TLS client configuration failed: {0}")]
    TlsConfig(String),
    #[error("connection failed: {0}")]
    Connect(String),
    #[error("TLS handshake failed: {0}")]
    TlsHandshake(String),
    #[error("server presented no leaf certificate")]
    MissingPeerCertificate,
    #[error("pinned SPKI digest does not match live peer certificate")]
    PinSpkiMismatch,
    #[error("HTTP request failed: {0}")]
    Http(String),
    #[error("attestation endpoint returned HTTP {0}")]
    HttpStatus(StatusCode),
    #[error("attestation response exceeded size limit")]
    ResponseTooLarge,
    #[error("attestation response failed schema validation: {0}")]
    Schema(#[from] SchemaError),
    #[error("attestation bundle nonce does not match client challenge")]
    NonceMismatch,
    #[error("attestation bundle tls_spki_sha256 does not match live peer certificate")]
    LiveSpkiMismatch,
    #[error("cryptographic verification failed: {0}")]
    Crypto(#[from] CryptoError),
    #[error("attestation request timed out")]
    Timeout,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedHttpsUrl {
    host: String,
    port: u16,
    path: String,
    host_header: String,
}

fn parse_https_url(raw: &str) -> Result<ParsedHttpsUrl, AttestClientError> {
    let rest = raw
        .strip_prefix("https://")
        .ok_or(AttestClientError::NonHttpsUrl)?;
    if rest.is_empty() {
        return Err(AttestClientError::InvalidUrl("missing host"));
    }
    if rest.contains('#') {
        return Err(AttestClientError::InvalidUrl(
            "URL fragments are not allowed",
        ));
    }
    if rest.contains('?') {
        return Err(AttestClientError::InvalidUrl(
            "URL query string is not allowed; pass --nonce instead",
        ));
    }

    let (authority, raw_path) = match rest.split_once('/') {
        Some((auth, tail)) => (auth, format!("/{tail}")),
        None => (rest, DEFAULT_ATTEST_PATH.to_owned()),
    };

    if authority.is_empty() {
        return Err(AttestClientError::InvalidUrl("missing host"));
    }
    if authority.contains('@') {
        return Err(AttestClientError::InvalidUrl(
            "userinfo is not allowed in URL",
        ));
    }

    let (host, port) = parse_authority(authority)?;
    let path = if raw_path == "/" {
        DEFAULT_ATTEST_PATH.to_owned()
    } else {
        raw_path
    };

    let host_formatted = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.clone()
    };
    let host_header = if port == 443 {
        host_formatted
    } else {
        format!("{host_formatted}:{port}")
    };

    Ok(ParsedHttpsUrl {
        host,
        port,
        path,
        host_header,
    })
}

fn parse_authority(authority: &str) -> Result<(String, u16), AttestClientError> {
    if let Some(after_open) = authority.strip_prefix('[') {
        let (ipv6_host, suffix) = after_open
            .split_once(']')
            .ok_or(AttestClientError::InvalidUrl("unclosed IPv6 literal"))?;
        if ipv6_host.is_empty() {
            return Err(AttestClientError::InvalidUrl("empty IPv6 host"));
        }
        let port = if suffix.is_empty() {
            443
        } else if let Some(port_str) = suffix.strip_prefix(':') {
            parse_port(port_str)?
        } else {
            return Err(AttestClientError::InvalidUrl(
                "invalid characters after IPv6 literal",
            ));
        };
        return Ok((ipv6_host.to_owned(), port));
    }

    match authority.split_once(':') {
        Some((host, port_str)) => {
            if host.is_empty() {
                return Err(AttestClientError::InvalidUrl("empty host"));
            }
            if port_str.contains(':') {
                return Err(AttestClientError::InvalidUrl(
                    "IPv6 literal must be bracketed",
                ));
            }
            Ok((host.to_owned(), parse_port(port_str)?))
        }
        None => Ok((authority.to_owned(), 443)),
    }
}

fn parse_port(port_str: &str) -> Result<u16, AttestClientError> {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(AttestClientError::InvalidUrl("invalid port"));
    }
    let port = port_str
        .parse::<u16>()
        .map_err(|_| AttestClientError::InvalidUrl("port out of range"))?;
    if port == 0 {
        return Err(AttestClientError::InvalidUrl("port must be non-zero"));
    }
    Ok(port)
}

fn generate_nonce_hex() -> Result<String, AttestClientError> {
    let mut bytes = [0u8; 32];
    rustls::crypto::aws_lc_rs::default_provider()
        .secure_random
        .fill(&mut bytes)
        .map_err(|_| AttestClientError::RandomFailed)?;
    Ok(hex::encode(bytes))
}

/// Reads up to `max_bytes` from `path` using `std::io::Read::take`, failing closed if larger.
pub(crate) fn read_file_capped(path: &Path, max_bytes: u64) -> std::io::Result<Vec<u8>> {
    let file = std::fs::File::open(path)?;
    let limit = max_bytes.saturating_add(1);
    let mut buf = Vec::new();
    file.take(limit).read_to_end(&mut buf)?;
    if u64::try_from(buf.len()).is_ok_and(|len| len > max_bytes) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "file exceeded 1 MiB size limit",
        ));
    }
    Ok(buf)
}

fn load_root_store(ca_cert_path: &Path) -> Result<RootCertStore, AttestClientError> {
    let pem_bytes = read_file_capped(ca_cert_path, MAX_CLI_FILE_BYTES)
        .map_err(|err| AttestClientError::CaCertIo(err.to_string()))?;
    let mut reader = pem_bytes.as_slice();
    let certs = rustls_pemfile::certs(&mut reader)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| AttestClientError::InvalidCaCert("malformed PEM certificate block"))?;
    if certs.is_empty() {
        return Err(AttestClientError::InvalidCaCert(
            "no CA certificate found in PEM file",
        ));
    }
    let mut store = RootCertStore::empty();
    for cert in certs {
        store
            .add(cert)
            .map_err(|_| AttestClientError::InvalidCaCert("rejected CA certificate"))?;
    }
    Ok(store)
}

fn build_tls13_client_config(roots: RootCertStore) -> Result<Arc<ClientConfig>, AttestClientError> {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let config = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|err| AttestClientError::TlsConfig(err.to_string()))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(config))
}

/// Connects over TLS 1.3-only `HTTPS`, fetches `/.well-known/attestation`, and verifies
/// the live peer SPKI digest, optional `--pin-spki`, client nonce, and `Ed25519` signature.
///
/// # Errors
/// Returns [`AttestClientError`] on non-HTTPS URLs, invalid inputs, TLS/SPKI mismatch,
/// HTTP errors, malformed JSON/duplicate keys, or invalid `Ed25519` signature.
pub async fn fetch_and_verify_attestation(
    url: &str,
    nonce: Option<&str>,
    ca_cert: Option<&Path>,
    pin_spki: Option<&str>,
) -> Result<AttestationBundleV1, AttestClientError> {
    let parsed = parse_https_url(url)?;

    let expected_nonce = match nonce {
        Some(supplied) => {
            if !is_valid_nonce_hex(supplied) {
                return Err(AttestClientError::InvalidNonce);
            }
            supplied.to_owned()
        }
        None => generate_nonce_hex()?,
    };

    if let Some(pin) = pin_spki {
        if !is_valid_sha256_hex(pin) {
            return Err(AttestClientError::InvalidPinSpki);
        }
    }

    let ca_path = ca_cert.ok_or(AttestClientError::MissingCaCert)?;
    let roots = load_root_store(ca_path)?;
    let client_config = build_tls13_client_config(roots)?;

    let server_name = ServerName::try_from(parsed.host.clone())
        .map_err(|_| AttestClientError::InvalidUrl("invalid TLS server name"))?;

    tokio::time::timeout(ATTEST_IO_TIMEOUT, async {
        let tcp = TcpStream::connect((parsed.host.as_str(), parsed.port))
            .await
            .map_err(|err| AttestClientError::Connect(err.to_string()))?;

        let connector = TlsConnector::from(client_config);
        let tls_stream = connector
            .connect(server_name, tcp)
            .await
            .map_err(|err| AttestClientError::TlsHandshake(err.to_string()))?;

        let live_peer_spki_sha256 = {
            let (_, session) = tls_stream.get_ref();
            let peer_certs = session
                .peer_certificates()
                .ok_or(AttestClientError::MissingPeerCertificate)?;
            let leaf = peer_certs
                .first()
                .ok_or(AttestClientError::MissingPeerCertificate)?;
            compute_spki_sha256_from_der(leaf.as_ref())?
        };

        if let Some(pin) = pin_spki {
            if live_peer_spki_sha256 != pin {
                return Err(AttestClientError::PinSpkiMismatch);
            }
        }

        let io = TokioIo::new(tls_stream);
        let (mut sender, conn) = http1::handshake(io)
            .await
            .map_err(|err| AttestClientError::Http(err.to_string()))?;
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });

        let request_uri = format!("{}?nonce={expected_nonce}", parsed.path);
        let req = Request::builder()
            .method(Method::GET)
            .uri(&request_uri)
            .header(header::HOST, &parsed.host_header)
            .header(header::ACCEPT, "application/json")
            .header(header::CONNECTION, "close")
            .body(Empty::<Bytes>::new())
            .map_err(|err| AttestClientError::Http(err.to_string()))?;

        let response = sender
            .send_request(req)
            .await
            .map_err(|err| AttestClientError::Http(err.to_string()))?;

        let status = response.status();
        if status != StatusCode::OK {
            conn_task.abort();
            return Err(AttestClientError::HttpStatus(status));
        }

        let body_bytes = Limited::new(response.into_body(), MAX_ATTESTATION_RESPONSE_BYTES)
            .collect()
            .await
            .map_err(|_| AttestClientError::ResponseTooLarge)?
            .to_bytes();
        conn_task.abort();

        let bundle: AttestationBundleV1 = parse_json_no_duplicate_keys(&body_bytes)?;
        verify_bundle_checks(&bundle, &expected_nonce, &live_peer_spki_sha256, pin_spki)?;
        Ok(bundle)
    })
    .await
    .map_err(|_| AttestClientError::Timeout)?
}

fn verify_bundle_checks(
    bundle: &AttestationBundleV1,
    expected_nonce: &str,
    live_peer_spki_sha256: &str,
    pin_spki: Option<&str>,
) -> Result<(), AttestClientError> {
    if bundle.nonce != expected_nonce {
        return Err(AttestClientError::NonceMismatch);
    }
    if bundle.tls_spki_sha256 != live_peer_spki_sha256 {
        return Err(AttestClientError::LiveSpkiMismatch);
    }
    if let Some(pin) = pin_spki {
        if live_peer_spki_sha256 != pin {
            return Err(AttestClientError::PinSpkiMismatch);
        }
    }

    let pubkey_bytes = parse_verifying_key_base64(&bundle.receipt_verifying_key_base64)?;
    verify_attestation(&pubkey_bytes, bundle)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ballast_attest::{
        AttestationConfig, AttestationService, SovereignLocalProvider, DEFAULT_MAX_CONCURRENCY,
        DEFAULT_REQUEST_TIMEOUT,
    };
    use ballast_core::AssuranceTier;
    use ballast_crypto::receipt::Ed25519Keypair;
    use ballast_crypto::tls::build_tls_server_config;
    use ballast_crypto::weights::verify_weights_path;
    use http_body_util::Full;
    use hyper::service::service_fn;
    use hyper::Response;
    use std::error::Error;
    use std::net::SocketAddr;
    use std::time::{SystemTime, UNIX_EPOCH};
    use tokio::net::TcpListener;
    use tokio_rustls::TlsAcceptor;

    const CA_PEM: &[u8] = include_bytes!("../../ballast-crypto/tests/fixtures/test-ca-cert.pem");
    const LEAF_PEM: &[u8] =
        include_bytes!("../../ballast-crypto/tests/fixtures/test-leaf-cert.pem");
    const LEAF_KEY_PEM: &[u8] =
        include_bytes!("../../ballast-crypto/tests/fixtures/test-leaf-key.pem");

    #[test]
    fn https_url_parser_rejects_non_https_and_invalid_urls() {
        assert!(matches!(
            parse_https_url("http://localhost:8443"),
            Err(AttestClientError::NonHttpsUrl)
        ));
        assert!(matches!(
            parse_https_url("localhost:8443"),
            Err(AttestClientError::NonHttpsUrl)
        ));
        assert!(matches!(
            parse_https_url("https://user@localhost:8443"),
            Err(AttestClientError::InvalidUrl(_))
        ));
        assert!(matches!(
            parse_https_url("https://localhost:8443?nonce=aa"),
            Err(AttestClientError::InvalidUrl(_))
        ));
        assert!(matches!(
            parse_https_url("https://localhost:8443/#frag"),
            Err(AttestClientError::InvalidUrl(_))
        ));
        assert!(matches!(
            parse_https_url("https://localhost:0"),
            Err(AttestClientError::InvalidUrl(_))
        ));
    }

    #[test]
    fn https_url_parser_parses_ipv4_ipv6_and_default_path() -> Result<(), Box<dyn Error>> {
        let p1 = parse_https_url("https://localhost:8443")?;
        assert_eq!(p1.host, "localhost");
        assert_eq!(p1.port, 8443);
        assert_eq!(p1.path, "/.well-known/attestation");
        assert_eq!(p1.host_header, "localhost:8443");

        let p2 = parse_https_url("https://[::1]/custom")?;
        assert_eq!(p2.host, "::1");
        assert_eq!(p2.port, 443);
        assert_eq!(p2.path, "/custom");
        assert_eq!(p2.host_header, "[::1]");
        Ok(())
    }

    async fn spawn_test_attest_server(
        tamper_signature: bool,
    ) -> Result<
        (
            SocketAddr,
            String,
            tempfile::TempDir,
            tokio::task::JoinHandle<()>,
        ),
        Box<dyn Error>,
    > {
        let tls = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let spki = tls.spki_sha256().to_owned();
        let weights_dir = tempfile::tempdir()?;
        std::fs::write(weights_dir.path().join("model.bin"), b"test-weights")?;
        let weights = verify_weights_path(weights_dir.path(), None)?;
        let signer = Arc::new(Ed25519Keypair::generate()?);
        let cfg = AttestationConfig::from_verified(
            AssuranceTier::SovereignLocal,
            "meta-llama-3-8b".to_owned(),
            &tls,
            &weights,
            DEFAULT_MAX_CONCURRENCY,
            DEFAULT_REQUEST_TIMEOUT,
        )?;
        let service = Arc::new(AttestationService::new(
            cfg,
            Arc::new(SovereignLocalProvider),
            signer,
        )?);

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let acceptor = TlsAcceptor::from(Arc::clone(tls.config()));

        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let acceptor = acceptor.clone();
                let service = Arc::clone(&service);
                tokio::spawn(async move {
                    let Ok(tls_stream) = acceptor.accept(stream).await else {
                        return;
                    };
                    let io = TokioIo::new(tls_stream);
                    let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                        let service = Arc::clone(&service);
                        async move {
                            let nonce = req
                                .uri()
                                .query()
                                .and_then(|q| q.strip_prefix("nonce="))
                                .unwrap_or("");
                            let now = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .map_or(1_765_200_000, |d| d.as_secs());
                            match service.build_bundle(nonce, now) {
                                Ok(mut bundle) => {
                                    if tamper_signature {
                                        bundle.signature_base64 = base64::Engine::encode(
                                            &base64::engine::general_purpose::STANDARD,
                                            [0x42u8; 64],
                                        );
                                    }
                                    let json = serde_json::to_vec(&bundle).unwrap_or_default();
                                    Response::builder()
                                        .status(StatusCode::OK)
                                        .header(header::CONTENT_TYPE, "application/json")
                                        .body(Full::new(Bytes::from(json)))
                                }
                                Err(_) => Response::builder()
                                    .status(StatusCode::BAD_REQUEST)
                                    .body(Full::new(Bytes::from_static(b"{}"))),
                            }
                        }
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(io, svc)
                        .await;
                });
            }
        });

        Ok((addr, spki, weights_dir, handle))
    }

    #[tokio::test]
    async fn attest_client_verifies_valid_tls13_server_and_rejects_mismatches(
    ) -> Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        std::fs::write(&ca_path, CA_PEM)?;

        let (addr, spki, _wdir, server_handle) = spawn_test_attest_server(false).await?;
        let url = format!("https://localhost:{}/.well-known/attestation", addr.port());

        // Valid request with generated nonce and pinned SPKI passes.
        let bundle = fetch_and_verify_attestation(&url, None, Some(&ca_path), Some(&spki)).await?;
        assert_eq!(bundle.tls_spki_sha256, spki);
        assert_eq!(bundle.assurance_tier, AssuranceTier::SovereignLocal);

        // Wrong --pin-spki fails closed.
        let wrong_pin = "0".repeat(64);
        let pin_err =
            fetch_and_verify_attestation(&url, None, Some(&ca_path), Some(&wrong_pin)).await;
        assert!(matches!(pin_err, Err(AttestClientError::PinSpkiMismatch)));

        // Non-HTTPS fails closed.
        let http_url = format!("http://localhost:{}/.well-known/attestation", addr.port());
        let http_err = fetch_and_verify_attestation(&http_url, None, Some(&ca_path), None).await;
        assert!(matches!(http_err, Err(AttestClientError::NonHttpsUrl)));

        server_handle.abort();

        // Tampered Ed25519 signature MUST fail even when TLS, SPKI, and nonce all match!
        let (tamper_addr, tamper_spki, _wdir2, tamper_handle) =
            spawn_test_attest_server(true).await?;
        let tamper_url = format!(
            "https://localhost:{}/.well-known/attestation",
            tamper_addr.port()
        );
        let tamper_err =
            fetch_and_verify_attestation(&tamper_url, None, Some(&ca_path), Some(&tamper_spki))
                .await;
        assert!(matches!(
            tamper_err,
            Err(AttestClientError::Crypto(CryptoError::SignatureInvalid))
        ));
        tamper_handle.abort();

        Ok(())
    }

    #[test]
    fn load_root_store_rejects_oversized_ca_cert_file() -> Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let oversized = tmp.path().join("oversized-ca.pem");
        let bytes = vec![b'A'; 1_048_577];
        std::fs::write(&oversized, bytes)?;
        let err = load_root_store(&oversized);
        assert!(matches!(err, Err(AttestClientError::CaCertIo(_))));
        Ok(())
    }
}
