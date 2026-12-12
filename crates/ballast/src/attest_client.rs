// SPDX-License-Identifier: Apache-2.0

//! Fail-closed TLS 1.3 attestation client for `GET /.well-known/attestation`.

use ballast_attest::verify::parse_hardware_tee;
use ballast_attest::{
    check_bundle_freshness, verify_quote_report_data, AttestError, OfflinePkiConfig,
    OfflinePkiQuoteVerifier, PcsInputs, PemInputs, TeePolicy,
};
use ballast_core::schema::{
    build_report_data_v2_transcript, parse_json_no_duplicate_keys, AttestationBundleV1,
    SchemaError, WeightVerificationMode,
};
use ballast_core::{is_valid_nonce_hex, is_valid_sha256_hex, AssuranceTier};
use ballast_crypto::receipt::{parse_verifying_key_base64, sha512_chunks, verify_attestation};
use ballast_crypto::tls::compute_spki_sha256_from_der;
use ballast_crypto::CryptoError;
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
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
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use thiserror::Error;
use tokio::net::TcpStream;
use tokio_rustls::client::TlsStream;
use tokio_rustls::TlsConnector;
use zeroize::Zeroizing;

/// Maximum CLI input file size read into memory (1 MiB).
pub(crate) const MAX_CLI_FILE_BYTES: u64 = 1024 * 1024;
/// Maximum attestation response payload accepted by the client (2 MiB, up to 16-GPU bundles).
const MAX_ATTESTATION_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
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
    #[error("failed to read PKI or policy file: {0}")]
    PkiInputIo(String),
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
    #[error("HTTP redirects are disallowed (HTTP {0})")]
    RedirectDisallowed(StatusCode),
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
    #[error("attestation bundle missing required hpke_public_key_base64")]
    MissingHpkeKey,
    #[error("attestation bundle hpke_public_key_base64 must decode to 32 bytes")]
    InvalidHpkeKey,
    #[error("attestation bundle missing required tee_quote_base64")]
    MissingTeeQuote,
    #[error("attestation bundle tee_quote_base64 is malformed or empty")]
    InvalidTeeQuote,
    #[error("attestation bundle missing required gpu_attestation")]
    MissingGpuAttestation,
    #[error("attestation bundle uses bootstrap-only weight_verification kms-bootstrap-pinned")]
    BootstrapBundleRejected,
    #[error("assurance tier {actual:?} is below required minimum {required:?}")]
    TierBelowMinimum {
        actual: AssuranceTier,
        required: AssuranceTier,
    },
    #[error("system clock error: {0}")]
    ClockError(&'static str),
    #[error("hardware TEE quote verification failed: {0}")]
    TeeQuoteVerification(#[from] AttestError),
    #[error("cryptographic verification failed: {0}")]
    Crypto(#[from] CryptoError),
    #[error("attestation request timed out")]
    Timeout,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedHttpsUrl {
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) path: String,
    pub(crate) host_header: String,
}

pub(crate) fn parse_https_url(raw: &str) -> Result<ParsedHttpsUrl, AttestClientError> {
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

/// Reads up to `max_bytes` from `reader` using `std::io::Read::take` into a zeroizing buffer,
/// failing closed if larger.
pub(crate) fn read_reader_capped<R: std::io::Read>(
    reader: R,
    max_bytes: u64,
) -> std::io::Result<Zeroizing<Vec<u8>>> {
    let limit = max_bytes.saturating_add(1);
    let mut buf = Zeroizing::new(Vec::new());
    reader.take(limit).read_to_end(&mut buf)?;
    if u64::try_from(buf.len()).is_ok_and(|len| len > max_bytes) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "input exceeded 1 MiB size limit",
        ));
    }
    Ok(buf)
}

/// Reads up to `max_bytes` from `path` into a zeroizing buffer, failing closed if larger.
pub(crate) fn read_file_capped_zeroizing(
    path: &Path,
    max_bytes: u64,
) -> std::io::Result<Zeroizing<Vec<u8>>> {
    let file = std::fs::File::open(path)?;
    read_reader_capped(file, max_bytes)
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

pub(crate) fn load_root_store(ca_cert_path: &Path) -> Result<RootCertStore, AttestClientError> {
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

fn build_tls13_client_config(
    roots: RootCertStore,
    policy: ballast_crypto::tls::PqTlsPolicy,
) -> Result<Arc<ClientConfig>, AttestClientError> {
    let provider = Arc::new(ballast_crypto::tls::client_crypto_provider_for_policy(
        policy,
    ));
    let mut config = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|err| AttestClientError::TlsConfig(err.to_string()))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    config.resumption = rustls::client::Resumption::disabled();
    config.enable_early_data = false;
    Ok(Arc::new(config))
}

/// Verified TLS 1.3 connection pinned to an optional leaf SPKI SHA-256 digest.
#[derive(Debug)]
pub(crate) struct PinnedTlsConnection {
    pub(crate) parsed: ParsedHttpsUrl,
    pub(crate) stream: TlsStream<TcpStream>,
    pub(crate) peer_spki_sha256: String,
}

/// Connects over TLS 1.3-only HTTPS (no session resumption, no 0-RTT early data), validates the
/// certificate chain and hostname against `roots`, and checks the leaf SPKI SHA-256 digest in
/// constant time before returning.
#[cfg(test)]
pub(crate) async fn connect_pinned(
    url: &str,
    roots: RootCertStore,
    spki_pin_sha256: Option<&str>,
    io_timeout: Duration,
) -> Result<PinnedTlsConnection, AttestClientError> {
    connect_with_policy(
        url,
        roots,
        spki_pin_sha256,
        io_timeout,
        ballast_crypto::tls::PqTlsPolicy::PreferPq,
    )
    .await
}
pub(crate) async fn connect_with_policy(
    url: &str,
    roots: RootCertStore,
    spki_pin_sha256: Option<&str>,
    io_timeout: Duration,
    policy: ballast_crypto::tls::PqTlsPolicy,
) -> Result<PinnedTlsConnection, AttestClientError> {
    let parsed = parse_https_url(url)?;
    if let Some(pin) = spki_pin_sha256 {
        if !is_valid_sha256_hex(pin) {
            return Err(AttestClientError::InvalidPinSpki);
        }
    }

    let client_config = build_tls13_client_config(roots, policy)?;
    let server_name = ServerName::try_from(parsed.host.clone())
        .map_err(|_| AttestClientError::InvalidUrl("invalid TLS server name"))?;

    tokio::time::timeout(io_timeout, async {
        let tcp = TcpStream::connect((parsed.host.as_str(), parsed.port))
            .await
            .map_err(|err| AttestClientError::Connect(err.to_string()))?;

        let connector = TlsConnector::from(client_config);
        let tls_stream = connector
            .connect(server_name, tcp)
            .await
            .map_err(|err| AttestClientError::TlsHandshake(err.to_string()))?;

        let peer_spki_sha256 = {
            let (_, session) = tls_stream.get_ref();
            if session.protocol_version() != Some(rustls::ProtocolVersion::TLSv1_3) {
                return Err(AttestClientError::TlsHandshake(
                    "negotiated protocol is not TLS 1.3".to_owned(),
                ));
            }
            let peer_certs = session
                .peer_certificates()
                .ok_or(AttestClientError::MissingPeerCertificate)?;
            let leaf = peer_certs
                .first()
                .ok_or(AttestClientError::MissingPeerCertificate)?;
            compute_spki_sha256_from_der(leaf.as_ref())?
        };

        if let Some(pin) = spki_pin_sha256 {
            if !ballast_crypto::constant_time_eq(peer_spki_sha256.as_bytes(), pin.as_bytes()) {
                return Err(AttestClientError::PinSpkiMismatch);
            }
        }

        Ok(PinnedTlsConnection {
            parsed,
            stream: tls_stream,
            peer_spki_sha256,
        })
    })
    .await
    .map_err(|_| AttestClientError::Timeout)?
}

/// CLI file paths used to construct an [`OfflinePkiConfig`].
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PkiCliInputs<'a> {
    pub amd_ark_pem: Option<&'a Path>,
    pub cpu_cert_chain_pem: Option<&'a Path>,
    pub intel_root_pem: Option<&'a Path>,
    pub gpu_root_pem: Option<&'a Path>,
    pub crl_pem: Option<&'a Path>,
    pub intel_tcb_info_json: Option<&'a Path>,
    pub intel_qe_identity_json: Option<&'a Path>,
    pub intel_tcb_signing_chain_pem: Option<&'a Path>,
    pub policy_file: Option<&'a Path>,
    pub accept_unevaluated_revocation: bool,
    pub accept_unevaluated_tcb: bool,
}

fn read_optional_pem(path: Option<&Path>) -> Result<Option<Vec<u8>>, AttestClientError> {
    match path {
        Some(p) => read_file_capped(p, MAX_CLI_FILE_BYTES)
            .map(Some)
            .map_err(|err| AttestClientError::PkiInputIo(err.to_string())),
        None => Ok(None),
    }
}

/// Loads an [`OfflinePkiConfig`] from bounded CLI files, or returns `Ok(None)` if no PKI flags
/// were supplied.
pub(crate) fn load_offline_pki_config(
    inputs: &PkiCliInputs<'_>,
) -> Result<Option<OfflinePkiConfig>, AttestClientError> {
    if inputs.crl_pem.is_some() && inputs.accept_unevaluated_revocation {
        return Err(AttestError::InvalidConfig(
            "--accept-unevaluated-revocation conflicts with --crl-pem".to_string(),
        )
        .into());
    }
    let pcs_count = [
        inputs.intel_tcb_info_json.is_some(),
        inputs.intel_qe_identity_json.is_some(),
        inputs.intel_tcb_signing_chain_pem.is_some(),
    ]
    .iter()
    .filter(|set| **set)
    .count();
    if pcs_count > 0 && inputs.accept_unevaluated_tcb {
        return Err(AttestError::InvalidConfig(
            "--accept-unevaluated-tcb conflicts with the Intel PCS collateral files".to_string(),
        )
        .into());
    }
    if pcs_count == 1 || pcs_count == 2 {
        return Err(AttestError::InvalidConfig(
            "Intel PCS collateral is partial: provide all three of --intel-tcb-info-json, --intel-qe-identity-json, and --intel-tcb-signing-chain-pem".to_string(),
        )
        .into());
    }
    let any_pki = inputs.amd_ark_pem.is_some()
        || inputs.cpu_cert_chain_pem.is_some()
        || inputs.intel_root_pem.is_some()
        || inputs.gpu_root_pem.is_some()
        || inputs.crl_pem.is_some()
        || pcs_count > 0
        || inputs.policy_file.is_some()
        || inputs.accept_unevaluated_revocation
        || inputs.accept_unevaluated_tcb;
    if !any_pki {
        return Ok(None);
    }
    let policy_path = inputs.policy_file.ok_or_else(|| {
        AttestError::InvalidConfig(
            "--policy-file is required when PKI verification is enabled".to_string(),
        )
    })?;
    let policy_bytes = read_file_capped(policy_path, MAX_CLI_FILE_BYTES)
        .map_err(|err| AttestClientError::PkiInputIo(err.to_string()))?;
    let policy: TeePolicy = parse_json_no_duplicate_keys(&policy_bytes)?;
    let amd_ark = read_optional_pem(inputs.amd_ark_pem)?;
    let cpu_chain = read_optional_pem(inputs.cpu_cert_chain_pem)?;
    let intel_root = read_optional_pem(inputs.intel_root_pem)?;
    let gpu_root = read_optional_pem(inputs.gpu_root_pem)?;
    let crl = read_optional_pem(inputs.crl_pem)?;
    let tcb_info = read_optional_pem(inputs.intel_tcb_info_json)?;
    let qe_identity = read_optional_pem(inputs.intel_qe_identity_json)?;
    let tcb_signing_chain = read_optional_pem(inputs.intel_tcb_signing_chain_pem)?;

    let pki = OfflinePkiConfig::from_pem_with_pcs(
        PemInputs {
            amd_ark_pem: amd_ark.as_deref(),
            amd_cpu_chain_pem: cpu_chain.as_deref(),
            intel_root_pem: intel_root.as_deref(),
            gpu_root_pem: gpu_root.as_deref(),
            crl_pem: crl.as_deref(),
            accept_unevaluated_revocation: inputs.accept_unevaluated_revocation,
        },
        PcsInputs {
            tcb_info_json: tcb_info.as_deref(),
            qe_identity_json: qe_identity.as_deref(),
            tcb_signing_chain_pem: tcb_signing_chain.as_deref(),
            accept_unevaluated_tcb: inputs.accept_unevaluated_tcb,
        },
        policy,
    )?;
    Ok(Some(pki))
}

/// Verification policy options for [`fetch_and_verify_attestation_with_options`].
#[derive(Debug, Clone, Default)]
pub struct AttestVerifyOptions {
    pub policy: ballast_crypto::receipt::VerificationPolicy,
    /// Require the bundle to carry a valid 32-byte X25519 HPKE public key.
    pub require_hpke: bool,
    /// Require offline vendor PKI + `TeePolicy` verification even on `confidential-cpu`.
    pub require_pki: bool,
    /// Minimum accepted [`AssuranceTier`].
    pub min_tier: Option<AssuranceTier>,
    /// Offline vendor PKI anchors, revocation lists, and [`TeePolicy`].
    pub pki_config: Option<OfflinePkiConfig>,
}

pub(crate) fn wall_clock_unix() -> Result<u64, AttestClientError> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .map_err(|_| AttestClientError::ClockError("system clock is before the Unix epoch"))
}

/// Connects over TLS 1.3-only `HTTPS`, fetches `/.well-known/attestation`, and verifies
/// the live peer SPKI digest, optional `--pin-spki`, client nonce, and `Ed25519` signature.
///
/// # Errors
/// Returns [`AttestClientError`] on non-HTTPS URLs, invalid inputs, TLS/SPKI mismatch,
/// HTTP errors, malformed JSON/duplicate keys, or invalid `Ed25519` signature.
#[cfg(test)]
pub async fn fetch_and_verify_attestation(
    url: &str,
    nonce: Option<&str>,
    ca_cert: Option<&Path>,
    pin_spki: Option<&str>,
    require_hpke: bool,
) -> Result<AttestationBundleV1, AttestClientError> {
    let options = AttestVerifyOptions {
        require_hpke,
        ..AttestVerifyOptions::default()
    };
    fetch_and_verify_attestation_with_options(url, nonce, ca_cert, pin_spki, &options).await
}

/// Connects over TLS 1.3-only `HTTPS`, fetches `/.well-known/attestation`, and verifies
/// the bundle according to [`AttestVerifyOptions`], including `--min-tier` and offline vendor PKI.
///
/// # Errors
/// Returns [`AttestClientError`] on any transport, schema, signature, tier, freshness, or PKI check failure.
pub async fn fetch_and_verify_attestation_with_options(
    url: &str,
    nonce: Option<&str>,
    ca_cert: Option<&Path>,
    pin_spki: Option<&str>,
    options: &AttestVerifyOptions,
) -> Result<AttestationBundleV1, AttestClientError> {
    fetch_and_verify_attestation_with_timeout(
        url,
        nonce,
        ca_cert,
        pin_spki,
        options,
        ATTEST_IO_TIMEOUT,
    )
    .await
}

/// Connects over TLS 1.3-only `HTTPS` with caller-supplied timeout, fetches
/// `/.well-known/attestation`, and verifies the bundle according to [`AttestVerifyOptions`].
pub(crate) async fn fetch_and_verify_attestation_with_timeout(
    url: &str,
    nonce: Option<&str>,
    ca_cert: Option<&Path>,
    pin_spki: Option<&str>,
    options: &AttestVerifyOptions,
    io_timeout: Duration,
) -> Result<AttestationBundleV1, AttestClientError> {
    if (options.require_pki || options.min_tier == Some(AssuranceTier::ConfidentialGpu))
        && options.pki_config.is_none()
    {
        return Err(AttestError::InvalidConfig(
            "offline PKI anchors, --policy-file, and --crl-pem (or --accept-unevaluated-revocation) are required"
                .to_string(),
        )
        .into());
    }

    let expected_nonce = match nonce {
        Some(supplied) => {
            if !is_valid_nonce_hex(supplied) {
                return Err(AttestClientError::InvalidNonce);
            }
            supplied.to_owned()
        }
        None => generate_nonce_hex()?,
    };

    let ca_path = ca_cert.ok_or(AttestClientError::MissingCaCert)?;
    let roots = load_root_store(ca_path)?;
    let conn = connect_with_policy(url, roots, pin_spki, io_timeout, options.policy.tls).await?;

    tokio::time::timeout(io_timeout, async {
        let live_peer_spki_sha256 = conn.peer_spki_sha256;
        let parsed = conn.parsed;

        let io = TokioIo::new(conn.stream);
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
        if status.is_redirection() {
            conn_task.abort();
            return Err(AttestClientError::RedirectDisallowed(status));
        }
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
        let now_unix = wall_clock_unix()?;
        verify_bundle_checks_with_options(
            &bundle,
            &expected_nonce,
            &live_peer_spki_sha256,
            pin_spki,
            options,
            now_unix,
        )?;
        Ok(bundle)
    })
    .await
    .map_err(|_| AttestClientError::Timeout)?
}

#[cfg(test)]
fn verify_bundle_checks(
    bundle: &AttestationBundleV1,
    expected_nonce: &str,
    live_peer_spki_sha256: &str,
    pin_spki: Option<&str>,
    require_hpke: bool,
) -> Result<(), AttestClientError> {
    let options = AttestVerifyOptions {
        require_hpke,
        ..AttestVerifyOptions::default()
    };
    verify_bundle_checks_with_options(
        bundle,
        expected_nonce,
        live_peer_spki_sha256,
        pin_spki,
        &options,
        wall_clock_unix()?,
    )
}

fn verify_bundle_checks_with_options(
    bundle: &AttestationBundleV1,
    expected_nonce: &str,
    live_peer_spki_sha256: &str,
    pin_spki: Option<&str>,
    options: &AttestVerifyOptions,
    now_unix: u64,
) -> Result<(), AttestClientError> {
    if bundle.nonce != expected_nonce {
        return Err(AttestClientError::NonceMismatch);
    }
    if !ballast_crypto::constant_time_eq(
        bundle.tls_spki_sha256.as_bytes(),
        live_peer_spki_sha256.as_bytes(),
    ) {
        return Err(AttestClientError::LiveSpkiMismatch);
    }
    if let Some(pin) = pin_spki {
        if !ballast_crypto::constant_time_eq(live_peer_spki_sha256.as_bytes(), pin.as_bytes()) {
            return Err(AttestClientError::PinSpkiMismatch);
        }
    }

    let verifying_key_bytes = parse_verifying_key_base64(&bundle.receipt_verifying_key_base64)?;
    verify_attestation(&verifying_key_bytes, bundle)?;
    options.policy.check(bundle)?;
    if bundle.weight_verification == WeightVerificationMode::KmsBootstrapPinned {
        return Err(AttestClientError::BootstrapBundleRejected);
    }

    if let Some(min_tier) = options.min_tier {
        if bundle.assurance_tier < min_tier {
            return Err(AttestClientError::TierBelowMinimum {
                actual: bundle.assurance_tier,
                required: min_tier,
            });
        }
    }

    let hpke_pub = decode_bundle_hpke_key(bundle, options.require_hpke)?;
    let pki_active = options.require_pki
        || options.pki_config.is_some()
        || bundle.assurance_tier == AssuranceTier::ConfidentialGpu;

    if pki_active {
        verify_bundle_with_pki(
            bundle,
            expected_nonce,
            &verifying_key_bytes,
            hpke_pub.as_ref(),
            options.pki_config.as_ref(),
            now_unix,
        )?;
    } else if bundle.assurance_tier == AssuranceTier::ConfidentialCpu {
        verify_confidential_tee_quote(
            bundle,
            expected_nonce,
            &verifying_key_bytes,
            hpke_pub.as_ref(),
        )?;
    }
    Ok(())
}

fn decode_tee_quote_bytes(bundle: &AttestationBundleV1) -> Result<Vec<u8>, AttestClientError> {
    let quote_b64 = bundle
        .tee_quote_base64
        .as_deref()
        .ok_or(AttestClientError::MissingTeeQuote)?;
    let quote_bytes = STANDARD
        .decode(quote_b64)
        .map_err(|_| AttestClientError::InvalidTeeQuote)?;
    if quote_bytes.is_empty() {
        return Err(AttestClientError::InvalidTeeQuote);
    }
    Ok(quote_bytes)
}

fn verify_bundle_with_pki(
    bundle: &AttestationBundleV1,
    expected_nonce: &str,
    verifying_key_bytes: &[u8; 32],
    hpke_pub: Option<&[u8; 32]>,
    pki_config: Option<&OfflinePkiConfig>,
    now_unix: u64,
) -> Result<(), AttestClientError> {
    if bundle.assurance_tier == AssuranceTier::SovereignLocal {
        return Err(AttestError::UnsupportedTeeProvider.into());
    }
    let pki_cfg = pki_config
        .ok_or_else(|| {
            AttestError::InvalidConfig(
                "offline PKI anchors, --policy-file, and --crl-pem (or --accept-unevaluated-revocation) are required"
                    .to_string(),
            )
        })?
        .clone();

    let quote_bytes = decode_tee_quote_bytes(bundle)?;
    let decoded_nonce = hex::decode(expected_nonce).map_err(|_| AttestClientError::InvalidNonce)?;
    let v2_transcript = build_report_data_v2_transcript(
        &decoded_nonce,
        &bundle.tls_spki_sha256,
        &bundle.model_manifest_sha256,
        verifying_key_bytes,
        hpke_pub,
    )?;
    let v2_transcript = crate::attest_client::bind_pq(bundle, v2_transcript)?;

    let (family, gpu_arch) = parse_hardware_tee(&bundle.hardware_tee)?;
    match bundle.assurance_tier {
        AssuranceTier::ConfidentialCpu => {
            if gpu_arch.is_some() {
                return Err(AttestError::UnsupportedTeeProvider.into());
            }
            let verifier = OfflinePkiQuoteVerifier::for_confidential_cpu(pki_cfg, family)?;
            check_bundle_freshness(bundle.issued_at_unix, now_unix, verifier.policy())?;
            let expected_report_data = sha512_chunks(&[&v2_transcript]);
            verifier.verify_cpu_quote(
                &bundle.hardware_tee,
                &quote_bytes,
                &expected_report_data,
                now_unix,
            )?;
        }
        AssuranceTier::ConfidentialGpu => {
            if gpu_arch.is_none() {
                return Err(AttestError::UnsupportedTeeProvider.into());
            }
            let gpu_evidence = bundle
                .gpu_attestation
                .as_ref()
                .ok_or(AttestClientError::MissingGpuAttestation)?;
            let verifier = OfflinePkiQuoteVerifier::for_confidential_gpu(pki_cfg, family)?;
            check_bundle_freshness(bundle.issued_at_unix, now_unix, verifier.policy())?;
            if let Some(extra) = bundle.additional_gpu_attestations.as_deref() {
                let mut all_gpus = Vec::with_capacity(1usize.saturating_add(extra.len()));
                all_gpus.push(gpu_evidence.clone());
                all_gpus.extend(extra.iter().cloned());
                verifier.verify_confidential_gpus(
                    &bundle.hardware_tee,
                    &v2_transcript,
                    &quote_bytes,
                    &all_gpus,
                    now_unix,
                )?;
            } else {
                verifier.verify_confidential_gpu(
                    &bundle.hardware_tee,
                    &v2_transcript,
                    &quote_bytes,
                    gpu_evidence,
                    now_unix,
                )?;
            }
        }
        AssuranceTier::SovereignLocal => {
            return Err(AttestError::UnsupportedTeeProvider.into());
        }
    }
    Ok(())
}

pub(crate) fn pq_key(
    bundle: &AttestationBundleV1,
) -> Result<Option<ballast_crypto::hpke_pq::PqRecipientPublicKey>, AttestClientError> {
    bundle
        .pq_hpke_public_key_base64
        .as_ref()
        .map(|s| {
            let bytes = STANDARD
                .decode(s)
                .map_err(|_| AttestClientError::InvalidHpkeKey)?;
            ballast_crypto::hpke_pq::PqRecipientPublicKey::from_bytes(&bytes)
                .map_err(|_| AttestClientError::InvalidHpkeKey)
        })
        .transpose()
}
pub(crate) fn bind_pq(
    bundle: &AttestationBundleV1,
    v2: Vec<u8>,
) -> Result<Vec<u8>, AttestClientError> {
    let prior = if let Some(pk) = pq_key(bundle)? {
        ballast_core::schema::build_report_data_v4_transcript(
            &v2,
            &ballast_crypto::hpke_pq::pq_hpke_key_binding_digest_from_public(&pk),
        )?
    } else {
        v2
    };
    let Some(pk) = &bundle.mldsa87_verifying_key_base64 else {
        return Ok(prior);
    };
    let decode = |s: &str| {
        STANDARD
            .decode(s)
            .map_err(|_| AttestClientError::InvalidHpkeKey)
    };
    Ok(ballast_core::schema::build_report_data_v5_transcript(
        &prior,
        &decode(pk)?,
        &decode(
            bundle
                .mlkem1024_public_key_base64
                .as_deref()
                .unwrap_or_default(),
        )?,
    )?)
}
fn decode_bundle_hpke_key(
    bundle: &AttestationBundleV1,
    require_hpke: bool,
) -> Result<Option<[u8; 32]>, AttestClientError> {
    let pq = crate::attest_client::pq_key(bundle)?;
    if let Some(encoded) = bundle.hpke_public_key_base64.as_deref() {
        let decoded = STANDARD
            .decode(encoded)
            .map_err(|_| AttestClientError::InvalidHpkeKey)?;
        let key: [u8; 32] = decoded
            .try_into()
            .map_err(|_| AttestClientError::InvalidHpkeKey)?;
        // Reject unusable or all-zero X25519 keys fail-closed.
        let _ = ballast_crypto::hpke::setup_base_sender(&key)
            .map_err(|_| AttestClientError::InvalidHpkeKey)?;
        Ok(Some(key))
    } else {
        if pq.is_none()
            && bundle.mlkem1024_public_key_base64.is_none()
            && (bundle.assurance_tier != AssuranceTier::SovereignLocal || require_hpke)
        {
            return Err(AttestClientError::MissingHpkeKey);
        }
        Ok(None)
    }
}

fn verify_confidential_tee_quote(
    bundle: &AttestationBundleV1,
    expected_nonce: &str,
    verifying_key_bytes: &[u8; 32],
    hpke_pub: Option<&[u8; 32]>,
) -> Result<(), AttestClientError> {
    let quote_bytes = decode_tee_quote_bytes(bundle)?;

    let decoded_nonce = hex::decode(expected_nonce).map_err(|_| AttestClientError::InvalidNonce)?;
    let transcript = build_report_data_v2_transcript(
        &decoded_nonce,
        &bundle.tls_spki_sha256,
        &bundle.model_manifest_sha256,
        verifying_key_bytes,
        hpke_pub,
    )?;
    let transcript = crate::attest_client::bind_pq(bundle, transcript)?;
    let expected_report_data = sha512_chunks(&[&transcript]);
    verify_quote_report_data(&bundle.hardware_tee, &quote_bytes, &expected_report_data)?;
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
    use ballast_crypto::receipt::{Ed25519Keypair, VerificationPolicy};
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
        let bundle =
            fetch_and_verify_attestation(&url, None, Some(&ca_path), Some(&spki), false).await?;
        assert_eq!(bundle.tls_spki_sha256, spki);
        assert_eq!(bundle.assurance_tier, AssuranceTier::SovereignLocal);

        // Wrong --pin-spki fails closed.
        let wrong_pin = "0".repeat(64);
        let pin_err =
            fetch_and_verify_attestation(&url, None, Some(&ca_path), Some(&wrong_pin), false).await;
        assert!(matches!(pin_err, Err(AttestClientError::PinSpkiMismatch)));

        // Non-HTTPS fails closed.
        let http_url = format!("http://localhost:{}/.well-known/attestation", addr.port());
        let http_err =
            fetch_and_verify_attestation(&http_url, None, Some(&ca_path), None, false).await;
        assert!(matches!(http_err, Err(AttestClientError::NonHttpsUrl)));

        server_handle.abort();

        // Tampered Ed25519 signature MUST fail even when TLS, SPKI, and nonce all match!
        let (tamper_addr, tamper_spki, _wdir2, tamper_handle) =
            spawn_test_attest_server(true).await?;
        let tamper_url = format!(
            "https://localhost:{}/.well-known/attestation",
            tamper_addr.port()
        );
        let tamper_err = fetch_and_verify_attestation(
            &tamper_url,
            None,
            Some(&ca_path),
            Some(&tamper_spki),
            false,
        )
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

    fn signed_test_bundle(
        signer: &Ed25519Keypair,
        tier: AssuranceTier,
        hardware_tee: &str,
        nonce: &str,
        spki: &str,
        hpke_key: Option<&ballast_crypto::hpke::VerifiedHpkeKey>,
        quote_bytes: Option<&[u8]>,
    ) -> Result<AttestationBundleV1, Box<dyn Error>> {
        use ballast_core::schema::{
            AttestationBundlePayloadV1, WeightVerificationMode, ATTESTATION_SCHEMA_VERSION,
        };
        use ballast_crypto::receipt::sign_attestation;

        let payload = AttestationBundlePayloadV1 {
            schema_version: ATTESTATION_SCHEMA_VERSION.to_owned(),
            assurance_tier: tier,
            hardware_tee: hardware_tee.to_owned(),
            fips_mode: tier != AssuranceTier::SovereignLocal,
            weight_verification: WeightVerificationMode::PinnedLocalDir,
            model_id: "meta-llama-3-8b".to_owned(),
            image_digest: None,
            model_manifest_sha256: "b".repeat(64),
            tls_spki_sha256: spki.to_owned(),
            mldsa87_verifying_key_base64: None,
            mlkem1024_public_key_base64: None,
            pq_hpke_public_key_base64: None,
            hpke_public_key_base64: hpke_key
                .map(ballast_crypto::hpke::VerifiedHpkeKey::public_key_base64),
            receipt_verifying_key_base64: signer.verifying_key_base64(),
            nonce: nonce.to_owned(),
            issued_at_unix: 1_765_200_000,
            tee_quote_base64: quote_bytes.map(|q| STANDARD.encode(q)),
            gpu_attestation: None,
            additional_gpu_attestations: None,
            lora_adapters: Vec::new(),
        };
        let sig = sign_attestation(signer, &payload)?;
        Ok(payload.into_signed(sig))
    }

    #[test]
    fn attestation_policy_rejects_missing_pq_evidence() -> Result<(), Box<dyn Error>> {
        use ballast_crypto::receipt::{sign_attestation, MlDsa87Keypair};
        use ballast_crypto::tls::PqTlsPolicy;
        let signer = Ed25519Keypair::generate()?;
        let nonce = "ab".repeat(16);
        let spki = "a".repeat(64);
        let classical = signed_test_bundle(
            &signer,
            AssuranceTier::SovereignLocal,
            "none",
            &nonce,
            &spki,
            None,
            None,
        )?;
        let mut options = AttestVerifyOptions::default();
        options.policy.require_hybrid = true;
        let verify = |bundle: &AttestationBundleV1, opts: &AttestVerifyOptions| {
            verify_bundle_checks_with_options(
                bundle,
                &nonce,
                &spki,
                None,
                opts,
                classical.issued_at_unix,
            )
        };
        assert!(matches!(
            verify(&classical, &options),
            Err(AttestClientError::Crypto(CryptoError::KeyRejected))
        ));

        let pq = MlDsa87Keypair::generate()?;
        let mut payload = classical.payload();
        payload.mldsa87_verifying_key_base64 = Some(STANDARD.encode(pq.public_key()));
        let signature = sign_attestation(&signer, &payload)?;
        let pq_signature = pq.sign(&payload.signing_bytes()?, true)?;
        let mut hybrid = payload.into_signed(signature);
        hybrid.mldsa87_signature_base64 = Some(pq_signature);
        verify(&hybrid, &options)?;
        options.policy.require_hybrid = false;
        options.policy.tls = PqTlsPolicy::RequirePqL5;
        assert!(matches!(
            verify(&hybrid, &options),
            Err(AttestClientError::Crypto(CryptoError::KeyRejected))
        ));
        hybrid.mldsa87_signature_base64 = None;
        options.policy.tls = PqTlsPolicy::PreferPq;
        assert!(verify(&hybrid, &options).is_err());
        Ok(())
    }

    #[test]
    fn verify_bundle_checks_enforces_require_hpke() -> Result<(), Box<dyn Error>> {
        let signer = Ed25519Keypair::generate()?;
        let hpke_kp = ballast_crypto::hpke::RecipientKeypair::generate()?;
        let nonce = "0123456789abcdef".repeat(2);
        let spki = "a".repeat(64);

        let without_hpke = signed_test_bundle(
            &signer,
            AssuranceTier::SovereignLocal,
            "none",
            &nonce,
            &spki,
            None,
            None,
        )?;
        verify_bundle_checks(&without_hpke, &nonce, &spki, None, false)?;
        assert!(matches!(
            verify_bundle_checks(&without_hpke, &nonce, &spki, None, true),
            Err(AttestClientError::MissingHpkeKey)
        ));

        let mut bad_len_payload = without_hpke.payload();
        bad_len_payload.hpke_public_key_base64 = Some(STANDARD.encode([0x11u8; 31]));
        let bad_sig = ballast_crypto::receipt::sign_attestation(&signer, &bad_len_payload)?;
        let bad_hpke = bad_len_payload.into_signed(bad_sig);
        assert!(matches!(
            verify_bundle_checks(&bad_hpke, &nonce, &spki, None, true),
            Err(AttestClientError::InvalidHpkeKey)
        ));

        let with_hpke = signed_test_bundle(
            &signer,
            AssuranceTier::SovereignLocal,
            "none",
            &nonce,
            &spki,
            Some(hpke_kp.public_key()),
            None,
        )?;
        verify_bundle_checks(&with_hpke, &nonce, &spki, None, true)?;
        Ok(())
    }

    #[test]
    fn xwing_quote_has_no_v2_fallback() -> Result<(), Box<dyn Error>> {
        use ballast_crypto::hpke_pq::{pq_hpke_key_binding_digest, PqRecipientKeypair};
        use ballast_crypto::receipt::sign_attestation;
        let signer = Ed25519Keypair::generate()?;
        let kp = PqRecipientKeypair::generate()?;
        let nonce = "01".repeat(16);
        let spki = "a".repeat(64);
        let v2 = build_report_data_v2_transcript(
            &hex::decode(&nonce)?,
            &spki,
            &"b".repeat(64),
            &signer.verifying_key_bytes(),
            None,
        )?;
        let v4 = ballast_core::schema::build_report_data_v4_transcript(
            &v2,
            &pq_hpke_key_binding_digest(kp.public_key()),
        )?;
        for (transcript, expected) in [(&v4, true), (&v2, false)] {
            let mut quote = vec![0; 1184];
            quote
                .get_mut(0x50..0x90)
                .ok_or("quote")?
                .copy_from_slice(&sha512_chunks(&[transcript]));
            let mut payload = signed_test_bundle(
                &signer,
                AssuranceTier::ConfidentialCpu,
                "sev-snp",
                &nonce,
                &spki,
                None,
                Some(&quote),
            )?
            .payload();
            payload.pq_hpke_public_key_base64 = Some(kp.public_key().public_key_base64());
            let signature = sign_attestation(&signer, &payload)?;
            let bundle = payload.into_signed(signature);
            assert_eq!(
                verify_bundle_checks(&bundle, &nonce, &spki, None, true).is_ok(),
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn verify_bundle_checks_verifies_confidential_cpu_tee_quote_and_hpke(
    ) -> Result<(), Box<dyn Error>> {
        let signer = Ed25519Keypair::generate()?;
        let hpke_kp = ballast_crypto::hpke::RecipientKeypair::generate()?;
        let nonce = "0123456789abcdef".repeat(2);
        let decoded_nonce = hex::decode(&nonce)?;
        let spki = "a".repeat(64);
        let manifest_sha = "b".repeat(64);

        let hpke_pub = hpke_kp.public_key().public_key_bytes();
        let transcript = build_report_data_v2_transcript(
            &decoded_nonce,
            &spki,
            &manifest_sha,
            &signer.verifying_key_bytes(),
            Some(&hpke_pub),
        )?;
        let report_data = sha512_chunks(&[&transcript]);

        for (tee, len, start, end) in [
            ("sev-snp", 1184usize, 0x50usize, 0x90usize),
            ("tdx", 1024usize, 568usize, 632usize),
        ] {
            let mut quote = vec![0xAAu8; len];
            let slot = quote
                .get_mut(start..end)
                .ok_or("invalid quote report_data slice")?;
            slot.copy_from_slice(&report_data);

            let valid = signed_test_bundle(
                &signer,
                AssuranceTier::ConfidentialCpu,
                tee,
                &nonce,
                &spki,
                Some(hpke_kp.public_key()),
                Some(&quote),
            )?;
            verify_bundle_checks(&valid, &nonce, &spki, None, false)?;

            // Tampered report_data inside quote fails closed.
            let mut bad_quote = quote.clone();
            if let Some(first) = bad_quote.get_mut(start) {
                *first ^= 0xFF;
            }
            let tampered_quote_bundle = signed_test_bundle(
                &signer,
                AssuranceTier::ConfidentialCpu,
                tee,
                &nonce,
                &spki,
                Some(hpke_kp.public_key()),
                Some(&bad_quote),
            )?;
            assert!(matches!(
                verify_bundle_checks(&tampered_quote_bundle, &nonce, &spki, None, false),
                Err(AttestClientError::TeeQuoteVerification(
                    AttestError::InvalidQuote(_)
                ))
            ));
        }

        // Missing HPKE key or missing/empty quote on ConfidentialCpu fails closed.
        let missing_hpke = signed_test_bundle(
            &signer,
            AssuranceTier::ConfidentialCpu,
            "sev-snp",
            &nonce,
            &spki,
            None,
            Some(&vec![0u8; 1184]),
        )?;
        assert!(matches!(
            verify_bundle_checks(&missing_hpke, &nonce, &spki, None, false),
            Err(AttestClientError::MissingHpkeKey)
        ));

        let missing_quote = signed_test_bundle(
            &signer,
            AssuranceTier::ConfidentialCpu,
            "sev-snp",
            &nonce,
            &spki,
            Some(hpke_kp.public_key()),
            None,
        )?;
        assert!(matches!(
            verify_bundle_checks(&missing_quote, &nonce, &spki, None, false),
            Err(AttestClientError::MissingTeeQuote)
        ));

        let empty_quote = signed_test_bundle(
            &signer,
            AssuranceTier::ConfidentialCpu,
            "sev-snp",
            &nonce,
            &spki,
            Some(hpke_kp.public_key()),
            Some(&[]),
        )?;
        assert!(matches!(
            verify_bundle_checks(&empty_quote, &nonce, &spki, None, false),
            Err(AttestClientError::InvalidTeeQuote)
        ));

        Ok(())
    }

    fn sha256_bytes(data: &[u8]) -> Result<[u8; 32], Box<dyn Error>> {
        let out = rustls::crypto::aws_lc_rs::cipher_suite::TLS13_AES_128_GCM_SHA256
            .tls13()
            .ok_or("missing TLS1.3 suite")?
            .common
            .hash_provider
            .hash(data);
        Ok(<[u8; 32]>::try_from(out.as_ref())?)
    }

    fn fixtures_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../ballast-attest/tests/fixtures")
    }

    fn read_fixture(name: &str) -> Result<Vec<u8>, Box<dyn Error>> {
        Ok(std::fs::read(fixtures_dir().join(name))?)
    }

    fn parse_first_pem_cert_der(pem: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
        let mut reader = pem;
        let cert = rustls_pemfile::certs(&mut reader)
            .next()
            .ok_or("missing certificate in PEM")??;
        Ok(cert.as_ref().to_vec())
    }

    fn der_ecdsa_to_fixed(der: &[u8], coord_len: usize) -> Result<Vec<u8>, Box<dyn Error>> {
        if der.first().copied() != Some(0x30) {
            return Err("expected ASN.1 SEQUENCE".into());
        }
        let mut idx = 1usize;
        let first_len = *der.get(idx).ok_or("truncated ASN.1 length")?;
        idx = idx.saturating_add(1);
        if first_len & 0x80 != 0 {
            let count = usize::from(first_len & 0x7f);
            idx = idx.saturating_add(count);
        }
        let mut out = vec![0u8; coord_len.saturating_mul(2)];
        for part in 0..2usize {
            if der.get(idx).copied() != Some(0x02) {
                return Err("expected ASN.1 INTEGER".into());
            }
            idx = idx.saturating_add(1);
            let len = usize::from(*der.get(idx).ok_or("truncated INTEGER length")?);
            idx = idx.saturating_add(1);
            let end = idx.saturating_add(len);
            let raw = der.get(idx..end).ok_or("truncated INTEGER bytes")?;
            idx = end;
            let mut trimmed = raw;
            while trimmed.first().copied() == Some(0x00) && trimmed.len() > coord_len {
                trimmed = trimmed.get(1..).unwrap_or_default();
            }
            if trimmed.len() > coord_len {
                return Err("ECDSA coordinate exceeds field size".into());
            }
            let dst_base = part.saturating_mul(coord_len);
            let pad = coord_len.saturating_sub(trimmed.len());
            let dst = out
                .get_mut(dst_base.saturating_add(pad)..dst_base.saturating_add(coord_len))
                .ok_or("coordinate output bounds")?;
            dst.copy_from_slice(trimmed);
        }
        Ok(out)
    }

    fn sign_ecdsa_fixed(
        pkcs8_der: Vec<u8>,
        scheme: rustls::SignatureScheme,
        coord_len: usize,
        msg: &[u8],
    ) -> Result<Vec<u8>, Box<dyn Error>> {
        use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};
        let key = rustls::crypto::aws_lc_rs::sign::any_ecdsa_type(&PrivateKeyDer::Pkcs8(
            PrivatePkcs8KeyDer::from(pkcs8_der),
        ))?;
        let signer = key
            .choose_scheme(&[scheme])
            .ok_or("signing scheme unsupported for key")?;
        let der = signer.sign(msg)?;
        der_ecdsa_to_fixed(&der, coord_len)
    }

    fn p256_public_xy_from_pkcs8(pkcs8_der: Vec<u8>) -> Result<[u8; 64], Box<dyn Error>> {
        use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};
        let key = rustls::crypto::aws_lc_rs::sign::any_ecdsa_type(&PrivateKeyDer::Pkcs8(
            PrivatePkcs8KeyDer::from(pkcs8_der),
        ))?;
        let spki = key.public_key().ok_or("missing SPKI on signing key")?;
        let bytes = spki.as_ref();
        let start = bytes
            .len()
            .checked_sub(65)
            .ok_or("SPKI too short for P-256 point")?;
        if bytes.get(start).copied() != Some(0x04) {
            return Err("expected uncompressed SEC1 P-256 point".into());
        }
        let xy = bytes
            .get(start.saturating_add(1)..)
            .ok_or("missing P-256 coordinates")?;
        Ok(<[u8; 64]>::try_from(xy)?)
    }

    fn put_slice(buf: &mut [u8], start: usize, data: &[u8]) -> Result<(), Box<dyn Error>> {
        let end = start.checked_add(data.len()).ok_or("slice end overflow")?;
        let dst = buf.get_mut(start..end).ok_or("slice out of bounds")?;
        dst.copy_from_slice(data);
        Ok(())
    }

    fn build_signed_snp_quote(report_data: &[u8; 64]) -> Result<Vec<u8>, Box<dyn Error>> {
        let mut measurement = [0u8; 48];
        for (i, slot) in measurement.iter_mut().enumerate() {
            let val = i.saturating_mul(0x11).saturating_add(7) % 256;
            *slot = u8::try_from(val)?;
        }
        let mut chip_id = [0u8; 64];
        for (i, slot) in chip_id.iter_mut().enumerate() {
            let val = i.saturating_add(0x40) % 256;
            *slot = u8::try_from(val)?;
        }
        let tcb: [u8; 8] = [4, 1, 0, 0, 0, 0, 8, 0x49];
        let mut buf = vec![0u8; 1184];
        put_slice(&mut buf, 0x00, &3u32.to_le_bytes())?;
        put_slice(&mut buf, 0x08, &0x0003_0000u64.to_le_bytes())?;
        put_slice(&mut buf, 0x34, &1u32.to_le_bytes())?;
        put_slice(&mut buf, 0x48, &0u32.to_le_bytes())?;
        put_slice(&mut buf, 0x50, report_data)?;
        put_slice(&mut buf, 0x90, &measurement)?;
        put_slice(&mut buf, 0x180, &tcb)?;
        put_slice(&mut buf, 0x188, &[0x19, 0x11, 0x01])?;
        put_slice(&mut buf, 0x1A0, &chip_id)?;
        let signed = buf.get(..0x2A0).ok_or("snp signed slice")?.to_vec();
        let sig = sign_ecdsa_fixed(
            read_fixture("amd-vcek-key.der")?,
            rustls::SignatureScheme::ECDSA_NISTP384_SHA384,
            48,
            &signed,
        )?;
        let r_le: Vec<u8> = sig
            .get(..48)
            .ok_or("snp r slice")?
            .iter()
            .rev()
            .copied()
            .collect();
        let s_le: Vec<u8> = sig
            .get(48..96)
            .ok_or("snp s slice")?
            .iter()
            .rev()
            .copied()
            .collect();
        put_slice(&mut buf, 0x2A0, &r_le)?;
        put_slice(&mut buf, 0x2E8, &s_le)?;
        Ok(buf)
    }

    fn build_signed_tdx_quote(report_data: &[u8; 64]) -> Result<Vec<u8>, Box<dyn Error>> {
        let pck_der = read_fixture("intel-pck-key.der")?;
        let att_xy = p256_public_xy_from_pkcs8(pck_der.clone())?;
        let mut head = vec![0u8; 632];
        put_slice(&mut head, 0, &4u16.to_le_bytes())?;
        put_slice(&mut head, 2, &2u16.to_le_bytes())?;
        put_slice(&mut head, 4, &0x81u32.to_le_bytes())?;
        put_slice(
            &mut head,
            12,
            &[
                0x93, 0x9a, 0x72, 0x33, 0xf7, 0x9c, 0x4c, 0xa9, 0x94, 0x0a, 0x0d, 0xb3, 0x95, 0x7f,
                0x06, 0x07,
            ],
        )?;
        put_slice(&mut head, 64, &[0x22u8; 48])?;
        put_slice(&mut head, 184, &[0x21u8; 48])?;
        put_slice(&mut head, 568, report_data)?;
        let att_sig = sign_ecdsa_fixed(
            pck_der.clone(),
            rustls::SignatureScheme::ECDSA_NISTP256_SHA256,
            32,
            &head,
        )?;

        let auth = [0x60u8, 0x61, 0x62, 0x63];
        let mut binding = att_xy.to_vec();
        binding.extend_from_slice(&auth);
        let binding_sha = sha256_bytes(&binding)?;

        let mut qe = vec![0u8; 384];
        put_slice(&mut qe, 48, &[0x04])?;
        put_slice(&mut qe, 128, &[0x33u8; 32])?;
        put_slice(&mut qe, 256, &2u16.to_le_bytes())?;
        put_slice(&mut qe, 258, &3u16.to_le_bytes())?;
        put_slice(&mut qe, 320, &binding_sha)?;
        let qe_sig = sign_ecdsa_fixed(
            pck_der,
            rustls::SignatureScheme::ECDSA_NISTP256_SHA256,
            32,
            &qe,
        )?;

        let pck_chain_pem = [
            read_fixture("intel-pck-cert.pem")?,
            read_fixture("intel-platform-cert.pem")?,
            read_fixture("intel-root-cert.pem")?,
        ]
        .concat();

        let mut qe_cert = qe;
        qe_cert.extend_from_slice(&qe_sig);
        qe_cert.extend_from_slice(&u16::try_from(auth.len())?.to_le_bytes());
        qe_cert.extend_from_slice(&auth);
        qe_cert.extend_from_slice(&5u16.to_le_bytes());
        qe_cert.extend_from_slice(&u32::try_from(pck_chain_pem.len())?.to_le_bytes());
        qe_cert.extend_from_slice(&pck_chain_pem);

        let mut sig_data = att_sig;
        sig_data.extend_from_slice(&att_xy);
        sig_data.extend_from_slice(&6u16.to_le_bytes());
        sig_data.extend_from_slice(&u32::try_from(qe_cert.len())?.to_le_bytes());
        sig_data.extend_from_slice(&qe_cert);

        let mut quote = head;
        quote.extend_from_slice(&u32::try_from(sig_data.len())?.to_le_bytes());
        quote.extend_from_slice(&sig_data);
        Ok(quote)
    }

    fn build_signed_gpu_evidence(
        gpu_nonce: &[u8; 32],
        arch: ballast_core::schema::GpuArchitecture,
        cc_on: bool,
    ) -> Result<ballast_core::schema::GpuAttestationEvidenceV1, Box<dyn Error>> {
        use ballast_core::schema::{
            GpuArchitecture, GpuAttestationEvidenceV1, GPU_ATTESTATION_SCHEMA_VERSION,
        };

        let mut request = vec![0x12u8, 0xE0, 0x01, 0xFF];
        request.extend_from_slice(gpu_nonce);
        request.push(0x00);

        let mut record = vec![0x01u8, 0x01];
        record.extend_from_slice(&51u16.to_le_bytes());
        record.push(0x00);
        record.extend_from_slice(&48u16.to_le_bytes());
        record.extend(0xA0u8..0xD0);

        let arch_byte = match arch {
            GpuArchitecture::HopperH100 => 0x01u8,
            GpuArchitecture::BlackwellB200 => 0x02u8,
        };
        let driver = b"535.86.10";
        let vbios = b"96.00.5E.00.01";
        let mut opaque = vec![0x01u8, 1, 0, u8::from(cc_on), 0x02, 1, 0, arch_byte];
        opaque.push(0x03);
        opaque.extend_from_slice(&u16::try_from(driver.len())?.to_le_bytes());
        opaque.extend_from_slice(driver);
        opaque.push(0x04);
        opaque.extend_from_slice(&u16::try_from(vbios.len())?.to_le_bytes());
        opaque.extend_from_slice(vbios);

        let mut body = vec![0x12u8, 0x60, 0x00, 0x00, 0x01];
        let rec_len = u32::try_from(record.len())?.to_le_bytes();
        body.extend_from_slice(rec_len.get(..3).ok_or("record len")?);
        body.extend_from_slice(&record);
        body.extend((0..32u8).map(|i| 0x40u8.wrapping_add(i)));
        body.extend_from_slice(&u16::try_from(opaque.len())?.to_le_bytes());
        body.extend_from_slice(&opaque);

        let m_sign = ballast_attest::spdm::build_m_sign(&request, &body);
        let sig = sign_ecdsa_fixed(
            read_fixture("nvidia-leaf-key.der")?,
            rustls::SignatureScheme::ECDSA_NISTP384_SHA384,
            48,
            &m_sign,
        )?;
        let mut response = body;
        response.extend_from_slice(&sig);

        let chain_pem = format!(
            "{}{}",
            String::from_utf8(read_fixture("nvidia-leaf-cert.pem")?)?,
            String::from_utf8(read_fixture("nvidia-intermediate-cert.pem")?)?
        );

        Ok(GpuAttestationEvidenceV1 {
            schema_version: GPU_ATTESTATION_SCHEMA_VERSION.to_owned(),
            device_count: 1,
            gpu_architecture: arch,
            spdm_request_base64: STANDARD.encode(request),
            spdm_response_base64: STANDARD.encode(response),
            cert_chain_pem: chain_pem,
        })
    }

    fn golden_pki_config(unevaluated: bool) -> Result<OfflinePkiConfig, Box<dyn Error>> {
        let amd_ark = read_fixture("amd-ark-cert.pem")?;
        let amd_chain = [
            read_fixture("amd-vcek-cert.pem")?,
            read_fixture("amd-ask-cert.pem")?,
        ]
        .concat();
        let intel_root = read_fixture("intel-root-cert.pem")?;
        let gpu_root = read_fixture("nvidia-root-cert.pem")?;
        let crls = [
            read_fixture("amd-ark.crl.pem")?,
            read_fixture("amd-ask.crl.pem")?,
            read_fixture("intel-root.crl.pem")?,
            read_fixture("intel-platform.crl.pem")?,
            read_fixture("nvidia-root.crl.pem")?,
            read_fixture("nvidia-intermediate.crl.pem")?,
        ]
        .concat();
        let policy: TeePolicy =
            parse_json_no_duplicate_keys(&read_fixture("tee-policy-golden.json")?)?;
        Ok(OfflinePkiConfig::from_pem_with_pcs(
            PemInputs {
                amd_ark_pem: Some(&amd_ark),
                amd_cpu_chain_pem: Some(&amd_chain),
                intel_root_pem: Some(&intel_root),
                gpu_root_pem: Some(&gpu_root),
                crl_pem: if unevaluated { None } else { Some(&crls) },
                accept_unevaluated_revocation: unevaluated,
            },
            PcsInputs {
                accept_unevaluated_tcb: true,
                ..PcsInputs::default()
            },
            policy,
        )?)
    }

    fn signed_confidential_gpu_bundle(
        signer: &Ed25519Keypair,
        hpke_key: &ballast_crypto::hpke::VerifiedHpkeKey,
        hardware_tee: &str,
        nonce: &str,
        spki: &str,
        issued_at_unix: u64,
        gpu_nonce_override: Option<[u8; 32]>,
    ) -> Result<AttestationBundleV1, Box<dyn Error>> {
        use ballast_attest::verify::{derive_gpu_nonce, parse_hardware_tee};
        use ballast_core::schema::{
            build_gpu_binding_input, build_report_data_v3_transcript, AttestationBundlePayloadV1,
            WeightVerificationMode, ATTESTATION_SCHEMA_VERSION,
        };
        use ballast_crypto::receipt::sign_attestation;

        let decoded_nonce = hex::decode(nonce)?;
        let manifest_sha = "b".repeat(64);
        let hpke_pub = hpke_key.public_key_bytes();
        let v2_transcript = build_report_data_v2_transcript(
            &decoded_nonce,
            spki,
            &manifest_sha,
            &signer.verifying_key_bytes(),
            Some(&hpke_pub),
        )?;
        let (family, arch_opt) = parse_hardware_tee(hardware_tee)?;
        let arch = arch_opt.ok_or("expected GPU hardware_tee")?;
        let gpu_nonce = gpu_nonce_override.unwrap_or_else(|| derive_gpu_nonce(&v2_transcript));
        let gpu = build_signed_gpu_evidence(&gpu_nonce, arch, true)?;

        let spdm_req = STANDARD.decode(&gpu.spdm_request_base64)?;
        let spdm_resp = STANDARD.decode(&gpu.spdm_response_base64)?;
        let mut spdm_l1_l2 = Vec::with_capacity(spdm_req.len().saturating_add(spdm_resp.len()));
        spdm_l1_l2.extend_from_slice(&spdm_req);
        spdm_l1_l2.extend_from_slice(&spdm_resp);
        let leaf_der = parse_first_pem_cert_der(gpu.cert_chain_pem.as_bytes())?;
        let bind_input = build_gpu_binding_input(&spdm_l1_l2, &leaf_der)?;
        let bind_sha = sha256_bytes(&bind_input)?;
        let v3_transcript = build_report_data_v3_transcript(&v2_transcript, &bind_sha)?;
        let report_data_v3 = sha512_chunks(&[&v3_transcript]);

        let cpu_quote = match family {
            ballast_attest::CpuFamily::SevSnp => build_signed_snp_quote(&report_data_v3)?,
            ballast_attest::CpuFamily::Tdx => build_signed_tdx_quote(&report_data_v3)?,
        };

        let payload = AttestationBundlePayloadV1 {
            schema_version: ATTESTATION_SCHEMA_VERSION.to_owned(),
            assurance_tier: AssuranceTier::ConfidentialGpu,
            hardware_tee: hardware_tee.to_owned(),
            fips_mode: true,
            weight_verification: WeightVerificationMode::PinnedLocalDir,
            model_id: "meta-llama-3-8b".to_owned(),
            image_digest: None,
            model_manifest_sha256: manifest_sha,
            tls_spki_sha256: spki.to_owned(),
            mldsa87_verifying_key_base64: None,
            mlkem1024_public_key_base64: None,
            pq_hpke_public_key_base64: None,
            hpke_public_key_base64: Some(hpke_key.public_key_base64()),
            receipt_verifying_key_base64: signer.verifying_key_base64(),
            nonce: nonce.to_owned(),
            issued_at_unix,
            tee_quote_base64: Some(STANDARD.encode(cpu_quote)),
            gpu_attestation: Some(gpu),
            additional_gpu_attestations: None,
            lora_adapters: Vec::new(),
        };
        let sig = sign_attestation(signer, &payload)?;
        Ok(payload.into_signed(sig))
    }

    #[test]
    fn verify_bundle_checks_enforces_min_tier_and_require_pki_fail_closed(
    ) -> Result<(), Box<dyn Error>> {
        let signer = Ed25519Keypair::generate()?;
        let hpke_kp = ballast_crypto::hpke::RecipientKeypair::generate()?;
        let nonce = "0123456789abcdef".repeat(2);
        let spki = "a".repeat(64);
        let now = wall_clock_unix()?;

        let sovereign = signed_test_bundle(
            &signer,
            AssuranceTier::SovereignLocal,
            "none",
            &nonce,
            &spki,
            None,
            None,
        )?;

        let min_cpu = AttestVerifyOptions {
            min_tier: Some(AssuranceTier::ConfidentialCpu),
            ..AttestVerifyOptions::default()
        };
        assert!(matches!(
            verify_bundle_checks_with_options(&sovereign, &nonce, &spki, None, &min_cpu, now),
            Err(AttestClientError::TierBelowMinimum {
                actual: AssuranceTier::SovereignLocal,
                required: AssuranceTier::ConfidentialCpu
            })
        ));

        let req_pki = AttestVerifyOptions {
            require_pki: true,
            pki_config: Some(golden_pki_config(false)?),
            ..AttestVerifyOptions::default()
        };
        assert!(matches!(
            verify_bundle_checks_with_options(&sovereign, &nonce, &spki, None, &req_pki, now),
            Err(AttestClientError::TeeQuoteVerification(
                AttestError::UnsupportedTeeProvider
            ))
        ));

        let cpu_no_pki = AttestVerifyOptions {
            require_pki: true,
            pki_config: None,
            ..AttestVerifyOptions::default()
        };
        let cpu_bundle = signed_confidential_gpu_bundle(
            &signer,
            hpke_kp.public_key(),
            "sev-snp-h100",
            &nonce,
            &spki,
            now,
            None,
        )?;
        assert!(matches!(
            verify_bundle_checks_with_options(&cpu_bundle, &nonce, &spki, None, &cpu_no_pki, now),
            Err(AttestClientError::TeeQuoteVerification(
                AttestError::InvalidConfig(_)
            ))
        ));
        Ok(())
    }

    #[test]
    fn verify_bundle_checks_verifies_cpu_with_golden_pki_and_rejects_stale(
    ) -> Result<(), Box<dyn Error>> {
        let signer = Ed25519Keypair::generate()?;
        let hpke_kp = ballast_crypto::hpke::RecipientKeypair::generate()?;
        let nonce = "0123456789abcdef".repeat(2);
        let decoded_nonce = hex::decode(&nonce)?;
        let spki = "a".repeat(64);
        let manifest_sha = "b".repeat(64);
        let now = wall_clock_unix()?;
        let pki = golden_pki_config(false)?;

        let hpke_pub = hpke_kp.public_key().public_key_bytes();
        let v2_transcript = build_report_data_v2_transcript(
            &decoded_nonce,
            &spki,
            &manifest_sha,
            &signer.verifying_key_bytes(),
            Some(&hpke_pub),
        )?;
        let report_data = sha512_chunks(&[&v2_transcript]);

        for (tee, quote) in [
            ("sev-snp", build_signed_snp_quote(&report_data)?),
            ("tdx", build_signed_tdx_quote(&report_data)?),
        ] {
            let mut payload = signed_test_bundle(
                &signer,
                AssuranceTier::ConfidentialCpu,
                tee,
                &nonce,
                &spki,
                Some(hpke_kp.public_key()),
                Some(&quote),
            )?
            .payload();
            payload.issued_at_unix = now;
            let sig = ballast_crypto::receipt::sign_attestation(&signer, &payload)?;
            let bundle = payload.into_signed(sig);

            let opts = AttestVerifyOptions {
                policy: VerificationPolicy::default(),
                require_hpke: true,
                require_pki: true,
                min_tier: Some(AssuranceTier::ConfidentialCpu),
                pki_config: Some(pki.clone()),
            };
            verify_bundle_checks_with_options(&bundle, &nonce, &spki, None, &opts, now)?;

            assert!(matches!(
                verify_bundle_checks_with_options(
                    &bundle,
                    &nonce,
                    &spki,
                    None,
                    &opts,
                    now.saturating_add(301)
                ),
                Err(AttestClientError::TeeQuoteVerification(
                    AttestError::InvalidQuote(_)
                ))
            ));
        }
        Ok(())
    }

    #[test]
    fn verify_bundle_checks_verifies_gpu_with_golden_pki_and_rejects_spliced_or_revoked(
    ) -> Result<(), Box<dyn Error>> {
        let signer = Ed25519Keypair::generate()?;
        let hpke_kp = ballast_crypto::hpke::RecipientKeypair::generate()?;
        let nonce = "0123456789abcdef".repeat(2);
        let spki = "a".repeat(64);
        let now = wall_clock_unix()?;
        let pki = golden_pki_config(false)?;

        for tee in ["sev-snp-h100", "tdx-b200"] {
            let gpu_bundle = signed_confidential_gpu_bundle(
                &signer,
                hpke_kp.public_key(),
                tee,
                &nonce,
                &spki,
                now,
                None,
            )?;
            let opts = AttestVerifyOptions {
                policy: VerificationPolicy::default(),
                require_hpke: true,
                require_pki: false,
                min_tier: Some(AssuranceTier::ConfidentialGpu),
                pki_config: Some(pki.clone()),
            };
            verify_bundle_checks_with_options(&gpu_bundle, &nonce, &spki, None, &opts, now)?;

            let uneval_opts = AttestVerifyOptions {
                pki_config: Some(golden_pki_config(true)?),
                ..opts
            };
            verify_bundle_checks_with_options(&gpu_bundle, &nonce, &spki, None, &uneval_opts, now)?;
        }

        let spliced = signed_confidential_gpu_bundle(
            &signer,
            hpke_kp.public_key(),
            "sev-snp-h100",
            &nonce,
            &spki,
            now,
            Some([0x55u8; 32]),
        )?;
        let gpu_opts = AttestVerifyOptions {
            policy: VerificationPolicy::default(),
            require_hpke: true,
            require_pki: true,
            min_tier: Some(AssuranceTier::ConfidentialGpu),
            pki_config: Some(pki),
        };
        assert!(matches!(
            verify_bundle_checks_with_options(&spliced, &nonce, &spki, None, &gpu_opts, now),
            Err(AttestClientError::TeeQuoteVerification(
                AttestError::InvalidQuote(_)
            ))
        ));

        let policy_only: TeePolicy =
            parse_json_no_duplicate_keys(&read_fixture("tee-policy-golden.json")?)?;
        let revoked_crls = [
            read_fixture("amd-ark.crl.pem")?,
            read_fixture("amd-ask.crl.pem")?,
            read_fixture("nvidia-root.crl.pem")?,
            read_fixture("nvidia-intermediate-revoked-leaf.crl.pem")?,
        ]
        .concat();
        let revoked_pki = OfflinePkiConfig::from_pem(
            PemInputs {
                amd_ark_pem: Some(&read_fixture("amd-ark-cert.pem")?),
                amd_cpu_chain_pem: Some(
                    &[
                        read_fixture("amd-vcek-cert.pem")?,
                        read_fixture("amd-ask-cert.pem")?,
                    ]
                    .concat(),
                ),
                intel_root_pem: None,
                gpu_root_pem: Some(&read_fixture("nvidia-root-cert.pem")?),
                crl_pem: Some(&revoked_crls),
                accept_unevaluated_revocation: false,
            },
            policy_only,
        )?;
        let valid_gpu = signed_confidential_gpu_bundle(
            &signer,
            hpke_kp.public_key(),
            "sev-snp-h100",
            &nonce,
            &spki,
            now,
            None,
        )?;
        let revoked_opts = AttestVerifyOptions {
            pki_config: Some(revoked_pki),
            ..gpu_opts
        };
        assert!(matches!(
            verify_bundle_checks_with_options(&valid_gpu, &nonce, &spki, None, &revoked_opts, now),
            Err(AttestClientError::TeeQuoteVerification(
                AttestError::InvalidQuote(_)
            ))
        ));

        Ok(())
    }

    #[test]
    fn golden_fixture_quotes_and_spdm_verify_against_golden_policy() -> Result<(), Box<dyn Error>> {
        let pki = golden_pki_config(false)?;
        let now = wall_clock_unix()?;

        let mut snp_rd = [0u8; 64];
        for (i, slot) in snp_rd.iter_mut().enumerate() {
            *slot = u8::try_from(i.saturating_add(0x30) % 256)?;
        }
        let snp_verifier = OfflinePkiQuoteVerifier::for_confidential_cpu(
            pki.clone(),
            ballast_attest::CpuFamily::SevSnp,
        )?;
        snp_verifier.verify_cpu_quote(
            "sev-snp",
            &read_fixture("amd-snp-golden.bin")?,
            &snp_rd,
            now,
        )?;

        let mut tdx_rd = [0u8; 64];
        for (i, slot) in tdx_rd.iter_mut().enumerate() {
            *slot = u8::try_from(i.saturating_add(0x70) % 256)?;
        }
        let tdx_verifier = OfflinePkiQuoteVerifier::for_confidential_cpu(
            pki.clone(),
            ballast_attest::CpuFamily::Tdx,
        )?;
        tdx_verifier.verify_cpu_quote("tdx", &read_fixture("tdx-golden.bin")?, &tdx_rd, now)?;

        let mut gpu_nonce = [0u8; 32];
        for (i, slot) in gpu_nonce.iter_mut().enumerate() {
            let b = u8::try_from(i)?;
            *slot = b.wrapping_mul(7).wrapping_add(3);
        }
        let gpu_verifier =
            OfflinePkiQuoteVerifier::for_confidential_gpu(pki, ballast_attest::CpuFamily::SevSnp)?;
        let hopper: ballast_core::schema::GpuAttestationEvidenceV1 =
            parse_json_no_duplicate_keys(&read_fixture("gpu-hopper-golden.json")?)?;
        gpu_verifier.verify_gpu_evidence(
            ballast_core::schema::GpuArchitecture::HopperH100,
            &hopper,
            &gpu_nonce,
            now,
        )?;
        let blackwell: ballast_core::schema::GpuAttestationEvidenceV1 =
            parse_json_no_duplicate_keys(&read_fixture("gpu-blackwell-golden.json")?)?;
        gpu_verifier.verify_gpu_evidence(
            ballast_core::schema::GpuArchitecture::BlackwellB200,
            &blackwell,
            &gpu_nonce,
            now,
        )?;

        Ok(())
    }

    #[test]
    fn load_offline_pki_config_enforces_conflicts_and_required_policy() -> Result<(), Box<dyn Error>>
    {
        let tmp = tempfile::tempdir()?;
        let policy_path = tmp.path().join("policy.json");
        std::fs::write(&policy_path, read_fixture("tee-policy-golden.json")?)?;
        let crl_path = tmp.path().join("crl.pem");
        std::fs::write(&crl_path, read_fixture("nvidia-root.crl.pem")?)?;

        assert!(load_offline_pki_config(&PkiCliInputs::default())?.is_none());

        let conflict = load_offline_pki_config(&PkiCliInputs {
            crl_pem: Some(&crl_path),
            policy_file: Some(&policy_path),
            accept_unevaluated_revocation: true,
            ..PkiCliInputs::default()
        });
        assert!(conflict.is_err());

        let missing_policy = load_offline_pki_config(&PkiCliInputs {
            crl_pem: Some(&crl_path),
            ..PkiCliInputs::default()
        });
        assert!(missing_policy.is_err());

        let missing_crl = load_offline_pki_config(&PkiCliInputs {
            policy_file: Some(&policy_path),
            ..PkiCliInputs::default()
        });
        assert!(missing_crl.is_err());

        let dup_policy = tmp.path().join("dup.json");
        std::fs::write(
            &dup_policy,
            br#"{"max_bundle_age_secs": 300, "max_bundle_age_secs": 600}"#,
        )?;
        let dup_err = load_offline_pki_config(&PkiCliInputs {
            policy_file: Some(&dup_policy),
            accept_unevaluated_revocation: true,
            ..PkiCliInputs::default()
        });
        assert!(matches!(dup_err, Err(AttestClientError::Schema(_))));

        // Partial and conflicting PCS inputs fail closed.
        let tcb_info_path = tmp.path().join("tcb-info.json");
        std::fs::write(&tcb_info_path, read_fixture("tcb-info-golden.json")?)?;
        let qe_id_path = tmp.path().join("qe-identity.json");
        std::fs::write(&qe_id_path, read_fixture("qe-identity-golden.json")?)?;
        let tcb_signing_path = tmp.path().join("tcb-signing.pem");
        std::fs::write(
            &tcb_signing_path,
            read_fixture("intel-tcb-signing-cert.pem")?,
        )?;
        let intel_pcs_root_path = tmp.path().join("intel-pcs-root.pem");
        std::fs::write(
            &intel_pcs_root_path,
            read_fixture("intel-pcs-root-cert.pem")?,
        )?;

        assert!(load_offline_pki_config(&PkiCliInputs {
            intel_root_pem: Some(&intel_pcs_root_path),
            intel_tcb_info_json: Some(&tcb_info_path),
            policy_file: Some(&policy_path),
            accept_unevaluated_revocation: true,
            ..PkiCliInputs::default()
        })
        .is_err());

        assert!(load_offline_pki_config(&PkiCliInputs {
            intel_root_pem: Some(&intel_pcs_root_path),
            intel_tcb_info_json: Some(&tcb_info_path),
            intel_qe_identity_json: Some(&qe_id_path),
            intel_tcb_signing_chain_pem: Some(&tcb_signing_path),
            policy_file: Some(&policy_path),
            accept_unevaluated_revocation: true,
            accept_unevaluated_tcb: true,
            ..PkiCliInputs::default()
        })
        .is_err());

        let loaded_pcs = load_offline_pki_config(&PkiCliInputs {
            intel_root_pem: Some(&intel_pcs_root_path),
            intel_tcb_info_json: Some(&tcb_info_path),
            intel_qe_identity_json: Some(&qe_id_path),
            intel_tcb_signing_chain_pem: Some(&tcb_signing_path),
            policy_file: Some(&policy_path),
            accept_unevaluated_revocation: true,
            accept_unevaluated_tcb: false,
            ..PkiCliInputs::default()
        })?
        .ok_or("expected PCS config")?;
        assert!(loaded_pcs.tcb_evaluated());

        Ok(())
    }

    #[test]
    fn verify_bundle_checks_rejects_kms_bootstrap_pinned() -> Result<(), Box<dyn Error>> {
        let signer = Ed25519Keypair::generate()?;
        let hpke_kp = ballast_crypto::hpke::RecipientKeypair::generate()?;
        let nonce = "0123456789abcdef".repeat(2);
        let spki = "a".repeat(64);
        let mut payload = signed_test_bundle(
            &signer,
            AssuranceTier::ConfidentialCpu,
            "tdx",
            &nonce,
            &spki,
            Some(hpke_kp.public_key()),
            Some(&vec![0u8; 1024]),
        )?
        .payload();
        payload.weight_verification = WeightVerificationMode::KmsBootstrapPinned;
        let sig = ballast_crypto::receipt::sign_attestation(&signer, &payload)?;
        let bootstrap_bundle = payload.into_signed(sig);

        let err = verify_bundle_checks(&bootstrap_bundle, &nonce, &spki, None, true);
        assert!(matches!(
            err,
            Err(AttestClientError::BootstrapBundleRejected)
        ));
        Ok(())
    }

    fn build_pcs_tdx_quote(report_data: &[u8; 64]) -> Result<Vec<u8>, Box<dyn Error>> {
        let pck_der = read_fixture("intel-pcs-pck-key.der")?;
        let pck_chain = [
            read_fixture("intel-pcs-pck-cert.pem")?,
            read_fixture("intel-pcs-platform-cert.pem")?,
            read_fixture("intel-pcs-root-cert.pem")?,
        ]
        .concat();
        let att_xy = p256_public_xy_from_pkcs8(pck_der.clone())?;
        let mut head = vec![0u8; 632];
        put_slice(&mut head, 0, &4u16.to_le_bytes())?;
        put_slice(&mut head, 2, &2u16.to_le_bytes())?;
        put_slice(&mut head, 4, &0x81u32.to_le_bytes())?;
        put_slice(
            &mut head,
            12,
            &[
                0x93, 0x9a, 0x72, 0x33, 0xf7, 0x9c, 0x4c, 0xa9, 0x94, 0x0a, 0x0d, 0xb3, 0x95, 0x7f,
                0x06, 0x07,
            ],
        )?;
        put_slice(
            &mut head,
            48,
            &[4, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        )?;
        put_slice(&mut head, 64, &[0x22u8; 48])?;
        put_slice(&mut head, 112, &[0x23u8; 48])?;
        put_slice(&mut head, 184, &[0x21u8; 48])?;
        put_slice(&mut head, 568, report_data)?;
        let att_sig = sign_ecdsa_fixed(
            pck_der.clone(),
            rustls::SignatureScheme::ECDSA_NISTP256_SHA256,
            32,
            &head,
        )?;
        let auth = [0x60u8, 0x61, 0x62, 0x63];
        let mut binding = att_xy.to_vec();
        binding.extend_from_slice(&auth);
        let binding_sha = sha256_bytes(&binding)?;
        let mut qe = vec![0u8; 384];
        put_slice(&mut qe, 48, &[0x04])?;
        put_slice(&mut qe, 128, &[0x33u8; 32])?;
        put_slice(&mut qe, 256, &2u16.to_le_bytes())?;
        put_slice(&mut qe, 258, &3u16.to_le_bytes())?;
        put_slice(&mut qe, 320, &binding_sha)?;
        let qe_sig = sign_ecdsa_fixed(
            pck_der,
            rustls::SignatureScheme::ECDSA_NISTP256_SHA256,
            32,
            &qe,
        )?;
        let mut qe_cert = qe;
        qe_cert.extend_from_slice(&qe_sig);
        qe_cert.extend_from_slice(&u16::try_from(auth.len())?.to_le_bytes());
        qe_cert.extend_from_slice(&auth);
        qe_cert.extend_from_slice(&5u16.to_le_bytes());
        qe_cert.extend_from_slice(&u32::try_from(pck_chain.len())?.to_le_bytes());
        qe_cert.extend_from_slice(&pck_chain);
        let mut sig_data = att_sig;
        sig_data.extend_from_slice(&att_xy);
        sig_data.extend_from_slice(&6u16.to_le_bytes());
        sig_data.extend_from_slice(&u32::try_from(qe_cert.len())?.to_le_bytes());
        sig_data.extend_from_slice(&qe_cert);
        let mut pcs_tdx_quote = head;
        pcs_tdx_quote.extend_from_slice(&u32::try_from(sig_data.len())?.to_le_bytes());
        pcs_tdx_quote.extend_from_slice(&sig_data);
        Ok(pcs_tdx_quote)
    }

    #[test]
    fn verify_bundle_checks_verifies_pcs_tdx_bundle() -> Result<(), Box<dyn Error>> {
        use ballast_crypto::receipt::sign_attestation;

        let signer = Ed25519Keypair::generate()?;
        let hpke_kp = ballast_crypto::hpke::RecipientKeypair::generate()?;
        let nonce = "0123456789abcdef".repeat(2);
        let decoded_nonce = hex::decode(&nonce)?;
        let spki = "a".repeat(64);
        let manifest_sha = "b".repeat(64);
        let now = 1_780_000_000u64;

        let hpke_pub = hpke_kp.public_key().public_key_bytes();
        let v2_transcript = build_report_data_v2_transcript(
            &decoded_nonce,
            &spki,
            &manifest_sha,
            &signer.verifying_key_bytes(),
            Some(&hpke_pub),
        )?;
        let report_data_v2 = sha512_chunks(&[&v2_transcript]);
        let pcs_tdx_quote = build_pcs_tdx_quote(&report_data_v2)?;

        let mut pcs_payload = signed_test_bundle(
            &signer,
            AssuranceTier::ConfidentialCpu,
            "tdx",
            &nonce,
            &spki,
            Some(hpke_kp.public_key()),
            Some(&pcs_tdx_quote),
        )?
        .payload();
        pcs_payload.issued_at_unix = now;
        let pcs_sig = sign_attestation(&signer, &pcs_payload)?;
        let pcs_bundle = pcs_payload.into_signed(pcs_sig);

        let policy: TeePolicy =
            parse_json_no_duplicate_keys(&read_fixture("tee-policy-golden.json")?)?;
        let pcs_crl = [
            read_fixture("intel-pcs-root.crl.pem")?,
            read_fixture("intel-pcs-platform.crl.pem")?,
        ]
        .concat();
        let pcs_pki = OfflinePkiConfig::from_pem_with_pcs(
            PemInputs {
                intel_root_pem: Some(&read_fixture("intel-pcs-root-cert.pem")?),
                crl_pem: Some(&pcs_crl),
                ..PemInputs::default()
            },
            PcsInputs {
                tcb_info_json: Some(&read_fixture("tcb-info-golden.json")?),
                qe_identity_json: Some(&read_fixture("qe-identity-golden.json")?),
                tcb_signing_chain_pem: Some(&read_fixture("intel-tcb-signing-cert.pem")?),
                accept_unevaluated_tcb: false,
            },
            policy,
        )?;
        let pcs_opts = AttestVerifyOptions {
            policy: VerificationPolicy::default(),
            require_hpke: true,
            require_pki: true,
            min_tier: Some(AssuranceTier::ConfidentialCpu),
            pki_config: Some(pcs_pki),
        };
        verify_bundle_checks_with_options(&pcs_bundle, &nonce, &spki, None, &pcs_opts, now)?;
        Ok(())
    }

    struct BuiltMultiGpu {
        evidence: ballast_core::schema::GpuAttestationEvidenceV1,
        spdm_l1_l2: Vec<u8>,
        leaf_der: Vec<u8>,
    }

    struct MultiGpuTestPki {
        _dir: tempfile::TempDir,
        root_pem: Vec<u8>,
        leaf_a_pem: Vec<u8>,
        leaf_a_key_der: Vec<u8>,
        leaf_b_pem: Vec<u8>,
        leaf_b_key_der: Vec<u8>,
    }

    fn run_openssl(args: &[&str]) -> Result<(), Box<dyn Error>> {
        let out = std::process::Command::new("openssl").args(args).output()?;
        if !out.status.success() {
            return Err(format!(
                "openssl {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            )
            .into());
        }
        Ok(())
    }

    fn generate_multi_gpu_test_pki() -> Result<MultiGpuTestPki, Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let p = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
        let leaf_ext = p("leaf.ext");
        std::fs::write(
            &leaf_ext,
            "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\n1.3.6.1.4.1.5703.1.1=ASN1:NULL\n",
        )?;

        run_openssl(&[
            "ecparam",
            "-name",
            "secp384r1",
            "-genkey",
            "-noout",
            "-out",
            &p("root.key"),
        ])?;
        run_openssl(&[
            "req",
            "-new",
            "-x509",
            "-sha384",
            "-key",
            &p("root.key"),
            "-subj",
            "/CN=Test NVIDIA Multi Root",
            "-days",
            "365",
            "-addext",
            "basicConstraints=critical,CA:TRUE",
            "-addext",
            "keyUsage=critical,keyCertSign,cRLSign",
            "-out",
            &p("root.pem"),
        ])?;

        for (tag, serial) in [("a", "101"), ("b", "102")] {
            let key_pem = p(&format!("{tag}.key"));
            let key_der = p(&format!("{tag}.der"));
            let csr = p(&format!("{tag}.csr"));
            let cert = p(&format!("{tag}.pem"));
            let subj = format!("/CN=Test NVIDIA Multi Leaf {tag}");
            run_openssl(&[
                "ecparam",
                "-name",
                "secp384r1",
                "-genkey",
                "-noout",
                "-out",
                &key_pem,
            ])?;
            run_openssl(&[
                "pkcs8", "-topk8", "-nocrypt", "-in", &key_pem, "-outform", "DER", "-out", &key_der,
            ])?;
            run_openssl(&[
                "req", "-new", "-key", &key_pem, "-subj", &subj, "-out", &csr,
            ])?;
            run_openssl(&[
                "x509",
                "-req",
                "-sha384",
                "-in",
                &csr,
                "-CA",
                &p("root.pem"),
                "-CAkey",
                &p("root.key"),
                "-set_serial",
                serial,
                "-days",
                "365",
                "-extfile",
                &leaf_ext,
                "-out",
                &cert,
            ])?;
        }

        Ok(MultiGpuTestPki {
            root_pem: std::fs::read(p("root.pem"))?,
            leaf_a_pem: std::fs::read(p("a.pem"))?,
            leaf_a_key_der: std::fs::read(p("a.der"))?,
            leaf_b_pem: std::fs::read(p("b.pem"))?,
            leaf_b_key_der: std::fs::read(p("b.der"))?,
            _dir: dir,
        })
    }

    fn build_multi_gpu_entry(
        gpu_nonce: &[u8; 32],
        leaf_pem_bytes: &[u8],
        leaf_key_der: Vec<u8>,
    ) -> Result<BuiltMultiGpu, Box<dyn Error>> {
        use ballast_core::schema::{
            GpuArchitecture, GpuAttestationEvidenceV1, GPU_ATTESTATION_SCHEMA_VERSION,
        };

        let mut request = vec![0x12u8, 0xE0, 0x01, 0xFF];
        request.extend_from_slice(gpu_nonce);
        request.push(0x00);
        let mut record = vec![0x01u8, 0x01];
        record.extend_from_slice(&51u16.to_le_bytes());
        record.push(0x00);
        record.extend_from_slice(&48u16.to_le_bytes());
        record.extend(0xA0u8..0xD0);
        let driver = b"535.86.10";
        let vbios = b"96.00.5E.00.01";
        let mut opaque = vec![0x01u8, 1, 0, 1, 0x02, 1, 0, 0x01];
        opaque.push(0x03);
        opaque.extend_from_slice(&u16::try_from(driver.len())?.to_le_bytes());
        opaque.extend_from_slice(driver);
        opaque.push(0x04);
        opaque.extend_from_slice(&u16::try_from(vbios.len())?.to_le_bytes());
        opaque.extend_from_slice(vbios);
        let mut body = vec![0x12u8, 0x60, 0x00, 0x00, 0x01];
        let rec_len = u32::try_from(record.len())?.to_le_bytes();
        body.extend_from_slice(rec_len.get(..3).ok_or("rec len")?);
        body.extend_from_slice(&record);
        body.extend((0..32u8).map(|i| 0x40u8.wrapping_add(i)));
        body.extend_from_slice(&u16::try_from(opaque.len())?.to_le_bytes());
        body.extend_from_slice(&opaque);
        let m_sign = ballast_attest::spdm::build_m_sign(&request, &body);
        let sig = sign_ecdsa_fixed(
            leaf_key_der,
            rustls::SignatureScheme::ECDSA_NISTP384_SHA384,
            48,
            &m_sign,
        )?;
        let mut response = body;
        response.extend_from_slice(&sig);
        let leaf_der = parse_first_pem_cert_der(leaf_pem_bytes)?;
        let mut spdm_l1_l2 = Vec::with_capacity(request.len().saturating_add(response.len()));
        spdm_l1_l2.extend_from_slice(&request);
        spdm_l1_l2.extend_from_slice(&response);
        let evidence = GpuAttestationEvidenceV1 {
            schema_version: GPU_ATTESTATION_SCHEMA_VERSION.to_owned(),
            device_count: 2,
            gpu_architecture: GpuArchitecture::HopperH100,
            spdm_request_base64: STANDARD.encode(request),
            spdm_response_base64: STANDARD.encode(response),
            cert_chain_pem: String::from_utf8(leaf_pem_bytes.to_vec())?,
        };
        Ok(BuiltMultiGpu {
            evidence,
            spdm_l1_l2,
            leaf_der,
        })
    }

    fn multi_gpu_verify_opts(
        gpu_root_pem: &[u8],
        expected_gpu_count: u8,
    ) -> Result<AttestVerifyOptions, Box<dyn Error>> {
        let mut policy: TeePolicy =
            parse_json_no_duplicate_keys(&read_fixture("tee-policy-golden.json")?)?;
        if let Some(gpu_pol) = policy.gpu.as_mut() {
            gpu_pol.expected_gpu_count = expected_gpu_count;
        }
        let amd_chain = [
            read_fixture("amd-vcek-cert.pem")?,
            read_fixture("amd-ask-cert.pem")?,
        ]
        .concat();
        let pki = OfflinePkiConfig::from_pem(
            PemInputs {
                amd_ark_pem: Some(&read_fixture("amd-ark-cert.pem")?),
                amd_cpu_chain_pem: Some(&amd_chain),
                gpu_root_pem: Some(gpu_root_pem),
                accept_unevaluated_revocation: true,
                ..PemInputs::default()
            },
            policy,
        )?;
        Ok(AttestVerifyOptions {
            policy: VerificationPolicy::default(),
            require_hpke: true,
            require_pki: true,
            min_tier: Some(AssuranceTier::ConfidentialGpu),
            pki_config: Some(pki),
        })
    }

    #[test]
    fn verify_bundle_checks_verifies_multi_gpu_bundle() -> Result<(), Box<dyn Error>> {
        use ballast_attest::verify::{derive_gpu_nonce, gpu_hardware_tee_label, CpuFamily};
        use ballast_core::schema::{
            build_gpu_binding_multi_input, build_report_data_v3_transcript,
            AttestationBundlePayloadV1, GpuArchitecture, ATTESTATION_SCHEMA_VERSION,
        };
        use ballast_crypto::receipt::sign_attestation;

        let pki_files = generate_multi_gpu_test_pki()?;
        let signer = Ed25519Keypair::generate()?;
        let hpke_kp = ballast_crypto::hpke::RecipientKeypair::generate()?;
        let nonce = "0123456789abcdef".repeat(2);
        let decoded_nonce = hex::decode(&nonce)?;
        let spki = "a".repeat(64);
        let manifest_sha = "b".repeat(64);
        let now = wall_clock_unix()?;

        let hpke_pub = hpke_kp.public_key().public_key_bytes();
        let v2_transcript = build_report_data_v2_transcript(
            &decoded_nonce,
            &spki,
            &manifest_sha,
            &signer.verifying_key_bytes(),
            Some(&hpke_pub),
        )?;
        let gpu_nonce = derive_gpu_nonce(&v2_transcript);
        let gpu_a =
            build_multi_gpu_entry(&gpu_nonce, &pki_files.leaf_a_pem, pki_files.leaf_a_key_der)?;
        let gpu_b =
            build_multi_gpu_entry(&gpu_nonce, &pki_files.leaf_b_pem, pki_files.leaf_b_key_der)?;
        let mut sorted = vec![
            (gpu_a.spdm_l1_l2.as_slice(), gpu_a.leaf_der.as_slice()),
            (gpu_b.spdm_l1_l2.as_slice(), gpu_b.leaf_der.as_slice()),
        ];
        sorted.sort_by(|x, y| x.1.cmp(y.1));
        let bind_multi = build_gpu_binding_multi_input(&sorted)?;
        let bind_sha = sha256_bytes(&bind_multi)?;
        let v3_transcript = build_report_data_v3_transcript(&v2_transcript, &bind_sha)?;
        let report_data_v3 = sha512_chunks(&[&v3_transcript]);
        let snp_quote = build_signed_snp_quote(&report_data_v3)?;

        let multi_payload = AttestationBundlePayloadV1 {
            schema_version: ATTESTATION_SCHEMA_VERSION.to_owned(),
            assurance_tier: AssuranceTier::ConfidentialGpu,
            hardware_tee: gpu_hardware_tee_label(CpuFamily::SevSnp, GpuArchitecture::HopperH100)
                .to_owned(),
            fips_mode: true,
            weight_verification: WeightVerificationMode::PinnedLocalDir,
            model_id: "meta-llama-3-8b".to_owned(),
            image_digest: None,
            model_manifest_sha256: manifest_sha,
            tls_spki_sha256: spki.clone(),
            mldsa87_verifying_key_base64: None,
            mlkem1024_public_key_base64: None,
            pq_hpke_public_key_base64: None,
            hpke_public_key_base64: Some(hpke_kp.public_key().public_key_base64()),
            receipt_verifying_key_base64: signer.verifying_key_base64(),
            nonce: nonce.clone(),
            issued_at_unix: now,
            tee_quote_base64: Some(STANDARD.encode(snp_quote)),
            gpu_attestation: Some(gpu_a.evidence),
            additional_gpu_attestations: Some(vec![gpu_b.evidence]),
            lora_adapters: Vec::new(),
        };
        let multi_sig = sign_attestation(&signer, &multi_payload)?;
        let multi_bundle = multi_payload.into_signed(multi_sig);

        let multi_opts = multi_gpu_verify_opts(&pki_files.root_pem, 2)?;
        verify_bundle_checks_with_options(&multi_bundle, &nonce, &spki, None, &multi_opts, now)?;

        let wrong_count_opts = multi_gpu_verify_opts(&pki_files.root_pem, 1)?;
        assert!(verify_bundle_checks_with_options(
            &multi_bundle,
            &nonce,
            &spki,
            None,
            &wrong_count_opts,
            now
        )
        .is_err());

        // Cloned/duplicate GPU cert leaf across two entries must fail closed.
        let mut cloned_payload = multi_bundle.payload();
        cloned_payload.additional_gpu_attestations = cloned_payload
            .gpu_attestation
            .as_ref()
            .map(|first| vec![first.clone()]);
        let cloned_sig = sign_attestation(&signer, &cloned_payload)?;
        let cloned_bundle = cloned_payload.into_signed(cloned_sig);
        assert!(verify_bundle_checks_with_options(
            &cloned_bundle,
            &nonce,
            &spki,
            None,
            &multi_opts,
            now
        )
        .is_err());

        Ok(())
    }

    #[tokio::test]
    async fn connect_pinned_enforces_tls13_constant_time_pin_and_https_only(
    ) -> Result<(), Box<dyn Error>> {
        let (addr, spki, _wdir, server_handle) = spawn_test_attest_server(false).await?;
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        std::fs::write(&ca_path, CA_PEM)?;

        let insecure_url = format!("http://localhost:{}", addr.port());
        let roots_http = load_root_store(&ca_path)?;
        assert!(matches!(
            connect_pinned(
                &insecure_url,
                roots_http,
                Some(&spki),
                Duration::from_secs(5)
            )
            .await,
            Err(AttestClientError::NonHttpsUrl)
        ));

        let tls_url = format!("https://localhost:{}", addr.port());
        let roots_bad_pin = load_root_store(&ca_path)?;
        let wrong_pin = "0".repeat(64);
        assert!(matches!(
            connect_pinned(
                &tls_url,
                roots_bad_pin,
                Some(&wrong_pin),
                Duration::from_secs(5)
            )
            .await,
            Err(AttestClientError::PinSpkiMismatch)
        ));

        let roots_ok = load_root_store(&ca_path)?;
        let conn = connect_pinned(&tls_url, roots_ok, Some(&spki), Duration::from_secs(5)).await?;
        assert_eq!(conn.peer_spki_sha256, spki);
        assert_eq!(
            conn.stream.get_ref().1.protocol_version(),
            Some(rustls::ProtocolVersion::TLSv1_3)
        );
        server_handle.abort();
        Ok(())
    }
}
