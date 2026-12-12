// SPDX-License-Identifier: Apache-2.0

//! Fail-closed TLS 1.3 attested KMS weight-key provider (`HttpAttestedKeyProvider`).
//!
//! Executes the two-step challenge-response protocol (`GET /v1/kms/challenge` followed by
//! `POST /v1/kms/release`) over a single TLS 1.3 connection with `WebPKI` root validation,
//! mandatory constant-time leaf SPKI pinning before writing any HTTP bytes, zero redirects,
//! zero proxy environment variable lookups, a 64 KiB response cap, and RFC 9180 HPKE Base
//! mode decryption into a zeroized `WeightDek`.

use crate::ProxyError;
use ballast_core::is_valid_sha256_hex;
use ballast_core::schema::{
    build_kms_dek_aad, build_kms_dek_info, parse_json_no_duplicate_keys, AttestationBundleV1,
    KmsChallengeResponseV1, WeightKeyReleaseRequestV1, WeightKeyReleaseResponseV1,
    WeightVerificationMode, KMS_DEK_RELEASE_SCHEMA_VERSION,
};
use ballast_core::secrets::SecretBytes;
use ballast_crypto::hpke::{open_once, RecipientKeypair, VerifiedHpkeKey};
use ballast_crypto::receipt::sha512_chunks;
use ballast_crypto::sealed_weights::{WeightDek, WeightKeyProvider};
use ballast_crypto::tls::compute_spki_sha256_from_der;
use ballast_crypto::CryptoError;
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::client::conn::http1;
use hyper::{header, Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use std::fmt;
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tokio_rustls::client::TlsStream;
use tokio_rustls::rustls::pki_types::{CertificateDer, ServerName};
use tokio_rustls::rustls::{ClientConfig, RootCertStore};
use tokio_rustls::TlsConnector;
use zeroize::Zeroizing;

/// Default total timeout for the two-step KMS DEK exchange.
pub const DEFAULT_KMS_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum response payload accepted from KMS endpoints (64 KiB).
pub(crate) const MAX_TLS_CLIENT_RESPONSE_BYTES: usize = 64 * 1024;

/// Maximum challenge lifetime accepted from `GET /v1/kms/challenge` (300 seconds).
const MAX_CHALLENGE_TTL_SECS: u64 = 300;

/// Maximum CA PEM bundle size accepted by [`KmsConfig`] and [`crate::export::SinkConfig`] (1 MiB).
const MAX_CA_PEM_BYTES: usize = 1024 * 1024;

/// Maximum number of CA certificates parsed from a single PEM bundle.
const MAX_CA_CERTS: usize = 64;

/// Trait-object signature for constructing a bootstrap-only [`AttestationBundleV1`]
/// bound to `(challenge_nonce_hex, kms_hpke_public_key)`.
pub type BootstrapBundleFn = dyn Fn(&str, &VerifiedHpkeKey) -> std::result::Result<AttestationBundleV1, String>
    + Send
    + Sync;

/// Closure invoked after `GET /v1/kms/challenge` to construct a bootstrap-only
/// [`AttestationBundleV1`] bound to `(challenge_nonce_hex, kms_hpke_public_key)`.
pub type BootstrapBundleBuilder = Box<BootstrapBundleFn>;

/// Configuration for [`HttpAttestedKeyProvider`].
#[derive(Clone, PartialEq, Eq)]
pub struct KmsConfig {
    /// Base `https://` URL for the KMS endpoint (no query, fragment, or userinfo).
    pub url: String,
    /// PEM-encoded CA certificate(s) trusted to verify the KMS server TLS certificate.
    pub ca_cert_pem: Vec<u8>,
    /// Mandatory lowercase 64-hex SHA-256 digest of the KMS leaf `SubjectPublicKeyInfo` DER.
    pub pin_spki_sha256: String,
    /// Require FIPS 140-3 active mode on the TLS 1.3 client configuration.
    pub require_fips: bool,
    /// Total deadline for the single-connection two-step KMS exchange (default 10s).
    pub timeout: Duration,
}

impl KmsConfig {
    /// Constructs a [`KmsConfig`] with [`DEFAULT_KMS_TIMEOUT`].
    #[must_use]
    pub const fn new(
        url: String,
        ca_cert_pem: Vec<u8>,
        pin_spki_sha256: String,
        require_fips: bool,
    ) -> Self {
        Self {
            url,
            ca_cert_pem,
            pin_spki_sha256,
            require_fips,
            timeout: DEFAULT_KMS_TIMEOUT,
        }
    }

    /// Validates the URL, CA certificate PEM, SPKI pin, timeout, and FIPS posture.
    ///
    /// # Errors
    /// Returns [`ProxyError`] when any field violates fail-closed constraints.
    pub fn validate(&self) -> Result<(), ProxyError> {
        let parsed = parse_https_url(&self.url, "")?;
        let base_path = parsed.path.trim_end_matches('/');
        validate_url_path(base_path)?;
        let _ = parse_spki_pin(&self.pin_spki_sha256)?;
        if self.timeout.is_zero() {
            return Err(ProxyError::Config("KMS timeout must be non-zero"));
        }
        let _ = build_tls13_client_config(&self.ca_cert_pem, self.require_fips)?;
        Ok(())
    }
}

impl fmt::Debug for KmsConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KmsConfig")
            .field("url", &self.url)
            .field("ca_cert_pem", &"[REDACTED]")
            .field("pin_spki_sha256", &self.pin_spki_sha256)
            .field("require_fips", &self.require_fips)
            .field("timeout", &self.timeout)
            .finish()
    }
}

/// Fail-closed [`WeightKeyProvider`] that retrieves a sealed-weight DEK over a single
/// SPKI-pinned TLS 1.3 connection using two-step TEE attestation and HPKE Base mode.
pub struct HttpAttestedKeyProvider {
    pub(crate) lora: Option<LoraBinding>,
    config: KmsConfig,
    parsed_url: ParsedHttpsUrl,
    base_path: String,
    pin_spki: [u8; 32],
    client_config: Arc<ClientConfig>,
    expected_weight_sha256: String,
    bundle_builder: Arc<BootstrapBundleFn>,
    provided_keypair: Mutex<Option<RecipientKeypair>>,
    has_provided_keypair: bool,
}

impl fmt::Debug for HttpAttestedKeyProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpAttestedKeyProvider")
            .field("config", &self.config)
            .field("expected_weight_sha256", &self.expected_weight_sha256)
            .field("has_provided_keypair", &self.has_provided_keypair)
            .finish_non_exhaustive()
    }
}

impl HttpAttestedKeyProvider {
    /// Creates an [`HttpAttestedKeyProvider`] that generates a fresh ephemeral KMS HPKE
    /// keypair inside [`WeightKeyProvider::load_dek`] and zeroizes it before returning.
    ///
    /// # Errors
    /// Returns [`ProxyError`] if [`KmsConfig`] or `expected_weight_sha256` fails validation.
    pub fn new(
        config: KmsConfig,
        expected_weight_sha256: String,
        bundle_builder: BootstrapBundleBuilder,
    ) -> Result<Self, ProxyError> {
        Self::build(config, expected_weight_sha256, None, bundle_builder)
    }

    /// Creates an [`HttpAttestedKeyProvider`] using a caller-supplied ephemeral KMS HPKE
    /// keypair (consumed and zeroized on the first [`WeightKeyProvider::load_dek`] call).
    ///
    /// # Errors
    /// Returns [`ProxyError`] if [`KmsConfig`] or `expected_weight_sha256` fails validation.
    pub fn with_hpke_keypair(
        config: KmsConfig,
        expected_weight_sha256: String,
        kms_hpke: RecipientKeypair,
        bundle_builder: BootstrapBundleBuilder,
    ) -> Result<Self, ProxyError> {
        Self::build(
            config,
            expected_weight_sha256,
            Some(kms_hpke),
            bundle_builder,
        )
    }

    fn build(
        config: KmsConfig,
        expected_weight_sha256: String,
        kms_hpke: Option<RecipientKeypair>,
        bundle_builder: BootstrapBundleBuilder,
    ) -> Result<Self, ProxyError> {
        config.validate()?;
        if !is_valid_sha256_hex(&expected_weight_sha256) {
            return Err(ProxyError::Config(
                "expected_weight_sha256 must be 64 lowercase hex characters",
            ));
        }
        let parsed_url = parse_https_url(&config.url, "")?;
        let base_path = parsed_url.path.trim_end_matches('/').to_owned();
        validate_url_path(&base_path)?;
        let pin_spki = parse_spki_pin(&config.pin_spki_sha256)?;
        let client_config = build_tls13_client_config(&config.ca_cert_pem, config.require_fips)?;
        let has_provided_keypair = kms_hpke.is_some();
        Ok(Self {
            lora: None,
            config,
            parsed_url,
            base_path,
            pin_spki,
            client_config,
            expected_weight_sha256,
            bundle_builder: Arc::from(bundle_builder),
            provided_keypair: Mutex::new(kms_hpke),
            has_provided_keypair,
        })
    }

    /// Executes the KMS challenge-response exchange on a dedicated single-threaded Tokio
    /// runtime with a bounded join and returns the 32-byte DEK in [`SecretBytes`].
    ///
    /// Keeps `kms_hpke` private key strictly owned by this calling frame so it is always
    /// dropped and zeroized before returning, even if the worker thread stalls or times out.
    fn load_dek_secret_bytes(&self) -> Result<SecretBytes, CryptoError> {
        let kms_hpke = if self.has_provided_keypair {
            let mut guard = self
                .provided_keypair
                .lock()
                .map_err(|_| CryptoError::Io("KMS keypair lock poisoned".to_string()))?;
            guard
                .take()
                .ok_or(CryptoError::Hpke("KMS HPKE keypair already consumed"))?
        } else {
            RecipientKeypair::generate()?
        };

        let kms_hpke_pub = *kms_hpke.public_key();
        let parsed_url = self.parsed_url.clone();
        let base_path = self.base_path.clone();
        let client_config = Arc::clone(&self.client_config);
        let pin_spki = self.pin_spki;
        let timeout_dur = self.config.timeout;
        let expected_weight_sha256 = self.expected_weight_sha256.clone();
        let lora = self.lora.clone();
        let bundle_builder = Arc::clone(&self.bundle_builder);

        let (tx, rx) = mpsc::sync_channel::<Result<KmsReleaseArtifacts, CryptoError>>(1);
        let handle = std::thread::Builder::new()
            .name("ballast-kms-dek".to_string())
            .spawn(move || {
                let res = run_kms_exchange_on_thread(
                    &parsed_url,
                    &base_path,
                    client_config,
                    &pin_spki,
                    timeout_dur,
                    &expected_weight_sha256,
                    lora.as_ref(),
                    kms_hpke_pub,
                    bundle_builder,
                );
                let _ = tx.send(res);
            })
            .map_err(|_| CryptoError::Io("failed to spawn KMS thread".to_string()))?;

        let join_deadline = timeout_dur.saturating_add(Duration::from_secs(1));
        let artifacts = if let Ok(result) = rx.recv_timeout(join_deadline) {
            let _ = handle.join();
            result?
        } else {
            // Drop and zeroize kms_hpke immediately on timeout before returning.
            drop(kms_hpke);
            return Err(CryptoError::Io("KMS key exchange timed out".to_string()));
        };

        let secret = decrypt_release_dek(
            &artifacts.challenge,
            &artifacts.release_resp,
            &self.expected_weight_sha256,
            &kms_hpke,
            &artifacts.bundle_payload_sha512,
            self.lora.as_ref(),
        );
        drop(kms_hpke);
        secret
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct LoraBinding {
    pub adapter_id: String,
    pub archive_sha256: String,
    pub tee_policy_sha256: String,
}

struct KmsReleaseArtifacts {
    challenge: KmsChallengeResponseV1,
    bundle_payload_sha512: [u8; 64],
    release_resp: WeightKeyReleaseResponseV1,
}

impl WeightKeyProvider for HttpAttestedKeyProvider {
    fn load_dek(&self) -> ballast_crypto::Result<WeightDek> {
        let secret = self.load_dek_secret_bytes()?;
        WeightDek::from_slice(secret.as_slice())
    }
}

#[allow(clippy::too_many_arguments)]
fn run_kms_exchange_on_thread(
    parsed_url: &ParsedHttpsUrl,
    base_path: &str,
    client_config: Arc<ClientConfig>,
    pin_spki: &[u8; 32],
    timeout_dur: Duration,
    expected_weight_sha256: &str,
    lora: Option<&LoraBinding>,
    kms_hpke_pub: VerifiedHpkeKey,
    bundle_builder: Arc<BootstrapBundleFn>,
) -> Result<KmsReleaseArtifacts, CryptoError> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|_| CryptoError::Io("failed to build KMS Tokio runtime".to_string()))?;

    rt.block_on(async {
        tokio::time::timeout(
            timeout_dur,
            exchange_kms_dek(
                parsed_url,
                base_path,
                client_config,
                pin_spki,
                expected_weight_sha256,
                lora,
                kms_hpke_pub,
                bundle_builder,
            ),
        )
        .await
        .map_err(|_| CryptoError::Io("KMS request timed out".to_string()))?
    })
}

#[allow(clippy::too_many_arguments)]
async fn exchange_kms_dek(
    parsed_url: &ParsedHttpsUrl,
    base_path: &str,
    client_config: Arc<ClientConfig>,
    pin_spki: &[u8; 32],
    expected_weight_sha256: &str,
    lora: Option<&LoraBinding>,
    kms_hpke_pub: VerifiedHpkeKey,
    bundle_builder: Arc<BootstrapBundleFn>,
) -> Result<KmsReleaseArtifacts, CryptoError> {
    let tcp = TcpStream::connect((parsed_url.host.as_str(), parsed_url.port))
        .await
        .map_err(|_| TlsConnectError::Connect.into_crypto_error())?;
    exchange_kms_dek_on_stream(
        tcp,
        parsed_url,
        base_path,
        client_config,
        pin_spki,
        expected_weight_sha256,
        lora,
        kms_hpke_pub,
        bundle_builder,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn exchange_kms_dek_on_stream<S>(
    stream: S,
    parsed_url: &ParsedHttpsUrl,
    base_path: &str,
    client_config: Arc<ClientConfig>,
    pin_spki: &[u8; 32],
    expected_weight_sha256: &str,
    lora: Option<&LoraBinding>,
    kms_hpke_pub: VerifiedHpkeKey,
    bundle_builder: Arc<BootstrapBundleFn>,
) -> Result<KmsReleaseArtifacts, CryptoError>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let tls_stream = tls13_handshake_pinned(
        stream,
        parsed_url.server_name.clone(),
        client_config,
        Some(pin_spki),
    )
    .await
    .map_err(TlsConnectError::into_crypto_error)?;

    let io = TokioIo::new(tls_stream);
    let (mut sender, conn) = http1::handshake::<_, Full<Bytes>>(io)
        .await
        .map_err(|_| CryptoError::Io("KMS HTTP/1.1 handshake failed".to_string()))?;
    let _conn_guard = AbortOnDrop(tokio::spawn(async move {
        let _ = conn.await;
    }));

    exchange_kms_steps(
        &mut sender,
        parsed_url,
        base_path,
        expected_weight_sha256,
        lora,
        kms_hpke_pub,
        bundle_builder,
    )
    .await
}

async fn exchange_kms_steps(
    sender: &mut http1::SendRequest<Full<Bytes>>,
    parsed_url: &ParsedHttpsUrl,
    base_path: &str,
    expected_weight_sha256: &str,
    lora: Option<&LoraBinding>,
    kms_hpke_pub: VerifiedHpkeKey,
    bundle_builder: Arc<BootstrapBundleFn>,
) -> Result<KmsReleaseArtifacts, CryptoError> {
    // Step 1: GET <base_path>/v1/kms/challenge on the verified TLS 1.3 connection.
    let challenge = fetch_kms_challenge(sender, parsed_url, base_path).await?;

    // Step 2: Build KmsBootstrapPinned attestation bundle on blocking pool so timeout fires cleanly.
    let nonce_for_builder = challenge.challenge_nonce_hex.clone();
    let bundle =
        tokio::task::spawn_blocking(move || bundle_builder(&nonce_for_builder, &kms_hpke_pub))
            .await
            .map_err(|_| CryptoError::Schema("bootstrap attestation failed".to_string()))?
            .map_err(|_| CryptoError::Schema("bootstrap attestation failed".to_string()))?;
    verify_bootstrap_bundle(
        &bundle,
        &challenge.challenge_nonce_hex,
        expected_weight_sha256,
        &kms_hpke_pub,
    )?;

    // Step 3: POST <base_path>/v1/kms/release on the SAME TLS 1.3 connection.
    let release_req = WeightKeyReleaseRequestV1 {
        schema_version: KMS_DEK_RELEASE_SCHEMA_VERSION.to_string(),
        key_id: challenge.key_id.clone(),
        expected_weight_sha256: expected_weight_sha256.to_string(),
        attestation_bundle: bundle,
    };
    release_req
        .validate()
        .map_err(|_| CryptoError::Schema("invalid KMS release request".to_string()))?;
    let signing_bytes = release_req
        .attestation_bundle
        .payload()
        .signing_bytes()
        .map_err(|_| CryptoError::Schema("invalid KMS release request".to_string()))?;
    let bundle_payload_sha512 = sha512_chunks(&[&signing_bytes]);
    let req_json = if let Some(binding) = lora {
        #[derive(serde::Serialize)]
        struct AdapterRelease<'a> {
            #[serde(flatten)]
            request: &'a WeightKeyReleaseRequestV1,
            #[serde(flatten)]
            binding: &'a LoraBinding,
        }
        serde_json::to_vec(&AdapterRelease {
            request: &release_req,
            binding,
        })
    } else {
        serde_json::to_vec(&release_req)
    }
    .map_err(|_| CryptoError::Schema("invalid KMS release request".to_string()))?;

    let release_resp = post_kms_release(
        sender,
        parsed_url,
        base_path,
        challenge.expires_at_unix,
        req_json,
    )
    .await?;

    Ok(KmsReleaseArtifacts {
        challenge,
        bundle_payload_sha512,
        release_resp,
    })
}

async fn fetch_kms_challenge(
    sender: &mut http1::SendRequest<Full<Bytes>>,
    parsed_url: &ParsedHttpsUrl,
    base_path: &str,
) -> Result<KmsChallengeResponseV1, CryptoError> {
    let challenge_uri = format!("{base_path}/v1/kms/challenge");
    sender
        .ready()
        .await
        .map_err(|_| CryptoError::Io("KMS connection closed before challenge".to_string()))?;
    let challenge_req = Request::builder()
        .method(Method::GET)
        .uri(&challenge_uri)
        .header(header::HOST, &parsed_url.host_header)
        .header(header::ACCEPT, "application/json")
        .header(header::CONNECTION, "keep-alive")
        .body(Full::new(Bytes::new()))
        .map_err(|_| CryptoError::Io("failed to construct KMS challenge request".to_string()))?;
    let challenge_resp = sender
        .send_request(challenge_req)
        .await
        .map_err(|_| CryptoError::Io("KMS challenge request failed".to_string()))?;
    if challenge_resp.status() != StatusCode::OK {
        return Err(CryptoError::Io(format!(
            "KMS challenge returned HTTP {}",
            challenge_resp.status().as_u16()
        )));
    }
    let challenge_bytes = Limited::new(challenge_resp.into_body(), MAX_TLS_CLIENT_RESPONSE_BYTES)
        .collect()
        .await
        .map_err(|_| CryptoError::Io("KMS challenge response exceeded 64 KiB cap".to_string()))?
        .to_bytes();

    let challenge: KmsChallengeResponseV1 = parse_json_no_duplicate_keys(&challenge_bytes)
        .map_err(|_| CryptoError::Schema("invalid KMS challenge response".to_string()))?;
    challenge
        .validate()
        .map_err(|_| CryptoError::Schema("invalid KMS challenge response".to_string()))?;
    validate_challenge_expiry(challenge.expires_at_unix)?;
    Ok(challenge)
}

async fn post_kms_release(
    sender: &mut http1::SendRequest<Full<Bytes>>,
    parsed_url: &ParsedHttpsUrl,
    base_path: &str,
    expires_at_unix: u64,
    req_json: Vec<u8>,
) -> Result<WeightKeyReleaseResponseV1, CryptoError> {
    let release_uri = format!("{base_path}/v1/kms/release");
    let ready_budget = challenge_remaining_duration(expires_at_unix)?;
    tokio::time::timeout(ready_budget, sender.ready())
        .await
        .map_err(|_| CryptoError::Schema("KMS challenge expired before release".to_string()))?
        .map_err(|_| CryptoError::Io("KMS connection closed before release".to_string()))?;
    let post_req = Request::builder()
        .method(Method::POST)
        .uri(&release_uri)
        .header(header::HOST, &parsed_url.host_header)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::ACCEPT, "application/json")
        .header(header::CONNECTION, "close")
        .body(Full::new(Bytes::from(req_json)))
        .map_err(|_| CryptoError::Io("failed to construct KMS release request".to_string()))?;
    validate_challenge_expiry(expires_at_unix)?;
    let release_http_resp = sender
        .send_request(post_req)
        .await
        .map_err(|_| CryptoError::Io("KMS release request failed".to_string()))?;
    if release_http_resp.status() != StatusCode::OK {
        return Err(CryptoError::Io(format!(
            "KMS release returned HTTP {}",
            release_http_resp.status().as_u16()
        )));
    }
    let release_bytes = Limited::new(release_http_resp.into_body(), MAX_TLS_CLIENT_RESPONSE_BYTES)
        .collect()
        .await
        .map_err(|_| CryptoError::Io("KMS release response exceeded 64 KiB cap".to_string()))?
        .to_bytes();

    let release_resp: WeightKeyReleaseResponseV1 = parse_json_no_duplicate_keys(&release_bytes)
        .map_err(|_| CryptoError::Schema("invalid KMS release response".to_string()))?;
    release_resp
        .validate()
        .map_err(|_| CryptoError::Schema("invalid KMS release response".to_string()))?;
    Ok(release_resp)
}

fn decrypt_release_dek(
    challenge: &KmsChallengeResponseV1,
    release_resp: &WeightKeyReleaseResponseV1,
    expected_weight_sha256: &str,
    kms_hpke: &RecipientKeypair,
    bundle_payload_sha512: &[u8; 64],
    lora: Option<&LoraBinding>,
) -> Result<SecretBytes, CryptoError> {
    if !constant_time_eq(release_resp.key_id.as_bytes(), challenge.key_id.as_bytes()) {
        return Err(CryptoError::Schema(
            "KMS release response key_id does not match challenge key_id".to_string(),
        ));
    }

    let enc = STANDARD
        .decode(&release_resp.enc_base64)
        .map_err(|_| CryptoError::Base64("enc_base64"))?;
    let ciphertext = Zeroizing::new(
        STANDARD
            .decode(&release_resp.ciphertext_base64)
            .map_err(|_| CryptoError::Base64("ciphertext_base64"))?,
    );
    let info = build_kms_dek_info(&challenge.key_id);
    let aad = if let Some(binding) = lora {
        ballast_core::schema::build_kms_lora_dek_aad(
            &challenge.challenge_nonce_hex,
            bundle_payload_sha512,
            &binding.tee_policy_sha256,
            &binding.adapter_id,
            &binding.archive_sha256,
            expected_weight_sha256,
        )
    } else {
        build_kms_dek_aad(
            &challenge.key_id,
            expected_weight_sha256,
            &challenge.challenge_nonce_hex,
            &kms_hpke.public_key().public_key_bytes(),
            bundle_payload_sha512,
        )
    }
    .map_err(|_| CryptoError::Schema("invalid KMS release AAD".to_string()))?;

    let mut plaintext = open_once(kms_hpke.secret(), &enc, &info, &aad, &ciphertext)?;
    if plaintext.len() != 32 {
        return Err(CryptoError::WeightKeyFile("DEK must be exactly 32 bytes"));
    }
    Ok(SecretBytes::new(std::mem::take(&mut *plaintext)))
}

fn challenge_remaining_duration(expires_at_unix: u64) -> Result<Duration, CryptoError> {
    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .map_err(|_| CryptoError::Io("system clock is before the Unix epoch".to_string()))?;
    if expires_at_unix <= now_unix
        || expires_at_unix > now_unix.saturating_add(MAX_CHALLENGE_TTL_SECS)
    {
        return Err(CryptoError::Schema(
            "KMS challenge expires_at_unix is expired or exceeds 300s TTL".to_string(),
        ));
    }
    Ok(Duration::from_secs(
        expires_at_unix.saturating_sub(now_unix),
    ))
}

fn validate_challenge_expiry(expires_at_unix: u64) -> Result<(), CryptoError> {
    let _ = challenge_remaining_duration(expires_at_unix)?;
    Ok(())
}

fn verify_bootstrap_bundle(
    bundle: &AttestationBundleV1,
    expected_nonce: &str,
    expected_weight_sha256: &str,
    kms_hpke_pub: &VerifiedHpkeKey,
) -> Result<(), CryptoError> {
    if bundle.weight_verification != WeightVerificationMode::KmsBootstrapPinned {
        return Err(CryptoError::Schema(
            "KMS bootstrap bundle must use WeightVerificationMode::KmsBootstrapPinned".to_string(),
        ));
    }
    if bundle.nonce != expected_nonce {
        return Err(CryptoError::Schema(
            "bootstrap bundle nonce does not match KMS challenge".to_string(),
        ));
    }
    if bundle.model_manifest_sha256 != expected_weight_sha256 {
        return Err(CryptoError::Schema(
            "bootstrap bundle model_manifest_sha256 does not match expected_weight_sha256"
                .to_string(),
        ));
    }
    let expected_b64 = kms_hpke_pub.public_key_base64();
    if bundle.hpke_public_key_base64.as_deref() != Some(expected_b64.as_str()) {
        return Err(CryptoError::Schema(
            "bootstrap bundle hpke_public_key_base64 does not match KMS HPKE key".to_string(),
        ));
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// Shared hardened TLS 1.3 + HTTPS URL + PEM helpers (reused by `crate::export`)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedHttpsUrl {
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) path: String,
    pub(crate) host_header: String,
    pub(crate) server_name: ServerName<'static>,
}

pub(crate) fn parse_https_url(raw: &str, default_path: &str) -> Result<ParsedHttpsUrl, ProxyError> {
    let rest = raw
        .strip_prefix("https://")
        .ok_or(ProxyError::Config("endpoint URL must use https:// scheme"))?;
    if rest.is_empty() {
        return Err(ProxyError::Config("endpoint URL is missing host"));
    }
    if rest
        .bytes()
        .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return Err(ProxyError::Config(
            "endpoint URL must not contain whitespace or control characters",
        ));
    }
    if rest.contains('#') {
        return Err(ProxyError::Config("endpoint URL fragments are not allowed"));
    }
    if rest.contains('?') {
        return Err(ProxyError::Config(
            "endpoint URL query strings are not allowed",
        ));
    }

    let (authority, path) = match rest.split_once('/') {
        Some((auth, tail)) => (auth, format!("/{tail}")),
        None => (rest, default_path.to_owned()),
    };
    if authority.is_empty() {
        return Err(ProxyError::Config("endpoint URL is missing host"));
    }
    if authority.contains('@') {
        return Err(ProxyError::Config(
            "userinfo is not allowed in endpoint URL",
        ));
    }

    let (host, port) = parse_authority(authority)?;
    let server_name = ServerName::try_from(host.clone())
        .map_err(|_| ProxyError::Config("invalid TLS server name in endpoint URL"))?;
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
        server_name,
    })
}

pub(crate) fn validate_url_path(path: &str) -> Result<(), ProxyError> {
    if path.contains('\\') || path.split('/').any(|seg| seg == "." || seg == "..") {
        return Err(ProxyError::Config("invalid path segment in endpoint URL"));
    }
    Ok(())
}

fn parse_authority(authority: &str) -> Result<(String, u16), ProxyError> {
    if let Some(after_open) = authority.strip_prefix('[') {
        let (ipv6_host, suffix) = after_open
            .split_once(']')
            .ok_or(ProxyError::Config("unclosed IPv6 literal in endpoint URL"))?;
        if ipv6_host.is_empty() {
            return Err(ProxyError::Config("empty IPv6 host in endpoint URL"));
        }
        let port = if suffix.is_empty() {
            443
        } else if let Some(port_str) = suffix.strip_prefix(':') {
            parse_port(port_str)?
        } else {
            return Err(ProxyError::Config(
                "invalid characters after IPv6 literal in endpoint URL",
            ));
        };
        return Ok((ipv6_host.to_owned(), port));
    }

    match authority.split_once(':') {
        Some((host, port_str)) => {
            if host.is_empty() {
                return Err(ProxyError::Config("empty host in endpoint URL"));
            }
            if port_str.contains(':') {
                return Err(ProxyError::Config(
                    "IPv6 literal must be bracketed in endpoint URL",
                ));
            }
            Ok((host.to_owned(), parse_port(port_str)?))
        }
        None => Ok((authority.to_owned(), 443)),
    }
}

fn parse_port(port_str: &str) -> Result<u16, ProxyError> {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ProxyError::Config("invalid port in endpoint URL"));
    }
    let port = port_str
        .parse::<u16>()
        .map_err(|_| ProxyError::Config("port out of range in endpoint URL"))?;
    if port == 0 {
        return Err(ProxyError::Config("port must be non-zero in endpoint URL"));
    }
    Ok(port)
}

pub(crate) fn parse_pem_certificates(
    pem: &[u8],
) -> Result<Vec<CertificateDer<'static>>, ProxyError> {
    const BEGIN: &str = "-----BEGIN CERTIFICATE-----";
    const END: &str = "-----END CERTIFICATE-----";

    if pem.is_empty() {
        return Err(ProxyError::Config("CA certificate PEM must not be empty"));
    }
    if pem.len() > MAX_CA_PEM_BYTES {
        return Err(ProxyError::Config("CA certificate PEM exceeds 1 MiB cap"));
    }
    let text = std::str::from_utf8(pem)
        .map_err(|_| ProxyError::Config("CA certificate PEM must be valid UTF-8"))?;

    let mut certs = Vec::new();
    let mut in_block = false;
    let mut b64 = String::new();

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line == BEGIN {
            if in_block {
                return Err(ProxyError::Config("nested certificate block in CA PEM"));
            }
            in_block = true;
            b64.clear();
        } else if line == END {
            if !in_block {
                return Err(ProxyError::Config(
                    "unexpected certificate end marker in CA PEM",
                ));
            }
            in_block = false;
            if certs.len() >= MAX_CA_CERTS {
                return Err(ProxyError::Config("too many certificates in CA PEM"));
            }
            let der = STANDARD
                .decode(&b64)
                .map_err(|_| ProxyError::Config("malformed base64 in CA certificate PEM"))?;
            if der.is_empty() {
                return Err(ProxyError::Config("empty certificate in CA PEM"));
            }
            certs.push(CertificateDer::from(der));
            b64.clear();
        } else if in_block {
            b64.push_str(line);
        }
    }

    if in_block {
        return Err(ProxyError::Config("unclosed certificate block in CA PEM"));
    }
    if certs.is_empty() {
        return Err(ProxyError::Config("no CA certificate found in PEM"));
    }
    Ok(certs)
}

pub(crate) fn parse_spki_pin(pin: &str) -> Result<[u8; 32], ProxyError> {
    if !is_valid_sha256_hex(pin) {
        return Err(ProxyError::Config(
            "pin_spki_sha256 must be 64 lowercase hex characters",
        ));
    }
    let decoded = hex::decode(pin)
        .map_err(|_| ProxyError::Config("pin_spki_sha256 must be 64 lowercase hex characters"))?;
    <[u8; 32]>::try_from(decoded.as_slice())
        .map_err(|_| ProxyError::Config("pin_spki_sha256 must decode to 32 bytes"))
}

pub(crate) struct AbortOnDrop(pub(crate) tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

pub(crate) fn build_tls13_client_config(
    ca_cert_pem: &[u8],
    require_fips: bool,
) -> Result<Arc<ClientConfig>, ProxyError> {
    let certs = parse_pem_certificates(ca_cert_pem)?;
    let mut roots = RootCertStore::empty();
    for cert in certs {
        roots
            .add(cert)
            .map_err(|_| ProxyError::Config("rejected CA certificate in PEM"))?;
    }
    let provider = Arc::new(tokio_rustls::rustls::crypto::aws_lc_rs::default_provider());
    let mut config = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&tokio_rustls::rustls::version::TLS13])
        .map_err(|_| ProxyError::Config("TLS 1.3 client configuration failed"))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    config.resumption = tokio_rustls::rustls::client::Resumption::disabled();
    if require_fips && !config.fips() {
        return Err(ProxyError::Crypto(CryptoError::FipsNotActive));
    }
    Ok(Arc::new(config))
}

#[derive(Debug)]
pub(crate) enum TlsConnectError {
    Connect,
    TlsHandshake,
    MissingPeerCert,
    InvalidPeerCert,
    SpkiPinMismatch,
}

impl TlsConnectError {
    pub(crate) const fn label(&self) -> &'static str {
        match self {
            Self::Connect => "connect_failed",
            Self::TlsHandshake => "tls_handshake_failed",
            Self::MissingPeerCert => "missing_peer_certificate",
            Self::InvalidPeerCert => "invalid_peer_certificate",
            Self::SpkiPinMismatch => "spki_pin_mismatch",
        }
    }

    fn into_crypto_error(self) -> CryptoError {
        match self {
            Self::Connect => CryptoError::Io("KMS TCP connection failed".to_string()),
            Self::TlsHandshake => {
                CryptoError::TlsConfig("KMS TLS 1.3 handshake failed".to_string())
            }
            Self::MissingPeerCert => {
                CryptoError::Certificate("KMS server presented no leaf certificate".to_string())
            }
            Self::InvalidPeerCert => {
                CryptoError::Certificate("KMS peer certificate SPKI parsing failed".to_string())
            }
            Self::SpkiPinMismatch => {
                CryptoError::Certificate("KMS leaf SPKI pin mismatch".to_string())
            }
        }
    }
}

pub(crate) async fn tls13_handshake_pinned<S>(
    stream: S,
    server_name: ServerName<'static>,
    client_config: Arc<ClientConfig>,
    pin_spki_sha256: Option<&[u8; 32]>,
) -> Result<TlsStream<S>, TlsConnectError>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let connector = TlsConnector::from(client_config);
    let tls_stream = connector
        .connect(server_name, stream)
        .await
        .map_err(|_| TlsConnectError::TlsHandshake)?;

    let live_spki_bytes = {
        let (_, session) = tls_stream.get_ref();
        let peer_certs = session
            .peer_certificates()
            .ok_or(TlsConnectError::MissingPeerCert)?;
        let leaf = peer_certs.first().ok_or(TlsConnectError::MissingPeerCert)?;
        let hex_digest = compute_spki_sha256_from_der(leaf.as_ref())
            .map_err(|_| TlsConnectError::InvalidPeerCert)?;
        let decoded = hex::decode(hex_digest).map_err(|_| TlsConnectError::InvalidPeerCert)?;
        <[u8; 32]>::try_from(decoded.as_slice()).map_err(|_| TlsConnectError::InvalidPeerCert)?
    };
    if let Some(pin) = pin_spki_sha256 {
        if !constant_time_eq(&live_spki_bytes, pin) {
            return Err(TlsConnectError::SpkiPinMismatch);
        }
    }
    Ok(tls_stream)
}

pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    ballast_crypto::constant_time_eq(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ballast_core::schema::{
        AttestationBundlePayloadV1, ATTESTATION_SCHEMA_VERSION, KMS_CHALLENGE_SCHEMA_VERSION,
    };
    use ballast_core::AssuranceTier;
    use ballast_crypto::hpke::seal_once;
    use ballast_crypto::receipt::{sign_attestation, Ed25519Keypair};
    use ballast_crypto::sealed_weights::{seal_weights_dir, FileWeightKeyProvider};
    use ballast_crypto::tls::build_tls_server_config;
    use hyper::body::Incoming;
    use hyper::service::service_fn;
    use hyper::Response;
    use std::error::Error;
    use std::net::SocketAddr;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Poll};
    use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
    use tokio::net::TcpListener;
    use tokio_rustls::TlsAcceptor;

    const CA_PEM: &[u8] = include_bytes!("../../ballast-crypto/tests/fixtures/test-ca-cert.pem");
    const LEAF_PEM: &[u8] =
        include_bytes!("../../ballast-crypto/tests/fixtures/test-leaf-cert.pem");
    const LEAF_KEY_PEM: &[u8] =
        include_bytes!("../../ballast-crypto/tests/fixtures/test-leaf-key.pem");
    const LEAF_SPKI_SHA256: &str =
        "8b3d82147e3072feb733bcf14273f6534b70d1a52e6ea17d8e27f7b7df52f52d";
    const WRONG_SPKI_SHA256: &str =
        "0000000000000000000000000000000000000000000000000000000000000000";

    #[test]
    fn lora_release_rejects_base_and_swapped_adapter_aad() -> Result<(), Box<dyn Error>> {
        let kp = RecipientKeypair::generate()?;
        let challenge = KmsChallengeResponseV1 {
            schema_version: KMS_CHALLENGE_SCHEMA_VERSION.into(),
            challenge_nonce_hex: hex64('1'),
            key_id: "key".into(),
            expires_at_unix: now_unix_secs()?.saturating_add(60),
        };
        let binding = LoraBinding {
            adapter_id: "adapter".into(),
            archive_sha256: hex64('a'),
            tee_policy_sha256: hex64('b'),
        };
        let weights = hex64('c');
        let payload = [4; 64];
        let aad = ballast_core::schema::build_kms_lora_dek_aad(
            &challenge.challenge_nonce_hex,
            &payload,
            &binding.tee_policy_sha256,
            &binding.adapter_id,
            &binding.archive_sha256,
            &weights,
        )?;
        let info = build_kms_dek_info(&challenge.key_id);
        let (enc, ct) = seal_once(&kp.public_key().public_key_bytes(), &info, &aad, &[7; 32])?;
        let reply = WeightKeyReleaseResponseV1 {
            schema_version: KMS_DEK_RELEASE_SCHEMA_VERSION.into(),
            key_id: challenge.key_id.clone(),
            enc_base64: STANDARD.encode(enc),
            ciphertext_base64: STANDARD.encode(ct),
        };
        let decrypt = |ctx| decrypt_release_dek(&challenge, &reply, &weights, &kp, &payload, ctx);
        assert!(decrypt(Some(&binding)).is_ok());
        assert!(decrypt(None).is_err());
        let other = LoraBinding {
            adapter_id: "other".into(),
            ..binding.clone()
        };
        assert!(decrypt(Some(&other)).is_err());
        Ok(())
    }
    fn hex64(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn now_unix_secs() -> Result<u64, Box<dyn Error>> {
        Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
    }

    fn sample_bootstrap_bundle(
        nonce: &str,
        hpke_key: &VerifiedHpkeKey,
        expected_weight_sha256: &str,
        mode: WeightVerificationMode,
    ) -> Result<AttestationBundleV1, String> {
        let signer = Ed25519Keypair::generate().map_err(|e| e.to_string())?;
        let payload = AttestationBundlePayloadV1 {
            schema_version: ATTESTATION_SCHEMA_VERSION.to_string(),
            assurance_tier: AssuranceTier::ConfidentialCpu,
            hardware_tee: "tdx".to_string(),
            fips_mode: true,
            weight_verification: mode,
            model_id: "test-model".to_string(),
            image_digest: None,
            model_manifest_sha256: expected_weight_sha256.to_string(),
            tls_spki_sha256: LEAF_SPKI_SHA256.to_string(),
            mldsa87_verifying_key_base64: None,
            mlkem1024_public_key_base64: None,
            pq_hpke_public_key_base64: None,
            hpke_public_key_base64: Some(hpke_key.public_key_base64()),
            receipt_verifying_key_base64: signer.verifying_key_base64(),
            nonce: nonce.to_string(),
            issued_at_unix: 1_765_200_000,
            tee_quote_base64: Some("QUFBQQ==".to_string()),
            gpu_attestation: None,
            additional_gpu_attestations: None,
            lora_adapters: Vec::new(),
        };
        let sig = sign_attestation(&signer, &payload).map_err(|e| e.to_string())?;
        Ok(payload.into_signed(sig))
    }

    #[test]
    fn config_validation_rejects_non_https_bad_urls_ca_pin_and_zero_timeout() {
        let base = KmsConfig::new(
            "https://localhost:8443".to_string(),
            CA_PEM.to_vec(),
            LEAF_SPKI_SHA256.to_string(),
            false,
        );
        assert!(base.validate().is_ok());

        for bad_url in [
            "http://localhost:8443",
            "localhost:8443",
            "https://",
            "https://user@localhost:8443",
            "https://localhost:8443?foo=bar",
            "https://localhost:8443/#frag",
            "https://localhost:0",
            "https://localhost:8443/kms/../other",
            "https://localhost:8443/bad space",
        ] {
            let mut cfg = base.clone();
            cfg.url = bad_url.to_string();
            assert!(cfg.validate().is_err(), "expected URL rejection: {bad_url}");
        }

        let mut empty_ca = base.clone();
        empty_ca.ca_cert_pem = Vec::new();
        assert!(empty_ca.validate().is_err());

        let mut bad_pem = base.clone();
        bad_pem.ca_cert_pem = b"not a pem".to_vec();
        assert!(bad_pem.validate().is_err());

        let mut bad_pin = base.clone();
        bad_pin.pin_spki_sha256 = "ABC".to_string();
        assert!(bad_pin.validate().is_err());

        let mut zero_timeout = base.clone();
        zero_timeout.timeout = Duration::ZERO;
        assert!(zero_timeout.validate().is_err());

        #[cfg(not(feature = "fips"))]
        {
            let mut fips_cfg = base.clone();
            fips_cfg.require_fips = true;
            assert!(matches!(
                fips_cfg.validate(),
                Err(ProxyError::Crypto(CryptoError::FipsNotActive))
            ));
        }
        #[cfg(feature = "fips")]
        {
            let mut fips_cfg = base.clone();
            fips_cfg.require_fips = true;
            assert!(fips_cfg.validate().is_ok());
        }

        let dbg = format!("{base:?}");
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains("BEGIN CERTIFICATE"));
    }

    #[test]
    fn provider_validates_weight_digest_and_redacts_debug() -> Result<(), Box<dyn Error>> {
        let cfg = KmsConfig::new(
            "https://localhost:8443/tenant".to_string(),
            CA_PEM.to_vec(),
            LEAF_SPKI_SHA256.to_string(),
            false,
        );
        let weight_sha = hex64('a');
        assert!(HttpAttestedKeyProvider::new(
            cfg.clone(),
            "NOTHEX".to_string(),
            Box::new(|_, _| Err("unused".to_string())),
        )
        .is_err());

        let provider = HttpAttestedKeyProvider::new(
            cfg,
            weight_sha.clone(),
            Box::new(move |nonce, key| {
                sample_bootstrap_bundle(
                    nonce,
                    key,
                    &weight_sha,
                    WeightVerificationMode::KmsBootstrapPinned,
                )
            }),
        )?;
        let dbg = format!("{provider:?}");
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains("BEGIN CERTIFICATE"));
        Ok(())
    }

    struct CountingStream<S> {
        inner: S,
        bytes_read: Arc<AtomicUsize>,
    }

    impl<S: AsyncRead + Unpin> AsyncRead for CountingStream<S> {
        fn poll_read(
            mut self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &mut ReadBuf<'_>,
        ) -> Poll<std::io::Result<()>> {
            let before = buf.filled().len();
            let poll = Pin::new(&mut self.inner).poll_read(cx, buf);
            let after = buf.filled().len();
            let delta = after.saturating_sub(before);
            if delta > 0 {
                self.bytes_read.fetch_add(delta, Ordering::SeqCst);
            }
            poll
        }
    }

    impl<S: AsyncWrite + Unpin> AsyncWrite for CountingStream<S> {
        fn poll_write(
            mut self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<std::io::Result<usize>> {
            Pin::new(&mut self.inner).poll_write(cx, buf)
        }

        fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
            Pin::new(&mut self.inner).poll_flush(cx)
        }

        fn poll_shutdown(
            mut self: Pin<&mut Self>,
            cx: &mut Context<'_>,
        ) -> Poll<std::io::Result<()>> {
            Pin::new(&mut self.inner).poll_shutdown(cx)
        }
    }

    #[derive(Clone, Copy)]
    enum MockKmsBehavior {
        Valid,
        TamperAad,
        MismatchKeyId,
        ExpiredChallenge,
        DuplicateJsonKey,
        OversizedResponse,
        Redirect,
        SlowChallenge,
    }

    struct MockKmsMetrics {
        tls_connections: AtomicUsize,
        http_requests: AtomicUsize,
        decrypted_http_bytes: Arc<AtomicUsize>,
    }

    async fn spawn_mock_kms(
        behavior: MockKmsBehavior,
        dek_bytes: [u8; 32],
    ) -> Result<(SocketAddr, Arc<MockKmsMetrics>, tokio::task::JoinHandle<()>), Box<dyn Error>>
    {
        let tls_cfg = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let acceptor = TlsAcceptor::from(Arc::clone(tls_cfg.config()));
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;

        let metrics = Arc::new(MockKmsMetrics {
            tls_connections: AtomicUsize::new(0),
            http_requests: AtomicUsize::new(0),
            decrypted_http_bytes: Arc::new(AtomicUsize::new(0)),
        });
        let metrics_clone = Arc::clone(&metrics);

        let handle = tokio::spawn(async move {
            let challenge_nonce = "ab".repeat(32);
            let key_id = "weight-key-01".to_string();

            while let Ok((tcp, _)) = listener.accept().await {
                metrics_clone.tls_connections.fetch_add(1, Ordering::SeqCst);
                let acceptor = acceptor.clone();
                let metrics_conn = Arc::clone(&metrics_clone);
                let nonce = challenge_nonce.clone();
                let key_id = key_id.clone();

                tokio::spawn(async move {
                    let Ok(tls) = acceptor.accept(tcp).await else {
                        return;
                    };
                    let counted = CountingStream {
                        inner: tls,
                        bytes_read: Arc::clone(&metrics_conn.decrypted_http_bytes),
                    };
                    let io = TokioIo::new(counted);
                    let svc = service_fn(move |req: Request<Incoming>| {
                        handle_mock_kms_request(
                            req,
                            behavior,
                            dek_bytes,
                            nonce.clone(),
                            key_id.clone(),
                            Arc::clone(&metrics_conn),
                        )
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(io, svc)
                        .await;
                });
            }
        });

        Ok((addr, metrics, handle))
    }

    async fn handle_mock_kms_request(
        req: Request<Incoming>,
        behavior: MockKmsBehavior,
        dek_bytes: [u8; 32],
        nonce: String,
        key_id: String,
        metrics: Arc<MockKmsMetrics>,
    ) -> Result<Response<Full<Bytes>>, hyper::http::Error> {
        metrics.http_requests.fetch_add(1, Ordering::SeqCst);
        let path = req.uri().path().to_owned();
        let method = req.method().clone();

        if matches!(behavior, MockKmsBehavior::Redirect) {
            return Response::builder()
                .status(StatusCode::FOUND)
                .header(header::LOCATION, "https://evil.example/steal")
                .body(Full::new(Bytes::new()));
        }

        if method == Method::GET && path == "/kms/v1/kms/challenge" {
            return handle_mock_challenge(behavior, nonce, key_id).await;
        }

        if method == Method::POST && path == "/kms/v1/kms/release" {
            return handle_mock_release(req, behavior, dek_bytes, &nonce, &key_id).await;
        }

        Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(Full::new(Bytes::new()))
    }

    async fn handle_mock_challenge(
        behavior: MockKmsBehavior,
        nonce: String,
        key_id: String,
    ) -> Result<Response<Full<Bytes>>, hyper::http::Error> {
        if matches!(behavior, MockKmsBehavior::SlowChallenge) {
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        if matches!(behavior, MockKmsBehavior::OversizedResponse) {
            let big = vec![b'a'; MAX_TLS_CLIENT_RESPONSE_BYTES + 128];
            return Ok(Response::new(Full::new(Bytes::from(big))));
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        if matches!(behavior, MockKmsBehavior::DuplicateJsonKey) {
            let dup = format!(
                "{{\"schema_version\":\"{KMS_CHALLENGE_SCHEMA_VERSION}\",\"challenge_nonce_hex\":\"{nonce}\",\"key_id\":\"{key_id}\",\"key_id\":\"{key_id}\",\"expires_at_unix\":{}}}",
                now.saturating_add(60)
            );
            return Ok(Response::new(Full::new(Bytes::from(dup))));
        }
        let expires_at_unix = if matches!(behavior, MockKmsBehavior::ExpiredChallenge) {
            now.saturating_sub(5)
        } else {
            now.saturating_add(60)
        };
        let resp = KmsChallengeResponseV1 {
            schema_version: KMS_CHALLENGE_SCHEMA_VERSION.to_string(),
            challenge_nonce_hex: nonce,
            key_id,
            expires_at_unix,
        };
        let json = serde_json::to_vec(&resp).unwrap_or_default();
        Ok(Response::new(Full::new(Bytes::from(json))))
    }

    async fn handle_mock_release(
        req: Request<Incoming>,
        behavior: MockKmsBehavior,
        dek_bytes: [u8; 32],
        nonce: &str,
        key_id: &str,
    ) -> Result<Response<Full<Bytes>>, hyper::http::Error> {
        let Ok(body) = req.into_body().collect().await else {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::new()));
        };
        let Ok(parsed) =
            parse_json_no_duplicate_keys::<WeightKeyReleaseRequestV1>(&body.to_bytes())
        else {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::new()));
        };
        if parsed.validate().is_err()
            || parsed.attestation_bundle.nonce != nonce
            || parsed.key_id != key_id
        {
            return Response::builder()
                .status(StatusCode::FORBIDDEN)
                .body(Full::new(Bytes::new()));
        }
        let Some(hpke_b64) = parsed.attestation_bundle.hpke_public_key_base64.as_deref() else {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::new()));
        };
        let Ok(hpke_vec) = STANDARD.decode(hpke_b64) else {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::new()));
        };
        let Ok(hpke_pub) = <[u8; 32]>::try_from(hpke_vec.as_slice()) else {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::new()));
        };
        let Ok(signing_bytes) = parsed.attestation_bundle.payload().signing_bytes() else {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::new()));
        };
        let payload_sha512 = sha512_chunks(&[&signing_bytes]);
        let aad_weight_sha = if matches!(behavior, MockKmsBehavior::TamperAad) {
            hex64('f')
        } else {
            parsed.expected_weight_sha256.clone()
        };
        let info = build_kms_dek_info(&parsed.key_id);
        let Ok(aad) = build_kms_dek_aad(
            &parsed.key_id,
            &aad_weight_sha,
            &parsed.attestation_bundle.nonce,
            &hpke_pub,
            &payload_sha512,
        ) else {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Full::new(Bytes::new()));
        };
        let Ok((enc, ct)) = seal_once(&hpke_pub, &info, &aad, &dek_bytes) else {
            return Response::builder()
                .status(StatusCode::INTERNAL_SERVER_ERROR)
                .body(Full::new(Bytes::new()));
        };
        let resp_key_id = if matches!(behavior, MockKmsBehavior::MismatchKeyId) {
            "other-key-id".to_string()
        } else {
            parsed.key_id
        };
        let release_resp = WeightKeyReleaseResponseV1 {
            schema_version: KMS_DEK_RELEASE_SCHEMA_VERSION.to_string(),
            key_id: resp_key_id,
            enc_base64: STANDARD.encode(enc),
            ciphertext_base64: STANDARD.encode(ct),
        };
        let json = serde_json::to_vec(&release_resp).unwrap_or_default();
        Ok(Response::new(Full::new(Bytes::from(json))))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn happy_path_single_tls13_connection_decrypts_dek_and_works_inside_runtime(
    ) -> Result<(), Box<dyn Error>> {
        let dek = [0x5Au8; 32];
        let (addr, metrics, server) = spawn_mock_kms(MockKmsBehavior::Valid, dek).await?;
        let weight_sha = hex64('c');
        let w_clone = weight_sha.clone();

        let cfg = KmsConfig::new(
            format!("https://localhost:{}/kms/", addr.port()),
            CA_PEM.to_vec(),
            LEAF_SPKI_SHA256.to_string(),
            false,
        );
        let provider = HttpAttestedKeyProvider::new(
            cfg,
            weight_sha,
            Box::new(move |nonce, key| {
                sample_bootstrap_bundle(
                    nonce,
                    key,
                    &w_clone,
                    WeightVerificationMode::KmsBootstrapPinned,
                )
            }),
        )?;

        // Must be safely callable synchronously even inside an active Tokio runtime.
        let secret = provider.load_dek_secret_bytes()?;
        assert_eq!(secret.as_slice(), &dek);
        assert_eq!(metrics.tls_connections.load(Ordering::SeqCst), 1);
        assert_eq!(metrics.http_requests.load(Ordering::SeqCst), 2);

        // Also test WeightKeyProvider::load_dek() -> seal_weights_dir integration.
        let tmp = tempfile::tempdir()?;
        let src = tmp.path().join("weights");
        std::fs::create_dir(&src)?;
        std::fs::write(src.join("model.bin"), b"weights-bytes")?;
        let archive = tmp.path().join("weights.blstw");
        let manifest_hex = seal_weights_dir(&src, &archive, &provider)?;
        assert_eq!(manifest_hex.len(), 64);
        assert_eq!(metrics.tls_connections.load(Ordering::SeqCst), 2);
        assert_eq!(metrics.http_requests.load(Ordering::SeqCst), 4);

        // Also confirm seal_weights_dir with FileWeightKeyProvider works on a separate file.
        let dek_path = tmp.path().join("dek.bin");
        std::fs::write(&dek_path, dek)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&dek_path, std::fs::Permissions::from_mode(0o600))?;
        }
        let file_provider = FileWeightKeyProvider::new(dek_path);
        let archive2 = tmp.path().join("weights2.blstw");
        let manifest_hex2 = seal_weights_dir(&src, &archive2, &file_provider)?;
        assert_eq!(manifest_hex, manifest_hex2);

        server.abort();
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn wrong_spki_pin_receives_zero_http_bytes() -> Result<(), Box<dyn Error>> {
        let (addr, metrics, server) = spawn_mock_kms(MockKmsBehavior::Valid, [1u8; 32]).await?;
        let weight_sha = hex64('c');
        let w_clone = weight_sha.clone();
        let cfg = KmsConfig::new(
            format!("https://localhost:{}/kms", addr.port()),
            CA_PEM.to_vec(),
            WRONG_SPKI_SHA256.to_string(),
            false,
        );
        let provider = HttpAttestedKeyProvider::new(
            cfg,
            weight_sha,
            Box::new(move |nonce, key| {
                sample_bootstrap_bundle(
                    nonce,
                    key,
                    &w_clone,
                    WeightVerificationMode::KmsBootstrapPinned,
                )
            }),
        )?;

        let err = provider.load_dek().err();
        assert!(matches!(err, Some(CryptoError::Certificate(_))));
        assert_eq!(metrics.http_requests.load(Ordering::SeqCst), 0);
        assert_eq!(metrics.decrypted_http_bytes.load(Ordering::SeqCst), 0);

        server.abort();
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn tampered_aad_key_id_mismatch_expired_dup_oversize_redirect_and_timeout_fail_closed(
    ) -> Result<(), Box<dyn Error>> {
        let weight_sha = hex64('d');

        for (behavior, expected_max_requests) in [
            (MockKmsBehavior::TamperAad, 2usize),
            (MockKmsBehavior::MismatchKeyId, 2usize),
            (MockKmsBehavior::ExpiredChallenge, 1usize),
            (MockKmsBehavior::DuplicateJsonKey, 1usize),
            (MockKmsBehavior::OversizedResponse, 1usize),
            (MockKmsBehavior::Redirect, 1usize),
            (MockKmsBehavior::SlowChallenge, 1usize),
        ] {
            let (addr, metrics, server) = spawn_mock_kms(behavior, [9u8; 32]).await?;
            let mut cfg = KmsConfig::new(
                format!("https://localhost:{}/kms", addr.port()),
                CA_PEM.to_vec(),
                LEAF_SPKI_SHA256.to_string(),
                false,
            );
            if matches!(behavior, MockKmsBehavior::SlowChallenge) {
                cfg.timeout = Duration::from_millis(100);
            }
            let w_clone = weight_sha.clone();
            let provider = HttpAttestedKeyProvider::new(
                cfg,
                weight_sha.clone(),
                Box::new(move |nonce, key| {
                    sample_bootstrap_bundle(
                        nonce,
                        key,
                        &w_clone,
                        WeightVerificationMode::KmsBootstrapPinned,
                    )
                }),
            )?;

            let res = provider.load_dek();
            assert!(res.is_err());
            if matches!(behavior, MockKmsBehavior::TamperAad) {
                assert_eq!(res.err(), Some(CryptoError::HpkeOpen));
            }
            assert!(metrics.http_requests.load(Ordering::SeqCst) <= expected_max_requests);
            server.abort();
        }

        // Non-KmsBootstrapPinned bundle returned by builder must be rejected before POST.
        let (addr, metrics, server) = spawn_mock_kms(MockKmsBehavior::Valid, [9u8; 32]).await?;
        let cfg = KmsConfig::new(
            format!("https://localhost:{}/kms", addr.port()),
            CA_PEM.to_vec(),
            LEAF_SPKI_SHA256.to_string(),
            false,
        );
        let w_clone = weight_sha.clone();
        let provider = HttpAttestedKeyProvider::new(
            cfg,
            weight_sha,
            Box::new(move |nonce, key| {
                sample_bootstrap_bundle(
                    nonce,
                    key,
                    &w_clone,
                    WeightVerificationMode::RamOnlyUnsealed,
                )
            }),
        )?;
        assert!(provider.load_dek().is_err());
        assert_eq!(metrics.http_requests.load(Ordering::SeqCst), 1);
        server.abort();

        let _ = now_unix_secs()?;
        Ok(())
    }

    async fn run_duplex_kms_case(
        behavior: MockKmsBehavior,
        pin: &str,
        bundle_mode: WeightVerificationMode,
        dek_bytes: [u8; 32],
    ) -> Result<(Result<SecretBytes, CryptoError>, Arc<MockKmsMetrics>), Box<dyn Error>> {
        let tls_cfg = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let acceptor = TlsAcceptor::from(Arc::clone(tls_cfg.config()));
        let (client_stream, server_stream) = tokio::io::duplex(64 * 1024);

        let metrics = Arc::new(MockKmsMetrics {
            tls_connections: AtomicUsize::new(1),
            http_requests: AtomicUsize::new(0),
            decrypted_http_bytes: Arc::new(AtomicUsize::new(0)),
        });
        let metrics_srv = Arc::clone(&metrics);
        let server_task = tokio::spawn(async move {
            let Ok(tls) = acceptor.accept(server_stream).await else {
                return;
            };
            let counted = CountingStream {
                inner: tls,
                bytes_read: Arc::clone(&metrics_srv.decrypted_http_bytes),
            };
            let io = TokioIo::new(counted);
            let nonce = "ab".repeat(32);
            let key_id = "weight-key-01".to_string();
            let svc = service_fn(move |req: Request<Incoming>| {
                handle_mock_kms_request(
                    req,
                    behavior,
                    dek_bytes,
                    nonce.clone(),
                    key_id.clone(),
                    Arc::clone(&metrics_srv),
                )
            });
            let _ = hyper::server::conn::http1::Builder::new()
                .serve_connection(io, svc)
                .await;
        });

        let parsed = parse_https_url("https://localhost:8443/kms", "")?;
        let client_cfg = build_tls13_client_config(CA_PEM, false)?;
        let pin_bytes = parse_spki_pin(pin)?;
        let weight_sha = hex64('e');
        let w_clone = weight_sha.clone();
        let kms_hpke = RecipientKeypair::generate()?;
        let kms_hpke_pub = *kms_hpke.public_key();
        let builder: Arc<BootstrapBundleFn> =
            Arc::new(move |nonce: &str, key: &VerifiedHpkeKey| {
                sample_bootstrap_bundle(nonce, key, &w_clone, bundle_mode)
            });

        let timeout_dur = if matches!(behavior, MockKmsBehavior::SlowChallenge) {
            Duration::from_millis(100)
        } else {
            Duration::from_secs(5)
        };
        let res = tokio::time::timeout(
            timeout_dur,
            exchange_kms_dek_on_stream(
                client_stream,
                &parsed,
                "/kms",
                client_cfg,
                &pin_bytes,
                &weight_sha,
                None,
                kms_hpke_pub,
                builder,
            ),
        )
        .await
        .map_err(|_| CryptoError::Io("KMS request timed out".to_string()))
        .and_then(|inner| inner)
        .and_then(|artifacts| {
            decrypt_release_dek(
                &artifacts.challenge,
                &artifacts.release_resp,
                &weight_sha,
                &kms_hpke,
                &artifacts.bundle_payload_sha512,
                None,
            )
        });

        server_task.abort();
        Ok((res, metrics))
    }

    #[tokio::test]
    async fn stalled_bundle_builder_triggers_timeout_without_sending_post_and_zeroizes_key(
    ) -> Result<(), Box<dyn Error>> {
        let tls_cfg = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let acceptor = TlsAcceptor::from(Arc::clone(tls_cfg.config()));
        let (client_stream, server_stream) = tokio::io::duplex(64 * 1024);

        let metrics = Arc::new(MockKmsMetrics {
            tls_connections: AtomicUsize::new(1),
            http_requests: AtomicUsize::new(0),
            decrypted_http_bytes: Arc::new(AtomicUsize::new(0)),
        });
        let metrics_srv = Arc::clone(&metrics);
        let server_task = tokio::spawn(async move {
            let Ok(tls) = acceptor.accept(server_stream).await else {
                return;
            };
            let counted = CountingStream {
                inner: tls,
                bytes_read: Arc::clone(&metrics_srv.decrypted_http_bytes),
            };
            let io = TokioIo::new(counted);
            let nonce = "ab".repeat(32);
            let key_id = "weight-key-01".to_string();
            let svc = service_fn(move |req: Request<Incoming>| {
                handle_mock_kms_request(
                    req,
                    MockKmsBehavior::Valid,
                    [0x11u8; 32],
                    nonce.clone(),
                    key_id.clone(),
                    Arc::clone(&metrics_srv),
                )
            });
            let _ = hyper::server::conn::http1::Builder::new()
                .serve_connection(io, svc)
                .await;
        });

        let parsed = parse_https_url("https://localhost:8443/kms", "")?;
        let client_cfg = build_tls13_client_config(CA_PEM, false)?;
        let pin_bytes = parse_spki_pin(LEAF_SPKI_SHA256)?;
        let kms_hpke = RecipientKeypair::generate()?;
        let kms_hpke_pub = *kms_hpke.public_key();
        let stalled_builder: Arc<BootstrapBundleFn> = Arc::new(|_, _| {
            std::thread::sleep(Duration::from_millis(400));
            Err("stalled".to_string())
        });

        let started = std::time::Instant::now();
        let res = tokio::time::timeout(
            Duration::from_millis(80),
            exchange_kms_dek_on_stream(
                client_stream,
                &parsed,
                "/kms",
                client_cfg,
                &pin_bytes,
                &hex64('a'),
                None,
                kms_hpke_pub,
                stalled_builder,
            ),
        )
        .await;
        assert!(res.is_err());
        assert!(started.elapsed() < Duration::from_millis(250));
        // Only GET /v1/kms/challenge ran; POST /v1/kms/release was never sent.
        assert_eq!(metrics.http_requests.load(Ordering::SeqCst), 1);

        drop(kms_hpke);
        server_task.abort();
        Ok(())
    }

    #[tokio::test]
    async fn duplex_tls13_kms_protocol_covers_happy_and_all_failure_paths(
    ) -> Result<(), Box<dyn Error>> {
        let dek = [0x33u8; 32];

        // Happy path: single TLS 1.3 connection executes both GET challenge + POST release.
        let (res, metrics) = run_duplex_kms_case(
            MockKmsBehavior::Valid,
            LEAF_SPKI_SHA256,
            WeightVerificationMode::KmsBootstrapPinned,
            dek,
        )
        .await?;
        assert_eq!(res?.as_slice(), &dek);
        assert_eq!(metrics.http_requests.load(Ordering::SeqCst), 2);

        // Wrong SPKI pin: zero HTTP bytes written or decrypted.
        let (res, metrics) = run_duplex_kms_case(
            MockKmsBehavior::Valid,
            WRONG_SPKI_SHA256,
            WeightVerificationMode::KmsBootstrapPinned,
            dek,
        )
        .await?;
        assert!(matches!(res.err(), Some(CryptoError::Certificate(_))));
        assert_eq!(metrics.http_requests.load(Ordering::SeqCst), 0);
        assert_eq!(metrics.decrypted_http_bytes.load(Ordering::SeqCst), 0);

        // Tampered AAD -> HpkeOpen.
        let (res, metrics) = run_duplex_kms_case(
            MockKmsBehavior::TamperAad,
            LEAF_SPKI_SHA256,
            WeightVerificationMode::KmsBootstrapPinned,
            dek,
        )
        .await?;
        assert_eq!(res.err(), Some(CryptoError::HpkeOpen));
        assert_eq!(metrics.http_requests.load(Ordering::SeqCst), 2);

        // Mismatched key_id, expired challenge, duplicate key, oversize, redirect, timeout, wrong mode.
        for (behavior, mode, max_reqs) in [
            (
                MockKmsBehavior::MismatchKeyId,
                WeightVerificationMode::KmsBootstrapPinned,
                2usize,
            ),
            (
                MockKmsBehavior::ExpiredChallenge,
                WeightVerificationMode::KmsBootstrapPinned,
                1usize,
            ),
            (
                MockKmsBehavior::DuplicateJsonKey,
                WeightVerificationMode::KmsBootstrapPinned,
                1usize,
            ),
            (
                MockKmsBehavior::OversizedResponse,
                WeightVerificationMode::KmsBootstrapPinned,
                1usize,
            ),
            (
                MockKmsBehavior::Redirect,
                WeightVerificationMode::KmsBootstrapPinned,
                1usize,
            ),
            (
                MockKmsBehavior::SlowChallenge,
                WeightVerificationMode::KmsBootstrapPinned,
                1usize,
            ),
            (
                MockKmsBehavior::Valid,
                WeightVerificationMode::RamOnlyUnsealed,
                1usize,
            ),
        ] {
            let (res, metrics) = run_duplex_kms_case(behavior, LEAF_SPKI_SHA256, mode, dek).await?;
            assert!(res.is_err());
            assert!(metrics.http_requests.load(Ordering::SeqCst) <= max_reqs);
        }

        Ok(())
    }
}
