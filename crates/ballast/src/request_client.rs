// SPDX-License-Identifier: Apache-2.0

//! Fail-closed TLS 1.3 inference client (`ballast request` / `ballast chat`).
//!
//! Performs remote attestation verification first, connects over TLS 1.3 pinned
//! to the attested `tls_spki_sha256`, encrypts requests with RFC 9180 HPKE by
//! default, buffers and authenticates responses (single-shot or SSE streaming),
//! and verifies the signed `InferenceReceiptV1` before writing anything to stdout.

use crate::attest_client::{
    connect_with_policy, parse_https_url, read_file_capped, read_file_capped_zeroizing,
    read_reader_capped, wall_clock_unix, AttestClientError, AttestVerifyOptions, ParsedHttpsUrl,
    MAX_CLI_FILE_BYTES,
};
use crate::client_proxy::ZeroizingValue;
use ballast_attest::pcs::parse_rfc3339_utc;
use ballast_attest::verify::{parse_hardware_tee, parse_pem_certificates, RevocationPolicy};
use ballast_attest::{
    check_bundle_freshness, verify_quote_report_data, AttestError, OfflinePkiConfig,
    OfflinePkiQuoteVerifier,
};
use ballast_core::schema::{
    build_hpke_request_aad, build_hpke_request_aad_v2, build_hpke_response_aad,
    build_hpke_stream_aad_prefix, build_report_data_v2_transcript, parse_json_no_duplicate_keys,
    AttestationBundleV1, ChatCompletionRequestV1, ChatMessage, ChatMessageRole, CompletionPrompt,
    CompletionRequestV1, EmbeddingInput, EmbeddingRequestV1, HpkeRequestEnvelopeV1,
    HpkeResponseEnvelopeV1, HpkeStreamChunkV1, InferenceReceiptV1, OagsInferenceGrantV1,
    ReceiptOutcome, ResponsesInputV1, ResponsesRequestV1, SchemaError, StreamOptionsV1,
    WeightVerificationMode, HPKE_MEDIA_TYPE, HPKE_SCHEMA_VERSION,
};
use ballast_core::{is_valid_nonce_hex, AssuranceTier};
use ballast_crypto::hpke::{
    open_once, seal_once, setup_base_sender, setup_base_stream_recipient, HpkeStreamDigest,
    RecipientKeypair, HPKE_INFO_V1,
};
use ballast_crypto::ledger::verify_receipt_against_boot_bundle;
use ballast_crypto::receipt::{
    parse_verifying_key_base64, sha512_chunks, verify_attestation, MAX_GRANT_ENVELOPE_BYTES,
};
use ballast_crypto::{constant_time_eq, fill_random, sha256_hex, CryptoError};
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine as _;
use clap::ValueEnum;
use http_body_util::{BodyExt, Empty, Full, Limited};
use hyper::body::Bytes;
use hyper::client::conn::http1;
use hyper::{header, HeaderMap, Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use rustls::RootCertStore;
use serde_json::Value;
use std::fmt;
use std::path::Path;
use std::time::Duration;
use thiserror::Error;
use tokio::time::Instant;
use zeroize::Zeroizing;

/// Maximum single SSE event frame buffered by the client before `\n\n` or `\r\n\r\n` (128 KiB).
pub(crate) const MAX_CLIENT_SSE_EVENT_BYTES: usize = 128 * 1024;
/// Maximum single `/v1/responses` SSE event frame buffered by the client (2 MiB).
pub(crate) const MAX_CLIENT_RESPONSES_SSE_EVENT_BYTES: usize = 2 * 1024 * 1024;
/// Maximum total decrypted/plaintext streaming output buffered before verification (32 MiB).
pub(crate) const MAX_CLIENT_STREAM_OUTPUT_BYTES: usize = 32 * 1024 * 1024;
/// Maximum single-shot response body read by the client (16 MiB).
pub(crate) const MAX_SINGLE_SHOT_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum allowed `--timeout-secs` value.
pub(crate) const MAX_TIMEOUT_SECS: u64 = 3600;

const MAX_ATTESTATION_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
const MAX_SSE_DELIMITER_BYTES: usize = 4;
const ENVELOPE_TTL_SECS: u64 = 60;
const GRANT_ENV_VAR: &str = "BALLAST_OAGS_GRANT";
const GRANT_HEADER: &str = "x-oags-grant";
const RECEIPT_HEADER: &str = "x-oags-receipt";
const REQUEST_ID_HEADER: &str = "x-request-id";
const HPKE_STREAM_HEADER: &str = "x-ballast-hpke-stream";
const HPKE_RESPONSE_ENC_HEADER: &str = "x-ballast-hpke-response-enc";

/// Target inference endpoint for `ballast request`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliEndpoint {
    /// `POST /v1/chat/completions`
    Chat,
    /// `POST /v1/completions`
    Completions,
    /// `POST /v1/embeddings`
    Embeddings,
    /// `POST /v1/responses`
    Responses,
    Messages,
    Rerank,
}

impl CliEndpoint {
    /// Returns the canonical HTTP request path for this endpoint.
    #[must_use]
    pub const fn path(self) -> &'static str {
        match self {
            Self::Chat => "/v1/chat/completions",
            Self::Completions => "/v1/completions",
            Self::Embeddings => "/v1/embeddings",
            Self::Responses => "/v1/responses",
            Self::Messages => "/v1/messages",
            Self::Rerank => "/v1/rerank",
        }
    }
}

/// Errors returned by [`execute_request`].
#[derive(Debug, Error)]
pub enum RequestClientError {
    #[error("invalid argument: {0}")]
    InvalidArgument(&'static str),
    #[error("attestation verification failed: {0}")]
    AttestClient(#[from] AttestClientError),
    #[error("attestation policy error: {0}")]
    Attest(#[from] AttestError),
    #[error("schema validation failed: {0}")]
    Schema(#[from] SchemaError),
    #[error("cryptographic error: {0}")]
    Crypto(#[from] CryptoError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("input file or stdin is not valid UTF-8")]
    InvalidInputUtf8,
    #[error("missing OAGS grant: pass --grant-file or set BALLAST_OAGS_GRANT")]
    MissingGrant,
    #[error("invalid OAGS grant: {0}")]
    InvalidGrant(&'static str),
    #[error("--plaintext is only permitted on sovereign-local (verified tier: {0:?})")]
    PlaintextDisallowed(AssuranceTier),
    #[error("confidential tier {0:?} requires --require-pki with vendor PKI anchors")]
    PkiRequiredForConfidentialTier(AssuranceTier),
    #[error("HTTP request failed: {0}")]
    Http(String),
    #[error("HTTP redirects are disallowed (HTTP {0})")]
    RedirectDisallowed(StatusCode),
    #[error("server returned HTTP {0}")]
    HttpStatus(StatusCode),
    #[error("invalid or missing response header: {0}")]
    InvalidResponseHeader(&'static str),
    #[error("response mode mismatch: {0}")]
    ModeMismatch(&'static str),
    #[error("response body exceeded size limit")]
    ResponseTooLarge,
    #[error("SSE event exceeded frame size limit")]
    SseEventTooLarge,
    #[error("streaming output exceeded 16 MiB verification buffer limit")]
    StreamOutputTooLarge,
    #[error("invalid SSE stream: {0}")]
    InvalidSse(&'static str),
    #[error("missing mandatory OAGS inference receipt")]
    MissingReceipt,
    #[error("OAGS inference receipt verification failed: {0}")]
    ReceiptVerificationFailed(&'static str),
    #[error("OAGS grant audience does not match attested server")]
    GrantAudienceMismatch,
    #[error("pre-send pinned TLS connection failed: {0}")]
    PreSendConnect(#[source] AttestClientError),
    #[error("attested session expired before request transmission")]
    PreSendSessionExpired,
    #[error("inference request timed out")]
    Timeout,
}

/// Configuration for running an inference request via [`execute_request`].
#[derive(Debug)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct RequestConfig<'a> {
    pub url: &'a str,
    pub endpoint: CliEndpoint,
    pub model: Option<&'a str>,
    pub prompt_file: Option<&'a Path>,
    pub system_file: Option<&'a Path>,
    pub prompt_stdin: bool,
    pub body_file: Option<&'a Path>,
    pub max_tokens: Option<u32>,
    pub stream: bool,
    pub grant_file: Option<&'a Path>,
    pub plaintext: bool,
    pub verify_receipt: bool,
    pub timeout_secs: u64,
    pub nonce: Option<&'a str>,
    pub ca_cert: Option<&'a Path>,
    pub pin_spki: Option<&'a str>,
    pub require_hpke_flag: bool,
    pub attest_options: AttestVerifyOptions,
}

/// Bounded collection of verified zeroizing output chunks (never reallocated during streaming).
#[derive(Default)]
pub(crate) struct VerifiedOutput {
    chunks: Vec<Zeroizing<Vec<u8>>>,
    total_bytes: usize,
    progressive: bool,
}

impl fmt::Debug for VerifiedOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VerifiedOutput")
            .field("progressive", &self.progressive)
            .field("chunk_count", &self.chunks.len())
            .field("total_bytes", &self.total_bytes)
            .field("chunks", &"[REDACTED]")
            .finish()
    }
}

impl VerifiedOutput {
    fn stream(progressive: bool) -> Self {
        Self {
            progressive,
            ..Self::default()
        }
    }
    fn from_single(bytes: Zeroizing<Vec<u8>>) -> Self {
        let total_bytes = bytes.len();
        let chunks = if bytes.is_empty() {
            Vec::new()
        } else {
            vec![bytes]
        };
        Self {
            chunks,
            total_bytes,
            progressive: false,
        }
    }

    fn push_chunk(&mut self, chunk: Zeroizing<Vec<u8>>) -> Result<(), RequestClientError> {
        let next_len = self
            .total_bytes
            .checked_add(chunk.len())
            .ok_or(RequestClientError::StreamOutputTooLarge)?;
        if next_len > MAX_CLIENT_STREAM_OUTPUT_BYTES {
            return Err(RequestClientError::StreamOutputTooLarge);
        }
        self.total_bytes = next_len;
        if !chunk.is_empty() {
            self.chunks.push(chunk);
        }
        Ok(())
    }

    fn write_to<W: std::io::Write>(&self, writer: &mut W) -> std::io::Result<()> {
        for chunk in &self.chunks {
            writer.write_all(chunk)?;
        }
        writer.flush()
    }

    pub(crate) fn into_chunks(self) -> Vec<Zeroizing<Vec<u8>>> {
        self.chunks
    }

    #[cfg(test)]
    fn into_concatenated(self) -> Zeroizing<Vec<u8>> {
        let mut out = Zeroizing::new(Vec::with_capacity(self.total_bytes));
        for chunk in self.chunks {
            out.extend_from_slice(&chunk);
        }
        out
    }
}

/// Verified attestation session bound to one immutable [`AttestationBundleV1`], its TLS roots,
/// pinned leaf SPKI, HPKE public key, receipt verifying key, audience digest, and expiry deadline.
#[derive(Debug, Clone)]
pub(crate) struct VerifiedAttestationSession {
    tls_policy: ballast_crypto::tls::PqTlsPolicy,
    pub(crate) base_url: String,
    pub(crate) bundle: AttestationBundleV1,
    pub(crate) tls_roots: RootCertStore,
    use_pq: bool,
    pub(crate) server_hpke_pubkey: Option<[u8; 32]>,
    pub(crate) receipt_verifying_key: [u8; 32],
    pub(crate) audience_sha256: String,
    pub(crate) expires_at_unix: u64,
    pub(crate) expires_at: Instant,
}

impl VerifiedAttestationSession {
    #[must_use]
    pub(crate) fn is_fresh(&self, now_unix: u64, now_instant: Instant) -> bool {
        now_unix < self.expires_at_unix && now_instant < self.expires_at
    }
}

/// In-memory attestation trust-anchor and collateral bytes loaded once before attestation
/// so `attest_server` never re-reads files from disk or opens a second TLS connection.
#[derive(Clone)]
pub(crate) struct AttestCollateralBytes {
    pub ca_cert_pem: Vec<u8>,
    pub pki_cert_pems: Vec<Vec<u8>>,
    pub intel_tcb_info_json: Option<Vec<u8>>,
    pub intel_qe_identity_json: Option<Vec<u8>>,
}

impl fmt::Debug for AttestCollateralBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AttestCollateralBytes")
            .field("ca_cert_pem_len", &self.ca_cert_pem.len())
            .field("pki_cert_pems_count", &self.pki_cert_pems.len())
            .field(
                "has_intel_tcb_info_json",
                &self.intel_tcb_info_json.is_some(),
            )
            .field(
                "has_intel_qe_identity_json",
                &self.intel_qe_identity_json.is_some(),
            )
            .finish()
    }
}

/// Parameters for [`attest_server`].
#[derive(Debug, Clone)]
pub(crate) struct AttestSessionParams<'a> {
    pub base_url: &'a str,
    pub nonce: Option<&'a str>,
    pub pin_spki: Option<&'a str>,
    pub plaintext: bool,
    pub require_hpke_flag: bool,
    pub min_tier_override: Option<AssuranceTier>,
    pub attest_options: &'a AttestVerifyOptions,
    pub refresh_ttl_secs: u64,
    pub io_timeout: Duration,
    pub collateral: &'a AttestCollateralBytes,
    pub enforce_collateral_deadlines: bool,
}

/// Structured dispatch failure distinguishing pre-send errors (zero bytes transmitted)
/// from post-send errors.
#[derive(Debug)]
pub(crate) struct DispatchError {
    pub(crate) error: RequestClientError,
    pub(crate) post_send: bool,
}

impl DispatchError {
    const fn pre_send(error: RequestClientError) -> Self {
        Self {
            error,
            post_send: false,
        }
    }

    const fn post_send(error: RequestClientError) -> Self {
        Self {
            error,
            post_send: true,
        }
    }
}

/// Verified inference response buffered and receipt-checked prior to release.
#[derive(Debug)]
pub(crate) struct VerifiedResponse {
    pub(crate) request_id: String,
    pub(crate) output: VerifiedOutput,
    pub(crate) receipt: Option<InferenceReceiptV1>,
    pub(crate) stream: bool,
}

/// Attests the remote Ballast server over a single TLS 1.3 connection, enforces confidential-tier
/// PKI and plaintext invariants, computes `audience_sha256` and the earliest freshness deadline
/// directly from the handshake peer certs and in-memory collateral, and returns an immutable
/// [`VerifiedAttestationSession`].
pub(crate) async fn attest_server(
    params: &AttestSessionParams<'_>,
) -> Result<VerifiedAttestationSession, RequestClientError> {
    if params.plaintext
        && params.attest_options.policy.tls == ballast_crypto::tls::PqTlsPolicy::RequirePqL5
    {
        return Err(RequestClientError::InvalidArgument(
            "--plaintext conflicts with require-pq-l5",
        ));
    }
    if params.plaintext && params.require_hpke_flag {
        return Err(RequestClientError::InvalidArgument(
            "--plaintext conflicts with --require-hpke",
        ));
    }

    let (_, base_url) = validate_base_origin_url(params.base_url)?;
    let attest_url = format!("{base_url}/.well-known/attestation");
    let tls_roots = load_root_store_from_pem_bytes(&params.collateral.ca_cert_pem)?;

    let mut attest_opts = params.attest_options.clone();
    attest_opts.require_hpke = !params.plaintext;
    if let Some(override_tier) = params.min_tier_override {
        attest_opts.min_tier = Some(match attest_opts.min_tier {
            Some(cli_tier) => cli_tier.max(override_tier),
            None => override_tier,
        });
    }
    if (attest_opts.require_pki || attest_opts.min_tier == Some(AssuranceTier::ConfidentialGpu))
        && attest_opts.pki_config.is_none()
    {
        return Err(AttestError::InvalidConfig(
            "offline PKI anchors, --policy-file, and --crl-pem (or --accept-unevaluated-revocation) are required"
                .to_owned(),
        )
        .into());
    }

    let expected_nonce = resolve_attest_nonce(params.nonce)?;
    let conn = connect_with_policy(
        &attest_url,
        tls_roots.clone(),
        params.pin_spki,
        params.io_timeout,
        attest_opts.policy.tls,
    )
    .await?;

    let (bundle, peer_certs_der) =
        fetch_attestation_bundle_and_certs(conn, &expected_nonce, params.io_timeout).await?;

    let verify_now_unix = wall_clock_unix()?;
    verify_fetched_bundle(
        &bundle,
        &expected_nonce,
        params.pin_spki,
        &attest_opts,
        verify_now_unix,
    )?;

    enforce_plaintext_policy(params.plaintext, &bundle, &attest_opts)?;
    if bundle.assurance_tier != AssuranceTier::SovereignLocal && !attest_opts.require_pki {
        return Err(RequestClientError::PkiRequiredForConfidentialTier(
            bundle.assurance_tier,
        ));
    }

    attest_opts.policy.check(&bundle)?;
    let use_pq = !params.plaintext
        && (bundle.pq_hpke_public_key_base64.is_some()
            || bundle.mlkem1024_public_key_base64.is_some());
    let server_hpke_pubkey = if params.plaintext || use_pq {
        None
    } else {
        Some(decode_bundle_hpke_key_bytes(&bundle)?)
    };
    let receipt_verifying_key = parse_verifying_key_base64(&bundle.receipt_verifying_key_base64)?;
    let audience_sha256 = sha256_hex(&receipt_verifying_key);

    // Sample wall clock and monotonic Instant AFTER verification finishes before publishing.
    let now_unix = wall_clock_unix()?;
    let now_instant = Instant::now();
    let expires_at_unix =
        compute_session_expiry_unix(params, &bundle, &peer_certs_der, &attest_opts, now_unix)?;

    if expires_at_unix <= now_unix {
        return Err(AttestError::InvalidQuote(
            "attested certificate, CRL, or collateral is already expired".to_owned(),
        )
        .into());
    }
    let remaining_secs = expires_at_unix.saturating_sub(now_unix);
    let expires_at = now_instant
        .checked_add(Duration::from_secs(remaining_secs))
        .ok_or_else(|| {
            AttestError::InvalidQuote("attestation expiry duration overflow".to_owned())
        })?;

    Ok(VerifiedAttestationSession {
        tls_policy: attest_opts.policy.tls,
        base_url,
        bundle,
        tls_roots,
        use_pq,
        server_hpke_pubkey,
        receipt_verifying_key,
        audience_sha256,
        expires_at_unix,
        expires_at,
    })
}

fn load_root_store_from_pem_bytes(pem_bytes: &[u8]) -> Result<RootCertStore, RequestClientError> {
    if pem_bytes.is_empty() {
        return Err(AttestClientError::MissingCaCert.into());
    }
    let mut reader = pem_bytes;
    let certs = rustls_pemfile::certs(&mut reader)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| AttestClientError::InvalidCaCert("malformed PEM certificate block"))?;
    if certs.is_empty() {
        return Err(AttestClientError::InvalidCaCert("no CA certificate found in PEM file").into());
    }
    let mut store = RootCertStore::empty();
    for cert in certs {
        store
            .add(cert)
            .map_err(|_| AttestClientError::InvalidCaCert("rejected CA certificate"))?;
    }
    Ok(store)
}

fn resolve_attest_nonce(nonce: Option<&str>) -> Result<String, RequestClientError> {
    if let Some(supplied) = nonce {
        if !is_valid_nonce_hex(supplied) {
            return Err(AttestClientError::InvalidNonce.into());
        }
        Ok(supplied.to_owned())
    } else {
        let mut bytes = [0u8; 32];
        fill_random(&mut bytes).map_err(|_| AttestClientError::RandomFailed)?;
        Ok(hex::encode(bytes))
    }
}

async fn fetch_attestation_bundle_and_certs(
    conn: crate::attest_client::PinnedTlsConnection,
    expected_nonce: &str,
    io_timeout: Duration,
) -> Result<(AttestationBundleV1, Vec<Vec<u8>>), RequestClientError> {
    tokio::time::timeout(io_timeout, async {
        let live_peer_spki_sha256 = conn.peer_spki_sha256;
        let parsed = conn.parsed;
        let peer_certs_der: Vec<Vec<u8>> = {
            let (_, tls_session) = conn.stream.get_ref();
            let certs = tls_session
                .peer_certificates()
                .ok_or(AttestClientError::MissingPeerCertificate)?;
            if certs.is_empty() {
                return Err(AttestClientError::MissingPeerCertificate.into());
            }
            certs.iter().map(|c| c.as_ref().to_vec()).collect()
        };

        let io = TokioIo::new(conn.stream);
        let (mut sender, http_conn) = http1::handshake(io)
            .await
            .map_err(|err| AttestClientError::Http(err.to_string()))?;
        let conn_task = tokio::spawn(async move {
            let _ = http_conn.await;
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

        let response = sender.send_request(req).await.map_err(|err| {
            conn_task.abort();
            AttestClientError::Http(err.to_string())
        })?;

        let status = response.status();
        if status.is_redirection() {
            conn_task.abort();
            return Err(AttestClientError::RedirectDisallowed(status).into());
        }
        if status != StatusCode::OK {
            conn_task.abort();
            return Err(AttestClientError::HttpStatus(status).into());
        }

        let body_bytes = Limited::new(response.into_body(), MAX_ATTESTATION_RESPONSE_BYTES)
            .collect()
            .await
            .map_err(|_| AttestClientError::ResponseTooLarge)?
            .to_bytes();
        conn_task.abort();

        let bundle: AttestationBundleV1 = parse_json_no_duplicate_keys(&body_bytes)?;
        if !constant_time_eq(
            bundle.tls_spki_sha256.as_bytes(),
            live_peer_spki_sha256.as_bytes(),
        ) {
            return Err(AttestClientError::LiveSpkiMismatch.into());
        }
        Ok((bundle, peer_certs_der))
    })
    .await
    .map_err(|_| RequestClientError::AttestClient(AttestClientError::Timeout))?
}

fn verify_fetched_bundle(
    bundle: &AttestationBundleV1,
    expected_nonce: &str,
    pin_spki: Option<&str>,
    options: &AttestVerifyOptions,
    now_unix: u64,
) -> Result<(), RequestClientError> {
    if bundle.nonce != expected_nonce {
        return Err(AttestClientError::NonceMismatch.into());
    }
    if let Some(pin) = pin_spki {
        if !constant_time_eq(bundle.tls_spki_sha256.as_bytes(), pin.as_bytes()) {
            return Err(AttestClientError::PinSpkiMismatch.into());
        }
    }

    let verifying_key_bytes = parse_verifying_key_base64(&bundle.receipt_verifying_key_base64)?;
    verify_attestation(&verifying_key_bytes, bundle)?;
    if bundle.weight_verification == WeightVerificationMode::KmsBootstrapPinned {
        return Err(AttestClientError::BootstrapBundleRejected.into());
    }
    if let Some(min_tier) = options.min_tier {
        if bundle.assurance_tier < min_tier {
            return Err(AttestClientError::TierBelowMinimum {
                actual: bundle.assurance_tier,
                required: min_tier,
            }
            .into());
        }
    }

    let hpke_pub = decode_optional_hpke_key(bundle, options.require_hpke)?;
    let pki_active = options.require_pki
        || options.pki_config.is_some()
        || bundle.assurance_tier == AssuranceTier::ConfidentialGpu;

    if pki_active {
        verify_bundle_pki(
            bundle,
            expected_nonce,
            &verifying_key_bytes,
            hpke_pub.as_ref(),
            options.pki_config.as_ref(),
            now_unix,
        )?;
    } else if bundle.assurance_tier == AssuranceTier::ConfidentialCpu {
        verify_confidential_tee_quote_local(
            bundle,
            expected_nonce,
            &verifying_key_bytes,
            hpke_pub.as_ref(),
        )?;
    }
    Ok(())
}

fn decode_optional_hpke_key(
    bundle: &AttestationBundleV1,
    require_hpke: bool,
) -> Result<Option<[u8; 32]>, RequestClientError> {
    let pq = crate::attest_client::pq_key(bundle)?;
    if let Some(encoded) = bundle.hpke_public_key_base64.as_deref() {
        let decoded = STANDARD
            .decode(encoded)
            .map_err(|_| AttestClientError::InvalidHpkeKey)?;
        let key: [u8; 32] = decoded
            .try_into()
            .map_err(|_| AttestClientError::InvalidHpkeKey)?;
        let _ = setup_base_sender(&key).map_err(|_| AttestClientError::InvalidHpkeKey)?;
        Ok(Some(key))
    } else {
        if pq.is_none()
            && bundle.mlkem1024_public_key_base64.is_none()
            && (bundle.assurance_tier != AssuranceTier::SovereignLocal || require_hpke)
        {
            return Err(AttestClientError::MissingHpkeKey.into());
        }
        Ok(None)
    }
}

fn decode_tee_quote(bundle: &AttestationBundleV1) -> Result<Vec<u8>, RequestClientError> {
    let quote_b64 = bundle
        .tee_quote_base64
        .as_deref()
        .ok_or(AttestClientError::MissingTeeQuote)?;
    let quote_bytes = STANDARD
        .decode(quote_b64)
        .map_err(|_| AttestClientError::InvalidTeeQuote)?;
    if quote_bytes.is_empty() {
        return Err(AttestClientError::InvalidTeeQuote.into());
    }
    Ok(quote_bytes)
}

fn verify_confidential_tee_quote_local(
    bundle: &AttestationBundleV1,
    expected_nonce: &str,
    verifying_key_bytes: &[u8; 32],
    hpke_pub: Option<&[u8; 32]>,
) -> Result<(), RequestClientError> {
    let quote_bytes = decode_tee_quote(bundle)?;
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

fn verify_bundle_pki(
    bundle: &AttestationBundleV1,
    expected_nonce: &str,
    verifying_key_bytes: &[u8; 32],
    hpke_pub: Option<&[u8; 32]>,
    pki_config: Option<&OfflinePkiConfig>,
    now_unix: u64,
) -> Result<(), RequestClientError> {
    if bundle.assurance_tier == AssuranceTier::SovereignLocal {
        return Err(AttestError::UnsupportedTeeProvider.into());
    }
    let pki_cfg = pki_config
        .ok_or_else(|| {
            AttestError::InvalidConfig(
                "offline PKI anchors, --policy-file, and --crl-pem (or --accept-unevaluated-revocation) are required"
                    .to_owned(),
            )
        })?
        .clone();
    let quote_bytes = decode_tee_quote(bundle)?;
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

fn compute_session_expiry_unix(
    params: &AttestSessionParams<'_>,
    bundle: &AttestationBundleV1,
    peer_certs_der: &[Vec<u8>],
    attest_opts: &AttestVerifyOptions,
    now_unix: u64,
) -> Result<u64, RequestClientError> {
    let mut expires_at_unix = now_unix.saturating_add(params.refresh_ttl_secs);

    if peer_certs_der.is_empty() {
        return Err(AttestClientError::MissingPeerCertificate.into());
    }
    for cert_der in peer_certs_der {
        let not_after = parse_x509_not_after_unix(cert_der).ok_or_else(|| {
            AttestError::InvalidQuote("peer TLS certificate missing valid notAfter".to_owned())
        })?;
        expires_at_unix = expires_at_unix.min(not_after);
    }

    expires_at_unix = min_pem_bytes_not_after(&params.collateral.ca_cert_pem, expires_at_unix)?;
    for pki_pem in &params.collateral.pki_cert_pems {
        expires_at_unix = min_pem_bytes_not_after(pki_pem, expires_at_unix)?;
    }

    if let Some(ref pki_cfg) = attest_opts.pki_config {
        let bundle_deadline = bundle
            .issued_at_unix
            .saturating_add(pki_cfg.policy().max_bundle_age_secs);
        expires_at_unix = expires_at_unix.min(bundle_deadline);
        if let RevocationPolicy::Crls(crls) = pki_cfg.revocation() {
            for crl_der in crls {
                let next_update = parse_crl_next_update_unix(crl_der).ok_or_else(|| {
                    AttestError::InvalidQuote("CRL missing valid nextUpdate".to_owned())
                })?;
                expires_at_unix = expires_at_unix.min(next_update);
            }
        }
        if pki_cfg.tcb_evaluated()
            && params.enforce_collateral_deadlines
            && (params.collateral.intel_tcb_info_json.is_none()
                || params.collateral.intel_qe_identity_json.is_none())
        {
            return Err(AttestError::InvalidConfig(
                "Intel PCS collateral bytes required for freshness deadline".to_owned(),
            )
            .into());
        }
    }

    for (pcs_bytes, root_key) in [
        (&params.collateral.intel_tcb_info_json, "tcbInfo"),
        (&params.collateral.intel_qe_identity_json, "enclaveIdentity"),
    ] {
        if let Some(bytes) = pcs_bytes {
            let next_update =
                parse_pcs_next_update_unix_bytes(bytes, root_key).ok_or_else(|| {
                    AttestError::InvalidQuote(
                        "Intel PCS collateral missing valid nextUpdate".to_owned(),
                    )
                })?;
            expires_at_unix = expires_at_unix.min(next_update);
        }
    }
    Ok(expires_at_unix)
}

fn min_pem_bytes_not_after(pem: &[u8], mut current_min: u64) -> Result<u64, RequestClientError> {
    let certs = parse_pem_certificates(pem)?;
    for der in certs {
        let not_after = parse_x509_not_after_unix(&der).ok_or_else(|| {
            AttestError::InvalidQuote("certificate PEM missing valid notAfter".to_owned())
        })?;
        current_min = current_min.min(not_after);
    }
    Ok(current_min)
}

/// Dispatches one verified inference request pinned to `session` and buffers/verifies the full
/// response and `InferenceReceiptV1` before returning.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) async fn dispatch_verified_request(
    session: &VerifiedAttestationSession,
    endpoint: CliEndpoint,
    grant: &LoadedGrant,
    requested_model: &str,
    request_plaintext: &[u8],
    stream: bool,
    io_timeout: Duration,
    verify_receipt: bool,
    progress: Option<&ProgressSender>,
) -> Result<VerifiedResponse, DispatchError> {
    let check_now = wall_clock_unix().map_err(|err| DispatchError::pre_send(err.into()))?;
    if !grant.is_currently_valid(check_now) {
        return Err(DispatchError::pre_send(RequestClientError::InvalidGrant(
            "OAGS grant is expired or not yet valid",
        )));
    }
    if !constant_time_eq(
        grant.audience.as_bytes(),
        session.audience_sha256.as_bytes(),
    ) {
        return Err(DispatchError::pre_send(
            RequestClientError::GrantAudienceMismatch,
        ));
    }
    if session.bundle.assurance_tier < grant.min_assurance_tier {
        return Err(DispatchError::pre_send(
            AttestClientError::TierBelowMinimum {
                actual: session.bundle.assurance_tier,
                required: grant.min_assurance_tier,
            }
            .into(),
        ));
    }

    let request_url = format!("{}{}", session.base_url, endpoint.path());
    let conn = match connect_with_policy(
        &request_url,
        session.tls_roots.clone(),
        Some(&session.bundle.tls_spki_sha256),
        io_timeout,
        session.tls_policy,
    )
    .await
    {
        Ok(conn) => conn,
        Err(
            err @ (AttestClientError::PinSpkiMismatch
            | AttestClientError::LiveSpkiMismatch
            | AttestClientError::TlsHandshake(_)
            | AttestClientError::MissingPeerCertificate),
        ) => {
            return Err(DispatchError::pre_send(RequestClientError::PreSendConnect(
                err,
            )))
        }
        Err(err) => {
            return Err(DispatchError::pre_send(RequestClientError::AttestClient(
                err,
            )))
        }
    };

    // Re-check session freshness immediately before sending any request bytes.
    let pre_send_unix = wall_clock_unix().map_err(|err| DispatchError::pre_send(err.into()))?;
    let pre_send_instant = Instant::now();
    if !session.is_fresh(pre_send_unix, pre_send_instant) {
        return Err(DispatchError::pre_send(
            RequestClientError::PreSendSessionExpired,
        ));
    }

    let request_id = generate_request_id().map_err(DispatchError::pre_send)?;
    let expires_at_unix = pre_send_unix.saturating_add(ENVELOPE_TTL_SECS);
    let prepared = prepare_request_body(
        endpoint,
        &request_id,
        &grant.grant_id,
        session.bundle.assurance_tier,
        expires_at_unix,
        request_plaintext,
        session,
    )
    .map_err(DispatchError::pre_send)?;

    let ctx = RequestVerificationContext {
        endpoint,
        request_id: &request_id,
        grant_id: &grant.grant_id,
        expected_model: requested_model,
        bundle: &session.bundle,
        verifying_key: &session.receipt_verifying_key,
        verify_receipt,
        progress,
    };

    let (output, receipt) = tokio::time::timeout(
        io_timeout,
        send_and_verify_response(
            conn,
            &grant.token,
            prepared.content_type,
            prepared.body_bytes,
            stream,
            prepared.hpke_session,
            &ctx,
        ),
    )
    .await
    .map_err(|_| DispatchError::post_send(RequestClientError::Timeout))??;

    Ok(VerifiedResponse {
        request_id,
        output,
        receipt,
        stream,
    })
}

/// Executes the end-to-end attested inference request and returns verified output chunks
/// (printing nothing to stdout if any check fails).
pub(crate) async fn execute_request_chunks(
    cfg: &RequestConfig<'_>,
    stdin_override: Option<&[u8]>,
    grant_env_override: Option<&str>,
) -> Result<VerifiedOutput, RequestClientError> {
    if cfg.timeout_secs == 0 || cfg.timeout_secs > MAX_TIMEOUT_SECS {
        return Err(RequestClientError::InvalidArgument(
            "--timeout-secs must be between 1 and 3600",
        ));
    }
    if cfg.plaintext && cfg.require_hpke_flag {
        return Err(RequestClientError::InvalidArgument(
            "--plaintext conflicts with --require-hpke",
        ));
    }

    let (_, base_url) = validate_base_origin_url(cfg.url)?;
    let built = build_request_payload(cfg, stdin_override)?;
    let loaded_grant = load_grant(cfg.grant_file, grant_env_override)?;
    let ca_path = cfg.ca_cert.ok_or(AttestClientError::MissingCaCert)?;
    let ca_cert_pem = read_file_capped(ca_path, MAX_CLI_FILE_BYTES)
        .map_err(|err| AttestClientError::CaCertIo(err.to_string()))?;
    let collateral = AttestCollateralBytes {
        ca_cert_pem,
        pki_cert_pems: Vec::new(),
        intel_tcb_info_json: None,
        intel_qe_identity_json: None,
    };

    let io_timeout = Duration::from_secs(cfg.timeout_secs);
    let session = attest_server(&AttestSessionParams {
        base_url: &base_url,
        nonce: cfg.nonce,
        pin_spki: cfg.pin_spki,
        plaintext: cfg.plaintext,
        require_hpke_flag: cfg.require_hpke_flag,
        min_tier_override: Some(loaded_grant.min_assurance_tier),
        attest_options: &cfg.attest_options,
        refresh_ttl_secs: cfg.timeout_secs.max(30),
        io_timeout,
        collateral: &collateral,
        enforce_collateral_deadlines: false,
    })
    .await?;

    let verified = dispatch_verified_request(
        &session,
        cfg.endpoint,
        &loaded_grant,
        &built.model,
        &built.body,
        built.stream,
        io_timeout,
        cfg.verify_receipt || session.bundle.mldsa87_verifying_key_base64.is_some(),
        None,
    )
    .await
    .map_err(|d| d.error)?;
    Ok(verified.output)
}

#[cfg(test)]
pub(crate) async fn execute_request_bytes(
    cfg: &RequestConfig<'_>,
    stdin_override: Option<&[u8]>,
    grant_env_override: Option<&str>,
) -> Result<Zeroizing<Vec<u8>>, RequestClientError> {
    let out = execute_request_chunks(cfg, stdin_override, grant_env_override).await?;
    Ok(out.into_concatenated())
}

fn enforce_plaintext_policy(
    plaintext: bool,
    bundle: &AttestationBundleV1,
    attest_opts: &AttestVerifyOptions,
) -> Result<(), RequestClientError> {
    if !plaintext {
        return Ok(());
    }
    if bundle.assurance_tier != AssuranceTier::SovereignLocal {
        return Err(RequestClientError::PlaintextDisallowed(
            bundle.assurance_tier,
        ));
    }
    if let Some(min_tier) = attest_opts.min_tier {
        if bundle.assurance_tier < min_tier {
            return Err(AttestClientError::TierBelowMinimum {
                actual: bundle.assurance_tier,
                required: min_tier,
            }
            .into());
        }
    }
    Ok(())
}

struct PreparedRequestBody {
    content_type: &'static str,
    body_bytes: Zeroizing<Vec<u8>>,
    hpke_session: Option<HpkeClientSession>,
}

fn prepare_request_body(
    endpoint: CliEndpoint,
    request_id: &str,
    grant_id: &str,
    assurance_tier: AssuranceTier,
    expires_at_unix: u64,
    request_plaintext: &[u8],
    session: &VerifiedAttestationSession,
) -> Result<PreparedRequestBody, RequestClientError> {
    if session.use_pq {
        let (kem_id, enc, sender) = if let Some(pk) = &session.bundle.mlkem1024_public_key_base64 {
            let (enc, sender) = ballast_crypto::hpke_pq::setup_mlkem1024_sender(
                &STANDARD
                    .decode(pk)
                    .map_err(|_| AttestClientError::InvalidHpkeKey)?,
            )?;
            (0x42, enc, sender)
        } else {
            let pk = crate::attest_client::pq_key(&session.bundle)?
                .ok_or(AttestClientError::MissingHpkeKey)?;
            let (enc, sender) = ballast_crypto::hpke_pq::setup_pq_sender(&pk)?;
            (0x647a, enc.to_vec(), sender)
        };
        let hash = ballast_crypto::sha256(&enc);
        let aad = ballast_core::schema::build_pq_request_aad(
            kem_id,
            endpoint.path(),
            request_id,
            grant_id,
            assurance_tier,
            expires_at_unix,
            &hash,
        )?;
        let (ct, key) = sender.seal(&aad, request_plaintext)?;
        let envelope = ballast_core::schema::HpkeRequestEnvelopeV2 {
            schema_version: ballast_core::schema::HPKE_SCHEMA_VERSION_V2.into(),
            kem_id,
            request_id: request_id.into(),
            exp_unix: expires_at_unix,
            enc_base64: STANDARD.encode(enc),
            ciphertext_base64: STANDARD.encode(ct),
        };
        return Ok(PreparedRequestBody {
            content_type: HPKE_MEDIA_TYPE,
            body_bytes: Zeroizing::new(
                serde_json::to_vec(&envelope)
                    .map_err(|err| RequestClientError::Http(err.to_string()))?,
            ),
            hpke_session: Some(HpkeClientSession::Pq {
                key,
                hash,
                expires_at_unix,
            }),
        });
    }
    let Some(server_pk) = session.server_hpke_pubkey.as_ref() else {
        return Ok(PreparedRequestBody {
            content_type: "application/json",
            body_bytes: Zeroizing::new(request_plaintext.to_vec()),
            hpke_session: None,
        });
    };

    let response_keypair = RecipientKeypair::generate()?;
    let response_pubkey = response_keypair.public_key().public_key_bytes();
    let aad = match endpoint {
        CliEndpoint::Chat => build_hpke_request_aad(
            request_id,
            grant_id,
            assurance_tier,
            expires_at_unix,
            &response_pubkey,
        )?,
        CliEndpoint::Completions
        | CliEndpoint::Embeddings
        | CliEndpoint::Responses
        | CliEndpoint::Messages
        | CliEndpoint::Rerank => build_hpke_request_aad_v2(
            endpoint.path(),
            request_id,
            grant_id,
            assurance_tier,
            expires_at_unix,
            &response_pubkey,
        )?,
    };
    let (req_enc_vec, ciphertext) = seal_once(server_pk, HPKE_INFO_V1, &aad, request_plaintext)?;
    let request_enc: [u8; 32] = req_enc_vec
        .try_into()
        .map_err(|_| CryptoError::Hpke("unexpected request enc length"))?;
    let envelope = HpkeRequestEnvelopeV1 {
        schema_version: HPKE_SCHEMA_VERSION.to_owned(),
        request_id: request_id.to_owned(),
        expires_at_unix,
        enc_base64: STANDARD.encode(request_enc),
        ciphertext_base64: STANDARD.encode(&ciphertext),
        response_enc_pubkey_base64: STANDARD.encode(response_pubkey),
    };
    let serialized = Zeroizing::new(
        serde_json::to_vec(&envelope).map_err(|err| RequestClientError::Http(err.to_string()))?,
    );
    Ok(PreparedRequestBody {
        content_type: HPKE_MEDIA_TYPE,
        body_bytes: serialized,
        hpke_session: Some(HpkeClientSession::Classical {
            response_keypair,
            request_enc,
        }),
    })
}

/// Executes the inference request and writes verified output to stdout ONLY after all
/// decryption, framing, and receipt verification checks succeed.
pub(crate) async fn execute_request(cfg: &RequestConfig<'_>) -> Result<(), RequestClientError> {
    let output = execute_request_chunks(cfg, None, None).await?;
    let mut stdout = std::io::stdout().lock();
    output.write_to(&mut stdout)?;
    Ok(())
}

enum HpkeClientSession {
    Classical {
        response_keypair: RecipientKeypair,
        request_enc: [u8; 32],
    },
    Pq {
        key: ballast_crypto::hpke_pq::PqResponseKey<ballast_crypto::hpke_pq::ResponseOpener>,
        hash: [u8; 32],
        expires_at_unix: u64,
    },
}

struct RequestVerificationContext<'a> {
    progress: Option<&'a ProgressSender>,
    endpoint: CliEndpoint,
    request_id: &'a str,
    grant_id: &'a str,
    expected_model: &'a str,
    bundle: &'a AttestationBundleV1,
    verifying_key: &'a [u8; 32],
    verify_receipt: bool,
}

pub(crate) struct ZeroizingBytesOwner(pub(crate) Zeroizing<Vec<u8>>);

impl AsRef<[u8]> for ZeroizingBytesOwner {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

async fn send_and_verify_response(
    conn: crate::attest_client::PinnedTlsConnection,
    grant_token: &str,
    content_type: &'static str,
    body_bytes: Zeroizing<Vec<u8>>,
    stream: bool,
    hpke_session: Option<HpkeClientSession>,
    ctx: &RequestVerificationContext<'_>,
) -> Result<(VerifiedOutput, Option<InferenceReceiptV1>), DispatchError> {
    let parsed = conn.parsed;
    let io = TokioIo::new(conn.stream);
    let (mut sender, http_conn) = http1::handshake(io)
        .await
        .map_err(|err| DispatchError::pre_send(RequestClientError::Http(err.to_string())))?;
    let conn_task = tokio::spawn(async move {
        let _ = http_conn.await;
    });

    let mut builder = Request::builder();
    if ctx.progress.is_some() {
        builder = builder.header("x-ballast-stream-mode", "progressive");
    }
    let req = builder
        .method(Method::POST)
        .uri(&parsed.path)
        .header(header::HOST, &parsed.host_header)
        .header(header::CONTENT_TYPE, content_type)
        .header(GRANT_HEADER, grant_token)
        .header(REQUEST_ID_HEADER, ctx.request_id)
        .header(header::CONNECTION, "close")
        .body(Full::new(Bytes::from_owner(ZeroizingBytesOwner(
            body_bytes,
        ))))
        .map_err(|err| {
            conn_task.abort();
            DispatchError::pre_send(RequestClientError::Http(err.to_string()))
        })?;

    let response = sender.send_request(req).await.map_err(|err| {
        conn_task.abort();
        DispatchError::post_send(RequestClientError::Http(err.to_string()))
    })?;

    let status = response.status();
    if status.is_redirection() {
        conn_task.abort();
        return Err(DispatchError::post_send(
            RequestClientError::RedirectDisallowed(status),
        ));
    }
    if status != StatusCode::OK {
        conn_task.abort();
        return Err(DispatchError::post_send(RequestClientError::HttpStatus(
            status,
        )));
    }

    let result = match (hpke_session, stream) {
        (Some(session), false) => handle_hpke_single_shot(response, session, ctx).await,
        (Some(session), true) => handle_hpke_stream(response, session, ctx).await,
        (None, false) => handle_plaintext_single_shot(response, ctx).await,
        (None, true) => handle_plaintext_stream(response, ctx).await,
    };
    conn_task.abort();
    result.map_err(DispatchError::post_send)
}

fn open_single(
    session: HpkeClientSession,
    body: &[u8],
    ctx: &RequestVerificationContext<'_>,
) -> Result<(Zeroizing<Vec<u8>>, String), RequestClientError> {
    let (plaintext, response_enc, ciphertext) = match session {
        HpkeClientSession::Pq {
            key,
            hash,
            expires_at_unix,
        } => {
            let envelope: ballast_core::schema::HpkeResponseEnvelopeV2 =
                parse_json_no_duplicate_keys(body)?;
            envelope.validate()?;
            let enc = STANDARD
                .decode(envelope.enc_base64)
                .map_err(|_| CryptoError::Base64("response enc"))?;
            if envelope.request_id != ctx.request_id
                || envelope.exp_unix != expires_at_unix
                || ballast_crypto::sha256(&enc) != hash
            {
                return Err(RequestClientError::ModeMismatch(
                    "X-Wing response binding mismatch",
                ));
            }
            let ciphertext = STANDARD
                .decode(envelope.ciphertext_base64)
                .map_err(|_| CryptoError::Base64("response ciphertext"))?;
            let aad = ballast_core::schema::pq_response_aad(
                ctx.request_id,
                ctx.grant_id,
                ctx.bundle.assurance_tier,
                &hash,
                false,
            )?;
            (key.open_response(&aad, &ciphertext)?, hash, ciphertext)
        }
        HpkeClientSession::Classical {
            response_keypair,
            request_enc,
        } => {
            let envelope: HpkeResponseEnvelopeV1 = parse_json_no_duplicate_keys(body)?;
            envelope.validate()?;
            if envelope.request_id != ctx.request_id {
                return Err(RequestClientError::ReceiptVerificationFailed(
                    "HPKE response envelope request_id mismatch",
                ));
            }

            let response_enc_vec = STANDARD
                .decode(&envelope.enc_base64)
                .map_err(|_| CryptoError::Base64("hpke response enc"))?;
            let response_enc: [u8; 32] = response_enc_vec
                .try_into()
                .map_err(|_| CryptoError::Hpke("HPKE response enc must be 32 bytes"))?;
            let ciphertext = STANDARD
                .decode(&envelope.ciphertext_base64)
                .map_err(|_| CryptoError::Base64("hpke response ciphertext"))?;

            let resp_aad = build_hpke_response_aad(
                ctx.request_id,
                ctx.grant_id,
                ctx.bundle.assurance_tier,
                &request_enc,
            )?;
            let plaintext = open_once(
                response_keypair.secret(),
                &response_enc,
                HPKE_INFO_V1,
                &resp_aad,
                &ciphertext,
            )?;

            (plaintext, response_enc, ciphertext)
        }
    };
    let mut digest_input = Vec::with_capacity(response_enc.len().saturating_add(ciphertext.len()));
    digest_input.extend_from_slice(&response_enc);
    digest_input.extend_from_slice(&ciphertext);
    let expected_digest = sha256_hex(&digest_input);

    Ok((plaintext, expected_digest))
}
async fn handle_hpke_single_shot(
    response: hyper::Response<hyper::body::Incoming>,
    session: HpkeClientSession,
    ctx: &RequestVerificationContext<'_>,
) -> Result<(VerifiedOutput, Option<InferenceReceiptV1>), RequestClientError> {
    let headers = response.headers().clone();
    if header_media_type(&headers).as_deref() != Some(HPKE_MEDIA_TYPE) {
        return Err(RequestClientError::ModeMismatch(
            "expected application/vnd.ballast.hpke+json for HPKE single-shot response",
        ));
    }
    let receipt = if ctx.verify_receipt {
        Some(parse_receipt_header(&headers)?)
    } else {
        None
    };

    let body = Limited::new(response.into_body(), MAX_SINGLE_SHOT_RESPONSE_BYTES)
        .collect()
        .await
        .map_err(|_| RequestClientError::ResponseTooLarge)?
        .to_bytes();

    let (plaintext, expected_digest) = open_single(session, &body, ctx)?;
    if let Some(ref receipt) = receipt {
        verify_receipt_checks(
            receipt,
            ctx.verifying_key,
            ctx.request_id,
            ctx.grant_id,
            ctx.expected_model,
            ctx.bundle,
            Some(&expected_digest),
        )?;
    }

    Ok((VerifiedOutput::from_single(plaintext), receipt))
}

async fn handle_plaintext_single_shot(
    response: hyper::Response<hyper::body::Incoming>,
    ctx: &RequestVerificationContext<'_>,
) -> Result<(VerifiedOutput, Option<InferenceReceiptV1>), RequestClientError> {
    let headers = response.headers().clone();
    if header_media_type(&headers).as_deref() != Some("application/json") {
        return Err(RequestClientError::ModeMismatch(
            "expected application/json for plaintext single-shot response",
        ));
    }
    let receipt = if ctx.verify_receipt {
        Some(parse_receipt_header(&headers)?)
    } else {
        None
    };

    let body = Limited::new(response.into_body(), MAX_SINGLE_SHOT_RESPONSE_BYTES)
        .collect()
        .await
        .map_err(|_| RequestClientError::ResponseTooLarge)?
        .to_bytes();
    let body_buf = Zeroizing::new(body.to_vec());

    if let Some(ref receipt) = receipt {
        verify_receipt_checks(
            receipt,
            ctx.verifying_key,
            ctx.request_id,
            ctx.grant_id,
            ctx.expected_model,
            ctx.bundle,
            None,
        )?;
    }

    Ok((VerifiedOutput::from_single(body_buf), receipt))
}

async fn handle_hpke_stream(
    response: hyper::Response<hyper::body::Incoming>,
    session: HpkeClientSession,
    ctx: &RequestVerificationContext<'_>,
) -> Result<(VerifiedOutput, Option<InferenceReceiptV1>), RequestClientError> {
    let headers = response.headers().clone();
    if header_media_type(&headers).as_deref() != Some("text/event-stream") {
        return Err(RequestClientError::ModeMismatch(
            "expected text/event-stream for HPKE streaming response",
        ));
    }
    let hpke_stream_hdr = headers
        .get(HPKE_STREAM_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim);
    if hpke_stream_hdr != Some("1") {
        return Err(RequestClientError::ModeMismatch(
            "missing or invalid x-ballast-hpke-stream: 1 header",
        ));
    }
    let enc_hdr = headers
        .get(HPKE_RESPONSE_ENC_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .ok_or(RequestClientError::InvalidResponseHeader(
            HPKE_RESPONSE_ENC_HEADER,
        ))?;
    let enc_bytes = STANDARD
        .decode(enc_hdr)
        .map_err(|_| RequestClientError::InvalidResponseHeader(HPKE_RESPONSE_ENC_HEADER))?;
    let response_enc: [u8; 32] = enc_bytes
        .try_into()
        .map_err(|_| RequestClientError::InvalidResponseHeader(HPKE_RESPONSE_ENC_HEADER))?;

    let (mut opener, aad_prefix) = stream_opener(session, response_enc, ctx)?;
    let mut digest = HpkeStreamDigest::new(&response_enc);

    let mut output = VerifiedOutput::stream(ctx.progress.is_some());
    let mut seen_responses_terminal = false;
    let mut receipt: Option<InferenceReceiptV1> = None;
    let mut held = Vec::new();
    let mut event_count = 0usize;
    let mut wire_bytes = 0usize;
    let mut sse_reader = SseEventReader::with_limit(max_client_sse_event_bytes(ctx.endpoint));

    let mut body = response.into_body();
    while let Some(frame_res) = body.frame().await {
        let frame = frame_res.map_err(|err| RequestClientError::Http(err.to_string()))?;
        let Ok(data) = frame.into_data() else {
            continue;
        };
        wire_bytes = wire_bytes.saturating_add(data.len());
        if ctx.progress.is_some() && wire_bytes > 32 * 1024 * 1024 {
            return Err(RequestClientError::StreamOutputTooLarge);
        }
        let events = sse_reader.push_bytes(&data)?;
        for event in events {
            event_count = event_count.saturating_add(1);
            if ctx.progress.is_some() && event_count > 65536 {
                return Err(RequestClientError::StreamOutputTooLarge);
            }
            process_hpke_sse_event(
                ctx.endpoint,
                event,
                &mut opener,
                &aad_prefix,
                &mut digest,
                &mut seen_responses_terminal,
                &mut output,
                &mut receipt,
            )?;
            if let Some(tx) = ctx.progress {
                forward_delta(ctx.endpoint, tx, &mut output, &mut held).await?;
            }
        }
    }
    sse_reader.finish()?;
    if ctx.progress.is_some() {
        output.chunks = held;
    }

    if !opener.is_completed() {
        return Err(RequestClientError::InvalidSse(
            "HPKE stream closed before terminal fin chunk",
        ));
    }
    if ctx.endpoint == CliEndpoint::Responses && !seen_responses_terminal {
        return Err(RequestClientError::InvalidSse(
            "Responses HPKE stream ended before terminal response event",
        ));
    }
    let receipt = receipt.ok_or(RequestClientError::MissingReceipt)?;
    let expected_digest = digest.finalize_hex()?;

    if ctx.verify_receipt {
        verify_receipt_checks(
            &receipt,
            ctx.verifying_key,
            ctx.request_id,
            ctx.grant_id,
            ctx.expected_model,
            ctx.bundle,
            Some(&expected_digest),
        )?;
    }

    Ok((output, Some(receipt)))
}

fn stream_opener(
    session: HpkeClientSession,
    response_enc: [u8; 32],
    ctx: &RequestVerificationContext<'_>,
) -> Result<(StreamOpener, Vec<u8>), RequestClientError> {
    Ok(match session {
        HpkeClientSession::Pq { key, hash, .. } => {
            if response_enc != hash {
                return Err(RequestClientError::ModeMismatch(
                    "X-Wing stream binding mismatch",
                ));
            }
            (
                StreamOpener::Pq(key.into_stream_opener()),
                ballast_core::schema::pq_response_aad(
                    ctx.request_id,
                    ctx.grant_id,
                    ctx.bundle.assurance_tier,
                    &hash,
                    true,
                )?,
            )
        }
        HpkeClientSession::Classical {
            response_keypair,
            request_enc,
        } => (
            StreamOpener::Classical(setup_base_stream_recipient(
                &response_enc,
                response_keypair.secret(),
            )?),
            build_hpke_stream_aad_prefix(
                ctx.request_id,
                ctx.grant_id,
                ctx.bundle.assurance_tier,
                &request_enc,
            )?,
        ),
    })
}
enum StreamOpener {
    Classical(ballast_crypto::hpke::StreamRecipientContext),
    Pq(ballast_crypto::hpke_pq::PqStreamOpener),
}
impl StreamOpener {
    fn is_completed(&self) -> bool {
        match self {
            Self::Classical(c) => c.is_completed(),
            Self::Pq(c) => c.is_completed(),
        }
    }
    fn next_seq(&self) -> u64 {
        match self {
            Self::Classical(c) => c.next_seq(),
            Self::Pq(c) => c.next_seq(),
        }
    }
    fn open_chunk(
        &mut self,
        aad: &[u8],
        ct: &[u8],
        fin: bool,
    ) -> Result<Zeroizing<Vec<u8>>, CryptoError> {
        match self {
            Self::Classical(c) => c.open_chunk(aad, ct, fin),
            Self::Pq(c) => c.open_chunk(aad, ct, fin),
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn process_hpke_sse_event(
    endpoint: CliEndpoint,
    event: ParsedSseEvent,
    opener: &mut StreamOpener,
    aad_prefix: &[u8],
    digest: &mut HpkeStreamDigest,
    seen_responses_terminal: &mut bool,
    output: &mut VerifiedOutput,
    receipt: &mut Option<InferenceReceiptV1>,
) -> Result<(), RequestClientError> {
    if opener.is_completed() {
        if receipt.is_some() {
            return Err(RequestClientError::InvalidSse(
                "unexpected trailing SSE event after oags_receipt",
            ));
        }
        if event.event.as_deref() != Some("oags_receipt") {
            return Err(RequestClientError::InvalidSse(
                "expected event: oags_receipt after terminal fin chunk",
            ));
        }
        let data = event.data.ok_or(RequestClientError::InvalidSse(
            "oags_receipt event missing data payload",
        ))?;
        let parsed: InferenceReceiptV1 = parse_json_no_duplicate_keys(data.as_bytes())?;
        *receipt = Some(parsed);
        return Ok(());
    }

    if !event.has_non_comment_fields {
        return Ok(());
    }
    if event.event.as_deref() != Some("hpke_chunk") {
        return Err(RequestClientError::InvalidSse(
            "expected event: hpke_chunk before terminal fin",
        ));
    }
    let data = event.data.ok_or(RequestClientError::InvalidSse(
        "hpke_chunk event missing data payload",
    ))?;
    let chunk: HpkeStreamChunkV1 = parse_json_no_duplicate_keys(data.as_bytes())?;
    chunk.validate()?;
    if chunk.seq != opener.next_seq() {
        return Err(RequestClientError::InvalidSse(
            "hpke_chunk sequence number out of order",
        ));
    }
    let ct = STANDARD
        .decode(&chunk.ciphertext_base64)
        .map_err(|_| RequestClientError::InvalidSse("malformed base64 in hpke_chunk"))?;

    let plaintext = opener.open_chunk(aad_prefix, &ct, chunk.fin)?;
    digest.update(chunk.seq, chunk.fin, &ct)?;

    if chunk.fin {
        if endpoint == CliEndpoint::Responses && !*seen_responses_terminal {
            return Err(RequestClientError::InvalidSse(
                "Responses HPKE stream ended before terminal response event",
            ));
        }
        if endpoint == CliEndpoint::Messages {
            let event = parse_sse_event(
                plaintext
                    .strip_suffix(b"\n\n")
                    .ok_or(RequestClientError::InvalidSse("missing message stop"))?,
            )?;
            if !validate_message_event(&event)? {
                return Err(RequestClientError::InvalidSse("missing message stop"));
            }
            return output.push_chunk(Zeroizing::new(MESSAGE_STOP.to_vec()));
        }
        if plaintext.as_slice() != b"data: [DONE]\n\n" {
            return Err(RequestClientError::InvalidSse(
                "terminal hpke_chunk was not data: [DONE]",
            ));
        }
        output.push_chunk(Zeroizing::new(b"data: [DONE]\n\n".to_vec()))?;
    } else {
        if endpoint == CliEndpoint::Responses && *seen_responses_terminal {
            return Err(RequestClientError::InvalidSse(
                "unexpected Responses SSE event after terminal response event",
            ));
        }
        let stripped = strip_leading_sse_comments(&plaintext);
        let is_terminal_resp =
            validate_non_final_hpke_frame(endpoint, stripped, output.progressive)?;
        if is_terminal_resp {
            *seen_responses_terminal = true;
        }
        let out_chunk = if stripped.len() == plaintext.len() {
            plaintext
        } else {
            Zeroizing::new(stripped.to_vec())
        };
        output.push_chunk(out_chunk)?;
    }

    Ok(())
}

const fn max_client_sse_event_bytes(endpoint: CliEndpoint) -> usize {
    match endpoint {
        CliEndpoint::Responses => MAX_CLIENT_RESPONSES_SSE_EVENT_BYTES,
        CliEndpoint::Chat
        | CliEndpoint::Completions
        | CliEndpoint::Embeddings
        | CliEndpoint::Rerank
        | CliEndpoint::Messages => MAX_CLIENT_SSE_EVENT_BYTES,
    }
}

fn is_allowlisted_responses_sse_event(name: &str) -> bool {
    matches!(
        name,
        "response.created"
            | "response.in_progress"
            | "response.output_item.added"
            | "response.content_part.added"
            | "response.output_text.delta"
            | "response.output_text.done"
            | "response.content_part.done"
            | "response.function_call_arguments.delta"
            | "response.function_call_arguments.done"
            | "response.output_item.done"
            | "response.completed"
            | "response.incomplete"
    )
}

fn is_terminal_responses_sse_event(name: &str) -> bool {
    matches!(name, "response.completed" | "response.incomplete")
}

#[derive(serde::Deserialize)]
struct ResponsesEventTypeTag<'a> {
    #[serde(rename = "type", borrow)]
    kind: std::borrow::Cow<'a, str>,
}

fn validate_responses_sse_payload(
    expected_event: &str,
    payload: &str,
    progressive: bool,
) -> Result<bool, RequestClientError> {
    if !(is_allowlisted_responses_sse_event(expected_event)
        || (progressive && expected_event == "response.failed"))
    {
        return Err(RequestClientError::InvalidSse(
            "unexpected Responses SSE event name",
        ));
    }
    if payload.trim() == "[DONE]" || !payload.starts_with('{') {
        return Err(RequestClientError::InvalidSse(
            "Responses SSE frame must contain a JSON object",
        ));
    }
    let parsed: ResponsesEventTypeTag<'_> = serde_json::from_str(payload)
        .map_err(|_| RequestClientError::InvalidSse("malformed JSON in Responses SSE frame"))?;
    if parsed.kind.as_ref() != expected_event {
        return Err(RequestClientError::InvalidSse(
            "Responses SSE event name does not match payload type",
        ));
    }
    Ok(is_terminal_responses_sse_event(expected_event) || expected_event == "response.failed")
}

const MESSAGE_STOP: &[u8] = b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
fn validate_message_event(e: &ParsedSseEvent) -> Result<bool, RequestClientError> {
    let bad = RequestClientError::InvalidSse("invalid message event");
    let name = e
        .event
        .as_deref()
        .ok_or(RequestClientError::InvalidSse("missing message event"))?;
    let data = e.data.as_ref().ok_or(RequestClientError::MissingReceipt)?;
    let v = ZeroizingValue(parse_json_no_duplicate_keys::<Value>(data.as_bytes())?);
    if !matches!(
        name,
        "message_start"
            | "content_block_start"
            | "content_block_delta"
            | "content_block_stop"
            | "ping"
            | "message_delta"
            | "message_stop"
    ) || v.get("type").and_then(Value::as_str) != Some(name)
        || ballast_proxy::has_tool_delta(&v)
    {
        return Err(bad);
    }
    Ok(name == "message_stop")
}
fn validate_non_final_hpke_frame(
    endpoint: CliEndpoint,
    stripped: &[u8],
    progressive: bool,
) -> Result<bool, RequestClientError> {
    let inner = stripped
        .strip_suffix(b"\r\n\r\n")
        .or_else(|| stripped.strip_suffix(b"\n\n"))
        .ok_or(RequestClientError::InvalidSse(
            "non-final HPKE frame missing SSE delimiter",
        ))?;
    if frame_boundary_from(inner, 0).is_some() {
        return Err(RequestClientError::InvalidSse(
            "non-final HPKE chunk contains multiple SSE frames",
        ));
    }
    if endpoint == CliEndpoint::Messages {
        if validate_message_event(&parse_sse_event(inner)?)? {
            return Err(RequestClientError::InvalidSse("early message stop"));
        }
        return Ok(false);
    }
    if endpoint == CliEndpoint::Responses {
        let parsed = parse_sse_event(inner)?;
        let Some(ev_name) = parsed.event.as_deref() else {
            return Err(RequestClientError::InvalidSse(
                "Responses HPKE frame missing SSE event header",
            ));
        };
        let Some(payload) = parsed.data else {
            return Err(RequestClientError::InvalidSse(
                "Responses HPKE frame missing data payload",
            ));
        };
        return validate_responses_sse_payload(ev_name, &payload, progressive);
    }
    let text = std::str::from_utf8(inner)
        .map_err(|_| RequestClientError::InvalidSse("non-final HPKE frame is not valid UTF-8"))?;
    if text.starts_with("event:") || text.contains("\nevent:") {
        return Err(RequestClientError::InvalidSse(
            "unexpected SSE event header in non-final HPKE chunk",
        ));
    }
    let payload = text
        .strip_prefix("data:")
        .map(|rest| rest.strip_prefix(' ').unwrap_or(rest))
        .ok_or(RequestClientError::InvalidSse(
            "non-final HPKE frame must begin with data:",
        ))?;
    if payload.trim() == "[DONE]" {
        return Err(RequestClientError::InvalidSse(
            "premature [DONE] in non-final HPKE chunk",
        ));
    }
    if !payload.starts_with('{') {
        return Err(RequestClientError::InvalidSse(
            "non-final HPKE frame must contain a JSON object",
        ));
    }
    serde_json::from_str::<serde::de::IgnoredAny>(payload)
        .map_err(|_| RequestClientError::InvalidSse("malformed JSON in non-final HPKE frame"))?;
    Ok(false)
}

async fn handle_plaintext_stream(
    response: hyper::Response<hyper::body::Incoming>,
    ctx: &RequestVerificationContext<'_>,
) -> Result<(VerifiedOutput, Option<InferenceReceiptV1>), RequestClientError> {
    let headers = response.headers().clone();
    if header_media_type(&headers).as_deref() != Some("text/event-stream") {
        return Err(RequestClientError::ModeMismatch(
            "expected text/event-stream for plaintext streaming response",
        ));
    }
    if headers.contains_key(HPKE_STREAM_HEADER) {
        return Err(RequestClientError::ModeMismatch(
            "received HPKE stream header on plaintext request",
        ));
    }

    let mut digest = ballast_crypto::receipt::PlainStreamDigest::default();
    let mut output = VerifiedOutput::stream(ctx.progress.is_some());
    let mut seen_done = false;
    let mut seen_responses_terminal = false;
    let mut receipt: Option<InferenceReceiptV1> = None;
    let mut held = Vec::new();
    let mut event_count = 0usize;
    let mut wire_bytes = 0usize;
    let mut sse_reader = SseEventReader::with_limit(max_client_sse_event_bytes(ctx.endpoint));

    let mut body = response.into_body();
    while let Some(frame_res) = body.frame().await {
        let frame = frame_res.map_err(|err| RequestClientError::Http(err.to_string()))?;
        let Ok(data) = frame.into_data() else {
            continue;
        };
        wire_bytes = wire_bytes.saturating_add(data.len());
        if ctx.progress.is_some() && wire_bytes > 32 * 1024 * 1024 {
            return Err(RequestClientError::StreamOutputTooLarge);
        }
        let events = sse_reader.push_bytes(&data)?;
        for event in events {
            event_count = event_count.saturating_add(1);
            if ctx.progress.is_some() && event_count > 65536 {
                return Err(RequestClientError::StreamOutputTooLarge);
            }
            process_plaintext_sse_event(
                ctx.endpoint,
                event,
                &mut seen_done,
                &mut seen_responses_terminal,
                &mut output,
                &mut receipt,
            )?;
            if let Some(tx) = ctx.progress {
                if let Some(frame) = output.chunks.last() {
                    digest.update(frame);
                }
                forward_delta(ctx.endpoint, tx, &mut output, &mut held).await?;
            }
        }
    }
    sse_reader.finish()?;
    if ctx.progress.is_some() {
        output.chunks = held;
    }

    if !seen_done {
        return Err(RequestClientError::InvalidSse(
            "plaintext stream closed before [DONE]",
        ));
    }
    if ctx.endpoint == CliEndpoint::Responses && !seen_responses_terminal {
        return Err(RequestClientError::InvalidSse(
            "Responses SSE stream closed before terminal response event",
        ));
    }
    let receipt = receipt.ok_or(RequestClientError::MissingReceipt)?;

    if ctx.verify_receipt {
        verify_receipt_checks(
            &receipt,
            ctx.verifying_key,
            ctx.request_id,
            ctx.grant_id,
            ctx.expected_model,
            ctx.bundle,
            ctx.progress.map(|_| digest.finish()).as_deref(),
        )?;
    }

    Ok((output, Some(receipt)))
}

fn push_message(
    event: ParsedSseEvent,
    seen_done: &mut bool,
    output: &mut VerifiedOutput,
) -> Result<(), RequestClientError> {
    *seen_done = validate_message_event(&event)?;
    let name = event
        .event
        .as_deref()
        .ok_or(RequestClientError::MissingReceipt)?;
    let data = event.data.ok_or(RequestClientError::MissingReceipt)?;
    let mut frame = Zeroizing::new(format!("event: {name}\n").into_bytes());
    for line in data.lines() {
        frame.extend_from_slice(b"data: ");
        frame.extend_from_slice(line.as_bytes());
        frame.push(b'\n');
    }
    frame.push(b'\n');
    output.push_chunk(frame)
}
fn process_plaintext_sse_event(
    endpoint: CliEndpoint,
    event: ParsedSseEvent,
    seen_done: &mut bool,
    seen_responses_terminal: &mut bool,
    output: &mut VerifiedOutput,
    receipt: &mut Option<InferenceReceiptV1>,
) -> Result<(), RequestClientError> {
    if *seen_done {
        if receipt.is_some() {
            return Err(RequestClientError::InvalidSse(
                "unexpected trailing SSE event after oags_receipt",
            ));
        }
        if event.event.as_deref() != Some("oags_receipt") {
            return Err(RequestClientError::InvalidSse(
                "expected event: oags_receipt after [DONE]",
            ));
        }
        let data = event.data.ok_or(RequestClientError::InvalidSse(
            "oags_receipt event missing data payload",
        ))?;
        let parsed: InferenceReceiptV1 = parse_json_no_duplicate_keys(data.as_bytes())?;
        *receipt = Some(parsed);
        return Ok(());
    }

    if !event.has_non_comment_fields {
        return Ok(());
    }
    if endpoint == CliEndpoint::Messages {
        return push_message(event, seen_done, output);
    }
    if event.event.is_none() && event.data.as_deref().map(String::as_str) == Some("[DONE]") {
        if endpoint == CliEndpoint::Responses && !*seen_responses_terminal {
            return Err(RequestClientError::InvalidSse(
                "Responses SSE stream sent [DONE] before terminal response event",
            ));
        }
        *seen_done = true;
        output.push_chunk(Zeroizing::new(b"data: [DONE]\n\n".to_vec()))?;
        return Ok(());
    }

    if endpoint == CliEndpoint::Responses {
        if *seen_responses_terminal {
            return Err(RequestClientError::InvalidSse(
                "unexpected Responses SSE event after terminal response event",
            ));
        }
        let Some(ev_name) = event.event.as_deref() else {
            return Err(RequestClientError::InvalidSse(
                "Responses SSE frame missing event header before [DONE]",
            ));
        };
        let Some(data) = event.data else {
            return Err(RequestClientError::InvalidSse(
                "Responses SSE event missing data payload",
            ));
        };
        if validate_responses_sse_payload(ev_name, &data, output.progressive)? {
            *seen_responses_terminal = true;
        }
        let line_count = data.split('\n').count();
        let cap = 7usize
            .saturating_add(ev_name.len())
            .saturating_add(1)
            .saturating_add(data.len())
            .saturating_add(line_count.saturating_mul(7))
            .saturating_add(1);
        let mut frame_buf = Zeroizing::new(Vec::with_capacity(cap));
        frame_buf.extend_from_slice(b"event: ");
        frame_buf.extend_from_slice(ev_name.as_bytes());
        frame_buf.push(b'\n');
        for line in data.split('\n') {
            frame_buf.extend_from_slice(b"data: ");
            frame_buf.extend_from_slice(line.as_bytes());
            frame_buf.push(b'\n');
        }
        frame_buf.push(b'\n');
        output.push_chunk(frame_buf)?;
        return Ok(());
    }

    if event.event.is_some() {
        return Err(RequestClientError::InvalidSse(
            "unexpected named SSE event before [DONE]",
        ));
    }
    let Some(data) = event.data else {
        return Ok(());
    };
    if data.as_str() == "[DONE]" {
        *seen_done = true;
        output.push_chunk(Zeroizing::new(b"data: [DONE]\n\n".to_vec()))?;
        return Ok(());
    }

    let line_count = data.split('\n').count();
    let cap = data
        .len()
        .saturating_add(line_count.saturating_mul(7))
        .saturating_add(1);
    let mut frame_buf = Zeroizing::new(Vec::with_capacity(cap));
    for line in data.split('\n') {
        frame_buf.extend_from_slice(b"data: ");
        frame_buf.extend_from_slice(line.as_bytes());
        frame_buf.push(b'\n');
    }
    frame_buf.push(b'\n');
    output.push_chunk(frame_buf)?;
    Ok(())
}

/// Strips leading WHATWG SSE comment lines (`: ...\n` / `: ...\r\n`) used for length-hiding padding.
pub(crate) fn strip_leading_sse_comments(mut bytes: &[u8]) -> &[u8] {
    while bytes.starts_with(b":") {
        if let Some(pos) = bytes.iter().position(|b| *b == b'\n') {
            if let Some(rest) = bytes.get(pos.saturating_add(1)..) {
                bytes = rest;
            } else {
                return &[];
            }
        } else {
            return &[];
        }
    }
    bytes
}

struct ParsedSseEvent {
    event: Option<String>,
    data: Option<Zeroizing<String>>,
    has_non_comment_fields: bool,
}

struct SseEventReader {
    pending: Zeroizing<Vec<u8>>,
    scan_offset: usize,
    max_event_bytes: usize,
}

impl Default for SseEventReader {
    fn default() -> Self {
        Self::with_limit(MAX_CLIENT_SSE_EVENT_BYTES)
    }
}

impl SseEventReader {
    fn with_limit(max_event_bytes: usize) -> Self {
        Self {
            pending: Zeroizing::new(Vec::new()),
            scan_offset: 0,
            max_event_bytes,
        }
    }

    fn push_bytes(&mut self, chunk: &[u8]) -> Result<Vec<ParsedSseEvent>, RequestClientError> {
        let mut events = Vec::new();
        let mut rest = chunk;
        loop {
            loop {
                let scan_start = self.scan_offset.saturating_sub(3);
                let Some((end, delimiter)) = frame_boundary_from(&self.pending, scan_start) else {
                    self.scan_offset = self.pending.len();
                    break;
                };
                if end > self.max_event_bytes {
                    return Err(RequestClientError::SseEventTooLarge);
                }
                let frame = self
                    .pending
                    .get(..end)
                    .ok_or(RequestClientError::InvalidSse("invalid SSE frame slice"))?;
                let parsed = parse_sse_event(frame)?;
                events.push(parsed);
                self.pending.drain(..end.saturating_add(delimiter));
                self.scan_offset = 0;
            }
            if rest.is_empty() {
                if self.pending.len() > self.max_event_bytes {
                    let tail = self.pending.get(self.max_event_bytes..).unwrap_or_default();
                    if !is_partial_delimiter_tail(tail) {
                        return Err(RequestClientError::SseEventTooLarge);
                    }
                }
                break;
            }
            let max_buf = self.max_event_bytes.saturating_add(MAX_SSE_DELIMITER_BYTES);
            if self.pending.len() >= max_buf {
                return Err(RequestClientError::SseEventTooLarge);
            }
            let room = max_buf.saturating_sub(self.pending.len());
            let take = room.min(rest.len());
            let (piece, tail) = rest.split_at(take);
            self.pending.extend_from_slice(piece);
            rest = tail;
        }
        Ok(events)
    }

    fn finish(&mut self) -> Result<(), RequestClientError> {
        if !self.pending.is_empty() {
            return Err(RequestClientError::InvalidSse(
                "incomplete SSE event at EOF",
            ));
        }
        Ok(())
    }
}

fn is_partial_delimiter_tail(tail: &[u8]) -> bool {
    !tail.is_empty()
        && tail.len() < MAX_SSE_DELIMITER_BYTES
        && (b"\r\n\r\n".starts_with(tail) || b"\n\n".starts_with(tail))
}

fn frame_boundary_from(buf: &[u8], start: usize) -> Option<(usize, usize)> {
    (start..buf.len()).find_map(|index| {
        let rest = buf.get(index..)?;
        if rest.starts_with(b"\r\n\r\n") {
            Some((index, 4))
        } else if rest.starts_with(b"\n\n") {
            Some((index, 2))
        } else {
            None
        }
    })
}

fn parse_sse_event(frame: &[u8]) -> Result<ParsedSseEvent, RequestClientError> {
    let text =
        std::str::from_utf8(frame).map_err(|_| RequestClientError::InvalidSse("non-UTF-8 SSE"))?;
    let mut event: Option<String> = None;
    let mut data: Option<Zeroizing<String>> = None;
    let mut has_non_comment_fields = false;

    for raw_line in text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        if let Some(val) = line.strip_prefix("event:") {
            if event.is_some() {
                return Err(RequestClientError::InvalidSse(
                    "duplicate event field in SSE frame",
                ));
            }
            let trimmed = val.strip_prefix(' ').unwrap_or(val);
            event = Some(trimmed.to_owned());
            has_non_comment_fields = true;
        } else if let Some(val) = line.strip_prefix("data:") {
            let piece = val.strip_prefix(' ').unwrap_or(val);
            match &mut data {
                Some(existing) => {
                    existing.push('\n');
                    existing.push_str(piece);
                }
                None => {
                    data = Some(Zeroizing::new(piece.to_owned()));
                }
            }
            has_non_comment_fields = true;
        } else if line.starts_with("id:") || line.starts_with("retry:") {
            has_non_comment_fields = true;
        } else {
            return Err(RequestClientError::InvalidSse("unrecognized SSE field"));
        }
    }

    Ok(ParsedSseEvent {
        event,
        data,
        has_non_comment_fields,
    })
}

/// Verifies all mandatory OAGS receipt signature and metadata bindings.
pub(crate) fn verify_receipt_checks(
    receipt: &InferenceReceiptV1,
    verifying_key: &[u8; 32],
    expected_request_id: &str,
    expected_grant_id: &str,
    expected_model: &str,
    bundle: &AttestationBundleV1,
    expected_envelope_sha256: Option<&str>,
) -> Result<(), RequestClientError> {
    ballast_crypto::receipt::verify_bound_receipt(
        verifying_key,
        receipt,
        bundle.mldsa87_verifying_key_base64.as_deref(),
    )?;

    if receipt.request_id != expected_request_id {
        return Err(RequestClientError::ReceiptVerificationFailed(
            "receipt request_id does not match sent request_id",
        ));
    }
    if receipt.grant_id != expected_grant_id {
        return Err(RequestClientError::ReceiptVerificationFailed(
            "receipt grant_id does not match OAGS grant",
        ));
    }
    if receipt.model_id != expected_model {
        return Err(RequestClientError::ReceiptVerificationFailed(
            "receipt model_id does not match requested model",
        ));
    }
    verify_receipt_against_boot_bundle(receipt, bundle).map_err(|err| match err {
        CryptoError::Ledger(reason) => RequestClientError::ReceiptVerificationFailed(reason),
        other => RequestClientError::Crypto(other),
    })?;
    if !matches!(
        receipt.outcome,
        ReceiptOutcome::Succeeded | ReceiptOutcome::UsageUnknown
    ) {
        return Err(RequestClientError::ReceiptVerificationFailed(
            "receipt outcome is not succeeded or usage_unknown",
        ));
    }
    if let Some(expected_digest) = expected_envelope_sha256 {
        if receipt.response_envelope_sha256.as_deref() != Some(expected_digest) {
            return Err(RequestClientError::ReceiptVerificationFailed(
                "receipt response_envelope_sha256 mismatch",
            ));
        }
    }
    Ok(())
}

fn parse_receipt_header(headers: &HeaderMap) -> Result<InferenceReceiptV1, RequestClientError> {
    let raw = headers
        .get(RECEIPT_HEADER)
        .ok_or(RequestClientError::MissingReceipt)?;
    if raw.len() > ballast_crypto::receipt::MAX_RECEIPT_HEADER_BYTES {
        return Err(RequestClientError::InvalidResponseHeader(RECEIPT_HEADER));
    }
    let raw_str = raw
        .to_str()
        .map_err(|_| RequestClientError::InvalidResponseHeader(RECEIPT_HEADER))?
        .trim();
    if raw_str.starts_with('{') {
        let receipt: InferenceReceiptV1 = parse_json_no_duplicate_keys(raw_str.as_bytes())?;
        return Ok(receipt);
    }
    let decoded = URL_SAFE_NO_PAD
        .decode(raw_str)
        .or_else(|_| STANDARD.decode(raw_str))
        .map_err(|_| RequestClientError::InvalidResponseHeader(RECEIPT_HEADER))?;
    let receipt: InferenceReceiptV1 = parse_json_no_duplicate_keys(&decoded)?;
    Ok(receipt)
}

fn header_media_type(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get(header::CONTENT_TYPE)?.to_str().ok()?;
    let essence = raw.split(';').next()?;
    Some(essence.trim().to_ascii_lowercase())
}

pub(crate) fn validate_base_origin_url(
    raw_url: &str,
) -> Result<(ParsedHttpsUrl, String), RequestClientError> {
    let parsed = parse_https_url(raw_url)?;
    let rest = raw_url
        .strip_prefix("https://")
        .ok_or(AttestClientError::NonHttpsUrl)?;
    if let Some((_, tail)) = rest.split_once('/') {
        if !tail.is_empty() {
            return Err(RequestClientError::InvalidArgument(
                "--url must be a base https://host[:port] URL without a path",
            ));
        }
    }
    let origin = format!("https://{}", parsed.host_header);
    Ok((parsed, origin))
}

pub(crate) struct LoadedGrant {
    pub(crate) token: Zeroizing<String>,
    pub(crate) grant_id: String,
    pub(crate) audience: String,
    pub(crate) allowed_models: Vec<String>,
    pub(crate) min_assurance_tier: AssuranceTier,
    pub(crate) not_before_unix: u64,
    pub(crate) expires_at_unix: u64,
}

impl LoadedGrant {
    #[must_use]
    pub(crate) const fn is_currently_valid(&self, now_unix: u64) -> bool {
        now_unix >= self.not_before_unix && now_unix <= self.expires_at_unix
    }
}

impl fmt::Debug for LoadedGrant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedGrant")
            .field("token", &"[REDACTED]")
            .field("grant_id", &self.grant_id)
            .field("audience", &self.audience)
            .field("allowed_models", &self.allowed_models)
            .field("min_assurance_tier", &self.min_assurance_tier)
            .field("not_before_unix", &self.not_before_unix)
            .field("expires_at_unix", &self.expires_at_unix)
            .finish()
    }
}

pub(crate) fn trim_zeroizing_string(raw: Zeroizing<String>) -> Zeroizing<String> {
    let trimmed = raw.trim();
    if trimmed.len() == raw.len() {
        raw
    } else {
        Zeroizing::new(trimmed.to_owned())
    }
}

pub(crate) fn parse_grant_token(
    token: Zeroizing<String>,
) -> Result<LoadedGrant, RequestClientError> {
    if token.is_empty() {
        return Err(RequestClientError::InvalidGrant("grant token is empty"));
    }
    if token.len() > MAX_GRANT_ENVELOPE_BYTES {
        return Err(RequestClientError::InvalidGrant(
            "grant token exceeds 8 KiB limit",
        ));
    }

    let mut parts = token.split('.');
    let (Some(payload_b64), Some(sig_b64), None) = (parts.next(), parts.next(), parts.next())
    else {
        return Err(RequestClientError::InvalidGrant(
            "grant envelope must have exactly two segments",
        ));
    };
    if payload_b64.is_empty() || sig_b64.is_empty() {
        return Err(RequestClientError::InvalidGrant(
            "grant envelope contains empty segment",
        ));
    }

    let raw_payload = Zeroizing::new(
        URL_SAFE_NO_PAD
            .decode(payload_b64)
            .map_err(|_| RequestClientError::InvalidGrant("grant payload is not base64url"))?,
    );
    let grant: OagsInferenceGrantV1 = parse_json_no_duplicate_keys(&raw_payload)?;
    grant.validate_fields()?;

    Ok(LoadedGrant {
        token,
        grant_id: grant.grant_id,
        audience: grant.audience,
        allowed_models: grant.allowed_models,
        min_assurance_tier: grant.min_assurance_tier,
        not_before_unix: grant.not_before_unix,
        expires_at_unix: grant.expires_at_unix,
    })
}

fn load_grant(
    grant_file: Option<&Path>,
    env_override: Option<&str>,
) -> Result<LoadedGrant, RequestClientError> {
    let token = match grant_file {
        Some(path) => {
            let bytes = read_file_capped_zeroizing(path, MAX_CLI_FILE_BYTES)?;
            let raw = std::str::from_utf8(&bytes)
                .map_err(|_| RequestClientError::InvalidGrant("grant file is not valid UTF-8"))?;
            Zeroizing::new(raw.trim().to_owned())
        }
        None => match env_override {
            Some(val) => Zeroizing::new(val.trim().to_owned()),
            None => match std::env::var(GRANT_ENV_VAR) {
                Ok(val) => trim_zeroizing_string(Zeroizing::new(val)),
                Err(_) => return Err(RequestClientError::MissingGrant),
            },
        },
    };
    parse_grant_token(token)
}

fn read_utf8_capped(path: &Path) -> Result<Zeroizing<String>, RequestClientError> {
    let bytes = read_file_capped_zeroizing(path, MAX_CLI_FILE_BYTES)?;
    let s = String::from_utf8(bytes.to_vec()).map_err(|_| RequestClientError::InvalidInputUtf8)?;
    Ok(Zeroizing::new(s))
}

fn read_stdin_utf8_capped(
    stdin_override: Option<&[u8]>,
) -> Result<Zeroizing<String>, RequestClientError> {
    let bytes = if let Some(slice) = stdin_override {
        if u64::try_from(slice.len()).is_ok_and(|len| len > MAX_CLI_FILE_BYTES) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "input exceeded 1 MiB size limit",
            )
            .into());
        }
        Zeroizing::new(slice.to_vec())
    } else {
        let stdin = std::io::stdin();
        let lock = stdin.lock();
        read_reader_capped(lock, MAX_CLI_FILE_BYTES)?
    };
    let s = String::from_utf8(bytes.to_vec()).map_err(|_| RequestClientError::InvalidInputUtf8)?;
    Ok(Zeroizing::new(s))
}

fn validate_endpoint_flags(cfg: &RequestConfig<'_>) -> Result<(), RequestClientError> {
    if cfg.max_tokens == Some(0) {
        return Err(RequestClientError::InvalidArgument(
            "--max-tokens must be greater than zero",
        ));
    }
    if cfg.endpoint == CliEndpoint::Embeddings {
        if cfg.stream {
            return Err(RequestClientError::InvalidArgument(
                "--stream is not supported for embeddings",
            ));
        }
        if cfg.max_tokens.is_some() {
            return Err(RequestClientError::InvalidArgument(
                "--max-tokens is not supported for embeddings",
            ));
        }
        if cfg.system_file.is_some() {
            return Err(RequestClientError::InvalidArgument(
                "--system-file is only supported for --endpoint chat",
            ));
        }
    }
    if cfg.endpoint == CliEndpoint::Completions && cfg.system_file.is_some() {
        return Err(RequestClientError::InvalidArgument(
            "--system-file is only supported for --endpoint chat or responses",
        ));
    }
    Ok(())
}

struct BuiltRequestPayload {
    body: Zeroizing<Vec<u8>>,
    model: String,
    stream: bool,
}

fn build_request_payload(
    cfg: &RequestConfig<'_>,
    stdin_override: Option<&[u8]>,
) -> Result<BuiltRequestPayload, RequestClientError> {
    validate_endpoint_flags(cfg)?;

    let source_count = [
        cfg.prompt_file.is_some(),
        cfg.prompt_stdin,
        cfg.body_file.is_some(),
    ]
    .into_iter()
    .filter(|present| *present)
    .count();
    if source_count == 0 {
        return Err(RequestClientError::InvalidArgument(
            "specify one of --prompt-file, --prompt-stdin, or --body-file",
        ));
    }
    if source_count > 1 {
        return Err(RequestClientError::InvalidArgument(
            "--prompt-file, --prompt-stdin, and --body-file are mutually exclusive",
        ));
    }

    if let Some(body_path) = cfg.body_file {
        if cfg.system_file.is_some() {
            return Err(RequestClientError::InvalidArgument(
                "--system-file cannot be combined with --body-file",
            ));
        }
        return build_body_file_payload(cfg, body_path);
    }

    let model = cfg
        .model
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .ok_or(RequestClientError::InvalidArgument(
            "--model is required unless --body-file is provided",
        ))?
        .to_owned();

    let prompt = match cfg.prompt_file {
        Some(path) => read_utf8_capped(path)?,
        None => read_stdin_utf8_capped(stdin_override)?,
    };
    let system_prompt = match cfg.system_file {
        Some(sys_path) => Some(read_utf8_capped(sys_path)?),
        None => None,
    };

    serialize_prompt_request(
        cfg.endpoint,
        model,
        &prompt,
        system_prompt.as_deref().map(String::as_str),
        cfg.max_tokens,
        cfg.stream,
    )
}

fn serialize_prompt_request(
    endpoint: CliEndpoint,
    model: String,
    prompt: &str,
    system_prompt: Option<&str>,
    max_tokens: Option<u32>,
    stream: bool,
) -> Result<BuiltRequestPayload, RequestClientError> {
    let stream_options = stream.then_some(StreamOptionsV1 {
        include_usage: Some(true),
    });
    let max_tokens = max_tokens.map(u64::from);
    let model_for_payload = model.clone();

    let serialized = match endpoint {
        CliEndpoint::Chat => {
            let mut messages = Vec::new();
            if let Some(sys) = system_prompt {
                messages.push(ChatMessage {
                    role: ChatMessageRole::System,
                    content: Some(ballast_core::schema::ChatContentV1::Text(sys.to_owned())),
                    tool_call_id: None,
                    tool_calls: None,
                    name: None,
                });
            }
            messages.push(ChatMessage {
                role: ChatMessageRole::User,
                content: Some(ballast_core::schema::ChatContentV1::Text(prompt.to_owned())),
                tool_call_id: None,
                tool_calls: None,
                name: None,
            });
            let req = ChatCompletionRequestV1 {
                reasoning_effort: None,
                model: model_for_payload,
                messages,
                max_tokens,
                max_completion_tokens: None,
                temperature: None,
                top_p: None,
                seed: None,
                response_format: None,
                tools: None,
                tool_choice: None,
                parallel_tool_calls: None,
                stream: stream.then_some(true),
                stream_options,
                stop: None,
                cache_salt: None,
            };
            serde_json::to_vec(&req).map_err(|err| RequestClientError::Http(err.to_string()))?
        }
        CliEndpoint::Completions => {
            let req = CompletionRequestV1 {
                model: model_for_payload,
                prompt: CompletionPrompt::Single(prompt.to_owned()),
                max_tokens,
                stream: stream.then_some(true),
                stream_options,
                temperature: None,
                top_p: None,
                stop: None,
            };
            serde_json::to_vec(&req).map_err(|err| RequestClientError::Http(err.to_string()))?
        }
        CliEndpoint::Embeddings => {
            let req = EmbeddingRequestV1 {
                model: model_for_payload,
                input: EmbeddingInput::Single(prompt.to_owned()),
                encoding_format: None,
                dimensions: None,
            };
            serde_json::to_vec(&req).map_err(|err| RequestClientError::Http(err.to_string()))?
        }
        CliEndpoint::Messages | CliEndpoint::Rerank => {
            return Err(RequestClientError::InvalidArgument("use --body-file"))
        }
        CliEndpoint::Responses => {
            let req = ResponsesRequestV1 {
                reasoning: None,
                model: model_for_payload,
                input: ResponsesInputV1::Text(prompt.to_owned()),
                instructions: system_prompt.map(ToOwned::to_owned),
                max_output_tokens: max_tokens.and_then(|v| u32::try_from(v).ok()),
                temperature: None,
                top_p: None,
                tools: None,
                tool_choice: None,
                parallel_tool_calls: None,
                text: None,
                store: Some(false),
                stream: Some(stream),
            };
            serde_json::to_vec(&req).map_err(|err| RequestClientError::Http(err.to_string()))?
        }
    };

    Ok(BuiltRequestPayload {
        body: Zeroizing::new(serialized),
        model,
        stream,
    })
}

fn build_body_file_payload(
    cfg: &RequestConfig<'_>,
    body_path: &Path,
) -> Result<BuiltRequestPayload, RequestClientError> {
    let raw = read_file_capped_zeroizing(body_path, MAX_CLI_FILE_BYTES)?;
    match cfg.endpoint {
        CliEndpoint::Chat => {
            let mut req: ChatCompletionRequestV1 = parse_json_no_duplicate_keys(&raw)?;
            if let Some(model) = cfg.model {
                if req.model != model {
                    return Err(RequestClientError::InvalidArgument(
                        "--model does not match model in --body-file",
                    ));
                }
            }
            if let Some(mt) = cfg.max_tokens {
                let mt64 = u64::from(mt);
                if req.max_tokens.is_some_and(|existing| existing != mt64) {
                    return Err(RequestClientError::InvalidArgument(
                        "--max-tokens conflicts with max_tokens in --body-file",
                    ));
                }
                req.max_tokens = Some(mt64);
            }
            if cfg.stream {
                if req.stream == Some(false) {
                    return Err(RequestClientError::InvalidArgument(
                        "--stream conflicts with stream: false in --body-file",
                    ));
                }
                req.stream = Some(true);
            }
            let stream = req.stream.unwrap_or(false);
            let model = req.model.clone();
            let out = serde_json::to_vec(&req)
                .map_err(|err| RequestClientError::Http(err.to_string()))?;
            Ok(BuiltRequestPayload {
                body: Zeroizing::new(out),
                model,
                stream,
            })
        }
        CliEndpoint::Completions => {
            let mut req: CompletionRequestV1 = parse_json_no_duplicate_keys(&raw)?;
            if let Some(model) = cfg.model {
                if req.model != model {
                    return Err(RequestClientError::InvalidArgument(
                        "--model does not match model in --body-file",
                    ));
                }
            }
            if let Some(mt) = cfg.max_tokens {
                let mt64 = u64::from(mt);
                if req.max_tokens.is_some_and(|existing| existing != mt64) {
                    return Err(RequestClientError::InvalidArgument(
                        "--max-tokens conflicts with max_tokens in --body-file",
                    ));
                }
                req.max_tokens = Some(mt64);
            }
            if cfg.stream {
                if req.stream == Some(false) {
                    return Err(RequestClientError::InvalidArgument(
                        "--stream conflicts with stream: false in --body-file",
                    ));
                }
                req.stream = Some(true);
            }
            let stream = req.stream.unwrap_or(false);
            let model = req.model.clone();
            let out = serde_json::to_vec(&req)
                .map_err(|err| RequestClientError::Http(err.to_string()))?;
            Ok(BuiltRequestPayload {
                body: Zeroizing::new(out),
                model,
                stream,
            })
        }
        CliEndpoint::Embeddings => {
            let req: EmbeddingRequestV1 = parse_json_no_duplicate_keys(&raw)?;
            if let Some(model) = cfg.model {
                if req.model != model {
                    return Err(RequestClientError::InvalidArgument(
                        "--model does not match model in --body-file",
                    ));
                }
            }
            let model = req.model.clone();
            let out = serde_json::to_vec(&req)
                .map_err(|err| RequestClientError::Http(err.to_string()))?;
            Ok(BuiltRequestPayload {
                body: Zeroizing::new(out),
                model,
                stream: false,
            })
        }
        CliEndpoint::Messages | CliEndpoint::Rerank => build_app_body(cfg, raw),
        CliEndpoint::Responses => build_responses_body_file_payload(cfg, &raw),
    }
}

fn build_app_body(
    cfg: &RequestConfig<'_>,
    raw: Zeroizing<Vec<u8>>,
) -> Result<BuiltRequestPayload, RequestClientError> {
    let v = ZeroizingValue(parse_json_no_duplicate_keys::<Value>(&raw)?);
    let model = v
        .get("model")
        .and_then(Value::as_str)
        .ok_or(RequestClientError::InvalidArgument("missing model"))?
        .to_owned();
    let stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if cfg.model.is_some_and(|m| m != model)
        || (cfg.stream && !stream)
        || (cfg.endpoint == CliEndpoint::Rerank && stream)
    {
        return Err(RequestClientError::InvalidArgument(
            "inconsistent model or stream flag",
        ));
    }
    Ok(BuiltRequestPayload {
        body: raw,
        model,
        stream,
    })
}
fn build_responses_body_file_payload(
    cfg: &RequestConfig<'_>,
    raw: &[u8],
) -> Result<BuiltRequestPayload, RequestClientError> {
    let mut req: ResponsesRequestV1 = parse_json_no_duplicate_keys(raw)?;
    if let Some(model) = cfg.model {
        if req.model != model {
            return Err(RequestClientError::InvalidArgument(
                "--model does not match model in --body-file",
            ));
        }
    }
    if req.store == Some(true) {
        return Err(RequestClientError::InvalidArgument(
            "store: true is disallowed on --endpoint responses",
        ));
    }
    if cfg.stream {
        if req.stream == Some(false) {
            return Err(RequestClientError::InvalidArgument(
                "--stream conflicts with stream: false in --body-file",
            ));
        }
        req.stream = Some(true);
    }
    let stream = req.stream.unwrap_or(false);
    if let Some(mt) = cfg.max_tokens {
        if req.max_output_tokens.is_some_and(|existing| existing != mt) {
            return Err(RequestClientError::InvalidArgument(
                "--max-tokens conflicts with max_output_tokens in --body-file",
            ));
        }
        req.max_output_tokens = Some(mt);
    }
    let model = req.model.clone();
    let out = serde_json::to_vec(&req).map_err(|err| RequestClientError::Http(err.to_string()))?;
    Ok(BuiltRequestPayload {
        body: Zeroizing::new(out),
        model,
        stream,
    })
}

struct DerReader<'a>(&'a [u8]);

impl<'a> DerReader<'a> {
    fn read_tlv(&mut self) -> Option<(u8, &'a [u8])> {
        let &tag = self.0.first()?;
        let &len_byte = self.0.get(1)?;
        let (header_len, content_len) = if len_byte < 0x80 {
            (2usize, usize::from(len_byte))
        } else {
            let n = usize::from(len_byte & 0x7f);
            if n == 0 || n > 4 {
                return None;
            }
            let len_end = 2usize.checked_add(n)?;
            let len_slice = self.0.get(2..len_end)?;
            let mut len = 0usize;
            for &b in len_slice {
                len = len.checked_shl(8)?.checked_add(usize::from(b))?;
            }
            (len_end, len)
        };
        let end = header_len.checked_add(content_len)?;
        let content = self.0.get(header_len..end)?;
        self.0 = self.0.get(end..)?;
        Some((tag, content))
    }
}

fn parse_two_digits(bytes: &[u8]) -> Option<u8> {
    let &a = bytes.first()?;
    let &b = bytes.get(1)?;
    if !a.is_ascii_digit() || !b.is_ascii_digit() {
        return None;
    }
    Some(
        a.saturating_sub(b'0')
            .saturating_mul(10)
            .saturating_add(b.saturating_sub(b'0')),
    )
}

fn parse_asn1_time_unix(tag: u8, bytes: &[u8]) -> Option<u64> {
    let (year, rest) = match tag {
        0x17 => {
            if bytes.len() != 13 || bytes.get(12) != Some(&b'Z') {
                return None;
            }
            let yy = parse_two_digits(bytes.get(0..2)?)?;
            let year = if yy >= 50 {
                1900_i64.checked_add(i64::from(yy))?
            } else {
                2000_i64.checked_add(i64::from(yy))?
            };
            (year, bytes.get(2..12)?)
        }
        0x18 => {
            if bytes.len() != 15 || bytes.get(14) != Some(&b'Z') {
                return None;
            }
            let cc = parse_two_digits(bytes.get(0..2)?)?;
            let yy = parse_two_digits(bytes.get(2..4)?)?;
            let year = i64::from(cc).checked_mul(100)?.checked_add(i64::from(yy))?;
            (year, bytes.get(4..14)?)
        }
        _ => return None,
    };

    let month = parse_two_digits(rest.get(0..2)?)?;
    let day = parse_two_digits(rest.get(2..4)?)?;
    let hour = parse_two_digits(rest.get(4..6)?)?;
    let min = parse_two_digits(rest.get(6..8)?)?;
    let sec = parse_two_digits(rest.get(8..10)?)?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || min > 59 || sec > 60 {
        return None;
    }

    let y = if month <= 2 {
        year.checked_sub(1)?
    } else {
        year
    };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m = i64::from(month);
    let d = i64::from(day);
    let m_adj = if m > 2 {
        m.checked_sub(3)?
    } else {
        m.checked_add(9)?
    };
    let day_of_year = 153_i64
        .checked_mul(m_adj)?
        .checked_add(2)?
        .div_euclid(5)
        .checked_add(d)?
        .checked_sub(1)?;
    let doe = yoe
        .checked_mul(365)?
        .checked_add(yoe.div_euclid(4))?
        .checked_sub(yoe.div_euclid(100))?
        .checked_add(day_of_year)?;
    let days = era
        .checked_mul(146_097)?
        .checked_add(doe)?
        .checked_sub(719_468)?;
    let secs = days
        .checked_mul(86_400)?
        .checked_add(i64::from(hour).checked_mul(3600)?)?
        .checked_add(i64::from(min).checked_mul(60)?)?
        .checked_add(i64::from(sec))?;
    u64::try_from(secs).ok()
}

pub(crate) fn parse_x509_not_after_unix(der: &[u8]) -> Option<u64> {
    let mut outer = DerReader(der);
    let (0x30, cert_seq) = outer.read_tlv()? else {
        return None;
    };
    let mut cert_reader = DerReader(cert_seq);
    let (0x30, tbs_seq) = cert_reader.read_tlv()? else {
        return None;
    };
    let mut tbs = DerReader(tbs_seq);
    let (first_tag, _) = tbs.read_tlv()?;
    if first_tag == 0xA0 {
        // v3 explicit [0] version tag present; serialNumber follows next.
        let _serial = tbs.read_tlv()?;
    }
    // signature, issuer, validity
    let _sig = tbs.read_tlv()?;
    let _issuer = tbs.read_tlv()?;
    let (0x30, validity_seq) = tbs.read_tlv()? else {
        return None;
    };
    let mut validity = DerReader(validity_seq);
    let _not_before = validity.read_tlv()?;
    let (not_after_tag, not_after_bytes) = validity.read_tlv()?;
    parse_asn1_time_unix(not_after_tag, not_after_bytes)
}

pub(crate) fn parse_crl_next_update_unix(der: &[u8]) -> Option<u64> {
    let mut outer = DerReader(der);
    let (0x30, crl_seq) = outer.read_tlv()? else {
        return None;
    };
    let mut crl_reader = DerReader(crl_seq);
    let (0x30, tbs_seq) = crl_reader.read_tlv()? else {
        return None;
    };
    let mut tbs = DerReader(tbs_seq);
    let (first_tag, _) = tbs.read_tlv()?;
    if first_tag == 0x02 {
        // Optional version INTEGER present; signature follows next.
        let _sig = tbs.read_tlv()?;
    }
    // issuer, thisUpdate
    let _issuer = tbs.read_tlv()?;
    let _this_update = tbs.read_tlv()?;
    let (next_tag, next_bytes) = tbs.read_tlv()?;
    parse_asn1_time_unix(next_tag, next_bytes)
}

fn parse_pcs_next_update_unix_bytes(bytes: &[u8], root_key: &str) -> Option<u64> {
    let value: serde_json::Value = parse_json_no_duplicate_keys(bytes).ok()?;
    let next_str = value.get(root_key)?.get("nextUpdate")?.as_str()?;
    let ts = parse_rfc3339_utc(next_str).ok()?;
    u64::try_from(ts).ok()
}

fn decode_bundle_hpke_key_bytes(
    bundle: &AttestationBundleV1,
) -> Result<[u8; 32], RequestClientError> {
    let encoded = bundle
        .hpke_public_key_base64
        .as_deref()
        .ok_or(AttestClientError::MissingHpkeKey)?;
    let decoded = STANDARD
        .decode(encoded)
        .map_err(|_| AttestClientError::InvalidHpkeKey)?;
    let key: [u8; 32] = decoded
        .try_into()
        .map_err(|_| AttestClientError::InvalidHpkeKey)?;
    Ok(key)
}

fn generate_request_id() -> Result<String, RequestClientError> {
    let mut bytes = [0u8; 16];
    fill_random(&mut bytes)?;
    Ok(format!("req_{}", hex::encode(bytes)))
}

type ProgressSender = tokio::sync::mpsc::Sender<Zeroizing<Vec<u8>>>;
async fn forward_delta(
    endpoint: CliEndpoint,
    tx: &ProgressSender,
    output: &mut VerifiedOutput,
    held: &mut Vec<Zeroizing<Vec<u8>>>,
) -> Result<(), RequestClientError> {
    let Some(mut frame) = output.chunks.pop() else {
        return Ok(());
    };
    let e = parse_sse_event(&frame)?;
    let data = e
        .data
        .ok_or(RequestClientError::InvalidSse("missing data"))?;
    let terminal = if data.as_str() == "[DONE]" {
        true
    } else {
        let v = ZeroizingValue(parse_json_no_duplicate_keys::<Value>(data.as_bytes())?);
        if ballast_proxy::has_tool_delta(&v) || v.get("error").is_some_and(|e| !e.is_null()) {
            return Err(RequestClientError::InvalidSse("unexpected stream content"));
        }
        frame = ballast_proxy::clean_delta(endpoint.path(), e.event.as_deref(), &v)
            .ok_or(RequestClientError::InvalidSse("invalid progressive event"))?;
        let choices = v.get("choices").and_then(Value::as_array);
        if e.event.is_none() && choices.is_none() {
            return Err(RequestClientError::InvalidSse("missing choices"));
        }
        matches!(
            e.event.as_deref(),
            Some("response.completed" | "response.incomplete" | "response.failed" | "message_stop")
        ) || (e.event.as_deref() == Some("message_delta")
            && v.pointer("/delta/stop_reason")
                .is_some_and(|r| !r.is_null()))
            || choices.is_some_and(|c| {
                c.iter()
                    .any(|v| v.get("finish_reason").is_some_and(|r| !r.is_null()))
            })
    };
    if terminal {
        held.push(frame);
    } else {
        tx.send(frame)
            .await
            .map_err(|_| RequestClientError::InvalidSse("client closed"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ballast_core::schema::{
        AttestationBundlePayloadV1, InferenceReceiptPayloadV1, WeightVerificationMode,
        ATTESTATION_SCHEMA_VERSION, GRANT_SCHEMA_VERSION, HPKE_STREAM_SCHEMA_VERSION,
        RECEIPT_SCHEMA_VERSION,
    };
    use ballast_crypto::hpke::{setup_base_stream_sender, HPKE_STREAM_INFO_V1};
    use ballast_crypto::receipt::{
        sign_attestation, sign_grant_envelope, sign_receipt, Ed25519Keypair,
    };
    use ballast_crypto::tls::build_tls_server_config;
    use hyper::service::service_fn;
    use hyper::Response;
    use std::error::Error;
    use std::net::SocketAddr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::net::TcpListener;
    use tokio_rustls::TlsAcceptor;

    const CA_PEM: &[u8] = include_bytes!("../../ballast-crypto/tests/fixtures/test-ca-cert.pem");
    const LEAF_PEM: &[u8] =
        include_bytes!("../../ballast-crypto/tests/fixtures/test-leaf-cert.pem");
    const LEAF_KEY_PEM: &[u8] =
        include_bytes!("../../ballast-crypto/tests/fixtures/test-leaf-key.pem");

    fn test_grant(
        issuer: &Ed25519Keypair,
        audience: &str,
        now: u64,
    ) -> Result<(String, String), Box<dyn Error>> {
        test_grant_with_tier(issuer, audience, now, "sovereign-local")
    }

    fn test_grant_with_tier(
        issuer: &Ed25519Keypair,
        audience: &str,
        now: u64,
        min_tier: &str,
    ) -> Result<(String, String), Box<dyn Error>> {
        let grant_id = "grt_test_1".to_owned();
        let raw = serde_json::to_vec(&serde_json::json!({
            "schema_version": GRANT_SCHEMA_VERSION,
            "grant_id": grant_id,
            "tenant_id": "tenant-test",
            "issuer_id": "issuer-test",
            "audience": audience,
            "allowed_models": ["meta-llama-3-8b"],
            "min_assurance_tier": min_tier,
            "max_prompt_tokens": 4096,
            "max_completion_tokens": 512,
            "max_total_tokens_budget": 10_000,
            "not_before_unix": now.saturating_sub(60),
            "expires_at_unix": now.saturating_add(3600),
        }))?;
        Ok((sign_grant_envelope(issuer, &raw)?, grant_id))
    }

    #[allow(clippy::too_many_arguments)]
    fn make_receipt(
        signer: &Ed25519Keypair,
        request_id: &str,
        grant_id: &str,
        bundle: &AttestationBundleV1,
        outcome: ReceiptOutcome,
        response_envelope_sha256: Option<String>,
        now: u64,
    ) -> Result<InferenceReceiptV1, Box<dyn Error>> {
        let payload = InferenceReceiptPayloadV1 {
            schema_version: RECEIPT_SCHEMA_VERSION.to_owned(),
            seq: 1,
            prev_receipt_sha256: None,
            receipt_id: "rcp_test_1".to_owned(),
            request_id: request_id.to_owned(),
            grant_id: grant_id.to_owned(),
            tenant_id_hmac: "a".repeat(64),
            model_id: bundle.model_id.clone(),
            weight_verification: bundle.weight_verification,
            model_manifest_sha256: bundle.model_manifest_sha256.clone(),
            assurance_tier: bundle.assurance_tier,
            fips_mode: bundle.fips_mode,
            reserved_tokens: 512,
            prompt_tokens: Some(12),
            completion_tokens: Some(8),
            outcome,
            response_envelope_sha256,
            issued_at_unix: now,
            adapter_manifest_sha256: None,
        };
        let sig = sign_receipt(signer, &payload)?;
        Ok(payload.into_signed(sig))
    }

    #[tokio::test]
    async fn progressive_releases_only_safe_nonterminal_frames() -> Result<(), Box<dyn Error>> {
        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let mut held = Vec::new();
        let mut output = VerifiedOutput::stream(true);
        output.push_chunk(Zeroizing::new(b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"a\",\"unknown\":\"b\"}}]}\n\n".to_vec()))?;
        forward_delta(CliEndpoint::Chat, &tx, &mut output, &mut held).await?;
        let frame = rx.try_recv()?;
        let text = std::str::from_utf8(&frame)?;
        assert!(text.contains("reasoning_content") && !text.contains("unknown"));
        for (route,frame) in [
 (CliEndpoint::Chat,"data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\n"),
 (CliEndpoint::Completions,"data: [DONE]\n\n"),
 (CliEndpoint::Responses,"event: response.incomplete\ndata: {\"type\":\"response.incomplete\"}\n\n"),
 (CliEndpoint::Messages,"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n"),
 (CliEndpoint::Messages,"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")]{
 output.push_chunk(Zeroizing::new(frame.as_bytes().to_vec()))?;
 forward_delta(route,&tx,&mut output,&mut held).await?;
 assert!(rx.try_recv().is_err());
 }
        assert_eq!(held.len(), 5);
        for key in [
            "tool_calls",
            "function_call",
            "tool_use",
            "input_json_delta",
        ] {
            let raw = format!("data: {{\"choices\":[{{\"delta\":{{\"{key}\":[]}}}}]}}\n\n");
            output.push_chunk(Zeroizing::new(raw.into_bytes()))?;
            assert!(
                forward_delta(CliEndpoint::Chat, &tx, &mut output, &mut held)
                    .await
                    .is_err()
            );
            assert!(rx.try_recv().is_err());
        }
        Ok(())
    }
    #[test]
    fn strip_leading_sse_comments_removes_only_leading_comment_lines() {
        assert_eq!(
            strip_leading_sse_comments(b":      \ndata: {\"id\":\"1\"}\n\n"),
            b"data: {\"id\":\"1\"}\n\n"
        );
        assert_eq!(
            strip_leading_sse_comments(b": pad1\r\n: pad2\ndata: ok\n\n"),
            b"data: ok\n\n"
        );
        assert_eq!(
            strip_leading_sse_comments(b"data: \": not-a-comment\"\n\n"),
            b"data: \": not-a-comment\"\n\n"
        );
        assert_eq!(strip_leading_sse_comments(b": only comment"), b"");
    }

    #[test]
    fn sse_event_reader_enforces_size_limit_and_eof_completeness() -> Result<(), Box<dyn Error>> {
        let mut reader = SseEventReader::default();
        let oversized = vec![b'a'; MAX_CLIENT_SSE_EVENT_BYTES.saturating_add(1)];
        let err = reader.push_bytes(&oversized);
        assert!(matches!(err, Err(RequestClientError::SseEventTooLarge)));

        let mut truncated = SseEventReader::default();
        let events = truncated.push_bytes(b"data: partial")?;
        assert!(events.is_empty());
        assert!(matches!(
            truncated.finish(),
            Err(RequestClientError::InvalidSse(_))
        ));
        Ok(())
    }

    #[test]
    fn build_request_payload_enforces_exclusivity_and_embeddings_guards(
    ) -> Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let prompt_path = tmp.path().join("prompt.txt");
        let sys_path = tmp.path().join("sys.txt");
        let body_path = tmp.path().join("body.json");
        std::fs::write(&prompt_path, "hello")?;
        std::fs::write(&sys_path, "be concise")?;
        std::fs::write(
            &body_path,
            r#"{"model":"meta-llama-3-8b","messages":[{"role":"user","content":"hi"}]}"#,
        )?;

        let mut cfg = RequestConfig {
            url: "https://localhost:8443",
            endpoint: CliEndpoint::Embeddings,
            model: Some("meta-llama-3-8b"),
            prompt_file: Some(&prompt_path),
            system_file: None,
            prompt_stdin: false,
            body_file: None,
            max_tokens: None,
            stream: true,
            grant_file: None,
            plaintext: false,
            verify_receipt: true,
            timeout_secs: 60,
            nonce: None,
            ca_cert: None,
            pin_spki: None,
            require_hpke_flag: false,
            attest_options: AttestVerifyOptions::default(),
        };
        assert!(matches!(
            build_request_payload(&cfg, None),
            Err(RequestClientError::InvalidArgument(_))
        ));

        cfg.stream = false;
        cfg.max_tokens = Some(16);
        assert!(matches!(
            build_request_payload(&cfg, None),
            Err(RequestClientError::InvalidArgument(_))
        ));

        cfg.max_tokens = None;
        cfg.endpoint = CliEndpoint::Chat;
        cfg.prompt_stdin = true;
        assert!(matches!(
            build_request_payload(&cfg, None),
            Err(RequestClientError::InvalidArgument(_))
        ));

        cfg.prompt_file = None;
        cfg.system_file = Some(&sys_path);
        let built = build_request_payload(&cfg, Some(b"from stdin"))?;
        assert!(!built.stream);
        assert_eq!(built.model, "meta-llama-3-8b");
        let parsed: ChatCompletionRequestV1 = parse_json_no_duplicate_keys(&built.body)?;
        assert_eq!(parsed.messages.len(), 2);

        cfg.prompt_stdin = false;
        cfg.body_file = Some(&body_path);
        assert!(matches!(
            build_request_payload(&cfg, None),
            Err(RequestClientError::InvalidArgument(_))
        ));
        Ok(())
    }

    fn make_test_bundle(
        kp: &Ed25519Keypair,
        model_id: &str,
        now: u64,
    ) -> Result<AttestationBundleV1, Box<dyn Error>> {
        let bundle_payload = AttestationBundlePayloadV1 {
            schema_version: ATTESTATION_SCHEMA_VERSION.to_owned(),
            assurance_tier: AssuranceTier::SovereignLocal,
            hardware_tee: "none".to_owned(),
            fips_mode: false,
            weight_verification: WeightVerificationMode::MeasuredLocalDir,
            model_id: model_id.to_owned(),
            image_digest: None,
            model_manifest_sha256: "b".repeat(64),
            tls_spki_sha256: "c".repeat(64),
            mldsa87_verifying_key_base64: None,
            mlkem1024_public_key_base64: None,
            pq_hpke_public_key_base64: None,
            hpke_public_key_base64: None,
            receipt_verifying_key_base64: kp.verifying_key_base64(),
            nonce: "00112233445566778899aabbccddeeff".to_owned(),
            issued_at_unix: now,
            tee_quote_base64: None,
            gpu_attestation: None,
            additional_gpu_attestations: None,
            lora_adapters: Vec::new(),
        };
        let b_sig = sign_attestation(kp, &bundle_payload)?;
        Ok(bundle_payload.into_signed(b_sig))
    }

    #[test]
    fn verify_receipt_checks_rejects_mismatches_and_error_outcomes() -> Result<(), Box<dyn Error>> {
        let kp = Ed25519Keypair::generate()?;
        let now = wall_clock_unix()?;
        let bundle = make_test_bundle(&kp, "meta-llama-3-8b", now)?;
        let vk = kp.verifying_key_bytes();
        let digest = "d".repeat(64);
        let valid = make_receipt(
            &kp,
            "req_1",
            "grt_1",
            &bundle,
            ReceiptOutcome::Succeeded,
            Some(digest.clone()),
            now,
        )?;
        let check = |r: &InferenceReceiptV1, req_id: &str, d: &str| {
            verify_receipt_checks(r, &vk, req_id, "grt_1", "meta-llama-3-8b", &bundle, Some(d))
        };
        check(&valid, "req_1", &digest)?;

        let usage_unknown = make_receipt(
            &kp,
            "req_1",
            "grt_1",
            &bundle,
            ReceiptOutcome::UsageUnknown,
            Some(digest.clone()),
            now,
        )?;
        check(&usage_unknown, "req_1", &digest)?;

        let err_outcome = make_receipt(
            &kp,
            "req_1",
            "grt_1",
            &bundle,
            ReceiptOutcome::UpstreamError,
            Some(digest.clone()),
            now,
        )?;
        assert!(matches!(
            check(&err_outcome, "req_1", &digest),
            Err(RequestClientError::ReceiptVerificationFailed(_))
        ));

        let wrong_digest = "e".repeat(64);
        assert!(matches!(
            check(&valid, "req_1", &wrong_digest),
            Err(RequestClientError::ReceiptVerificationFailed(_))
        ));
        assert!(matches!(
            check(&valid, "req_other", &digest),
            Err(RequestClientError::ReceiptVerificationFailed(_))
        ));

        let mut tampered = valid;
        tampered.prompt_tokens = Some(999);
        assert!(matches!(
            check(&tampered, "req_1", &digest),
            Err(RequestClientError::Crypto(CryptoError::SignatureInvalid))
        ));
        Ok(())
    }

    #[test]
    fn verify_receipt_checks_rejects_model_id_mismatches() -> Result<(), Box<dyn Error>> {
        let kp = Ed25519Keypair::generate()?;
        let now = wall_clock_unix()?;
        let bundle = make_test_bundle(&kp, "meta-llama-3-8b", now)?;
        let vk = kp.verifying_key_bytes();
        let digest = "d".repeat(64);
        let valid = make_receipt(
            &kp,
            "req_1",
            "grt_1",
            &bundle,
            ReceiptOutcome::Succeeded,
            Some(digest.clone()),
            now,
        )?;

        assert!(matches!(
            verify_receipt_checks(
                &valid,
                &vk,
                "req_1",
                "grt_1",
                "other-model",
                &bundle,
                Some(&digest)
            ),
            Err(RequestClientError::ReceiptVerificationFailed(_))
        ));

        let other_bundle = make_test_bundle(&kp, "other-model", now)?;
        assert!(matches!(
            verify_receipt_checks(
                &valid,
                &vk,
                "req_1",
                "grt_1",
                "meta-llama-3-8b",
                &other_bundle,
                Some(&digest)
            ),
            Err(RequestClientError::ReceiptVerificationFailed(_))
        ));
        Ok(())
    }

    #[test]
    fn x509_and_crl_expiry_parsers_extract_valid_timestamps() -> Result<(), Box<dyn Error>> {
        let certs = parse_pem_certificates(CA_PEM)?;
        let ca_der = certs.first().ok_or("missing CA cert")?;
        let not_after = parse_x509_not_after_unix(ca_der).ok_or("missing notAfter")?;
        // test-ca-cert.pem expires in 2126 (> 2030).
        assert!(not_after > 1_893_456_000);

        let crl_pem = include_bytes!("../../ballast-attest/tests/fixtures/amd-ark.crl.pem");
        let crls = ballast_attest::verify::parse_pem_crls(crl_pem)?;
        let crl_der = crls.first().ok_or("missing CRL")?;
        let next_update = parse_crl_next_update_unix(crl_der).ok_or("missing nextUpdate")?;
        assert!(next_update > 1_700_000_000);
        Ok(())
    }

    #[derive(Clone, Copy)]
    enum MockServerMode {
        HpkeSingleShot,
        HpkeStream,
        HpkeStreamTruncated,
        HpkeStreamTamperedReceipt,
        HpkeStreamNonFinalErrorEvent,
        HpkeStreamNonFinalDone,
        ConfidentialCpuNoPlaintext,
        SovereignLocalPlaintextSingleShot {
            omit_hpke_key: bool,
        },
        SovereignLocalPlaintextStream {
            trailing_event: bool,
        },
        SovereignLocalPlaintextResponsesStream {
            mismatch_event: bool,
            missing_terminal: bool,
        },
        HpkeResponsesStream {
            large_frame: bool,
        },
        HpkeResponsesStreamMissingTerminal,
        HpkeResponsesStreamExtraAfterTerminal,
        HpkeResponsesStreamFailedEvent,
        Redirect302,
        OutcomeUpstreamError,
    }

    struct MockTlsServer {
        addr: SocketAddr,
        spki: String,
        grant_token: String,
        cpu_grant_token: String,
        post_count: Arc<AtomicUsize>,
        handle: tokio::task::JoinHandle<()>,
    }

    async fn spawn_mock_tls_server_full(
        mode: MockServerMode,
    ) -> Result<MockTlsServer, Box<dyn Error>> {
        let tls = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let spki = tls.spki_sha256().to_owned();
        let signer = Arc::new(Ed25519Keypair::generate()?);
        let issuer = Ed25519Keypair::generate()?;
        let server_hpke = Arc::new(RecipientKeypair::generate()?);
        let now = wall_clock_unix()?;
        let (grant_token, grant_id) = test_grant(&issuer, &signer.verifying_key_sha256_hex(), now)?;
        let (cpu_grant_token, _) = test_grant_with_tier(
            &issuer,
            &signer.verifying_key_sha256_hex(),
            now,
            "confidential-cpu",
        )?;
        let post_count = Arc::new(AtomicUsize::new(0));

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let acceptor = TlsAcceptor::from(Arc::clone(tls.config()));

        let spki_for_loop = spki.clone();
        let post_count_loop = Arc::clone(&post_count);
        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let acceptor = acceptor.clone();
                let signer = Arc::clone(&signer);
                let server_hpke = Arc::clone(&server_hpke);
                let spki = spki_for_loop.clone();
                let grant_id = grant_id.clone();
                let post_count = Arc::clone(&post_count_loop);

                tokio::spawn(async move {
                    let Ok(tls_stream) = acceptor.accept(stream).await else {
                        return;
                    };
                    let io = TokioIo::new(tls_stream);
                    let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                        let signer = Arc::clone(&signer);
                        let server_hpke = Arc::clone(&server_hpke);
                        let spki = spki.clone();
                        let grant_id = grant_id.clone();
                        let post_count = Arc::clone(&post_count);
                        async move {
                            handle_mock_http(
                                req,
                                mode,
                                &signer,
                                &server_hpke,
                                &spki,
                                &grant_id,
                                &post_count,
                            )
                            .await
                        }
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(io, svc)
                        .await;
                });
            }
        });

        Ok(MockTlsServer {
            addr,
            spki,
            grant_token,
            cpu_grant_token,
            post_count,
            handle,
        })
    }

    async fn spawn_mock_tls_server(
        mode: MockServerMode,
    ) -> Result<(SocketAddr, String, String, tokio::task::JoinHandle<()>), Box<dyn Error>> {
        let srv = spawn_mock_tls_server_full(mode).await?;
        Ok((srv.addr, srv.spki, srv.grant_token, srv.handle))
    }

    fn mock_error_resp(status: StatusCode) -> Result<Response<Full<Bytes>>, hyper::http::Error> {
        Response::builder()
            .status(status)
            .body(Full::new(Bytes::new()))
    }

    fn mock_bundle_for_request(
        mode: MockServerMode,
        signer: &Ed25519Keypair,
        server_hpke: &RecipientKeypair,
        spki: &str,
        query: &str,
        now: u64,
    ) -> AttestationBundleV1 {
        use ballast_core::schema::build_report_data_v2_transcript;
        use ballast_crypto::receipt::sha512_chunks;

        let tier = match mode {
            MockServerMode::ConfidentialCpuNoPlaintext => AssuranceTier::ConfidentialCpu,
            _ => AssuranceTier::SovereignLocal,
        };
        let nonce = query
            .strip_prefix("nonce=")
            .unwrap_or("00112233445566778899aabbccddeeff")
            .to_owned();
        let manifest_sha = "b".repeat(64);
        let tee_quote_base64 = if tier == AssuranceTier::ConfidentialCpu {
            let decoded_nonce = hex::decode(&nonce).unwrap_or_default();
            let hpke_pub = server_hpke.public_key().public_key_bytes();
            let transcript = build_report_data_v2_transcript(
                &decoded_nonce,
                spki,
                &manifest_sha,
                &signer.verifying_key_bytes(),
                Some(&hpke_pub),
            )
            .unwrap_or_default();
            let report_data = sha512_chunks(&[&transcript]);
            let mut quote = vec![0xAAu8; 1184];
            if let Some(slot) = quote.get_mut(0x50..0x90) {
                slot.copy_from_slice(&report_data);
            }
            Some(STANDARD.encode(quote))
        } else {
            None
        };
        let bundle_payload = AttestationBundlePayloadV1 {
            schema_version: ATTESTATION_SCHEMA_VERSION.to_owned(),
            assurance_tier: tier,
            hardware_tee: if tier == AssuranceTier::ConfidentialCpu {
                "sev-snp".to_owned()
            } else {
                "none".to_owned()
            },
            fips_mode: false,
            weight_verification: WeightVerificationMode::MeasuredLocalDir,
            model_id: "meta-llama-3-8b".to_owned(),
            image_digest: None,
            model_manifest_sha256: manifest_sha,
            tls_spki_sha256: spki.to_owned(),
            mldsa87_verifying_key_base64: None,
            mlkem1024_public_key_base64: None,
            pq_hpke_public_key_base64: None,
            hpke_public_key_base64: match mode {
                MockServerMode::SovereignLocalPlaintextSingleShot {
                    omit_hpke_key: true,
                }
                | MockServerMode::SovereignLocalPlaintextStream { .. }
                | MockServerMode::SovereignLocalPlaintextResponsesStream { .. } => None,
                _ => Some(server_hpke.public_key().public_key_base64()),
            },
            receipt_verifying_key_base64: signer.verifying_key_base64(),
            nonce,
            issued_at_unix: now,
            tee_quote_base64,
            gpu_attestation: None,
            additional_gpu_attestations: None,
            lora_adapters: Vec::new(),
        };
        let sig = sign_attestation(signer, &bundle_payload).unwrap_or_default();
        bundle_payload.into_signed(sig)
    }

    async fn handle_mock_http(
        req: Request<hyper::body::Incoming>,
        mode: MockServerMode,
        signer: &Ed25519Keypair,
        server_hpke: &RecipientKeypair,
        spki: &str,
        grant_id: &str,
        post_count: &AtomicUsize,
    ) -> Result<Response<Full<Bytes>>, hyper::http::Error> {
        let path = req.uri().path().to_owned();
        let query = req.uri().query().unwrap_or("").to_owned();
        let now = wall_clock_unix().unwrap_or(1_765_200_000);
        let bundle = mock_bundle_for_request(mode, signer, server_hpke, spki, &query, now);

        if path == "/.well-known/attestation" {
            let json = serde_json::to_vec(&bundle).unwrap_or_default();
            return Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Full::new(Bytes::from(json)));
        }
        post_count.fetch_add(1, Ordering::SeqCst);
        if matches!(mode, MockServerMode::Redirect302) {
            return Response::builder()
                .status(StatusCode::FOUND)
                .header(header::LOCATION, "https://evil.example/")
                .body(Full::new(Bytes::new()));
        }

        let req_id_hdr = req
            .headers()
            .get(REQUEST_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("req_missing")
            .to_owned();
        let Ok(body) = req.into_body().collect().await else {
            return mock_error_resp(StatusCode::BAD_REQUEST);
        };

        match mode {
            MockServerMode::SovereignLocalPlaintextSingleShot { .. } => {
                mock_plaintext_single_shot(signer, &req_id_hdr, grant_id, &bundle, now)
            }
            MockServerMode::SovereignLocalPlaintextStream { trailing_event } => {
                mock_plaintext_stream(signer, &req_id_hdr, grant_id, &bundle, now, trailing_event)
            }
            MockServerMode::SovereignLocalPlaintextResponsesStream {
                mismatch_event,
                missing_terminal,
            } => mock_plaintext_responses_stream(
                signer,
                &req_id_hdr,
                grant_id,
                &bundle,
                now,
                mismatch_event,
                missing_terminal,
            ),
            MockServerMode::HpkeSingleShot
            | MockServerMode::OutcomeUpstreamError
            | MockServerMode::HpkeStream
            | MockServerMode::HpkeStreamTruncated
            | MockServerMode::HpkeStreamTamperedReceipt
            | MockServerMode::HpkeStreamNonFinalErrorEvent
            | MockServerMode::HpkeStreamNonFinalDone
            | MockServerMode::HpkeResponsesStream { .. }
            | MockServerMode::HpkeResponsesStreamMissingTerminal
            | MockServerMode::HpkeResponsesStreamExtraAfterTerminal
            | MockServerMode::HpkeResponsesStreamFailedEvent => mock_hpke_dispatch(
                mode,
                &path,
                &body.to_bytes(),
                signer,
                server_hpke,
                grant_id,
                &bundle,
                now,
            ),
            MockServerMode::ConfidentialCpuNoPlaintext | MockServerMode::Redirect302 => {
                mock_error_resp(StatusCode::INTERNAL_SERVER_ERROR)
            }
        }
    }

    fn mock_plaintext_single_shot(
        signer: &Ed25519Keypair,
        req_id_hdr: &str,
        grant_id: &str,
        bundle: &AttestationBundleV1,
        now: u64,
    ) -> Result<Response<Full<Bytes>>, hyper::http::Error> {
        let resp_json = br#"{"id":"pt-1","choices":[{"index":0,"message":{"role":"assistant","content":"plain"}}]}"#;
        let Ok(receipt) = make_receipt(
            signer,
            req_id_hdr,
            grant_id,
            bundle,
            ReceiptOutcome::Succeeded,
            None,
            now,
        ) else {
            return mock_error_resp(StatusCode::INTERNAL_SERVER_ERROR);
        };
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .header(
                RECEIPT_HEADER,
                serde_json::to_string(&receipt).unwrap_or_default(),
            )
            .body(Full::new(Bytes::from_static(resp_json)))
    }

    fn mock_plaintext_responses_stream(
        signer: &Ed25519Keypair,
        req_id_hdr: &str,
        grant_id: &str,
        bundle: &AttestationBundleV1,
        now: u64,
        mismatch_event: bool,
        missing_terminal: bool,
    ) -> Result<Response<Full<Bytes>>, hyper::http::Error> {
        let mut sse = Vec::new();
        if mismatch_event {
            sse.extend_from_slice(
                b"event: response.created\ndata: {\"type\":\"response.in_progress\"}\n\n",
            );
        } else {
            sse.extend_from_slice(
                b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n",
            );
            if !missing_terminal {
                sse.extend_from_slice(
                    b"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"meta-llama-3-8b\",\"output\":[]}}\n\n",
                );
            }
        }
        sse.extend_from_slice(b"data: [DONE]\n\n");
        if let Ok(receipt) = make_receipt(
            signer,
            req_id_hdr,
            grant_id,
            bundle,
            ReceiptOutcome::Succeeded,
            None,
            now,
        ) {
            sse.extend_from_slice(b"event: oags_receipt\ndata: ");
            sse.extend_from_slice(&serde_json::to_vec(&receipt).unwrap_or_default());
            sse.extend_from_slice(b"\n\n");
        }
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(Full::new(Bytes::from(sse)))
    }

    fn mock_plaintext_stream(
        signer: &Ed25519Keypair,
        req_id_hdr: &str,
        grant_id: &str,
        bundle: &AttestationBundleV1,
        now: u64,
        trailing_event: bool,
    ) -> Result<Response<Full<Bytes>>, hyper::http::Error> {
        let mut sse = Vec::new();
        sse.extend_from_slice(b"data: {\"choices\":[{\"delta\":{\"content\":\"pt\"}}]}\n\n");
        sse.extend_from_slice(b"data: [DONE]\n\n");
        if let Ok(receipt) = make_receipt(
            signer,
            req_id_hdr,
            grant_id,
            bundle,
            ReceiptOutcome::Succeeded,
            None,
            now,
        ) {
            sse.extend_from_slice(b"event: oags_receipt\ndata: ");
            sse.extend_from_slice(&serde_json::to_vec(&receipt).unwrap_or_default());
            sse.extend_from_slice(b"\n\n");
        }
        if trailing_event {
            sse.extend_from_slice(b"data: trailing\n\n");
        }
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(Full::new(Bytes::from(sse)))
    }

    #[allow(clippy::too_many_arguments)]
    fn mock_hpke_dispatch(
        mode: MockServerMode,
        path: &str,
        body: &[u8],
        signer: &Ed25519Keypair,
        server_hpke: &RecipientKeypair,
        grant_id: &str,
        bundle: &AttestationBundleV1,
        now: u64,
    ) -> Result<Response<Full<Bytes>>, hyper::http::Error> {
        let Ok(env): Result<HpkeRequestEnvelopeV1, _> = parse_json_no_duplicate_keys(body) else {
            return mock_error_resp(StatusCode::BAD_REQUEST);
        };
        let Ok(req_enc_vec) = STANDARD.decode(&env.enc_base64) else {
            return mock_error_resp(StatusCode::BAD_REQUEST);
        };
        let Ok(req_enc): Result<[u8; 32], _> = req_enc_vec.try_into() else {
            return mock_error_resp(StatusCode::BAD_REQUEST);
        };
        let Ok(resp_pk_vec) = STANDARD.decode(&env.response_enc_pubkey_base64) else {
            return mock_error_resp(StatusCode::BAD_REQUEST);
        };
        let Ok(resp_pk): Result<[u8; 32], _> = resp_pk_vec.try_into() else {
            return mock_error_resp(StatusCode::BAD_REQUEST);
        };
        let Ok(req_ct) = STANDARD.decode(&env.ciphertext_base64) else {
            return mock_error_resp(StatusCode::BAD_REQUEST);
        };
        let tier = bundle.assurance_tier;
        let aad = match path {
            "/v1/chat/completions" => build_hpke_request_aad(
                &env.request_id,
                grant_id,
                tier,
                env.expires_at_unix,
                &resp_pk,
            ),
            _ => build_hpke_request_aad_v2(
                path,
                &env.request_id,
                grant_id,
                tier,
                env.expires_at_unix,
                &resp_pk,
            ),
        };
        let Ok(aad) = aad else {
            return mock_error_resp(StatusCode::BAD_REQUEST);
        };
        if open_once(server_hpke.secret(), &req_enc, HPKE_INFO_V1, &aad, &req_ct).is_err() {
            return mock_error_resp(StatusCode::BAD_REQUEST);
        }

        match mode {
            MockServerMode::HpkeSingleShot | MockServerMode::OutcomeUpstreamError => {
                mock_hpke_single_shot_resp(
                    mode,
                    signer,
                    &env.request_id,
                    grant_id,
                    bundle,
                    &req_enc,
                    &resp_pk,
                    now,
                )
            }
            MockServerMode::HpkeStream
            | MockServerMode::HpkeStreamTruncated
            | MockServerMode::HpkeStreamTamperedReceipt
            | MockServerMode::HpkeStreamNonFinalErrorEvent
            | MockServerMode::HpkeStreamNonFinalDone
            | MockServerMode::HpkeResponsesStream { .. }
            | MockServerMode::HpkeResponsesStreamMissingTerminal
            | MockServerMode::HpkeResponsesStreamExtraAfterTerminal
            | MockServerMode::HpkeResponsesStreamFailedEvent => mock_hpke_stream_resp(
                mode,
                signer,
                &env.request_id,
                grant_id,
                bundle,
                &req_enc,
                &resp_pk,
                now,
            ),
            _ => mock_error_resp(StatusCode::INTERNAL_SERVER_ERROR),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mock_hpke_single_shot_resp(
        mode: MockServerMode,
        signer: &Ed25519Keypair,
        request_id: &str,
        grant_id: &str,
        bundle: &AttestationBundleV1,
        req_enc: &[u8; 32],
        resp_pk: &[u8; 32],
        now: u64,
    ) -> Result<Response<Full<Bytes>>, hyper::http::Error> {
        let resp_json = br#"{"id":"chatcmpl-1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"hello"}}]}"#;
        let Ok(resp_aad) =
            build_hpke_response_aad(request_id, grant_id, bundle.assurance_tier, req_enc)
        else {
            return mock_error_resp(StatusCode::INTERNAL_SERVER_ERROR);
        };
        let Ok((resp_enc, resp_ct)) = seal_once(resp_pk, HPKE_INFO_V1, &resp_aad, resp_json) else {
            return mock_error_resp(StatusCode::INTERNAL_SERVER_ERROR);
        };
        let mut d_in = Vec::new();
        d_in.extend_from_slice(&resp_enc);
        d_in.extend_from_slice(&resp_ct);
        let digest = sha256_hex(&d_in);
        let outcome = if matches!(mode, MockServerMode::OutcomeUpstreamError) {
            ReceiptOutcome::UpstreamError
        } else {
            ReceiptOutcome::Succeeded
        };
        let Ok(receipt) = make_receipt(
            signer,
            request_id,
            grant_id,
            bundle,
            outcome,
            Some(digest),
            now,
        ) else {
            return mock_error_resp(StatusCode::INTERNAL_SERVER_ERROR);
        };
        let out_env = HpkeResponseEnvelopeV1 {
            schema_version: HPKE_SCHEMA_VERSION.to_owned(),
            request_id: request_id.to_owned(),
            enc_base64: STANDARD.encode(resp_enc),
            ciphertext_base64: STANDARD.encode(resp_ct),
        };
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, HPKE_MEDIA_TYPE)
            .header(
                RECEIPT_HEADER,
                serde_json::to_string(&receipt).unwrap_or_default(),
            )
            .body(Full::new(Bytes::from(
                serde_json::to_vec(&out_env).unwrap_or_default(),
            )))
    }

    #[allow(clippy::too_many_arguments)]
    fn mock_hpke_stream_resp(
        mode: MockServerMode,
        signer: &Ed25519Keypair,
        request_id: &str,
        grant_id: &str,
        bundle: &AttestationBundleV1,
        req_enc: &[u8; 32],
        resp_pk: &[u8; 32],
        now: u64,
    ) -> Result<Response<Full<Bytes>>, hyper::http::Error> {
        let Ok((resp_enc, mut sender)) = setup_base_stream_sender(resp_pk) else {
            return mock_error_resp(StatusCode::INTERNAL_SERVER_ERROR);
        };
        let Ok(aad_prefix) =
            build_hpke_stream_aad_prefix(request_id, grant_id, bundle.assurance_tier, req_enc)
        else {
            return mock_error_resp(StatusCode::INTERNAL_SERVER_ERROR);
        };
        let mut stream_digest = HpkeStreamDigest::new(&resp_enc);
        let mut sse_body = Vec::new();
        let large_frame_storage: Vec<u8>;
        let chunk0_pt: &[u8] = match mode {
            MockServerMode::HpkeStreamNonFinalErrorEvent => {
                b"event: error\ndata: {\"error\":{\"type\":\"upstream_error\"}}\n\n"
            }
            MockServerMode::HpkeStreamNonFinalDone => b":   \ndata: [DONE]\n\n",
            MockServerMode::HpkeResponsesStreamFailedEvent => {
                b"event: response.failed\ndata: {\"type\":\"response.failed\"}\n\n"
            }
            MockServerMode::HpkeResponsesStreamMissingTerminal => {
                b":        \nevent: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n"
            }
            MockServerMode::HpkeResponsesStream { large_frame: false }
            | MockServerMode::HpkeResponsesStreamExtraAfterTerminal => {
                b":        \nevent: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"meta-llama-3-8b\",\"output\":[]}}\n\n"
            }
            MockServerMode::HpkeResponsesStream { large_frame: true } => {
                let big = "R".repeat(160 * 1024);
                large_frame_storage = format!(
                    "event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"r1\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"meta-llama-3-8b\",\"output\":[{{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{big}\"}}]}}]}}}}\n\n"
                )
                .into_bytes();
                &large_frame_storage
            }
            _ => b":        \ndata: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
        };
        if let Ok((seq0, ct0)) = sender.seal_chunk(&aad_prefix, chunk0_pt, false) {
            let _ = stream_digest.update(seq0, false, &ct0);
            let c0 = HpkeStreamChunkV1 {
                schema_version: HPKE_STREAM_SCHEMA_VERSION.to_owned(),
                seq: seq0,
                fin: false,
                ciphertext_base64: STANDARD.encode(ct0),
            };
            sse_body.extend_from_slice(b"event: hpke_chunk\ndata: ");
            sse_body.extend_from_slice(&serde_json::to_vec(&c0).unwrap_or_default());
            sse_body.extend_from_slice(b"\n\n");
        }
        if matches!(mode, MockServerMode::HpkeResponsesStreamExtraAfterTerminal) {
            let extra = b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"late\"}\n\n";
            if let Ok((seq_extra, ct_extra)) = sender.seal_chunk(&aad_prefix, extra, false) {
                let _ = stream_digest.update(seq_extra, false, &ct_extra);
                let ce = HpkeStreamChunkV1 {
                    schema_version: HPKE_STREAM_SCHEMA_VERSION.to_owned(),
                    seq: seq_extra,
                    fin: false,
                    ciphertext_base64: STANDARD.encode(ct_extra),
                };
                sse_body.extend_from_slice(b"event: hpke_chunk\ndata: ");
                sse_body.extend_from_slice(&serde_json::to_vec(&ce).unwrap_or_default());
                sse_body.extend_from_slice(b"\n\n");
            }
        }
        if !matches!(mode, MockServerMode::HpkeStreamTruncated) {
            if let Ok((seq1, ct1)) = sender.seal_chunk(&aad_prefix, b"data: [DONE]\n\n", true) {
                let _ = stream_digest.update(seq1, true, &ct1);
                let c1 = HpkeStreamChunkV1 {
                    schema_version: HPKE_STREAM_SCHEMA_VERSION.to_owned(),
                    seq: seq1,
                    fin: true,
                    ciphertext_base64: STANDARD.encode(ct1),
                };
                sse_body.extend_from_slice(b"event: hpke_chunk\ndata: ");
                sse_body.extend_from_slice(&serde_json::to_vec(&c1).unwrap_or_default());
                sse_body.extend_from_slice(b"\n\n");
            }
            let mut digest_hex = stream_digest.finalize_hex().unwrap_or_default();
            if matches!(mode, MockServerMode::HpkeStreamTamperedReceipt) {
                digest_hex = "f".repeat(64);
            }
            if let Ok(receipt) = make_receipt(
                signer,
                request_id,
                grant_id,
                bundle,
                ReceiptOutcome::Succeeded,
                Some(digest_hex),
                now,
            ) {
                sse_body.extend_from_slice(b"event: oags_receipt\ndata: ");
                sse_body.extend_from_slice(&serde_json::to_vec(&receipt).unwrap_or_default());
                sse_body.extend_from_slice(b"\n\n");
            }
        }
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(HPKE_STREAM_HEADER, "1")
            .header(HPKE_RESPONSE_ENC_HEADER, STANDARD.encode(resp_enc))
            .body(Full::new(Bytes::from(sse_body)))
    }

    #[tokio::test]
    async fn mock_tls13_hpke_single_shot_and_streaming_roundtrip() -> Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let prompt_path = tmp.path().join("prompt.txt");
        std::fs::write(&ca_path, CA_PEM)?;
        std::fs::write(&prompt_path, "hello ballast")?;

        let (addr1, spki1, grant1, h1) =
            spawn_mock_tls_server(MockServerMode::HpkeSingleShot).await?;
        let url1 = format!("https://localhost:{}", addr1.port());
        let cfg1 = RequestConfig {
            url: &url1,
            endpoint: CliEndpoint::Completions,
            model: Some("meta-llama-3-8b"),
            prompt_file: Some(&prompt_path),
            system_file: None,
            prompt_stdin: false,
            body_file: None,
            max_tokens: Some(32),
            stream: false,
            grant_file: None,
            plaintext: false,
            verify_receipt: true,
            timeout_secs: 10,
            nonce: None,
            ca_cert: Some(&ca_path),
            pin_spki: Some(&spki1),
            require_hpke_flag: false,
            attest_options: AttestVerifyOptions::default(),
        };
        let out1 = execute_request_bytes(&cfg1, None, Some(&grant1)).await?;
        assert!(std::str::from_utf8(&out1)?.contains("chatcmpl-1"));
        h1.abort();

        let (addr2, spki2, grant2, h2) = spawn_mock_tls_server(MockServerMode::HpkeStream).await?;
        let url2 = format!("https://localhost:{}", addr2.port());
        let cfg2 = RequestConfig {
            url: &url2,
            endpoint: CliEndpoint::Chat,
            model: Some("meta-llama-3-8b"),
            prompt_file: Some(&prompt_path),
            system_file: None,
            prompt_stdin: false,
            body_file: None,
            max_tokens: None,
            stream: true,
            grant_file: None,
            plaintext: false,
            verify_receipt: true,
            timeout_secs: 10,
            nonce: None,
            ca_cert: Some(&ca_path),
            pin_spki: Some(&spki2),
            require_hpke_flag: false,
            attest_options: AttestVerifyOptions::default(),
        };
        let out2 = execute_request_bytes(&cfg2, None, Some(&grant2)).await?;
        let out2_str = std::str::from_utf8(&out2)?;
        assert!(!out2_str.contains(":        "));
        assert_eq!(
            out2_str,
            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n"
        );
        h2.abort();
        Ok(())
    }

    #[tokio::test]
    async fn mock_tls13_hpke_truncation_tamper_and_confidential_plaintext_refusal(
    ) -> Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let prompt_path = tmp.path().join("prompt.txt");
        std::fs::write(&ca_path, CA_PEM)?;
        std::fs::write(&prompt_path, "hello ballast")?;

        let (addr3, spki3, grant3, h3) =
            spawn_mock_tls_server(MockServerMode::HpkeStreamTruncated).await?;
        let url3 = format!("https://localhost:{}", addr3.port());
        let mut cfg = RequestConfig {
            url: &url3,
            endpoint: CliEndpoint::Chat,
            model: Some("meta-llama-3-8b"),
            prompt_file: Some(&prompt_path),
            system_file: None,
            prompt_stdin: false,
            body_file: None,
            max_tokens: None,
            stream: true,
            grant_file: None,
            plaintext: false,
            verify_receipt: true,
            timeout_secs: 10,
            nonce: None,
            ca_cert: Some(&ca_path),
            pin_spki: Some(&spki3),
            require_hpke_flag: false,
            attest_options: AttestVerifyOptions::default(),
        };
        assert!(matches!(
            execute_request_bytes(&cfg, None, Some(&grant3)).await,
            Err(RequestClientError::InvalidSse(_))
        ));
        h3.abort();

        let (addr4, spki4, grant4, h4) =
            spawn_mock_tls_server(MockServerMode::HpkeStreamTamperedReceipt).await?;
        let url4 = format!("https://localhost:{}", addr4.port());
        cfg.url = &url4;
        cfg.pin_spki = Some(&spki4);
        assert!(matches!(
            execute_request_bytes(&cfg, None, Some(&grant4)).await,
            Err(RequestClientError::ReceiptVerificationFailed(_))
        ));
        h4.abort();

        let (addr5, spki5, grant5, h5) =
            spawn_mock_tls_server(MockServerMode::ConfidentialCpuNoPlaintext).await?;
        let url5 = format!("https://localhost:{}", addr5.port());
        cfg.url = &url5;
        cfg.pin_spki = Some(&spki5);
        cfg.stream = false;
        cfg.plaintext = true;
        assert!(matches!(
            execute_request_bytes(&cfg, None, Some(&grant5)).await,
            Err(RequestClientError::PlaintextDisallowed(
                AssuranceTier::ConfidentialCpu
            ))
        ));
        h5.abort();

        let _ = HPKE_STREAM_INFO_V1;
        Ok(())
    }

    #[test]
    fn wire_names_and_headers_are_pinned() {
        assert_eq!(HPKE_MEDIA_TYPE, "application/vnd.ballast.hpke+json");
        assert_eq!(HPKE_SCHEMA_VERSION, "ballast.hpke.v1");
        assert_eq!(HPKE_STREAM_SCHEMA_VERSION, "ballast.hpke.stream.v1");
        assert_eq!(GRANT_HEADER, "x-oags-grant");
        assert_eq!(RECEIPT_HEADER, "x-oags-receipt");
        assert_eq!(REQUEST_ID_HEADER, "x-request-id");
        assert_eq!(HPKE_STREAM_HEADER, "x-ballast-hpke-stream");
        assert_eq!(HPKE_RESPONSE_ENC_HEADER, "x-ballast-hpke-response-enc");
        assert_eq!(GRANT_ENV_VAR, "BALLAST_OAGS_GRANT");
    }

    #[tokio::test]
    async fn mock_tls13_plaintext_sovereign_local_and_fail_closed_checks(
    ) -> Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let prompt_path = tmp.path().join("prompt.txt");
        std::fs::write(&ca_path, CA_PEM)?;
        std::fs::write(&prompt_path, "hello")?;

        // 1. sovereign-local lacking hpke_public_key_base64 fails closed unless --plaintext
        let (addr1, spki1, grant1, h1) =
            spawn_mock_tls_server(MockServerMode::SovereignLocalPlaintextSingleShot {
                omit_hpke_key: true,
            })
            .await?;
        let url1 = format!("https://localhost:{}", addr1.port());
        let mut cfg = RequestConfig {
            url: &url1,
            endpoint: CliEndpoint::Chat,
            model: Some("meta-llama-3-8b"),
            prompt_file: Some(&prompt_path),
            system_file: None,
            prompt_stdin: false,
            body_file: None,
            max_tokens: None,
            stream: false,
            grant_file: None,
            plaintext: false,
            verify_receipt: true,
            timeout_secs: 10,
            nonce: None,
            ca_cert: Some(&ca_path),
            pin_spki: Some(&spki1),
            require_hpke_flag: false,
            attest_options: AttestVerifyOptions::default(),
        };
        let missing_hpke_err = execute_request_bytes(&cfg, None, Some(&grant1)).await;
        assert!(matches!(
            missing_hpke_err,
            Err(RequestClientError::AttestClient(
                AttestClientError::MissingHpkeKey
            ))
        ));

        // With --plaintext on sovereign-local, succeeds and verifies receipt
        cfg.plaintext = true;
        let pt_out = execute_request_bytes(&cfg, None, Some(&grant1)).await?;
        assert!(std::str::from_utf8(&pt_out)?.contains("\"plain\""));

        // Mode mismatch: client --stream against single-shot response rejects
        cfg.stream = true;
        let mode_err = execute_request_bytes(&cfg, None, Some(&grant1)).await;
        assert!(matches!(mode_err, Err(RequestClientError::ModeMismatch(_))));
        h1.abort();

        // 2. Plaintext streaming succeeds and rejects trailing events after oags_receipt
        let (addr2, spki2, grant2, h2) =
            spawn_mock_tls_server(MockServerMode::SovereignLocalPlaintextStream {
                trailing_event: false,
            })
            .await?;
        let url2 = format!("https://localhost:{}", addr2.port());
        cfg.url = &url2;
        cfg.pin_spki = Some(&spki2);
        let stream_out = execute_request_bytes(&cfg, None, Some(&grant2)).await?;
        assert_eq!(
            std::str::from_utf8(&stream_out)?,
            "data: {\"choices\":[{\"delta\":{\"content\":\"pt\"}}]}\n\ndata: [DONE]\n\n"
        );
        h2.abort();

        let (addr3, spki3, grant3, h3) =
            spawn_mock_tls_server(MockServerMode::SovereignLocalPlaintextStream {
                trailing_event: true,
            })
            .await?;
        let url3 = format!("https://localhost:{}", addr3.port());
        cfg.url = &url3;
        cfg.pin_spki = Some(&spki3);
        let trailing_err = execute_request_bytes(&cfg, None, Some(&grant3)).await;
        assert!(matches!(
            trailing_err,
            Err(RequestClientError::InvalidSse(_))
        ));
        h3.abort();

        // 3. Redirect 302 rejected
        let (addr4, spki4, grant4, h4) = spawn_mock_tls_server(MockServerMode::Redirect302).await?;
        let url4 = format!("https://localhost:{}", addr4.port());
        cfg.url = &url4;
        cfg.pin_spki = Some(&spki4);
        cfg.stream = false;
        let redir_err = execute_request_bytes(&cfg, None, Some(&grant4)).await;
        assert!(matches!(
            redir_err,
            Err(RequestClientError::RedirectDisallowed(StatusCode::FOUND))
        ));
        h4.abort();

        // 4. UpstreamError receipt outcome rejected
        let (addr5, spki5, grant5, h5) =
            spawn_mock_tls_server(MockServerMode::OutcomeUpstreamError).await?;
        let url5 = format!("https://localhost:{}", addr5.port());
        cfg.url = &url5;
        cfg.pin_spki = Some(&spki5);
        cfg.plaintext = false;
        let outcome_err = execute_request_bytes(&cfg, None, Some(&grant5)).await;
        assert!(matches!(
            outcome_err,
            Err(RequestClientError::ReceiptVerificationFailed(_))
        ));
        h5.abort();

        Ok(())
    }

    #[tokio::test]
    async fn mock_tls13_confidential_cpu_without_require_pki_and_grant_min_tier_refusal(
    ) -> Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let prompt_path = tmp.path().join("prompt.txt");
        std::fs::write(&ca_path, CA_PEM)?;
        std::fs::write(&prompt_path, "confidential prompt")?;

        // H1: HPKE request against confidential-cpu without --require-pki fails before POST
        let cpu_srv =
            spawn_mock_tls_server_full(MockServerMode::ConfidentialCpuNoPlaintext).await?;
        let cpu_url = format!("https://localhost:{}", cpu_srv.addr.port());
        let cfg_no_pki = RequestConfig {
            url: &cpu_url,
            endpoint: CliEndpoint::Chat,
            model: Some("meta-llama-3-8b"),
            prompt_file: Some(&prompt_path),
            system_file: None,
            prompt_stdin: false,
            body_file: None,
            max_tokens: None,
            stream: false,
            grant_file: None,
            plaintext: false,
            verify_receipt: true,
            timeout_secs: 10,
            nonce: None,
            ca_cert: Some(&ca_path),
            pin_spki: Some(&cpu_srv.spki),
            require_hpke_flag: false,
            attest_options: AttestVerifyOptions::default(),
        };
        let pki_err = execute_request_bytes(&cfg_no_pki, None, Some(&cpu_srv.grant_token)).await;
        assert!(matches!(
            pki_err,
            Err(RequestClientError::PkiRequiredForConfidentialTier(
                AssuranceTier::ConfidentialCpu
            ))
        ));
        assert_eq!(cpu_srv.post_count.load(Ordering::SeqCst), 0);
        cpu_srv.handle.abort();

        // H2: --plaintext with a confidential-cpu grant against sovereign-local fails before POST
        let local_srv =
            spawn_mock_tls_server_full(MockServerMode::SovereignLocalPlaintextSingleShot {
                omit_hpke_key: true,
            })
            .await?;
        let local_url = format!("https://localhost:{}", local_srv.addr.port());
        let cfg_grant_tier = RequestConfig {
            url: &local_url,
            endpoint: CliEndpoint::Chat,
            model: Some("meta-llama-3-8b"),
            prompt_file: Some(&prompt_path),
            system_file: None,
            prompt_stdin: false,
            body_file: None,
            max_tokens: None,
            stream: false,
            grant_file: None,
            plaintext: true,
            verify_receipt: true,
            timeout_secs: 10,
            nonce: None,
            ca_cert: Some(&ca_path),
            pin_spki: Some(&local_srv.spki),
            require_hpke_flag: false,
            attest_options: AttestVerifyOptions::default(),
        };
        let tier_err =
            execute_request_bytes(&cfg_grant_tier, None, Some(&local_srv.cpu_grant_token)).await;
        assert!(matches!(
            tier_err,
            Err(RequestClientError::AttestClient(
                AttestClientError::TierBelowMinimum {
                    actual: AssuranceTier::SovereignLocal,
                    required: AssuranceTier::ConfidentialCpu
                }
            ))
        ));
        assert_eq!(local_srv.post_count.load(Ordering::SeqCst), 0);
        local_srv.handle.abort();
        Ok(())
    }

    #[tokio::test]
    async fn mock_tls13_non_final_hpke_chunk_rejects_error_event_and_premature_done(
    ) -> Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let prompt_path = tmp.path().join("prompt.txt");
        std::fs::write(&ca_path, CA_PEM)?;
        std::fs::write(&prompt_path, "stream test")?;

        for mode in [
            MockServerMode::HpkeStreamNonFinalErrorEvent,
            MockServerMode::HpkeStreamNonFinalDone,
        ] {
            let srv = spawn_mock_tls_server_full(mode).await?;
            let url = format!("https://localhost:{}", srv.addr.port());
            let cfg = RequestConfig {
                url: &url,
                endpoint: CliEndpoint::Chat,
                model: Some("meta-llama-3-8b"),
                prompt_file: Some(&prompt_path),
                system_file: None,
                prompt_stdin: false,
                body_file: None,
                max_tokens: None,
                stream: true,
                grant_file: None,
                plaintext: false,
                verify_receipt: true,
                timeout_secs: 10,
                nonce: None,
                ca_cert: Some(&ca_path),
                pin_spki: Some(&srv.spki),
                require_hpke_flag: false,
                attest_options: AttestVerifyOptions::default(),
            };
            let err = execute_request_bytes(&cfg, None, Some(&srv.grant_token)).await;
            assert!(matches!(err, Err(RequestClientError::InvalidSse(_))));
            srv.handle.abort();
        }
        Ok(())
    }

    #[test]
    fn responses_client_flags_body_file_and_2mib_sse_limit() -> Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let prompt_path = tmp.path().join("prompt.txt");
        let body_path = tmp.path().join("responses_body.json");
        std::fs::write(&prompt_path, "hello responses")?;
        std::fs::write(
            &body_path,
            r#"{"model":"meta-llama-3-8b","input":"hi","store":false}"#,
        )?;

        let cfg_prompt = RequestConfig {
            url: "https://localhost:8443",
            endpoint: CliEndpoint::Responses,
            model: Some("meta-llama-3-8b"),
            prompt_file: Some(&prompt_path),
            system_file: None,
            prompt_stdin: false,
            body_file: None,
            max_tokens: Some(64),
            stream: true,
            grant_file: None,
            plaintext: false,
            verify_receipt: true,
            timeout_secs: 60,
            nonce: None,
            ca_cert: None,
            pin_spki: None,
            require_hpke_flag: false,
            attest_options: AttestVerifyOptions::default(),
        };
        let built_prompt = build_request_payload(&cfg_prompt, None)?;
        assert!(built_prompt.stream);
        let parsed_prompt: ResponsesRequestV1 = parse_json_no_duplicate_keys(&built_prompt.body)?;
        assert_eq!(parsed_prompt.stream, Some(true));
        assert_eq!(parsed_prompt.store, Some(false));

        let cfg_body = RequestConfig {
            prompt_file: None,
            body_file: Some(&body_path),
            max_tokens: None,
            ..cfg_prompt
        };
        let built_body = build_request_payload(&cfg_body, None)?;
        assert!(built_body.stream);
        let parsed_body: ResponsesRequestV1 = parse_json_no_duplicate_keys(&built_body.body)?;
        assert_eq!(parsed_body.stream, Some(true));

        let mut reader = SseEventReader::with_limit(MAX_CLIENT_RESPONSES_SSE_EVENT_BYTES);
        let large_ok = format!(
            "event: response.completed\ndata: {{\"type\":\"response.completed\",\"pad\":\"{}\"}}\n\n",
            "x".repeat(300 * 1024)
        );
        let events = reader.push_bytes(large_ok.as_bytes())?;
        assert_eq!(events.len(), 1);
        assert_eq!(
            events.first().and_then(|e| e.event.as_deref()),
            Some("response.completed")
        );

        let over_2mib = vec![b'a'; MAX_CLIENT_RESPONSES_SSE_EVENT_BYTES.saturating_add(1)];
        assert!(matches!(
            reader.push_bytes(&over_2mib),
            Err(RequestClientError::SseEventTooLarge)
        ));
        Ok(())
    }

    fn responses_test_cfg<'a>(
        url: &'a str,
        prompt_path: &'a Path,
        ca_path: &'a Path,
        pin_spki: &'a str,
        plaintext: bool,
    ) -> RequestConfig<'a> {
        RequestConfig {
            url,
            endpoint: CliEndpoint::Responses,
            model: Some("meta-llama-3-8b"),
            prompt_file: Some(prompt_path),
            system_file: None,
            prompt_stdin: false,
            body_file: None,
            max_tokens: None,
            stream: true,
            grant_file: None,
            plaintext,
            verify_receipt: true,
            timeout_secs: 10,
            nonce: None,
            ca_cert: Some(ca_path),
            pin_spki: Some(pin_spki),
            require_hpke_flag: false,
            attest_options: AttestVerifyOptions::default(),
        }
    }

    #[tokio::test]
    async fn mock_tls13_responses_plaintext_and_hpke_streaming() -> Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let ca_path = tmp.path().join("ca.pem");
        let prompt_path = tmp.path().join("prompt.txt");
        std::fs::write(&ca_path, CA_PEM)?;
        std::fs::write(&prompt_path, "stream responses")?;

        // 1. Plaintext streaming preserves event: response.* framing and requires terminal event.
        let srv_pt =
            spawn_mock_tls_server_full(MockServerMode::SovereignLocalPlaintextResponsesStream {
                mismatch_event: false,
                missing_terminal: false,
            })
            .await?;
        let url_pt = format!("https://localhost:{}", srv_pt.addr.port());
        let cfg_pt = responses_test_cfg(&url_pt, &prompt_path, &ca_path, &srv_pt.spki, true);
        let pt_out = execute_request_bytes(&cfg_pt, None, Some(&srv_pt.grant_token)).await?;
        assert_eq!(
            std::str::from_utf8(&pt_out)?,
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\nevent: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"meta-llama-3-8b\",\"output\":[]}}\n\ndata: [DONE]\n\n"
        );
        srv_pt.handle.abort();

        // 2. Plaintext event/type mismatch and delta-only + [DONE] (missing terminal event) fail closed.
        for (mismatch_event, missing_terminal) in [(true, false), (false, true)] {
            let srv_bad_pt = spawn_mock_tls_server_full(
                MockServerMode::SovereignLocalPlaintextResponsesStream {
                    mismatch_event,
                    missing_terminal,
                },
            )
            .await?;
            let url_bad_pt = format!("https://localhost:{}", srv_bad_pt.addr.port());
            let cfg_bad_pt =
                responses_test_cfg(&url_bad_pt, &prompt_path, &ca_path, &srv_bad_pt.spki, true);
            assert!(matches!(
                execute_request_bytes(&cfg_bad_pt, None, Some(&srv_bad_pt.grant_token)).await,
                Err(RequestClientError::InvalidSse(_))
            ));
            srv_bad_pt.handle.abort();
        }

        // 3. HPKE chunked streaming (> 128 KiB frame within 2 MiB client cap) succeeds.
        let srv_hpke =
            spawn_mock_tls_server_full(MockServerMode::HpkeResponsesStream { large_frame: true })
                .await?;
        let url_hpke = format!("https://localhost:{}", srv_hpke.addr.port());
        let cfg_hpke = responses_test_cfg(&url_hpke, &prompt_path, &ca_path, &srv_hpke.spki, false);
        let hpke_out = execute_request_bytes(&cfg_hpke, None, Some(&srv_hpke.grant_token)).await?;
        let hpke_str = std::str::from_utf8(&hpke_out)?;
        assert!(hpke_str.starts_with("event: response.completed\ndata: "));
        assert!(hpke_str.ends_with("\n\ndata: [DONE]\n\n"));
        srv_hpke.handle.abort();

        // 4. HPKE non-final response.failed, missing terminal event before fin, and extra event after terminal fail closed.
        for bad_mode in [
            MockServerMode::HpkeResponsesStreamFailedEvent,
            MockServerMode::HpkeResponsesStreamMissingTerminal,
            MockServerMode::HpkeResponsesStreamExtraAfterTerminal,
        ] {
            let srv_failed = spawn_mock_tls_server_full(bad_mode).await?;
            let url_failed = format!("https://localhost:{}", srv_failed.addr.port());
            let cfg_failed =
                responses_test_cfg(&url_failed, &prompt_path, &ca_path, &srv_failed.spki, false);
            assert!(matches!(
                execute_request_bytes(&cfg_failed, None, Some(&srv_failed.grant_token)).await,
                Err(RequestClientError::InvalidSse(_))
            ));
            srv_failed.handle.abort();
        }
        Ok(())
    }

    #[test]
    fn verify_receipt_checks_enforces_unified_multi_lora_rule() -> Result<(), Box<dyn Error>> {
        use ballast_core::schema::MeasuredAdapterV1;

        let kp = Ed25519Keypair::generate()?;
        let now = wall_clock_unix()?;
        let mut bundle_payload = make_test_bundle(&kp, "meta-llama-3-8b", now)?.payload();
        let adapter_sha = "e".repeat(64);
        bundle_payload.lora_adapters = vec![MeasuredAdapterV1 {
            adapter_id: "lora-alpha".to_string(),
            manifest_sha256: adapter_sha.clone(),
        }];
        let bundle = bundle_payload
            .clone()
            .into_signed(sign_attestation(&kp, &bundle_payload)?);
        let vk = kp.verifying_key_bytes();
        let env_sha = "d".repeat(64);

        let sign_adapter_receipt = |model_id: &str, adapter_digest: Option<String>| {
            let mut p = make_receipt(
                &kp,
                "req_1",
                "grt_1",
                &bundle,
                ReceiptOutcome::Succeeded,
                Some(env_sha.clone()),
                now,
            )?
            .payload();
            p.model_id = model_id.to_string();
            p.adapter_manifest_sha256 = adapter_digest;
            let sig = sign_receipt(&kp, &p)?;
            Ok::<_, Box<dyn Error>>(p.into_signed(sig))
        };

        // 1. Valid adapter receipt passes.
        let valid_adapter = sign_adapter_receipt("lora-alpha", Some(adapter_sha.clone()))?;
        assert!(verify_receipt_checks(
            &valid_adapter,
            &vk,
            "req_1",
            "grt_1",
            "lora-alpha",
            &bundle,
            Some(&env_sha),
        )
        .is_ok());

        // 2. Stripped adapter_manifest_sha256 fails closed.
        let stripped = sign_adapter_receipt("lora-alpha", None)?;
        assert!(matches!(
            verify_receipt_checks(
                &stripped,
                &vk,
                "req_1",
                "grt_1",
                "lora-alpha",
                &bundle,
                Some(&env_sha),
            ),
            Err(RequestClientError::ReceiptVerificationFailed(_))
        ));

        // 3. Tampered adapter_manifest_sha256 fails closed.
        let tampered = sign_adapter_receipt("lora-alpha", Some("f".repeat(64)))?;
        assert!(matches!(
            verify_receipt_checks(
                &tampered,
                &vk,
                "req_1",
                "grt_1",
                "lora-alpha",
                &bundle,
                Some(&env_sha),
            ),
            Err(RequestClientError::ReceiptVerificationFailed(_))
        ));

        // 4. Base receipt returned when client requested adapter fails closed.
        let base_receipt = sign_adapter_receipt("meta-llama-3-8b", None)?;
        assert!(matches!(
            verify_receipt_checks(
                &base_receipt,
                &vk,
                "req_1",
                "grt_1",
                "lora-alpha",
                &bundle,
                Some(&env_sha),
            ),
            Err(RequestClientError::ReceiptVerificationFailed(_))
        ));

        // 5. Base receipt with unexpected adapter_manifest_sha256 fails closed.
        let base_with_adapter = sign_adapter_receipt("meta-llama-3-8b", Some(adapter_sha))?;
        assert!(matches!(
            verify_receipt_checks(
                &base_with_adapter,
                &vk,
                "req_1",
                "grt_1",
                "meta-llama-3-8b",
                &bundle,
                Some(&env_sha),
            ),
            Err(RequestClientError::ReceiptVerificationFailed(_))
        ));
        Ok(())
    }
}
