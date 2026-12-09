// SPDX-License-Identifier: Apache-2.0

//! Fail-closed TLS 1.3 inference client (`ballast request` / `ballast chat`).
//!
//! Performs remote attestation verification first, connects over TLS 1.3 pinned
//! to the attested `tls_spki_sha256`, encrypts requests with RFC 9180 HPKE by
//! default, buffers and authenticates responses (single-shot or SSE streaming),
//! and verifies the signed `InferenceReceiptV1` before writing anything to stdout.

use crate::attest_client::{
    connect_pinned, fetch_and_verify_attestation_with_timeout, load_root_store,
    read_file_capped_zeroizing, read_reader_capped, wall_clock_unix, AttestClientError,
    AttestVerifyOptions, MAX_CLI_FILE_BYTES,
};
use ballast_attest::AttestError;
use ballast_core::schema::{
    build_hpke_request_aad, build_hpke_request_aad_v2, build_hpke_response_aad,
    build_hpke_stream_aad_prefix, parse_json_no_duplicate_keys, AttestationBundleV1,
    ChatCompletionRequestV1, ChatMessage, ChatMessageRole, CompletionPrompt, CompletionRequestV1,
    EmbeddingInput, EmbeddingRequestV1, HpkeRequestEnvelopeV1, HpkeResponseEnvelopeV1,
    HpkeStreamChunkV1, InferenceReceiptV1, OagsInferenceGrantV1, ReceiptOutcome, ResponsesInputV1,
    ResponsesRequestV1, SchemaError, StreamOptionsV1, HPKE_MEDIA_TYPE, HPKE_SCHEMA_VERSION,
};
use ballast_core::AssuranceTier;
use ballast_crypto::hpke::{
    open_once, seal_once, setup_base_stream_recipient, HpkeStreamDigest, RecipientKeypair,
    HPKE_INFO_V1,
};
use ballast_crypto::receipt::{
    parse_verifying_key_base64, verify_receipt, MAX_GRANT_ENVELOPE_BYTES,
};
use ballast_crypto::{fill_random, sha256_hex, CryptoError};
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine as _;
use clap::ValueEnum;
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::Bytes;
use hyper::client::conn::http1;
use hyper::{header, HeaderMap, Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use std::path::Path;
use std::time::Duration;
use thiserror::Error;
use zeroize::Zeroizing;

/// Maximum single SSE event frame buffered by the client before `\n\n` or `\r\n\r\n` (128 KiB).
pub(crate) const MAX_CLIENT_SSE_EVENT_BYTES: usize = 128 * 1024;
/// Maximum total decrypted/plaintext streaming output buffered before verification (16 MiB).
pub(crate) const MAX_CLIENT_STREAM_OUTPUT_BYTES: usize = 16 * 1024 * 1024;
/// Maximum single-shot response body read by the client (16 MiB).
pub(crate) const MAX_SINGLE_SHOT_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum allowed `--timeout-secs` value.
pub(crate) const MAX_TIMEOUT_SECS: u64 = 3600;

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
    #[error("SSE event exceeded 128 KiB limit")]
    SseEventTooLarge,
    #[error("streaming output exceeded 16 MiB verification buffer limit")]
    StreamOutputTooLarge,
    #[error("invalid SSE stream: {0}")]
    InvalidSse(&'static str),
    #[error("missing mandatory OAGS inference receipt")]
    MissingReceipt,
    #[error("OAGS inference receipt verification failed: {0}")]
    ReceiptVerificationFailed(&'static str),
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
#[derive(Debug, Default)]
pub(crate) struct VerifiedOutput {
    chunks: Vec<Zeroizing<Vec<u8>>>,
    total_bytes: usize,
}

impl VerifiedOutput {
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

    #[cfg(test)]
    fn into_concatenated(self) -> Zeroizing<Vec<u8>> {
        let mut out = Zeroizing::new(Vec::with_capacity(self.total_bytes));
        for chunk in self.chunks {
            out.extend_from_slice(&chunk);
        }
        out
    }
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

    let (attest_url, request_url) = build_service_urls(cfg.url, cfg.endpoint)?;
    let (request_plaintext, stream) = build_request_payload(cfg, stdin_override)?;
    let loaded_grant = load_grant(cfg.grant_file, grant_env_override)?;

    let ca_path = cfg.ca_cert.ok_or(AttestClientError::MissingCaCert)?;
    let inference_roots = load_root_store(ca_path)?;

    let io_timeout = Duration::from_secs(cfg.timeout_secs);
    let mut attest_opts = cfg.attest_options.clone();
    attest_opts.require_hpke = !cfg.plaintext;
    let effective_min_tier = match attest_opts.min_tier {
        Some(cli_tier) => cli_tier.max(loaded_grant.min_assurance_tier),
        None => loaded_grant.min_assurance_tier,
    };
    attest_opts.min_tier = Some(effective_min_tier);

    let bundle = fetch_and_verify_attestation_with_timeout(
        &attest_url,
        cfg.nonce,
        Some(ca_path),
        cfg.pin_spki,
        &attest_opts,
        io_timeout,
    )
    .await?;

    enforce_plaintext_policy(cfg.plaintext, &bundle, &attest_opts)?;
    if bundle.assurance_tier != AssuranceTier::SovereignLocal && !attest_opts.require_pki {
        return Err(RequestClientError::PkiRequiredForConfidentialTier(
            bundle.assurance_tier,
        ));
    }
    let server_hpke_pubkey = if cfg.plaintext {
        None
    } else {
        Some(decode_bundle_hpke_key_bytes(&bundle)?)
    };
    let receipt_verifying_key = parse_verifying_key_base64(&bundle.receipt_verifying_key_base64)?;

    let conn = connect_pinned(
        &request_url,
        inference_roots,
        Some(&bundle.tls_spki_sha256),
        io_timeout,
    )
    .await?;

    let request_id = generate_request_id()?;
    let expires_at_unix = wall_clock_unix()?.saturating_add(ENVELOPE_TTL_SECS);
    let prepared = prepare_request_body(
        cfg.endpoint,
        &request_id,
        &loaded_grant.grant_id,
        bundle.assurance_tier,
        expires_at_unix,
        request_plaintext,
        server_hpke_pubkey.as_ref(),
    )?;

    let ctx = RequestVerificationContext {
        request_id: &request_id,
        grant_id: &loaded_grant.grant_id,
        bundle: &bundle,
        verifying_key: &receipt_verifying_key,
        verify_receipt: cfg.verify_receipt,
    };

    tokio::time::timeout(
        io_timeout,
        send_and_verify_response(
            conn,
            &loaded_grant.token,
            prepared.content_type,
            prepared.body_bytes,
            stream,
            prepared.hpke_session,
            &ctx,
        ),
    )
    .await
    .map_err(|_| RequestClientError::Timeout)?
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
    request_plaintext: Zeroizing<Vec<u8>>,
    server_hpke_pubkey: Option<&[u8; 32]>,
) -> Result<PreparedRequestBody, RequestClientError> {
    let Some(server_pk) = server_hpke_pubkey else {
        return Ok(PreparedRequestBody {
            content_type: "application/json",
            body_bytes: request_plaintext,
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
        CliEndpoint::Completions | CliEndpoint::Embeddings | CliEndpoint::Responses => {
            build_hpke_request_aad_v2(
                endpoint.path(),
                request_id,
                grant_id,
                assurance_tier,
                expires_at_unix,
                &response_pubkey,
            )?
        }
    };
    let (req_enc_vec, ciphertext) = seal_once(server_pk, HPKE_INFO_V1, &aad, &request_plaintext)?;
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
        hpke_session: Some(HpkeClientSession {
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

struct HpkeClientSession {
    response_keypair: RecipientKeypair,
    request_enc: [u8; 32],
}

struct RequestVerificationContext<'a> {
    request_id: &'a str,
    grant_id: &'a str,
    bundle: &'a AttestationBundleV1,
    verifying_key: &'a [u8; 32],
    verify_receipt: bool,
}

async fn send_and_verify_response(
    conn: crate::attest_client::PinnedTlsConnection,
    grant_token: &str,
    content_type: &'static str,
    body_bytes: Zeroizing<Vec<u8>>,
    stream: bool,
    hpke_session: Option<HpkeClientSession>,
    ctx: &RequestVerificationContext<'_>,
) -> Result<VerifiedOutput, RequestClientError> {
    let parsed = conn.parsed;
    let io = TokioIo::new(conn.stream);
    let (mut sender, http_conn) = http1::handshake(io)
        .await
        .map_err(|err| RequestClientError::Http(err.to_string()))?;
    let conn_task = tokio::spawn(async move {
        let _ = http_conn.await;
    });

    let req = Request::builder()
        .method(Method::POST)
        .uri(&parsed.path)
        .header(header::HOST, &parsed.host_header)
        .header(header::CONTENT_TYPE, content_type)
        .header(GRANT_HEADER, grant_token)
        .header(REQUEST_ID_HEADER, ctx.request_id)
        .header(header::CONNECTION, "close")
        .body(Full::new(Bytes::copy_from_slice(&body_bytes)))
        .map_err(|err| RequestClientError::Http(err.to_string()))?;
    drop(body_bytes);

    let response = sender.send_request(req).await.map_err(|err| {
        conn_task.abort();
        RequestClientError::Http(err.to_string())
    })?;

    let status = response.status();
    if status.is_redirection() {
        conn_task.abort();
        return Err(RequestClientError::RedirectDisallowed(status));
    }
    if status != StatusCode::OK {
        conn_task.abort();
        return Err(RequestClientError::HttpStatus(status));
    }

    let result = match (hpke_session, stream) {
        (Some(session), false) => handle_hpke_single_shot(response, &session, ctx).await,
        (Some(session), true) => handle_hpke_stream(response, &session, ctx).await,
        (None, false) => handle_plaintext_single_shot(response, ctx).await,
        (None, true) => handle_plaintext_stream(response, ctx).await,
    };
    conn_task.abort();
    result
}

async fn handle_hpke_single_shot(
    response: hyper::Response<hyper::body::Incoming>,
    session: &HpkeClientSession,
    ctx: &RequestVerificationContext<'_>,
) -> Result<VerifiedOutput, RequestClientError> {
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

    let envelope: HpkeResponseEnvelopeV1 = parse_json_no_duplicate_keys(&body)?;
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
        &session.request_enc,
    )?;
    let plaintext = open_once(
        session.response_keypair.secret(),
        &response_enc,
        HPKE_INFO_V1,
        &resp_aad,
        &ciphertext,
    )?;

    let mut digest_input = Vec::with_capacity(response_enc.len().saturating_add(ciphertext.len()));
    digest_input.extend_from_slice(&response_enc);
    digest_input.extend_from_slice(&ciphertext);
    let expected_digest = sha256_hex(&digest_input);

    if let Some(ref receipt) = receipt {
        verify_receipt_checks(
            receipt,
            ctx.verifying_key,
            ctx.request_id,
            ctx.grant_id,
            ctx.bundle,
            Some(&expected_digest),
        )?;
    }

    Ok(VerifiedOutput::from_single(plaintext))
}

async fn handle_plaintext_single_shot(
    response: hyper::Response<hyper::body::Incoming>,
    ctx: &RequestVerificationContext<'_>,
) -> Result<VerifiedOutput, RequestClientError> {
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
            ctx.bundle,
            None,
        )?;
    }

    Ok(VerifiedOutput::from_single(body_buf))
}

async fn handle_hpke_stream(
    response: hyper::Response<hyper::body::Incoming>,
    session: &HpkeClientSession,
    ctx: &RequestVerificationContext<'_>,
) -> Result<VerifiedOutput, RequestClientError> {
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

    let mut opener = setup_base_stream_recipient(&response_enc, session.response_keypair.secret())?;
    let aad_prefix = build_hpke_stream_aad_prefix(
        ctx.request_id,
        ctx.grant_id,
        ctx.bundle.assurance_tier,
        &session.request_enc,
    )?;
    let mut digest = HpkeStreamDigest::new(&response_enc);

    let mut output = VerifiedOutput::default();
    let mut receipt: Option<InferenceReceiptV1> = None;
    let mut sse_reader = SseEventReader::default();

    let mut body = response.into_body();
    while let Some(frame_res) = body.frame().await {
        let frame = frame_res.map_err(|err| RequestClientError::Http(err.to_string()))?;
        let Ok(data) = frame.into_data() else {
            continue;
        };
        let events = sse_reader.push_bytes(&data)?;
        for event in events {
            process_hpke_sse_event(
                event,
                &mut opener,
                &aad_prefix,
                &mut digest,
                &mut output,
                &mut receipt,
            )?;
        }
    }
    sse_reader.finish()?;

    if !opener.is_completed() {
        return Err(RequestClientError::InvalidSse(
            "HPKE stream closed before terminal fin chunk",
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
            ctx.bundle,
            Some(&expected_digest),
        )?;
    }

    Ok(output)
}

fn process_hpke_sse_event(
    event: ParsedSseEvent,
    opener: &mut ballast_crypto::hpke::StreamRecipientContext,
    aad_prefix: &[u8],
    digest: &mut HpkeStreamDigest,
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
        if plaintext.as_slice() != b"data: [DONE]\n\n" {
            return Err(RequestClientError::InvalidSse(
                "terminal hpke_chunk was not data: [DONE]",
            ));
        }
        output.push_chunk(Zeroizing::new(b"data: [DONE]\n\n".to_vec()))?;
    } else {
        let stripped = strip_leading_sse_comments(&plaintext);
        validate_non_final_hpke_frame(stripped)?;
        let out_chunk = if stripped.len() == plaintext.len() {
            plaintext
        } else {
            Zeroizing::new(stripped.to_vec())
        };
        output.push_chunk(out_chunk)?;
    }

    Ok(())
}

fn validate_non_final_hpke_frame(stripped: &[u8]) -> Result<(), RequestClientError> {
    let inner = stripped
        .strip_suffix(b"\r\n\r\n")
        .or_else(|| stripped.strip_suffix(b"\n\n"))
        .ok_or(RequestClientError::InvalidSse(
            "non-final HPKE frame missing SSE delimiter",
        ))?;
    if frame_boundary(inner).is_some() {
        return Err(RequestClientError::InvalidSse(
            "non-final HPKE chunk contains multiple SSE frames",
        ));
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
    Ok(())
}

async fn handle_plaintext_stream(
    response: hyper::Response<hyper::body::Incoming>,
    ctx: &RequestVerificationContext<'_>,
) -> Result<VerifiedOutput, RequestClientError> {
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

    let mut output = VerifiedOutput::default();
    let mut seen_done = false;
    let mut receipt: Option<InferenceReceiptV1> = None;
    let mut sse_reader = SseEventReader::default();

    let mut body = response.into_body();
    while let Some(frame_res) = body.frame().await {
        let frame = frame_res.map_err(|err| RequestClientError::Http(err.to_string()))?;
        let Ok(data) = frame.into_data() else {
            continue;
        };
        let events = sse_reader.push_bytes(&data)?;
        for event in events {
            process_plaintext_sse_event(event, &mut seen_done, &mut output, &mut receipt)?;
        }
    }
    sse_reader.finish()?;

    if !seen_done {
        return Err(RequestClientError::InvalidSse(
            "plaintext stream closed before [DONE]",
        ));
    }
    let receipt = receipt.ok_or(RequestClientError::MissingReceipt)?;

    if ctx.verify_receipt {
        verify_receipt_checks(
            &receipt,
            ctx.verifying_key,
            ctx.request_id,
            ctx.grant_id,
            ctx.bundle,
            None,
        )?;
    }

    Ok(output)
}

fn process_plaintext_sse_event(
    event: ParsedSseEvent,
    seen_done: &mut bool,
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

#[derive(Default)]
struct SseEventReader {
    pending: Zeroizing<Vec<u8>>,
}

impl SseEventReader {
    fn push_bytes(&mut self, chunk: &[u8]) -> Result<Vec<ParsedSseEvent>, RequestClientError> {
        let mut events = Vec::new();
        let mut rest = chunk;
        loop {
            while let Some((end, delimiter)) = frame_boundary(&self.pending) {
                if end > MAX_CLIENT_SSE_EVENT_BYTES {
                    return Err(RequestClientError::SseEventTooLarge);
                }
                let frame = self
                    .pending
                    .get(..end)
                    .ok_or(RequestClientError::InvalidSse("invalid SSE frame slice"))?;
                let parsed = parse_sse_event(frame)?;
                events.push(parsed);
                self.pending.drain(..end.saturating_add(delimiter));
            }
            if rest.is_empty() {
                if self.pending.len() > MAX_CLIENT_SSE_EVENT_BYTES
                    && !could_end_with_partial_delimiter(&self.pending)
                {
                    return Err(RequestClientError::SseEventTooLarge);
                }
                break;
            }
            let max_buf = MAX_CLIENT_SSE_EVENT_BYTES.saturating_add(MAX_SSE_DELIMITER_BYTES);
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

fn could_end_with_partial_delimiter(buf: &[u8]) -> bool {
    buf.ends_with(b"\r\n\r")
        || buf.ends_with(b"\r\n")
        || buf.ends_with(b"\r")
        || buf.ends_with(b"\n")
}

fn frame_boundary(buf: &[u8]) -> Option<(usize, usize)> {
    (0..buf.len()).find_map(|index| {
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
    bundle: &AttestationBundleV1,
    expected_envelope_sha256: Option<&str>,
) -> Result<(), RequestClientError> {
    verify_receipt(verifying_key, receipt)?;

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
    if receipt.assurance_tier != bundle.assurance_tier {
        return Err(RequestClientError::ReceiptVerificationFailed(
            "receipt assurance_tier does not match attestation bundle",
        ));
    }
    if receipt.model_manifest_sha256 != bundle.model_manifest_sha256 {
        return Err(RequestClientError::ReceiptVerificationFailed(
            "receipt model_manifest_sha256 does not match attestation bundle",
        ));
    }
    if receipt.weight_verification != bundle.weight_verification {
        return Err(RequestClientError::ReceiptVerificationFailed(
            "receipt weight_verification does not match attestation bundle",
        ));
    }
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
    let receipt: InferenceReceiptV1 = parse_json_no_duplicate_keys(raw.as_bytes())?;
    Ok(receipt)
}

fn header_media_type(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get(header::CONTENT_TYPE)?.to_str().ok()?;
    let essence = raw.split(';').next()?;
    Some(essence.trim().to_ascii_lowercase())
}

fn build_service_urls(
    raw_url: &str,
    endpoint: CliEndpoint,
) -> Result<(String, String), RequestClientError> {
    let parsed = crate::attest_client::parse_https_url(raw_url)?;
    if parsed.path != "/.well-known/attestation" {
        return Err(RequestClientError::InvalidArgument(
            "--url must be a base https://host[:port] URL without a path",
        ));
    }
    let attest_url = format!("https://{}/.well-known/attestation", parsed.host_header);
    let request_url = format!("https://{}{}", parsed.host_header, endpoint.path());
    Ok((attest_url, request_url))
}

struct LoadedGrant {
    token: Zeroizing<String>,
    grant_id: String,
    min_assurance_tier: AssuranceTier,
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
                Ok(val) => Zeroizing::new(val.trim().to_owned()),
                Err(_) => return Err(RequestClientError::MissingGrant),
            },
        },
    };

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
        min_assurance_tier: grant.min_assurance_tier,
    })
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
    if cfg.endpoint == CliEndpoint::Responses && cfg.stream {
        return Err(RequestClientError::InvalidArgument(
            "--stream is not supported for --endpoint responses",
        ));
    }
    Ok(())
}

fn build_request_payload(
    cfg: &RequestConfig<'_>,
    stdin_override: Option<&[u8]>,
) -> Result<(Zeroizing<Vec<u8>>, bool), RequestClientError> {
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
) -> Result<(Zeroizing<Vec<u8>>, bool), RequestClientError> {
    let stream_options = stream.then_some(StreamOptionsV1 {
        include_usage: Some(true),
    });
    let max_tokens = max_tokens.map(u64::from);

    let serialized = match endpoint {
        CliEndpoint::Chat => {
            let mut messages = Vec::new();
            if let Some(sys) = system_prompt {
                messages.push(ChatMessage {
                    role: ChatMessageRole::System,
                    content: Some(sys.to_owned()),
                    tool_call_id: None,
                    tool_calls: None,
                    name: None,
                });
            }
            messages.push(ChatMessage {
                role: ChatMessageRole::User,
                content: Some(prompt.to_owned()),
                tool_call_id: None,
                tool_calls: None,
                name: None,
            });
            let req = ChatCompletionRequestV1 {
                model,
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
                model,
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
                model,
                input: EmbeddingInput::Single(prompt.to_owned()),
                encoding_format: None,
                dimensions: None,
            };
            serde_json::to_vec(&req).map_err(|err| RequestClientError::Http(err.to_string()))?
        }
        CliEndpoint::Responses => {
            let req = ResponsesRequestV1 {
                model,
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
                stream: Some(false),
            };
            serde_json::to_vec(&req).map_err(|err| RequestClientError::Http(err.to_string()))?
        }
    };

    Ok((Zeroizing::new(serialized), stream))
}

fn build_body_file_payload(
    cfg: &RequestConfig<'_>,
    body_path: &Path,
) -> Result<(Zeroizing<Vec<u8>>, bool), RequestClientError> {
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
            let out = serde_json::to_vec(&req)
                .map_err(|err| RequestClientError::Http(err.to_string()))?;
            Ok((Zeroizing::new(out), stream))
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
            let out = serde_json::to_vec(&req)
                .map_err(|err| RequestClientError::Http(err.to_string()))?;
            Ok((Zeroizing::new(out), stream))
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
            let out = serde_json::to_vec(&req)
                .map_err(|err| RequestClientError::Http(err.to_string()))?;
            Ok((Zeroizing::new(out), false))
        }
        CliEndpoint::Responses => build_responses_body_file_payload(cfg, &raw),
    }
}

fn build_responses_body_file_payload(
    cfg: &RequestConfig<'_>,
    raw: &[u8],
) -> Result<(Zeroizing<Vec<u8>>, bool), RequestClientError> {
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
    if req.stream == Some(true) {
        return Err(RequestClientError::InvalidArgument(
            "stream: true is not supported on --endpoint responses",
        ));
    }
    if let Some(mt) = cfg.max_tokens {
        if req.max_output_tokens.is_some_and(|existing| existing != mt) {
            return Err(RequestClientError::InvalidArgument(
                "--max-tokens conflicts with max_output_tokens in --body-file",
            ));
        }
        req.max_output_tokens = Some(mt);
    }
    let out = serde_json::to_vec(&req).map_err(|err| RequestClientError::Http(err.to_string()))?;
    Ok((Zeroizing::new(out), false))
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
        };
        let sig = sign_receipt(signer, &payload)?;
        Ok(payload.into_signed(sig))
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
        let (bytes, stream) = build_request_payload(&cfg, Some(b"from stdin"))?;
        assert!(!stream);
        let parsed: ChatCompletionRequestV1 = parse_json_no_duplicate_keys(&bytes)?;
        assert_eq!(parsed.messages.len(), 2);

        cfg.prompt_stdin = false;
        cfg.body_file = Some(&body_path);
        assert!(matches!(
            build_request_payload(&cfg, None),
            Err(RequestClientError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn verify_receipt_checks_rejects_mismatches_and_error_outcomes() -> Result<(), Box<dyn Error>> {
        let kp = Ed25519Keypair::generate()?;
        let now = wall_clock_unix()?;
        let bundle_payload = AttestationBundlePayloadV1 {
            schema_version: ATTESTATION_SCHEMA_VERSION.to_owned(),
            assurance_tier: AssuranceTier::SovereignLocal,
            hardware_tee: "none".to_owned(),
            fips_mode: false,
            weight_verification: WeightVerificationMode::MeasuredLocalDir,
            model_id: "meta-llama-3-8b".to_owned(),
            image_digest: None,
            model_manifest_sha256: "b".repeat(64),
            tls_spki_sha256: "c".repeat(64),
            hpke_public_key_base64: None,
            receipt_verifying_key_base64: kp.verifying_key_base64(),
            nonce: "00112233445566778899aabbccddeeff".to_owned(),
            issued_at_unix: now,
            tee_quote_base64: None,
            gpu_attestation: None,
            additional_gpu_attestations: None,
        };
        let b_sig = sign_attestation(&kp, &bundle_payload)?;
        let bundle = bundle_payload.into_signed(b_sig);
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
        verify_receipt_checks(&valid, &vk, "req_1", "grt_1", &bundle, Some(&digest))?;

        let usage_unknown = make_receipt(
            &kp,
            "req_1",
            "grt_1",
            &bundle,
            ReceiptOutcome::UsageUnknown,
            Some(digest.clone()),
            now,
        )?;
        verify_receipt_checks(
            &usage_unknown,
            &vk,
            "req_1",
            "grt_1",
            &bundle,
            Some(&digest),
        )?;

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
            verify_receipt_checks(&err_outcome, &vk, "req_1", "grt_1", &bundle, Some(&digest)),
            Err(RequestClientError::ReceiptVerificationFailed(_))
        ));

        let wrong_digest = "e".repeat(64);
        assert!(matches!(
            verify_receipt_checks(&valid, &vk, "req_1", "grt_1", &bundle, Some(&wrong_digest)),
            Err(RequestClientError::ReceiptVerificationFailed(_))
        ));

        assert!(matches!(
            verify_receipt_checks(&valid, &vk, "req_other", "grt_1", &bundle, Some(&digest)),
            Err(RequestClientError::ReceiptVerificationFailed(_))
        ));

        let mut tampered = valid;
        tampered.prompt_tokens = Some(999);
        assert!(matches!(
            verify_receipt_checks(&tampered, &vk, "req_1", "grt_1", &bundle, Some(&digest)),
            Err(RequestClientError::Crypto(CryptoError::SignatureInvalid))
        ));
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
        SovereignLocalPlaintextSingleShot { omit_hpke_key: bool },
        SovereignLocalPlaintextStream { trailing_event: bool },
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
            hpke_public_key_base64: match mode {
                MockServerMode::SovereignLocalPlaintextSingleShot {
                    omit_hpke_key: true,
                }
                | MockServerMode::SovereignLocalPlaintextStream { .. } => None,
                _ => Some(server_hpke.public_key().public_key_base64()),
            },
            receipt_verifying_key_base64: signer.verifying_key_base64(),
            nonce,
            issued_at_unix: now,
            tee_quote_base64,
            gpu_attestation: None,
            additional_gpu_attestations: None,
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
            MockServerMode::HpkeSingleShot
            | MockServerMode::OutcomeUpstreamError
            | MockServerMode::HpkeStream
            | MockServerMode::HpkeStreamTruncated
            | MockServerMode::HpkeStreamTamperedReceipt
            | MockServerMode::HpkeStreamNonFinalErrorEvent
            | MockServerMode::HpkeStreamNonFinalDone => mock_hpke_dispatch(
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
            | MockServerMode::HpkeStreamNonFinalDone => mock_hpke_stream_resp(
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
        let chunk0_pt: &[u8] = match mode {
            MockServerMode::HpkeStreamNonFinalErrorEvent => {
                b"event: error\ndata: {\"error\":{\"type\":\"upstream_error\"}}\n\n"
            }
            MockServerMode::HpkeStreamNonFinalDone => b":   \ndata: [DONE]\n\n",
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
}
