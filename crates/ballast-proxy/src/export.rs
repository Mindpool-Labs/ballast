// SPDX-License-Identifier: Apache-2.0

//! Bounded, non-blocking, air-gap-safe TLS 1.3 exporters for content-free OIPS signals and
//! signed OAGS inference receipts.
//!
//! Exporters are strictly opt-in. When disabled, no sockets or background tasks are created.
//! When enabled, outbound deliveries run over TLS 1.3-only connections with `WebPKI` root validation,
//! optional constant-time leaf SPKI pinning before writing any HTTP bytes, zero redirects, zero
//! proxy environment variable lookups, a 64 KiB response cap, and bounded `mpsc::channel(256)`
//! queues with atomic drop counters so slow or unreachable sinks never block inference.

use crate::kms::{
    build_tls13_client_config, parse_https_url, parse_spki_pin, tls13_handshake_pinned,
    validate_url_path, AbortOnDrop, ParsedHttpsUrl, TlsConnectError, MAX_TLS_CLIENT_RESPONSE_BYTES,
};
use crate::ProxyError;
use ballast_core::schema::{InferenceReceiptV1, OipsLocalitySignalV1};
use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::client::conn::http1;
use hyper::{header, Method, Request};
use hyper_util::rt::TokioIo;
use serde::Serialize;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tokio_rustls::rustls::ClientConfig;

/// Default per-request deadline for outbound OIPS and OAGS sink deliveries.
pub const DEFAULT_SINK_TIMEOUT: Duration = Duration::from_secs(3);

/// Bounded queue depth for each asynchronous exporter task.
pub const EXPORT_CHANNEL_CAPACITY: usize = 256;

/// Minimum interval between rate-limited exporter failure warnings.
const WARN_RATE_LIMIT: Duration = Duration::from_secs(30);

/// Configuration for an outbound TLS 1.3 telemetry or receipt sink.
#[derive(Clone, PartialEq, Eq)]
pub struct SinkConfig {
    /// Target `https://` URL (no query, fragment, or userinfo).
    pub url: String,
    /// PEM-encoded CA certificate(s) trusted to verify the sink TLS certificate.
    pub ca_cert_pem: Vec<u8>,
    /// Optional lowercase 64-hex SHA-256 digest of the sink leaf `SubjectPublicKeyInfo` DER.
    pub pin_spki_sha256: Option<String>,
    /// Require FIPS 140-3 active mode on the TLS 1.3 client configuration.
    pub require_fips: bool,
    /// Per-delivery timeout covering connect, TLS handshake, HTTP write, and response read (default 3s).
    pub timeout: Duration,
}

impl SinkConfig {
    /// Constructs a [`SinkConfig`] with [`DEFAULT_SINK_TIMEOUT`].
    #[must_use]
    pub const fn new(
        url: String,
        ca_cert_pem: Vec<u8>,
        pin_spki_sha256: Option<String>,
        require_fips: bool,
    ) -> Self {
        Self {
            url,
            ca_cert_pem,
            pin_spki_sha256,
            require_fips,
            timeout: DEFAULT_SINK_TIMEOUT,
        }
    }

    /// Validates the URL, CA certificate PEM, optional SPKI pin, timeout, and FIPS posture.
    ///
    /// # Errors
    /// Returns [`ProxyError`] when any field violates fail-closed constraints.
    pub fn validate(&self) -> Result<(), ProxyError> {
        let parsed = parse_https_url(&self.url, "/")?;
        validate_url_path(&parsed.path)?;
        let _ = self
            .pin_spki_sha256
            .as_deref()
            .map(parse_spki_pin)
            .transpose()?;
        if self.timeout.is_zero() {
            return Err(ProxyError::Config("sink timeout must be non-zero"));
        }
        let _ = build_tls13_client_config(&self.ca_cert_pem, self.require_fips)?;
        Ok(())
    }
}

impl fmt::Debug for SinkConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SinkConfig")
            .field("url", &self.url)
            .field("ca_cert_pem", &"[REDACTED]")
            .field("pin_spki_sha256", &self.pin_spki_sha256)
            .field("require_fips", &self.require_fips)
            .field("timeout", &self.timeout)
            .finish()
    }
}

/// Non-blocking handles and drop counters for optional OIPS and OAGS background exporters.
#[derive(Clone, Debug, Default)]
pub struct ExportHandles {
    oips_tx: Option<mpsc::Sender<OipsLocalitySignalV1>>,
    oags_tx: Option<mpsc::Sender<InferenceReceiptV1>>,
    oips_dropped: Arc<AtomicU64>,
    oags_dropped: Arc<AtomicU64>,
}

impl ExportHandles {
    /// Returns the total number of OIPS locality signals dropped due to queue saturation,
    /// closed channel, or failed sink delivery.
    #[must_use]
    pub fn oips_dropped(&self) -> u64 {
        self.oips_dropped.load(Ordering::Relaxed)
    }

    /// Returns the total number of OAGS receipts dropped due to queue saturation,
    /// closed channel, or failed sink delivery.
    #[must_use]
    pub fn oags_dropped(&self) -> u64 {
        self.oags_dropped.load(Ordering::Relaxed)
    }

    /// Enqueues one content-free [`OipsLocalitySignalV1`] without blocking.
    ///
    /// When the OIPS sink is enabled and the bounded channel is full or closed, increments
    /// [`Self::oips_dropped`]. No-op when the OIPS sink is disabled.
    pub fn try_send_oips(&self, signal: OipsLocalitySignalV1) {
        if let Some(tx) = &self.oips_tx {
            if tx.try_send(signal).is_err() {
                self.oips_dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Enqueues one signed [`InferenceReceiptV1`] without blocking.
    ///
    /// When the OAGS sink is enabled and the bounded channel is full or closed, increments
    /// [`Self::oags_dropped`]. No-op when the OAGS sink is disabled.
    pub fn try_send_receipt(&self, receipt: InferenceReceiptV1) {
        if let Some(tx) = &self.oags_tx {
            if tx.try_send(receipt).is_err() {
                self.oags_dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn test_channels(
        cap: usize,
    ) -> (
        Self,
        mpsc::Receiver<OipsLocalitySignalV1>,
        mpsc::Receiver<InferenceReceiptV1>,
    ) {
        let (oips_tx, oips_rx) = mpsc::channel(cap);
        let (oags_tx, oags_rx) = mpsc::channel(cap);
        let handles = Self {
            oips_tx: Some(oips_tx),
            oags_tx: Some(oags_tx),
            oips_dropped: Arc::new(AtomicU64::new(0)),
            oags_dropped: Arc::new(AtomicU64::new(0)),
        };
        (handles, oips_rx, oags_rx)
    }
}

struct PreparedSink {
    parsed_url: ParsedHttpsUrl,
    client_config: Arc<ClientConfig>,
    pin_spki: Option<[u8; 32]>,
    timeout: Duration,
}

impl PreparedSink {
    fn prepare(cfg: &SinkConfig) -> Result<Self, ProxyError> {
        cfg.validate()?;
        let parsed_url = parse_https_url(&cfg.url, "/")?;
        validate_url_path(&parsed_url.path)?;
        let pin_spki = cfg
            .pin_spki_sha256
            .as_deref()
            .map(parse_spki_pin)
            .transpose()?;
        let client_config = build_tls13_client_config(&cfg.ca_cert_pem, cfg.require_fips)?;
        Ok(Self {
            parsed_url,
            client_config,
            pin_spki,
            timeout: cfg.timeout,
        })
    }
}

/// Validates optional OIPS and OAGS sink configurations and spawns bounded background TLS 1.3
/// exporter tasks on the current Tokio runtime.
///
/// # Errors
/// Returns [`ProxyError`] if either sink configuration fails validation (non-HTTPS URL, invalid
/// CA PEM, malformed SPKI pin, zero timeout, or inactive FIPS when required).
#[allow(clippy::needless_pass_by_value)]
pub fn spawn_exporters(
    oips: Option<SinkConfig>,
    oags: Option<SinkConfig>,
) -> Result<ExportHandles, ProxyError> {
    let prepared_oips = oips.as_ref().map(PreparedSink::prepare).transpose()?;
    let prepared_oags = oags.as_ref().map(PreparedSink::prepare).transpose()?;

    let oips_dropped = Arc::new(AtomicU64::new(0));
    let oags_dropped = Arc::new(AtomicU64::new(0));

    let oips_tx = prepared_oips.map(|sink| {
        let (tx, rx) = mpsc::channel(EXPORT_CHANNEL_CAPACITY);
        let dropped = Arc::clone(&oips_dropped);
        tokio::spawn(run_exporter_loop("oips", sink, rx, dropped));
        tx
    });

    let oags_tx = prepared_oags.map(|sink| {
        let (tx, rx) = mpsc::channel(EXPORT_CHANNEL_CAPACITY);
        let dropped = Arc::clone(&oags_dropped);
        tokio::spawn(run_exporter_loop("oags", sink, rx, dropped));
        tx
    });

    Ok(ExportHandles {
        oips_tx,
        oags_tx,
        oips_dropped,
        oags_dropped,
    })
}

async fn run_exporter_loop<T: Serialize>(
    sink_kind: &'static str,
    sink: PreparedSink,
    mut rx: mpsc::Receiver<T>,
    dropped: Arc<AtomicU64>,
) {
    let mut last_warn: Option<Instant> = None;
    while let Some(item) = rx.recv().await {
        let Ok(payload) = serde_json::to_vec(&item) else {
            let total = dropped.fetch_add(1, Ordering::Relaxed).saturating_add(1);
            log_rate_limited(sink_kind, "serialization_failed", total, &mut last_warn);
            continue;
        };

        if let Err(err_kind) = deliver_once(&sink, payload).await {
            let total = dropped.fetch_add(1, Ordering::Relaxed).saturating_add(1);
            log_rate_limited(sink_kind, err_kind, total, &mut last_warn);
        }
    }
}

fn log_rate_limited(
    sink_kind: &'static str,
    reason: &'static str,
    dropped_total: u64,
    last_warn: &mut Option<Instant>,
) {
    let should_log = last_warn.is_none_or(|prev| prev.elapsed() >= WARN_RATE_LIMIT);
    if should_log {
        *last_warn = Some(Instant::now());
        tracing::warn!(
            sink = sink_kind,
            reason,
            dropped_total,
            "outbound export failed"
        );
    }
}

async fn deliver_once(sink: &PreparedSink, payload: Vec<u8>) -> Result<(), &'static str> {
    tokio::time::timeout(sink.timeout, async {
        let tcp = TcpStream::connect((sink.parsed_url.host.as_str(), sink.parsed_url.port))
            .await
            .map_err(|_| TlsConnectError::Connect.label())?;
        deliver_once_on_stream(tcp, sink, payload).await
    })
    .await
    .map_err(|_| "delivery_timeout")?
}

async fn deliver_once_on_stream<S>(
    stream: S,
    sink: &PreparedSink,
    payload: Vec<u8>,
) -> Result<(), &'static str>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let tls_stream = tls13_handshake_pinned(
        stream,
        sink.parsed_url.server_name.clone(),
        Arc::clone(&sink.client_config),
        sink.pin_spki.as_ref(),
    )
    .await
    .map_err(|err| err.label())?;

    let io = TokioIo::new(tls_stream);
    let (mut sender, conn) = http1::handshake::<_, Full<Bytes>>(io)
        .await
        .map_err(|_| "http_handshake_failed")?;
    let _conn_guard = AbortOnDrop(tokio::spawn(async move {
        let _ = conn.await;
    }));

    sender.ready().await.map_err(|_| "http_connection_closed")?;
    let req = Request::builder()
        .method(Method::POST)
        .uri(&sink.parsed_url.path)
        .header(header::HOST, &sink.parsed_url.host_header)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONNECTION, "close")
        .body(Full::new(Bytes::from(payload)))
        .map_err(|_| "http_request_build_failed")?;

    let resp = sender
        .send_request(req)
        .await
        .map_err(|_| "http_send_failed")?;
    if !resp.status().is_success() {
        return Err("http_non_2xx_status");
    }
    let _ = Limited::new(resp.into_body(), MAX_TLS_CLIENT_RESPONSE_BYTES)
        .collect()
        .await
        .map_err(|_| "http_response_too_large")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ballast_core::schema::{
        InferenceReceiptPayloadV1, ReceiptOutcome, WeightVerificationMode, OIPS_SCHEMA_VERSION,
        RECEIPT_SCHEMA_VERSION,
    };
    use ballast_core::{AssuranceTier, BackendKind};
    use ballast_crypto::receipt::{sign_receipt, Ed25519Keypair};
    use ballast_crypto::tls::build_tls_server_config;
    use hyper::body::Incoming;
    use hyper::service::service_fn;
    use hyper::Response;
    use serde_json::Value;
    use std::collections::BTreeSet;
    use std::error::Error;
    use std::net::SocketAddr;
    use std::pin::Pin;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Mutex;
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

    fn hex64(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn sample_oips() -> OipsLocalitySignalV1 {
        OipsLocalitySignalV1 {
            schema_version: OIPS_SCHEMA_VERSION.to_string(),
            assurance_tier: AssuranceTier::ConfidentialCpu,
            backend: BackendKind::Vllm,
            model_id: "test-model".to_string(),
            queue_depth: 2,
            max_concurrency: 16,
            prefix_block_digests: vec![hex64('a')],
            observed_at_unix: 1_765_200_000,
        }
    }

    fn sample_receipt() -> Result<InferenceReceiptV1, Box<dyn Error>> {
        let keypair = Ed25519Keypair::generate()?;
        let payload = InferenceReceiptPayloadV1 {
            schema_version: RECEIPT_SCHEMA_VERSION.to_string(),
            seq: 1,
            prev_receipt_sha256: None,
            receipt_id: "rcp_01".to_string(),
            request_id: "req_01".to_string(),
            grant_id: "grt_01".to_string(),
            tenant_id_hmac: hex64('b'),
            model_id: "test-model".to_string(),
            weight_verification: WeightVerificationMode::RamOnlyUnsealed,
            model_manifest_sha256: hex64('c'),
            assurance_tier: AssuranceTier::ConfidentialCpu,
            fips_mode: true,
            reserved_tokens: 512,
            prompt_tokens: Some(64),
            completion_tokens: Some(32),
            outcome: ReceiptOutcome::Succeeded,
            response_envelope_sha256: None,
            issued_at_unix: 1_765_200_001,
            adapter_manifest_sha256: None,
        };
        let sig = sign_receipt(&keypair, &payload)?;
        Ok(payload.into_signed(sig))
    }

    #[test]
    fn sink_config_validation_and_redacted_debug() {
        let base = SinkConfig::new(
            "https://localhost:8443/v1/oips".to_string(),
            CA_PEM.to_vec(),
            Some(LEAF_SPKI_SHA256.to_string()),
            false,
        );
        assert!(base.validate().is_ok());

        for bad_url in [
            "http://localhost:8443/v1/oips",
            "localhost:8443",
            "https://user@localhost:8443/v1/oips",
            "https://localhost:8443/v1/oips?x=1",
            "https://localhost:8443/v1/oips#frag",
            "https://localhost:0/v1/oips",
            "https://localhost:8443/../escape",
        ] {
            let mut cfg = base.clone();
            cfg.url = bad_url.to_string();
            assert!(cfg.validate().is_err(), "expected URL rejection: {bad_url}");
        }

        let mut empty_ca = base.clone();
        empty_ca.ca_cert_pem = Vec::new();
        assert!(empty_ca.validate().is_err());

        let mut bad_pin = base.clone();
        bad_pin.pin_spki_sha256 = Some("not-hex".to_string());
        assert!(bad_pin.validate().is_err());

        let mut zero_timeout = base.clone();
        zero_timeout.timeout = Duration::ZERO;
        assert!(zero_timeout.validate().is_err());

        #[cfg(not(feature = "fips"))]
        {
            use ballast_crypto::CryptoError;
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
    fn oips_serialized_json_contains_zero_oags_correlation_fields() -> Result<(), Box<dyn Error>> {
        let signal = sample_oips();
        let json_bytes = serde_json::to_vec(&signal)?;
        let value: Value = serde_json::from_slice(&json_bytes)?;
        let obj = value
            .as_object()
            .ok_or("OipsLocalitySignalV1 must serialize as a JSON object")?;
        let keys: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
        for forbidden in ["request_id", "receipt_id", "grant_id", "audience"] {
            assert!(
                !keys.contains(forbidden),
                "OIPS JSON must not contain {forbidden}"
            );
        }
        let expected: BTreeSet<&str> = [
            "schema_version",
            "assurance_tier",
            "backend",
            "model_id",
            "queue_depth",
            "max_concurrency",
            "prefix_block_digests",
            "observed_at_unix",
        ]
        .into_iter()
        .collect();
        assert_eq!(keys, expected);
        Ok(())
    }

    #[test]
    fn disabled_and_full_or_closed_channels_track_drops_without_blocking(
    ) -> Result<(), Box<dyn Error>> {
        // Disabled handles: try_send is a no-op and never increments drop counters.
        let disabled = ExportHandles::default();
        disabled.try_send_oips(sample_oips());
        disabled.try_send_receipt(sample_receipt()?);
        assert_eq!(disabled.oips_dropped(), 0);
        assert_eq!(disabled.oags_dropped(), 0);

        // Full bounded channel: increments drop counter immediately without blocking.
        let (oips_tx, _oips_rx) = mpsc::channel(2);
        let (oags_tx, oags_rx) = mpsc::channel(2);
        drop(oags_rx); // closed channel

        let handles = ExportHandles {
            oips_tx: Some(oips_tx),
            oags_tx: Some(oags_tx),
            oips_dropped: Arc::new(AtomicU64::new(0)),
            oags_dropped: Arc::new(AtomicU64::new(0)),
        };

        handles.try_send_oips(sample_oips());
        handles.try_send_oips(sample_oips());
        assert_eq!(handles.oips_dropped(), 0);
        // 3rd send hits full capacity -> dropped immediately.
        handles.try_send_oips(sample_oips());
        assert_eq!(handles.oips_dropped(), 1);

        // Closed channel -> dropped immediately.
        handles.try_send_receipt(sample_receipt()?);
        assert_eq!(handles.oags_dropped(), 1);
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

    struct MockSinkState {
        bodies: Mutex<Vec<(String, Vec<u8>)>>,
        decrypted_http_bytes: Arc<AtomicUsize>,
    }

    async fn spawn_mock_sink(
    ) -> Result<(SocketAddr, Arc<MockSinkState>, tokio::task::JoinHandle<()>), Box<dyn Error>> {
        let tls_cfg = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let acceptor = TlsAcceptor::from(Arc::clone(tls_cfg.config()));
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;

        let state = Arc::new(MockSinkState {
            bodies: Mutex::new(Vec::new()),
            decrypted_http_bytes: Arc::new(AtomicUsize::new(0)),
        });
        let state_clone = Arc::clone(&state);

        let handle = tokio::spawn(async move {
            while let Ok((tcp, _)) = listener.accept().await {
                let acceptor = acceptor.clone();
                let state_conn = Arc::clone(&state_clone);
                tokio::spawn(async move {
                    let Ok(tls) = acceptor.accept(tcp).await else {
                        return;
                    };
                    let counted = CountingStream {
                        inner: tls,
                        bytes_read: Arc::clone(&state_conn.decrypted_http_bytes),
                    };
                    let io = TokioIo::new(counted);

                    let svc = service_fn(move |req: Request<Incoming>| {
                        let state_req = Arc::clone(&state_conn);
                        async move {
                            if req.method() != Method::POST {
                                return Response::builder()
                                    .status(StatusCode::METHOD_NOT_ALLOWED)
                                    .body(Full::new(Bytes::new()));
                            }
                            let path = req.uri().path().to_owned();
                            let Ok(collected) = req.into_body().collect().await else {
                                return Response::builder()
                                    .status(StatusCode::BAD_REQUEST)
                                    .body(Full::new(Bytes::new()));
                            };
                            if let Ok(mut guard) = state_req.bodies.lock() {
                                guard.push((path, collected.to_bytes().to_vec()));
                            }
                            Ok(Response::new(Full::new(Bytes::new())))
                        }
                    });

                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(io, svc)
                        .await;
                });
            }
        });

        Ok((addr, state, handle))
    }

    use hyper::StatusCode;

    #[tokio::test]
    async fn mock_tls13_sinks_receive_valid_oips_and_oags_payloads() -> Result<(), Box<dyn Error>> {
        let (addr, state, server) = spawn_mock_sink().await?;
        let oips_cfg = SinkConfig::new(
            format!("https://localhost:{}/v1/oips", addr.port()),
            CA_PEM.to_vec(),
            Some(LEAF_SPKI_SHA256.to_string()),
            false,
        );
        let oags_cfg = SinkConfig::new(
            format!("https://localhost:{}/v1/oags", addr.port()),
            CA_PEM.to_vec(),
            None,
            false,
        );

        let handles = spawn_exporters(Some(oips_cfg), Some(oags_cfg))?;
        let signal = sample_oips();
        let receipt = sample_receipt()?;

        handles.try_send_oips(signal.clone());
        handles.try_send_receipt(receipt.clone());

        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            let count = state.bodies.lock().map_or(0, |g| g.len());
            if count >= 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        let captured = state.bodies.lock().map_err(|_| "lock poisoned")?.clone();
        assert_eq!(captured.len(), 2);
        assert_eq!(handles.oips_dropped(), 0);
        assert_eq!(handles.oags_dropped(), 0);

        let mut saw_oips = false;
        let mut saw_oags = false;
        for (path, body) in &captured {
            if path == "/v1/oips" {
                let parsed: OipsLocalitySignalV1 =
                    ballast_core::schema::parse_json_no_duplicate_keys(body)?;
                assert_eq!(parsed, signal);
                let val: Value = serde_json::from_slice(body)?;
                let obj = val.as_object().ok_or("expected JSON object")?;
                assert!(!obj.contains_key("request_id"));
                assert!(!obj.contains_key("receipt_id"));
                assert!(!obj.contains_key("grant_id"));
                assert!(!obj.contains_key("audience"));
                saw_oips = true;
            } else if path == "/v1/oags" {
                let parsed: InferenceReceiptV1 =
                    ballast_core::schema::parse_json_no_duplicate_keys(body)?;
                assert_eq!(parsed, receipt);
                saw_oags = true;
            }
        }
        assert!(saw_oips && saw_oags);

        server.abort();
        Ok(())
    }

    #[tokio::test]
    async fn wrong_spki_pin_receives_zero_bytes_and_increments_drop_counter(
    ) -> Result<(), Box<dyn Error>> {
        let (addr, state, server) = spawn_mock_sink().await?;
        let oips_cfg = SinkConfig::new(
            format!("https://localhost:{}/v1/oips", addr.port()),
            CA_PEM.to_vec(),
            Some(WRONG_SPKI_SHA256.to_string()),
            false,
        );

        let handles = spawn_exporters(Some(oips_cfg), None)?;
        handles.try_send_oips(sample_oips());

        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if handles.oips_dropped() >= 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        assert_eq!(handles.oips_dropped(), 1);
        assert_eq!(state.decrypted_http_bytes.load(Ordering::SeqCst), 0);
        assert_eq!(state.bodies.lock().map_or(0, |g| g.len()), 0);

        server.abort();
        Ok(())
    }

    #[tokio::test]
    async fn unreachable_sink_increments_drop_counter_without_blocking(
    ) -> Result<(), Box<dyn Error>> {
        // Bind and immediately drop a listener so the loopback port refuses connections.
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let dead_port = listener.local_addr()?.port();
        drop(listener);

        let mut oags_cfg = SinkConfig::new(
            format!("https://localhost:{dead_port}/v1/oags"),
            CA_PEM.to_vec(),
            None,
            false,
        );
        oags_cfg.timeout = Duration::from_millis(500);

        let handles = spawn_exporters(None, Some(oags_cfg))?;
        let receipt = sample_receipt()?;

        let started = Instant::now();
        handles.try_send_receipt(receipt);
        // Caller must return immediately without blocking on network I/O.
        assert!(started.elapsed() < Duration::from_millis(50));

        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if handles.oags_dropped() >= 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(handles.oags_dropped(), 1);
        Ok(())
    }

    async fn run_duplex_sink_delivery(
        sink_cfg: SinkConfig,
        payload: Vec<u8>,
        return_status: StatusCode,
    ) -> Result<(Result<(), &'static str>, Arc<MockSinkState>), Box<dyn Error>> {
        let tls_cfg = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let acceptor = TlsAcceptor::from(Arc::clone(tls_cfg.config()));
        let (client_stream, server_stream) = tokio::io::duplex(64 * 1024);

        let state = Arc::new(MockSinkState {
            bodies: Mutex::new(Vec::new()),
            decrypted_http_bytes: Arc::new(AtomicUsize::new(0)),
        });
        let state_srv = Arc::clone(&state);
        let server_task = tokio::spawn(async move {
            let Ok(tls) = acceptor.accept(server_stream).await else {
                return;
            };
            let counted = CountingStream {
                inner: tls,
                bytes_read: Arc::clone(&state_srv.decrypted_http_bytes),
            };
            let io = TokioIo::new(counted);
            let svc = service_fn(move |req: Request<Incoming>| {
                let state_req = Arc::clone(&state_srv);
                async move {
                    let path = req.uri().path().to_owned();
                    let Ok(collected) = req.into_body().collect().await else {
                        return Response::builder()
                            .status(StatusCode::BAD_REQUEST)
                            .body(Full::new(Bytes::new()));
                    };
                    if let Ok(mut guard) = state_req.bodies.lock() {
                        guard.push((path, collected.to_bytes().to_vec()));
                    }
                    Response::builder()
                        .status(return_status)
                        .body(Full::new(Bytes::new()))
                }
            });
            let _ = hyper::server::conn::http1::Builder::new()
                .serve_connection(io, svc)
                .await;
        });

        let prepared = PreparedSink::prepare(&sink_cfg)?;
        let res = deliver_once_on_stream(client_stream, &prepared, payload).await;
        server_task.abort();
        Ok((res, state))
    }

    #[tokio::test]
    async fn duplex_tls13_sinks_verify_payloads_spki_pin_and_reject_redirects(
    ) -> Result<(), Box<dyn Error>> {
        // 1. Valid OIPS delivery with SPKI pin.
        let signal = sample_oips();
        let oips_cfg = SinkConfig::new(
            "https://localhost:8443/v1/oips".to_string(),
            CA_PEM.to_vec(),
            Some(LEAF_SPKI_SHA256.to_string()),
            false,
        );
        let (res, state) =
            run_duplex_sink_delivery(oips_cfg, serde_json::to_vec(&signal)?, StatusCode::OK)
                .await?;
        assert_eq!(res, Ok(()));
        let captured = state.bodies.lock().map_err(|_| "lock poisoned")?.clone();
        assert_eq!(captured.len(), 1);
        let (path, body) = captured.first().ok_or("missing body")?;
        assert_eq!(path, "/v1/oips");
        let parsed_signal: OipsLocalitySignalV1 =
            ballast_core::schema::parse_json_no_duplicate_keys(body)?;
        assert_eq!(parsed_signal, signal);

        // 2. Valid OAGS receipt delivery without SPKI pin (WebPKI only).
        let receipt = sample_receipt()?;
        let oags_cfg = SinkConfig::new(
            "https://localhost:8443/v1/oags".to_string(),
            CA_PEM.to_vec(),
            None,
            false,
        );
        let (res, state) =
            run_duplex_sink_delivery(oags_cfg, serde_json::to_vec(&receipt)?, StatusCode::OK)
                .await?;
        assert_eq!(res, Ok(()));
        let captured = state.bodies.lock().map_err(|_| "lock poisoned")?.clone();
        assert_eq!(captured.len(), 1);
        let (path, body) = captured.first().ok_or("missing body")?;
        assert_eq!(path, "/v1/oags");
        let parsed_receipt: InferenceReceiptV1 =
            ballast_core::schema::parse_json_no_duplicate_keys(body)?;
        assert_eq!(parsed_receipt, receipt);

        // 3. Wrong SPKI pin receives zero HTTP bytes.
        let bad_pin_cfg = SinkConfig::new(
            "https://localhost:8443/v1/oips".to_string(),
            CA_PEM.to_vec(),
            Some(WRONG_SPKI_SHA256.to_string()),
            false,
        );
        let (res, state) =
            run_duplex_sink_delivery(bad_pin_cfg, serde_json::to_vec(&signal)?, StatusCode::OK)
                .await?;
        assert_eq!(res, Err("spki_pin_mismatch"));
        assert_eq!(state.decrypted_http_bytes.load(Ordering::SeqCst), 0);
        assert_eq!(state.bodies.lock().map_or(0, |g| g.len()), 0);

        // 4. Redirect / non-2xx rejected fail-closed.
        let redirect_cfg = SinkConfig::new(
            "https://localhost:8443/v1/oips".to_string(),
            CA_PEM.to_vec(),
            Some(LEAF_SPKI_SHA256.to_string()),
            false,
        );
        let (res, _) = run_duplex_sink_delivery(
            redirect_cfg,
            serde_json::to_vec(&signal)?,
            StatusCode::FOUND,
        )
        .await?;
        assert_eq!(res, Err("http_non_2xx_status"));

        Ok(())
    }
}
