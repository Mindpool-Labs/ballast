// SPDX-License-Identifier: Apache-2.0

//! End-to-end binary integration tests for the `ballast` CLI.

use ballast_attest::{
    AttestationConfig, AttestationService, SovereignLocalProvider, DEFAULT_MAX_CONCURRENCY,
    DEFAULT_REQUEST_TIMEOUT,
};
use ballast_core::schema::{
    parse_json_no_duplicate_keys, AttestationBundleV1, InferenceReceiptPayloadV1, ReceiptOutcome,
    WeightVerificationMode, RECEIPT_SCHEMA_VERSION,
};
use ballast_core::AssuranceTier;
use ballast_crypto::hpke::{RecipientKeypair, VerifiedHpkeKey};
use ballast_crypto::receipt::{sign_receipt, Ed25519Keypair};
use ballast_crypto::tls::build_tls_server_config;
use ballast_crypto::weights::verify_weights_path;
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use http_body_util::Full;
use hyper::body::Bytes;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{header, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::Value;
use std::error::Error;
use std::net::SocketAddr;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;

const CA_PEM: &[u8] = include_bytes!("../../ballast-crypto/tests/fixtures/test-ca-cert.pem");
const LEAF_PEM: &[u8] = include_bytes!("../../ballast-crypto/tests/fixtures/test-leaf-cert.pem");
const LEAF_KEY_PEM: &[u8] = include_bytes!("../../ballast-crypto/tests/fixtures/test-leaf-key.pem");

fn ballast_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ballast")
}

#[test]
fn cli_info_succeeds() -> Result<(), Box<dyn Error>> {
    let out = Command::new(ballast_bin()).arg("info").output()?;
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout)?;
    assert!(stdout.contains("Vllm"));
    assert!(stdout.contains("SovereignLocal"));
    Ok(())
}

#[test]
fn cli_keygen_creates_pkcs8_and_pubkey() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let pkcs8 = tmp.path().join("key.pkcs8");
    let pubkey = tmp.path().join("key.pub");

    let out = Command::new(ballast_bin())
        .args(["keygen", "--out-pkcs8"])
        .arg(&pkcs8)
        .arg("--out-pubkey")
        .arg(&pubkey)
        .output()?;
    assert!(out.status.success());

    let parsed: Value = serde_json::from_slice(&out.stdout)?;
    let vk = parsed
        .get("verifying_key_base64")
        .and_then(Value::as_str)
        .ok_or("missing verifying_key_base64")?;
    let aud = parsed
        .get("audience_sha256")
        .and_then(Value::as_str)
        .ok_or("missing audience_sha256")?;
    assert_eq!(aud.len(), 64);
    assert_eq!(std::fs::read_to_string(&pubkey)?, vk);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&pkcs8)?.permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }
    Ok(())
}

#[test]
fn cli_verify_weights_measured_pinned_and_mismatch() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    std::fs::write(tmp.path().join("layer.safetensors"), b"model-weights")?;

    let measured = Command::new(ballast_bin())
        .args(["verify-weights", "--path"])
        .arg(tmp.path())
        .output()?;
    assert!(measured.status.success());
    let measured_json: Value = serde_json::from_slice(&measured.stdout)?;
    let digest = measured_json
        .get("manifest_sha256")
        .and_then(Value::as_str)
        .ok_or("missing manifest_sha256")?;
    assert_eq!(
        measured_json
            .get("weight_verification")
            .and_then(Value::as_str),
        Some("measured-local-dir")
    );

    let pinned = Command::new(ballast_bin())
        .args(["verify-weights", "--path"])
        .arg(tmp.path())
        .args(["--expected-sha256", digest])
        .output()?;
    assert!(pinned.status.success());
    let pinned_json: Value = serde_json::from_slice(&pinned.stdout)?;
    assert_eq!(
        pinned_json
            .get("weight_verification")
            .and_then(Value::as_str),
        Some("pinned-local-dir")
    );

    let mismatch = Command::new(ballast_bin())
        .args(["verify-weights", "--path"])
        .arg(tmp.path())
        .args(["--expected-sha256", &"0".repeat(64)])
        .output()?;
    assert!(!mismatch.status.success());
    Ok(())
}

#[test]
fn cli_verify_receipt_valid_tampered_and_wrong_pubkey() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let kp = Ed25519Keypair::generate()?;
    let other = Ed25519Keypair::generate()?;

    let payload = InferenceReceiptPayloadV1 {
        schema_version: RECEIPT_SCHEMA_VERSION.to_owned(),
        seq: 1,
        prev_receipt_sha256: None,
        receipt_id: "rcp_cli_1".to_owned(),
        request_id: "req_cli_1".to_owned(),
        grant_id: "grt_cli_1".to_owned(),
        tenant_id_hmac: "a".repeat(64),
        model_id: "meta-llama-3-8b".to_owned(),
        weight_verification: WeightVerificationMode::MeasuredLocalDir,
        model_manifest_sha256: "b".repeat(64),
        assurance_tier: AssuranceTier::SovereignLocal,
        fips_mode: false,
        reserved_tokens: 512,
        prompt_tokens: Some(100),
        completion_tokens: Some(50),
        outcome: ReceiptOutcome::Succeeded,
        response_envelope_sha256: None,
        issued_at_unix: 1_765_200_000,
    };
    let sig = sign_receipt(&kp, &payload)?;
    let receipt = payload.into_signed(sig);

    let receipt_path = tmp.path().join("receipt.json");
    std::fs::write(&receipt_path, serde_json::to_vec_pretty(&receipt)?)?;

    let ok_out = Command::new(ballast_bin())
        .args(["verify-receipt", "--receipt"])
        .arg(&receipt_path)
        .args(["--pubkey", &kp.verifying_key_base64()])
        .output()?;
    assert!(ok_out.status.success());

    let wrong_pub = Command::new(ballast_bin())
        .args(["verify-receipt", "--receipt"])
        .arg(&receipt_path)
        .args(["--pubkey", &other.verifying_key_base64()])
        .output()?;
    assert!(!wrong_pub.status.success());

    let mut tampered = receipt;
    tampered.completion_tokens = Some(51);
    let tampered_path = tmp.path().join("tampered.json");
    std::fs::write(&tampered_path, serde_json::to_vec_pretty(&tampered)?)?;
    let tampered_out = Command::new(ballast_bin())
        .args(["verify-receipt", "--receipt"])
        .arg(&tampered_path)
        .args(["--pubkey", &kp.verifying_key_base64()])
        .output()?;
    assert!(!tampered_out.status.success());

    Ok(())
}

async fn spawn_tls13_attest_server(
    tamper_signature: bool,
    hpke_key: Option<&VerifiedHpkeKey>,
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
    std::fs::write(weights_dir.path().join("w.bin"), b"weights")?;
    let weights = verify_weights_path(weights_dir.path(), None)?;
    let signer = Arc::new(Ed25519Keypair::generate()?);
    let mut cfg = AttestationConfig::from_verified(
        AssuranceTier::SovereignLocal,
        "meta-llama-3-8b".to_owned(),
        &tls,
        &weights,
        DEFAULT_MAX_CONCURRENCY,
        DEFAULT_REQUEST_TIMEOUT,
    )?;
    if let Some(key) = hpke_key {
        cfg = cfg.with_hpke_public_key(key);
    }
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
                                    bundle.signature_base64 = STANDARD.encode([0x55u8; 64]);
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
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    Ok((addr, spki, weights_dir, handle))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cli_attest_enforces_https_spki_and_ed25519_signature() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let ca_path = tmp.path().join("ca.pem");
    std::fs::write(&ca_path, CA_PEM)?;

    let (addr, spki, _wdir, server) = spawn_tls13_attest_server(false, None).await?;
    let https_url = format!("https://localhost:{}/.well-known/attestation", addr.port());
    let insecure_url = format!("http://localhost:{}/.well-known/attestation", addr.port());

    let ca_clone = ca_path.clone();
    let http_out = tokio::task::spawn_blocking(move || {
        Command::new(ballast_bin())
            .args(["attest", "--url", &insecure_url, "--ca-cert"])
            .arg(&ca_clone)
            .output()
    })
    .await??;
    assert!(!http_out.status.success());

    let ca_clone = ca_path.clone();
    let url_clone = https_url.clone();
    let spki_clone = spki.clone();
    let ok_out = tokio::task::spawn_blocking(move || {
        Command::new(ballast_bin())
            .args(["attest", "--url", &url_clone, "--ca-cert"])
            .arg(&ca_clone)
            .args(["--pin-spki", &spki_clone])
            .output()
    })
    .await??;
    assert!(ok_out.status.success());
    let bundle: AttestationBundleV1 = parse_json_no_duplicate_keys(&ok_out.stdout)?;
    assert_eq!(bundle.tls_spki_sha256, spki);

    let ca_clone = ca_path.clone();
    let url_clone = https_url;
    let bad_pin_out = tokio::task::spawn_blocking(move || {
        Command::new(ballast_bin())
            .args(["attest", "--url", &url_clone, "--ca-cert"])
            .arg(&ca_clone)
            .args(["--pin-spki", &"0".repeat(64)])
            .output()
    })
    .await??;
    assert!(!bad_pin_out.status.success());

    server.abort();

    let (tamper_addr, tamper_spki, _wdir2, tamper_server) =
        spawn_tls13_attest_server(true, None).await?;
    let tamper_url = format!(
        "https://localhost:{}/.well-known/attestation",
        tamper_addr.port()
    );
    let tamper_out = tokio::task::spawn_blocking(move || {
        Command::new(ballast_bin())
            .args(["attest", "--url", &tamper_url, "--ca-cert"])
            .arg(&ca_path)
            .args(["--pin-spki", &tamper_spki])
            .output()
    })
    .await??;
    assert!(!tamper_out.status.success());
    tamper_server.abort();

    Ok(())
}

#[cfg(unix)]
#[test]
fn cli_serve_fails_closed_for_confidential_tiers() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixListener;

    let tmp = tempfile::tempdir()?;
    let sock_dir = tmp.path().join("run");
    std::fs::create_dir(&sock_dir)?;
    std::fs::set_permissions(&sock_dir, std::fs::Permissions::from_mode(0o700))?;
    let sock_path = sock_dir.join("backend.sock");
    let _listener = UnixListener::bind(&sock_path)?;
    std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600))?;

    let weights_dir = tmp.path().join("weights");
    std::fs::create_dir(&weights_dir)?;
    std::fs::write(weights_dir.join("model.bin"), b"weights")?;

    let issuer = Ed25519Keypair::generate()?;
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../ballast-crypto/tests/fixtures");

    for tier in ["confidential-cpu", "confidential-gpu"] {
        let out = Command::new(ballast_bin())
            .args(["serve", "--listen", "127.0.0.1:8443", "--tls-cert"])
            .arg(fixtures.join("test-leaf-cert.pem"))
            .arg("--tls-key")
            .arg(fixtures.join("test-leaf-key.pem"))
            .args(["--backend", "vllm", "--upstream-uds"])
            .arg(&sock_path)
            .args(["--model-id", "meta-llama-3-8b", "--weights-path"])
            .arg(&weights_dir)
            .args([
                "--assurance-tier",
                tier,
                "--oags-issuer-id",
                "oags-issuer-1",
                "--oags-issuer-pubkey",
                &issuer.verifying_key_base64(),
            ])
            .output()?;
        assert!(
            !out.status.success(),
            "tier {tier} must fail closed at startup"
        );
    }

    Ok(())
}

#[cfg(unix)]
#[test]
fn cli_seal_weights_matches_verify_weights_refuses_overwrite_and_rejects_0644_dek(
) -> Result<(), Box<dyn Error>> {
    use std::io::Write;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

    let tmp = tempfile::tempdir()?;
    let src_dir = tmp.path().join("weights");
    std::fs::create_dir(&src_dir)?;
    std::fs::write(src_dir.join("layer.safetensors"), b"model-weights-data")?;
    std::fs::create_dir(src_dir.join("nested"))?;
    std::fs::write(src_dir.join("nested/tokenizer.json"), b"{}")?;

    let dek_path = tmp.path().join("weights.dek");
    let mut dek_file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&dek_path)?;
    dek_file.write_all(&[0x5Au8; 32])?;
    dek_file.sync_all()?;

    let archive_path = tmp.path().join("weights.blstw");
    let seal_out = Command::new(ballast_bin())
        .args(["seal-weights", "--source-dir"])
        .arg(&src_dir)
        .arg("--out-archive")
        .arg(&archive_path)
        .arg("--dek-file")
        .arg(&dek_path)
        .output()?;
    assert!(seal_out.status.success());

    let sealed_json: Value = serde_json::from_slice(&seal_out.stdout)?;
    let sealed_digest = sealed_json
        .get("manifest_sha256")
        .and_then(Value::as_str)
        .ok_or("missing manifest_sha256")?;
    let reported_archive = sealed_json
        .get("archive_path")
        .and_then(Value::as_str)
        .ok_or("missing archive_path")?;
    assert_eq!(reported_archive, archive_path.display().to_string());

    let verify_out = Command::new(ballast_bin())
        .args(["verify-weights", "--path"])
        .arg(&src_dir)
        .output()?;
    assert!(verify_out.status.success());
    let verify_json: Value = serde_json::from_slice(&verify_out.stdout)?;
    assert_eq!(
        verify_json.get("manifest_sha256").and_then(Value::as_str),
        Some(sealed_digest)
    );
    assert_eq!(
        std::fs::metadata(&archive_path)?.permissions().mode() & 0o777,
        0o600
    );

    // Refuses overwrite of existing archive.
    let overwrite_out = Command::new(ballast_bin())
        .args(["seal-weights", "--source-dir"])
        .arg(&src_dir)
        .arg("--out-archive")
        .arg(&archive_path)
        .arg("--dek-file")
        .arg(&dek_path)
        .output()?;
    assert!(!overwrite_out.status.success());

    // Rejects 0o644 DEK file.
    let loose_dek = tmp.path().join("loose.dek");
    std::fs::write(&loose_dek, [0x5Au8; 32])?;
    std::fs::set_permissions(&loose_dek, std::fs::Permissions::from_mode(0o644))?;
    let loose_archive = tmp.path().join("should-not-exist.blstw");
    let loose_out = Command::new(ballast_bin())
        .args(["seal-weights", "--source-dir"])
        .arg(&src_dir)
        .arg("--out-archive")
        .arg(&loose_archive)
        .arg("--dek-file")
        .arg(&loose_dek)
        .output()?;
    assert!(!loose_out.status.success());
    assert!(!loose_archive.exists());

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cli_attest_require_hpke_rejects_missing_and_accepts_verified_hpke_key(
) -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let ca_path = tmp.path().join("ca.pem");
    std::fs::write(&ca_path, CA_PEM)?;

    // Server without HPKE key fails --require-hpke.
    let (no_hpke_addr, no_hpke_spki, _wdir1, no_hpke_server) =
        spawn_tls13_attest_server(false, None).await?;
    let no_hpke_url = format!(
        "https://localhost:{}/.well-known/attestation",
        no_hpke_addr.port()
    );
    let ca_clone = ca_path.clone();
    let missing_out = tokio::task::spawn_blocking(move || {
        Command::new(ballast_bin())
            .args(["attest", "--url", &no_hpke_url, "--ca-cert"])
            .arg(&ca_clone)
            .args(["--pin-spki", &no_hpke_spki, "--require-hpke"])
            .output()
    })
    .await??;
    assert!(!missing_out.status.success());
    no_hpke_server.abort();

    // Server with VerifiedHpkeKey succeeds under --require-hpke.
    let hpke_kp = RecipientKeypair::generate()?;
    let (hpke_addr, hpke_spki, _wdir2, hpke_server) =
        spawn_tls13_attest_server(false, Some(hpke_kp.public_key())).await?;
    let hpke_url = format!(
        "https://localhost:{}/.well-known/attestation",
        hpke_addr.port()
    );
    let ok_out = tokio::task::spawn_blocking(move || {
        Command::new(ballast_bin())
            .args(["attest", "--url", &hpke_url, "--ca-cert"])
            .arg(&ca_path)
            .args(["--pin-spki", &hpke_spki, "--require-hpke"])
            .output()
    })
    .await??;
    assert!(ok_out.status.success());
    let bundle: AttestationBundleV1 = parse_json_no_duplicate_keys(&ok_out.stdout)?;
    assert_eq!(
        bundle.hpke_public_key_base64.as_deref(),
        Some(hpke_kp.public_key().public_key_base64().as_str())
    );
    hpke_server.abort();

    Ok(())
}

#[test]
fn cli_serve_and_attest_help_exclude_tsm_report_root_and_include_phase3_flags(
) -> Result<(), Box<dyn Error>> {
    let serve_out = Command::new(ballast_bin())
        .args(["serve", "--help"])
        .output()?;
    assert!(serve_out.status.success());
    let serve_stdout = String::from_utf8(serve_out.stdout)?;
    assert!(!serve_stdout.contains("--tsm-report-root"));
    for flag in [
        "--enable-hpke",
        "--require-hpke",
        "--sealed-weights-archive",
        "--ram-weights-dir",
        "--weight-dek-file",
        "--gpu-attest-socket",
        "--gpu-root-pem",
        "--amd-ark-pem",
        "--cpu-cert-chain-pem",
        "--intel-root-pem",
        "--crl-pem",
        "--policy-file",
        "--accept-unevaluated-revocation",
    ] {
        assert!(serve_stdout.contains(flag), "missing serve flag {flag}");
    }

    let attest_out = Command::new(ballast_bin())
        .args(["attest", "--help"])
        .output()?;
    assert!(attest_out.status.success());
    let attest_stdout = String::from_utf8(attest_out.stdout)?;
    assert!(!attest_stdout.contains("--tsm-report-root"));
    for flag in [
        "--amd-ark-pem",
        "--cpu-cert-chain-pem",
        "--intel-root-pem",
        "--gpu-root-pem",
        "--crl-pem",
        "--policy-file",
        "--require-pki",
        "--accept-unevaluated-revocation",
        "--min-tier",
    ] {
        assert!(attest_stdout.contains(flag), "missing attest flag {flag}");
    }
    Ok(())
}

fn attest_fixtures_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../ballast-attest/tests/fixtures")
}

fn read_attest_fixture(name: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    Ok(std::fs::read(attest_fixtures_dir().join(name))?)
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

fn sign_p384_fixed(pkcs8_der: Vec<u8>, msg: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};
    let key = rustls::crypto::aws_lc_rs::sign::any_ecdsa_type(&PrivateKeyDer::Pkcs8(
        PrivatePkcs8KeyDer::from(pkcs8_der),
    ))?;
    let signer = key
        .choose_scheme(&[rustls::SignatureScheme::ECDSA_NISTP384_SHA384])
        .ok_or("P-384 signing scheme unsupported")?;
    let der = signer.sign(msg)?;
    der_ecdsa_to_fixed(&der, 48)
}

fn build_cli_test_snp_quote(report_data: &[u8; 64]) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut measurement = [0u8; 48];
    for (i, slot) in measurement.iter_mut().enumerate() {
        *slot = u8::try_from(i.saturating_mul(0x11).saturating_add(7) % 256)?;
    }
    let mut chip_id = [0u8; 64];
    for (i, slot) in chip_id.iter_mut().enumerate() {
        *slot = u8::try_from(i.saturating_add(0x40) % 256)?;
    }
    let mut buf = vec![0u8; 1184];
    let put = |buf: &mut [u8], start: usize, data: &[u8]| -> Result<(), Box<dyn Error>> {
        let end = start.checked_add(data.len()).ok_or("overflow")?;
        buf.get_mut(start..end)
            .ok_or("out of bounds")?
            .copy_from_slice(data);
        Ok(())
    };
    put(&mut buf, 0x00, &3u32.to_le_bytes())?;
    put(&mut buf, 0x08, &0x0003_0000u64.to_le_bytes())?;
    put(&mut buf, 0x34, &1u32.to_le_bytes())?;
    put(&mut buf, 0x50, report_data)?;
    put(&mut buf, 0x90, &measurement)?;
    put(&mut buf, 0x180, &[4, 1, 0, 0, 0, 0, 8, 0x49])?;
    put(&mut buf, 0x188, &[0x19, 0x11, 0x01])?;
    put(&mut buf, 0x1A0, &chip_id)?;
    let signed = buf.get(..0x2A0).ok_or("snp signed slice")?.to_vec();
    let sig = sign_p384_fixed(read_attest_fixture("amd-vcek-key.der")?, &signed)?;
    let r_le: Vec<u8> = sig.get(..48).ok_or("r")?.iter().rev().copied().collect();
    let s_le: Vec<u8> = sig.get(48..96).ok_or("s")?.iter().rev().copied().collect();
    put(&mut buf, 0x2A0, &r_le)?;
    put(&mut buf, 0x2E8, &s_le)?;
    Ok(buf)
}

fn build_cli_test_gpu_bundle(
    nonce: &str,
    spki: &str,
    signer: &Ed25519Keypair,
    hpke_key: &VerifiedHpkeKey,
    now: u64,
) -> Result<AttestationBundleV1, Box<dyn Error>> {
    use ballast_attest::spdm::build_m_sign;
    use ballast_attest::verify::derive_gpu_nonce;
    use ballast_core::schema::{
        build_gpu_binding_input, build_report_data_v2_transcript, build_report_data_v3_transcript,
        AttestationBundlePayloadV1, GpuArchitecture, GpuAttestationEvidenceV1,
        ATTESTATION_SCHEMA_VERSION, GPU_ATTESTATION_SCHEMA_VERSION,
    };
    use ballast_crypto::receipt::{sha512_chunks, sign_attestation};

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
    let gpu_nonce = derive_gpu_nonce(&v2_transcript);

    let mut request = vec![0x12u8, 0xE0, 0x01, 0xFF];
    request.extend_from_slice(&gpu_nonce);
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

    let m_sign = build_m_sign(&request, &body);
    let gpu_sig = sign_p384_fixed(read_attest_fixture("nvidia-leaf-key.der")?, &m_sign)?;
    let mut response = body;
    response.extend_from_slice(&gpu_sig);

    let leaf_pem = read_attest_fixture("nvidia-leaf-cert.pem")?;
    let inter_pem = read_attest_fixture("nvidia-intermediate-cert.pem")?;
    let mut reader = leaf_pem.as_slice();
    let leaf_der = rustls_pemfile::certs(&mut reader)
        .next()
        .ok_or("missing nvidia leaf cert")??;
    let chain_pem = format!(
        "{}{}",
        String::from_utf8(leaf_pem)?,
        String::from_utf8(inter_pem)?
    );

    let mut spdm_l1_l2 = Vec::with_capacity(request.len().saturating_add(response.len()));
    spdm_l1_l2.extend_from_slice(&request);
    spdm_l1_l2.extend_from_slice(&response);
    let bind_input = build_gpu_binding_input(&spdm_l1_l2, leaf_der.as_ref())?;
    let bind_out = rustls::crypto::aws_lc_rs::cipher_suite::TLS13_AES_128_GCM_SHA256
        .tls13()
        .ok_or("missing TLS1.3 suite")?
        .common
        .hash_provider
        .hash(&bind_input);
    let bind_sha = <[u8; 32]>::try_from(bind_out.as_ref())?;
    let v3_transcript = build_report_data_v3_transcript(&v2_transcript, &bind_sha)?;
    let report_data_v3 = sha512_chunks(&[&v3_transcript]);
    let snp_quote = build_cli_test_snp_quote(&report_data_v3)?;

    let gpu_evidence = GpuAttestationEvidenceV1 {
        schema_version: GPU_ATTESTATION_SCHEMA_VERSION.to_owned(),
        device_count: 1,
        gpu_architecture: GpuArchitecture::HopperH100,
        spdm_request_base64: STANDARD.encode(request),
        spdm_response_base64: STANDARD.encode(response),
        cert_chain_pem: chain_pem,
    };

    let payload = AttestationBundlePayloadV1 {
        schema_version: ATTESTATION_SCHEMA_VERSION.to_owned(),
        assurance_tier: AssuranceTier::ConfidentialGpu,
        hardware_tee: "sev-snp-h100".to_owned(),
        fips_mode: true,
        weight_verification: WeightVerificationMode::PinnedLocalDir,
        model_id: "meta-llama-3-8b".to_owned(),
        image_digest: None,
        model_manifest_sha256: manifest_sha,
        tls_spki_sha256: spki.to_owned(),
        hpke_public_key_base64: Some(hpke_key.public_key_base64()),
        receipt_verifying_key_base64: signer.verifying_key_base64(),
        nonce: nonce.to_owned(),
        issued_at_unix: now,
        tee_quote_base64: Some(STANDARD.encode(snp_quote)),
        gpu_attestation: Some(gpu_evidence),
        additional_gpu_attestations: None,
    };
    let sig = sign_attestation(signer, &payload)?;
    Ok(payload.into_signed(sig))
}

async fn spawn_confidential_gpu_attest_server(
) -> Result<(SocketAddr, String, tokio::task::JoinHandle<()>), Box<dyn Error>> {
    let tls = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
    let spki = tls.spki_sha256().to_owned();
    let signer = Arc::new(Ed25519Keypair::generate()?);
    let hpke_kp = Arc::new(RecipientKeypair::generate()?);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let acceptor = TlsAcceptor::from(Arc::clone(tls.config()));

    let spki_outer = spki.clone();
    let handle = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let acceptor = acceptor.clone();
            let signer = Arc::clone(&signer);
            let hpke_kp = Arc::clone(&hpke_kp);
            let spki_inner = spki_outer.clone();
            tokio::spawn(async move {
                let Ok(tls_stream) = acceptor.accept(stream).await else {
                    return;
                };
                let io = TokioIo::new(tls_stream);
                let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                    let signer = Arc::clone(&signer);
                    let hpke_kp = Arc::clone(&hpke_kp);
                    let spki_req = spki_inner.clone();
                    async move {
                        let nonce = req
                            .uri()
                            .query()
                            .and_then(|q| q.strip_prefix("nonce="))
                            .unwrap_or("");
                        let now = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .map_or(1_765_200_000, |d| d.as_secs());
                        match build_cli_test_gpu_bundle(
                            nonce,
                            &spki_req,
                            &signer,
                            hpke_kp.public_key(),
                            now,
                        ) {
                            Ok(bundle) => {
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
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    Ok((addr, spki, handle))
}

struct CliPkiFiles {
    _dir: tempfile::TempDir,
    ca_path: std::path::PathBuf,
    amd_ark_path: std::path::PathBuf,
    amd_chain_path: std::path::PathBuf,
    gpu_root_path: std::path::PathBuf,
    crl_path: std::path::PathBuf,
    policy_path: std::path::PathBuf,
}

fn write_cli_pki_files() -> Result<CliPkiFiles, Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let ca_path = dir.path().join("ca.pem");
    std::fs::write(&ca_path, CA_PEM)?;
    let amd_ark_path = dir.path().join("amd-ark.pem");
    std::fs::write(&amd_ark_path, read_attest_fixture("amd-ark-cert.pem")?)?;
    let amd_chain_path = dir.path().join("amd-chain.pem");
    std::fs::write(
        &amd_chain_path,
        [
            read_attest_fixture("amd-vcek-cert.pem")?,
            read_attest_fixture("amd-ask-cert.pem")?,
        ]
        .concat(),
    )?;
    let gpu_root_path = dir.path().join("gpu-root.pem");
    std::fs::write(&gpu_root_path, read_attest_fixture("nvidia-root-cert.pem")?)?;
    let crl_path = dir.path().join("crls.pem");
    std::fs::write(
        &crl_path,
        [
            read_attest_fixture("amd-ark.crl.pem")?,
            read_attest_fixture("amd-ask.crl.pem")?,
            read_attest_fixture("nvidia-root.crl.pem")?,
            read_attest_fixture("nvidia-intermediate.crl.pem")?,
        ]
        .concat(),
    )?;
    let policy_path = dir.path().join("policy.json");
    std::fs::write(&policy_path, read_attest_fixture("tee-policy-golden.json")?)?;
    Ok(CliPkiFiles {
        _dir: dir,
        ca_path,
        amd_ark_path,
        amd_chain_path,
        gpu_root_path,
        crl_path,
        policy_path,
    })
}

async fn run_attest_cmd(args: Vec<String>) -> Result<std::process::Output, Box<dyn Error>> {
    Ok(
        tokio::task::spawn_blocking(move || Command::new(ballast_bin()).args(&args).output())
            .await??,
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cli_attest_enforces_min_tier_and_require_pki_fail_closed() -> Result<(), Box<dyn Error>> {
    let files = write_cli_pki_files()?;
    let (local_addr, local_spki, _wdir, local_server) =
        spawn_tls13_attest_server(false, None).await?;
    let local_url = format!(
        "https://localhost:{}/.well-known/attestation",
        local_addr.port()
    );

    let min_tier_fail = run_attest_cmd(vec![
        "attest".into(),
        "--url".into(),
        local_url.clone(),
        "--ca-cert".into(),
        files.ca_path.display().to_string(),
        "--pin-spki".into(),
        local_spki.clone(),
        "--min-tier".into(),
        "confidential-cpu".into(),
    ])
    .await?;
    assert!(!min_tier_fail.status.success());

    let req_pki_fail = run_attest_cmd(vec![
        "attest".into(),
        "--url".into(),
        local_url,
        "--ca-cert".into(),
        files.ca_path.display().to_string(),
        "--pin-spki".into(),
        local_spki,
        "--require-pki".into(),
        "--policy-file".into(),
        files.policy_path.display().to_string(),
        "--crl-pem".into(),
        files.crl_path.display().to_string(),
    ])
    .await?;
    assert!(!req_pki_fail.status.success());
    local_server.abort();
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cli_attest_verifies_confidential_gpu_and_handles_crl_override(
) -> Result<(), Box<dyn Error>> {
    let files = write_cli_pki_files()?;
    let (gpu_addr, gpu_spki, gpu_server) = spawn_confidential_gpu_attest_server().await?;
    let gpu_url = format!(
        "https://localhost:{}/.well-known/attestation",
        gpu_addr.port()
    );

    let base_args = || {
        vec![
            "attest".into(),
            "--url".into(),
            gpu_url.clone(),
            "--ca-cert".into(),
            files.ca_path.display().to_string(),
            "--pin-spki".into(),
            gpu_spki.clone(),
            "--min-tier".into(),
            "confidential-gpu".into(),
            "--require-hpke".into(),
            "--amd-ark-pem".into(),
            files.amd_ark_path.display().to_string(),
            "--cpu-cert-chain-pem".into(),
            files.amd_chain_path.display().to_string(),
            "--gpu-root-pem".into(),
            files.gpu_root_path.display().to_string(),
            "--policy-file".into(),
            files.policy_path.display().to_string(),
        ]
    };

    let mut with_crl = base_args();
    with_crl.extend(["--crl-pem".into(), files.crl_path.display().to_string()]);
    let ok_out = run_attest_cmd(with_crl).await?;
    assert!(
        ok_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let bundle: AttestationBundleV1 = parse_json_no_duplicate_keys(&ok_out.stdout)?;
    assert_eq!(bundle.assurance_tier, AssuranceTier::ConfidentialGpu);
    assert_eq!(bundle.hardware_tee, "sev-snp-h100");
    assert!(!String::from_utf8_lossy(&ok_out.stderr).contains("revocation: unevaluated"));

    let missing_crl_out = run_attest_cmd(base_args()).await?;
    assert!(!missing_crl_out.status.success());

    let mut uneval_args = base_args();
    uneval_args.push("--accept-unevaluated-revocation".into());
    let uneval_out = run_attest_cmd(uneval_args).await?;
    assert!(
        uneval_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&uneval_out.stderr)
    );
    let _uneval_bundle: AttestationBundleV1 = parse_json_no_duplicate_keys(&uneval_out.stdout)?;
    assert!(String::from_utf8_lossy(&uneval_out.stderr).contains("revocation: unevaluated"));

    let no_pki_out = run_attest_cmd(vec![
        "attest".into(),
        "--url".into(),
        gpu_url,
        "--ca-cert".into(),
        files.ca_path.display().to_string(),
        "--pin-spki".into(),
        gpu_spki,
    ])
    .await?;
    assert!(!no_pki_out.status.success());

    gpu_server.abort();
    Ok(())
}

#[cfg(unix)]
#[test]
fn cli_serve_confidential_gpu_with_full_pki_flags_fails_closed_on_non_tee_host(
) -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixListener;

    let tmp = tempfile::tempdir()?;
    let sock_dir = tmp.path().join("run");
    std::fs::create_dir(&sock_dir)?;
    std::fs::set_permissions(&sock_dir, std::fs::Permissions::from_mode(0o700))?;
    let backend_sock = sock_dir.join("backend.sock");
    let _backend_listener = UnixListener::bind(&backend_sock)?;
    std::fs::set_permissions(&backend_sock, std::fs::Permissions::from_mode(0o600))?;
    let gpu_sock = sock_dir.join("gpu-attest.sock");
    let _gpu_listener = UnixListener::bind(&gpu_sock)?;
    std::fs::set_permissions(&gpu_sock, std::fs::Permissions::from_mode(0o600))?;

    let weights_dir = tmp.path().join("weights");
    std::fs::create_dir(&weights_dir)?;
    std::fs::write(weights_dir.join("model.bin"), b"weights")?;
    let pinned_sha = verify_weights_path(&weights_dir, None)?;

    let amd_ark_path = tmp.path().join("amd-ark.pem");
    std::fs::write(&amd_ark_path, read_attest_fixture("amd-ark-cert.pem")?)?;
    let amd_chain_path = tmp.path().join("amd-chain.pem");
    std::fs::write(
        &amd_chain_path,
        [
            read_attest_fixture("amd-vcek-cert.pem")?,
            read_attest_fixture("amd-ask-cert.pem")?,
        ]
        .concat(),
    )?;
    let gpu_root_path = tmp.path().join("gpu-root.pem");
    std::fs::write(&gpu_root_path, read_attest_fixture("nvidia-root-cert.pem")?)?;
    let crl_path = tmp.path().join("crls.pem");
    std::fs::write(
        &crl_path,
        [
            read_attest_fixture("amd-ark.crl.pem")?,
            read_attest_fixture("amd-ask.crl.pem")?,
            read_attest_fixture("nvidia-root.crl.pem")?,
            read_attest_fixture("nvidia-intermediate.crl.pem")?,
        ]
        .concat(),
    )?;
    let policy_path = tmp.path().join("policy.json");
    std::fs::write(&policy_path, read_attest_fixture("tee-policy-golden.json")?)?;

    let issuer = Ed25519Keypair::generate()?;
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../ballast-crypto/tests/fixtures");

    let out = Command::new(ballast_bin())
        .args(["serve", "--listen", "127.0.0.1:8443", "--tls-cert"])
        .arg(fixtures.join("test-leaf-cert.pem"))
        .arg("--tls-key")
        .arg(fixtures.join("test-leaf-key.pem"))
        .args(["--backend", "vllm", "--upstream-uds"])
        .arg(&backend_sock)
        .args(["--model-id", "meta-llama-3-8b", "--weights-path"])
        .arg(&weights_dir)
        .args([
            "--expected-weight-sha256",
            pinned_sha.manifest_sha256(),
            "--assurance-tier",
            "confidential-gpu",
            "--oags-issuer-id",
            "oags-issuer-1",
            "--oags-issuer-pubkey",
            &issuer.verifying_key_base64(),
            "--gpu-attest-socket",
        ])
        .arg(&sock_dir)
        .arg("--gpu-root-pem")
        .arg(&gpu_root_path)
        .arg("--amd-ark-pem")
        .arg(&amd_ark_path)
        .arg("--cpu-cert-chain-pem")
        .arg(&amd_chain_path)
        .arg("--crl-pem")
        .arg(&crl_path)
        .arg("--policy-file")
        .arg(&policy_path)
        .output()?;

    assert!(
        !out.status.success(),
        "confidential-gpu must fail closed on non-TEE host"
    );
    Ok(())
}

#[test]
fn serve_rejects_gpu_pki_flags_on_confidential_cpu_tier() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let weights_dir = dir.path().join("weights");
    std::fs::create_dir(&weights_dir)?;
    std::fs::write(weights_dir.join("model.safetensors"), b"weights")?;
    let pinned_sha = ballast_crypto::weights::verify_weights_path(&weights_dir, None)?;
    let issuer = Ed25519Keypair::generate()?;
    let cert_path = dir.path().join("leaf.pem");
    let key_path = dir.path().join("leaf.key");
    std::fs::write(&cert_path, LEAF_PEM)?;
    std::fs::write(&key_path, LEAF_KEY_PEM)?;
    let backend_sock = dir.path().join("backend.sock");

    for (extra_args, expected_flag) in [
        (
            vec!["--policy-file", "/nonexistent/policy.json"],
            "--policy-file",
        ),
        (
            vec!["--accept-unevaluated-revocation"],
            "--accept-unevaluated-revocation",
        ),
    ] {
        let mut cmd = Command::new(ballast_bin());
        cmd.args(["serve", "--listen", "127.0.0.1:0", "--tls-cert"])
            .arg(&cert_path)
            .arg("--tls-key")
            .arg(&key_path)
            .args(["--backend", "vllm", "--upstream-uds"])
            .arg(&backend_sock)
            .args(["--model-id", "meta-llama-3-8b", "--weights-path"])
            .arg(&weights_dir)
            .args([
                "--expected-weight-sha256",
                pinned_sha.manifest_sha256(),
                "--assurance-tier",
                "confidential-cpu",
                "--oags-issuer-id",
                "oags-issuer-1",
                "--oags-issuer-pubkey",
                &issuer.verifying_key_base64(),
            ])
            .args(extra_args);
        let out = cmd.output()?;
        assert!(
            !out.status.success(),
            "confidential-cpu must reject {expected_flag}"
        );
        let stderr = String::from_utf8(out.stderr)?;
        assert!(
            stderr.contains(expected_flag),
            "expected stderr to name {expected_flag}, got: {stderr}"
        );
    }
    Ok(())
}
