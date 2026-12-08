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
fn cli_serve_help_excludes_tsm_report_root_and_includes_phase2_flags() -> Result<(), Box<dyn Error>>
{
    let out = Command::new(ballast_bin())
        .args(["serve", "--help"])
        .output()?;
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout)?;
    assert!(!stdout.contains("--tsm-report-root"));
    for flag in [
        "--enable-hpke",
        "--require-hpke",
        "--sealed-weights-archive",
        "--ram-weights-dir",
        "--weight-dek-file",
    ] {
        assert!(stdout.contains(flag), "missing expected flag {flag}");
    }
    Ok(())
}
