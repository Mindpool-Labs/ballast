// SPDX-License-Identifier: Apache-2.0

//! Deterministic adversarial parser tests for `ballast-gpu-collector`.

use std::error::Error;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use ballast_core::schema::{GpuAttestBatchResponseV1, MAX_GPU_DEVICES};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::oneshot;

use crate::nvidia_cc::parse_nvidia_evidence_json;
use crate::server::serve_uds_with_shutdown;
use crate::transport::{
    encode_request, validate_env_names, BatchFuture, GpuSpdmTransport, MAX_GPU_REQUEST_BYTES,
    MAX_GPU_RESPONSE_BYTES,
};
use crate::CollectorError;

fn valid_pem() -> &'static str {
    "-----BEGIN CERTIFICATE-----\\nAAAA\\n-----END CERTIFICATE-----\\n"
}

fn valid_item(arch: &str, cc_field: &str) -> String {
    let req = "A".repeat(8);
    let resp = "A".repeat(192);
    let pem = valid_pem();
    format!(
        r#"{{"architecture":"{arch}"{cc_field},"spdm_request_base64":"{req}","spdm_response_base64":"{resp}","cert_chain_pem":"{pem}"}}"#
    )
}

#[derive(Debug, Default)]
struct StubTransport {
    calls: AtomicUsize,
}

impl GpuSpdmTransport for StubTransport {
    fn collect_batch<'a>(
        &'a self,
        _gpu_nonce: &'a [u8; 32],
        _deadline: std::time::Instant,
    ) -> BatchFuture<'a> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Err(CollectorError::HelperOutput("stub_unused")) })
    }
}

#[test]
fn nvidia_evidence_parser_rejects_malformed_utf8_truncation_and_duplicates() {
    let nonce_hex = hex::encode([0x11u8; 32]);

    // Invalid UTF-8 and truncated JSON.
    assert_eq!(
        parse_nvidia_evidence_json(b"\xff\xfe\xfd", &nonce_hex).err(),
        Some(CollectorError::HelperOutput("json"))
    );
    assert_eq!(
        parse_nvidia_evidence_json(b"{\"nonce_hex\":", &nonce_hex).err(),
        Some(CollectorError::HelperOutput("json"))
    );
    assert_eq!(
        parse_nvidia_evidence_json(b"", &nonce_hex).err(),
        Some(CollectorError::HelperOutput("json"))
    );

    // Duplicate keys at root and nested inside gpus[0].
    let root_dup = format!(
        r#"{{"nonce_hex":"{nonce_hex}","nonce_hex":"{nonce_hex}","gpus":[{}]}}"#,
        valid_item("GH100", r#","cc_mode":true"#)
    );
    assert_eq!(
        parse_nvidia_evidence_json(root_dup.as_bytes(), &nonce_hex).err(),
        Some(CollectorError::HelperOutput("duplicate_key"))
    );

    let nested_dup = format!(
        r#"{{"nonce_hex":"{nonce_hex}","gpus":[{}]}}"#,
        valid_item("GH100", r#","cc_mode":true,"cc_mode":true"#)
    );
    assert_eq!(
        parse_nvidia_evidence_json(nested_dup.as_bytes(), &nonce_hex).err(),
        Some(CollectorError::HelperOutput("duplicate_key"))
    );
}

#[test]
fn nvidia_evidence_parser_rejects_cc_mode_nonce_bounds_and_oversized_arrays() {
    let nonce_hex = hex::encode([0xabu8; 32]);

    // Missing or false cc_mode.
    let missing_cc = format!(
        r#"{{"nonce_hex":"{nonce_hex}","gpus":[{}]}}"#,
        valid_item("GH100", "")
    );
    assert_eq!(
        parse_nvidia_evidence_json(missing_cc.as_bytes(), &nonce_hex).err(),
        Some(CollectorError::HelperOutput("json"))
    );

    let false_cc = format!(
        r#"{{"nonce_hex":"{nonce_hex}","gpus":[{}]}}"#,
        valid_item("GB200", r#","cc_mode":false"#)
    );
    assert_eq!(
        parse_nvidia_evidence_json(false_cc.as_bytes(), &nonce_hex).err(),
        Some(CollectorError::HelperOutput("cc_mode_disabled"))
    );

    // Uppercase, short, long, or wrong expected nonce.
    let upper_nonce = nonce_hex.to_ascii_uppercase();
    let valid_json = format!(
        r#"{{"nonce_hex":"{nonce_hex}","gpus":[{}]}}"#,
        valid_item("GH100", r#","cc_mode":true"#)
    );
    assert_eq!(
        parse_nvidia_evidence_json(valid_json.as_bytes(), &upper_nonce).err(),
        Some(CollectorError::HelperOutput("nonce_mismatch"))
    );
    assert_eq!(
        parse_nvidia_evidence_json(valid_json.as_bytes(), &"ab".repeat(31)).err(),
        Some(CollectorError::HelperOutput("nonce_mismatch"))
    );

    let upper_payload = format!(
        r#"{{"nonce_hex":"{upper_nonce}","gpus":[{}]}}"#,
        valid_item("GH100", r#","cc_mode":true"#)
    );
    assert_eq!(
        parse_nvidia_evidence_json(upper_payload.as_bytes(), &nonce_hex).err(),
        Some(CollectorError::HelperOutput("nonce_mismatch"))
    );

    // Oversized payload > MAX_GPU_RESPONSE_BYTES.
    let oversized = vec![b' '; MAX_GPU_RESPONSE_BYTES.saturating_add(1)];
    assert_eq!(
        parse_nvidia_evidence_json(&oversized, &nonce_hex).err(),
        Some(CollectorError::HelperOutput("response_too_large"))
    );

    // Oversized gpus array (> MAX_GPU_DEVICES = 16).
    let item = valid_item("GH100", r#","cc_mode":true"#);
    let over: Vec<&str> = vec![item.as_str(); usize::from(MAX_GPU_DEVICES).saturating_add(1)];
    let over_json = format!(
        r#"{{"nonce_hex":"{nonce_hex}","gpus":[{}]}}"#,
        over.join(",")
    );
    assert_eq!(
        parse_nvidia_evidence_json(over_json.as_bytes(), &nonce_hex).err(),
        Some(CollectorError::HelperOutput("device_count"))
    );

    // Bad base64 and missing PEM header inside item.
    let bad_b64 = format!(
        r#"{{"nonce_hex":"{nonce_hex}","gpus":[{{"architecture":"GH100","cc_mode":true,"spdm_request_base64":"!!!","spdm_response_base64":"{}","cert_chain_pem":"{}"}}]}}"#,
        "A".repeat(192),
        valid_pem()
    );
    assert_eq!(
        parse_nvidia_evidence_json(bad_b64.as_bytes(), &nonce_hex).err(),
        Some(CollectorError::HelperOutput("invalid_field"))
    );

    let bad_pem = format!(
        r#"{{"nonce_hex":"{nonce_hex}","gpus":[{{"architecture":"GH100","cc_mode":true,"spdm_request_base64":"{}","spdm_response_base64":"{}","cert_chain_pem":"not-a-pem"}}]}}"#,
        "A".repeat(8),
        "A".repeat(192),
    );
    assert_eq!(
        parse_nvidia_evidence_json(bad_pem.as_bytes(), &nonce_hex).err(),
        Some(CollectorError::HelperOutput("invalid_field"))
    );
}

#[test]
fn transport_env_and_request_encoding_enforce_bounds() -> Result<(), Box<dyn Error>> {
    let encoded = encode_request(&[0x42u8; 32])?;
    assert!(encoded.ends_with(b"\n"));
    assert!(encoded.len() < MAX_GPU_REQUEST_BYTES);

    for bad_env in [
        "",
        "0ABC",
        "LD_PRELOAD",
        "ld_library_path",
        "DYLD_INSERT_LIBRARIES",
        "PYTHONHOME",
        "BALLAST_SECRET",
        "OAGS_KEY",
        "PATH",
        "IFS",
        "BAD-NAME",
    ] {
        assert!(validate_env_names(&[bad_env.to_string()]).is_err());
    }
    assert!(validate_env_names(&["CUDA_VISIBLE_DEVICES".to_string()]).is_ok());
    Ok(())
}

async fn send_raw_uds_frame(sock: &Path, payload: &[u8]) -> Result<String, Box<dyn Error>> {
    let mut stream = UnixStream::connect(sock).await?;
    match stream.write_all(payload).await {
        Ok(()) => {}
        Err(err)
            if matches!(
                err.kind(),
                std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset
            ) =>
        {
            return Ok(String::new());
        }
        Err(err) => return Err(Box::new(err)),
    }
    let _ = stream.shutdown().await;
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    match reader.read_line(&mut line).await {
        Ok(_) => Ok(line),
        Err(err)
            if matches!(
                err.kind(),
                std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset
            ) =>
        {
            Ok(line)
        }
        Err(err) => Err(Box::new(err)),
    }
}

#[tokio::test]
async fn uds_server_rejects_adversarial_request_frames_fail_closed() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700))?;
    let sock_dir = fs::canonicalize(dir.path())?;
    let sock_path = sock_dir.join("gpu-attest.sock");

    let (tx, rx) = oneshot::channel();
    let stub = Arc::new(StubTransport::default());
    let transport: Arc<dyn GpuSpdmTransport> = Arc::clone(&stub) as Arc<dyn GpuSpdmTransport>;
    let dir_clone = sock_dir.clone();
    let handle = tokio::spawn(async move {
        let _ = serve_uds_with_shutdown(&dir_clone, transport, async {
            let _ = rx.await;
        })
        .await;
    });

    // Wait briefly for socket creation.
    for _ in 0..50 {
        if sock_path.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let adversarial_frames: &[&[u8]] = &[
        b"{\"schema_version\":\"ballast.gpu-attest-req.v1\"}", // missing newline (incomplete)
        b"{\"schema_version\":\"ballast.gpu-attest-req.v1\",\"gpu_nonce_hex\":\"aa\"}\nextra", // trailing bytes
        b"\xff\xfe\n",                                        // invalid UTF-8
        b"{\"schema_version\":\"ballast.gpu-attest-req.v1\",\"gpu_nonce_hex\":\"aa\",\"gpu_nonce_hex\":\"aa\"}\n", // duplicate key
        b"{\"schema_version\":\"ballast.gpu-attest-req.v2\",\"gpu_nonce_hex\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}\n", // wrong schema_version
    ];

    for frame in adversarial_frames {
        let reply = send_raw_uds_frame(&sock_path, frame).await?;
        assert_eq!(
            reply.len(),
            0,
            "expected silent fail-closed EOF, got {reply}"
        );
        assert!(
            serde_json::from_str::<GpuAttestBatchResponseV1>(&reply).is_err(),
            "error reply must not parse as batch"
        );
    }

    // Oversized frame > MAX_GPU_REQUEST_BYTES.
    let oversized = vec![b'a'; MAX_GPU_REQUEST_BYTES.saturating_add(16)];
    let reply = send_raw_uds_frame(&sock_path, &oversized).await?;
    assert_eq!(
        reply.len(),
        0,
        "expected silent fail-closed EOF on oversized frame"
    );
    assert_eq!(stub.calls.load(Ordering::SeqCst), 0);

    let _ = tx.send(());
    let _ = handle.await;
    Ok(())
}
