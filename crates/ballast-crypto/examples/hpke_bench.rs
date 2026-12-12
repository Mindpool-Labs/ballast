// SPDX-License-Identifier: Apache-2.0
//! Single-threaded CPU measurements with synthetic data and checked round trips.
use ballast_core::{
    schema::{
        InferenceReceiptPayloadV1, ReceiptOutcome, WeightVerificationMode, RECEIPT_SCHEMA_VERSION,
    },
    AssuranceTier,
};
use ballast_crypto::{hpke, hpke_pq as pq, receipt};
use std::{error::Error, hint::black_box, time::Instant};
use zeroize::Zeroizing;

type Result = std::result::Result<(), Box<dyn Error>>;
const AAD: &[u8] = b"/v1/chat/completions";
const TOKEN: &[u8] = b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n";
const DONE: &[u8] = b"data: [DONE]\n\n";

fn measure(name: &str, count: u32, mut operation: impl FnMut() -> Result) -> Result {
    for _ in 0..20 {
        operation()?;
    }
    let start = Instant::now();
    for _ in 0..count {
        operation()?;
    }
    let elapsed = start.elapsed().as_secs_f64();
    let rate = f64::from(count) / elapsed;
    println!("| {name} | {:.3} | {rate:.1} |", 1e6 / rate);
    Ok(())
}

fn copy_checked(data: &[u8]) {
    let copy = Zeroizing::new(black_box(data).to_vec());
    assert_eq!(black_box(copy.as_slice()), data);
}

fn stream(tokens: usize, mut transfer: impl FnMut(&[u8], bool) -> Result) -> Result {
    for _ in 0..tokens {
        transfer(TOKEN, false)?;
    }
    transfer(DONE, true)
}

fn main() -> Result {
    let (secret, public) = hpke::generate_recipient_key()?;
    let key = pq::PqRecipientKeypair::generate()?;
    let peer = pq::PqRecipientPublicKey::from_verified(key.public_key())?;
    println!("| Operation | µs/op | ops/s |\n|---|---:|---:|");
    for size in [1_usize, 8, 32] {
        let data = vec![42; size.checked_mul(1024).ok_or("size overflow")?];
        measure(&format!("Copy {size} KiB"), 100_000, || {
            copy_checked(&data);
            Ok(())
        })?;
        measure(&format!("X25519 {size} KiB"), 1000, || {
            let (enc, ct) = hpke::seal_once(&public, hpke::HPKE_INFO_V1, AAD, &data)?;
            let opened = hpke::open_once(&secret, &enc, hpke::HPKE_INFO_V1, AAD, &ct)?;
            assert_eq!(*opened, data);
            Ok(())
        })?;
        for mode in ["request", "response", "stream"] {
            measure(&format!("X-Wing {size} KiB {mode}"), 1000, || {
                let (enc, sender) = pq::setup_pq_sender(&peer)?;
                let (ct, client) = sender.seal(AAD, &data)?;
                let (opened, server) = pq::setup_pq_recipient(&enc, &key)?.open(AAD, &ct)?;
                assert_eq!(*opened, data);
                if mode == "response" {
                    let reply = server.seal_response(AAD, &data)?;
                    assert_eq!(*client.open_response(AAD, &reply)?, data);
                } else if mode == "stream" {
                    let mut tx = server.into_stream_sealer();
                    let mut rx = client.into_stream_opener();
                    stream(64, |frame, fin| {
                        let (_, ct) = tx.seal_chunk(AAD, frame, fin)?;
                        assert_eq!(*rx.open_chunk(AAD, &ct, fin)?, frame);
                        Ok(())
                    })?;
                }
                Ok(())
            })?;
        }
    }
    for tokens in [64, 256] {
        measure(&format!("Copy {tokens} tokens"), 10_000, || {
            stream(tokens, |frame, _| {
                copy_checked(frame);
                Ok(())
            })
        })?;
        measure(&format!("X25519 {tokens} tokens"), 1000, || {
            let (enc, mut tx) = hpke::setup_base_stream_sender(&public)?;
            let mut rx = hpke::setup_base_stream_recipient(&enc, &secret)?;
            stream(tokens, |frame, fin| {
                let (_, ct) = tx.seal_chunk(AAD, frame, fin)?;
                assert_eq!(*rx.open_chunk(AAD, &ct, fin)?, frame);
                Ok(())
            })
        })?;
    }
    let signer = receipt::Ed25519Keypair::generate()?;
    let vk = signer.verifying_key_bytes();
    let payload = receipt_payload();
    measure("Ed25519 receipt", 1000, || {
        let signature = receipt::sign_receipt(&signer, &payload)?;
        receipt::verify_receipt(&vk, &payload.clone().into_signed(signature))?;
        Ok(())
    })
}
fn receipt_payload() -> InferenceReceiptPayloadV1 {
    InferenceReceiptPayloadV1 {
        schema_version: RECEIPT_SCHEMA_VERSION.to_owned(),
        seq: 1,
        prev_receipt_sha256: None,
        receipt_id: "rcp_01J0000000000000000000000".to_owned(),
        request_id: "req_01J0000000000000000000000".to_owned(),
        grant_id: "grt_01J0000000000000000000000".to_owned(),
        tenant_id_hmac: "a".repeat(64),
        model_id: "meta-llama-3-8b".to_owned(),
        weight_verification: WeightVerificationMode::PinnedLocalDir,
        model_manifest_sha256: "b".repeat(64),
        assurance_tier: AssuranceTier::SovereignLocal,
        fips_mode: false,
        reserved_tokens: 1536,
        prompt_tokens: Some(128),
        completion_tokens: Some(64),
        outcome: ReceiptOutcome::Succeeded,
        response_envelope_sha256: None,
        issued_at_unix: 1_765_200_012,
        adapter_manifest_sha256: None,
    }
}
