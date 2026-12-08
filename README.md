# Ballast

**Hardware-agnostic Rust confidential inference plane for `vLLM`, `SGLang`, `MLX`, and `llama.cpp`.**

Ballast is a thin, pure-Rust network perimeter and attestation plane that wraps standard local inference backends over `0o600` Unix domain sockets or loopback-only channels — exposing zero Python to the network while enforcing cryptographic confidentiality, hardware attestation, content-free OIPS placement signals, and offline-verifiable OAGS governance receipts.

> **Status:** Early development (`v0.1.0-dev`). Interfaces and schemas are stabilizing before public release.

## Why Ballast

In sailing, **ballast** is the weighted foundation below the waterline that stabilizes a vessel under load. Across the Mindpool Labs Apache-2.0 stack:

- **OIPS + Bowline** — content-free AI placement and cache-aware routing policy.
- **Tack** — sub-100 ms calibrated System 1 local judgment.
- **Keel** — verified System 2 vertical SLM execution.
- **OAGS + Task Runtime + Enclave + Control Plane** — local agent execution authority, isolated Firecracker microVMs, and self-hosted attested key release.
- **Ballast** — the hardened Rust confidential inference plane stabilizing owned GPU, Apple Silicon, AMD ROCm, NVIDIA, and air-gapped local model serving beneath both pillars.

Ballast does **not** rewrite GPU kernels. It wraps best-in-class upstream compute engines (`vLLM`, `SGLang`, `MLX`, `llama.cpp`) behind one audited Rust boundary.

## Core Design Goals

1. **Honest 3-Tier Assurance Model:**
   - `sovereign-local` — FIPS 140-3 TLS 1.3, `0o600` UDS/loopback worker isolation, zero prompt/error logging, HMAC-SHA-256 `cache_salt` isolation, streaming weight SHA-256 verification, and signed software manifests (`hardware_tee: "none"`).
   - `confidential-cpu` — Adds Linux `configfs-tsm` AMD SEV-SNP / Intel TDX CPU TEE quotes, RFC 9180 HPKE end-to-end payload encryption, and RAM-only attested weight unsealing.
   - `confidential-gpu` — Adds dual CPU + GPU hardware attestation (`sev-snp-h100`, `tdx-h100`, `sev-snp-b200`, `tdx-b200`, 1–16 GPUs) with DMTF SPDM 1.2 + offline vendor PKI/CRL/Intel PCS `TCBInfo`/`QEIdentity` + `TeePolicy` verification, zero disk KV offload, and full HPKE payloads.
2. **End-to-End HPKE Inside Content-Free OIPS Envelopes:** Clients encrypt prompts and responses directly to the attested enclave X25519 key while outer OIPS metadata remains content-free for deterministic placement (with optional non-blocking TLS 1.3 OIPS & OAGS receipt sinks).
3. **Native OAGS Receipts & Budgets:** Enforces scoped inference grants fail-closed and emits signed Ed25519 content-free `InferenceReceiptV1` records for offline OAGS audit bundles.
4. **Zero-Internet Air-Gap Ready:** Deterministic offline startup with streaming SHA-256 weight verification, RAM-only sealed weights (local DEK or optional SPKI-pinned HPKE KMS key release), and CycloneDX SBOM / Cosign supply-chain artifacts.

## Workspace Layout

```text
crates/
  ballast-core/      Assurance tiers, fail-closed guardrails, schemas, zeroized types
  ballast-crypto/    FIPS 140-3 TLS 1.3, RFC 9180 HPKE, Ed25519 receipts, HMAC salts, RAM-only sealed weights
  ballast-attest/    /.well-known/attestation, Linux configfs-tsm, DMTF SPDM 1.2, offline vendor PKI/CRL & TeePolicy
  ballast-proxy/     0o600 UDS/loopback TLS 1.3 proxy perimeter for vLLM, SGLang, MLX, and llama.cpp
  ballast/           CLI binary (serve, seal-weights, verify-weights, verify-receipt, attest, keygen)
```

## Quick Verification

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE). All contributions require a Developer Certificate of Origin sign-off (`git commit -s`).
