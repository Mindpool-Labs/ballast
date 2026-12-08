# Ballast (`v0.4.0`)

**Hardware-agnostic Rust confidential inference plane for `vLLM`, `SGLang`, `MLX`, and `llama.cpp`.**

Ballast is a thin, pure-Rust network perimeter and attestation plane that wraps local inference engines over `0o600` Unix domain sockets or loopback-only channels — exposing zero Python to the network while enforcing FIPS 140-3 TLS 1.3, RFC 9180 HPKE end-to-end payload encryption, hardware TEE attestation, content-free OIPS placement signals, and offline-verifiable OAGS governance receipts.

## Why Ballast

In sailing, **ballast** is the weighted foundation below the waterline that stabilizes a vessel under load. Across the Mindpool Labs Apache-2.0 stack:

- **OIPS + Bowline** — content-free AI placement and cache-aware routing policy.
- **Tack** — sub-100 ms calibrated System 1 local judgment.
- **Keel** — verified System 2 vertical SLM execution.
- **OAGS + Task Runtime + Enclave + Control Plane** — local agent execution authority, isolated microVMs, and self-hosted attested key release.
- **Ballast** — the hardened Rust confidential inference plane stabilizing owned GPU, Apple Silicon, bare-metal Linux, and confidential TEE model serving.

Ballast does **not** rewrite GPU kernels or link proprietary GPU user-space libraries via FFI. It wraps upstream compute engines (`vLLM`, `SGLang`, `MLX`, `llama.cpp`) behind one audited `#![forbid(unsafe_code)]` Rust boundary.

## Feature Matrix (`v0.4.0`)

| Capability | Details |
|---|---|
| **Honest 3-Tier Assurance** | `sovereign-local`, `confidential-cpu` (AMD SEV-SNP / Intel TDX via `configfs-tsm`), `confidential-gpu` (dual CPU + 1–16 NVIDIA Hopper H100 / Blackwell B200 GPUs via DMTF SPDM 1.2) |
| **Inference Endpoints** | `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/embeddings` (opt-in via `--enable-embeddings`), `GET /v1/models`, `GET /healthz`, `GET /v1/oips/signal`, `GET /.well-known/attestation` |
| **RFC 9180 HPKE Encryption** | `DHKEM(X25519, HKDF-SHA256)`, `HKDF-SHA256`, `AES-256-GCM` for single-shot (`application/vnd.ballast.hpke+json`) and SSE streaming (`event: hpke_chunk`, `HpkeStreamChunkV1`) with route-bound AAD and replay protection |
| **TLS 1.3 & FIPS 140-3** | TLS 1.3-only `rustls` + `aws-lc-rs`; `--features fips` enables validated FIPS 140-3 crypto (`--require-fips`, forced on confidential tiers) |
| **Weight Integrity & RAM Unsealing** | Streaming SHA-256 manifest verification (`verify-weights`), `BLSTW01` AES-256-GCM sealed archives (`seal-weights`), local DEK or two-step SPKI-pinned HPKE KMS release into swap-free `ramfs` |
| **OAGS Governance & Receipts** | Scoped `OagsInferenceGrantV1` admission (`X-OAGS-Grant`), atomic token budget reservation, hash-chained Ed25519 `InferenceReceiptV1` (`X-OAGS-Receipt`), optional durable fsynced JSONL log and TLS 1.3 exporter |
| **OIPS Locality Signals** | Strictly content-free `OipsLocalitySignalV1` (`X-OIPS-Locality`, `GET /v1/oips/signal`, optional non-blocking TLS 1.3 exporter) |
| **Backend Cache Isolation** | `vllm`: HMAC-SHA-256 `cache_salt`; `llama-cpp`: `cache_prompt: false`; `sglang` & `mlx`: single-tenant process lock |
| **Verifying CLI Client** | `ballast request` / `ballast chat` perform remote attestation, SPKI-pinned TLS 1.3, HPKE encryption, stream/single-shot decryption, and receipt verification before printing output |
| **GPU Attestation Collector** | `ballast-gpu-collector` serves `GpuAttestRequestV1` → `GpuAttestBatchResponseV1` over a `0o600` UDS with `SO_PEERCRED` same-UID enforcement and SHA-256-pinned helper execution |
| **Local Backend Supervision** | Opt-in `ballast serve --spawn-bin` (`sovereign-local` only) with sanitized env, `0o600` socket creation (`umask 0o077`), readiness checks, and process-group teardown |

## Quickstart

### 1. Build from Source

Requires Rust **1.88** or newer (see [CONTRIBUTING.md](CONTRIBUTING.md) for FIPS build prerequisites):

```sh
cargo build --release --locked --workspace
```

### 2. `sovereign-local` (with `--spawn-bin` supervision)

Generate an OAGS issuer keypair and verify local model weights:

```sh
./target/release/ballast keygen --out-pkcs8 /tmp/oags-issuer.pkcs8 --out-pubkey /tmp/oags-issuer.pub
./target/release/ballast verify-weights --path /path/to/weights
```

Launch `ballast serve` supervising a local `vLLM` process over a `0o600` Unix domain socket inside a `0o700` directory:

```sh
mkdir -m 0700 -p /tmp/ballast-run
./target/release/ballast serve \
  --listen 127.0.0.1:8443 \
  --tls-cert /path/to/server.crt.pem \
  --tls-key /path/to/server.key.pem \
  --assurance-tier sovereign-local \
  --backend vllm \
  --upstream-uds /tmp/ballast-run/vllm.sock \
  --model-id meta-llama-3-8b \
  --weights-path /path/to/weights \
  --oags-issuer-id local-issuer \
  --oags-issuer-pubkey "$(cat /tmp/oags-issuer.pub)" \
  --enable-hpke \
  --spawn-bin /usr/local/bin/vllm \
  --spawn-arg serve \
  --spawn-arg "{BALLAST_WEIGHTS_DIR}" \
  --spawn-arg --served-model-name \
  --spawn-arg meta-llama-3-8b \
  --spawn-arg --uds \
  --spawn-arg "{BALLAST_UPSTREAM_UDS}"
```

Verify attestation and send an encrypted chat request using `ballast chat`:

```sh
./target/release/ballast attest \
  --url https://127.0.0.1:8443/.well-known/attestation \
  --ca-cert /path/to/ca.pem

./target/release/ballast chat \
  --url https://127.0.0.1:8443 \
  --ca-cert /path/to/ca.pem \
  --model meta-llama-3-8b \
  --grant-file /path/to/grant.oags \
  --prompt-file /path/to/prompt.txt \
  --stream
```

See [examples/sovereign-local/README.md](examples/sovereign-local/README.md) for a full systemd deployment recipe.

### 3. `confidential-cpu` (Linux SEV-SNP / TDX)

`confidential-cpu` requires `--features fips`, active Linux `configfs-tsm`, pinned or RAM-unsealed weights (`BLSTW01`), and mandatory HPKE (`--require-hpke` is enforced automatically). `--spawn-bin` and `--upstream-loopback` are rejected fail-closed.

```sh
# Seal weights offline, then unseal into a 0o700 swap-free ramfs directory at startup:
ballast seal-weights --source-dir /path/to/weights --out-archive /opt/models/model.blstw --dek-file /run/secrets/weights.dek

ballast serve \
  --listen 0.0.0.0:8443 \
  --tls-cert /etc/ballast/server.crt.pem \
  --tls-key /etc/ballast/server.key.pem \
  --assurance-tier confidential-cpu \
  --backend vllm \
  --upstream-uds /run/ballast/vllm.sock \
  --model-id meta-llama-3-8b \
  --sealed-weights-archive /opt/models/model.blstw \
  --ram-weights-dir /mnt/ramfs-weights \
  --weight-dek-file /run/secrets/weights.dek \
  --expected-weight-sha256 <64-hex-manifest-sha256> \
  --oags-issuer-id enclave-issuer \
  --oags-issuer-pubkey <base64-ed25519-pubkey>
```

### 4. `confidential-gpu` (Dual CPU + NVIDIA Hopper H100 / Blackwell B200)

`confidential-gpu` requires `ballast-gpu-collector` running under the **same UID** as `ballast` alongside offline vendor PKI, CRLs (or `--accept-unevaluated-revocation`), Intel PCS collateral for TDX (or `--accept-unevaluated-tcb`), and a fail-closed `--policy-file`:

```sh
ballast-gpu-collector \
  --socket-dir /run/ballast-gpu \
  --helper-bin /usr/local/libexec/ballast/nvidia-cc-attest \
  --helper-sha256 <64-hex-helper-sha256>

ballast serve \
  --listen 0.0.0.0:8443 \
  --tls-cert /etc/ballast/server.crt.pem \
  --tls-key /etc/ballast/server.key.pem \
  --assurance-tier confidential-gpu \
  --backend vllm \
  --upstream-uds /run/ballast/vllm.sock \
  --model-id meta-llama-3-8b \
  --sealed-weights-archive /opt/models/model.blstw \
  --ram-weights-dir /mnt/ramfs-weights \
  --weight-kms-url https://kms.internal:8443 \
  --weight-kms-ca-cert /etc/ballast/kms-ca.pem \
  --weight-kms-pin-spki <64-hex-kms-spki-sha256> \
  --expected-weight-sha256 <64-hex-manifest-sha256> \
  --gpu-attest-socket /run/ballast-gpu \
  --gpu-root-pem /etc/ballast/pki/nvidia-root.pem \
  --amd-ark-pem /etc/ballast/pki/amd-ark.pem \
  --cpu-cert-chain-pem /etc/ballast/pki/amd-vcek-ask.pem \
  --crl-pem /etc/ballast/pki/vendor.crl.pem \
  --policy-file /etc/ballast/tee-policy.json \
  --oags-issuer-id enclave-issuer \
  --oags-issuer-pubkey <base64-ed25519-pubkey>
```

See [examples/confidential-gpu/README.md](examples/confidential-gpu/README.md) for systemd ordering, `tee-policy.example.json`, and the GPU collector helper contract.

## CLI Reference

### `ballast`

- `ballast info` — Print version, supported backends, and assurance tiers.
- `ballast keygen --out-pkcs8 <PATH> [--out-pubkey <PATH>]` — Generate an Ed25519 keypair (`0o600` PKCS#8).
- `ballast verify-weights --path <DIR> [--expected-sha256 <HEX>]` — Compute streaming SHA-256 weight manifest and verify optional pin.
- `ballast seal-weights --source-dir <DIR> --out-archive <FILE> --dek-file <FILE>` — Encrypt a weight directory into a `BLSTW01` AES-256-GCM archive.
- `ballast verify-receipt --receipt <FILE> --pubkey <BASE64>` — Verify an `InferenceReceiptV1` JSON document offline.
- `ballast attest --url <HTTPS_URL> [PKI/SPKI/policy flags]` — Fetch and verify `/.well-known/attestation`.
- `ballast request --endpoint <chat|completions|embeddings> --url <HTTPS_URL> [flags]` — Attest, send an HPKE-encrypted (or `--plaintext` on `sovereign-local`) request, verify the signed receipt, and emit verified output.
- `ballast chat --url <HTTPS_URL> [flags]` — Convenience alias for `ballast request --endpoint chat`.
- `ballast serve [flags]` — Run the TLS 1.3 inference perimeter (with optional `--spawn-bin` supervision on `sovereign-local`).

### `ballast-gpu-collector`

```sh
ballast-gpu-collector \
  --socket-dir <0o700-dir> \
  --helper-bin <absolute-path> \
  --helper-sha256 <64-hex> \
  [--helper-arg <arg>]... \
  [--helper-env <NAME>]... \
  [--helper-timeout-ms <100..=4000>]
```

Linux-only production collector serving `gpu-attest.sock` (`0o600` UDS) with `SO_PEERCRED` peer UID verification.

## Workspace Layout

```text
crates/
  ballast-core/           Assurance tiers, fail-closed guardrails, endpoint checks, schemas, zeroized secrets
  ballast-crypto/         FIPS 140-3 TLS 1.3, RFC 9180 HPKE, Ed25519 receipts, HMAC salts, BLSTW01 sealed weights
  ballast-attest/         /.well-known/attestation, Linux configfs-tsm, DMTF SPDM 1.2, Intel PCS, offline PKI/CRL & TeePolicy
  ballast-proxy/          0o600 UDS/loopback TLS 1.3 perimeter, OAGS grants/budgets, OIPS signals, HPKE SSE streaming
  ballast-gpu-collector/  Reference Linux NVIDIA CC GPU SPDM collector over 0o600 UDS (CommandBridgeTransport)
  ballast/                CLI binary (serve, request, chat, attest, seal-weights, verify-weights, verify-receipt, keygen, info)
```

## Documentation & Examples

- [Architecture & Trust Boundaries](docs/architecture.md)
- Backend Guides: [vLLM](docs/backends/vllm.md) | [SGLang](docs/backends/sglang.md) | [MLX](docs/backends/mlx.md) | [llama.cpp](docs/backends/llamacpp.md)
- Examples: [Sovereign Local](examples/sovereign-local/README.md) | [Confidential GPU](examples/confidential-gpu/README.md)
- Governance & Security: [SECURITY.md](SECURITY.md) | [CONTRIBUTING.md](CONTRIBUTING.md) | [CHANGELOG.md](CHANGELOG.md)

## Quick Verification

```sh
cargo fmt --all --check
cargo clippy --offline --locked --workspace --all-targets -- -D warnings
cargo test --offline --locked --workspace
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE). All contributions require a Developer Certificate of Origin sign-off (`git commit -s`).
