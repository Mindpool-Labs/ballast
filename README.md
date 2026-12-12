# Ballast (`v1.0.3`)

Ballast exposes an OpenAI-compatible API for vLLM, SGLang, MLX and llama.cpp.
The Rust process terminates TLS 1.3. The inference engine stays on a local
`0600` Unix socket or an explicitly enabled loopback channel. Ballast leaves
GPU kernels unchanged and enforces `#![forbid(unsafe_code)]` in workspace code.

[SDK cookbooks](docs/COOKBOOKS.md) · [Container images](deploy/docker/README.md) ·
[Helm chart](deploy/helm/ballast/README.md) · [CPU benchmarks](docs/BENCHMARKS.md)

## Choose an assurance tier

| Tier | What the client can verify |
|---|---|
| `sovereign-local` | Signed software evidence and measured weights. No hardware TEE claim. |
| `confidential-cpu` | AMD SEV-SNP or Intel TDX evidence via Linux `configfs-tsm`. |
| `confidential-gpu` | CPU evidence plus DMTF SPDM 1.2 evidence for 1–16 NVIDIA H100 or B200 GPUs. |

Confidential tiers fail closed if required hardware evidence, active FIPS TLS,
weight pins or memory safeguards are missing. Ballast never selects a lower tier
on failure. Build with `cargo build --release --locked -p ballast --features fips`
for a FIPS-capable binary using `aws-lc-fips-sys`. This makes no claim of CMVP
validation for Ballast or its images.

## Features in v1.0.3

| Capability | Behavior |
|---|---|
| OpenAI API | `POST /v1/chat/completions`, `/v1/completions` and `/v1/responses` support SSE. Use `store: false` for Responses. Enable non-streaming `/v1/embeddings` with `--enable-embeddings`. Grants filter `GET /v1/models`. |
| Payload encryption | RFC 9180 HPKE Base with X25519, HKDF-SHA256 and AES-256-GCM supports single-shot messages and ordered `HpkeStreamChunkV1` SSE chunks. `RequestAad::V2` binds requests to their route. |
| SDK access | `ballast client-proxy` verifies remote attestation, pins TLS, applies the grant, handles HPKE and verifies receipts for loopback clients. |
| Multi-LoRA | Repeat `--lora-adapter ID=DIR:SHA256` for up to 32 measured adapters. Receipts bind `adapter_manifest_sha256`. vLLM gets a separate KV `cache_salt` for each tenant and resolved model or adapter. |
| Operations | `--metrics-token-file` protects content-free Prometheus 0.0.4 metrics at `/metrics`, including histograms `ballast_request_duration_seconds` and `ballast_ttft_seconds`, plus `ballast_policy_generation` and `ballast_config_reloads_total`. |
| Rotation | Send `SIGHUP` for atomic, zero-downtime credential and issuer key rotation. TLS certificate renewal must keep the same public key. Use `--fail-closed-on-reload-error` to pause admission on failure. |
| Audit | OAGS grants authorize requests. Hash-chained Ed25519 receipts support up to 10,000 ledger segments. Use `verify-ledger`, `export-evidence` and `verify-evidence` offline. OIPS locality signals are content-free and advisory. |
| Weights | Ballast computes SHA-256 manifests over files. It can unseal AES-256-GCM `BLSTW01` archives into Linux `ramfs` with a local key or pinned key service. |

### Post-quantum HPKE and TLS (library preview)

`ballast-crypto` adds X-Wing HPKE (KEM `0x647a`) with exporter-derived
response and stream keys, and TLS 1.3 policies for `X25519MLKEM768`.
These are development library APIs. The v1.0.3 CLI examples use classical HPKE.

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
  --spawn-arg=--served-model-name \
  --spawn-arg meta-llama-3-8b \
  --spawn-arg=--uds \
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
- `ballast request --endpoint <chat|completions|embeddings|responses> --url <HTTPS_URL> [flags]` — Attest, send an HPKE-encrypted (or `--plaintext` on `sovereign-local`) request, verify the signed receipt, and emit verified output.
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
  ballast-crypto/         FIPS-capable TLS 1.3, RFC 9180 HPKE, Ed25519 receipts, HMAC salts, BLSTW01 sealed weights
  ballast-attest/         /.well-known/attestation, Linux configfs-tsm, DMTF SPDM 1.2, Intel PCS, offline PKI/CRL & TeePolicy
  ballast-proxy/          0o600 UDS/loopback TLS 1.3 perimeter, OAGS grants/budgets, OIPS signals, HPKE SSE streaming
  ballast-gpu-collector/  Reference Linux NVIDIA CC GPU SPDM collector over 0o600 UDS (CommandBridgeTransport)
  ballast/                Server, client proxy, request and offline verification commands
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
