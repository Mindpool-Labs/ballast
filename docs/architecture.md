# Ballast Architecture & Trust Boundaries

Ballast is a pure-Rust (`#![forbid(unsafe_code)]`) confidential inference perimeter and attestation plane. It separates network-facing TLS termination, payload encryption, attestation, and authorization from upstream inference compute engines (`vLLM`, `SGLang`, `MLX`, `llama.cpp`).

## High-Level Topology & Trust Boundaries

```text
+-----------------------------------------------------------------------------------+
| Untrusted Network / Clients                                                       |
|   ballast request / ballast chat / OAGS-authorized OpenAI-compatible clients      |
+-----------------------------------------+-----------------------------------------+
                                          | FIPS-capable TLS 1.3 (aws-lc-fips-sys,
                                          | no CMVP validation claimed)
                                          | + SPKI pinning + AttestationBundleV1
                                          v
+-----------------------------------------------------------------------------------+
| Ballast Proxy Perimeter (`ballast serve`)                                         |
|   - Allowlisted HTTP routes (/v1/chat/completions, /v1/completions,               |
|     /v1/embeddings, /v1/models, /healthz, /v1/oips/signal, /.well-known/attestation)
|   - RFC 9180 HPKE decryption/encryption + bounded replay cache                    |
|   - OAGS grant admission (`X-OAGS-Grant`), budget ledger, signed `X-OAGS-Receipt` |
|   - Content-free OIPS signal (`X-OIPS-Locality`, optional TLS 1.3 sink)           |
|   - Backend cache isolation (`cache_salt` / `cache_prompt: false` / single-tenant)|
+-------------------+-----------------------------------------+---------------------+
                    |                                         |
   0o600 UDS        | (or opted-in loopback                   | 0o600 UDS + SO_PEERCRED
   (0o700 dir)      |  TCP on sovereign-local only)           | (confidential-gpu only)
                    v                                         v
+-----------------------------------+       +---------------------------------------+
| Local Inference Engine            |       | `ballast-gpu-collector`               |
|   vLLM / SGLang / MLX / llama.cpp |       |   - Same UID as `ballast`             |
|   Zero Python exposed to network  |       |   - SHA-256-pinned CommandBridge      |
+-----------------------------------+       |   - NVIDIA CC SPDM helper (1–16 GPUs) |
                                            +---------------------------------------+
```

### Key Perimeter Invariants
- **Core dump prevention:** `disable_core_dumps()` sets `RLIMIT_CORE = 0` and Linux `PR_SET_DUMPABLE = 0` (`NotDumpable`).
- **Zero content logging:** Prompts, completions, raw API keys, OAGS grants, and raw upstream or helper error bodies are never written to logs. Sensitive buffers implement `zeroize::ZeroizeOnDrop` with redacted `Debug` implementations.
- **Strict JSON parsing:** `parse_json_no_duplicate_keys` rejects duplicate object keys across all wire schemas and `#[serde(deny_unknown_fields)]` rejects unexpected fields fail-closed.
- **Process isolation:** No external shell invocations (`env_clear()`, fixed `PATH`, `O_NOFOLLOW` / `openat` traversal).

## 3-Tier Honest Assurance Model

Ballast never fabricates or silently downgrades an `AssuranceTier`. Startup validation (`ballast_core::validate_startup`) fails closed if any mandatory invariant for the configured tier is missing.

| Invariant | `sovereign-local` | `confidential-cpu` | `confidential-gpu` |
|---|---|---|---|
| **`hardware_tee` label** | `"none"` | `"sev-snp"` or `"tdx"` | `"sev-snp-h100"`, `"tdx-h100"`, `"sev-snp-b200"`, `"tdx-b200"` |
| **Hardware TEE source** | None (software manifest) | Linux `configfs-tsm` (`/sys/kernel/config/tsm/report`) | Linux `configfs-tsm` + `ballast-gpu-collector` (`1..=16` GPUs via SPDM 1.2) |
| **FIPS-capable TLS 1.3 (`aws-lc-fips-sys`; no CMVP validation claimed)** | Optional (`--require-fips`) | Mandatory (forced) | Mandatory (forced) |
| **RFC 9180 HPKE payloads** | Optional (`--enable-hpke` / `--require-hpke`) | Mandatory (`Required`) | Mandatory (`Required`) |
| **Weight verification** | `MeasuredLocalDir`, `PinnedLocalDir`, or `RamOnlyUnsealed` | `PinnedLocalDir` or `RamOnlyUnsealed` (KMS or local DEK) | `PinnedLocalDir` or `RamOnlyUnsealed` (KMS or local DEK) |
| **Disk / external KV offload** | Operator-configured | Forbidden (`KvOffloadMode::Disabled`) | Forbidden (`KvOffloadMode::Disabled`) |
| **Loopback TCP upstream (`--upstream-loopback`)** | Allowed with explicit `--allow-loopback-upstream` | Rejected fail-closed (`0o600` UDS only) | Rejected fail-closed (`0o600` UDS only) |
| **Child supervision (`--spawn-bin`)** | Allowed (opt-in) | Rejected fail-closed | Rejected fail-closed |
| **Offline PKI / `TeePolicy`** | Optional on client (`--require-pki`) | Supported (`--require-pki`) | Mandatory on proxy & client (`--policy-file`, vendor roots, CRL/TCB policy) |

## Cryptographic & Wire Protocols

### 1. RFC 9180 HPKE (Single-Shot & Streaming)

Ballast uses RFC 9180 HPKE Base Mode with **DHKEM(X25519, HKDF-SHA256)**, **HKDF-SHA256**, and **AES-256-GCM**:

- **Single-Shot (`application/vnd.ballast.hpke+json`):**
  - Application `info`: `b"ballast:hpke:v1"`.
  - Inbound envelope: `HpkeRequestEnvelopeV1` (`ballast.hpke.v1`) carrying `request_id`, `expires_at_unix`, `enc_base64`, `ciphertext_base64`, and ephemeral client `response_enc_pubkey_base64`.
  - **Request AAD:**
    - `/v1/chat/completions` uses AAD v1 (`b"ballast:hpke:req:v1\0"`): length-prefixed `(request_id, grant_id, assurance_tier, expires_at_unix, response_enc_pubkey)`.
    - `/v1/completions` and `/v1/embeddings` use route-bound AAD v2 (`b"ballast:hpke:req:v2\0"`): length-prefixed `(endpoint_path, request_id, grant_id, assurance_tier, expires_at_unix, response_enc_pubkey)`.
  - **Replay protection:** Before budget reservation or upstream dispatch, the proxy atomically claims `(request_enc, issuer_id, grant_id)` in a bounded monotonic-clock replay cache retained through `expires_at_unix + 30s`.
  - **Response:** `HpkeResponseEnvelopeV1` (`ballast.hpke.v1`) sealed to `response_enc_pubkey` using Response AAD (`b"ballast:hpke:resp:v1\0"` || `request_id` || `grant_id` || `assurance_tier` || `request_enc`).

- **SSE Streaming (`event: hpke_chunk`):**
  - Enabled when the decrypted request has `"stream": true` on `/v1/chat/completions` or `/v1/completions` (`/v1/embeddings` never streams).
  - Response headers carry `X-Ballast-HPKE-Stream: 1` and `X-Ballast-HPKE-Response-Enc: <base64-32B-enc>`.
  - Application `info`: `b"ballast:hpke:stream:v1"` using a stateful `StreamSenderContext` / `StreamRecipientContext` with monotonically increasing `seq` (`0..1_048_576`) and explicit `fin` flag.
  - Each SSE event (`event: hpke_chunk`) carries JSON `HpkeStreamChunkV1` (`ballast.hpke.stream.v1`: `seq`, `fin`, `ciphertext_base64`) sealed under AAD `b"ballast:hpke:stream:chunk:v1\0"` + `(request_id, grant_id, assurance_tier, request_enc)` + `seq.to_be_bytes() || fin`.
  - Non-final plaintext SSE frames are padded to 64-byte buckets with a standard SSE comment prefix (`: ...\n`) to reduce token-length side channels.
  - Both sides compute an incremental SHA-256 stream transcript digest (`b"ballast:hpke:stream:digest:v1\0"`), recorded in `InferenceReceiptV1.response_envelope_sha256`.

### 2. Clean Separation of OIPS and OAGS

- **OIPS (Content-Free Advisory Placement):**
  - `OipsLocalitySignalV1` (`oips.locality-signal.v1`) exposes only `assurance_tier`, `backend`, `model_id`, `queue_depth`, `max_concurrency`, `prefix_block_digests`, and `observed_at_unix`.
  - Served via `GET /v1/oips/signal` (grant-authenticated, zero token budget charge), response header `X-OIPS-Locality` (base64url JSON on HPKE responses), and optional non-blocking TLS 1.3 exporter (`--oips-export-url`).
- **OAGS (Execution Authority & Audit Evidence):**
  - Every inference request requires a valid Ed25519-signed `OagsInferenceGrantV1` (`oags.inference-grant.v1`) in `X-OAGS-Grant` (`<base64url-payload>.<base64url-sig>`).
  - Grants bind `issuer_id`, `audience` (SHA-256 hex of the proxy's ephemeral Ed25519 instance verifying key), `allowed_models`, `min_assurance_tier`, per-request token limits, and `max_total_tokens_budget`.
  - Proxy reserves worst-case prompt + completion tokens atomically under the ledger lock before dispatching upstream, then settles actual usage and emits a signed Ed25519 `InferenceReceiptV1` (`oags.inference-receipt.v1`) in `X-OAGS-Receipt`, hash-chained via `seq` and `prev_receipt_sha256`, optionally persisted to `--receipt-log-dir` (fsynced JSONL) and exported over TLS 1.3 (`--oags-receipt-export-url`).

### 3. Dual CPU+GPU `report_data` v3 Chaining (`confidential-gpu`)

To bind CPU TEE evidence, network identity, model weights, and 1–16 NVIDIA Confidential Computing GPUs under a single cryptographic root:

1. **v2 Transcript:** Build canonical length-prefixed `v2_transcript`:
   `b"ballast:report-data:v2\0" || decoded_nonce || tls_spki_sha256 || model_manifest_sha256 || receipt_verifying_key || hpke_public_key`.
2. **GPU Challenge Nonce:** Compute `v2_digest = SHA-512(v2_transcript)` and derive `gpu_nonce = SHA-256(b"ballast:gpu-nonce:v1\0" || v2_digest)`.
3. **GPU Evidence Collection:** `ballast` sends `GpuAttestRequestV1` (`gpu_nonce_hex`) over `<gpu-attest-socket>/gpu-attest.sock` (`0o600` UDS, same UID via `SO_PEERCRED`) and receives `GpuAttestBatchResponseV1` (`1..=16` GPUs of uniform `HopperH100` or `BlackwellB200` architecture).
4. **GPU Binding Digest:**
   - For 1 GPU: `gpu_binding_sha256 = SHA-256(b"ballast:gpu-bind:v1\0" || spdm_l1_l2 || leaf_cert_der)`.
   - For 2–16 GPUs: entries are canonically sorted by `leaf_cert_der` ascending and hashed with `b"ballast:gpu-bind-multi:v1\0" || count || (spdm_l1_l2, leaf_cert_der)...`.
5. **v3 CPU Quote `report_data`:** Build `v3_transcript = b"ballast:report-data:v3\0" || v2_transcript || gpu_binding_sha256`; set `report_data = SHA-512(v3_transcript)` (64 bytes) when requesting the AMD SEV-SNP or Intel TDX quote via `configfs-tsm`.
6. **Offline Verification:** `ballast` (at startup in `confidential-gpu`) and `ballast attest` / `ballast request` verify the full CPU quote signature and TCB (`AMD` VCEK/ASK/ARK or `Intel` PCK + PCS `TCBInfo`/`QEIdentity`), each GPU's DMTF SPDM 1.2 `L1||L2` signature and NVIDIA certificate chain, CRLs, and the fail-closed `TeePolicy`.

## Honest Residual-Risk Notes

1. **Loopback TCP in `sovereign-local`:** Using `--upstream-loopback --allow-loopback-upstream` allows other local processes on the same host network namespace to connect to the backend's loopback port because TCP lacks kernel `SO_PEERCRED` UID enforcement. Prefer `0o600` UDS inside a `0o700` directory whenever supported by the backend.
2. **Non-`ramfs` Disk Weights:** Passing `--weights-path` measures SHA-256 over files on disk; plaintext weights remain on the host filesystem. In `confidential-cpu` and `confidential-gpu`, use `BLSTW01` sealed weights (`--sealed-weights-archive` + `--ram-weights-dir` on swap-free `ramfs` + `--weight-kms-url` or `--weight-dek-file`) so plaintext weights are unsealed only into encrypted enclave RAM and deterministically wiped on shutdown.
3. **Host Interpreter & Shared-Library Trust for `ballast-gpu-collector`:** `CommandBridgeTransport` validates the helper binary path component-by-component with `O_NOFOLLOW`, verifies `--helper-sha256`, clears the environment, pins `PATH`, and executes `/proc/self/fd/<fd>` on Linux. However, if the helper is a script (e.g., Python) or dynamically linked, its interpreter and shared libraries (`libnvidia-ml.so`, `libc`) are loaded from the host/enclave OS and are not covered by the single `--helper-sha256` pin. Run `ballast-gpu-collector` inside the measured enclave/host TCB and prefer a minimal compiled helper where possible.
4. **Process-Group Cleanup Without `PR_SET_PDEATHSIG` (`--spawn-bin`):** Supervised backend children run in an isolated process group (`process_group(0)`). On normal shutdown, signal (`SIGINT`/`SIGTERM`), readiness timeout, or unexpected child exit, Ballast sends `SIGTERM` → `SIGKILL` to the child's still-reserved PGID before calling `wait()` (eliminating PGID-reuse races). Because Ballast intentionally manages teardown from the supervisor rather than relying on `PR_SET_PDEATHSIG`, an uncatchable `SIGKILL` sent directly to the `ballast` parent process will bypass user-space teardown. Always run supervised `ballast serve --spawn-bin` deployments inside a systemd service (`KillMode=control-group`) or an isolated container PID namespace.
