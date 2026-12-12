# Changelog

All notable changes to Ballast are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.3]

### Added
- Preview X-Wing HPKE and hybrid TLS 1.3 policies in `ballast-crypto`.
- Add a Helm chart and an OCI release workflow that tests the workspace before signing images and CycloneDX attestations.

## [1.0.2]

### Fixed
- **Rust 1.100+ & MSRV 1.88 Atomic Compatibility (`ballast-proxy`):** Replaced deprecated `AtomicU64::fetch_update` in `saturating_fetch_add` with an explicit `compare_exchange_weak` loop compatible with both MSRV `1.88.0` and Rust `1.100+`.
- **Linux UDS Adversarial Test Determinism (`ballast-gpu-collector`):** Treated `BrokenPipe` / `ConnectionReset` on fail-closed early UDS closure as silent close in `adversarial_tests::uds_server_rejects_adversarial_request_frames_fail_closed`.

## [1.0.1]

### Fixed
- **Linux `ramfs` Magic Constant (`ballast-core`, `ballast-crypto`):** Replaced the non-existent `rustix::fs::RAMFS_MAGIC` import in `verify_confidential_ramfs_dir` with the explicit `0x8584_58f6` `i128` constant and widened `verify_fd_is_ramfs` in `ballast-crypto` to `i128::from(stat.f_type)` for lossless cross-architecture Linux builds.

## [1.0.0]

### Added
- **Multi-LoRA Attested Adapter Routing (`--lora-adapter`):**
  - Supports up to 32 startup-measured LoRA adapters (`--lora-adapter <adapter_id>=<weights_dir>:<expected_sha256>`) with single-pass `ramfs` + `st_dev` verification on confidential tiers, upstream `/v1/models` startup verification, supervised `{BALLAST_LORA_MODULES}` multi-argument expansion, and `VLLM_ALLOW_RUNTIME_LORA_UPDATING` environment denial.
  - Extended `AttestationBundleV1` (`lora_adapters`) and `InferenceReceiptV1` (`adapter_manifest_sha256`) with full wire/payload signature parity while omitting both fields on single-model deployments for 100% byte-for-byte `v0.5–v0.10` verifier compatibility.
  - Added per-tenant + per-adapter `vLLM` KV `cache_salt` isolation (`HMAC-SHA256(boot_salt_key, tenant_id || "\0" || resolved_model_id)`), grant-filtered `GET /v1/models` in both `ballast serve` and `ballast client-proxy`, and one unified receipt verification rule across `ballast-crypto` (`ledger.rs`, `evidence.rs`) and `ballast` (`request_client.rs`, `client_proxy.rs`).
- **Content-Free Latency Histograms in Operator `/metrics`:**
  - Added lock-free, saturating fixed-bucket Prometheus 0.0.4 histograms (`ballast_request_duration_seconds`, `ballast_ttft_seconds`) strictly behind `--metrics-token-file` with fixed enum labels (`route`, `transport`), unified request-entry timing, token-delta-gated TTFT recording, and guaranteed single-snapshot `le="+Inf" == _count` and cumulative `le` monotonicity.
- **NVIDIA Confidential Computing Kit, Adversarial Parser Coverage, & `v1.0.0` Wire Freeze:**
  - Added `deploy/nvidia-cc/README.md` and strict `TeePolicy` JSON templates (`tee-policy-h100.example.json`, `tee-policy-b200.example.json`) verified directly by unit tests.
  - Added per-crate deterministic adversarial parser test suites across `ballast-core`, `ballast-crypto`, `ballast-attest`, `ballast-proxy`, and `ballast-gpu-collector`.
  - Published `docs/wire-compatibility.md` freezing all `v1` schemas and canonical signing rules, backed by deterministic golden vectors in `ballast-crypto` covering grants, single-model & multi-LoRA attestations and receipts, evidence bundles, and HPKE AAD v1/v2.

## [0.10.0]

### Added
- **Streaming SSE Parity on `POST /v1/responses` (`SseKind::Responses`, `ballast request --endpoint responses --stream`, `ballast client-proxy`):**
  - Enabled `stream: true` on `POST /v1/responses` for both plaintext (`sovereign-local`) and chunked HPKE streaming (`confidential-cpu`, `confidential-gpu`), preserving `"store": false` and strict `RequestAad::V2("/v1/responses")` binding.
  - Added strict named-event (`event: response.*` == `data.type`) SSE framing with uniform `1 MiB` server / `2 MiB` client frame limits, linear-time delimiter scanning, split-delimiter boundary handling, intermediate `.done` text stripping after byte-equality verification, and aligned 16 MiB plaintext stream budgeting.
  - Implemented the strict 11-event Responses state machine enforcing sequential output/content indices, `output_text.done` before `content_part.done`, byte-equal frozen text and tool-argument verification, `require_tool_call` and `parallel_tool_calls: false` parity, zeroized error paths, terminal completion checks on both server and client, and premature-EOF `UpstreamError` settlement.
- **Zero-Downtime Credential & Key Rotation (`SIGHUP` Reload):**
  - Added multi-key OAGS issuer keyring (`--oags-issuer-keys-file`, `ballast.oags-issuer-keyring.v1`, up to 64 issuers × 8 keys/issuer, strict canonical Ed25519 validation, cross-issuer duplicate key rejection).
  - Added local grant revocation list (`--revoked-grants-file`, `ballast.oags-revocations.v1`, up to 100,000 entries) checked in `admit_grant` and atomically re-verified under the shared policy/ledger coordination lock in `OagsLedger::reserve_checked`.
  - Added same-key TLS leaf certificate renewal (`ReloadableCertResolver` with opaque `StagedTlsCert` and unconditional `new_spki_sha256 == boot_spki_sha256` enforcement on every assurance tier, keeping `AttestationService` immutable).
  - Added serialized atomic all-or-nothing `SIGHUP` reload coordination (`--fail-closed-on-reload-error`) in both plain `ballast serve` and supervised execution, plus content-free Prometheus metrics (`ballast_policy_generation`, `ballast_admission_paused`, `ballast_config_reloads_total`).

## [0.9.0]

### Added
- **Local Attested Client Sidecar (`ballast client-proxy`):**
  - Loopback-only (`127.0.0.1` / `::1`) local HTTP proxy enabling unmodified OpenAI-compatible SDKs to connect to remote `sovereign-local`, `confidential-cpu`, and `confidential-gpu` Ballast servers with remote attestation verification (PKI/CRL/`TeePolicy`), TLS 1.3 SPKI pinning, RFC 9180 HPKE request/response encryption, `X-OAGS-Grant` injection, and strict Ed25519 receipt verification before releasing any response byte.
  - Enforces mandatory `0o600` `--client-auth-token-file` (constant-time bearer auth on all routes except `GET /healthz`), strict local HTTP boundary checks (`Host` bound-address verification, `Origin`/`CONNECT`/absolute-URI/caller-`X-OAGS-Grant` rejection), bounded connections and header timeouts, delivery-held concurrency permits, single-handshake expiry clamping, serialized re-attestation on grant-audience or pre-send TLS SPKI mismatch, and zeroized I/O buffers.
  - Refactored `request_client` into reusable `attest_server` and `dispatch_verified_request` primitives and extended `verify_receipt_checks` to verify `receipt.model_id`.
- **Durable Receipt Ledger Segment Rotation & Multi-Segment Evidence:**
  - Added `--receipt-segment-max-bytes` (`1 MiB..=60 MiB`, default `32 MiB`) to `ballast serve` with crash-safe atomic `.tmp` + `linkat` rollover, FD-pinned directory operations (`PinnedLedgerDir` via `rustix` `openat`/`linkat`/`unlinkat`/`fsync`), and poison-on-error durability.
  - Added multi-segment verification (`verify_receipt_ledger_segments_with_checkpoint`) and zero-schema-break multi-segment evidence (`export_evidence_bundle_segments`, `verify_evidence_bundle_segments`) with repeatable `--ledger` flags on `ballast verify-ledger`, `ballast export-evidence`, and `ballast verify-evidence`.

## [0.8.1]

### Fixed
- Serialized `shutdown_queued_before_spawn_never_starts_the_backend` and `stale_socket_is_removed_and_live_socket_is_refused` under `FORK_GUARD` in `crates/ballast/src/supervisor/tests.rs` so concurrent `UmaskGuard` mutations cannot race with supervised Unix socket creation in CI.

## [0.8.0]

### Added
- **Turnkey NVIDIA Confidential Computing Hardware Adapter (`ballast-gpu-collector`):**
  - Added `ballast_gpu_collector::nvidia_cc` (`NvidiaCcHostStatus`, `inspect_nvidia_cc_host`, `parse_nvidia_evidence_json`, and `NvidiaCcAdapterTransport`) with `#![forbid(unsafe_code)]`, `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` procfs/tsm/dev checks, `{GPU_NONCE_HEX}` argument substitution, constant-time nonce validation, `cc_mode: false` rejection, and Hopper H100 / Blackwell B200 multi-GPU SPDM batch normalization.
  - Added `--check-host` and `--adapter <raw-bridge|nvidia-cc>` CLI flags to `ballast-gpu-collector` while preserving full backwards compatibility with `deploy/systemd/ballast-gpu-collector.service`.

### Fixed
- Resolved Rust 1.100 `clippy::assert_is_empty` in `crates/ballast-proxy/src/responses.rs` unit tests.

## [0.7.0]

### Added
- **Enterprise Weight Manifest & Compliance Evidence Tooling (`ballast hash-weights`, `ballast export-evidence`, `ballast verify-evidence`):**
  - Deterministic per-file SHA-256 weight manifest generator (`ballast.weight-manifest.v1`) matching `ballast verify-weights` byte-for-byte with early-stop byte bounds and zero local paths.
  - Content-free compliance evidence bundle exporter (`ballast.evidence-bundle.v1`) with single-open `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` ledger verification, public `model_id` hygiene, atomic no-replace `0o600` publish, and full ledger + checkpoint cross-verification in `ballast verify-evidence`.
- **OpenAI `/v1/responses` API Parity (`POST /v1/responses` & `ballast request --endpoint responses`):**
  - Strict `ResponsesRequestV1` (`#[serde(deny_unknown_fields)]`, redacted `Debug`, `zeroize` on drop), fail-closed `store: true` rejection (`"store": false` forced upstream), `RequestAad::V2("/v1/responses")` HPKE route binding, and content-free `route="responses"` Prometheus counters.
  - Full OAGS prompt/instructions/tools/schema budget accounting and strict response sanitization enforcing `allowed_tools`, `tool_choice: "required"` / named choice, `parallel_tool_calls: false`, duplicate-key-free JSON object validation on completed `function_call.arguments`, and strict `usage` checks.

## [0.6.0]

### Added
- **OpenAI Tool Calling on `/v1/chat/completions` (Non-Streaming & SSE Streaming):**
  - Strictly allowlisted `tools` (max 64 tools, zero-allocation <= 128 KiB byte check, max JSON nesting depth 16), `tool_choice` (`"none" | "auto" | "required"` or declared named function), `parallel_tool_calls`, `role: "tool"` with `tool_call_id`, and assistant `tool_calls` (all bytes counted against OAGS prompt byte and token budgets; redacted `Debug` implementations).
  - Non-streaming `message.tool_calls` and streaming SSE `delta.tool_calls` allowlisted sanitization stripping all unknown upstream fields.
- **Production Deployment Kit (`deploy/`):**
  - Hardened systemd units (`ballast.service`, `ballast-gpu-collector.service`, swap-free `ramfs` `ballast-ram-weights.mount`, and `ballast.env.example`).
  - Hardened Kubernetes Deployment, Service, and NetworkPolicy (`deploy/kubernetes/ballast-deployment.yaml`) implementing the zero-network-Python UDS sidecar pattern.
  - Production deployment and offline PKI/CRL/TeePolicy/ledger verification runbook (`deploy/README.md`).

## [0.5.0]

### Added
- **Full JSONL Receipt Ledger Verification (`ballast verify-ledger` & `ballast_crypto::ledger`):**
  - Streaming, bounded-memory verification of durable `receipts-*.jsonl` ledgers: validates line 1 signed `AttestationBundleV1` against `--pubkey`, strict `seq` monotonicity starting at `1`, exact `prev_receipt_sha256` hash chaining over raw receipt bytes, cross-line boot-invariant consistency, and every Ed25519 signature.
  - Optional external checkpoint flags (`--expected-min-seq`, `--expected-head-sha256`) to defeat trailing-receipt truncation attacks.
  - Unix `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` open with regular-file `fstat` validation and strict `\n`-termination / `\r`-rejection.
- **Operator-Authenticated Content-Free Prometheus Metrics (`ballast serve --metrics-token-file`):**
  - Opt-in `GET /metrics` endpoint rendering Prometheus 0.0.4 exposition text (`ballast_info`, `ballast_inflight_requests`, `ballast_max_concurrency`, `ballast_grants_rejected_total`, `ballast_requests_total`, `ballast_receipts_issued_total`, `ballast_receipts_failed_total`, `ballast_tokens_prompt_total`, `ballast_tokens_completion_total`) with zero tenant, grant, or prompt labels.
  - Isolated from tenant OAGS grants via a dedicated `0o600` operator bearer token (`Authorization: Bearer <token>`, constant-time comparison, zeroized `SecretBytes`); returns `501 Not Implemented` with zero auth work when omitted.
- **Structured Outputs & Deterministic Seed on `/v1/chat/completions`:**
  - Strict allowlisted `response_format` (`text`, `json_object`, `json_schema` with `#[serde(deny_unknown_fields)]`, bounded <= 32 KiB zero-allocation byte check, max JSON nesting depth 16, counted against prompt byte and token budgets) and `seed: Option<i64>`.

## [0.4.2]

### Fixed
- Fixed macOS (`aarch64-apple-darwin`) Bash 3.2 empty-array expansion under `set -u` in `.github/workflows/release.yml`.

## [0.4.1]

### Changed
- Pinned `Dockerfile` base images (`rust:1.88-bookworm` and `gcr.io/distroless/cc-debian12:nonroot`) to immutable multi-arch `@sha256` digests.
- Pinned all third-party GitHub Actions across `ci.yml`, `release.yml`, and `verify-fips-build.yml` to verified 40-character commit SHAs.
- Removed unused `hex` (`ballast-core`) and `tokio-stream` (`ballast-proxy`) dependencies.

### Fixed
- Resolved Rust 1.88 MSRV (`clippy::similar_names`) and Rust 1.100 (`clippy::assert_is_empty`) Clippy diagnostics across the workspace.

## [0.4.0]

### Added
- **`ballast-gpu-collector` (`crates/ballast-gpu-collector`):**
  - Reference `#![forbid(unsafe_code)]` Linux GPU Confidential Computing attestation collector serving `GpuAttestRequestV1` -> `GpuAttestBatchResponseV1` over `0o600` Unix domain sockets (`<socket-dir>/gpu-attest.sock`).
  - `SO_PEERCRED` same-UID enforcement, `0o700` socket directory validation, exclusive non-blocking `flock` lockfile (`.gpu-attest.lock`), stale-socket cleanup, and asymmetric newline-framed parsing with `4.5s` per-connection deadline.
  - Pluggable `GpuSpdmTransport` trait and production `CommandBridgeTransport` enforcing `openat` component traversal, mandatory `--helper-sha256` verification, sanitized environment (`env_clear()`, fixed `PATH`, denied `LD_*`/`DYLD_*`/`PYTHON*`/`BALLAST_*`/`OAGS_*`), `/proc/self/fd/<fd>` execution on Linux, and `SIGTERM` -> `SIGKILL` process-group cleanup before reaping.
- **Opt-In Local Backend Supervision (`ballast serve --spawn-bin`):**
  - Added `--spawn-bin`, `--spawn-arg`, `--spawn-env`, and `--spawn-ready-timeout-secs` on `ServeArgs` strictly for `--assurance-tier sovereign-local` (rejected fail-closed on `confidential-cpu` and `confidential-gpu`).
  - Deterministic placeholder expansion (`{BALLAST_UPSTREAM_UDS}`, `{BALLAST_UPSTREAM_LOOPBACK}`, `{BALLAST_WEIGHTS_DIR}`), `openat` binary validation, `umask(0o077)` + `0o600` socket tightening, interruptible readiness probing (`GET /v1/models`), `tokio::task::JoinSet` graceful TLS connection drain, deterministic RAM weight wiping, and fail-closed process-group teardown on unexpected child exit or signal.
- **Shared Core & Proxy Contracts:**
  - `ballast_core::endpoint::{EndpointError::SocketNotFound, validate_endpoint_pre_spawn}`.
  - `ballast_crypto::sha256_reader` streaming digest helper.
  - `ballast_proxy::PendingProxyState` typestate and `ProxyState::{wait_pending_receipts, wipe_ram_weights}`.
- **OSS Launch Documentation, Examples & Release Pipeline:**
  - Added `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `docs/architecture.md`, and backend guides (`docs/backends/{vllm,sglang,mlx,llamacpp}.md`).
  - Added systemd deployment examples in `examples/sovereign-local/` and `examples/confidential-gpu/` (including `tee-policy.example.json`).
  - Added multi-stage non-root `Dockerfile` and `.github/workflows/release.yml` (gate, multi-target + FIPS builds, CycloneDX SBOM, `SHA256SUMS`, Cosign keyless OIDC signing, SLSA build provenance).
  - Added MSRV `1.88.0` CI job in `.github/workflows/ci.yml`.

### Changed
- Bumped workspace version to `0.4.0` and updated MSRV (`rust-version`) to `1.88`.

## [0.3.0]

### Added
- **Multi-Endpoint Inference & Route-Bound HPKE AAD:**
  - Added `POST /v1/completions` (`CompletionRequestV1`) and opt-in `POST /v1/embeddings` (`EmbeddingRequestV1`, gated behind `--enable-embeddings` and returning `501` when disabled).
  - Added `HPKE_REQUEST_AAD_V2_DOMAIN` (`ballast:hpke:req:v2\0`) binding `endpoint_path` on `/v1/completions` and `/v1/embeddings`.
- **End-to-End HPKE SSE Streaming:**
  - Added `HpkeStreamChunkV1` (`ballast.hpke.stream.v1`, `event: hpke_chunk`), `HPKE_STREAM_INFO_V1`, `HPKE_STREAM_CHUNK_AAD_DOMAIN`, `X-Ballast-HPKE-Stream`, and `X-Ballast-HPKE-Response-Enc`.
  - Added 64-byte SSE comment padding on non-final stream frames and incremental `response_envelope_sha256` transcript digesting (`HPKE_STREAM_DIGEST_DOMAIN`).
- **Verifying CLI Inference Client (`ballast request` & `ballast chat`):**
  - Added `ballast request --endpoint <chat|completions|embeddings>` and `ballast chat` performing remote attestation verification, SPKI-pinned TLS 1.3 transport, HPKE request/response encryption (single-shot and streaming), and OAGS receipt signature verification before emitting output.

## [0.2.0]

### Added
- **Attested KMS Weight-Key Release:**
  - Added `WeightVerificationMode::KmsBootstrapPinned`, `KmsChallengeResponseV1`, `WeightKeyReleaseRequestV1`, and `WeightKeyReleaseResponseV1`.
  - Integrated `HttpAttestedKeyProvider` (`GET /v1/kms/challenge` + `POST /v1/kms/release`) over SPKI-pinned TLS 1.3 with HPKE-sealed DEK unwrapping (`--weight-kms-url`, `--weight-kms-ca-cert`, `--weight-kms-pin-spki`).
- **Multi-GPU & Intel PCS Verification:**
  - Added `GpuAttestBatchResponseV1` and `build_gpu_binding_multi_input` supporting 1–16 GPUs per `confidential-gpu` bundle.
  - Added offline signed Intel PCS `TCBInfo` v3 (`--intel-tcb-info-json`) and `QEIdentity` v2 (`--intel-qe-identity-json`, `--intel-tcb-signing-chain-pem`) verification for TDX.
- **Content-Free OIPS & Durable OAGS Exporters:**
  - Added durable fsynced JSONL receipt logging (`--receipt-log-dir`) and non-blocking TLS 1.3 exporters (`--oips-export-url`, `--oags-receipt-export-url`).

## [0.1.0]

### Added
- **Core Assurance & Schema Foundation:**
  - Initialized Apache-2.0 workspace (`ballast-core`, `ballast-crypto`, `ballast-attest`, `ballast-proxy`, `ballast`) with `#![forbid(unsafe_code)]` and strict lints.
  - Implemented 3-tier honest assurance profiles (`sovereign-local`, `confidential-cpu`, `confidential-gpu`), fail-closed startup guardrails, `disable_core_dumps()`, zeroized secrets, and strict duplicate-key-rejecting JSON parsing.
- **TLS 1.3 Perimeter, Weight Integrity & OAGS Enforcement:**
  - Implemented FIPS 140-3 capable TLS 1.3 server (`rustls` + `aws-lc-rs`), streaming weight SHA-256 verification (`verify-weights`), `BLSTW01` AES-256-GCM weight sealing (`seal-weights`) and `ramfs` unsealing.
  - Implemented Ed25519 `OagsInferenceGrantV1` verification, atomic token budget ledger, hash-chained `InferenceReceiptV1` generation and verification (`verify-receipt`, `keygen`), and backend cache isolation (`vllm`, `sglang`, `mlx`, `llama-cpp`).
  - Implemented allowlisted `POST /v1/chat/completions`, `GET /v1/models`, `GET /healthz`, `GET /v1/oips/signal`, and `GET /.well-known/attestation` over `0o600` UDS or opted-in loopback TCP.
- **Hardware TEE Attestation & HPKE:**
  - Added Linux `configfs-tsm` AMD SEV-SNP and Intel TDX quote collection, v2 `report_data` transcript binding, RFC 9180 HPKE single-shot envelopes (`HpkeRequestEnvelopeV1` / `HpkeResponseEnvelopeV1`), and bounded replay cache.
  - Added `confidential-gpu` DMTF SPDM 1.2 verification, v3 dual CPU+GPU `report_data` chaining (`sev-snp-h100`, `tdx-h100`, `sev-snp-b200`, `tdx-b200`), offline vendor PKI/CRL validation, and fail-closed `TeePolicy`.
