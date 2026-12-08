# Spec 01 — Phase 1: Sovereign-Local MVP & Shared FIPS/Crypto Foundation

- **Status:** Specification (`v0.1.0-dev`)
- **Branch:** `dev`
- **Scope:** Tier C1 (`sovereign-local`), shared FIPS 140-3 TLS 1.3 + crypto foundation, attestation wire contract & provider traits, OpenAI-compatible UDS/loopback proxy perimeter, fail-closed OAGS grant/receipt enforcement, content-free OIPS locality signals, CLI subcommands, and FIPS/SBOM CI.
- **Explicit Phase 1 Boundaries & Non-Goals (Deferred to Phase 2+):**
  - Live Linux `configfs-tsm` SEV-SNP/TDX quote verification and NVIDIA/AMD GPU CC attestation (`confidential-cpu` and `confidential-gpu` fail closed at startup in Phase 1).
  - Supervised process isolation and RAM-only attested weight unsealing: in Phase 1 `sovereign-local`, Ballast hashes the local weight directory at startup, verifies `--model-id` is served by the configured upstream via `GET /v1/models`, and connects to an operator-managed local backend. Preventing a privileged host user from modifying weights after boot or binding an external backend to `0.0.0.0` requires Phase 2 TEE/microVM confinement; Phase 1 honestly declares `assurance_tier: "sovereign-local"` and `hardware_tee: "none"`.
  - Live HPKE request/response proxy decryption: RFC 9180 HPKE primitives are built and tested in `ballast-crypto` for Phase 2 readiness, while proxy wire decryption remains inactive and `hpke_public_key_base64` is `null` in Phase 1 attestation bundles.
  - External `Bowline`, `task-runtime`, or `ne-control-plane` network integrations.

---

## 1. Hard Trust Boundaries & Invariants

1. **Zero Python on the Network (UDS-First):** Upstream `vLLM`, `SGLang`, `MLX`, and `llama.cpp` processes are reachable exclusively over verified `0o600` Unix domain sockets (`UnixSocket`) or explicitly opted-in loopback-only TCP (`127.0.0.1` / `::1`).
   - `UnixSocket` requires: parent directory owned by effective UID (`euid`) with mode `0o700`, non-symlink socket (`symlink_metadata`), socket owned by `euid` with mode `0o600`, re-checked on every connect (plus peer UID == `euid` via `SO_PEERCRED` / `LOCAL_PEERCRED` where supported).
   - `LoopbackTcp` is **prohibited** in confidential tiers and requires explicit `--allow-loopback-upstream` on `sovereign-local`. Wildcard (`0.0.0.0`, `::`), non-loopback, and IPv4-mapped non-loopback addresses fail closed. Operators opting into loopback TCP are responsible for binding the local backend exclusively to loopback.
2. **Zero Content Leakage:** Prompt bodies, response bodies, raw bearer/API keys, `X-OAGS-Grant` headers, and raw upstream error bodies (including mid-stream SSE error events) are never logged or included in metrics, OIPS signals, or OAGS receipts. Sensitive buffers (keys, derived subkeys, grants, `SecretBytes`/`SecretString`, bounded request/response byte buffers) implement `Zeroize` + `ZeroizeOnDrop` with redacted `Debug` output.
3. **Honest Assurance & Crate-Sealed Evidence:** `sovereign-local` always declares `assurance_tier: "sovereign-local"` and `hardware_tee: "none"`. Crate-sealed evidence tokens (`VerifiedFips` in `ballast-crypto` from `rustls::ServerConfig::fips()`, `VerifiedWeights` in `ballast-crypto`, and `VerifiedTee` in `ballast-attest`) are required by `ballast` startup wiring so CLI flags cannot forge FIPS, weight, or TEE status. Confidential tiers fail closed in Phase 1.
4. **Always-On OAGS Authority:** `ballast serve` always enforces signed `OagsInferenceGrantV1` headers (no disabled-grant bypass on network listeners). Operators/tests generate local Ed25519 issuer keys with `ballast keygen` for standalone/air-gapped use.
5. **Strict OIPS / OAGS Separation:** `OIPS` signals are strictly content-free and advisory; `OAGS` grants and Ed25519-signed `InferenceReceiptV1` records govern authority and offline auditability.
6. **Rust Safety Workspace-Wide:** Add to root `Cargo.toml` in Wave 0: `unsafe_code = "forbid"`, `clippy::all = "deny"`, `clippy::pedantic = "warn"`, `unwrap_used = "deny"`, `expect_used = "deny"`, `panic = "deny"`, `arithmetic_side_effects = "deny"`, `indexing_slicing = "deny"`, `cast_possible_truncation = "deny"`. Every crate inherits `[lints] workspace = true`.

---

## 2. Crate Boundaries & Dependency Graph

```text
crates/
  ballast-core/      Zero-async core: AssuranceTier, GuardrailConfig & startup validation,
                     zeroized secret wrappers, versioned wire schemas, strict JSON helpers,
                     backend capability table, endpoint validation
  ballast-crypto/    rustls TLS 1.3 (aws-lc-rs + optional `fips` feature), VerifiedFips token
                     from ServerConfig::fips(), SPKI SHA-256, streaming SHA-256 canonical weight
                     manifest verifier (VerifiedWeights), Ed25519 signer/verifier, HKDF-SHA256
                     subkey derivation, HMAC-SHA-256 cache_salt & prefix-block digest helpers,
                     RFC 9180 HPKE primitives
  ballast-attest/    AttestationProvider trait, VerifiedTee token, SovereignLocalProvider
                     (`hardware_tee: "none"`), Phase 2 fail-closed TEE stubs, bounded-concurrency
                     `GET /.well-known/attestation`
  ballast-proxy/     axum/hyper TLS 1.3 OpenAI-compatible perimeter, hardened UDS/loopback client,
                     strict allowlisted request/response codecs, sticky content-log redaction,
                     backend cache isolation, monotonic-clock fail-closed OAGS grant ledger,
                     SSE sanitizer & hash-chained receipt emitter, authenticated OIPS signal
  ballast/           CLI binary (`info`, `keygen`, `serve`, `verify-weights`, `verify-receipt`, `attest`)
```

**Acyclic Dependencies:**
- `ballast-core` → `serde`, `serde_json`, `thiserror`, `zeroize`, `base64`, `hex`
- `ballast-crypto` → `ballast-core`, `rustls`, `aws-lc-rs`, `x509-parser`
- `ballast-attest` → `ballast-core`, `ballast-crypto`, `axum`, `tokio`
- `ballast-proxy` → `ballast-core`, `ballast-crypto`, `ballast-attest`, `axum`, `hyper`, `hyper-util`, `tokio-rustls`, `tracing`
- `ballast` → all workspace crates + `clap`, `tokio`

---

## 3. Wire Schemas & Signing Rules

All integer counts/timestamps are `u64` validated `<= (1u64 << 53)` (JSON-safe integer). Duplicate JSON object keys are rejected before deserialization on all signed/inbound contracts. Ed25519 verification via `aws-lc-rs` enforces fixed 32-byte keys, 64-byte signatures, and canonical `S` encoding.

### 3.1 `AttestationBundleV1` (`GET /.well-known/attestation?nonce=<lowercase-hex>`)

```json
{
  "schema_version": "ballast.attestation.v1",
  "assurance_tier": "sovereign-local",
  "hardware_tee": "none",
  "fips_mode": false,
  "weight_verification": "pinned-local-dir",
  "model_id": "meta-llama-3-8b",
  "image_digest": null,
  "model_manifest_sha256": "<64-lowercase-hex>",
  "tls_spki_sha256": "<64-lowercase-hex>",
  "hpke_public_key_base64": null,
  "receipt_verifying_key_base64": "<base64-32-byte-ed25519-pub>",
  "nonce": "<32-to-128-lowercase-hex>",
  "issued_at_unix": 1765200000,
  "tee_quote_base64": null,
  "signature_base64": "<base64-64-byte-ed25519-sig>"
}
```

- **Nonce rules:** Query param `nonce` is mandatory, **lowercase hex only**, 32–128 chars (16–64 decoded bytes). Raw query string capped at 256 bytes before parsing. Missing/malformed returns `400 Bad Request`.
- **Signing bytes:** `b"ballast:attestation:v1\0" || canonical_json_of_bundle_without_signature` (exact struct field order, compact UTF-8 JSON, no floats, integers `<= 2^53`).
- **Client verification (`ballast attest`):** MUST use `https://` only, validate TLS chain/hostname, compare live peer leaf certificate DER `SubjectPublicKeyInfo` SHA-256 against `bundle.tls_spki_sha256`, enforce optional `--pin-spki`, verify `bundle.nonce` equals the freshly generated 32-byte client challenge, and verify `bundle.signature_base64` over the signing bytes using `bundle.receipt_verifying_key_base64`.
- **Concurrency & caching:** Bounded `tokio::sync::Semaphore` (default 16) returning `503` + `Retry-After: 1` when saturated; response always sets `Cache-Control: no-store`.
- **Phase 1 honest nulls:** `hpke_public_key_base64: null`, `image_digest: null`, `tee_quote_base64: null`.

### 3.2 `OagsInferenceGrantV1` (Header `X-OAGS-Grant: <b64url(raw_json)>.<b64url(ed25519_sig)>`)

Envelope format avoids re-canonicalization ambiguity with external OAGS issuers. Header size capped at 8 KiB. Raw JSON payload (`#[serde(deny_unknown_fields)]`, duplicate keys rejected):

```json
{
  "schema_version": "oags.inference-grant.v1",
  "grant_id": "grt_01J...",
  "tenant_id": "tenant-alpha",
  "issuer_id": "oags-issuer-1",
  "audience": "<64-lowercase-hex-instance-receipt-key-sha256>",
  "allowed_models": ["meta-llama-3-8b"],
  "min_assurance_tier": "sovereign-local",
  "max_prompt_tokens": 4096,
  "max_completion_tokens": 1024,
  "max_total_tokens_budget": 100000,
  "not_before_unix": 1765190000,
  "expires_at_unix": 1765203600
}
```

- **Monotonic effective time:** The proxy maintains an `AtomicU64` `max_seen_unix` initialized at boot (`process_start_unix`). Every check computes `effective_now = max(system_now, max_seen_unix)` and uses `effective_now` for **both** grant admission and ledger eviction, preventing wall-clock rollbacks from reopening spent/evicted grants.
- **Fail-closed verification order:**
  1. Split envelope into two unpadded base64url segments; decode 64-byte Ed25519 signature and raw JSON payload bytes.
  2. Parse strictly (`deny_unknown_fields`, reject duplicate keys, integers `<= 2^53`, `tenant_id` 1–128 ASCII `[a-zA-Z0-9._-]`), match `issuer_id` to configured trusted issuer Ed25519 public key, verify signature over `b"ballast:oags:inference-grant:v1\0" || raw_json_bytes`.
  3. Verify `audience == instance_receipt_key_sha256` (binds grant to this boot's ephemeral keypair; restarts automatically invalidate prior-boot grants).
  4. Verify `not_before_unix < expires_at_unix`, `(expires_at_unix - not_before_unix) <= max_grant_ttl_secs` (default 86400), and `effective_now` within `[not_before_unix.saturating_sub(30), expires_at_unix.saturating_add(30)]`.
  5. *(Inference routes only — `GET /v1/oips/signal` and `GET /v1/models` stop after Step 4 with zero budget reservation)*:
     - Acquire `max_concurrency` semaphore permit **after** Step 4 authentication (returning `429` + `Retry-After: 1` when saturated).
     - Verify requested `model == configured_model_id` and `model` is in `allowed_models`, and `instance_tier >= min_assurance_tier`.
  6. **Strict allowlisted request body & work bounding (`POST /v1/chat/completions`):**
     - Cap inbound HTTP body at `max_request_body_bytes` (default 1 MiB) with fixed header (5s) and body (15s) read deadlines.
     - Deserialize strictly with `#[serde(deny_unknown_fields)]` into `ChatCompletionRequestV1` allowing ONLY: `model: String`, `messages: Vec<ChatMessage>` (`role: "system" | "user" | "assistant"`, `content: String` — text-only in Phase 1, rejecting multimodal arrays/tools), `max_tokens: Option<u64>`, `max_completion_tokens: Option<u64>`, `temperature: Option<f64>`, `top_p: Option<f64>`, `stream: Option<bool>`, `stop: Option<Vec<String>>`, `cache_salt: Option<String>` (stripped). Rejects `n`, `best_of`, `n_predict`, `slot_id`, `logprobs`, and any unknown fields.
     - Strip `max_completion_tokens`; compute `effective_max_completion = min(requested.unwrap_or(grant.max_completion_tokens), grant.max_completion_tokens)` (reject `0`) and always inject `max_tokens = effective_max_completion`.
     - Conservative prompt upper bound: `prompt_upper_bound = total_message_bytes + messages.len() * template_overhead_per_message + template_overhead_fixed` (checked arithmetic; defaults 16 and 64, operator-configurable to match the configured chat template without embedding Python tokenizers). Reject if `prompt_upper_bound > grant.max_prompt_tokens`.
     - If `stream == Some(true)`: reject with `400 Bad Request` when `--receipt-log-dir` is enabled (durable fsynced receipts must commit before releasing buffered output); otherwise inject `stream_options: { "include_usage": true }`.
     - Atomically reserve `reserved = prompt_upper_bound.checked_add(effective_max_completion)` in the bounded in-memory ledger (max 100,000 entries, fail-closed when full) keyed by `(issuer_id, grant_id)` against `grant.max_total_tokens_budget`. Entries are retained until `effective_now > expires_at_unix + 30`.
  7. **Settlement rule:**
     - Pre-dispatch failure → refund `reserved`.
     - Post-dispatch with trusted upstream `usage` (`actual = prompt_tokens + completion_tokens`): if `actual <= reserved`, refund `reserved - actual`; if `actual > reserved`, record `actual` in the receipt and charge the excess `actual - reserved` against the grant ledger (`saturating_add` to spent, never hiding an overrun).
     - Post-dispatch with upstream error, client disconnect, or missing `usage` → **retain full `reserved` charge**.

### 3.3 `InferenceReceiptV1`

```json
{
  "schema_version": "oags.inference-receipt.v1",
  "seq": 1,
  "prev_receipt_sha256": null,
  "receipt_id": "rcp_01J...",
  "request_id": "req_01J...",
  "grant_id": "grt_01J...",
  "tenant_id_hmac": "<64-lowercase-hex>",
  "model_id": "meta-llama-3-8b",
  "weight_verification": "pinned-local-dir",
  "model_manifest_sha256": "<64-lowercase-hex>",
  "assurance_tier": "sovereign-local",
  "fips_mode": false,
  "reserved_tokens": 1536,
  "prompt_tokens": 128,
  "completion_tokens": 64,
  "outcome": "succeeded",
  "issued_at_unix": 1765200012,
  "signature_base64": "<base64-64-byte-ed25519-sig>"
}
```

- `outcome` enum: `"succeeded" | "upstream_error" | "client_aborted" | "budget_exhausted" | "usage_unknown"`.
- **Signing bytes:** `b"ballast:oags:inference-receipt:v1\0" || canonical_json_of_receipt_without_signature` (exact struct field order, compact UTF-8 JSON).
- **Hash chain:** `prev_receipt_sha256` is `SHA-256` (64 lowercase hex) over the exact compact UTF-8 JSON bytes of the previous signed `InferenceReceiptV1` (`null` for `seq == 1`).
- **Delivery & durable log:**
  - Non-streaming (`stream: false`): if `--receipt-log-dir` is set, open a per-boot file `<dir>/receipts-<boot_unix>-<key_prefix>.jsonl` (line 1 = boot `AttestationBundleV1`), append + `sync_data()` the receipt **before** sending the HTTP response (write failure returns `500` and withholds response); also attach base64url JSON in `X-OAGS-Receipt`.
  - Streaming (`stream: true`, permitted only when `--receipt-log-dir` is unset): omit `X-OAGS-Receipt` from initial headers and emit final SSE frame `event: oags_receipt\ndata: <json>\n\n`.
- **Offline verification:** `ballast verify-receipt --receipt <PATH> --pubkey <BASE64>` verifies strictly against `--pubkey` (receipt carries no embedded key).

### 3.4 `OipsLocalitySignalV1`

```json
{
  "schema_version": "oips.locality-signal.v1",
  "assurance_tier": "sovereign-local",
  "backend": "mlx",
  "model_id": "meta-llama-3-8b",
  "queue_depth": 2,
  "max_concurrency": 32,
  "prefix_block_digests": [],
  "observed_at_unix": 1765200012
}
```

- `GET /v1/oips/signal` requires a valid `OagsInferenceGrantV1` (Steps 1–4 only, zero budget reservation).
- In Phase 1, `prefix_block_digests` is **always empty (`[]`)** on both `GET /v1/oips/signal` and `X-OIPS-Locality` so no prompt-equality oracle exists across or within tenants. `ballast-crypto` still provides the HKDF-keyed `derive_prefix_block_digests` helper ready for future content-free placement integration.

---

## 4. Module-Level Design Highlights

### 4.1 `crates/ballast-crypto`
- **Key Hierarchy:** One 32-byte boot master secret (`ZeroizeOnDrop`) derives independent subkeys via HKDF-SHA256: `"ballast:key:cache-salt:v1"`, `"ballast:key:tenant-hmac:v1"`, `"ballast:key:oips-prefix:v1"`.
- **TLS 1.3 & FIPS 140-3:** `build_tls_server_config(cert_pem, key_pem, require_fips)` enforces TLS 1.3 only (`&[&rustls::version::TLS13]`) via `aws-lc-rs`, inspects **`ServerConfig::fips()`** on the built config, fails closed if `require_fips && !cfg.fips()`, and returns a crate-sealed `VerifiedFips` token + leaf certificate DER `tls_spki_sha256`. Non-FIPS macOS builds honestly report `fips_mode: false` and fail closed on `--require-fips`.
- **Canonical Streaming Weight Verifier (`verify_weights_path`):** Sorted relative UTF-8 POSIX paths, rejects ALL symlinks and non-regular files, rejects empty directories, streams 64 KiB chunks per file, folds `u32_be(path.len()) || path_bytes || u64_be(file_len) || raw_32_byte_sha256` into root `model_manifest_sha256`, and returns a crate-sealed `VerifiedWeights` token whose variant (`PinnedLocalDir` → `"pinned-local-dir"` or `MeasuredLocalDir` → `"measured-local-dir"`) directly populates `weight_verification` in both `AttestationBundleV1` and `InferenceReceiptV1` (honestly recording that `sovereign-local` measures the configured local directory at startup).
- **RFC 9180 HPKE (`hpke` module — Phase 2 ready):** Base mode (`0x00`), DHKEM(X25519, HKDF-SHA256) (`0x0020`), HKDF-SHA256 (`0x0001`), AES-256-GCM (`0x0002`) with `ZeroizeOnDrop` keys, versioned `info` (`"ballast:hpke:v1"`), AAD binding, single-use context enforcement, verified against the official CFRG RFC 9180 `test-vectors.json` vector for `(0x0020, 0x0001, 0x0002)`.

### 4.2 `crates/ballast-attest`
- `AttestationProvider` trait (`Send + Sync`), crate-sealed `VerifiedTee` token, `SovereignLocalProvider` (`"none"`), fail-closed `ConfigfsTsmStubProvider` & `GpuCcStubProvider`.
- `AttestationService`: computes `report_data = SHA-512(decoded_nonce || tls_spki_sha256 || model_manifest_sha256 || receipt_verifying_key)`, signs `AttestationBundleV1`, enforces concurrency semaphore + deadline.

### 4.3 `crates/ballast-proxy`
- **Allowlisted Routes:** `POST /v1/chat/completions`, `GET /v1/models`, `GET /healthz`, `GET /v1/oips/signal`, `GET /.well-known/attestation`. All other routes return `404`.
- **Backend Isolation Matrix:**
  - `vllm`: strips client `cache_salt`, injects server HMAC `cache_salt`.
  - `llama-cpp`: injects `cache_prompt: false`.
  - `sglang` / `mlx`: single-tenant process lock (rejects 2nd distinct `tenant_id` with `403`; operator must restart backend before switching tenants).
- **Allowlisted Headers & Sanitization:** Forwards only `Content-Type`, `Accept`, `X-Request-Id` inbound and `Content-Type`, `X-Request-Id` outbound. Replaces upstream HTTP `>= 400` with `{ "error": { "type": "upstream_error", "code": <status>, "request_id": "<id>" } }`. Bounded SSE frame parser (64 KiB/event) forwards only allowlisted OpenAI fields and replaces any upstream `error` or malformed frame with a fixed sanitized error event.

### 4.4 `crates/ballast` CLI & CI
- Subcommands: `info`, `keygen`, `verify-weights`, `verify-receipt`, `attest`, `serve`.
- CI: `.github/workflows/ci.yml` (Linux + macOS `fmt`/`clippy`/`test`) and `.github/workflows/verify-fips-build.yml` (Linux `--features fips`, `ServerConfig::fips() == true` test, CycloneDX SBOM, Cosign keyless signing on release tags).

---

## 5. Verification & Test Plan

| Layer | Required Tests |
|---|---|
| `ballast-core` | Schema round-trip, `deny_unknown_fields`, duplicate-key & `> 2^53` rejection; `AssuranceTier` `Ord` pin; `SecretBytes` `Debug` redaction; `BackendEndpoint` rejects `0.0.0.0`, non-loopback, non-`0o600` UDS, wrong owner, symlink socket, writable parent dir; `validate_startup` confidential tiers fail closed. |
| `ballast-crypto` | TLS 1.3-only rejects TLS 1.2; `ServerConfig::fips()` fails closed without `fips` feature and passes with `--features fips`; SPKI SHA-256 reference test; streaming weight verifier multi-file canonical order, rejects symlink/empty/mismatch; HKDF subkey separation; Ed25519 golden vectors + tamper rejection; CFRG RFC 9180 `(0x0020, 0x0001, 0x0002)` HPKE vector + AAD/reuse rejection. |
| `ballast-attest` | `GET /.well-known/attestation` signed bundle (`hardware_tee: "none"`, `hpke_public_key_base64: null`, `Cache-Control: no-store`); lowercase-hex nonce + 256-byte cap; semaphore `503`; Phase 2 TEE stubs fail closed. |
| `ballast-proxy` | End-to-end TLS 1.3 → proxy → `0o600` UDS (in `0o700` dir) & loopback mock; allowlisted `ChatCompletionRequestV1` rejects unknown fields (`n`, `n_predict`, multimodal arrays); OAGS budget concurrency race, overflow, mid-stream disconnect retains charge, monotonic-clock rollback after eviction still rejects replay, audience mismatch; durable `--receipt-log-dir` rejects `stream: true` and syncs before response; backend cache isolation (`vllm` `cache_salt`, `llama-cpp` `cache_prompt:false`, `mlx`/`sglang` 2nd-tenant `403`); log-canary test across prompt/response/500/mid-stream-SSE-error; `GET /v1/oips/signal` auth-only (zero budget) & empty `prefix_block_digests` privacy test. |
| `ballast` CLI & Workspace | `keygen`, `verify-weights`, `verify-receipt` (`--pubkey` only), `attest` (HTTPS-only, SPKI mismatch fails, tampered signature fails even when TLS/SPKI/nonce match); `serve --assurance-tier confidential-*` exits non-zero; workspace `cargo fmt`, `clippy -D warnings`, `cargo test`. |
