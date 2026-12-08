# Phase 5: Encrypted HPKE Streaming, Extended OpenAI Endpoints & Verifying Client

> **Status:** Pass 3 (Final — Locked after Dual Adversarial Review)
> **Target Release:** `v0.3.0`
> **Scope:** `ballast-core`, `ballast-crypto`, `ballast-proxy`, `ballast` CLI

## 1. Goals & Non-Goals

### Goals
1. **RFC 9180 HPKE Multi-Chunk Response Streaming (`ballast-crypto`):** Add an explicit, domain-separated streaming AEAD context (`HPKE_STREAM_INFO_V1`) with monotonic sequence nonces, internal AAD sequence/fin binding, distinct `Active`/`Completed`/`Failed` states, zeroization on drop/finish/error, and an incremental `HpkeStreamDigest` for receipt binding.
2. **Production SSE with Durable OAGS Receipts (`ballast-proxy`):** Remove the `receipt_log_enabled` restriction on plaintext SSE using async `finish_blocking` settlement and non-blocking `spawn_blocking` disconnect cleanup.
3. **End-to-End HPKE Streaming SSE (`ballast-proxy`):** Support `stream: true` inside `HpkeRequestEnvelopeV1` on `POST /v1/chat/completions` and `POST /v1/completions`, emitting authenticated encrypted SSE chunks (`event: hpke_chunk`) followed by a durable signed `InferenceReceiptV1` (`event: oags_receipt`) whose `response_envelope_sha256` binds the entire encrypted stream.
4. **Extended OpenAI-Compatible Endpoints (`ballast-proxy`):** Add `POST /v1/embeddings` (opt-in via `embeddings_enabled`, plaintext + HPKE) and `POST /v1/completions` (plaintext + SSE + HPKE single-shot + HPKE SSE) with strict allowlisted sanitization, conservative OAGS token reservation, `cache_salt` / `cache_prompt: false` / single-tenant isolation, OIPS locality signals, and zero content leakage.
5. **Verifying End-to-End CLI Client (`ballast request` / `ballast chat`):** Reuse `attest_client::fetch_and_verify_attestation_with_options` to verify `GET /.well-known/attestation`, connect via TLS 1.3 pinned to the attested `tls_spki_sha256`, send HPKE-encrypted requests (single-shot or streaming), verify full receipt bindings before releasing output, and keep all prompt/grant inputs off CLI argv.

### Non-Goals
- No changes to hardware attestation quote verification, vendor PKI, or Intel PCS (completed in Phases 3–4).
- No new external dependencies (`Cargo.lock` stays `--offline --locked`).
- No client-side streaming request bodies.
- No backend process supervision or Linux GPU CC collector daemon (deferred to Phase 6).
- Plaintext responses have no content commitment in `InferenceReceiptV1`; receipt verification in `--plaintext` mode proves signed server metadata (`request_id`, `grant_id`, `assurance_tier`, `model_manifest_sha256`, `weight_verification`, `outcome`) without committing to plaintext body bytes.

---

## 2. Cryptographic Design (`crates/ballast-crypto`)

### 2.1 Shared SHA-256 Helper (`crates/ballast-crypto/src/lib.rs`)
Export `pub fn sha256_hex(data: &[u8]) -> String` (using `aws_lc_rs::digest::digest(&SHA256, data)`) so `ballast-proxy` and `ballast` CLI share one audited FIPS-compatible SHA-256 helper.

### 2.2 Domain Separation & Constants (`crates/ballast-crypto/src/hpke.rs`)
Single-shot `SenderContext` / `RecipientContext` (`HPKE_INFO_V1 = b"ballast:hpke:v1"`) remain strictly single-use and unchanged.

Streaming responses use a distinct application `info`:
```rust
pub const HPKE_STREAM_INFO_V1: &[u8] = b"ballast:hpke:stream:v1";
/// Maximum total chunks per stream (0..MAX_HPKE_STREAM_CHUNKS).
/// Index MAX_HPKE_STREAM_CHUNKS - 1 is reserved exclusively for a terminal `fin = true` chunk.
pub const MAX_HPKE_STREAM_CHUNKS: u64 = 1_048_576;
```

### 2.3 `StreamSenderContext` & `StreamRecipientContext`
- Constructors (distinct from single-shot `key_schedule`, never weakening single-shot `used` guard):
  - `setup_base_stream_sender(recipient_public_key: &[u8]) -> Result<([u8; PUBLIC_KEY_LEN], StreamSenderContext)>`
  - `setup_base_stream_recipient(enc: &[u8], recipient: &RecipientSecretKey) -> Result<StreamRecipientContext>`
- Explicit stream lifecycle enum (cannot confuse authenticated completion with AEAD failure):
  ```rust
  #[derive(Debug, Clone, Copy, PartialEq, Eq)]
  pub enum StreamStatus {
      Active,
      Completed, // Authenticated `fin = true` chunk sealed/opened
      Failed,    // AEAD error, sequence error, or limit exhaustion; wiped
  }
  ```
- Internally wraps `StreamAeadContext { key: [u8; 32], base_nonce: [u8; 12], next_seq: u64, status: StreamStatus }` (neither `Clone`, `Copy`, nor public `Zeroize`).
- Nonce derivation follows RFC 9180 Section 5.2:
  - `nonce[0..4] = base_nonce[0..4]`
  - `nonce[4..12] = base_nonce[4..12] XOR seq.to_be_bytes()`
- Internal AAD suffixing (caller cannot drift `seq` or `fin` from the context):
  - Effective chunk AAD = `aad_prefix || seq.to_be_bytes() || u8::from(fin)`.
- Methods:
  - `StreamSenderContext::seal_chunk(&mut self, aad_prefix: &[u8], plaintext: &[u8], fin: bool) -> Result<(u64, Vec<u8>)>`
    - Fails with `CryptoError::HpkeStreamFinished` if `status != StreamStatus::Active`.
    - Reserves `seq == MAX_HPKE_STREAM_CHUNKS - 1` for `fin == true`: if `!fin && next_seq >= MAX_HPKE_STREAM_CHUNKS - 1`, fails with `CryptoError::HpkeStreamExhausted` (leaving the context `Active` so the caller can immediately seal a `fin = true` error chunk at the reserved slot; or if `next_seq >= MAX_HPKE_STREAM_CHUNKS`, wipes and marks `Failed`).
    - On any AEAD error, wipes `key` and `base_nonce` and sets `status = StreamStatus::Failed`.
    - On success, increments `next_seq`; if `fin == true`, wipes `key` and `base_nonce` and sets `status = StreamStatus::Completed`.
  - `StreamRecipientContext::open_chunk(&mut self, aad_prefix: &[u8], ciphertext: &[u8], fin: bool) -> Result<Zeroizing<Vec<u8>>>`
    - Fails with `CryptoError::HpkeStreamFinished` if `status != StreamStatus::Active`.
    - Fails with `CryptoError::HpkeStreamExhausted` (and wipes + marks `Failed`) if `next_seq >= MAX_HPKE_STREAM_CHUNKS` or (`!fin && next_seq >= MAX_HPKE_STREAM_CHUNKS - 1`).
    - Computes nonce and AAD internally from `self.next_seq` and `fin`.
    - On AEAD failure, wipes `key` and `base_nonce`, sets `status = StreamStatus::Failed`, and returns `CryptoError::HpkeOpen` (subsequent opens fail closed).
    - On success, increments `next_seq`; if `fin == true`, wipes `key` and `base_nonce` and sets `status = StreamStatus::Completed`.
  - `StreamRecipientContext::next_seq(&self) -> u64` and `status(&self) -> StreamStatus` (`is_completed()` returns `status == StreamStatus::Completed`).
- `Drop` wipes `key` and `base_nonce` and marks `Failed` if still `Active`; `Debug` outputs `[REDACTED]`.

### 2.4 Streaming Transcript Digest (`HpkeStreamDigest`)
Incremental SHA-256 over the encrypted stream without buffering ciphertext:
```text
SHA-256(
  b"ballast:hpke:stream:digest:v1\0" ||
  response_enc (32 bytes) ||
  for each chunk in sequence order (seq = 0, 1, ...):
    seq.to_be_bytes() (8 bytes) ||
    u8::from(fin) (1 byte) ||
    u32::try_from(ciphertext.len())?.to_be_bytes() (4 bytes) ||
    ciphertext
)
```
- `HpkeStreamDigest::new(response_enc: &[u8; 32]) -> Self`
- `HpkeStreamDigest::update(&mut self, seq: u64, fin: bool, ciphertext: &[u8]) -> Result<()>` (enforces monotonic `seq == expected_seq`, rejects updates after `fin == true` or `ciphertext.len() > u32::MAX`).
- `HpkeStreamDigest::finalize_hex(self) -> Result<String>` (fails if no `fin == true` chunk was recorded).

---

## 3. Wire Schemas & AAD (`crates/ballast-core/src/schema.rs`)

### 3.1 Existing Wire Names (Preserved Exactly)
- Request/response HPKE media type: `HPKE_MEDIA_TYPE = "application/vnd.ballast.hpke+json"`
- Receipt header: `x-oags-receipt`
- Request ID header: `x-request-id`
- Locality header: `x-oips-locality`
- Attestation bundle receipt key field: `receipt_verifying_key_base64`

### 3.2 Request AAD Endpoint Binding (`v1` Preserved, `v2` for New Routes)
- `POST /v1/chat/completions` retains `build_hpke_request_aad` (`b"ballast:hpke:req:v1\0"`) for backward compatibility with `v0.1`/`v0.2` clients.
- `POST /v1/completions` and `POST /v1/embeddings` use `build_hpke_request_aad_v2`:
  ```text
  b"ballast:hpke:req:v2\0" ||
  len_u32_be(endpoint_path) || endpoint_path ||   // "/v1/completions" or "/v1/embeddings"
  len_u32_be(request_id)    || request_id ||
  len_u32_be(grant_id)      || grant_id ||
  len_u32_be(tier_str)      || tier_str ||
  expires_at_unix.to_be_bytes() (8 bytes) ||
  len_u32_be(32)            || response_enc_pubkey (32 bytes)
  ```
  Changing the target route between `/v1/chat/completions`, `/v1/completions`, and `/v1/embeddings` fails AEAD authentication before replay admission or upstream work.

### 3.3 HPKE Stream Chunk Schema & AAD Prefix
```rust
pub const HPKE_STREAM_SCHEMA_VERSION: &str = "ballast.hpke.stream.v1";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct HpkeStreamChunkV1 {
    pub schema_version: String, // "ballast.hpke.stream.v1"
    pub seq: u64,
    pub fin: bool,
    pub ciphertext_base64: String,
}
```
Stream AAD prefix (`build_hpke_stream_aad_prefix`, computed once per stream, every field length-prefixed):
```text
b"ballast:hpke:stream:chunk:v1\0" ||
len_u32_be(request_id)  || request_id ||
len_u32_be(grant_id)    || grant_id ||
len_u32_be(tier_str)    || tier_str ||
len_u32_be(32)          || request_enc (32 bytes)
```
`StreamSenderContext::seal_chunk` and `StreamRecipientContext::open_chunk` internally append `seq.to_be_bytes() || u8::from(fin)`.

### 3.4 HPKE Streaming SSE Wire Format
When an HPKE request contains `"stream": true`:
- Status: `200 OK`
- Headers:
  - `content-type: text/event-stream`
  - `cache-control: no-store`
  - `x-request-id: <request_id>`
  - `x-ballast-hpke-stream: 1`
  - `x-ballast-hpke-response-enc: <standard base64 of 32-byte response_enc>` *(unauthenticated transport header; any modification causes AEAD open failure on chunk 0)*
  - `x-oips-locality: <base64url OipsLocalitySignalV1>`
- Body events:
  1. Zero or more non-final chunks (`fin: false`):
     `event: hpke_chunk\ndata: {"schema_version":"ballast.hpke.stream.v1","seq":0,"fin":false,"ciphertext_base64":"..."}\n\n`
     Plaintext is one sanitized SSE frame with an optional single leading WHATWG SSE comment line (`: <spaces>\n`) padding the plaintext to a 64-byte bucket (never exceeding `MAX_STREAM_PLAINTEXT_FRAME = 64 KiB`; no trailing comments).
  2. Exactly one terminal chunk (`fin: true`) **unpadded** (fixed length) and **queued together with** the receipt event only **after** `finish_blocking` succeeds:
     - Normal completion (`data: [DONE]`): plaintext is exact `b"data: [DONE]\n\n"`.
     - Upstream error / timeout / limit breach: plaintext is exact `b"event: error\ndata: {\"error\":{\"type\":\"upstream_error\"}}\n\n"` (fixed, content-free).
  3. Immediately following `fin: true`, exactly one receipt event:
     `event: oags_receipt\ndata: <InferenceReceiptV1 JSON>\n\n`
     - `receipt.response_envelope_sha256` equals `Some(HpkeStreamDigest::finalize_hex())` for every stream that sealed `fin: true` (both `Succeeded`/`UsageUnknown` and `UpstreamError`).
     - When `receipt_log_enabled == true`, `finish_blocking` persists and `fsync`s the receipt to the durable log before returning `Ok`; when `receipt_log_enabled == false`, `finish_blocking` settles the ledger and signs the receipt in memory before returning `Ok`. If `finish_blocking` fails, **neither** the `fin: true` chunk nor `event: oags_receipt` is sent; the stream closes without `fin`, causing the client to fail closed.

### 3.5 New Request Schemas (`ballast-core/src/schema.rs`)
All request schemas use `#[serde(deny_unknown_fields)]` with `parse_json_no_duplicate_keys`:
- **`EmbeddingRequestV1` (`POST /v1/embeddings`):**
  - `model: String`
  - `input: EmbeddingInput` (`Single(String)` or `Batch(Vec<String>)`; non-empty, `1..=128` items, total UTF-8 bytes `<= PromptLimits.max_prompt_bytes`)
  - `encoding_format: Option<String>` (allowlisted: `"float"` or `"base64"` only)
  - `dimensions: Option<u32>` (`1..=16_384`, and `input.len() * dimensions <= 262_144`)
- **`CompletionRequestV1` (`POST /v1/completions`):**
  - `model: String`
  - `prompt: CompletionPrompt` (`Single(String)` or `Batch(Vec<String>)`; non-empty, `1..=16` items, total UTF-8 bytes `<= PromptLimits.max_prompt_bytes`; if `stream == Some(true)`, `Batch` is rejected unless `len == 1`)
  - `max_tokens: Option<u32>` (clamped/validated against `grant.max_output_tokens`)
  - `stream: Option<bool>`
  - `stream_options: Option<StreamOptionsV1>` (`include_usage: Option<bool>`; proxy always forces `include_usage: true` upstream)
  - `temperature: Option<f64>` (`0.0..=2.0`, finite)
  - `top_p: Option<f64>` (`0.0..=1.0`, finite)
  - `stop: Option<StopSequence>` (`Single(String)` or `Batch(Vec<String>)`, max 4 sequences, `<= 64` bytes each)

---

## 4. Proxy Architecture (`crates/ballast-proxy`)

### 4.1 Exact HPKE Admission Order
On every HPKE route (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`):
1. Authenticate `X-OAGS-Grant` (`admit_grant`).
2. Read bounded outer body, parse `HpkeRequestEnvelopeV1`, check expiry window (`check_window`).
3. Decrypt request with route-appropriate AAD (`v1` for chat, `v2` for completions/embeddings) and enforce `max_request_body_bytes` on plaintext.
4. Parse decrypted request JSON (`parse_json_no_duplicate_keys`), determine `stream` flag, and construct the mode-specific response sender (`setup_base_sender` for non-stream, `setup_base_stream_sender` for stream) — this validates `response_enc_pubkey` including all-zero X25519 shared-secret rejection **before** replay admission or budget reservation.
5. Atomically claim `(request_enc, LedgerKey)` in `HpkeReplayCache` (rejecting duplicates with `409 Conflict` and full cache with `503 Service Unavailable`).
6. Validate model, tenant admissibility (`tenant_admissible`), and reserve `UsageLedger` budget.
7. Dispatch upstream.

### 4.2 Async Durable Settlement & Bounded Streaming (`router.rs`, `sse.rs`)
- Remove the `state.receipt_log_enabled` restriction on `stream: true`.
- `StreamState::close` is `async`:
  1. Takes both `settlement` and `_permit` out of `self` before awaiting so a concurrent drop during `await` cannot double-settle or release the concurrency permit early.
  2. For HPKE streams, seals the unpadded `fin: true` chunk and finalizes `HpkeStreamDigest`.
  3. Moves both `settlement` and `_permit` into `finish_blocking(...)` (`spawn_blocking` for `UsageLedger` settlement + durable receipt log append/`fsync` when `receipt_log_enabled` + OAGS exporter enqueue, dropping `_permit` only after settlement finishes).
  4. On `Ok(receipt)`, queues the `fin: true` chunk (if HPKE) and `event: oags_receipt` together into `self.pending`. On `Err(_)`, queues neither (for plaintext SSE, queues sanitized error event; for HPKE SSE, closes without `fin` so client fails closed).
- `StreamState::drop` (premature client disconnect):
  - Takes `settlement` and `_permit` from `self`.
  - If `settlement` is `Some(s)`: if `tokio::runtime::Handle::try_current()` succeeds, spawns `spawn_blocking(move || { drop(s); drop(_permit); })` so fsync never blocks the Tokio worker and the concurrency permit is held until settlement finishes; otherwise drops synchronously.
- Strict stream bounds:
  - `SseSanitizer::new(SseKind::Chat | SseKind::Completion)` strictly enforces endpoint-specific chunk shape (`delta` vs `text`), caps `choices.len() <= 1`, and enforces `MAX_STREAM_PLAINTEXT_FRAME = 64 * 1024` bytes on every sanitized output frame (`FrameTooLarge` on breach).
  - `MAX_STREAM_PLAINTEXT_BYTES = 16 * 1024 * 1024` (16 MiB) total sanitized plaintext per stream.
  - `MAX_STREAM_DURATION = Duration::from_secs(600)` absolute wall-clock deadline per stream (enforced alongside per-chunk `idle_timeout`).
  - On any bound breach, emit the `fin: true` sanitized error chunk (or plaintext error event), settle as `UpstreamError`, emit `oags_receipt`, and close.
  - `SseSanitizer::push_frames` yields individual `Zeroizing<Vec<u8>>` sanitized frames one at a time (backpressure-preserving) so HPKE streaming seals each frame cleanly without coalescing `[DONE]`.
  - If client requested `stream_options.include_usage == false`, proxy still sends `include_usage: true` upstream to obtain accurate usage for OAGS receipts, and strips usage-only frames (empty `choices`) from the client stream.

### 4.3 Extended Endpoints (`embeddings.rs`, `completions.rs`, `router.rs`, `config.rs`)
- Add `Endpoint { ChatCompletions, Completions, Embeddings }` to generalize upstream forwarding (`forward_upstream`) and sanitization.
- Add `embeddings_enabled: bool` to `ProxyConfig` (default `false`; enabled via `--enable-embeddings` in `ballast serve`). When `false`, `POST /v1/embeddings` returns `501 Not Implemented` (`endpoint_disabled`).
- **`POST /v1/embeddings`:**
  - Enforces `HpkeMode::Required`, `tenant_admissible`, `claim_tenant`, and `cache_prompt: false` isolation.
  - Rejects `stream: true` (unknown field).
  - Token reservation: `prompt_upper_bound = total_utf8_bytes + 16 + 4 * input.len()`, `output = 0`; rejects if `prompt_upper_bound > grant.max_prompt_tokens`.
  - Incremental response byte cap `MAX_EMBEDDING_RESPONSE_BYTES = 8 * 1024 * 1024` (8 MiB) enforced in `collect_limited` before JSON parsing.
  - Response sanitizer validates: `object == "list"`, `data.len() == input.len()`, unique `index` covering `0..input.len()`, finite `f64` floats with `vec.len() == dimensions` when `dimensions` was requested (or valid base64 with `decoded.len() % 4 == 0` and `decoded.len() / 4 == dimensions` when requested), `embedding_usage_from` (`completion_tokens = 0`), and aggregate float count across all vectors (including `decoded.len() / 4` for base64) `<= 262_144`.
- **`POST /v1/completions`:**
  - Enforces `HpkeMode::Required`, `tenant_admissible`, `claim_tenant`, HMAC-SHA-256 `cache_salt` injection, `cache_prompt: false`, and `stream_options.include_usage = true` on streaming.
  - Token reservation: `Σ prompt_bound(i) + prompt_count * effective_max_tokens` (checked arithmetic; rejects if `prompt_bound > grant.max_prompt_tokens`).
  - Supports plaintext, plaintext SSE, HPKE single-shot, and HPKE SSE.
  - Non-streaming response sanitizer allows only `id`, `object`, `created`, `model`, `choices` (`[{ "index", "text", "finish_reason" }]`), `usage`.

---

## 5. Verifying End-to-End CLI Client (`crates/ballast`)

### 5.1 Shared Pinned TLS 1.3 Connector (`attest_client.rs`)
Extract `connect_pinned(url, roots, spki_pin_sha256, timeout)` from `fetch_and_verify_attestation_with_options`:
- TLS 1.3 only, `Resumption::disabled()`, no 0-RTT early data, certificate-chain + hostname validation against `roots`, plus constant-time leaf SPKI SHA-256 pin check (`ballast_crypto::constant_time_eq`) before any HTTP bytes are sent.
- Rejects non-`https://` URLs and disables HTTP redirects (`3xx` treated as error).

### 5.2 CLI Subcommands (`ballast request` / `ballast chat`)
- `ballast request`:
  - `--url <https://host:port>` (HTTPS-only)
  - `--endpoint <chat|completions|embeddings>` (default `chat`)
  - `--model <id>` (required)
  - Input sources (mutually exclusive; **no raw prompt/system strings on argv** to prevent `ps`/history leakage):
    - `--prompt-file <path>` (UTF-8 text file; wrapped into user message for `chat`, `prompt` for `completions`, `input` for `embeddings`)
    - `--system-file <path>` (optional system prompt file for `chat`)
    - `--prompt-stdin` (reads bounded UTF-8 prompt from stdin)
    - `--body-file <path>` (raw OpenAI JSON request file)
  - `--max-tokens <u32>`
  - `--stream` (valid for `chat` and `completions`; rejected for `embeddings`)
  - `--grant-file <path>` (or `BALLAST_OAGS_GRANT` env; **no raw grant token on argv**)
  - `--plaintext` (explicit opt-in; permitted **only** when verified `bundle.assurance_tier == SovereignLocal` and `>= --min-tier`; without `--plaintext`, a `sovereign-local` bundle lacking `hpke_public_key_base64` fails closed)
  - `--no-verify-receipt` (explicit opt-out; default is **mandatory receipt verification**)
  - All existing attestation verification flags from `ballast attest` (`--ca-cert`, `--pin-spki`, `--min-tier`, `--require-pki`, vendor roots/CRLs, Intel PCS flags, `--accept-unevaluated-revocation`, `--accept-unevaluated-tcb`, `--policy-file`, `--timeout-secs`).
- `ballast chat`: convenience alias for `ballast request --endpoint chat`.

### 5.3 Fail-Closed Execution & Verification Flow
1. Call `fetch_and_verify_attestation_with_options(...)` with a fresh 32-byte nonce.
2. Parse verified `bundle.tls_spki_sha256`, `bundle.hpke_public_key_base64`, `bundle.receipt_verifying_key_base64`, `bundle.assurance_tier`, `bundle.model_manifest_sha256`, `bundle.weight_verification`.
3. Open a fresh TLS 1.3 connection via `connect_pinned` pinned to `bundle.tls_spki_sha256`.
4. Generate `request_id` (`req_<32 random hex chars>` via `ballast_crypto::fill_random`).
5. Compute `expires_at_unix = now_unix + 60` (bounded within server `[now - 30, now + 300]` window; client clock skew beyond 30s fails closed with `envelope_expired`).
6. In HPKE mode (default):
   - Generate ephemeral `RecipientKeypair` (`ZeroizeOnDrop`) for response.
   - Build route-specific request AAD (`build_hpke_request_aad` for `/v1/chat/completions`, `build_hpke_request_aad_v2` for `/v1/completions` and `/v1/embeddings`).
   - Seal plaintext with `seal_once(..., HPKE_INFO_V1, &aad, &plaintext)` and POST `HpkeRequestEnvelopeV1` with `Content-Type: application/vnd.ballast.hpke+json` and `X-OAGS-Grant`.
7. Response handling (strictly keyed off the client's local `--stream` and HPKE mode; mode mismatch fails closed):
   - **HPKE single-shot:** Require `Content-Type: application/vnd.ballast.hpke+json`, parse `HpkeResponseEnvelopeV1`, open with `open_once`, compute `expected_digest = sha256_hex(response_enc || ciphertext)`, verify `x-oags-receipt` header against all bindings (below), then write verified decrypted JSON to stdout.
   - **HPKE streaming (`--stream`):** Require `Content-Type: text/event-stream`, `x-ballast-hpke-stream: 1`, and valid 32-byte `x-ballast-hpke-response-enc`. Read bounded SSE events (`MAX_CLIENT_SSE_EVENT_BYTES = 128 * 1024`, total buffered decrypted output `<= 16 MiB` in `Zeroizing<Vec<u8>>`). For each `event: hpke_chunk`, verify `chunk.seq == opener.next_seq()`, open with `opener.open_chunk(&aad_prefix, &ct, chunk.fin)`, update `HpkeStreamDigest`; strip any leading `: ...` padding comment lines from non-final chunks. Require `opener.is_completed()` (`fin == true`), verify terminal plaintext equals exact `b"data: [DONE]\n\n"` (not error event), require exactly one `event: oags_receipt` after `fin` and clean EOF with no trailing events, verify full receipt bindings including `response_envelope_sha256 == digest.finalize_hex()`, then write verified output to stdout (if any cap or check fails, write nothing to stdout and exit non-zero).
   - **Plaintext (`--plaintext`):** For single-shot, verify `x-oags-receipt` before writing stdout. For `--stream`, buffer SSE output in `Zeroizing<Vec<u8>>` up to 16 MiB until `data: [DONE]` followed by exactly one verified `event: oags_receipt` and clean EOF; if the 16 MiB cap is exceeded or verification fails, write nothing to stdout and exit non-zero.
8. **Mandatory Receipt Verification Checks (when not `--no-verify-receipt`):**
   - Ed25519 signature verifies under `bundle.receipt_verifying_key_base64`.
   - `receipt.request_id == sent_request_id`
   - `receipt.grant_id == grant.grant_id`
   - `receipt.assurance_tier == bundle.assurance_tier`
   - `receipt.model_manifest_sha256 == bundle.model_manifest_sha256`
   - `receipt.weight_verification == bundle.weight_verification`
   - `receipt.outcome` is `ReceiptOutcome::Succeeded` or `ReceiptOutcome::UsageUnknown` (any `UpstreamError`, `ClientAborted`, `BudgetExhausted`, or other error outcome writes nothing to stdout and exits non-zero).
   - In HPKE mode: `receipt.response_envelope_sha256.as_deref() == Some(expected_digest.as_str())`.

---

## 6. Security Invariants & Test Plan

### Security Invariants
- Zero prompt/response/grant/key logging across proxy logs, stderr, and CLI errors (`log_canary` extended to `/v1/embeddings`, `/v1/completions`, plaintext SSE with receipt log, and HPKE SSE).
- Zero `unsafe`, `unwrap`, `expect`, `panic`, `arithmetic_side_effects`, `indexing_slicing`, `cast_possible_truncation`.
- Zeroize covers all key material, HPKE plaintext request/response buffers, CLI decrypted output buffers, and transient sanitizer `serde_json::Value` trees (via a recursive `ZeroizingValue` drop guard zeroizing all owned `Value::String` payloads on both success and error paths).
- Single-shot `HPKE_INFO_V1` and streaming `HPKE_STREAM_INFO_V1` are domain-separated; route AAD `v1`/`v2` prevents cross-endpoint replay.

### Verification & Test Matrix
1. **`ballast-crypto`:** `StreamSenderContext`/`StreamRecipientContext` round-trip, out-of-order rejection, open-after-failed-open rejection, `fin` bit flip rejection, post-`fin` reuse rejection, `MAX_HPKE_STREAM_CHUNKS - 1` reserved terminal slot, cross-domain `HPKE_INFO_V1` vs `HPKE_STREAM_INFO_V1` rejection, `HpkeStreamDigest` determinism & missing-`fin` error, `sha256_hex`.
2. **`ballast-core`:** `build_hpke_request_aad_v2` golden vector, `build_hpke_stream_aad_prefix`, `HpkeStreamChunkV1`, `EmbeddingRequestV1`, `CompletionRequestV1` schema & bounds tests.
3. **`ballast-proxy`:**
   - Plaintext SSE with `receipt_log_enabled = true` (durable fsync + `oags_receipt` + OAGS exporter enqueue + `UsageUnknown` when upstream omits usage + client-abort `ClientAborted` settlement without blocking Tokio worker).
   - HPKE SSE on `/v1/chat/completions` and `/v1/completions` (full decrypt + `HpkeStreamDigest` == `receipt.response_envelope_sha256` + mid-stream upstream error emits `fin: true` error chunk + `UpstreamError` receipt + `finish_blocking` failure withholds `fin` and receipt + invalid response key consumes no replay slot).
   - `/v1/embeddings` (`embeddings_enabled` gate, plaintext + HPKE, byte-based token reservation, `completion_tokens = 0` settlement, batch/dimension/8 MiB cap, unique index & finite float validation).
   - `/v1/completions` (plaintext + SSE + HPKE single-shot + HPKE SSE, batch token reservation `Σ prompt + len * max_tokens`, `cache_salt` injection, cross-endpoint AAD rejection).
   - `log_canary` covering all new endpoints and streaming paths.
4. **`ballast` CLI:** Live TLS 1.3 E2E tests for `ballast request` / `ballast chat` (HPKE single-shot, HPKE `--stream`, plaintext on `sovereign-local`, `--plaintext` refusal on `confidential-cpu`, receipt binding/tamper/truncation rejection, client-server header pinning test).
5. **Workspace Gates:** `cargo fmt --all --check`, `cargo clippy --offline --locked --workspace --all-targets -- -D warnings`, `cargo clippy --offline --locked --workspace --features fips --all-targets -- -D warnings`, `cargo test --offline --locked --workspace`.
