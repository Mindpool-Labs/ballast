# Phase 7: Local Client Sidecar (`ballast client-proxy`) & Durable Ledger Rotation (`v0.9.0`)

**Target Release:** `v0.9.0`
**License:** Apache-2.0 (`SPDX-License-Identifier: Apache-2.0`)
**Workspace MSRV:** Rust `1.88`, `--offline --locked`, zero new external crates

---

## 1. Objective & Scope

Phase 7 removes two major adoption and production-uptime friction points in Ballast without weakening any cryptographic, attestation, or zero-content-logging invariant:

1. **Workstream A — Local Attested Client Sidecar (`ballast client-proxy`):**
   - A loopback-only (`127.0.0.1` / `::1`) local HTTP proxy inside the `ballast` CLI binary so **any unmodified OpenAI-compatible SDK** (`openai-python`, `openai-node`, LangGraph, PydanticAI, Go, Java, `curl`) can talk to a remote `confidential-cpu`, `confidential-gpu`, or `sovereign-local` Ballast server with full **remote attestation verification (PKI/CRL/`TeePolicy`), TLS 1.3 SPKI pinning, RFC 9180 HPKE request/response encryption & streaming decryption, `X-OAGS-Grant` injection, and Ed25519 receipt verification before release**—without reimplementing cryptography in application languages.
2. **Workstream B — Durable Receipt Ledger Segment Rotation & Multi-Segment Evidence:**
   - Bounded, hash-chained segment rotation for `ReceiptLog` in `ballast-proxy` so long-running GPU nodes never exceed `MAX_LEDGER_FILE_BYTES` (`64 MiB`) on a single JSONL file, paired with streaming multi-segment verification in `ballast-crypto` (`ballast verify-ledger`, `ballast export-evidence`, `ballast verify-evidence`).

### Explicit Non-Goals
- No non-loopback listener binding on `ballast client-proxy` (fail closed if `--listen` is not loopback).
- No unauthenticated local TCP access to `ballast client-proxy` (`--client-auth-token-file` is mandatory on every route except `GET /healthz`).
- No unverified live streaming pass-through (`--stream-live` is explicitly excluded; all routes buffer and verify `X-OAGS-Receipt` before releasing the first response byte to the SDK).
- No plaintext downgrade on `confidential-cpu` or `confidential-gpu` (HPKE remains mandatory).
- No client-side receipt audit log (`--receipt-audit-log` excluded; durable server-side JSONL ledgers and `ballast export-evidence` remain the authoritative verifiable audit trail).
- No caller-supplied grant passthrough (`--allow-caller-grant` excluded; each `client-proxy` instance uses one explicit grant source).
- No new wire schema version for receipt rotation or evidence bundles (reuses `AttestationBundleV1`, `InferenceReceiptV1`, and `EvidenceBundleV1`).
- No automatic deletion of rotated ledger segments (retention/archival stays under operator control).
- No new external Cargo dependencies.

---

## 2. Hard Invariants

1. **Workspace Lints:** Every crate inherits `[lints] workspace = true`: `unsafe_code = "forbid"`, `clippy::all = "deny"`, `unwrap_used = "deny"`, `expect_used = "deny"`, `panic = "deny"`, `arithmetic_side_effects = "deny"`, `indexing_slicing = "deny"`, `cast_possible_truncation = "deny"`.
2. **Zero Content Leakage:** `ballast client-proxy` never logs prompt bodies, response bodies, OAGS grant envelopes, client bearer tokens, or upstream error text. All sensitive request/response/grant/token/header buffers use `Zeroizing` / `SecretBytes` and drop promptly.
3. **Strict Receipt-Before-Release on Every Route:** On both non-streaming and streaming (`stream: true`) requests, `ballast client-proxy` MUST buffer the full bounded response (`<= 16 MiB`), verify all HPKE chunk sequences/AADs and terminal framing, and cryptographically verify `X-OAGS-Receipt` (Ed25519 signature, `request_id`, `grant_id`, `model_id`, `assurance_tier`, `outcome`) **before** writing the first response byte to the local SDK.
4. **Honest Attestation Cache & Single-Bundle Binding:** `ballast client-proxy` attests the remote server at startup (fail-closed) and caches the verified `AttestationBundleV1` until the earliest of `--attest-refresh-secs` (default `300s`, range `30..=900`), certificate validity expiry (`not_after`), or CRL/collateral freshness expiry. Each request captures one immutable cached bundle and binds its TLS SPKI pin, HPKE key, and receipt verifying key to that exact bundle.
5. **Poison-on-Error Ledger Durability:** Any write, fsync, or segment-rollover failure in `ReceiptLog` permanently poisons the log for the remainder of the boot so a sequence number is never reused or orphaned.

---

## 3. Workstream A — `ballast client-proxy` (`crates/ballast/src/client_proxy.rs`, `request_client.rs`, `commands.rs`, `main.rs`)

### 3.1 CLI Interface
Add subcommand `ballast client-proxy`:
- `--listen <SocketAddr>` (required; MUST satisfy `listen.ip().is_loopback()`, fail closed otherwise).
- `--upstream-url <https-url>` (required; strict `https://` origin with no userinfo, query, fragment, or subpath).
- `--client-auth-token-file <PathBuf>` (required; regular non-symlink `0o600` file owned by effective UID containing a 32–256 byte bearer token; local SDKs pass this as `api_key` / `Authorization: Bearer <token>`).
- `--grant-file <PathBuf>` (optional; regular non-symlink `0o600` file owned by effective UID containing one `X-OAGS-Grant` envelope; read once per request via `O_NOFOLLOW | O_NONBLOCK` + FD metadata validation so external grant rotators can refresh short-lived grants cleanly. When omitted, falls back to `BALLAST_OAGS_GRANT` read once at startup into `Zeroizing<String>`; fails closed if neither is configured).
- `--plaintext` (default `false`; permitted **only** when the verified server reports `sovereign-local`, rejected fail-closed on `confidential-cpu` and `confidential-gpu`).
- `--timeout-secs <u64>` (default `600`, range `1..=3600`, aligned with server `MAX_STREAM_DURATION`).
- `--attest-refresh-secs <u64>` (default `300`, range `30..=900`).
- `--max-concurrency <usize>` (default `32`, range `1..=256`).
- Flattened `AttestVerificationFlags` (`--ca-cert`, `--pin-spki`, `--require-hpke`, `--require-pki`, `--amd-ark-pem`, `--cpu-cert-chain-pem`, `--intel-root-pem`, `--gpu-root-pem`, `--crl-pem`, `--intel-tcb-info-json`, `--intel-qe-identity-json`, `--intel-tcb-signing-chain-pem`, `--policy-file`, `--accept-unevaluated-revocation`, `--accept-unevaluated-tcb`, `--min-tier`).

### 3.2 Allowlisted Local Routes & Forwarding Boundary
`ballast client-proxy` exposes strictly:
- `POST /v1/chat/completions` → `CliEndpoint::Chat` (`RequestAad::V1`)
- `POST /v1/completions` → `CliEndpoint::Completions` (`RequestAad::V2("/v1/completions")`)
- `POST /v1/embeddings` → `CliEndpoint::Embeddings` (`RequestAad::V2("/v1/embeddings")`)
- `POST /v1/responses` → `CliEndpoint::Responses` (`RequestAad::V2("/v1/responses")`)
- `GET /v1/models` → authenticated (`--client-auth-token-file`); returns `{ "object": "list", "data": [{ "id": attested.model_id, "object": "model" }] }` filtered by the active grant's `allowed_models` (empty list if grant does not authorize `attested.model_id`).
- `GET /healthz` → unauthenticated liveness check returning `200 OK` `{ "status": "ok" }` when the attestation cache is valid and fresh, else `503 Service Unavailable` `{ "status": "degraded" }` (exposes no model IDs, tiers, or keys without auth).
- Every other path/method returns `404 Not Found` (`{ "error": { "type": "not_found" } }`).

**Strict Local HTTP Boundary Checks (before reading body or loading grant):**
1. Reject HTTP `CONNECT`, absolute-form request targets (`http://...`), and conflicting `Host` / `:authority` headers (`400 Bad Request`).
2. Require exactly one `Host` header matching the bound listener authority (`127.0.0.1:<port>` or `[::1]:<port>` or `localhost:<port>`).
3. Reject any request carrying an `Origin` header (`403 Forbidden`) to prevent browser-driven SSRF/DNS-rebinding.
4. On all routes except `GET /healthz`: require exactly one `Authorization: Bearer <token>` header matching `--client-auth-token-file` in constant time (`401 Unauthorized`). Consume and never forward `Authorization`.
5. Reject caller-supplied `X-OAGS-Grant` headers (`400 Bad Request`) so grant provenance is unambiguous.
6. Construct outbound upstream URLs strictly from the validated `--upstream-url` origin + route enum path; disable redirects; emit only allowlisted outbound headers (`Host`, `Content-Type`, `X-OAGS-Grant`, `X-Request-Id`, `Connection: close`).

### 3.3 `request_client.rs` Refactoring & Request Execution
Split `request_client::execute_request_chunks` into two reusable, audited primitives (eliminating code duplication between CLI and `client-proxy`):
1. `attest_server(...) -> Result<VerifiedAttestationSession, RequestClientError>`: verifies TLS 1.3 + remote attestation + PKI/CRL/`TeePolicy`, enforces confidential-tier `--require-pki` and `--plaintext` policy, computes `audience_sha256` and cache expiry deadline (`min(refresh_ttl, cert/collateral deadline)`), and returns the immutable `VerifiedAttestationSession` (`bundle`, `tls_roots`, `server_hpke_pubkey`, `receipt_verifying_key`, `audience_sha256`, `expires_at`).
2. `dispatch_verified_request(session, endpoint, grant, request_plaintext, stream, timeout, verify_receipt: true) -> Result<VerifiedResponse, RequestClientError>`:
   - Checks locally that `grant.audience == session.audience_sha256`. Because a server restart reuses its PEM TLS keypair (same SPKI) while generating a new ephemeral boot receipt key, a local audience mismatch triggers **one** serialized re-attestation (`tokio::sync::Mutex`) and re-checks `grant.audience == refreshed.audience_sha256`; if it still mismatches, returns a fixed `503 Service Unavailable` `{ "error": { "type": "grant_audience_mismatch" } }` without sending any request bytes!
   - Checks `grant.min_assurance_tier <= session.bundle.assurance_tier` locally.
   - Connects over TLS 1.3 pinned to `session.bundle.tls_spki_sha256` (`connect_pinned`).
   - **Re-attestation & Retry Policy:** If `connect_pinned` fails with a TLS/SPKI mismatch **before** any request bytes are transmitted, serialize one cache refresh (`tokio::sync::Mutex`), re-check grant audience, and retry connect **at most once**. On any failure **after** request bytes are sent, invalidate the attestation cache and do **not** retry (preventing duplicate inference charges or replay errors).
   - **Light Local Pre-Parse:** Read local body (`15s` timeout, `MAX_CLIENT_REQUEST_BYTES = 4 MiB`, into `Zeroizing<Vec<u8>>`), parse via `parse_json_no_duplicate_keys::<Value>` inside `ZeroizingValue` only to extract `model: String` (for receipt verification) and `stream: bool` (defaults `false`; rejected on `Embeddings` and currently `Responses` until Phase 8), letting the Ballast server perform full authoritative schema validation so client and server validators never drift.
   - **Receipt Model Verification:** Extend `request_client::verify_receipt_checks` to verify `receipt.model_id == requested_model` (and `receipt.model_id == session.bundle.model_id` for single-model servers).
   - **Error Mapping for SDKs:** Pass known upstream `400`, `401`, `403`, `404`, `413`, `429`, `501`, `503` statuses through with fixed content-free JSON `{ "error": { "type": "<fixed_code>" } }`; map all other transport, TLS, HPKE, or receipt verification failures to `502 Bad Gateway` `{ "error": { "type": "upstream_verification_failed" } }`.
   - **Verified Response Release:** Only after receipt verification succeeds, return `200 OK` with `Content-Type: application/json` (or `text/event-stream; charset=utf-8` for buffered verified SSE), `Cache-Control: no-store`, `X-OAGS-Receipt: <base64>`, and `X-Request-Id: <id>`.

---

## 4. Workstream B — Durable Receipt Ledger Segment Rotation (`crates/ballast-proxy/src/{receipt.rs,config.rs,state.rs}`, `crates/ballast-crypto/src/{ledger.rs,evidence.rs}`)

### 4.1 Segment Naming, Startup Validation & Atomic Rollover
- **Segment 0:** `<dir>/receipts-<boot_unix>-<key_prefix>.jsonl` (100% backwards-compatible with existing single-file ledgers).
- **Rotated Segments (`segment_index >= 1`):** `<dir>/receipts-<boot_unix>-<key_prefix>.seg-<segment_index:06>.jsonl` (max `MAX_LEDGER_SEGMENTS = 10_000`).
- **Configuration (`ServeArgs` & `ProxyConfig`):**
  - `--receipt-segment-max-bytes <u64>` (optional; default `33_554_432` = `32 MiB`, valid range `1_048_576..=62_914_560` i.e. `1 MiB..=60 MiB`, strictly `< MAX_LEDGER_FILE_BYTES = 64 MiB`).
  - **Startup Bound Check:** `ReceiptLog::create` validates `segment_max_bytes >= (boot_bundle_json.len() + 1) + MAX_LEDGER_LINE_BYTES` (so every segment is guaranteed able to hold line 1 + at least one maximum-sized receipt).
- **Crash-Safe Atomic Rollover (`ReceiptLog::append_receipt`):**
  - Track `bytes_written: u64` and `receipts_in_segment: u64` on the active segment (resetting both on each rotation).
  - Before appending a receipt line of length `line_len`, if `bytes_written.saturating_add(line_len) > segment_max_bytes` AND `receipts_in_segment > 0`:
    1. Fsync the current segment (`sync_all()`).
    2. Compute `next_index = segment_index.checked_add(1)` (fail closed if `>= MAX_LEDGER_SEGMENTS`).
    3. Create a private sibling temp file `<dir>/.receipts-<boot_unix>-<key_prefix>.seg-<next_index:06>.tmp` via `O_WRONLY | O_CREATE | O_EXCL | O_NOFOLLOW | O_CLOEXEC`, mode `0o600`.
    4. Write **both** line 1 (`boot_bundle_json` + `\n`) AND the new receipt line (`receipt_json` + `\n`) to the temp file, and call `sync_all()`.
    5. Publish atomically without replacement via `std::fs::hard_link(&tmp_path, &final_path)` (fails if `final_path` already exists), remove `tmp_path`, and fsync `<dir>`.
    6. Swap `self.file` to the newly published descriptor, update `segment_index = next_index`, `bytes_written = boot_len + 1 + line_len`, `receipts_in_segment = 1`.
  - Because line 1 and the first receipt are written and synced **before** publishing `final_path`, a crash mid-rollover never leaves a partial or header-only published segment!
  - On **any** I/O error during rollover or append, clean up any temp file on best effort, set `self.poisoned = true`, and return `Err(ProxyError::ReceiptLog(...))`.

### 4.2 Multi-Segment Ledger & Evidence Verification (`crates/ballast-crypto/src/{ledger.rs,evidence.rs}`)
- **Multi-Segment Verifier (`verify_receipt_ledger_segments_with_checkpoint`):**
  - Accepts `&[&Path]` (`1..=MAX_LEDGER_SEGMENTS`), `pubkey_base64`, and `&LedgerCheckpoint`.
  - Opens each segment once (`O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, regular file, `<= MAX_LEDGER_FILE_BYTES`).
  - Segment 0 starts at `expected_seq = 1`, `expected_prev = None`, capturing exact raw line-1 bytes (`boot_line_bytes`) and verified `AttestationBundleV1`.
  - Each subsequent segment `k >= 1`:
    - MUST have line 1 **byte-for-byte identical** to segment 0's `boot_line_bytes` (guaranteeing identical boot identity, key, tier, and timestamp).
    - MUST contain `>= 1` receipt line (except that a boot-only segment is permitted ONLY when it is the sole segment 0 of an idle boot).
    - Continues `expected_seq` and `expected_prev` strictly from segment `k - 1` without resetting.
  - Evaluates `LedgerCheckpoint` (`expected_min_seq`, `expected_head_sha256`) against the final segment's `last_seq` and `head_sha256`.
  - **Honest Completeness Reporting:** When `checkpoint.expected_min_seq.is_none() && checkpoint.expected_head_sha256.is_none()`, verification proves a **valid prefix** only (truncation of trailing complete segments/lines is detectable only when an independently retained external checkpoint is supplied). Document this explicitly in CLI help and output docs.
- **Multi-Segment Evidence Contract (`evidence.rs` — zero schema break):**
  - Keep `EvidenceBundleV1` wire schema completely unchanged (`ledger_sha256: String` + `ledger_summary: EvidenceLedgerSummaryV1`).
  - Define `ledger_sha256` as the streaming SHA-256 over the ordered segment byte streams concatenated in order (`sha256(seg0 || seg1 || ... || segN)`). For a 1-segment ledger, this is byte-for-byte identical to existing `v0.7.0`/`v0.8.1` evidence bundles!
  - Add `export_evidence_bundle_segments(ledger_paths: &[&Path], pubkey_base64, checkpoint, out_path)` and `verify_evidence_bundle_segments(bundle_path, ledger_paths: &[&Path], expected_pubkey_base64, checkpoint)` (existing single-path functions delegate directly to these with `&[ledger_path]`).
- **CLI Integration (`crates/ballast/src/commands.rs`):**
  - Make `--ledger <PathBuf>` repeatable (ordered segment 0, segment 1, ...) on `ballast verify-ledger`, `ballast export-evidence`, and `ballast verify-evidence`.
  - Add `--receipt-segment-max-bytes <u64>` to `ballast serve`.

---

## 5. Module Scope

- **Workstream A (`client-proxy`):** `crates/ballast/src/client_proxy.rs` (new), `crates/ballast/src/request_client.rs`, `crates/ballast/src/commands.rs`, `crates/ballast/src/main.rs`.
- **Workstream B (Ledger Rotation & Multi-Segment Evidence):** `crates/ballast-proxy/src/{receipt.rs,config.rs,state.rs}`, `crates/ballast-crypto/src/{ledger.rs,evidence.rs}`.

---

## 6. Verification Plan
1. `cargo fmt --all --check`
2. `cargo clippy --workspace --all-targets -- -D warnings` (stable + MSRV `1.88.0`)
3. `cargo test --workspace` including:
   - `client-proxy`: loopback-only listen enforcement, mandatory `--client-auth-token-file` on all routes except `/healthz`, `Host`/`Origin`/absolute-URI/`CONNECT`/caller-`X-OAGS-Grant` rejection, grant-audience mismatch `503`, HPKE single-shot & buffered verified SSE round-trip, confidential-tier `--plaintext` refusal, pinned-TLS pre-send re-attestation retry once, post-send cache invalidation without retry, SDK status-code mapping, and `verify_receipt_checks` `model_id` check.
   - Ledger rotation & evidence: `ReceiptLog` atomic `.tmp` + `hard_link` rotation across 3+ segments, poisoned-on-rollover-failure test, startup `segment_max_bytes` lower-bound check, multi-segment `verify-ledger` + `export-evidence` + `verify-evidence` 3-segment round-trip, and fail-closed rejection on missing middle segment, removed final segment (with checkpoint), swapped segment order, forged segment-1 boot line, and leftover `.tmp` files.
