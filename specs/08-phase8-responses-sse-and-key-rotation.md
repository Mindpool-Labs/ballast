# Phase 8: `/v1/responses` Streaming SSE & Zero-Downtime Key Rotation (`v0.10.0`)

**Target Release:** `v0.10.0`
**License:** Apache-2.0 (`SPDX-License-Identifier: Apache-2.0`)
**Workspace MSRV:** Rust `1.88`, `--offline --locked`, zero new external crates

---

## 1. Objective & Scope

Phase 8 completes OpenAI Responses API streaming parity for modern agent frameworks and enables zero-downtime routine credential rotation without restarting GPU nodes:

1. **Workstream A — Streaming SSE Parity on `POST /v1/responses` (`SseKind::Responses`):**
   - Enables `stream: true` on `POST /v1/responses` for both plaintext (`sovereign-local`) and chunked HPKE streaming (`confidential-cpu`, `confidential-gpu`), supporting real OpenAI Responses SSE framing (`event: response.*` + `data: {...}`), enforcing strict output-slot identity binding, byte-equal tool argument verification, `require_tool_call` / `parallel_tool_calls` parity with non-streaming, and strict `usage` extraction for OAGS settlement.
   - Enables `--stream` on `ballast request --endpoint responses` and `ballast client-proxy` for `/v1/responses`.
2. **Workstream B — Zero-Downtime Credential & Key Rotation (`SIGHUP` Reload):**
   - **Multi-Key OAGS Issuer Keyring (`--oags-issuer-keys-file`):** Bounded JSON keyring supporting up to `8` active/retiring Ed25519 keys per `issuer_id` (up to `64` issuers) for zero-downtime issuer key rotation.
   - **Local Grant Revocation List (`--revoked-grants-file`):** Bounded JSON list of revoked `(issuer_id, grant_id)` pairs (up to `100_000` entries) atomically synchronized with admission and budget reservation.
   - **Same-Key TLS Certificate Renewal (`SIGHUP`):** Reloads leaf certificates renewed on the **same keypair** (`new_spki_sha256 == boot_spki_sha256` on **every** assurance tier) via a custom `rustls::server::ResolvesServerCert`, keeping `AttestationService` and `tls_spki_sha256` 100% immutable across the entire boot.

### Explicit Non-Goals
- **No TLS SPKI key rotation without a restart:** On **all** tiers (`sovereign-local`, `confidential-cpu`, `confidential-gpu`), `SIGHUP` TLS reload allows leaf certificate renewal only when `new_spki_sha256 == boot_spki_sha256`. Rotating the server TLS private key requires a clean process restart so `AttestationService` stays immutable and connection/attestation SPKI races are impossible by construction.
- **No Responses reasoning events:** `response.reasoning_summary_*` / `response.reasoning_*` events are out of scope for Phase 8 and rejected fail-closed.
- **No `kid` header/claim in `OagsInferenceGrantV1`:** Keeps `oags.inference-grant.v1` wire format completely unchanged.
- **No remote JWKS/HTTP polling** inside `ballast serve` (all credential/revocation files are local `0o600` files delivered by host/enclave secret management).
- **No server-side response persistence** (`previous_response_id` and `store: true` remain rejected fail-closed).

---

## 2. Hard Invariants

1. **Workspace Lints:** Every crate inherits `[lints] workspace = true` (`unsafe_code = "forbid"`, `clippy::all = "deny"`, `unwrap_used = "deny"`, `expect_used = "deny"`, `panic = "deny"`, `arithmetic_side_effects = "deny"`, `indexing_slicing = "deny"`, `cast_possible_truncation = "deny"`).
2. **Zero Content Leakage:** All Responses SSE frames, partial tool-argument accumulators, PEM buffers (`Zeroizing<Vec<u8>>`), and error paths zeroize on drop and emit only fixed static diagnostic codes on error.
3. **All-or-Nothing Atomic Reload Generation:** A `SIGHUP` reload reads and validates **all** configured inputs (TLS cert/key with SPKI equality, issuer keyring, and revocation list — treating a missing configured revocation file as an error) into one immutable `PolicyGeneration` before publishing anything. A failed reload publishes nothing, retains the last known-good generation (or pauses new admissions if `--fail-closed-on-reload-error` is enabled for emergency revocation workflows), and updates content-free Prometheus gauges/counters (`ballast_policy_generation`, `ballast_config_reloads_total{result="ok"|"error"}`, `ballast_admission_paused`).
4. **Atomic Revocation Check-to-Use Ordering:** Policy publication (`PolicySnapshot`), `admission_paused` updates, and budget reservation (`OagsLedger::reserve`) are ordered under a single shared coordination lock (`PolicyAndLedgerState`, or acquiring the shared policy/ledger coordination lock on publish, pause, and reserve). Every failed reload when `--fail-closed-on-reload-error` is set advances `policy_generation` and sets `admission_paused = true`. Every reservation checks `admission_paused` unconditionally (rejecting with `503` when paused) and, if `policy_generation` advanced since `admit_grant`, re-verifies issuer-key membership and revocation status before reserving budget—eliminating check-to-use races completely. Already-admitted in-flight streams finish cleanly without mid-stream termination.

---

## 3. Workstream A — `/v1/responses` Streaming SSE (`crates/ballast-proxy/src/{sse.rs,responses.rs,route.rs,stream.rs}`, `crates/ballast/src/request_client.rs`)

### 3.1 Planner & Route Wiring (`responses.rs`, `route.rs`)
- Allow `req.stream == Some(true)` in `plan_responses`; set `fields["stream"] = Value::Bool(stream)` and `fields["store"] = Value::Bool(false)`.
- `Shape::Responses { require_tool_call, allow_parallel_tool_calls }` returns `Some(SseKind::Responses { require_tool_call, allow_parallel_tool_calls })` from `Shape::sse_kind()`.
- Pass `expected_model` into `SseSanitizer::new` so Responses events validate `response.model == expected_model`.

### 3.2 Responses SSE Framing & Frame Bounds (`sse.rs`, `request_client.rs`)
- **Named `event:` Line Support:** In `SseSanitizer::process_frame`, when `kind` is `SseKind::Responses`:
  - Accept at most one `event: <name>` line per SSE frame (in addition to `data: <json>`).
  - Require `<name>` to equal the parsed JSON `data.type` string (reject mismatch or duplicate `event:` lines with `SseError::Malformed`).
  - Forward the sanitized frame as `event: <name>\ndata: <sanitized_json>\n\n` so official OpenAI SDK stream parsers work unmodified.
- **Uniform Large-Frame Cap for Responses SSE:**
  - Because SSE framing enforces the frame byte cap before JSON parsing (and `response.output_text.done` / `response.completed` repeat full output text), `SseKind::Responses` uses a uniform **`1 MiB` (`1_048_576` bytes)** inbound/outbound/HPKE frame cap on the server and **`2 MiB`** on the client across all Responses SSE frames (keeping `64 KiB` / `128 KiB` unchanged for `Chat` and `Completion`).
  - After parsing and byte-equality verification, strip repeated full text from intermediate `.done` events (`response.output_text.done`, `response.content_part.done`, `response.output_item.done`) so the 16 MiB total stream budget is not exhausted 5× faster by duplicate summaries.
- **Strict Allowlisted Event State Machine:**
  Allowlist **only** these 11 `type` values (rejecting any unknown `type`, `error`, or `response.failed` with `SseError::UpstreamErrorEvent` / `SseError::Malformed`):
  1. `response.created` / `response.in_progress`: validate `response.id`, `response.object == "response"`, `response.model == expected_model`, optional bounded `sequence_number`.
  2. `response.output_item.added`: require strictly sequential `output_index` (`0, 1, 2, ...`, `< 64`), bounded `item.id` (`<= 128` bytes), `sequence_number`:
     - `item.type == "message"` (`role == "assistant"`): registers an immutable `MessageSlot { item_id, parts: BTreeMap<u64, MessagePartSlot>, closed: false }`.
     - `item.type == "function_call"`: validates `item.name` in `allowed_tools`, valid non-empty `item.call_id` (`<= 128` bytes), enforces `registered_tool_calls <= 64`, and if `!allow_parallel_tool_calls && registered_tool_calls > 1` fails closed (`SseError::Malformed`). Registers an immutable `FunctionCallSlot { item_id, call_id, name, args_buf: Zeroizing<Vec<u8>>, args_frozen: false, closed: false }`.
  3. `response.content_part.added`: requires open `MessageSlot` at `output_index`, strictly sequential `content_index < 64`, `part.type == "output_text"`; initializes `MessagePartSlot { text_buf: Zeroizing<Vec<u8>>, text_frozen: false, closed: false }` and passes bounded `item_id`, `content_index`, `sequence_number`.
  4. `response.output_text.delta`: requires open `MessageSlot` and open, non-frozen `MessagePartSlot` at `(output_index, content_index)`; appends `delta.as_bytes()` to `part.text_buf`, enforces cumulative stream bytes (`MAX_STREAM_PLAINTEXT_BYTES = 16 MiB`), and passes bounded `item_id`, `output_index`, `content_index`, `sequence_number`.
  5. `response.output_text.done` & `response.content_part.done`: require matching `item_id`/`content_index` on the registered `MessageSlot`; **MUST verify byte equality** between the event's `text` and `part.text_buf`, freeze `part.text_frozen = true` on `output_text.done` (rejecting any later `output_text.delta` or duplicate `.done`), mark `part.closed = true` on `content_part.done`, and emit the sanitized completion marker with repeated full `text` stripped.
  6. `response.function_call_arguments.delta`: requires open `FunctionCallSlot` at `output_index` with matching `item_id` AND **`!slot.args_frozen`** (rejecting any delta after `arguments.done`!); appends `delta.as_bytes()` into `slot.args_buf` enforcing `slot.args_buf.len() <= MAX_TOOL_ARGUMENTS_BYTES` (`64 KiB`).
  7. `response.function_call_arguments.done`: requires open `FunctionCallSlot` at `output_index` with matching `item_id` AND **`!slot.args_frozen`** (rejecting duplicate `.done`!); **MUST verify `done.arguments.as_bytes() == slot.args_buf.as_slice()`**, parse via `parse_json_no_duplicate_keys::<Value>` inside `ZeroizingValue`, require `Value::Object` and nesting depth `<= 16`, and immediately set **`slot.args_frozen = true`** so no subsequent event can mutate `slot.args_buf`.
  8. `response.output_item.done`: requires open registered slot at `output_index` with matching `item_id`:
     - For `MessageSlot`: requires every registered content part to be closed and any included part text to be byte-equal to its frozen `part.text_buf`; marks `slot.closed = true` (stripped repeated text).
     - For `FunctionCallSlot`: requires `slot.args_frozen == true`, `item.name == slot.name`, `item.call_id == slot.call_id`, and `item.arguments.as_bytes() == slot.args_buf.as_slice()`; marks `slot.closed = true`. Rejects duplicate transitions!
  9. `response.completed` / `response.incomplete`:
     - Validates `response.model == expected_model` and extracts strict `usage` via `responses_usage_from` (identical arithmetic & `total_tokens` checks as non-streaming).
     - On `response.completed`:
       - **Exact Slot-Count & Closure Invariant:** Requires `response.output.len() == registered_slots.len()`, every registered slot `0..N` MUST be `closed == true`, and each `response.output[i]` MUST match slot `i` in exact order (`item_id`, `role`/`text` byte-equal to frozen `part.text_buf` for messages; `name`, `call_id`, and byte-equal frozen `arguments` for function calls).
       - Counts `verified_tool_calls` directly from the verified terminal `response.output`; rejects if `require_tool_call && verified_tool_calls == 0` or if `!allow_parallel_tool_calls && verified_tool_calls > 1`.
     - On `response.incomplete`: rejects any unvalidated or unclosed `function_call` item so an incomplete/unvalidated tool call is never released as executable; records `ReceiptOutcome::Succeeded` only when valid `usage` is present (or `UsageUnknown` if absent).
     - Marks `self.done = true`.
- **Stream Termination (`stream.rs`):**
  - Once `response.completed` or `response.incomplete` sets `self.done = true`, the proxy emits the terminal `data: [DONE]\n\n` and `event: oags_receipt\ndata: ...\n\n` (or final HPKE stream chunk + receipt), matching `/v1/chat/completions`.
  - If upstream closes with EOF **before** `self.done == true`, the stream settles as `ReceiptOutcome::UpstreamError` and emits the fixed terminal error event.

### 3.3 Client Support (`crates/ballast/src/request_client.rs`)
- Allow `--stream` for `CliEndpoint::Responses` in `validate_endpoint_flags` and `build_responses_body_file_payload`.
- Support `event: response.*` frames and `2 MiB` terminal frame cap in the client SSE reader for both plaintext and HPKE chunked streaming.

---

## 4. Workstream B — Zero-Downtime Key & Cert Rotation (`crates/ballast-crypto/src/tls.rs`, `crates/ballast-proxy/src/{reload.rs,grant.rs,config.rs,state.rs,metrics.rs}`, `crates/ballast/src/commands.rs`)

### 4.1 Multi-Key OAGS Issuer Keyring (`--oags-issuer-keys-file`)
- CLI flags (`ServeArgs`): make `--oags-issuer-id` and `--oags-issuer-pubkey` optional, mutually exclusive with `--oags-issuer-keys-file <PathBuf>` (either the legacy pair OR `--oags-issuer-keys-file` MUST be provided).
- File format (`0o600`, regular non-symlink file, `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, max `64 KiB`, `#[serde(deny_unknown_fields)]`, `parse_json_no_duplicate_keys`):
  ```json
  {
    "schema_version": "ballast.oags-issuer-keyring.v1",
    "issuers": [
      {
        "issuer_id": "oags-prod",
        "verifying_keys_base64": ["<active-ed25519-b64>", "<next-ed25519-b64>"]
      }
    ]
  }
  ```
- Bounds & validation:
  - `1..=64` issuers; unique `issuer_id`s (`1..=128` ASCII `[a-zA-Z0-9._:-]`).
  - `1..=8` keys per issuer; every key parsed via strict canonical base64 + `VerifyingKey::from_bytes` + `!vk.is_weak()`.
  - Reject duplicate decoded 32-byte keys both within an issuer and across distinct issuers (preventing cross-issuer key confusion).
- In `admit_grant`: bound envelope length (`<= MAX_GRANT_ENVELOPE_BYTES`) before parsing; reject unknown `issuer_id` cheaply; verify strictly against the named issuer's key list (max 8 strict Ed25519 checks).

### 4.2 Local Grant Revocation List (`--revoked-grants-file`)
- Optional `0o600` regular non-symlink file (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, max `8 MiB`, `#[serde(deny_unknown_fields)]`, `parse_json_no_duplicate_keys`):
  ```json
  {
    "schema_version": "ballast.oags-revocations.v1",
    "revoked": [
      { "issuer_id": "oags-prod", "grant_id": "grt_compromised_01" }
    ]
  }
  ```
- Bounds: `0..=100_000` entries; stored as `HashSet<LedgerKey>` inside `PolicySnapshot`.
- Checked in `admit_grant` immediately after signature verification (`GrantRejection::Revoked` → `401 Unauthorized`) AND re-checked atomically under the ledger lock in `OagsLedger::reserve` if `policy_generation` changed between admission and reservation!

### 4.3 Same-Key TLS Reload (`ReloadableCertResolver` in `crates/ballast-crypto/src/tls.rs`)
- Implement `ReloadableCertResolver` (`rustls::server::ResolvesServerCert`) wrapping `Arc<RwLock<Arc<CertifiedKey>>>` + immutable `boot_spki_sha256: String`.
- Build `CertifiedKey` via `CertifiedKey::from_der` using the active `aws-lc-rs` / FIPS `CryptoProvider`, reading cert/key files via `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` into `Zeroizing<Vec<u8>>` (`<= 256 KiB`).
- `stage_tls_reload(cert_path, key_path) -> Result<Arc<CertifiedKey>, CryptoError>`:
  - Parses new cert chain + private key, verifies key matches leaf cert, computes `new_spki_sha256`.
  - **Unconditionally requires `constant_time_eq(new_spki_sha256, boot_spki_sha256)` on every assurance tier** (`sovereign-local`, `confidential-cpu`, `confidential-gpu`), failing closed with `CryptoError::TlsSpkiMismatch` if the leaf public key changed!
- Because `boot_spki_sha256` never changes, `AttestationService` requires **zero changes** and no TLS/attestation SPKI race can exist.

### 4.4 Atomic `SIGHUP` Reload Coordinator (`crates/ballast-proxy/src/reload.rs`)
- Add optional `--fail-closed-on-reload-error` flag (default `false`; when `true`, a failed `SIGHUP` reload sets `admission_paused = true` so emergency revocations cannot silently remain unapplied until an operator supplies a valid generation).
- Install the Unix `SIGHUP` (`SignalKind::hangup()`) listener in **both** plain `run_serve` and supervised `run_supervised_serve` paths!
- On `SIGHUP`:
  1. Stage new `Arc<CertifiedKey>` (verifying `new_spki == boot_spki`).
  2. Stage new `IssuerKeyring` (if `--oags-issuer-keys-file` is set).
  3. Stage new `RevocationSet` (if `--revoked-grants-file` is set; missing/unreadable file is a reload error).
  4. **Only if ALL staged checks succeed:** under the shared policy/ledger coordination lock, swap `ReloadableCertResolver` and publish the new immutable `Arc<PolicySnapshot>` with `generation = prev + 1` and `admission_paused = false`; increment `ballast_config_reloads_total{result="ok"}`.
  5. **On ANY failure:** publish **nothing** (zero partial state); if `--fail-closed-on-reload-error` is enabled, acquire the shared policy/ledger coordination lock, advance `generation = prev + 1`, and set `admission_paused = true`; increment `ballast_config_reloads_total{result="error"}`, and log only a fixed static error code.

---

## 5. Module Scope

- **Workstream A (`/v1/responses` SSE):** `crates/ballast-proxy/src/{sse.rs,responses.rs,route.rs,stream.rs}`, `crates/ballast/src/request_client.rs`.
- **Workstream B (Zero-Downtime Reload):** `crates/ballast-crypto/src/tls.rs`, `crates/ballast-proxy/src/{reload.rs (new),grant.rs,ledger.rs,config.rs,state.rs,metrics.rs,router.rs}`, `crates/ballast/src/{commands.rs,supervisor.rs}`.

---

## 6. Verification Plan
1. `cargo fmt --all --check`, stable + MSRV `1.88.0` `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`.
2. Dedicated tests for:
   - Responses SSE: `event: response.*` framing, `content_part.added`/`.done`, replies > 64 KiB with stripped middle `.done` text & 1 MiB terminal cap, byte-equal delta vs `.done` vs `output_item.done` vs `response.completed` tool arguments, `require_tool_call` & `parallel_tool_calls: false` mid-stream & terminal enforcement, HPKE chunked streaming round-trip, and premature-EOF `UpstreamError` settlement.
   - Reload & rotation: atomic all-or-nothing `SIGHUP` reload, multi-key issuer rollover (old + new accepted, retired rejected), duplicate cross-issuer key rejection, grant revocation check-to-use test (pausing immediately before `OagsLedger::reserve` while `SIGHUP` revokes the grant), `--fail-closed-on-reload-error` admission pause, same-key TLS leaf cert renewal succeeding, and SPKI-changing TLS reload rejected fail-closed on every tier.
