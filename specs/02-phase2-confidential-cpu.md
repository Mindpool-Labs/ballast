# Spec 02 — Phase 2: Confidential-CPU (`configfs-tsm`), Live HPKE Envelopes & RAM-Only Weight Unsealing

- **Status:** Specification (`v0.2.0-dev`)
- **Branch:** `dev`
- **Scope:** Tier C2 (`confidential-cpu`) over Linux `configfs-tsm` (AMD SEV-SNP & Intel TDX), live RFC 9180 HPKE end-to-end prompt/response encryption with receipt-bound response authenticity, RAM-only (`ramfs` / swap-free `tmpfs`) AES-256-GCM weight unsealing with streaming SHA-256 verification, and `ballast seal-weights` / HPKE-capable CLI tooling.
- **Explicit Non-Goals (Deferred to Phase 3):**
  - Dual CPU + GPU hardware attestation (`confidential-gpu`: `sev-snp-h100`, `tdx-h100`, `blackwell-cc` — remains fail-closed in Phase 2).
  - Full AMD VCEK / Intel PCK X.509 vendor certificate chain verification (Phase 2 provides structural `report_data` transcript binding verification inside `ConfigfsTsmProvider` and `ballast attest`; full vendor PKI root-of-trust verification is Phase 3).
  - Child-process supervision enforcing backend CLI flags (e.g., spawning `vLLM`/`llama.cpp` directly with locked `--model <ram_dir>` and disabled disk KV offload); in Phase 2, Ballast unseals verified weights into `ramfs`, enforces `KvOffloadMode::Disabled` in startup guardrails, and connects to the enclave-local `0o600` UDS backend.
  - External network KMS / `ne-control-plane` / `Bowline` HTTP integrations (Phase 2 exposes a clean `WeightKeyProvider` trait and ships an air-gapped `FileWeightKeyProvider`).
  - Encrypted SSE streaming (Phase 2 HPKE enforces buffered, fully authenticated request/response AEAD envelopes; `stream: true` is rejected fail-closed in HPKE mode).

---

## 1. Hard Trust Boundaries & Invariants (Phase 2 Additions)

1. **`confidential-cpu` Fail-Closed Startup:** Selecting `--assurance-tier confidential-cpu` MUST fail closed before binding any listener unless ALL of the following hold:
   - `rustls::ServerConfig::fips() == true` AND TLS 1.3-only listener (`--require-fips` implicitly forced `true`).
   - `KvOffloadMode::Disabled` (explicitly carried in `ProxyConfig` and validated by `validate_startup`).
   - Upstream endpoint is `BackendEndpoint::UnixSocket` (`0o700` euid-owned dir, `0o600` euid-owned non-symlink socket; loopback TCP is forbidden).
   - Process core dumps disabled at startup (`setrlimit(RLIMIT_CORE, 0)` on Unix; `PR_SET_DUMPABLE = 0` on Linux via `rustix` — zero `unsafe`).
   - Linux `configfs-tsm` hardware quote succeeds at startup against the fixed kernel directory `/sys/kernel/config/tsm/report` verified as `CONFIGFS_MAGIC` (`0x62656570`) on the opened directory handle (`provider` is `"sev_guest"` or `"tdx_guest"`). **No production CLI flag may override the TSM report root** (mock root constructor is strictly `#[cfg(test)]`).
   - Weight verification is `WeightVerificationMode::PinnedLocalDir` or `WeightVerificationMode::RamOnlyUnsealed` (unpinned `MeasuredLocalDir` is rejected on confidential tiers with `GuardrailError::PinnedWeightsRequired`).
   - Live HPKE encryption is `HpkeMode::Required` on `POST /v1/chat/completions`.
2. **Canonical Hardware Quote Transcript Binding:** Every `configfs-tsm` quote binds `report_data` (64 bytes) to `SHA-512` over:
   `b"ballast:report-data:v2\0" || u32_be(nonce.len()) || decoded_nonce || u32_be(64) || tls_spki_sha256_ascii || u32_be(64) || model_manifest_sha256_ascii || u32_be(32) || receipt_verifying_key_raw_32 || u8(hpke_present) || [u32_be(32) || hpke_pub_raw_32]`.
3. **End-to-End HPKE Confidentiality, Response Authenticity & Replay Resistance:**
   - Outer OAGS grant headers and OIPS locality signals remain strictly content-free.
   - Inner prompt and response payloads are encrypted end-to-end with RFC 9180 Base mode `(DHKEM(X25519, HKDF-SHA256), HKDF-SHA256, AES-256-GCM)` via `ballast_crypto::hpke`.
   - **Response authenticity:** `InferenceReceiptV1` includes `response_envelope_sha256: Option<String>` (`Some(SHA-256(resp_enc_32 || resp_ciphertext))` for HPKE responses, `None` for plaintext) signed by the attested Ed25519 receipt key, AND Response AAD binds `request_enc_32`. Clients verify `X-OAGS-Receipt` signature and `response_envelope_sha256` before accepting the decrypted answer.
   - **Replay protection:** `HpkeRequestEnvelopeV1` carries `expires_at_unix: u64` (bound in Request AAD, validated against `MonotonicClock`: `effective_now <= expires_at_unix + 30` and `expires_at_unix.saturating_sub(effective_now) <= 300`). The bounded `100_000`-entry `HpkeReplayCache` (capped at `4_096` live entries per grant) is keyed by `enc_32` alone, inserted ONLY *after* OAGS grant authentication, HPKE open, and `response_enc_pubkey` sender-setup validation succeed, and retained until `expires_at_unix + 30`. If either cap is full, new HPKE requests return `503 Service Unavailable` (never evicting live entries).
4. **No-Swap RAM-Only Weight Unsealing (`ramfs` Only):**
   - Target `ram_dir` MUST be empty, `0o700`, euid-owned, non-symlink, opened via `O_NOFOLLOW` directory handle, and verified via `rustix::fs::fstatfs` on Linux as `RAMFS_MAGIC` (`0x858458f6`) — `tmpfs` and disk-backed filesystems are rejected fail-closed so unsealed weights can never swap to disk.
   - Sealed weight archives derive a per-archive 32-byte AES-256-GCM key via `HKDF-SHA256(DEK, archive_salt_32, "ballast:sealed-weight:v1")` and use one global checked monotonic `chunk_seq: u64` nonce across all files and the authenticated final manifest record.
   - Extraction writes into a `0o700` staging subdir via `openat(O_CREAT | O_EXCL | O_NOFOLLOW, 0o600)`, verifies the authenticated final manifest record + `expected_sha256` pin + immediate EOF before publishing, and removes all unsealed files on `Drop` (reporting cleanup errors).
5. **Rust Safety:** Preserve all workspace lints (`unsafe_code = "forbid"`, `unwrap_used`/`expect_used`/`panic`/`arithmetic_side_effects`/`indexing_slicing`/`cast_possible_truncation` = `"deny"`, `clippy::pedantic`). Add `rustix` `"fs"` feature in root `Cargo.toml` for safe `fstatfs` / `openat` / `setrlimit`.

---

## 2. Wire Schemas (Phase 2 Extensions in `ballast-core`)

### 2.1 `WeightVerificationMode` & `GuardrailConfig` Extensions
- Add `WeightVerificationMode::RamOnlyUnsealed` (`"ram-only-unsealed"`).
- Add `weight_verification: WeightVerificationMode` to `GuardrailConfig` and `GuardrailError::PinnedWeightsRequired`: `validate_startup` rejects `WeightVerificationMode::MeasuredLocalDir` on `ConfidentialCpu` and `ConfidentialGpu`.

### 2.2 `HpkeRequestEnvelopeV1` (`Content-Type: application/vnd.ballast.hpke+json`)

```json
{
  "schema_version": "ballast.hpke.v1",
  "request_id": "req_01J...",
  "expires_at_unix": 1765200300,
  "enc_base64": "<base64-32-byte-x25519-enc>",
  "ciphertext_base64": "<base64-aead-ciphertext>",
  "response_enc_pubkey_base64": "<base64-32-byte-client-ephemeral-x25519-pub>"
}
```

- `#[serde(deny_unknown_fields)]`, parsed via `parse_json_no_duplicate_keys`.
- `request_id`: 1–128 ASCII `[a-zA-Z0-9._-]`. `expires_at_unix <= MAX_SAFE_JSON_INT`.
- `enc_base64` and `response_enc_pubkey_base64`: standard base64 decoding to exact 32 bytes.
- **Length-prefixed Request AAD:**
  `b"ballast:hpke:req:v1\0" || u32_be(request_id.len()) || request_id || u32_be(grant_id.len()) || grant_id || u32_be(tier.len()) || tier || u64_be(expires_at_unix) || u32_be(32) || response_enc_pubkey_32`.
- Outer HTTP body capped at `max_request_body_bytes.saturating_mul(2)`; decrypted plaintext capped at `max_request_body_bytes` inside `Zeroizing<Vec<u8>>` and MUST parse as `ChatCompletionRequestV1` (`stream != Some(true)`).

### 2.3 `HpkeResponseEnvelopeV1` (`Content-Type: application/vnd.ballast.hpke+json`)

```json
{
  "schema_version": "ballast.hpke.v1",
  "request_id": "req_01J...",
  "enc_base64": "<base64-32-byte-x25519-enc>",
  "ciphertext_base64": "<base64-aead-ciphertext>"
}
```

- **Length-prefixed Response AAD:**
  `b"ballast:hpke:resp:v1\0" || u32_be(request_id.len()) || request_id || u32_be(grant_id.len()) || grant_id || u32_be(tier.len()) || tier || u32_be(32) || request_enc_32`.
- Sealed using the pre-validated response sender context (`setup_base_sender(&response_enc_pubkey, HPKE_INFO_V1)` executed BEFORE upstream dispatch so invalid/all-zero X25519 client keys fail closed with `400` without charging or contacting the backend!).

### 2.4 `InferenceReceiptV1` & `AttestationBundleV1` Updates
- `InferenceReceiptPayloadV1` / `InferenceReceiptV1`: add `response_envelope_sha256: Option<String>` (`None` for plaintext responses, `Some(hex(SHA-256(resp_enc_32 || resp_ciphertext)))` for HPKE responses).
- `AttestationBundleV1`: when HPKE is active, `hpke_public_key_base64` is `Some(base64(x25519_pub_32))` sourced strictly from a crate-sealed `VerifiedHpkeKey` token; on `confidential-cpu`, `hardware_tee` is `"sev-snp"` or `"tdx"` and `tee_quote_base64` is `Some(base64(outblob))`.

---

## 3. Crate-Level Design

### 3.1 `crates/ballast-attest` — `ConfigfsTsmProvider`
- Replaces `ConfigfsTsmStubProvider` with `ConfigfsTsmProvider`:
  - Production constructor `ConfigfsTsmProvider::new()` opens the fixed `/sys/kernel/config/tsm/report` path, verifies non-symlink and `CONFIGFS_MAGIC` (`0x62656570`) via `rustix::fs::fstatfs` on Linux (non-Linux always returns `Err(AttestError::HardwareTeeUnavailable)`), performs a startup probe to lock `hardware_tee_label` (`"sev_guest"` → `"sev-snp"`, `"tdx_guest"` → `"tdx"`, failing closed on unknown providers), and rejects any subsequent quote whose provider differs.
  - Test-only constructor `#[cfg(test)] pub fn new_for_test(root: PathBuf)` (never compiled into production binaries).
- Collection flow for `collect_evidence(&self, report_data: &[u8; 64])` (serialized by an internal `Mutex` so concurrent `/attest` calls never race on `generation`):
  1. Create unique report subdir (retrying on `EEXIST`); guard with `DirGuard` whose `Drop` calls `std::fs::remove_dir` (`rmdir`, NOT `remove_dir_all`).
  2. Read `gen_initial` from `generation`.
  3. Write exact 64 bytes of `report_data` to `inblob`.
  4. Read `gen_after_write` (fail closed unless `gen_after_write == gen_initial.checked_add(1)`).
  5. Read `provider` (verify matches startup label) and read `outblob` via `Read::take(65_537)` (reject empty or `> 65_536` bytes).
  6. Read `gen_after_read` (fail closed if `gen_after_read != gen_after_write`).
  7. Parse provider quote bytes and verify embedded 64-byte `report_data` equals the submitted `report_data` (`sev-snp`: bytes `0x50..0x90`; `tdx`: quote v4/v5 bytes `568..632`), failing closed on short/malformed quotes or mismatch BEFORE issuing `VerifiedTee`.
  8. Return `VerifiedTee` (`ConfidentialCpu`, `HardwareTeeState::CpuOnly`, label `"sev-snp" | "tdx"`, `Some(base64(outblob))`).
- Update `AttestationConfig` with `.with_hpke_public_key(&VerifiedHpkeKey)` (sealed token from `ballast-crypto::hpke`) and canonical v2 `report_data` transcript hashing.

### 3.2 `crates/ballast-crypto` — HPKE Convenience & Sealed Weight Unsealer
- **`hpke` module additions:**
  - Add crate-sealed `VerifiedHpkeKey` (`public_key_bytes(&self) -> [u8; 32]`, `public_key_base64(&self) -> String`) returned from `RecipientKeypair` / `generate_recipient_key`.
  - Add `seal_once(recipient_pub, info, aad, plaintext)` and `open_once(recipient_secret, enc, info, aad, ciphertext)` wrapping `setup_base_sender` / `setup_base_recipient` with `Zeroizing<Vec<u8>>`.
- **`sealed_weights` module:**
  - **Binary Archive Format (`BLSTW01\0`):**
    - Header: `b"BLSTW01\0" (8) || archive_salt (32 random bytes) || file_count (u32_be)` (`1 <= file_count <= 65_536`).
    - Key derivation: `archive_key = HKDF-SHA256(DEK, archive_salt, "ballast:sealed-weight:v1")` (`ZeroizeOnDrop`).
    - Global checked counter `chunk_seq: u64` starting at `0`, 12-byte GCM nonce = `0u32_be || chunk_seq_be64`.
    - Per file (strictly ascending canonical UTF-8 POSIX paths; rejecting `.`, `..`, empty segments, leading/trailing `/`, `\`, NUL, file/dir prefix collisions, depth `> 16`, path `> 512` bytes, total bytes exceeding cap/free space):
      - `path_len (u32_be) || path_bytes || plain_len (u64_be)`.
      - Chunks of up to 64 KiB (empty files emit one 0-byte final chunk): `ct_len (u32_be) || ciphertext_with_16b_tag`, AAD = `b"ballast:sealed-weight-chunk:v1\0" || u32_be(file_count) || u32_be(file_index) || u64_be(plain_len) || u64_be(chunk_seq) || u8(is_final) || u32_be(path.len()) || path_bytes`.
    - Final authenticated manifest record: `ct_len (u32_be) || ciphertext_with_16b_tag` encrypting `root_manifest_sha256 (32 raw bytes)` with AAD = `b"ballast:sealed-weight-final:v1\0" || u32_be(file_count) || u64_be(chunk_seq)`, followed by mandatory immediate EOF.
  - **`WeightKeyProvider` trait + `FileWeightKeyProvider`:**
    - `FileWeightKeyProvider` opens the DEK file with `O_NOFOLLOW`, verifies via `fstat` regular file + `euid` owner + exact mode `0o600` + exact 32 bytes through EOF (`SecretBytes`). Explicitly documented as air-gapped staging/integrity provider.
  - **`unseal_weights_to_ram(archive_path, ram_dir, key_provider, expected_sha256)`:**
    - Verifies `ram_dir` via `O_NOFOLLOW` dir fd (`0o700`, euid-owned, empty, `RAMFS_MAGIC` on Linux), extracts into staging subdir via `openat(O_CREAT | O_EXCL | O_NOFOLLOW, 0o600)`, computes streaming canonical SHA-256 over the extracted plaintext bytes, requires `computed_digest == final_record_root_manifest_sha256 == expected_sha256` + immediate EOF, publishes and returns RAII `RamWeightsGuard` holding `VerifiedWeights` (`RamOnlyUnsealed`), removing unsealed files on `Drop`.
  - **`seal_weights_dir(source_dir, archive_path, dek)`:** writes temp file with `O_EXCL` + `0o600`, fsyncs, renames atomically (refusing to overwrite existing archive), returns `model_manifest_sha256`.

### 3.3 `crates/ballast-proxy` — Live HPKE Mode & `confidential-cpu` Wiring
- `ProxyConfig` additions: `kv_offload: KvOffloadMode`, `hpke_mode: HpkeMode` (`Disabled | Optional | Required`), `weight_source: WeightSource` (`LocalDir { path, expected_sha256 } | SealedRamArchive { archive_path, ram_dir, dek_path, expected_sha256 }`).
- `ProxyState::new`:
  - Disables process core dumps on startup.
  - Selects provider by tier (`SovereignLocalProvider`, `ConfigfsTsmProvider::new()` for `ConfidentialCpu`, `GpuCcStubProvider` for `ConfidentialGpu`), probes TEE BEFORE `validate_startup`, passes real `kv_offload`, `weight_verification`, `fips_active`, and `tee.state()` into `validate_startup`.
  - Forces `HpkeMode::Required` and `UnixSocket` on `ConfidentialCpu`; generates ephemeral `RecipientKeypair` when `hpke_mode != Disabled` and binds `VerifiedHpkeKey` into `AttestationService`.
- `POST /v1/chat/completions` HPKE pipeline:
  1. Authenticate OAGS grant (Steps 1–4) & acquire concurrency permit.
  2. Enforce `Content-Type`: `application/json` rejected with `415` when `hpke_mode == Required`.
  3. Parse `HpkeRequestEnvelopeV1` (bounded size), validate `expires_at_unix` against `MonotonicClock` (`±30s`, max TTL `300s`).
  4. Construct Request AAD & decrypt via `hpke::open_once` into `Zeroizing<Vec<u8>>` (fixed `400` on AEAD failure, zero plaintext in logs/errors).
  5. Pre-validate `response_enc_pubkey` via `setup_base_sender` (reject invalid/all-zero key with `400` BEFORE replay claim or budget reservation).
  6. Atomically claim `enc_32` in bounded 100k `HpkeReplayCache` (returning `409` on duplicate, `503` if full; per-grant cap prevents one grant filling cache).
  7. Parse decrypted `ChatCompletionRequestV1` (reject `stream: true` with `400`), reserve OAGS budget atomically, dispatch to upstream, settle budget.
  8. Seal sanitized response JSON using pre-built response sender context + Response AAD, compute `response_envelope_sha256 = SHA-256(resp_enc_32 || resp_ciphertext)`, sign `InferenceReceiptV1` binding `response_envelope_sha256` (fsync durable log before releasing response), return `HpkeResponseEnvelopeV1` + `X-OAGS-Receipt` + `X-OIPS-Locality`.

### 3.4 `crates/ballast` CLI
- New subcommand: `ballast seal-weights --source-dir <DIR> --out-archive <FILE> --dek-file <FILE>`.
- `ballast serve` new flags: `--enable-hpke`, `--require-hpke`, `--sealed-weights-archive <PATH>`, `--ram-weights-dir <DIR>`, `--weight-dek-file <PATH>` (**no `--tsm-report-root` flag**).
- `ballast attest`: verifies `hpke_public_key_base64` presence when `assurance_tier != sovereign-local` (or `--require-hpke`), verifies `tee_quote_base64` presence on confidential tiers, and checks embedded quote `report_data` matches recomputed v2 transcript when parsing SEV-SNP/TDX quotes.

---

## 4. Verification & Test Plan

| Layer | Required Tests |
|---|---|
| `ballast-core` | `HpkeRequestEnvelopeV1`/`HpkeResponseEnvelopeV1` round-trip, `deny_unknown_fields`, duplicate-key rejection; `WeightVerificationMode::RamOnlyUnsealed`; `validate_startup` rejects `MeasuredLocalDir` on confidential tiers. |
| `ballast-crypto` | `seal_weights_dir` + `unseal_weights_to_ram` round-trip matches `verify_weights_path` digest (including empty files); distinct archives with same DEK produce distinct salts/ciphertexts; tampered `file_count`/`plain_len`/chunk/final record, trailing bytes, truncated archive, path traversal, non-empty `ram_dir`, wrong DEK/mode `0o644` all fail closed & clean up; `RamWeightsGuard` removes files on drop. |
| `ballast-attest` | `#[cfg(test)]` mock `configfs-tsm` tests: `sev_guest` → `"sev-snp"`, `tdx_guest` → `"tdx"`, generation increment check (catches pre-write & post-write races), provider mismatch, empty/oversized `outblob`, exact v2 `report_data` binding `VerifiedHpkeKey`, `rmdir` cleanup on error/success; production `ConfigfsTsmProvider::new()` fails closed on non-TEE host. |
| `ballast-proxy` | End-to-end TLS 1.3 HPKE `POST /v1/chat/completions` (client seals request, proxy decrypts, forwards to UDS mock, seals response, client verifies `X-OAGS-Receipt` + `response_envelope_sha256` & opens response); plaintext returns `415` when `Required`; duplicate `enc` returns `409`; full replay cache returns `503`; invalid/all-zero `response_enc_pubkey` returns `400` without charging budget; swapped `response_enc_pubkey` fails AAD; `stream: true` in HPKE returns `400`; log-canary confirms zero plaintext in logs/errors across malformed decrypted JSON, upstream 500, and sealing errors. |
| `ballast` CLI & Workspace | `ballast seal-weights` end-to-end test; `ballast serve --assurance-tier confidential-cpu` fails closed on non-TEE host (and has no `--tsm-report-root` flag); full workspace `cargo fmt`, `clippy -D warnings`, `cargo test`, and `--features fips` gate. |
