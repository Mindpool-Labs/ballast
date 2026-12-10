# Ballast `v1.0.0` Wire Compatibility & Golden Vectors

This document freezes all `v1` wire schemas, canonical signing-byte constructions, HPKE AAD layouts, and `v1.0.0` Multi-LoRA compatibility guarantees for Ballast.

---

## 1. Frozen `v1` Wire Schemas

All `v1` JSON wire documents enforce two strict parsing invariants on every trust boundary:
1. **No duplicate object keys** at any nesting level (`parse_json_no_duplicate_keys`).
2. **Fail-closed unknown field rejection** (`#[serde(deny_unknown_fields)]`).
3. **JSON-safe integers:** Unsigned integer bounds (`seq`, timestamps, token budgets) must not exceed `2^53` (`9_007_199_254_740_991`).

### Schema Registry

| Schema Version | Rust Type | Primary Transport / Surface |
|---|---|---|
| `oags.inference-grant.v1` | `OagsInferenceGrantV1` | `X-OAGS-Grant` request header (`<b64url(json)>.<b64url(sig)>`, max 8 KiB) |
| `oags.inference-receipt.v1` | `InferenceReceiptV1` | `X-OAGS-Receipt` response header, SSE `oags_receipt`, JSONL ledger, export sink |
| `ballast.attestation.v1` | `AttestationBundleV1` | `GET /.well-known/attestation`, ledger line 1, `EvidenceBundleV1` |
| `ballast.weight-manifest.v1` | `WeightManifestV1` | Offline model weight inventory (`compute_weight_manifest`) |
| `ballast.evidence-bundle.v1` | `EvidenceBundleV1` | `ballast export-evidence` / `ballast verify-evidence` |
| `oips.locality-signal.v1` | `OipsLocalitySignalV1` | `GET /v1/oips/signal`, `X-OIPS-Locality` header, export sink |
| `ballast.oags-issuer-keyring.v1` | `IssuerKeyringFileV1` | `--oags-issuer-keys-file` (`0o600`, max 64 KiB, `SIGHUP`-reloadable) |
| `ballast.oags-revocations.v1` | `RevocationsFileV1` | `--revoked-grants-file` (`0o600`, max 8 MiB, `SIGHUP`-reloadable) |
| `ballast.hpke.v1` | `HpkeRequestEnvelopeV1` / `HpkeResponseEnvelopeV1` | `application/vnd.ballast.hpke+json` single-shot request/response |
| `ballast.hpke.stream.v1` | `HpkeStreamChunkV1` | `event: hpke_chunk` SSE frames |
| `ballast.gpu-attestation.v1` | `GpuAttestationEvidenceV1` | Embedded inside `AttestationBundleV1` for `confidential-gpu` |
| `ballast.gpu-attest-req.v1` / `ballast.gpu-attest-batch.v1` | `GpuAttestRequestV1` / `GpuAttestBatchResponseV1` | `0o600` UDS protocol between `ballast` and `ballast-gpu-collector` |

---

## 2. `v1.0.0` Multi-LoRA Compatibility Rule

`AttestationBundlePayloadV1`, `AttestationBundleV1`, `InferenceReceiptPayloadV1`, and `InferenceReceiptV1` enforce `#[serde(deny_unknown_fields)]`. In `v1.0.0`, Multi-LoRA support adds two optional fields with `#[serde(default, skip_serializing_if = ...)]`:

- `AttestationBundlePayloadV1::lora_adapters` and `AttestationBundleV1::lora_adapters`: `Vec<MeasuredAdapterV1>` (`#[serde(default, skip_serializing_if = "Vec::is_empty")]`), sorted strictly ascending by `adapter_id` (max `32` entries). Each `MeasuredAdapterV1` carries `{ "adapter_id": String, "manifest_sha256": String }`.
- `InferenceReceiptPayloadV1::adapter_manifest_sha256` and `InferenceReceiptV1::adapter_manifest_sha256`: `Option<String>` (`#[serde(default, skip_serializing_if = "Option::is_none")]`).

**Compatibility Guarantee:**
1. **Single-Model Deployments (`v0.5–v0.10` Compatible):** When no LoRA adapters are configured, `lora_adapters` is empty and `adapter_manifest_sha256` is `None`. Because both fields use `skip_serializing_if`, **both fields are completely omitted from JSON serialization and canonical signing bytes**. Single-model `v1.0.0` bundles and receipts remain **100% byte-for-byte wire-compatible** with `v0.5–v0.10` verifiers.
2. **Multi-LoRA Deployments (`v1.0.0+` Required):** When LoRA adapters are active, `lora_adapters` (on the attestation bundle) and `adapter_manifest_sha256` (on adapter-routed receipts) are emitted on the wire and included in the Ed25519 signing bytes. Pre-`v1.0.0` verifiers reject these fields fail-closed due to `#[serde(deny_unknown_fields)]` rather than silently ignoring adapter integrity bindings; clients/verifiers MUST upgrade to `v1.0.0+` for Multi-LoRA nodes.

---

## 3. Canonical Signing Bytes & Hash Rules

Ballast signs compact UTF-8 RFC 8259 JSON produced directly by `serde_json::to_vec` in **exact Rust struct field declaration order**, prefixed with a NUL-terminated domain separator.

### 3.1 `oags.inference-grant.v1`

- **Envelope:** `<base64url_nopad(raw_grant_json)>.<base64url_nopad(ed25519_sig)>`
- **Signing bytes:** `b"ballast:oags:inference-grant:v1\0" || raw_grant_json`
- **Rule:** Verifiers check the Ed25519 signature over the exact decoded `raw_grant_json` bytes before parsing; the grant JSON is **never re-serialized** for signature verification.
- **Fields (required):** `schema_version`, `grant_id`, `tenant_id`, `issuer_id`, `audience` (64 lowercase hex SHA-256 of instance `receipt_verifying_key`), `allowed_models` (non-empty array), `min_assurance_tier`, `max_prompt_tokens`, `max_completion_tokens`, `max_total_tokens_budget`, `not_before_unix`, `expires_at_unix`.

### 3.2 `ballast.attestation.v1`

- **Signing bytes:** `b"ballast:attestation:v1\0" || serde_json::to_vec(&AttestationBundlePayloadV1)`
- **Exact field order & null vs omit serialization:**
  1. `schema_version`: `"ballast.attestation.v1"`
  2. `assurance_tier`: `"sovereign-local" | "confidential-cpu" | "confidential-gpu"`
  3. `hardware_tee`: string (`"none"`, `"sev-snp"`, `"tdx"`, `"sev-snp-h100"`, `"tdx-h100"`, `"sev-snp-b200"`, `"tdx-b200"`)
  4. `fips_mode`: boolean
  5. `weight_verification`: `"measured-local-dir" | "pinned-local-dir" | "ram-only-unsealed" | "kms-bootstrap-pinned"`
  6. `model_id`: string
  7. `image_digest`: string or **`null`** (always emitted, even when `None`)
  8. `model_manifest_sha256`: 64 lowercase hex
  9. `tls_spki_sha256`: 64 lowercase hex
  10. `hpke_public_key_base64`: standard base64 string or **`null`** (always emitted)
  11. `receipt_verifying_key_base64`: standard base64 string
  12. `nonce`: 32–128 lowercase hex (even length)
  13. `issued_at_unix`: `u64`
  14. `tee_quote_base64`: standard base64 string or **`null`** (always emitted)
  15. *(In `AttestationBundleV1` wire struct only)* `signature_base64`: standard base64 Ed25519 signature (omitted from `AttestationBundlePayloadV1`)
  16. `gpu_attestation`: `GpuAttestationEvidenceV1` (**omitted** when `None` via `skip_serializing_if`)
  17. `additional_gpu_attestations`: `Vec<GpuAttestationEvidenceV1>` (**omitted** when `None` via `skip_serializing_if`)
  18. *(v1.0.0+)* `lora_adapters`: `Vec<MeasuredAdapterV1>` (**omitted** when empty via `skip_serializing_if`)

### 3.3 `oags.inference-receipt.v1`

- **Signing bytes:** `b"ballast:oags:inference-receipt:v1\0" || serde_json::to_vec(&InferenceReceiptPayloadV1)`
- **Exact field order & null vs omit serialization:**
  1. `schema_version`: `"oags.inference-receipt.v1"`
  2. `seq`: `u64` (`>= 1`)
  3. `prev_receipt_sha256`: 64 lowercase hex or **`null`** (`null` when `seq == 1`; always emitted)
  4. `receipt_id`: string
  5. `request_id`: string
  6. `grant_id`: string
  7. `tenant_id_hmac`: 64 lowercase hex (`HMAC-SHA256` keyed with `HKDF("ballast:key:tenant-hmac:v1")`)
  8. `model_id`: string (base model ID or active `adapter_id`)
  9. `weight_verification`: `WeightVerificationMode`
  10. `model_manifest_sha256`: 64 lowercase hex (base model manifest digest)
  11. *(v1.0.0+)* `adapter_manifest_sha256`: 64 lowercase hex (**omitted** when `None` via `skip_serializing_if`)
  12. `assurance_tier`: `AssuranceTier`
  13. `fips_mode`: boolean
  14. `reserved_tokens`: `u64`
  15. `prompt_tokens`: `u64` or **`null`** (always emitted)
  16. `completion_tokens`: `u64` or **`null`** (always emitted)
  17. `outcome`: `"succeeded" | "upstream_error" | "client_aborted" | "budget_exhausted" | "usage_unknown"`
  18. `response_envelope_sha256`: 64 lowercase hex or **`null`** (`#[serde(default)]`, always emitted)
  19. `issued_at_unix`: `u64`
  20. *(In `InferenceReceiptV1` wire struct only)* `signature_base64`: standard base64 Ed25519 signature (omitted from `InferenceReceiptPayloadV1`)
- **Ledger hash chaining:** JSONL segments use `\n` line terminators (`\r` forbidden). Line 1 is the signed `AttestationBundleV1`. For each receipt line `seq >= 2`, `prev_receipt_sha256` equals `hex(SHA-256(previous_raw_line_bytes_without_newline))`.

### 3.4 `ballast.weight-manifest.v1`

- **Fields:** `schema_version` (`"ballast.weight-manifest.v1"`), `manifest_sha256`, `file_count`, `total_bytes`, `files` (`[{ "rel_path", "bytes", "sha256" }]` sorted ascending by `rel_path` UTF-8 bytes).
- **Root digest (`manifest_sha256`):** `hex(SHA-256(concat_over_sorted_files(u32_be(rel_path.len()) || rel_path_utf8 || u64_be(file_bytes) || file_sha256_32B)))`.

### 3.5 `ballast.evidence-bundle.v1`

- **Integrity hash (`bundle_sha256`):** `hex(SHA-256(b"ballast:evidence-bundle:v1\0" || canonical_json(EvidenceBundleCanonicalPayload)))`.
- **Exact canonical payload field order:**
  1. `schema_version`: `"ballast.evidence-bundle.v1"`
  2. `exported_at_unix`: `u64`
  3. `receipt_verifying_key_base64`: standard base64 32-byte Ed25519 key
  4. `audience_sha256`: `hex(SHA-256(verifying_key_32B))`
  5. `ledger_sha256`: `hex(SHA-256(seg0_bytes || seg1_bytes || ...))`
  6. `ledger_summary`: `{ "verified", "boot_bundle_verified", "assurance_tier", "fips_mode", "model_id", "model_manifest_sha256", "receipt_count", "last_seq", "head_sha256" }` (`head_sha256` serialized as `null` when `receipt_count == 0`)
  7. `boot_attestation`: `AttestationBundleV1`
- `EvidenceBundleV1` appends `bundle_sha256` after `boot_attestation`.

### 3.6 `oips.locality-signal.v1`

- **Fields:** `schema_version` (`"oips.locality-signal.v1"`), `assurance_tier`, `backend` (`"vllm" | "sglang" | "mlx" | "llama-cpp"`), `model_id`, `queue_depth`, `max_concurrency`, `prefix_block_digests` (`Vec<String>` keyed HMAC-SHA256 digests), `observed_at_unix`.
- **Header form:** `X-OIPS-Locality` carries `base64url_nopad(serde_json::to_vec(&OipsLocalitySignalV1))`.

### 3.7 `ballast.oags-issuer-keyring.v1` & `ballast.oags-revocations.v1`

- **Keyring (`ballast.oags-issuer-keyring.v1`, max 64 KiB):** `{ "schema_version": "ballast.oags-issuer-keyring.v1", "issuers": [{ "issuer_id": String, "verifying_keys_base64": [String] }] }`. Bounds: `1..=64` issuers, `1..=8` canonical standard-base64 Ed25519 keys per issuer, globally unique across all issuers, rejecting small-order/non-canonical points.
- **Revocations (`ballast.oags-revocations.v1`, max 8 MiB):** `{ "schema_version": "ballast.oags-revocations.v1", "revoked": [{ "issuer_id": String, "grant_id": String }] }`. Bounds: `<= 100_000` entries.

### 3.8 HPKE Envelopes & Canonical AAD Layouts (`ballast.hpke.v1` / `ballast.hpke.stream.v1`)

Ballast uses RFC 9180 HPKE Base Mode (`DHKEM(X25519, HKDF-SHA256)`, `HKDF-SHA256`, `AES-256-GCM`) with `info = b"ballast:hpke:v1"` (single-shot) or `info = b"ballast:hpke:stream:v1"` (streaming). Length-prefixed fields use 4-byte big-endian `u32` lengths (`lp(x) = u32_be(x.len()) || x`).

- **HPKE Request AAD v1 (`/v1/chat/completions`):**
  `b"ballast:hpke:req:v1\0" || lp(request_id) || lp(grant_id) || lp(tier_str) || u64_be(expires_at_unix) || lp(response_enc_pubkey_32B)`
- **HPKE Request AAD v2 (`/v1/completions`, `/v1/embeddings`, `/v1/responses`):**
  `b"ballast:hpke:req:v2\0" || lp(endpoint_path) || lp(request_id) || lp(grant_id) || lp(tier_str) || u64_be(expires_at_unix) || lp(response_enc_pubkey_32B)`
- **HPKE Response AAD (single-shot):**
  `b"ballast:hpke:resp:v1\0" || lp(request_id) || lp(grant_id) || lp(tier_str) || lp(request_enc_32B)`
- **HPKE Stream Chunk AAD:**
  `b"ballast:hpke:stream:chunk:v1\0" || lp(request_id) || lp(grant_id) || lp(tier_str) || lp(request_enc_32B) || u64_be(seq) || u8(fin)`

---

## 4. Deterministic Golden Vectors

All Ed25519 vectors below use the **RFC 8032 Section 7.1 Test 1** keypair (test-only):
- **PKCS#8 DER (hex):** `302e020100300506032b6570042204209d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60`
- **Verifying Key (32B hex):** `d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a`
- **Verifying Key (standard base64):** `11qYAYKxCrfVS/7TyWQHOg7hcvPapiMlrwIaaPcHURo=`
- **Audience (`sha256_hex(verifying_key)`):** `21fe31dfa154a261626bf854046fd2271b7bed4b6abe45aa58877ef47f9721b9`

These vectors are pinned and verified by `crates/ballast-crypto/src/golden_vectors_tests.rs`.

### 4.1 `oags.inference-grant.v1`

- **Canonical JSON (`raw_json`):**
  ```json
  {"schema_version":"oags.inference-grant.v1","grant_id":"grt_01J0000000000000000000001","tenant_id":"tenant-alpha","issuer_id":"issuer-1","audience":"21fe31dfa154a261626bf854046fd2271b7bed4b6abe45aa58877ef47f9721b9","allowed_models":["meta-llama-3-8b"],"min_assurance_tier":"sovereign-local","max_prompt_tokens":4096,"max_completion_tokens":512,"max_total_tokens_budget":100000,"not_before_unix":1765200000,"expires_at_unix":1765203600}
  ```
- **Signing bytes:** `b"ballast:oags:inference-grant:v1\0"` concatenated with `raw_json` above.
- **Ed25519 signature (64B hex):**
  `08e0af65f006c1d9923761debf4f6ae9e662b6aa864f236bb9cf74801596152b9c8cfb374f5df70d75dbe470b169dfdcabd498ebb94b954128c2e248c855a503`
- **`X-OAGS-Grant` envelope:**
  `eyJzY2hlbWFfdmVyc2lvbiI6Im9hZ3MuaW5mZXJlbmNlLWdyYW50LnYxIiwiZ3JhbnRfaWQiOiJncnRfMDFKMDAwMDAwMDAwMDAwMDAwMDAwMDAwMSIsInRlbmFudF9pZCI6InRlbmFudC1hbHBoYSIsImlzc3Vlcl9pZCI6Imlzc3Vlci0xIiwiYXVkaWVuY2UiOiIyMWZlMzFkZmExNTRhMjYxNjI2YmY4NTQwNDZmZDIyNzFiN2JlZDRiNmFiZTQ1YWE1ODg3N2VmNDdmOTcyMWI5IiwiYWxsb3dlZF9tb2RlbHMiOlsibWV0YS1sbGFtYS0zLThiIl0sIm1pbl9hc3N1cmFuY2VfdGllciI6InNvdmVyZWlnbi1sb2NhbCIsIm1heF9wcm9tcHRfdG9rZW5zIjo0MDk2LCJtYXhfY29tcGxldGlvbl90b2tlbnMiOjUxMiwibWF4X3RvdGFsX3Rva2Vuc19idWRnZXQiOjEwMDAwMCwibm90X2JlZm9yZV91bml4IjoxNzY1MjAwMDAwLCJleHBpcmVzX2F0X3VuaXgiOjE3NjUyMDM2MDB9.COCvZfAGwdmSN2Hev09q6eZitqqGTyNruc90gBWWFSucjPs3T133DXXb5HCxad_cq9SY67lLlUEowuJIyFWlAw`

### 4.2 `ballast.attestation.v1` (Single-Model)

- **Canonical payload JSON:**
  ```json
  {"schema_version":"ballast.attestation.v1","assurance_tier":"sovereign-local","hardware_tee":"none","fips_mode":false,"weight_verification":"pinned-local-dir","model_id":"meta-llama-3-8b","image_digest":null,"model_manifest_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","tls_spki_sha256":"dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd","hpke_public_key_base64":null,"receipt_verifying_key_base64":"11qYAYKxCrfVS/7TyWQHOg7hcvPapiMlrwIaaPcHURo=","nonce":"00112233445566778899aabbccddeeff","issued_at_unix":1765200000,"tee_quote_base64":null}
  ```
- **Signing bytes:** `b"ballast:attestation:v1\0"` concatenated with the canonical payload JSON above.
- **Ed25519 signature (64B hex):**
  `c27b620531ab5b9278773fa8cbd05fb9d3879727a8a571c0d2d3e0bd80e6f8f43275e6b10d3a58a3a4e4f7e8d5e8d3f8bd6a221742563f3f04bb1c797c26f00a`
- **Ed25519 signature (standard base64):**
  `wntiBTGrW5J4dz+oy9BfudOHlyeopXHA0tPgvYDm+PQydeaxDTpYo6Tk9+jV6NP4vWoiF0JWPz8Euxx5fCbwCg==`

### 4.3 `oags.inference-receipt.v1` (Single-Model)

- **Canonical payload JSON:**
  ```json
  {"schema_version":"oags.inference-receipt.v1","seq":1,"prev_receipt_sha256":null,"receipt_id":"rcp_01J0000000000000000000001","request_id":"req_01J0000000000000000000001","grant_id":"grt_01J0000000000000000000001","tenant_id_hmac":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","model_id":"meta-llama-3-8b","weight_verification":"pinned-local-dir","model_manifest_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","assurance_tier":"sovereign-local","fips_mode":false,"reserved_tokens":1536,"prompt_tokens":128,"completion_tokens":64,"outcome":"succeeded","response_envelope_sha256":null,"issued_at_unix":1765200012}
  ```
- **Signing bytes:** `b"ballast:oags:inference-receipt:v1\0"` concatenated with the canonical payload JSON above.
- **Ed25519 signature (64B hex):**
  `e2c91506d84213dd84d0d669b2e674007f3f6d5b74d088e18e549b3f914125ef497ae0ac3b5ed9b9a487debd677d6ea1acf258c68229a728375b4d6ed513e604`
- **Ed25519 signature (standard base64):**
  `4skVBthCE92E0NZpsuZ0AH8/bVt00IjhjlSbP5FBJe9JeuCsO17ZuaSH3r1nfW6hrPJYxoIppyg3W01u1RPmBA==`

### 4.4 `ballast.evidence-bundle.v1`

Derived from the 2-line ledger (`<signed_attestation_4_2>\n<signed_receipt_4_3>\n`) exported at `exported_at_unix = 1765200020`:
- **`ledger_sha256`:** `8656750dd2574146322aba2f84e4c9e00d3a9e01bbf95db0dbcbb5ae0d38c65f`
- **`head_sha256`:** `a8bd2c346001716a0489dc09c32a6b2c64469ae4cd6df0180aca67323c479b67`
- **`bundle_sha256`:** `b3d1cafaa11c34eec9487207e38169ec09c5651221166a580873352d225b8cc8`

### 4.5 HPKE AAD v1 & v2

Common inputs: `request_id = "req_01J0000000000000000000001"`, `grant_id = "grt_01J0000000000000000000001"`, `tier = "confidential-gpu"`, `expires_at_unix = 1765200300` (`0x000000006936d1ac`), `key32 = 0x000102...1f` (32 bytes):

- **Request AAD v1 (`/v1/chat/completions`, hex):**
  `62616c6c6173743a68706b653a7265713a7631000000001d7265715f30314a303030303030303030303030303030303030303030310000001d6772745f30314a3030303030303030303030303030303030303030303100000010636f6e666964656e7469616c2d677075000000006936d1ac00000020000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f`
- **Request AAD v2 (`/v1/completions`, hex):**
  `62616c6c6173743a68706b653a7265713a7632000000000f2f76312f636f6d706c6574696f6e730000001d7265715f30314a303030303030303030303030303030303030303030310000001d6772745f30314a3030303030303030303030303030303030303030303100000010636f6e666964656e7469616c2d677075000000006936d1ac00000020000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f`
- **Request AAD v2 (`/v1/embeddings`, hex):**
  `62616c6c6173743a68706b653a7265713a7632000000000e2f76312f656d62656464696e67730000001d7265715f30314a303030303030303030303030303030303030303030310000001d6772745f30314a3030303030303030303030303030303030303030303100000010636f6e666964656e7469616c2d677075000000006936d1ac00000020000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f`
- **Request AAD v2 (`/v1/responses`, hex):**
  `62616c6c6173743a68706b653a7265713a7632000000000d2f76312f726573706f6e7365730000001d7265715f30314a303030303030303030303030303030303030303030310000001d6772745f30314a3030303030303030303030303030303030303030303100000010636f6e666964656e7469616c2d677075000000006936d1ac00000020000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f`
- **Response AAD (hex):**
  `62616c6c6173743a68706b653a726573703a7631000000001d7265715f30314a303030303030303030303030303030303030303030310000001d6772745f30314a3030303030303030303030303030303030303030303100000010636f6e666964656e7469616c2d67707500000020000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f`
- **Stream Chunk AAD Prefix (hex):**
  `62616c6c6173743a68706b653a73747265616d3a6368756e6b3a7631000000001d7265715f30314a303030303030303030303030303030303030303030310000001d6772745f30314a3030303030303030303030303030303030303030303100000010636f6e666964656e7469616c2d67707500000020000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f`
