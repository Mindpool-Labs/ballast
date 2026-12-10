# Phase 9: Multi-LoRA Attested Routing, Content-Free Latency Histograms, & `v1.0.0` Freeze

**Target Release:** `v1.0.0`
**License:** Apache-2.0 (`SPDX-License-Identifier: Apache-2.0`)
**Workspace MSRV:** Rust `1.88`, `--offline --locked`, zero new external crates

---

## 1. Objective & Scope

Phase 9 delivers enterprise multi-tenant LoRA routing, SRE latency observability, turnkey H100/B200 `nvattest` deployment documentation, adversarial parser coverage, and the formal `v1.0.0` wire-format freeze:

1. **Workstream A — Multi-LoRA Attested Adapter Routing:**
   - Allows one Ballast instance serving a pinned base model to expose up to `32` startup-measured LoRA adapters (`--lora-adapter <adapter_id>=<weights_dir>:<expected_sha256>`), enforcing strict tenant-scoped `allowed_models` in `OagsInferenceGrantV1` (including filtered `GET /v1/models` discovery), per-tenant/per-adapter KV cache isolation, and binding every adapter's SHA-256 digest into `AttestationBundleV1` and `InferenceReceiptV1`.
2. **Workstream B — Content-Free Latency Histograms in Operator `/metrics`:**
   - Adds lock-free, fixed-bucket Prometheus histograms (`ballast_request_duration_seconds`, `ballast_ttft_seconds`) strictly behind the operator-only `0o600` `--metrics-token-file` boundary, labeled solely by fixed enums (`route`, `transport`).
3. **Workstream C — NVIDIA `nvattest` Deployment Kit, Per-Crate Adversarial Parser Tests, & `v1.0.0` Wire-Format Freeze:**
   - Clean-room `deploy/nvidia-cc/` runbook and strictly valid JSON `TeePolicy` templates (comments in README only, never inside `TeePolicy` JSON).
   - Deterministic adversarial parser unit tests inside each owning crate (`ballast-core`, `ballast-crypto`, `ballast-attest`, `ballast-proxy`, `ballast-gpu-collector`)—zero new workspace crates.
   - Formal `docs/wire-compatibility.md` with exact canonical signing byte rules and golden vectors for all `v1` schemas.

### Explicit Non-Goals
- No dynamic hot-loading or runtime remapping of LoRA adapters (all adapters are measured at startup and bound statically for the lifetime of the boot).
- No separate `fuzz/` Cargo workspace member or new external dependencies.
- No per-tenant, per-model, or per-grant labels in Prometheus `/metrics`.

---

## 2. Hard Invariants

1. **Workspace Lints:** Every crate inherits `[lints] workspace = true` (`unsafe_code = "forbid"`, `clippy::all = "deny"`, `unwrap_used = "deny"`, `expect_used = "deny"`, `panic = "deny"`, `arithmetic_side_effects = "deny"`, `indexing_slicing = "deny"`, `cast_possible_truncation = "deny"`).
2. **Honest Hardware TEE Binding & Schema Compatibility:**
   - Hardware TEE `report_data` binds the TEE-resident attestation signing key (alongside `tls_spki_sha256` and `hpke_public_key`), and that attested Ed25519 key signs `AttestationBundlePayloadV1` including `lora_adapters`. (Ballast does **not** claim `report_data` directly hashes adapter digests outside the signed bundle.)
   - **Explicit Compatibility Statement:** `AttestationBundlePayloadV1` and `InferenceReceiptPayloadV1` use `#[serde(deny_unknown_fields)]`. Therefore:
     - Single-model deployments (empty `lora_adapters`, `adapter_manifest_sha256: None`) omit both fields on the wire (`skip_serializing_if`) and remain **100% byte-for-byte wire-compatible** with `v0.5–v0.10` verifiers.
     - Multi-LoRA deployments populate `lora_adapters` and `adapter_manifest_sha256` and require `v1.0.0+` verifiers (older strict verifiers fail closed on unknown fields, which is safer than silently ignoring adapter bindings).
3. **Backend Adapter Binding & Trust Boundary (Honest Statement):**
   - Measuring an adapter directory and confirming upstream `/v1/models` advertises `adapter_id` does **not** by itself prove an externally started engine mapped `adapter_id` to that exact directory path.
   - **Supervised `sovereign-local` (`--spawn-bin`):** Extend `supervisor.rs` with a deterministic `{BALLAST_LORA_MODULES}` placeholder (expanding to `<id1>=<dir1> <id2>=<dir2>` from the verified startup adapters) and add `VLLM_ALLOW_RUNTIME_LORA_UPDATING` to `DENIED_ENV_EXACT`, so Ballast itself binds the exact measured directories to the backend process.
   - **Externally launched / confidential enclave units (`confidential-cpu`, `confidential-gpu`):** Uses the exact same trust model as base model weights—Ballast verifies the immutable read-only / `ramfs` adapter directories against pinned SHA-256 digests at startup, while the measured enclave image / systemd unit statically pins `--lora-modules <id>=<ram_dir>/<id>` without dynamic LoRA loading (documented honestly as a measured-enclave configuration invariant alongside `ballast.service`). Confidential multi-LoRA startup refuses backends (`llama-cpp`, `mlx`) that lack per-request adapter selection + per-tenant/per-adapter KV isolation.
   - On `vLLM` (primary multi-LoRA backend): `cache_salt` HMAC derives `HMAC-SHA256(boot_salt_key, tenant_id || "\0" || resolved_model_id)` so KV prefix blocks are isolated across BOTH tenants and adapters!

---

## 3. Workstream A — Multi-LoRA Attested Adapter Routing (`crates/ballast-core/src/schema.rs`, `crates/ballast-crypto/src/{ledger.rs,evidence.rs}`, `crates/ballast-proxy/src/{config.rs,grant.rs,state.rs,route.rs,router.rs,upstream.rs,sse.rs,receipt.rs}`, `crates/ballast/src/{commands.rs,request_client.rs}`)

### 3.1 CLI Parse Rule & Startup Measurement
- Repeatable flag on `ServeArgs` (max `32` entries): `--lora-adapter <spec>`
- **Unambiguous Parse Rule:** Split on the first `=` into `(adapter_id, rhs)`, then split `rhs` on the **last** `:` into `(weights_dir, expected_sha256)` (allowing paths without `:` on Unix and rejecting empty components or non-64-hex digests).
  - `adapter_id`: `1..=128` ASCII `[a-zA-Z0-9._-]`, opaque non-sensitive identifier (must not contain `/`, `\`, `:`, `=`, or `..`; must not equal `model_id` or duplicate another `adapter_id`).
  - `expected_sha256`: mandatory 64-character lowercase hex digest.
- Startup measures every adapter directory via `verify_weights_path(weights_dir, Some(expected_sha256))` (enforcing `ramfs` on confidential tiers), verifies upstream `GET /v1/models` advertises `model_id` AND every configured `adapter_id`, and sorts `MeasuredAdapterV1` deterministically by `adapter_id`.

### 3.2 Schema Extensions & Canonical Signing (`crates/ballast-core/src/schema.rs`)
```rust
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasuredAdapterV1 {
    pub adapter_id: String,
    pub manifest_sha256: String,
}
```
- Wire & Payload Mapping (all 8 touchpoints required for exact signature parity):
  1. `AttestationBundlePayloadV1::lora_adapters` (`#[serde(default, skip_serializing_if = "Vec::is_empty")]`)
  2. `AttestationBundleV1::lora_adapters` (`#[serde(default, skip_serializing_if = "Vec::is_empty")]`)
  3. `AttestationBundleV1::payload()` — maps `lora_adapters` into payload
  4. `AttestationBundlePayloadV1::into_signed()` — maps `lora_adapters` into wire bundle
  5. `InferenceReceiptPayloadV1::adapter_manifest_sha256` (`#[serde(default, skip_serializing_if = "Option::is_none")]`)
  6. `InferenceReceiptV1::adapter_manifest_sha256` (`#[serde(default, skip_serializing_if = "Option::is_none")]`)
  7. `InferenceReceiptV1::payload()` — maps `adapter_manifest_sha256` into payload
  8. `InferenceReceiptPayloadV1::into_signed()` — maps `adapter_manifest_sha256` into wire receipt
  - Validate `lora_adapters` sorted strictly ascending by `adapter_id` (no duplicates), `<= 32` entries, valid opaque `adapter_id`, valid 64-char hex `manifest_sha256`, and valid 64-char hex `adapter_manifest_sha256` when `Some`.

### 3.3 Unified Admission, Dispatch (`Plan.model`), Discovery & Verification Rule
- **`Plan.model` & `Plan.adapter_manifest_sha256`:** Carry the single validated target model `(model: String, adapter_manifest_sha256: Option<String>)` inside `Plan` and thread it explicitly through:
  - `router.rs` (upstream request body `"model"`, non-streaming sanitizer `expected_model`, `ReceiptBase`),
  - `chat.rs` (`apply_backend_isolation` HMAC `cache_salt` includes `Plan.model`),
  - `sse.rs` (streaming `expected_model` check),
  - `upstream.rs` (startup verification of base + all configured adapters).
- **Grant-Filtered `GET /v1/models` & Adapter-ID Visibility:** Both `ballast serve` and `ballast client-proxy` filter `GET /v1/models` to `[model_id, ...lora_adapters]` intersected with the authenticated grant's `allowed_models` for least-privilege SDK convenience. Note explicitly that `lora_adapters` is **public** to any caller able to reach `GET /v1/attestation` (required for receipt verification); therefore `adapter_id` values MUST be opaque, non-sensitive identifiers (e.g., `lora_01`), never customer names or confidential project slugs.
- **One Unified Receipt Verification Rule** (enforced identically in `ballast_crypto::ledger`, `ballast_crypto::evidence`, `request_client::verify_receipt_checks`, and `client-proxy`):
  1. Every receipt MUST satisfy `receipt.model_manifest_sha256 == boot.model_manifest_sha256`.
  2. **Base model receipt:** `receipt.model_id == boot.model_id` AND `receipt.adapter_manifest_sha256.is_none()`.
  3. **Adapter receipt:** `receipt.adapter_manifest_sha256` is `Some(digest)` AND `boot.lora_adapters` contains an entry with `adapter_id == receipt.model_id && manifest_sha256 == digest`.
  4. Any other combination fails closed (`CryptoError::Ledger` / `RequestClientError::InvalidReceipt`).
  5. Online clients (`request_client`, `client-proxy`) additionally assert `receipt.model_id == requested_model`.

---

## 4. Workstream B — Content-Free Latency Histograms (`crates/ballast-proxy/src/{metrics.rs,router.rs,stream.rs}`)

- **Operator-Only Boundary:** Histograms are exposed strictly on `GET /metrics`, which remains disabled (`501`) unless `--metrics-token-file` (`0o600` operator bearer token) is configured—never exposed to tenant grants.
- **Lock-Free Fixed Buckets:**
  - Fixed upper bounds (seconds): `[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0]` (`14` finite buckets + `+Inf`).
  - Each series tracks `buckets: [AtomicU64; 14]`, `inf_count: AtomicU64`, and `sum_micros: AtomicU64`.
  - When rendering Prometheus 0.0.4 text: read each finite bucket once, take a single snapshot of `inf_count` to emit **both** `le="+Inf"` and `_count` (guaranteeing `bucket[+Inf] == _count` and cumulative `le` monotonicity!).
- **Series & Strict Enum Labels:**
  - `ballast_request_duration_seconds_{bucket,sum,count}{route="...",transport="..."}`
  - `ballast_ttft_seconds_{bucket,sum,count}{route="...",transport="..."}` (recorded on first sanitized SSE token/delta frame for streaming `chat`, `completions`, `responses`).
  - Labels strictly derived from fixed Rust enums (`Route`, `bool` hpke)—rejected paths, headers, and model IDs can never enter `/metrics`.

---

## 5. Workstream C — `deploy/nvidia-cc/`, Per-Crate Adversarial Tests, & `v1.0.0` Wire Freeze

1. **`deploy/nvidia-cc/`:**
   - `deploy/nvidia-cc/README.md`: Step-by-step H100/B200 Confidential Computing runbook (`ballast-gpu-collector --check-host`, pinned `nvattest` helper SHA-256 generation, systemd unit wiring, offline NVIDIA/AMD/Intel PKI + CRL + `TeePolicy` bundle creation, and explanations of every `TeePolicy` field).
   - `deploy/nvidia-cc/tee-policy-h100.example.json` and `deploy/nvidia-cc/tee-policy-b200.example.json`: Strictly valid `TeePolicy` JSON files containing **zero** comment/unknown keys (verified by a unit test that deserializes both files directly into `TeePolicy`!).
2. **Per-Crate Deterministic Adversarial Parser Tests:**
   - Add `#[cfg(test)]` adversarial parser modules directly inside `ballast-core`, `ballast-crypto`, `ballast-attest`, `ballast-proxy`, and `ballast-gpu-collector` so `pub(crate)` parsers (`sse.rs`, `responses.rs`, `chat.rs`, `spdm.rs`, `sealed_weights.rs`, `parse_json_no_duplicate_keys`, `nvidia_cc.rs`) are exercised thoroughly with malformed UTF-8, deep nesting, duplicate keys, huge numbers, truncated frames, and boundary sizes—with zero new workspace crates.
3. **`docs/wire-compatibility.md` + Complete Golden Vectors:**
   - Freezes all `v1` wire schemas (`oags.inference-grant.v1`, `oags.inference-receipt.v1`, `ballast.attestation.v1`, `ballast.weight-manifest.v1`, `ballast.evidence-bundle.v1`, `oips.locality-signal.v1`, `ballast.oags-issuer-keyring.v1`, `ballast.oags-revocations.v1`, HPKE AAD v1/v2).
   - Documents exact canonical signing bytes (deterministic struct field order, `skip_serializing_if` vs `null` handling) and ships golden test vectors (`payload`, canonical signing bytes, and Ed25519 signature / AAD bytes) in `crates/ballast-crypto` covering **every** signed `v1` schema (grant, single-model attestation, multi-LoRA attestation, single-model receipt, multi-LoRA receipt, evidence bundle) plus HPKE AAD v1 and v2.

---

## 6. Verification Plan
1. `cargo fmt --all --check`, stable + MSRV `1.88.0` `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`.
2. Dedicated tests for:
   - Multi-LoRA: `--lora-adapter` parser edge cases, startup measurement & `ramfs` confidential check, concurrent two-tenant requests to distinct adapters with KV `cache_salt` isolation, grant-filtered `/v1/models`, mixed base + adapter receipts across rotated ledger segments (`verify-ledger`, `export-evidence`, `verify-evidence`), and golden signature vectors (legacy + adapter-enabled + tampered/stripped adapter).
   - Histograms: cumulative `le` monotonicity, `le="+Inf" == _count`, `sum` accuracy, and log-canary verification confirming zero tenant/model/path leakage in `/metrics`.
   - `deploy/nvidia-cc/tee-policy-*.example.json` deserialization test + all per-crate adversarial parser suites.
