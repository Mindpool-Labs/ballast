# Spec 04 — Phase 4: Multi-GPU Attestation Vectors, Offline Intel PCS Collateral & Optional Control-Plane/OIPS Adapters

- **Status:** Specification (`v0.4.0-dev` — Pass 3 Final)
- **Branch:** `dev`
- **Scope:**
  1. **Multi-GPU `confidential-gpu` Attestation Vectors (`1..=16` GPUs):** Backward-compatible multi-GPU DMTF SPDM 1.2 evidence vectors with policy-pinned `expected_gpu_count`, unique leaf cert/key/transcript enforcement, canonical sorted multi-GPU `report_data` v3 chaining, and 2 MiB attestation client cap.
  2. **Offline Intel PCS Signed `TCBInfo` & `QEIdentity` Collateral (`crates/ballast-attest/src/pcs.rs`):** Pure-Rust (`unsafe_code = "forbid"`, zero new crates, `git diff --exit-code Cargo.lock` for external deps) verification of Intel PCS v3 `tcbInfo` and v2 `enclaveIdentity` (`TD_QE`) with fail-closed `--accept-unevaluated-tcb` mirror of `--accept-unevaluated-revocation`, nested PCK SGX extension ASN.1 parsing, and rollback-resistant `min_tcb_evaluation_data_number`.
  3. **Optional Air-Gap-Safe Adapters (`crates/ballast-proxy` & `crates/ballast` CLI):**
     - **Attested Weight Key Release (`HttpAttestedKeyProvider`):** Two-step challenge-response (`GET /v1/kms/challenge` → `POST /v1/kms/release`) over TLS 1.3 + `WebPkiServerVerifier` + constant-time leaf SPKI pin on the exact request connection, dedicated KMS-release X25519 keypair, distinct `KmsBootstrapPinned` bundle mode (rejected on serving `/.well-known/attestation`), and RFC 9180 HPKE Base mode decryption into `SecretBytes` (`ZeroizeOnDrop`) for `ramfs` unsealing.
     - **Content-Free OIPS Locality Sink (`--oips-export-url`) & OAGS Receipt Sink (`--oags-receipt-export-url`):** Opt-in, bounded (`mpsc::channel(256)`), non-blocking TLS 1.3 exporters (zero redirects, zero proxy env vars, optional SPKI pin, atomic drop counter).
- **Explicit Non-Goals (Recorded Architectural Boundaries):**
  - NVSwitch/NVLink fabric attestation and kernel-level PCIe device-to-backend fd binding (mitigated by pinning CVM guest `MEASUREMENT`/`MRTD`/`RTMR` and `GpuPolicy.expected_gpu_count`; fabric attestation is deferred).
  - Online OCSP / CRL / Intel PCS network fetching (Intel PCS collateral stays strictly offline files).
  - Unencrypted HTTP (`http://`) or outbound connections when optional adapter flags are omitted (Ballast remains 100% air-gap standalone by default).
  - Compatibility of `v0.1.0` verifiers with multi-GPU bundles (`v0.1.0` uses `deny_unknown_fields` and fails closed on `additional_gpu_attestations`).

---

## 1. Hard Trust Boundaries & Invariants (Phase 4 Additions)

1. **Multi-GPU Count Pinning, Uniqueness & Canonical Binding:**
   - `GpuPolicy` adds `#[serde(default = "default_expected_gpu_count")] pub expected_gpu_count: u8` (`1..=16`, default `1` for v0.1.0 policy compatibility). `TeePolicy::validate()` rejects `0` or `> 16`.
   - `GpuAttestationEvidenceV1.device_count` allows `1..=16`. When `device_count == 1`, `additional_gpu_attestations` MUST be `None` (byte-for-byte identical to `v0.1.0`). When `device_count > 1`, `additional_gpu_attestations` MUST be `Some(vec)` with exact length `usize::from(device_count - 1)`, matching `device_count` and `gpu_architecture` across all entries.
   - `verify_confidential_gpu` enforces `all_gpus.len() == usize::from(gpu_policy.expected_gpu_count)`. Any single GPU verification failure rejects the entire batch.
   - Across all verified GPUs in the batch, ALL of the following MUST be strictly unique: `(issuer_raw_der, serial_bytes)`, leaf SPKI bytes, full leaf DER bytes, and `spdm_l1_l2` bytes.
   - For `N == 1`, `gpu_binding_sha256` uses `build_gpu_binding_input(spdm_l1_l2, leaf_cert_der)` unchanged. For `N > 1`, entries are sorted canonically by `leaf_cert_der` ascending and hashed via `build_gpu_binding_multi_input`: `b"ballast:gpu-bind-multi:v1\0" || u32_be(N) || [u32_be(spdm_l1_l2.len()) || spdm_l1_l2 || u32_be(leaf_cert_der.len()) || leaf_cert_der]...`.
2. **Fail-Closed Intel PCS Collateral & Role Separation (`pcs.rs`):**
   - `TcbCollateralPolicy { EnforcePcs, AcceptUnevaluated }`: on TDX (`confidential-cpu` or `confidential-gpu`), missing the 3 PCS inputs (`--intel-tcb-info-json`, `--intel-qe-identity-json`, `--intel-tcb-signing-chain-pem`) fails closed unless `--accept-unevaluated-tcb` is explicitly passed (CLI prints `tcb: unevaluated` to stderr). Partial combinations (1 or 2 of 3) OR combining `--accept-unevaluated-tcb` with any PCS file ALWAYS fail closed at `OfflinePkiConfig::from_pem`.
   - `CertRole::IntelTcbSigning`: anchored strictly in the pinned `--intel-root-pem` and subject to the same CRL / `--accept-unevaluated-revocation` rule; depth MUST be exactly 2 (leaf directly signed by Intel Root CA), subject MUST have exactly one CN equal to exact `"Intel SGX TCB Signing"`, leaf MUST NOT carry `OID_INTEL_SGX_PCK` (`1.2.840.113741.1.13.1`), `KeyUsage::digital_signature()`, ECDSA P-256 (`65B` point). `CertRole::IntelPck` rejects any leaf with CN `"Intel SGX TCB Signing"`.
   - Strict bounded JSON scanner (`<= 512 KiB`, max nesting depth `32`, zero indexing/unchecked arithmetic, string/escape-aware, rejects duplicate object keys at EVERY nesting depth, requires exact 128-hex `"signature"`). Verifies `ECDSA_P256_SHA256_FIXED` over the exact raw UTF-8 slice of `"tcbInfo"` / `"enclaveIdentity"`, and deserializes policy fields strictly from that exact verified slice.
   - Strict RFC 3339 UTC timestamp parser (`YYYY-MM-DDTHH:MM:SSZ`, leap-year/day-of-month bounds, checked epoch math) enforces `issueDate <= now_unix <= nextUpdate`. `TdxPolicy.min_tcb_evaluation_data_number: Option<u32>` (when set) enforces `>= floor` on BOTH `tcbInfo.tcbEvaluationDataNumber` and `enclaveIdentity.tcbEvaluationDataNumber`.
   - `TdxPolicy.allowed_tcb_statuses`: defaults to `["UpToDate"]` (rejects empty or unknown status strings; `SWHardeningNeeded` is accepted ONLY when explicitly listed in policy).
   - **Exact TCBInfo v3 & TDX Module Identity Matching:** Require `tcbInfo.id == "TDX"`, `tcbInfo.version == 3`. Parse PCK leaf SGX extension (`1.2.840.113741.1.13.1`) via bounded nested ASN.1 parser extracting unique FMSPC (`…13.1.4`, 6B), PCEID (`…13.1.3`, 2B), 16 SGX TCB components (`…13.1.2.1..16`, u8), and PCESVN (`…13.1.2.17`, u16). Require `tcbInfo.fmspc == pck_fmspc` and `tcbInfo.pceId == pck_pceid`. Select the **first** `tcbLevel` (Intel-signed newest-first order) where all 16 `pck_sgx_tcb[i] >= level.sgxtcbcomponents[i]`, `pck_pcesvn >= level.pcesvn`, AND all 16 quote `TEE_TCB_SVN[i]` (`quote[48..64]`) `>= level.tdxtcbcomponents[i]`. Immediately evaluate THAT first matching level's `tcbStatus` against `allowed_tcb_statuses` (never fall through to a lower level!). Additionally, for versioned TDX modules (`TEE_TCB_SVN[1] > 0`), look up `id == format!("TDX_{:02X}", tee_tcb_svn[1])` in `tcbInfo.tdxModuleIdentities` (fail closed if absent), verify `mrsigner` & masked `attributes` against quote `MRSIGNERSEAM` (`quote[112..160]`) & `SEAMATTRIBUTES` (`quote[160..168]`), select the first module `tcbLevel` with `TEE_TCB_SVN[0] >= level.isvsvn`, and verify its `tcbStatus` against `allowed_tcb_statuses`!
   - **Exact QEIdentity v2 Matching (`id == "TD_QE"`, `version == 2`):** BOTH `TdxPolicy.expected_qe_mrsigner` AND PCS `enclaveIdentity.mrsigner` must match `qe_report.mrsigner`; verify `(qe_report.miscselect & mask) == (id.miscselect & mask)`, `(qe_report.attributes & mask) == (id.attributes & mask)`, `isvprodid == 2`, and select the **first** `tcbLevel` with `qe_report.isvsvn >= level.isvsvn` and verify its `tcbStatus` against `allowed_tcb_statuses`.
3. **Attested KMS Weight Key Release (Two-Step Challenge, Dedicated Key & Bootstrap Mode):**
   - Rejected on `sovereign-local` (requires `ConfidentialCpu` or `ConfidentialGpu` + `--sealed-weights-archive` + `--ram-weights-dir` + `--expected-weight-sha256` + mandatory `--weight-kms-ca-cert` + mandatory `--weight-kms-pin-spki`; mutually exclusive with `--weight-dek-file`).
   - **Explicit Staged Bootstrap Order in `ProxyState::new`:**
     1. Validate config & disable core dumps.
     2. Build TLS 1.3 server config (enforcing `fips_active == true` on confidential tiers).
     3. Select & probe hardware TEE provider with fresh 64-byte CSPRNG challenge.
     4. Generate instance Ed25519 keypair + **dedicated ephemeral KMS-release X25519 keypair** (separate from serving HPKE keypair).
     5. Over ONE TLS 1.3 connection (`WebPkiServerVerifier` from `--weight-kms-ca-cert` + mandatory constant-time leaf SPKI SHA-256 check on the live peer cert BEFORE writing any HTTP bytes, `TLS13` only, FIPS-verified on confidential tiers, 10s total deadline, 64 KiB response cap, zero redirects, zero proxy env vars):
        - `GET /v1/kms/challenge` → `KmsChallengeResponseV1 { schema_version, challenge_nonce_hex, key_id, expires_at_unix }`. Validate `schema_version`, `challenge_nonce_hex` (32–128 lowercase hex), `key_id` (1–128 ASCII `[a-zA-Z0-9._-]`), and `expires_at_unix` (`effective_now < expires_at_unix <= effective_now + 300`).
        - Build a **bootstrap-only** `AttestationBundleV1` (`WeightVerificationMode::KmsBootstrapPinned`, `model_manifest_sha256 = expected_weight_sha256`, `nonce = challenge_nonce_hex`, `hpke_public_key_base64 = kms_hpke_pub_32`, hardware TEE quote(s) bound to that transcript). **Serving `GET /.well-known/attestation` and `ballast attest` MUST reject `WeightVerificationMode::KmsBootstrapPinned` fail-closed!**
        - `POST /v1/kms/release` with `WeightKeyReleaseRequestV1 { schema_version, key_id, expected_weight_sha256, attestation_bundle }`. (The KMS verifies `attestation_bundle.model_manifest_sha256 == expected_weight_sha256`, verifies hardware quote & policy authorization for `key_id`, and atomically consumes the unexpired one-use challenge before sealing.)
        - Receive `WeightKeyReleaseResponseV1 { schema_version, key_id, enc_base64, ciphertext_base64 }`; require `response.key_id == challenge.key_id`.
        - Decrypt using RFC 9180 Base mode `(DHKEM(X25519, HKDF-SHA256), HKDF-SHA256, AES-256-GCM)` with `info = b"ballast:kms-dek:v1\0" || key_id.as_bytes()` and AAD = `b"ballast:kms-dek:v1\0" || u32_be(key_id.len()) || key_id || u32_be(64) || expected_weight_sha256_ascii || u32_be(nonce.len()) || challenge_nonce_hex_ascii || u32_be(32) || kms_hpke_pub_32 || u32_be(64) || sha512(attestation_bundle.payload().signing_bytes()?)`. (Mode-base HPKE authenticity rests on the SPKI-pinned TLS 1.3 channel + AES-256-GCM authentication during archive unsealing.)
     6. Unseal sealed archive into `ramfs` via `unseal_weights_to_ram`, verifying actual unsealed digest == `expected_weight_sha256` bit-for-bit, dropping & zeroizing the KMS HPKE keypair and DEK.
     7. Run `validate_startup` with `WeightVerificationMode::RamOnlyUnsealed`.
     8. Generate the **serving** HPKE keypair and build final `AttestationConfig::from_verified(&weights)`.
   - `HttpAttestedKeyProvider` executes its async TLS/HTTP exchange on a dedicated `std::thread::spawn` with a `current_thread` Tokio runtime and bounded 10s join so `WeightKeyProvider::load_dek()` stays safely sync without nested `block_on`. A join/network timeout is fatal to startup and all thread-owned secrets use `ZeroizeOnDrop`.
4. **Content-Free, Uncorrelated, Non-Blocking OIPS & OAGS Exporters:**
   - `--oags-receipt-export-url` REQUIRES `--receipt-log-dir` (local fsync log is authoritative; remote sink is best-effort).
   - Both sinks require `https://` + `--*-ca-cert <PEM>`, support optional `--*-pin-spki <64_HEX>`, enforce TLS 1.3-only, zero redirects, zero proxy env vars, 3s timeout, 64 KiB response cap, bounded `mpsc::channel(256)` with `try_send`, atomic drop counter, and rate-limited error logging (never logging bodies/keys).
   - Exporters are spawned in `run_serve` (async) and passed as optional `ExportHandles` into `ProxyState`.
   - `OipsLocalitySignalV1` stays strictly uncorrelated with OAGS (zero `request_id`, `receipt_id`, `grant_id`, or `audience` fields). Receipts contain only content-free governance metadata (tenant HMAC, token counts, model/tier, timing, outcome).

---

## 2. Wire Schemas (`crates/ballast-core`)

- `WeightVerificationMode`: add `KmsBootstrapPinned` (`"kms-bootstrap-pinned"`). `validate_startup` rejects `KmsBootstrapPinned` on all tiers (it is strictly for pre-unseal KMS bootstrap bundles!).
- Constants: `MAX_GPU_DEVICES = 16`, `GPU_BIND_MULTI_V1_DOMAIN`, `GPU_ATTEST_BATCH_SCHEMA_VERSION`, `KMS_CHALLENGE_SCHEMA_VERSION`, `KMS_DEK_RELEASE_SCHEMA_VERSION`, `KMS_DEK_AAD_DOMAIN`.
- `AttestationBundlePayloadV1` & `AttestationBundleV1`: add `#[serde(default, skip_serializing_if = "Option::is_none")] pub additional_gpu_attestations: Option<Vec<GpuAttestationEvidenceV1>>` as the **last field** (both `payload()` and `into_signed()` copy it).
- Add `GpuAttestBatchResponseV1`, `KmsChallengeResponseV1`, `WeightKeyReleaseRequestV1`, `WeightKeyReleaseResponseV1`, `build_gpu_binding_multi_input`, `build_kms_dek_info`, `build_kms_dek_aad`.

---

## 3. Crate-Level Design

- **`crates/ballast-attest`:**
  - `pcs.rs`: strict bounded JSON scanner, RFC 3339 UTC parser, nested PCK SGX ASN.1 parser, `verify_intel_qe_identity`, `verify_intel_tcb_info`, `evaluate_tdx_pcs_collateral`.
  - `verify.rs`: `CertRole::IntelTcbSigning`, `TcbCollateralPolicy`, `TdxPolicy.allowed_tcb_statuses` / `min_tcb_evaluation_data_number`, `GpuPolicy.expected_gpu_count`, multi-GPU uniqueness + sorted `build_gpu_binding_multi_input`, `VerifiedConfidentialGpu.gpus: Vec<VerifiedGpuEvidence>`, `OfflinePkiConfig::tcb_evaluated()`.
  - `provider.rs` & `service.rs`: `GpuEvidenceCollector::collect_all`, `NvidiaCcSocketCollector` batch response (`<= 1_048_576` B), `VerifiedTee.additional_gpu_attestations`, `AttestationConfig::from_kms_bootstrap_pinned(...)` (strictly for KMS bootstrap, rejected by `AttestationService::new` for serving).
- **`crates/ballast-proxy`:**
  - `kms.rs`: `KmsConfig`, `HttpAttestedKeyProvider` (two-step challenge-response over single SPKI-pinned TLS 1.3 connection via `hyper::client::conn::http1` + `tokio_rustls`, dedicated `std::thread` runtime).
  - `export.rs`: `SinkConfig`, `ExportHandles`, `spawn_exporters` (OIPS + OAGS background TLS 1.3 tasks with drop counters).
  - `config.rs`, `state.rs`, `router.rs`: `WeightSource::KmsSealedRamArchive`, staged bootstrap in `ProxyState::new`, non-blocking `try_send` hooks (OAGS strictly after durable log fsync).
- **`crates/ballast` CLI:**
  - `serve` & `attest`: add `--intel-tcb-info-json`, `--intel-qe-identity-json`, `--intel-tcb-signing-chain-pem`, `--accept-unevaluated-tcb`; `serve` also adds `--weight-kms-url`, `--weight-kms-ca-cert`, `--weight-kms-pin-spki`, `--oips-export-url`, `--oips-ca-cert`, `--oips-pin-spki`, `--oags-receipt-export-url`, `--oags-receipt-ca-cert`, `--oags-receipt-pin-spki`.
  - `attest_client.rs`: reject `WeightVerificationMode::KmsBootstrapPinned`, raise `MAX_ATTESTATION_RESPONSE_BYTES` to `2 * 1024 * 1024`, print `tcb: unevaluated` when `--accept-unevaluated-tcb` is active.

---

## 4. Verification & Test Plan

- **`ballast-core`:** Multi-GPU `AttestationBundleV1` (`device_count == 1` vs `2..=16`, `0`/`17` rejected), `KmsBootstrapPinned` rejected by `validate_startup`, `GpuAttestBatchResponseV1`, KMS wire schemas & AAD builders.
- **`ballast-attest`:** Multi-GPU 2-GPU & 4-GPU `GpuCcProvider` / `OfflinePkiQuoteVerifier` (cloned leaf cert/SPKI/SPDM rejected, wrong `expected_gpu_count` rejected, reordered GPUs produce same canonical hash); `pcs.rs` static `openssl` Intel TCB Signing cert + signed `TCBInfo`/`QEIdentity` fixtures (valid, tampered byte, duplicate key at depth, expired `nextUpdate`, rolled-back `tcbEvaluationDataNumber`, first-matching revoked level with lower `UpToDate` level rejected, PCK cert rejected as `IntelTcbSigning`, partial PCS inputs rejected, `--accept-unevaluated-tcb` override).
- **`ballast-proxy` & `ballast` CLI:** Local TLS 1.3 mock KMS server enforcing two-step challenge + SPKI pin + HPKE DEK release into `ramfs` (wrong pin receives zero payload bytes, tampered AAD fails, `KmsBootstrapPinned` rejected by `ballast attest`); local TLS 1.3 mock OIPS & OAGS sinks verifying field allowlists, zero outbound records when durable log write fails, and zero sockets when flags omitted; full `cargo fmt`, `cargo clippy --offline --locked --workspace --all-targets -- -D warnings`, `cargo test --offline --locked --workspace`, and `--features fips` gates.
