# Spec 03 — Phase 3: Confidential-GPU (`sev-snp-h100`, `tdx-h100`, `sev-snp-b200`, `tdx-b200`) & Offline Vendor PKI Verification

- **Status:** Specification (`v0.3.0-dev` — Pass 3 Final)
- **Branch:** `dev`
- **Scope:** Tier C3 (`confidential-gpu`, Linux-only) dual CPU + GPU hardware attestation (`GpuCcProvider` composing Linux `configfs-tsm` CPU quotes with `0o600` UDS NVIDIA Confidential Computing DMTF SPDM 1.2 GPU evidence), cryptographic CPU-over-GPU transcript chaining (`report_data` v3), mandatory startup & runtime PKI + `TeePolicy` verification, and pure-Rust offline vendor PKI X.509/CRL/quote verification (AMD SEV-SNP VCEK/ARK, Intel TDX v4 PCK/TD_QE, NVIDIA GPU CC SPDM 1.2 ECDSA P-384) using only existing workspace crates (`aws-lc-rs`, `x509-parser`, `rustls-pemfile`) with zero new external crates and `unsafe_code = "forbid"`.
- **Explicit Non-Goals (Recorded Architectural Boundaries):**
  - Direct C FFI into `libnvidia-ml.so` / kernel `ioctl` inside Ballast (forbidden by `unsafe_code = "forbid"`; GPU SPDM evidence is collected over a Linux enclave-local `0o600` euid-owned UDS verified via `SO_PEERCRED`).
  - Multi-GPU CVM topologies (`device_count > 1` fails closed in Phase 3; multi-GPU attestation vectors are deferred to Phase 4).
  - Kernel-level PCIe device-to-backend-process binding outside the measured CVM image: Ballast enforces this boundary by pinning guest `MEASUREMENT` / `MRTD` / `RTMR0..3` in `TeePolicy` so only approved single-GPU CVM images with CC-mode NVIDIA drivers are accepted.
  - Online OCSP / CRL / RIM / Intel PCS network fetching and Intel PCS signed JSON `TCBInfo`/`QEIdentity` parsing (deferred to Phase 4; Phase 3 enforces pinned `TeePolicy` TCB floors, `TD_QE` `MRSIGNER`/`ISVPRODID == 2`/`ISVSVN`/`DEBUG == 0`, AMD VCEK TCB OID matching, and offline X.509 CRL revocation checks).
  - Encrypted SSE streaming or child-process backend spawning.

---

## 1. Hard Trust Boundaries & Invariants (Phase 3 Additions)

1. **`confidential-gpu` Fail-Closed Startup (Linux-Only) & Mandatory Full PKI + `TeePolicy` Gate:**
   - Selecting `--assurance-tier confidential-gpu` MUST fail closed before binding any listener unless ALL of the following hold:
     - Host is Linux with live `configfs-tsm` (`"sev-snp"` or `"tdx"`).
     - Active FIPS 140-3 TLS 1.3 (`ServerConfig::fips() == true`), `KvOffloadMode::Disabled`, `BackendEndpoint::UnixSocket` (`0o700` dir / `0o600` euid-owned non-symlink socket), core dumps disabled (`RLIMIT_CORE = 0`, `PR_SET_DUMPABLE = 0`), pinned or RAM-only unsealed weights, and `HpkeMode::Required`.
     - `--gpu-attest-socket <PATH>` is provided and verified as a `0o700` euid-owned directory containing a `0o600` euid-owned non-symlink UDS, with Linux `SO_PEERCRED` (`uid == geteuid()`) verified on EVERY connection.
     - `--gpu-root-pem <PATH>`, matching CPU trust anchor (`--amd-ark-pem` + `--cpu-cert-chain-pem` for SEV-SNP, or `--intel-root-pem` for TDX), `--policy-file <JSON>` (`TeePolicy`), and `--crl-pem <PATH>` (unless `--accept-unevaluated-revocation` is explicitly passed) are provided to `ballast serve`.
     - Startup probe uses a **fresh random 64-byte challenge** (`aws_lc_rs::rand::fill`) and runs full `OfflinePkiQuoteVerifier` (GPU SPDM 1.2 ECDSA P-384 + X.509 chain + CRL + `GpuPolicy` AND CPU quote PKI + CRL + `SnpPolicy`/`TdxPolicy`) BEFORE constructing `VerifiedTee(CpuAndGpu)` or binding the listener.
     - Every subsequent `collect_evidence()` call repeats the same full verification before returning `VerifiedTee(CpuAndGpu)`.
   - **No production CLI flag may override the TSM report root or mock GPU attestation.**
2. **Cryptographic Dual-TEE Transcript Chaining (`report_data` v3 — Anti-Splicing):**
   - `sovereign-local` and `confidential-cpu` remain on v2 (`SHA-512(build_report_data_v2_transcript(...))`), byte-for-byte unchanged.
   - `confidential-gpu` runs **GPU-first, CPU-second**:
     1. Compute `v2_digest = SHA-512(v2_transcript)`.
     2. Derive `gpu_nonce_32 = SHA-256(b"ballast:gpu-nonce:v1\0" || v2_digest)`.
     3. Collect & verify GPU SPDM 1.2 evidence bound to `gpu_nonce_32`.
     4. Compute `gpu_binding_sha256 = SHA-256(b"ballast:gpu-bind:v1\0" || u32_be(spdm_l1_l2.len()) || spdm_l1_l2 || u32_be(leaf_cert_der.len()) || leaf_cert_der)`.
     5. Compute `report_data_v3 = SHA-512(b"ballast:report-data:v3\0" || u32_be(v2_transcript.len()) || v2_transcript || u32_be(32) || gpu_binding_sha256)`.
     6. Collect & verify CPU `configfs-tsm` quote binding `report_data_v3`.
   - **Verifier Recomputation (`ballast attest` & `OfflinePkiQuoteVerifier`):** On `ConfidentialGpu`, the verifier MUST recompute `v2_transcript` → `v2_digest` → `gpu_nonce_32` → `verify_gpu_evidence_pki(gpu_nonce_32)` → `gpu_binding_sha256` → `report_data_v3` → `verify_cpu_quote_pki(report_data_v3)`.
3. **Unambiguous Hardware TEE Labels (Zero Format Sniffing):**
   - `("sev-snp", HopperH100)` → `"sev-snp-h100"`
   - `("tdx", HopperH100)` → `"tdx-h100"`
   - `("sev-snp", BlackwellB200)` → `"sev-snp-b200"`
   - `("tdx", BlackwellB200)` → `"tdx-b200"`
   - Verifiers select exactly ONE CPU quote parser and ONE expected GPU architecture from `hardware_tee`, rejecting any disagreement with the SPDM-authenticated GPU architecture or CPU quote format.
4. **Uniform Revocation & Mandatory Policy Rule:**
   - The exact same revocation and policy rules apply to BOTH `ballast attest --require-pki` AND any `ConfidentialGpu` verification (both `serve` and `attest`):
     - The matching CPU policy section (`snp` or `tdx`) with non-empty measurement allowlists is REQUIRED; for `ConfidentialGpu`, `gpu` with non-empty `allowed_measurements` is ALSO REQUIRED.
     - If `--crl-pem` is omitted, verification fails closed unless `--accept-unevaluated-revocation` is explicitly set (and CLI output explicitly prints `revocation: unevaluated`).
     - When `--crl-pem` is provided, every CRL MUST pass `thisUpdate <= now_unix <= nextUpdate`, issuer signature verification, and provide current issuer-specific coverage for every non-anchor certificate in the verified chain(s).

---

## 2. Wire Schemas (`crates/ballast-core`)

### 2.1 Domain Constants & `GpuArchitecture`

```rust
pub const GPU_ATTESTATION_SCHEMA_VERSION: &str = "ballast.gpu-attestation.v1";
pub const GPU_ATTEST_REQ_SCHEMA_VERSION: &str = "ballast.gpu-attest-req.v1";
pub const GPU_NONCE_V1_DOMAIN: &[u8] = b"ballast:gpu-nonce:v1\0";
pub const GPU_BIND_V1_DOMAIN: &[u8] = b"ballast:gpu-bind:v1\0";
pub const REPORT_DATA_V3_DOMAIN: &[u8] = b"ballast:report-data:v3\0";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GpuArchitecture {
    HopperH100,
    BlackwellB200,
}
```

### 2.2 `GpuAttestationEvidenceV1` (Native DMTF SPDM 1.2 Signing Input)

```json
{
  "schema_version": "ballast.gpu-attestation.v1",
  "device_count": 1,
  "gpu_architecture": "hopper-h100",
  "spdm_request_base64": "<base64 SPDM 1.2 GET_MEASUREMENTS request (L1)>",
  "spdm_response_base64": "<base64 SPDM 1.2 MEASUREMENTS response including trailing 96B ECDSA P-384 sig (L2 || sig)>",
  "cert_chain_pem": "<PEM GPU leaf -> intermediate chain>"
}
```

- `#[serde(deny_unknown_fields)]`.
- `device_count == 1`; `spdm_request_base64` decodes to `4..=256` bytes; `spdm_response_base64` decodes to `140..=49_152` bytes; `cert_chain_pem` is `1..=32_768` UTF-8 bytes containing `"-----BEGIN CERTIFICATE-----"`.
- **DMTF SPDM 1.2 Verification & Claim Extraction (`spdm.rs`):**
  - Splits `spdm_response` into `response_body` (`0..len-96`) and `sig_96` (`len-96..len`).
  - Constructs the exact DMTF SPDM 1.2 signing input (`M_sign`, 148 bytes):
    - `b"dmtf-spdm-v1.2.*" * 4` (64 bytes)
    - `b"responder-measurements signing\0"` + 5 zero pad bytes (36 bytes)
    - `SHA-384(spdm_request || response_body)` (48 bytes)
  - Verifies `ECDSA_P384_SHA384_FIXED` over `M_sign` using the verified GPU leaf certificate (`CertRole::NvidiaGpuLeaf`).
  - Parses DMTF SPDM 1.2 `MEASUREMENTS` `response_body` strictly with checked arithmetic and exact consumption:
    - Header (`SPDMVersion == 0x12`, `RequestResponseCode == 0x60`, `Param1`, `Param2`), `NumberOfBlocks`, `MeasurementRecordLength` (u24 LE), DMTF Measurement Blocks (`Index`, `MeasurementSpecification == 0x01`, `MeasurementSize`, `DMTFSpecMeasurementValueType`, `DMTFSpecMeasurementValueSize`, `Value`), `ResponderNonce` (32 bytes), `OpaqueDataLength` (u16 LE) + NVIDIA opaque data elements (`CC_MODE == 1`, `GPU_ARCH`, `DRIVER_VERSION`, `VBIOS_VERSION`).
  - Verifies `spdm_request` carries the exact `gpu_nonce_32` (`GET_MEASUREMENTS` nonce bytes `4..36`) AND `response_body` matches expected `gpu_architecture` and `cc_mode == On`. Computes `measurements_sha256 = SHA-256(measurement_record_bytes)` directly from the authenticated measurement record.

### 2.3 `AttestationBundlePayloadV1` & `AttestationBundleV1` Updates
- Add `#[serde(default, skip_serializing_if = "Option::is_none")] pub gpu_attestation: Option<GpuAttestationEvidenceV1>` as the **last field** of both structs; both `payload()` and `into_signed()` copy it.
- `AttestationBundlePayloadV1::validate()` enforces for `ConfidentialGpu`: `fips_mode == true`, `weight_verification != MeasuredLocalDir`, `hpke_public_key_base64.is_some()`, `tee_quote_base64.is_some()`, `gpu_attestation.is_some()` & valid, and `hardware_tee` consistent with `gpu.gpu_architecture`. For non-GPU tiers, `gpu_attestation` MUST be `None`.
- Add `build_report_data_v3_transcript(v2_transcript, gpu_binding_sha256)` and `build_gpu_nonce_input(v2_digest)`.

### 2.4 Local UDS GPU Collector Protocol (`0o600` UDS)
- Request (`GpuAttestRequestV1`, single `\n`-terminated JSON line `<= 1024` bytes): `{"schema_version":"ballast.gpu-attest-req.v1","gpu_nonce_hex":"<64-lowercase-hex>"}`.
- Response: `GpuAttestationEvidenceV1` as a single `\n`-terminated JSON line `<= 131_072` bytes.

---

## 3. Crate-Level Design

### 3.1 Dependencies & Features (Zero New Crates)
- Root `Cargo.toml`: `rustix = { version = "1", features = ["fs", "net", "process"] }`.
- `crates/ballast-attest/Cargo.toml`: add workspace deps `aws-lc-rs`, `x509-parser`, `rustls-pemfile` and `[features] fips = ["aws-lc-rs/fips"]` (wired from `ballast-proxy` and `ballast` CLI `fips` features).

### 3.2 `crates/ballast-attest` — `GpuCcProvider`, `NvidiaCcSocketCollector`, `spdm.rs`, `verify.rs`
- **`NvidiaCcSocketCollector`:**
  - Production constructor is Linux-only (`#[cfg(target_os = "linux")]` verifies `SO_PEERCRED` `uid == geteuid()` via `rustix::net::sockopt::socket_peercred` on every connection; non-Linux returns `HardwareTeeUnavailable`; `#[cfg(test)]` constructor allows mock UDS testing on macOS/Linux).
  - Non-blocking `try_lock()` mutex guard (immediately returns `AttestError::Busy` when another SPDM exchange is in flight — never queues past the deadline).
  - Single monotonic 5-second total deadline across connect + `SO_PEERCRED` + write + bounded `Read::take(131_073)` single `\n`-terminated line read.
- **`GpuCcProvider`:**
  - Holds `(cpu_provider, gpu_collector, verifier: OfflinePkiQuoteVerifier)`.
  - Runs startup probe with fresh random 64-byte challenge and full `OfflinePkiQuoteVerifier` gate; repeats on every `collect_evidence_for_transcript(&v2_transcript, &v2_digest)`.
- **`verify.rs` — Role-Specific X.509, CRL, SEV-SNP, TDX v4 & `TeePolicy`:**
  - `CertRole { AmdVcek, IntelPck, NvidiaGpuLeaf }` → `VerifiedRoleKey`.
  - `verify_x509_chain`: strict PEM cert parsing, zero trailing DER bytes, max depth 4, `tbs.signature == outer`, RSASSA-PSS params (SHA-384/MGF1-SHA-384/saltLen 48; SHA-256/MGF1-SHA-256/saltLen 32), issuer key type match, critical extension allowlist, role-specific `BasicConstraints`/`KeyUsage`, `i64::try_from(now_unix)` validity window, self-signed top cert byte-equal anchor check, and CRL check (`thisUpdate <= now_unix <= nextUpdate`, issuer signature, issuer-specific coverage for every non-anchor cert).
  - `TeePolicy` (`#[serde(deny_unknown_fields)]`):
    - `max_bundle_age_secs: u64` (default `300`)
    - `snp: Option<SnpPolicy>` (`allowed_measurements` non-empty, `require_no_debug: true`, `require_no_migrate_ma: true`, `min_tcb: Option<SnpTcbFloor>`)
    - `tdx: Option<TdxPolicy>` (`allowed_mr_td` non-empty, `allowed_mr_seam` non-empty, `allowed_rtmr0..3: Option<Vec<String>>`, `require_no_debug: true`, `expected_qe_mrsigner`, `min_qe_isvsvn`)
    - `gpu: Option<GpuPolicy>` (`allowed_measurements` non-empty, `min_driver_version: Option<String>`)
  - `verify_sev_snp_quote_pki`: exact `1184` bytes, `version` in `{2, 3, 5}`, `signature_algo == 1`, `flags.mask_chip_key == 0`, `flags.signing_key == 0` (VCEK), zero padding `0x2D0..0x2E8` & `0x318..0x4A0`, `report_data` `0x50..0x90`, VCEK `hwID` (`1.3.6.1.4.1.3704.1.4`) == `chip_id` (`0x1A0..0x1E0`), VCEK TCB OIDs (`1.3.6.1.4.1.3704.1.3.1/.2/.3/.8`) == `reported_tcb` (`0x180..0x188`), ECDSA P-384 SHA-384 over `0x00..0x2A0`, plus `SnpPolicy`.
  - `verify_tdx_quote_pki`: exact `636 + sig_data_len == quote_bytes.len()` with checked arithmetic, `version == 4`, `att_key_type == 2`, `tee_type == 0x0000_0081`, `qe_vendor_id == Intel`, `report_data` `568..632`, ECDSA P-256 SHA-256 over `0..632` with `att_pub_xy` (`700..764`), exact nested QE Cert Data (type 6): 384B QE report + 64B QE sig verified by `IntelPck` leaf + `qe_auth_data` + nested type 5 PCK chain, `qe_report.report_data[0..32] == SHA-256(att_pub_xy || qe_auth_data)`, `qe_report.report_data[32..64] == 0`, `TD_QE` `ISVPRODID == 2`, `MRSIGNER`, `DEBUG == 0`, `ISVSVN >= min`, plus `TdxPolicy` (`td_attributes.DEBUG == 0`, `mr_td`, `mr_seam`, optional `rtmr0..3`).
  - `verify_gpu_evidence_pki`: verifies `NvidiaGpuLeaf` chain + CRL, verifies DMTF SPDM 1.2 ECDSA P-384 SHA-384 signature, parses SPDM claims, checks `cc_mode == On`, `nonce == gpu_nonce_32`, `arch == gpu_attestation.gpu_architecture`, and `GpuPolicy`.

### 3.3 `crates/ballast-proxy` & `crates/ballast` CLI
- `ProxyConfig` adds `gpu_attest_socket: Option<PathBuf>` and `gpu_pki_verifier: Option<OfflinePkiConfig>` (loaded from `--gpu-root-pem`, `--amd-ark-pem`, `--cpu-cert-chain-pem`, `--intel-root-pem`, `--crl-pem`, `--policy-file`, `--accept-unevaluated-revocation`).
- `ballast serve` wires these flags for `ConfidentialGpu` (still zero mock/TSM-root flags) and fails closed if any required C3 input or hardware/PKI/policy check fails.
- `ballast attest` adds `--amd-ark-pem`, `--cpu-cert-chain-pem`, `--intel-root-pem`, `--gpu-root-pem`, `--crl-pem`, `--policy-file`, `--require-pki`, `--accept-unevaluated-revocation`, and `--min-tier`. Recomputes v3 chaining on `ConfidentialGpu`, checks `issued_at_unix` against wall-clock `now_unix` and `policy.max_bundle_age_secs`, and fails closed on missing anchors/policy/CRL.

---

## 4. Verification & Test Plan

- **Static Cryptographic Fixtures (`crates/ballast-attest/tests/fixtures/`):** Generated once with `openssl` (committed PEM/DER, zero new crates): AMD ARK→ASK→VCEK (RSASSA-PSS SHA-384 + `hwID` + TCB OIDs), Intel Root→PCK (ECDSA P-256), NVIDIA Root→Intermediate→GPU Leaf (ECDSA P-384), valid CRL + revoked leaf, expired cert, non-CA intermediate, wrong-PSS-salt cert, plus golden SPDM 1.2 transcript vectors.
- **`ballast-core`:** `GpuAttestationEvidenceV1` validation, `AttestationBundleV1` backward compatibility & C3 invariants, golden vectors for v3 transcript and `gpu_attestation` field order.
- **`ballast-attest`:** Mock UDS `NvidiaCcSocketCollector` (monotonic deadline, busy rejection, overlong/unterminated frame, `0o644` socket rejection), `GpuCcProvider` end-to-end for all 4 C3 labels proving `report_data_v3` anti-splicing (spliced GPU evidence from different v2 transcript fails!), full PKI + `TeePolicy` + CRL positive & negative tests (trailing DER, mismatched `tbs.signature`, unknown critical ext, PSS param mismatch, untrusted self-signed root, revoked leaf, expired CRL, missing CRL without override, VLEK/debug/bad-TCB SNP report, wrong `ISVPRODID`/`MRSIGNER` TDX QE report, tampered SPDM 1.2 transcript, wrong `cc_mode`, wrong GPU measurement).
- **`ballast-proxy` & `ballast` CLI:** `ConfidentialGpu` fail-closed startup tests, `ballast attest` `--min-tier`/`--require-pki`/`--policy-file`/`--crl-pem`/`--accept-unevaluated-revocation`, plus `cargo fmt --all --check`, `cargo clippy --offline --locked --workspace --all-targets -- -D warnings`, `cargo test --offline --locked --workspace`, and `--features fips` verification.
