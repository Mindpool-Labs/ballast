# Ballast `v1.2.0` Live Confidential CPU Field Proofs (AMD SEV-SNP & Intel TDX)

- **Date:** 2026-12-12
- **Binary:** `ballast 1.2.0` compiled from `dev @ 58ecf2a` with `--features fips` (`aws-lc-fips-sys v0.14.4`, FIPS-capable; not CMVP-validated)
- **Host Kernel:** `7.0.0-1021-gcp` (Ubuntu 24.04 LTS amd64)
- **Boundary:** Strictly content-free operational verification (no user prompts, completions, or private keys recorded).

## 1. AMD SEV-SNP (`n2d-standard-8`, GCP `us-central1-a`)

- **Hardware Device:** `/dev/sev-guest`, `AMD SEV SEV-ES SEV-SNP`, VMPL0 active
- **Startup Posture:** `assurance_tier="confidential-cpu"`, `hardware_tee="sev-snp"`, `fips_mode=true`, `hpke_mode=Required`, `0o600` Unix domain socket upstream
- **Test A (`--pq-tls-policy require-pq --hybrid-signing`):**
  - `/readyz` → `200 OK` (`{"status":"ready"}`)
  - `ballast attest --min-tier confidential-cpu` over TLS 1.3 `X25519MLKEM768` → **PASS** (`mldsa87_verifying_key_base64` = 3,456 chars / 2,592 bytes; `mldsa87_signature_base64` = 6,172 chars / 4,627 bytes)
  - `/metrics` → `ballast_pq_tls_handshakes_total{group="X25519MLKEM768"} 1`
  - `ballast verify-ledger --require-hybrid --pin-mldsa87-key-sha256 <sha256> --pq-tls-policy require-pq` → **PASS** (`verified: true, boot_bundle_verified: true`)
- **Test B (`--pq-tls-policy require-pq-l5 --hybrid-signing`):**
  - `report-data:v5` hardware binding with BOTH `mldsa87_verifying_key_base64` (2,592 bytes) and `mlkem1024_public_key_base64` (1,568 bytes / 2,092 b64 chars)
  - `ballast verify-ledger --require-hybrid --pin-mldsa87-key-sha256 <sha256> --pq-tls-policy require-pq-l5` → **PASS** (`verified: true, boot_bundle_verified: true`)
  - `ballast export-evidence` → **PASS** (`ballast.evidence-bundle.v1`, `bundle_sha256=957fb9f0659c626798d26aa24366f2c36e6360b288d151e4a3366542005fa65c`)

## 2. Intel TDX (`c3-standard-4`, GCP `us-central1-a`)

- **Hardware Device:** `/dev/tdx_guest`, `Intel TDX` active
- **Startup Posture:** `assurance_tier="confidential-cpu"`, `hardware_tee="tdx"`, `fips_mode=true`, `hpke_mode=Required`, `0o600` Unix domain socket upstream
- **Test A (`--pq-tls-policy require-pq --hybrid-signing`):**
  - `/readyz` → `200 OK` (`{"status":"ready"}`)
  - `ballast attest --min-tier confidential-cpu` over TLS 1.3 `X25519MLKEM768` → **PASS** (`mldsa87_verifying_key_base64` = 3,456 chars / 2,592 bytes; `mldsa87_signature_base64` = 6,172 chars / 4,627 bytes)
  - `/metrics` → `ballast_pq_tls_handshakes_total{group="X25519MLKEM768"} 1`
  - `ballast verify-ledger --require-hybrid --pin-mldsa87-key-sha256 <sha256> --pq-tls-policy require-pq` → **PASS** (`verified: true, boot_bundle_verified: true`)
- **Test B (`--pq-tls-policy require-pq-l5 --hybrid-signing`):**
  - `report-data:v5` hardware binding with BOTH `mldsa87_verifying_key_base64` (2,592 bytes) and `mlkem1024_public_key_base64` (1,568 bytes / 2,092 b64 chars)
  - `ballast verify-ledger --require-hybrid --pin-mldsa87-key-sha256 <sha256> --pq-tls-policy require-pq-l5` → **PASS** (`verified: true, boot_bundle_verified: true`)
  - `ballast export-evidence` → **PASS** (`ballast.evidence-bundle.v1`, `bundle_sha256=ee8221a34b3a6d658aff0050890243291d90ce8a7e72207a379a9d4190013071`)

## 3. Scope Notes

- **NVIDIA Confidential GPU (`confidential-gpu`):** Not exercised in this CPU-only run; requires an H100/B200 Confidential Computing (CC-On) host with SPDM attestation enabled in firmware/hypervisor.
- **FIPS Wording:** Builds compiled with `--features fips` use `aws-lc-fips-sys` and are **FIPS-capable**, not independently CMVP-validated.
