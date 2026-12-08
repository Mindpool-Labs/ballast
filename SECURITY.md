# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in Ballast, **please do not open a public GitHub issue**.

Report security issues privately to:

- **Email:** `security@mindpool.io`

Please include:
- Affected version or commit hash
- Assurance tier (`sovereign-local`, `confidential-cpu`, or `confidential-gpu`) and platform
- Minimal reproduction steps or proof-of-concept
- Assessment of security impact and any suggested mitigation

We will acknowledge receipt promptly, coordinate remediation before public disclosure, and credit reporters who wish to be acknowledged.

## Supported Versions

| Version | Status |
|---|---|
| `0.4.x` | Supported (active security & bug fixes) |
| `< 0.4.0` | Unsupported (pre-release development tags) |

## Threat Model & Explicit Non-Goals

Ballast is a pure-Rust (`#![forbid(unsafe_code)]`) network perimeter, attestation verifier, and OAGS/HPKE policy enforcement boundary placed in front of local inference backends.

### What Ballast Protects
- **Network perimeter:** Enforces TLS 1.3-only (with optional/tier-mandated FIPS 140-3 `aws-lc-rs` mode), strict JSON duplicate-key rejection, allowlisted OpenAI schemas, and bounded request/response sizes.
- **Prompt & response confidentiality:** In `confidential-cpu` and `confidential-gpu` (and opt-in on `sovereign-local`), payloads are encrypted end-to-end with RFC 9180 HPKE (`DHKEM(X25519, HKDF-SHA256)`, `HKDF-SHA256`, `AES-256-GCM`) bound to the attested enclave key and route/grant AAD, with zero prompt or response body logging and `zeroize` on sensitive memory buffers.
- **Honest assurance & attestation:** `AttestationBundleV1` cryptographically binds TLS SPKI, model weight manifest SHA-256, receipt verifying key, HPKE public key, and client nonce into hardware TEE `report_data` (v2 for CPU, v3 for dual CPU+GPU). Missing hardware TEE prerequisites fail closed rather than silently downgrading.
- **Cross-tenant cache isolation:** Strips client `cache_salt` and enforces backend-specific isolation (`vllm` HMAC `cache_salt`, `llama-cpp` `cache_prompt: false`, `sglang`/`mlx` single-tenant process lock).
- **Local IPC boundaries:** Enforces `0o700` parent directories and `0o600` Unix domain sockets with Linux `SO_PEERCRED` UID checks for both inference backends and `ballast-gpu-collector`.

### Explicit Non-Goals
- **Compromised host OS / hypervisor outside a verified TEE:** In `sovereign-local` (`hardware_tee: "none"`), a privileged host attacker (`root` or hypervisor) can inspect process memory, disk weights, or loopback traffic. Hardware memory encryption and remote attestation require `confidential-cpu` or `confidential-gpu`.
- **Host interpreter and shared libraries loaded by the GPU helper:** `ballast-gpu-collector` pins the exact `--helper-bin` executable via `openat` and SHA-256 (`--helper-sha256`), sanitizes `PATH`, and strips `LD_*`/`DYLD_*`/`PYTHON*` variables. However, if the helper invokes a script interpreter (e.g., `/usr/bin/python3`) or dynamically links system shared libraries (`libnvidia-ml.so`, `libc`), those host/enclave binaries remain part of the host/enclave TCB rather than covered by `--helper-sha256`.
- **Model backdoors or weights poisoning prior to pinning:** Ballast verifies weight integrity against a pinned SHA-256 manifest (`--expected-weight-sha256`) and unseals `BLSTW01` archives into `ramfs`, but does not audit model semantics or training provenance.
- **Hardware / microarchitectural side channels:** Beyond constant-time cryptographic operations in `aws-lc-rs`, `zeroize`, and `ballast-crypto::constant_time_eq`, microarchitectural side channels and physical attacks depend on CPU/GPU firmware, TCB levels enforced via `TeePolicy`, and host isolation.
- **Unbounded crash safety under `SIGKILL`:** If `ballast serve --spawn-bin` is terminated via `SIGKILL`, the OS prevents user-space Drop/teardown handlers from executing. Deploy supervised services inside a systemd unit (`KillMode=control-group`) or dedicated PID namespace.

## Verifying Official Release Artifacts

All official Ballast release artifacts are built in GitHub Actions, hashed into `SHA256SUMS`, signed with keyless Sigstore Cosign OIDC, and accompanied by SLSA build provenance and CycloneDX SBOMs.

### 1. Download Release Files

Download the target archive (e.g., `ballast-v0.4.0-x86_64-unknown-linux-gnu-fips.tar.gz`), `SHA256SUMS`, and `SHA256SUMS.sigstore.json` from the GitHub Releases page.

### 2. Verify Cosign Keyless OIDC Signature on `SHA256SUMS`

Pin **both** the exact release workflow identity (matching the release tag) and the GitHub Actions OIDC issuer:

```sh
cosign verify-blob \
  --bundle SHA256SUMS.sigstore.json \
  --certificate-identity "https://github.com/Mindpool-Labs/ballast/.github/workflows/release.yml@refs/tags/v0.4.0" \
  --certificate-oidc-issuer "https://token.actions.githubusercontent.com" \
  SHA256SUMS
```

### 3. Verify SHA-256 Checksums

```sh
sha256sum -c SHA256SUMS --ignore-missing
```

### 4. Verify SLSA Build Provenance

Using the GitHub CLI (`gh`):

```sh
gh attestation verify ballast-v0.4.0-x86_64-unknown-linux-gnu-fips.tar.gz \
  --repo Mindpool-Labs/ballast
```
