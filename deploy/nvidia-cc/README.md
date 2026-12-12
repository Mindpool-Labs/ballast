# NVIDIA Confidential Computing Deployment Runbook (H100 & B200)

This runbook describes how to deploy Ballast in **`confidential-gpu`** mode on Linux Confidential VMs equipped with **AMD SEV-SNP** or **Intel TDX** plus **NVIDIA Hopper H100** or **NVIDIA Blackwell B200** GPUs (1 to 16 GPUs per node).

`confidential-gpu` enforces dual CPU + GPU hardware attestation (`report_data` v3 transcript chaining), offline vendor PKI + CRL verification, FIPS-capable TLS 1.3 (`aws-lc-fips-sys`; no CMVP validation claimed), end-to-end RFC 9180 HPKE request/response encryption, swap-free `ramfs` unsealing of `BLSTW01` model weights, and zero-network Python inference over `0o600` Unix domain sockets.

> **Important:** `TeePolicy` JSON files (`tee-policy-h100.example.json`, `tee-policy-b200.example.json`) use `#[serde(deny_unknown_fields)]`. Never add comment keys (`//`, `_comment`) or unknown fields to a `TeePolicy` file; Ballast fails closed on any unexpected key.

---

## 1. Host Readiness Preflight (`--check-host`)

Run `ballast-gpu-collector --check-host` on the target confidential VM before wiring services. The command inspects Linux `procfs`, `configfs-tsm`, and `/dev/nvidia*` without following symlinks and prints a JSON summary:

```sh
sudo /usr/local/bin/ballast-gpu-collector --check-host
```

Example ready output:

```json
{
  "os_linux": true,
  "driver_version": "NVRM version: NVIDIA UNIX x86_64 Kernel Module  550.90.07  ...",
  "cc_mode_enabled": true,
  "configfs_tsm_available": true,
  "gpu_device_count": 8,
  "cc_ready": true
}
```

Verify every check passes (`cc_ready: true`, exit code `0`):
- **`os_linux`:** Must be `true`.
- **`driver_version`:** `/proc/driver/nvidia/version` must be a regular non-symlink file.
- **`cc_mode_enabled`:** `/proc/driver/nvidia/params` must enable NVIDIA Confidential Computing (`ConfidentialCompute: 1`, `NvRegEnableConfidentialCompute: 1`, or `CCMode: 1`) with no conflicting or disabled CC parameters.
- **`configfs_tsm_available`:** `/sys/kernel/config/tsm/report` must exist as a real directory (provided by the Linux `configfs-tsm` driver inside SEV-SNP or TDX guests).
- **`gpu_device_count`:** Counts real character device nodes `/dev/nvidia0` through `/dev/nvidia15` (`1..=16`).

---

## 2. Pinned `nvattest` Helper Setup & SHA-256 Pinning

`ballast-gpu-collector` executes one pinned helper executable per GPU attestation request inside a fresh process group (`env_clear()`, fixed `PATH`, `O_NOFOLLOW` traversal on every parent directory from `/`, and `/proc/self/fd/<fd>` execution on Linux).

### Helper Wire Contract (`--adapter nvidia-cc`)

When started with `--adapter nvidia-cc`, `ballast-gpu-collector` substitutes `{GPU_NONCE_HEX}` in `--helper-arg` entries with the 64-character lowercase hex challenge nonce (`gpu_nonce`) and parses `stdout` as strict duplicate-key-free JSON (`<= 1 MiB`):

```json
{
  "nonce_hex": "<64-lowercase-hex-matching-challenge>",
  "gpus": [
    {
      "architecture": "hopper-h100",
      "cc_mode": true,
      "spdm_request_base64": "<base64-37-byte-SPDM-1.2-GET_MEASUREMENTS>",
      "spdm_response_base64": "<base64-SPDM-1.2-MEASUREMENTS-with-96B-P384-sig>",
      "cert_chain_pem": "-----BEGIN CERTIFICATE-----\n...\n-----END CERTIFICATE-----\n"
    }
  ]
}
```

Field requirements:
- `architecture`: `"hopper-h100"` / `"GH100"` / `"H100"` for H100, or `"blackwell-b200"` / `"GB200"` / `"B200"` for B200. All GPUs in one batch must share the same architecture.
- `cc_mode`: Must be `true` on every GPU (fails closed otherwise).
- `spdm_request_base64`: Exact 37-byte SPDM 1.2 `GET_MEASUREMENTS` frame carrying `expected_nonce` at bytes `4..36` and `SlotIDParam = 0`.
- `spdm_response_base64`: SPDM 1.2 `MEASUREMENTS` response + 96-byte ECDSA P-384 `r || s` signature over DMTF `M_sign`, carrying opaque elements `CC_MODE = On`, `GPU_ARCH`, `DRIVER_VERSION`, and `VBIOS_VERSION`.
- `cert_chain_pem`: Leaf-first NVIDIA GPU attestation X.509 PEM chain up to (or signed by) the pinned NVIDIA root CA.

### Installing and Pinning the Helper

1. Install the compiled `nvattest` adapter binary as `root` in a root-owned non-writable directory (never inside a user-writable path or behind symlinks):
   ```sh
   sudo install -o root -g root -m 0755 nvattest-helper /usr/local/bin/nvattest-helper
   ```
2. Compute and record its exact lowercase SHA-256 digest:
   ```sh
   sha256sum /usr/local/bin/nvattest-helper
   ```
3. Write `/etc/ballast/gpu-collector.env` (`0o600`, owned by `root:root` or `ballast:ballast`):
   ```sh
   GPU_HELPER_BIN=/usr/local/bin/nvattest-helper
   GPU_HELPER_SHA256=<64-lowercase-hex-sha256-of-helper>
   ```
   If your `nvattest` helper uses `--adapter nvidia-cc` flags (such as `--nonce {GPU_NONCE_HEX}`), pass `--adapter nvidia-cc` and `--helper-arg=--nonce --helper-arg={GPU_NONCE_HEX}` in the collector unit override.

> **Trust Note:** If your helper is a script or dynamically linked binary, its interpreter and shared libraries (`libnvidia-ml.so`, `libc`) live in the enclave/host OS TCB outside the single `--helper-sha256` pin. Prefer a minimal compiled helper inside a measured confidential VM image.

---

## 3. Systemd Unit Wiring

`ballast-gpu-collector.service` and `ballast.service` MUST run under the exact same `User=ballast` UID because `ballast` verifies the collector UDS peer via Linux `SO_PEERCRED`.

1. **Create user and directories:**
   ```sh
   sudo useradd --system --home-dir /nonexistent --shell /usr/sbin/nologin ballast
   sudo install -d -o root -g ballast -m 0750 /etc/ballast /etc/ballast/tls /etc/ballast/pki
   sudo install -d -o ballast -g ballast -m 0700 /var/lib/ballast /var/lib/ballast/receipts /var/lib/ballast/models
   ```
2. **Install the swap-free `ramfs` mount and service units:**
   ```sh
   MOUNT_UNIT="$(systemd-escape -p --suffix=mount /run/ballast/ram-weights)"
   sudo cp deploy/systemd/ballast-ram-weights.mount "/etc/systemd/system/${MOUNT_UNIT}"
   sudo cp deploy/systemd/ballast-gpu-collector.service /etc/systemd/system/ballast-gpu-collector.service
   sudo cp deploy/systemd/ballast.service /etc/systemd/system/ballast.service
   ```
3. **Require the GPU collector from `ballast.service`:**
   Create `/etc/systemd/system/ballast.service.d/confidential-gpu.conf`:
   ```ini
   [Unit]
   Requires=ballast-gpu-collector.service
   After=ballast-gpu-collector.service
   ```
   And configure `/etc/systemd/system/ballast-gpu-collector.service.d/nvidia-cc.conf` if passing `--adapter nvidia-cc` and helper arguments:
   ```ini
   [Service]
   ExecStart=
   ExecStart=/usr/local/bin/ballast-gpu-collector \
     --adapter nvidia-cc \
     --socket-dir /run/ballast-gpu \
     --helper-bin ${GPU_HELPER_BIN} \
     --helper-sha256 ${GPU_HELPER_SHA256} \
     --helper-arg=--nonce \
     --helper-arg={GPU_NONCE_HEX} \
     --helper-timeout-ms 3500
   ```
4. **Configure `/etc/ballast/ballast.env` (`0o600`):**
   Start from Profile B (`confidential-gpu`) in `deploy/systemd/ballast.env.example` and ensure:
   - `--assurance-tier confidential-gpu`
   - `--require-fips --require-hpke`
   - `--gpu-attest-socket /run/ballast-gpu`
   - `--ram-weights-dir /run/ballast/ram-weights` (backed by `ramfs`, never `tmpfs`)
   - `--policy-file /etc/ballast/tee-policy.json`
   - Backend (`vLLM`) runs in its own measured unit bound to `0o600` `/run/ballast/vllm.sock` with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `--disable-log-requests`, no disk/external KV offload, and static `--lora-modules` (no `VLLM_ALLOW_RUNTIME_LORA_UPDATING`) when multi-LoRA adapters (`--lora-adapter`) are configured.
5. **Enable and start:**
   ```sh
   sudo systemctl daemon-reload
   sudo systemctl enable --now "${MOUNT_UNIT}" ballast-gpu-collector.service ballast.service
   ```

---

## 4. Offline Vendor PKI, CRL & `TeePolicy` Bundle Creation

Ballast makes **zero network calls** during attestation verification. Stage all vendor trust anchors, CRLs, Intel PCS collateral (for TDX), and your `TeePolicy` into `/etc/ballast/pki/` (and distribute the same roots/policy to verifying clients).

### Required Files

| Host TEE | Required Offline Artifacts |
|---|---|
| **All `confidential-gpu`** | `nvidia-root.pem` (NVIDIA GPU attestation root CA), `vendor.crl.pem` (concatenated PEM X.509 CRLs covering every non-anchor CA), `tee-policy.json` (`TeePolicy`) |
| **AMD SEV-SNP + H100/B200** | `amd-ark.pem` (AMD Root Key), `amd-vcek-ask.pem` (leaf-first VCEK + ASK PEM chain matching the host Milan/Genoa/Turin stepping) |
| **Intel TDX + H100/B200** | `intel-root.pem` (Intel SGX/TDX root CA), `intel-tcb-info.json` (signed `TCBInfo` v3 JSON for host FMSPC), `intel-qe-identity.json` (signed `TD_QE` `enclaveIdentity` v2 JSON), `intel-tcb-signing.pem` (Intel SGX TCB Signing cert) |

### Assembling & Validating the Offline Bundle

1. Concatenate all non-anchor vendor CRLs (NVIDIA intermediate CRL, AMD ASK/ARK CRLs, or Intel PCK/TCB Signing CRLs) into one PEM file:
   ```sh
   cat nvidia-intermediate.crl.pem amd-ask.crl.pem > /etc/ballast/pki/vendor.crl.pem
   ```
   Refresh `vendor.crl.pem` (and Intel `TCBInfo` / `QEIdentity` JSONs) out-of-band before `nextUpdate` expires; `ballast` fails closed on expired CRLs or collateral.
2. Copy the appropriate template (`tee-policy-h100.example.json` or `tee-policy-b200.example.json`) to `/etc/ballast/tee-policy.json` (`0o644` or `0o640` readable by `ballast`) and replace the placeholder measurements with your measured enclave digests (`allowed_measurements`, `allowed_mr_td`, `allowed_mr_seam`, `expected_qe_mrsigner`, GPU SPDM `measurements_sha256`, and `expected_gpu_count`).
3. Verify the running enclave from an operator/client machine using `ballast attest`:
   ```sh
   ballast attest \
     --url https://enclave.example.invalid:8443/.well-known/attestation \
     --ca-cert /etc/ballast/pki/proxy-ca.pem \
     --min-tier confidential-gpu \
     --require-hpke \
     --require-pki \
     --policy-file /etc/ballast/tee-policy.json \
     --gpu-root-pem /etc/ballast/pki/nvidia-root.pem \
     --amd-ark-pem /etc/ballast/pki/amd-ark.pem \
     --cpu-cert-chain-pem /etc/ballast/pki/amd-vcek-ask.pem \
     --crl-pem /etc/ballast/pki/vendor.crl.pem
   ```
   On Intel TDX hosts, pass `--intel-root-pem`, `--intel-tcb-info-json`, `--intel-qe-identity-json`, and `--intel-tcb-signing-chain-pem` instead of `--amd-ark-pem` and `--cpu-cert-chain-pem`.

---

## 5. `TeePolicy` Field Reference (`#[serde(deny_unknown_fields)]`)

Every field in `ballast_attest::TeePolicy` is strictly typed and validated fail-closed by `TeePolicy::validate()`.

### Top-Level (`TeePolicy`)

| Field | Type | Default | Description & Validation Rule |
|---|---|---|---|
| `max_bundle_age_secs` | `u64` | `300` | Maximum accepted age (`now_unix - issued_at_unix`) of a signed `AttestationBundleV1`. Must be `> 0`; future timestamps fail closed. |
| `snp` | `Option<SnpPolicy>` | `null` | AMD SEV-SNP measurement and TCB floor policy. Mandatory when verifying `"sev-snp"`, `"sev-snp-h100"`, or `"sev-snp-b200"` evidence. |
| `tdx` | `Option<TdxPolicy>` | `null` | Intel TDX measurement, `TD_QE`, and PCS TCB policy. Mandatory when verifying `"tdx"`, `"tdx-h100"`, or `"tdx-b200"` evidence. |
| `gpu` | `Option<GpuPolicy>` | `null` | NVIDIA GPU SPDM measurement, driver floor, and GPU count policy. Mandatory for all `confidential-gpu` verifications. |

### `snp` (`SnpPolicy`)

| Field | Type | Default | Description & Validation Rule |
|---|---|---|---|
| `allowed_measurements` | `Vec<String>` | *required* | Non-empty allowlist of expected SEV-SNP launch measurements (`quote[0x90..0xC0]`). Each entry must be 48 bytes (96 lowercase hex characters). |
| `require_no_debug` | `bool` | `true` | Must be `true` (`TeePolicy::validate()` rejects `false`). Debug guests (`policy & (1 << 19) != 0`) are always rejected regardless of policy. |
| `require_no_migrate_ma` | `bool` | `true` | Must be `true` (`TeePolicy::validate()` rejects `false`). Guests permitting a migration agent (`policy & (1 << 18) != 0`) are always rejected. |
| `min_tcb` | `Option<SnpTcbFloor>` | `null` | Optional minimum reported TCB component floors (`boot_loader: u8`, `tee: u8`, `snp: u8`, `microcode: u8`) checked against both the VCEK OIDs and the SNP report `reported_tcb`. |

### `tdx` (`TdxPolicy`)

| Field | Type | Default | Description & Validation Rule |
|---|---|---|---|
| `allowed_mr_td` | `Vec<String>` | *required* | Non-empty allowlist of expected `MRTD` guest measurements (`quote[184..232]`), 48 bytes (96 lowercase hex characters) each. |
| `allowed_mr_seam` | `Vec<String>` | *required* | Non-empty allowlist of expected `MRSEAM` TDX module measurements (`quote[64..112]`), 48 bytes (96 lowercase hex characters) each. |
| `allowed_rtmr0` .. `allowed_rtmr3` | `Option<Vec<String>>` | `null` | Optional per-register allowlists for runtime measurement registers `RTMR0` (`quote[376..424]`) through `RTMR3` (`quote[520..568]`). When non-null, must be non-empty 96-character lowercase hex entries. |
| `require_no_debug` | `bool` | `true` | Must be `true`. TDs and `TD_QE` enclaves with the `DEBUG` attribute bit set are always rejected fail-closed. |
| `expected_qe_mrsigner` | `String` | *required* | Expected `MRSIGNER` of the Intel `TD_QE` (`qe_report[128..160]`), 32 bytes (64 lowercase hex characters). |
| `min_qe_isvsvn` | `u16` | `0` | Minimum accepted `TD_QE` `ISVSVN` (`qe_report[258..260]`). |
| `allowed_tcb_statuses` | `Vec<String>` | `["UpToDate"]` | Non-empty list of accepted Intel PCS `tcbStatus` strings (`UpToDate`, `SWHardeningNeeded`, `ConfigurationNeeded`, `ConfigurationAndSWHardeningNeeded`, `OutOfDate`, `OutOfDateConfigurationNeeded`, `Revoked`). |
| `min_tcb_evaluation_data_number` | `Option<u32>` | `null` | Optional minimum `tcbEvaluationDataNumber` enforced on both signed Intel `TCBInfo` and `QEIdentity` collateral. |

### `gpu` (`GpuPolicy`)

| Field | Type | Default | Description & Validation Rule |
|---|---|---|---|
| `allowed_measurements` | `Vec<String>` | *required* | Non-empty allowlist of SHA-256 digests over the exact SPDM `MEASUREMENTS` record bytes (`32` bytes = 64 lowercase hex characters each). |
| `min_driver_version` | `Option<String>` | `null` | Optional minimum dotted-numeric NVIDIA driver version (for example `"550.90.07"` on H100 or `"570.86.15"` on B200) compared component-wise against the SPDM-signed `DRIVER_VERSION`. |
| `expected_gpu_count` | `u8` | `1` | Exact number of GPUs required in one `confidential-gpu` evidence batch (`1..=16`). Every GPU must have distinct leaf serial/key/DER/SPDM transcript and be bound into the CPU quote `report_data` v3 digest. |
