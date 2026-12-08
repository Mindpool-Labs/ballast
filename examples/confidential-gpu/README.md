# Confidential GPU Example (Dual CPU TEE + NVIDIA Hopper / Blackwell CC)

This example covers running `ballast-gpu-collector` alongside `ballast serve --assurance-tier confidential-gpu` inside a confidential VM (AMD SEV-SNP or Intel TDX) with 1–16 NVIDIA Hopper H100 or Blackwell B200 Confidential Computing GPUs.

## Security & Systemd Ordering Requirements

1. **Same `User=` as `ballast`:**
   `ballast-gpu-collector` and `ballast` **must** run under the exact same effective UID (`User=ballast`). Both sides verify peer UID over `<socket-dir>/gpu-attest.sock` (`0o600` UDS inside a `0o700` directory) using Linux `SO_PEERCRED`.
2. **GPU Device Group Access:**
   The collector's helper binary needs access to NVIDIA GPU device nodes (`/dev/nvidia*`). Configure `SupplementaryGroups=video render` (or the NVIDIA device group on your host) in `ballast-gpu-collector.service`.
3. **Service Ordering:**
   `ballast-gpu-collector.service` sets `Before=ballast.service`. Your `ballast.service` unit should declare:
   ```ini
   Requires=ballast-gpu-collector.service
   After=ballast-gpu-collector.service
   ```
4. **No `--spawn-bin` or `--upstream-loopback`:**
   `confidential-gpu` rejects both fail-closed. Run your inference backend (e.g., `vLLM` with `--uds /run/ballast/vllm.sock`, zero disk KV offload) in a separate measured enclave unit owned by `ballast`, and unseal `BLSTW01` weights into a swap-free `0o700` `ramfs` mount (`/mnt/ramfs-weights`).

## Helper Binary Stdin / Stdout JSON Contract

`ballast-gpu-collector` (`CommandBridgeTransport`) spawns `--helper-bin` inside a sanitized environment (`env_clear()`, fixed `PATH`, denied `LD_*`/`DYLD_*`/`PYTHON*`/`BALLAST_*`/`OAGS_*`), verifies its SHA-256 against `--helper-sha256` on startup and on every `/proc/self/fd/<fd>` execution, and communicates over stdin/stdout:

### Request Written to Helper `stdin` (`GpuAttestRequestV1` + `\n`)

```json
{
  "schema_version": "ballast.gpu-attest-req.v1",
  "gpu_nonce_hex": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
}
```

- `gpu_nonce_hex` is the 64-character lowercase hex SHA-256 challenge derived from the CPU `v2_transcript` (`ballast:gpu-nonce:v1\0`).
- `ballast-gpu-collector` writes the single JSON line and closes `stdin` (EOF).

### Response Read from Helper `stdout` (`GpuAttestBatchResponseV1` + `\n`)

The helper must exit `0` and emit a single valid JSON object (no duplicate keys, bounded to 1 MiB) on `stdout`:

```json
{
  "schema_version": "ballast.gpu-attest-batch.v1",
  "gpus": [
    {
      "schema_version": "ballast.gpu-attestation.v1",
      "device_count": 1,
      "gpu_architecture": "hopper-h100",
      "spdm_request_base64": "<standard-base64-4..=256B-spdm-get-measurements-req>",
      "spdm_response_base64": "<standard-base64-140..=49152B-spdm-measurements-resp>",
      "cert_chain_pem": "-----BEGIN CERTIFICATE-----\n...\n-----END CERTIFICATE-----\n"
    }
  ]
}
```

- Supported `gpu_architecture` values: `"hopper-h100"`, `"blackwell-b200"`.
- Multi-GPU batches (`1..=16` entries): every entry in `gpus` must declare `device_count == gpus.len()` and the same `gpu_architecture`.
- `spdm_request_base64` / `spdm_response_base64` must carry the exact DMTF SPDM 1.2 `GET_MEASUREMENTS` request and signed `MEASUREMENTS` response bound to the 32-byte `gpu_nonce`.

## Deployment Steps

1. Install the collector helper binary as `root` with `0o755` (and `0o755` / `0o700` root-owned ancestor directories, no symlinks) and record its SHA-256 digest:

```sh
sudo install -o root -g root -m 0755 nvidia-cc-attest /usr/local/libexec/ballast/nvidia-cc-attest
sha256sum /usr/local/libexec/ballast/nvidia-cc-attest
```

2. Edit `ballast-gpu-collector.service` (or set `/etc/ballast/gpu-collector.env` with `GPU_HELPER_SHA256=<64-hex>`) and enable it:

```sh
sudo cp ballast-gpu-collector.service /etc/systemd/system/ballast-gpu-collector.service
sudo systemctl daemon-reload
sudo systemctl enable --now ballast-gpu-collector.service
```

3. Customize `tee-policy.example.json` with your exact measured SEV-SNP/TDX launch measurements, Intel `TD_QE` `MRSIGNER` / TCB floors (if on TDX), and expected GPU measurement digests + `expected_gpu_count`.

4. Start `ballast serve --assurance-tier confidential-gpu` with FIPS binary (`--features fips`), sealed `ramfs` weights, offline vendor PKI/CRL/Intel PCS files, and `--gpu-attest-socket /run/ballast-gpu`:

```sh
ballast serve \
  --listen 0.0.0.0:8443 \
  --tls-cert /etc/ballast/server.crt.pem \
  --tls-key /etc/ballast/server.key.pem \
  --assurance-tier confidential-gpu \
  --backend vllm \
  --upstream-uds /run/ballast/vllm.sock \
  --model-id meta-llama-3-8b \
  --sealed-weights-archive /opt/models/meta-llama-3-8b.blstw \
  --ram-weights-dir /mnt/ramfs-weights \
  --weight-kms-url https://kms.internal:8443 \
  --weight-kms-ca-cert /etc/ballast/kms-ca.pem \
  --weight-kms-pin-spki <64-hex-kms-spki-sha256> \
  --expected-weight-sha256 <64-hex-manifest-sha256> \
  --gpu-attest-socket /run/ballast-gpu \
  --gpu-root-pem /etc/ballast/pki/nvidia-root.pem \
  --amd-ark-pem /etc/ballast/pki/amd-ark.pem \
  --cpu-cert-chain-pem /etc/ballast/pki/amd-vcek-ask.pem \
  --crl-pem /etc/ballast/pki/vendor.crl.pem \
  --policy-file /etc/ballast/tee-policy.json \
  --oags-issuer-id enclave-issuer \
  --oags-issuer-pubkey <base64-ed25519-pubkey>
```

5. Verify from a remote client with offline PKI & policy enforcement:

```sh
ballast attest \
  --url https://enclave.example.com:8443/.well-known/attestation \
  --ca-cert /etc/ballast/ca.pem \
  --min-tier confidential-gpu \
  --require-hpke \
  --gpu-root-pem /etc/ballast/pki/nvidia-root.pem \
  --amd-ark-pem /etc/ballast/pki/amd-ark.pem \
  --cpu-cert-chain-pem /etc/ballast/pki/amd-vcek-ask.pem \
  --crl-pem /etc/ballast/pki/vendor.crl.pem \
  --policy-file /etc/ballast/tee-policy.json
```
