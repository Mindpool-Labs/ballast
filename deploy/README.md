# Ballast Production Deployment Kit

This directory contains production deployment manifests and operational runbooks for running `ballast` under `systemd` or Kubernetes with fail-closed confidentiality, attestation, and audit controls.

## Layout

- `systemd/ballast-ram-weights.mount`: Swap-free Linux `ramfs` mount at `/run/ballast/ram-weights` (`Options=mode=0700,nosuid,nodev,noexec`).
- `systemd/ballast-gpu-collector.service`: Hardened systemd unit serving GPU SPDM attestation batches over `0o600` UDS (`/run/ballast-gpu/gpu-attest.sock`).
- `systemd/ballast.service`: Hardened systemd unit running `/usr/local/bin/ballast serve`.
- `systemd/ballast.env.example`: Flag template for `confidential-cpu` and `confidential-gpu` deployments.
- `kubernetes/ballast-deployment.yaml`: Hardened Kubernetes `Deployment`, `Service`, and `NetworkPolicy` implementing the zero-network-Python sidecar pattern.

---

## 1. Systemd Deployment (`confidential-cpu` / `confidential-gpu`)

### Prerequisites

1. Build `ballast` with `--features fips` for FIPS-capable TLS 1.3 (`aws-lc-fips-sys`; no CMVP validation claimed) and install binaries as `root` (`0o755`):
   - `/usr/local/bin/ballast`
   - `/usr/local/bin/ballast-gpu-collector` (`confidential-gpu` hosts only)
2. Create the unprivileged service user and state directories:
   ```sh
   sudo useradd --system --home-dir /nonexistent --shell /usr/sbin/nologin ballast
   sudo install -d -o root -g ballast -m 0750 /etc/ballast /etc/ballast/tls /etc/ballast/pki
   sudo install -d -o ballast -g ballast -m 0700 /var/lib/ballast /var/lib/ballast/receipts /var/lib/ballast/models
   ```
3. Provision `0o600` secrets owned by `ballast:ballast` (never inline secrets in unit files):
   - `/etc/ballast/tls/server.crt.pem` and `/etc/ballast/tls/server.key.pem` (`0o600`)
   - `/etc/ballast/metrics-bearer.token` (`0o600`, 32–256 bytes, e.g., `openssl rand -hex 32 > /etc/ballast/metrics-bearer.token`)
   - `/etc/ballast/ballast.env` (`0o600`, copied from `systemd/ballast.env.example`)

### Install Units

`systemd` requires `.mount` unit filenames to match the escaped `Where=` path:

```sh
MOUNT_UNIT="$(systemd-escape -p --suffix=mount /run/ballast/ram-weights)"
sudo cp deploy/systemd/ballast-ram-weights.mount "/etc/systemd/system/${MOUNT_UNIT}"
sudo cp deploy/systemd/ballast.service /etc/systemd/system/ballast.service
```

For `confidential-gpu` hosts, also install `ballast-gpu-collector.service` (must run under the exact same `User=ballast` UID as `ballast.service`, enforced via `SO_PEERCRED`) and configure `/etc/ballast/gpu-collector.env` (`0o600`) with `GPU_HELPER_BIN` and `GPU_HELPER_SHA256`:

```sh
sudo cp deploy/systemd/ballast-gpu-collector.service /etc/systemd/system/ballast-gpu-collector.service
sudo systemctl daemon-reload
sudo systemctl enable --now "${MOUNT_UNIT}" ballast-gpu-collector.service ballast.service
```

On `confidential-cpu` hosts (no CC GPU), omit `ballast-gpu-collector.service` and use Profile A in `ballast.env.example`.

### Backend Isolation Note

In `confidential-cpu` and `confidential-gpu`, `--spawn-bin` and `--upstream-loopback` are rejected fail-closed. Run your inference backend (e.g., `vLLM`) in its own measured service unit owned by `ballast`, bound strictly to a `0o600` UDS inside a `0o700` directory (`/run/ballast/vllm.sock`), with offline flags (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), `--disable-log-requests`, and no disk or external KV cache offload.

---

## 2. Kubernetes Deployment (Zero-Network-Python Sidecar)

`deploy/kubernetes/ballast-deployment.yaml` places `ballast` and the Python inference backend (`vllm-backend`) in the same Pod sharing a `0o700` `emptyDir` UDS volume (`/run/ballast`):

- `vllm-backend` exposes **zero network ports** and sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
- Both containers enforce `readOnlyRootFilesystem: true`, `allowPrivilegeEscalation: false`, `runAsNonRoot: true`, `capabilities: { drop: ["ALL"] }`, and `seccompProfile: { type: RuntimeDefault }`.
- TLS and metrics bearer token `Secret` volumes are mounted with `defaultMode: 384` (`0o600`).
- `readinessProbe` and `livenessProbe` check `HTTPS GET /healthz` on port `8443`.
- `NetworkPolicy` restricts ingress strictly to TCP `8443` from authorized client namespaces and denies unrestricted egress.

> **Confidential Tiers on Kubernetes:** Kubernetes `emptyDir: { medium: Memory }` mounts `tmpfs`, whereas `ballast` requires Linux `ramfs` (`RAMFS_MAGIC`) to unseal `BLSTW01` archives in `confidential-cpu` and `confidential-gpu`. For confidential tiers on Kubernetes, provision a host `ramfs` mount inside the confidential VM node and mount it at `/run/ballast/ram-weights`.

---

## 3. Offline PKI, CRL & `TeePolicy` Verification

Verify live enclave attestation from an operator or client host against pinned offline vendor roots, X.509 CRLs, and a fail-closed `TeePolicy` JSON document before sending inference traffic:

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

- On **Intel TDX** nodes, pass `--intel-root-pem`, `--intel-tcb-info-json`, `--intel-qe-identity-json`, and `--intel-tcb-signing-chain-pem` in place of `--amd-ark-pem` and `--cpu-cert-chain-pem`.
- Refresh offline CRLs and signed Intel PCS collateral on an out-of-band schedule before `nextUpdate` expiry; `ballast attest --require-pki` and `confidential-gpu` startup fail closed on expired or revoked certificates.

---

## 4. Receipt Ledger Verification

When `--receipt-log-dir` is enabled, Ballast writes fsynced, hash-chained `Ed25519`-signed `InferenceReceiptV1` records to `receipts-<boot>-<key>.jsonl` (first line carries the boot attestation bundle).

Verify the full chain and defeat trailing-receipt truncation attacks by pinning the last known sequence number and line digest:

```sh
ballast verify-ledger \
  --ledger /var/lib/ballast/receipts/receipts-<boot>-<key>.jsonl \
  --pubkey <base64-ed25519-receipt-verifying-key> \
  --expected-min-seq 1024 \
  --expected-head-sha256 <64-hex-sha256-of-last-line>
```

---

## 5. Operator-Authenticated `GET /metrics`

Prometheus scraping on `GET /metrics` is disabled (`501`) unless `--metrics-token-file` points to a `0o600` regular non-symlink file containing a 32–256 byte bearer token. Metrics expose only content-free operational posture and counters (assurance tier, backend kind, FIPS status, in-flight concurrency, and request/receipt/token totals).

```sh
METRICS_TOKEN="$(cat /etc/ballast/metrics-bearer.token)"
curl --fail --tlsv1.3 \
  --cacert /etc/ballast/pki/proxy-ca.pem \
  -H "Authorization: Bearer ${METRICS_TOKEN}" \
  https://enclave.example.invalid:8443/metrics
```
