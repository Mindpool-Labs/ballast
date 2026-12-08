# Sovereign-Local Example (`vLLM` + Systemd Supervision)

This example demonstrates a hardened `sovereign-local` deployment on Linux where `ballast serve` supervises a local `vLLM` worker over a `0o600` Unix domain socket inside a `0o700` runtime directory (`/run/ballast/vllm.sock`), with HPKE encryption enabled and zero Python exposed to the network.

## Prerequisites

1. Build or install `ballast` to `/usr/local/bin/ballast` (non-symlink, owned by `root`, mode `0o755`).
2. Install `vllm` to `/usr/local/bin/vllm` (or set `--spawn-bin` to your absolute `vllm` executable path, non-symlink, owned by `root` or `ballast`, no group/world write bits).
3. Create a dedicated system user and configuration/model directories:

```sh
sudo useradd --system --no-create-home --shell /usr/sbin/nologin ballast
sudo install -d -o root -g ballast -m 0750 /etc/ballast
sudo install -d -o ballast -g ballast -m 0700 /var/lib/ballast/receipts
```

4. Place TLS material in `/etc/ballast/`:
   - `/etc/ballast/server.crt.pem` (`0o644`)
   - `/etc/ballast/server.key.pem` (`0o640`, `root:ballast`)
   - `/etc/ballast/oags-issuer.pub` (standard base64 Ed25519 verifying key)

5. Measure your local model weights and record the SHA-256 manifest digest:

```sh
ballast verify-weights --path /opt/models/meta-llama-3-8b
```

6. Create `/etc/ballast/sovereign-local.env` (`0o640`, `root:ballast`) with:

```sh
BALLAST_MODEL_ID=meta-llama-3-8b
BALLAST_WEIGHT_SHA256=<64-char-lowercase-hex-manifest-sha256>
BALLAST_OAGS_ISSUER_ID=local-issuer
BALLAST_OAGS_ISSUER_PUBKEY=<base64-ed25519-pubkey>
CUDA_VISIBLE_DEVICES=0
HF_HUB_OFFLINE=1
```

## Install and Start the Systemd Service

```sh
sudo cp ballast-vllm.service /etc/systemd/system/ballast-vllm.service
sudo systemctl daemon-reload
sudo systemctl enable --now ballast-vllm.service
sudo journalctl -u ballast-vllm.service -f
```

> **Supervision & Teardown Note:** `ballast-vllm.service` sets `KillMode=control-group` and `RuntimeDirectoryMode=0700`. Under `--spawn-bin`, Ballast isolates `vLLM` in its own process group, cleans the environment, creates `/run/ballast/vllm.sock` under `umask(0o077)` (`0o600`), and tears down the child process group fail-closed on exit.

## Verify Attestation & Send a Request

From a client host (or locally using your CA cert):

```sh
ballast attest \
  --url https://127.0.0.1:8443/.well-known/attestation \
  --ca-cert /etc/ballast/ca.pem \
  --require-hpke

ballast chat \
  --url https://127.0.0.1:8443 \
  --ca-cert /etc/ballast/ca.pem \
  --model meta-llama-3-8b \
  --grant-file /path/to/grant.oags \
  --prompt-file /path/to/prompt.txt \
  --stream
```
