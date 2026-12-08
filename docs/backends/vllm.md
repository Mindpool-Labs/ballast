# vLLM Backend Guide

Ballast wraps `vLLM` behind its TLS 1.3 / HPKE / OAGS proxy perimeter while preserving prefix-caching efficiency safely across tenants.

## Tenant & Cache Isolation

- **Strategy:** `HmacCacheSalt` (`ballast_core::BackendIsolationMode::HmacCacheSalt`)
- **Behavior:** Ballast strips any client-supplied `cache_salt` field and injects a deterministic server-derived HMAC-SHA-256 `cache_salt` keyed by `(boot_secret, tenant_id)`. Multiple tenants can share one `vLLM` instance without cross-tenant KV prefix cache leakage.

## UDS vs Loopback Wiring

- **Preferred (`0o600` UDS):** Bind `vLLM` to a Unix domain socket inside a `0o700` directory owned by the same user running `ballast` (e.g., `/run/ballast/vllm.sock`). Mandatory for `confidential-cpu` and `confidential-gpu`.
- **Loopback TCP (`sovereign-local` only):** If running `vLLM` on `127.0.0.1:8000`, pass `--upstream-loopback 127.0.0.1:8000 --allow-loopback-upstream`.

## `sovereign-local` Supervision Recipe (`--spawn-bin`)

`ballast serve --spawn-bin` can launch and supervise `vLLM` directly in `sovereign-local`:

```sh
mkdir -m 0700 -p /run/ballast

ballast serve \
  --listen 127.0.0.1:8443 \
  --tls-cert /etc/ballast/server.crt.pem \
  --tls-key /etc/ballast/server.key.pem \
  --assurance-tier sovereign-local \
  --backend vllm \
  --upstream-uds /run/ballast/vllm.sock \
  --model-id meta-llama-3-8b \
  --weights-path /opt/models/meta-llama-3-8b \
  --oags-issuer-id local-issuer \
  --oags-issuer-pubkey "<base64-ed25519-pubkey>" \
  --enable-hpke \
  --spawn-bin /usr/local/bin/vllm \
  --spawn-arg serve \
  --spawn-arg "{BALLAST_WEIGHTS_DIR}" \
  --spawn-arg --served-model-name \
  --spawn-arg meta-llama-3-8b \
  --spawn-arg --uds \
  --spawn-arg "{BALLAST_UPSTREAM_UDS}" \
  --spawn-arg --enable-prefix-caching \
  --spawn-arg --disable-log-requests \
  --spawn-env CUDA_VISIBLE_DEVICES \
  --spawn-env HF_HUB_OFFLINE \
  --spawn-ready-timeout-secs 180
```

> **Notes:**
> - `--served-model-name` must match `--model-id` because `ballast serve` verifies `GET /v1/models` on startup.
> - Ballast sets `umask(0o077)` before spawning and tightens the UDS to `0o600`.
> - Never pass secrets via `--spawn-arg` (`/proc/<pid>/cmdline` is readable locally).
> - `--spawn-env` rejects `PATH`, `LD_*`, `DYLD_*`, `PYTHON*`, `BALLAST_*`, `OAGS_*`, `GCONV_PATH`, `IFS`, `ENV`, and `BASH_ENV`.

## Confidential Tier Requirements (`confidential-cpu` / `confidential-gpu`)

In confidential tiers, `--spawn-bin` and `--upstream-loopback` are rejected fail-closed. Launch `vLLM` as a separate measured service unit inside the enclave before `ballast serve` starts, pointing `--model` at the unsealed `ramfs` weights directory (e.g., `/mnt/ramfs-weights/weights`):

- **Disable disk/external KV offload:** Do **not** configure `--kv-transfer-config` or external KV stores (e.g., LMCache / disk offload). Keep KV blocks strictly in GPU/enclave memory (`KvOffloadMode::Disabled`).
- **Disable prompt logging:** Pass `--disable-log-requests` and `--uvicorn-log-level warning` so `vLLM` never logs prompt payloads or HTTP request bodies.
- **Offline mode:** Set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` inside the measured unit so `vLLM` never attempts outbound Hugging Face network fetches.
- **Socket permissions:** Ensure `vLLM` creates its UDS inside a `0o700` directory with `0o600` permissions under the same UID as `ballast`.
