# SGLang Backend Guide

Ballast wraps `SGLang` (`sglang.launch_server`) behind its TLS 1.3 / HPKE / OAGS proxy perimeter.

## Tenant & Cache Isolation

- **Strategy:** `SingleTenantProcessLock` (`ballast_core::BackendIsolationMode::SingleTenantProcessLock`)
- **Behavior:** SGLang's RadixAttention tree cache does not provide a per-request cryptographic `cache_salt` isolation primitive comparable to `vLLM`. Accordingly, Ballast locks the proxy process to the **first** authenticated `tenant_id` seen after startup and rejects requests from any second `tenant_id` with HTTP `403` (`tenant_not_admitted`). Restart both the SGLang backend and `ballast` before reassigning the node to a different tenant.

## UDS vs Loopback Wiring

- **Loopback TCP (`sovereign-local` only):** `python3 -m sglang.launch_server` binds TCP (`--host 127.0.0.1 --port 30000`). Use `--upstream-loopback 127.0.0.1:30000 --allow-loopback-upstream` in `sovereign-local`.
- **UDS (`confidential-cpu` / `confidential-gpu`):** Confidential tiers require `--upstream-uds` (`0o600` UDS inside a `0o700` directory). If your SGLang release does not expose a native `--uds` option, place a minimal enclave-local `0o600` UDS-to-loopback forwarder (or local UDS shim running under the same UID inside the enclave network namespace) in front of `127.0.0.1:30000` so SGLang remains isolated from external interfaces.

## `sovereign-local` Supervision Recipe (`--spawn-bin`)

```sh
ballast serve \
  --listen 127.0.0.1:8443 \
  --tls-cert /etc/ballast/server.crt.pem \
  --tls-key /etc/ballast/server.key.pem \
  --assurance-tier sovereign-local \
  --backend sglang \
  --upstream-loopback 127.0.0.1:30000 \
  --allow-loopback-upstream \
  --model-id meta-llama-3-8b \
  --weights-path /opt/models/meta-llama-3-8b \
  --oags-issuer-id local-issuer \
  --oags-issuer-pubkey "<base64-ed25519-pubkey>" \
  --enable-hpke \
  --spawn-bin /usr/bin/python3 \
  --spawn-arg -m \
  --spawn-arg sglang.launch_server \
  --spawn-arg --model-path \
  --spawn-arg "{BALLAST_WEIGHTS_DIR}" \
  --spawn-arg --served-model-name \
  --spawn-arg meta-llama-3-8b \
  --spawn-arg --host \
  --spawn-arg 127.0.0.1 \
  --spawn-arg --port \
  --spawn-arg 30000 \
  --spawn-env CUDA_VISIBLE_DEVICES \
  --spawn-env HF_HUB_OFFLINE \
  --spawn-ready-timeout-secs 180
```

> **Notes:**
> - `--served-model-name` must match `--model-id` for the startup `GET /v1/models` check.
> - `--spawn-bin` clears `PYTHON*`, `LD_*`, `DYLD_*`, and `PATH` overrides; ensure the target Python environment has `sglang` installed in its default site-packages for `--spawn-bin` (or wrap it in an absolute executable entrypoint script).

## Confidential Tier Requirements (`confidential-cpu` / `confidential-gpu`)

In confidential tiers, `--spawn-bin` and `--upstream-loopback` are rejected fail-closed. Launch SGLang in a separate measured enclave unit pointing `--model-path` at the unsealed `ramfs` directory:

- **Disable disk / hierarchical KV offload:** Keep `--enable-hicache` and any disk/storage KV cache backends disabled/unset so KV tensors remain strictly in GPU/enclave RAM (`KvOffloadMode::Disabled`). Pass `--disable-radix-cache` if you want zero cross-request prefix reuse even within the single admitted tenant.
- **Disable request logging:** Keep `--log-requests` disabled and set `--log-level warning`.
- **Single-tenant lifecycle:** Tear down and restart SGLang + `ballast` between tenant sessions.
