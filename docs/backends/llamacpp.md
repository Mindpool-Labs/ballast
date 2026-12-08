# llama.cpp Backend Guide

Ballast wraps `llama-server` (`llama.cpp`) behind its TLS 1.3 / HPKE / OAGS proxy perimeter for CPU, bare-metal, air-gapped, and confidential deployments.

## Tenant & Cache Isolation

- **Strategy:** `DisablePromptCache` (`ballast_core::BackendIsolationMode::DisablePromptCache`)
- **Behavior:** Ballast injects `"cache_prompt": false` into forwarded requests so `llama-server` does not reuse KV prompt slots across requests or tenants.

## UDS vs Loopback Wiring

- **Loopback TCP (`sovereign-local` only):** Bind `llama-server` to `--host 127.0.0.1 --port 8080` and pass `--upstream-loopback 127.0.0.1:8080 --allow-loopback-upstream` to `ballast serve`.
- **UDS (`confidential-cpu` / `confidential-gpu`):** Confidential tiers require `--upstream-uds` (`0o600` UDS inside a `0o700` directory). Place an enclave-local `0o600` UDS-to-loopback forwarder (under the same UID inside the enclave network namespace) in front of `llama-server`'s `127.0.0.1` listener so nothing is exposed outside the enclave.

## `sovereign-local` Supervision Recipe (`--spawn-bin`)

```sh
ballast serve \
  --listen 127.0.0.1:8443 \
  --tls-cert /etc/ballast/server.crt.pem \
  --tls-key /etc/ballast/server.key.pem \
  --assurance-tier sovereign-local \
  --backend llama-cpp \
  --upstream-loopback 127.0.0.1:8080 \
  --allow-loopback-upstream \
  --model-id qwen2.5-7b-instruct \
  --weights-path /opt/models/qwen2.5-7b-gguf \
  --oags-issuer-id local-issuer \
  --oags-issuer-pubkey "<base64-ed25519-pubkey>" \
  --enable-hpke \
  --spawn-bin /usr/local/bin/llama-server \
  --spawn-arg -m \
  --spawn-arg "{BALLAST_WEIGHTS_DIR}/model.gguf" \
  --spawn-arg --alias \
  --spawn-arg qwen2.5-7b-instruct \
  --spawn-arg --host \
  --spawn-arg 127.0.0.1 \
  --spawn-arg --port \
  --spawn-arg 8080 \
  --spawn-ready-timeout-secs 120
```

> **Notes:**
> - Pass `--alias <model-id>` to `llama-server` so `GET /v1/models` returns the exact `--model-id` configured on `ballast serve`.
> - For embeddings (`ballast serve --enable-embeddings`), pass `--embeddings` to `llama-server`.

## Confidential Tier Requirements (`confidential-cpu` / `confidential-gpu`)

In confidential tiers, `--spawn-bin` and `--upstream-loopback` are rejected fail-closed. Launch `llama-server` in a measured enclave service unit pointing `-m` at the unsealed `ramfs` weights file:

- **Disable disk slot / prompt caching:** Do **not** set `--slot-save-path` so KV slots are never serialized to disk (`KvOffloadMode::Disabled`).
- **Disable request/prompt logging:** Do **not** pass `--log-verbose`; keep logging minimal or disabled (`--log-disable` if supported by your `llama-server` build).
- **Disable `mmap` when required by enclave memory policy:** Pass `--no-mmap` so weights unsealed into `ramfs` are read into private process RAM cleanly.
