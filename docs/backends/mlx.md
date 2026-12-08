# MLX Backend Guide (Apple Silicon)

Ballast wraps `mlx_lm.server` for hardened local serving on Apple Silicon (`macOS`).

## Assurance Tier Scope

- **Supported Tier:** `sovereign-local` only (`hardware_tee: "none"`).
- `confidential-cpu` and `confidential-gpu` require Linux `configfs-tsm` and Linux GPU SPDM collectors and always fail closed on macOS (`HardwareTeeUnavailable`).

## Tenant & Cache Isolation

- **Strategy:** `SingleTenantProcessLock` (`ballast_core::BackendIsolationMode::SingleTenantProcessLock`)
- **Behavior:** Ballast locks the proxy process to the first authenticated `tenant_id` and rejects any second distinct `tenant_id` with HTTP `403` (`tenant_not_admitted`). Restart both `mlx_lm.server` and `ballast` before serving another tenant.

## Loopback Wiring & Model ID Alignment

`mlx_lm.server` binds TCP (`--host 127.0.0.1 --port 8080`) and reports the `--model` argument as its model ID in `GET /v1/models`.

- Ensure `--model-id` passed to `ballast serve` **exactly matches** the `id` returned by `mlx_lm.server` on `GET /v1/models` (when passing a directory path like `{BALLAST_WEIGHTS_DIR}` to `--model`, `mlx_lm.server` typically reports that exact path string unless aliased or loaded by model ID — test `GET /v1/models` on your installed `mlx-lm` version to confirm).

## `sovereign-local` Supervision Recipe (`--spawn-bin`)

```sh
ballast serve \
  --listen 127.0.0.1:8443 \
  --tls-cert /path/to/server.crt.pem \
  --tls-key /path/to/server.key.pem \
  --assurance-tier sovereign-local \
  --backend mlx \
  --upstream-loopback 127.0.0.1:8080 \
  --allow-loopback-upstream \
  --model-id /path/to/mlx-model \
  --weights-path /path/to/mlx-model \
  --oags-issuer-id local-issuer \
  --oags-issuer-pubkey "<base64-ed25519-pubkey>" \
  --enable-hpke \
  --spawn-bin /path/to/venv/bin/mlx_lm.server \
  --spawn-arg --model \
  --spawn-arg "{BALLAST_WEIGHTS_DIR}" \
  --spawn-arg --host \
  --spawn-arg 127.0.0.1 \
  --spawn-arg --port \
  --spawn-arg 8080 \
  --spawn-env HF_HUB_OFFLINE \
  --spawn-ready-timeout-secs 120
```

> **Notes:**
> - Remember that `--allow-loopback-upstream` exposes `127.0.0.1:8080` to local processes on the same macOS host because loopback TCP does not enforce `SO_PEERCRED`.
> - Ensure `--spawn-bin` points to an absolute, non-symlink executable owned by your user (or `root`) in a `0o755`/`0o700` directory with no group/world write bits (`(mode & 0o022) == 0`).
> - Note on `--spawn-ready-timeout-secs`: if loading large unified-memory weights takes longer than 120 seconds, increase up to `600`.
