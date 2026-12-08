# Phase 6: Hardware Bridge, Backend Supervision, and Public OSS Release (`v0.4.0`)

**Target Release:** `v0.4.0` (Feature Freeze & Public OSS Release)
**License:** Apache-2.0 (`SPDX-License-Identifier: Apache-2.0`)
**Workspace MSRV:** Rust `1.88` (aligned with locked `Cargo.lock` dependency graph), `--offline --locked`, zero new external crates

---

## 1. Objective & Scope

Phase 6 completes the remaining operational, hardware-integration, and release-engineering deliverables required for Ballast's public Apache-2.0 release:

1. **Reference Linux GPU CC Attestation Collector (`crates/ballast-gpu-collector`):**
   - A standalone, `#![forbid(unsafe_code)]` Rust crate (`ballast_gpu_collector` library + `ballast-gpu-collector` binary) implementing the `0o600` Unix domain socket server protocol expected by `ballast-attest::NvidiaCcSocketCollector`.
   - Exposes a pluggable `GpuSpdmTransport` trait with a fail-closed, SHA-256-pinned `CommandBridgeTransport` for Linux NVIDIA Confidential Computing hosts (Hopper H100 / Blackwell B200, 1–16 GPUs), plus `#[cfg(test)]`-only fixture transports for deterministic testing.
2. **Opt-In Local Backend Process Supervision (`ballast serve --spawn-bin` — `sovereign-local` only):**
   - Optional child-process supervisor in `crates/ballast/src/supervisor.rs` for `sovereign-local` deployments, allowing operators to launch `vLLM`, `SGLang`, `MLX`, or `llama.cpp` directly under `ballast serve` with sanitized environment inheritance, deterministic placeholder substitution, atomic `0o600` socket creation (`umask(0o077)`), exclusive socket-directory locking, bounded readiness probing, unexpected-exit fail-closed shutdown, and process-group `SIGTERM` → `SIGKILL` cleanup.
   - Confidential tiers (`confidential-cpu`, `confidential-gpu`) explicitly reject `--spawn-bin` fail-closed and require measured host/enclave service units so backend arguments, weight paths, and no-disk-KV-offload invariants remain bound by the enclave image.
3. **Public OSS Documentation, Examples, and Release Engineering:**
   - Complete, clean-room OSS documentation (`README.md`, `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `docs/architecture.md`, `docs/backends/{vllm,sglang,mlx,llamacpp}.md`).
   - Reference deployment examples (`examples/sovereign-local/`, `examples/confidential-gpu/`).
   - Hardened `.github/workflows/release.yml` (multi-target release archives, Linux FIPS archive with runtime FIPS test gate, `SHA256SUMS`, CycloneDX SBOM, Cosign keyless OIDC bundle, SLSA build provenance, `--remap-path-prefix` path stripping) and minimal non-root `Dockerfile` (shipping `ballast`).
   - Workspace version bump to `0.4.0` and MSRV update to `1.88`.

### Explicit Non-Goals
- No custom GPU kernels, no proprietary C/FFI linking (`libnvidia-ml.so`), and no `unsafe` code anywhere in the workspace.
- No mock-TEE or fixture-collector flags in production CLI binaries (`ballast` or `ballast-gpu-collector`).
- No backend process supervision in `confidential-cpu` or `confidential-gpu` tiers.
- No automatic restart loops for crashed inference backends (fail closed on child exit).
- No changes to wire schemas (`AttestationBundleV1`, `InferenceReceiptV1`, `HpkeRequestEnvelopeV1`, `HpkeStreamChunkV1`, `GpuAttestRequestV1`, `GpuAttestBatchResponseV1`).

---

## 2. Hard Invariants

1. **Workspace Lints:** Every crate (including `ballast-gpu-collector`) inherits `[lints] workspace = true`: `unsafe_code = "forbid"`, `clippy::all = "deny"`, `unwrap_used = "deny"`, `expect_used = "deny"`, `panic = "deny"`, `arithmetic_side_effects = "deny"`, `indexing_slicing = "deny"`, `cast_possible_truncation = "deny"`.
2. **Zero Content Leakage:** Neither `ballast-gpu-collector` nor the backend supervisor may ever log prompts, responses, raw keys, grants, or raw parser/helper error text containing untrusted input. All helper/parse errors emit fixed static diagnostic codes.
3. **Zero New External Crates:** Enable `"process"` on existing workspace `tokio` (already satisfied by `Cargo.lock` with zero new packages), add existing workspace `rustix` to `crates/ballast/Cargo.toml`, and keep `--offline --locked` green.
4. **Honest Assurance Reporting:** `ballast-gpu-collector` refuses to run on non-Linux hosts (`HardwareTeeUnavailable`). Production binaries never accept synthetic/mock GPU fixtures. Cross-platform fixture tests do not claim hardware support; Linux hardware support requires an end-to-end Linux run against a real NVIDIA CC helper and `NvidiaCcSocketCollector`.
5. **Clean-Room OSS Posture:** Zero internal strategy notes, private customer names, commercial roadmaps, or local developer filesystem paths in tracked code, docs, examples, or release archives. Release builds strip runner paths with `--remap-path-prefix`.

---

## 3. Workstream A — `crates/ballast-gpu-collector`

### 3.1 Crate Structure & Dependencies
- Workspace member: `crates/ballast-gpu-collector` (`[lints] workspace = true`)
- Outputs:
  - Library `ballast_gpu_collector` (`src/lib.rs`, `src/server.rs`, `src/transport.rs`, `src/error.rs`)
  - Binary `ballast-gpu-collector` (`src/main.rs`)
- Runtime dependencies (all from workspace `Cargo.toml`): `ballast-core`, `ballast-crypto`, `clap`, `hex`, `rustix`, `serde`, `serde_json`, `thiserror`, `tokio`, `tracing`, `tracing-subscriber`.
- Dev-dependencies (from workspace `Cargo.toml`): `ballast-attest`, `tempfile`.
- New helper in `crates/ballast-crypto/src/lib.rs` (Wave 0): `pub fn sha256_reader<R: std::io::Read>(reader: &mut R) -> Result<String, CryptoError>` using streaming `aws_lc_rs::digest::Context::new(&SHA256)`.

### 3.2 UDS Wire Protocol & Security Contract
Matches `crates/ballast-attest/src/provider.rs::NvidiaCcSocketCollector` verbatim:
- **Socket path:** `<socket-dir>/gpu-attest.sock`.
- **Same-UID Requirement:** `ballast-gpu-collector` MUST run under the same effective UID as `ballast serve` (verified by both sides via `SO_PEERCRED` on Linux).
- **Directory, Lockfile & Stale-Socket Hygiene:**
  - `<socket-dir>` must be an absolute path, not a symlink, a directory, owned by effective UID (`rustix::process::geteuid()`), with exact mode `0o700`. Every canonical ancestor directory must be owned by `root` or effective UID and must not be group/world-writable unless sticky (`0o1000`).
  - Acquire an exclusive non-blocking advisory lock (`rustix::fs::flock` `NonBlockingLockExclusive`) on `<socket-dir>/.gpu-attest.lock` (opened `O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC`, mode `0o600`, so child helpers never inherit the lock fd) before touching `gpu-attest.sock`, and hold the lock fd for the lifetime of the server. If locked by another instance, fail closed (`CollectorError::AlreadyRunning`).
  - If `gpu-attest.sock` already exists: capture `(dev, ino)` via `symlink_metadata`, verify non-symlink + `is_socket()` + euid owner; attempt a non-blocking `UnixStream::connect` — unlink ONLY if connect fails with `ConnectionRefused` AND a fresh `symlink_metadata` confirms identical `(dev, ino)`, non-symlink, `is_socket()`, and euid owner; on `Ok` or any other error (such as `WouldBlock` / full backlog), fail closed (`CollectorError::AlreadyRunning`).
  - Set process umask to `0o077` (`rustix::process::umask`) before binding `UnixListener` at `<socket-dir>/gpu-attest.sock`, then immediately set mode `0o600` (`PermissionsExt::from_mode(0o600)`) and record the created socket's `(dev, ino)`.
  - Register Unix `SIGINT` (`SignalKind::interrupt()`) and `SIGTERM` (`SignalKind::terminate()`) signal streams BEFORE acquiring the lock or binding. On shutdown or drop of the server guard, unlink only if the path still matches the recorded `(dev, ino)` (non-symlink, `is_socket()`, euid owner) before releasing the lockfile.
- **Peer Authentication:**
  - On Linux (`#[cfg(target_os = "linux")]`): every accepted connection MUST verify `SO_PEERCRED` (`rustix::net::sockopt::socket_peercred`) has `cred.uid == geteuid()`. Mismatched peers are dropped immediately without reading or writing.
  - On non-Linux: production `main` refuses to start (`CollectorError::HardwareTeeUnavailable`). Library `serve_uds_with_transport` is callable on Unix for cross-platform protocol tests using `#[cfg(test)]` transports.
- **Asymmetric Framing & Deadlines (No Request-EOF Deadlock):**
  - Per-connection total deadline: `4.5s` (`COLLECT_CONNECTION_DEADLINE`, leaving `500ms` margin inside `NvidiaCcSocketCollector`'s `5s` client deadline).
  - Concurrency: serialized via `Arc<tokio::sync::Semaphore>` with `1` permit. The `OwnedSemaphorePermit` is acquired within the connection deadline and held until the helper process has exited and been reaped (never released while a helper is still running).
  - **Request framing:** `NvidiaCcSocketCollector` writes `<json>\n` and keeps its write half open while reading the response. Therefore, the server reads up to `MAX_GPU_REQUEST_BYTES` (`1024`) bytes until the first `\n` and **never waits for EOF**. If extra bytes beyond `\n` were already read in the same chunk, reject immediately (`"invalid_request"`). Reject frames lacking `\n` or exceeding `1024` bytes.
  - Parse via `parse_json_no_duplicate_keys::<GpuAttestRequestV1>` and `req.validate()`; decode `req.gpu_nonce_hex` into `[u8; 32]`.
  - Call `transport.collect_batch(&nonce_bytes, remaining_deadline).await`.
  - Validate returned `GpuAttestBatchResponseV1` via `batch.validate()`.
  - Serialize to JSON + `\n`; reject if total frame length `> MAX_GPU_RESPONSE_BYTES` (`1_048_576`).
  - Write frame, flush, and call `shutdown()` on the write half before closing (the client requires EOF after the response `\n`).

### 3.3 `GpuSpdmTransport` & `CommandBridgeTransport`
```rust
pub trait GpuSpdmTransport: Send + Sync + std::fmt::Debug {
    fn collect_batch<'a>(
        &'a self,
        gpu_nonce: &'a [u8; 32],
        deadline: std::time::Instant,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<GpuAttestBatchResponseV1, CollectorError>> + Send + 'a>,
    >;
}
```
- **`CommandBridgeTransport`** (production Linux transport):
  - Configured with:
    - `helper_bin: PathBuf`: absolute, not a symlink, regular file, owned by `root` (uid 0) or effective UID, `(mode & 0o022) == 0`, executable `(mode & 0o111) != 0`. Immediate parent directory must be owned by `root` or effective UID with `(mode & 0o022) == 0`; all canonical ancestor directories must be owned by `root` or effective UID and not group/world-writable unless sticky (`0o1000`).
    - `helper_sha256: String`: mandatory 64-char lowercase hex SHA-256 digest pin.
    - `helper_args: Vec<String>`: optional extra argv arguments (no shell).
    - `helper_env_allowlist: Vec<String>`: optional inherited env var names. Rejects `PATH` and any name matching `LD_*`, `DYLD_*`, `PYTHON*`, `BALLAST_*`, `OAGS_*`, `GCONV_PATH`, `IFS`, `ENV`, `BASH_ENV`.
    - `timeout: Duration`: default `3.5s` (bounded `100ms..=4000ms`), capped by the connection's remaining deadline.
  - **Execution & Digest Binding:**
    - Walk from `/` component-by-component using `rustix::fs::openat` with `OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::DIRECTORY | OFlags::CLOEXEC`, verifying `fstat` on each directory fd (owned by `root` or `euid`, `(mode & 0o022) == 0` unless sticky `0o1000` on non-immediate ancestors; immediate parent strictly `(mode & 0o022) == 0`), and open the final executable leaf via `openat(&parent_fd, leaf, OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC, Mode::empty())`.
    - On startup (`CommandBridgeTransport::new`), verify `fstat` invariants on the opened leaf fd (regular file, owner `0` or `euid`, `(mode & 0o022) == 0`, `(mode & 0o111) != 0`), compute streaming SHA-256 via `ballast_crypto::sha256_reader`, and verify against `helper_sha256` with `ballast_crypto::constant_time_eq`.
    - On each `collect_batch` invocation on Linux (`#[cfg(target_os = "linux")]`): re-open via the verified `openat` chain, re-verify `fstat` + streaming SHA-256 (constant-time), clear `FD_CLOEXEC` via `rustix::io::fcntl_setfd(&file, FdFlags::empty())`, and spawn `tokio::process::Command::new(format!("/proc/self/fd/{}", file.as_raw_fd()))` while holding `file` open across `spawn()`, then drop `file` immediately in the parent. (Note: script interpreters and dynamic libraries loaded by the helper are part of the host/TEE root of trust, not pinned by the single helper digest; documented honestly in `docs/`.)
    - Fixed trusted `PATH`: `/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin` (never inherited or overridden).
    - Spawn in its own process group (`CommandExt::process_group(0)`), `env_clear()`, fixed `PATH` + allowlisted env vars, `stdin(Stdio::piped())`, `stdout(Stdio::piped())`, `stderr(Stdio::null())`, `kill_on_drop(true)`. Capture `pgid = child.id()` immediately after spawn and store it in a process-group guard.
    - Write `<GpuAttestRequestV1 JSON>\n` to stdin and drop stdin (closing EOF to helper).
    - Read stdout capped at `MAX_GPU_RESPONSE_BYTES` (`1_048_576`) within `min(self.timeout, remaining_deadline)`, observing leader exit without reaping via `waitid(WaitId::Pid(pid), EXITED | NOWAIT)` so the leader zombie keeps `pgid` reserved in the kernel table.
    - **Unconditional process-group cleanup (every exit path, zero PGID-reuse window):** Before reaping the leader or releasing the semaphore permit, send `SIGTERM` to `pgid` (`rustix::process::kill_process_group`), wait up to `300ms` if still running, send `SIGKILL` to `pgid`, and ONLY THEN call `child.wait().await` to reap the leader. (If dropped while in-flight, the guard sends `SIGKILL` to `pgid` before reaping.)
    - Require exit status `0`, parse stdout via `parse_json_no_duplicate_keys::<GpuAttestBatchResponseV1>`, validate via `batch.validate()`, and return `batch`. Never log raw parser/schema error text; emit only fixed static diagnostic codes.

### 3.4 CLI Interface (`ballast-gpu-collector`)
```text
ballast-gpu-collector \
  --socket-dir <0o700-dir> \
  --helper-bin <absolute-path> \
  --helper-sha256 <64-hex> \
  [--helper-arg <arg>]... \
  [--helper-env <NAME>]... \
  [--helper-timeout-ms <100..=4000>]
```
- Fails closed on non-Linux with `CollectorError::HardwareTeeUnavailable`.
- Zero mock/fixture CLI flags.

---

## 4. Workstream B — Opt-In Local Backend Supervision (`ballast serve --spawn-bin`)

### 4.1 Wave 0 Shared Contracts (`ballast-core` & `ballast-proxy`)
1. **`crates/ballast-core/src/endpoint.rs`:**
   - Add `EndpointError::SocketNotFound` variant (returned by `validate_unix_socket_path` when `symlink_metadata(path)` yields `io::ErrorKind::NotFound`, allowing callers to distinguish missing socket from I/O or permission errors).
   - Add `pub fn validate_endpoint_pre_spawn(endpoint: &BackendEndpoint, tier: AssuranceTier, allow_loopback_upstream: bool) -> Result<(), EndpointError>`:
     - For `LoopbackTcp`: identical to `validate_endpoint`.
     - For `UnixSocket(path)`: validates `path.is_absolute()`, parent directory exists, is not a symlink, is a directory, owned by effective UID, mode `0o700`. If `path` already exists: rejects symlinks, non-sockets, and sockets not owned by effective UID.
2. **`crates/ballast-proxy/src/state.rs` & `lib.rs`:**
   - Keep `ProxyState::new(config)` 100% unchanged (always validates endpoint immediately).
   - Add typestate `pub struct PendingProxyState { state: ProxyState, endpoint: BackendEndpoint, tier: AssuranceTier, allow_loopback_upstream: bool }` with:
     - `ProxyState::new_pending_upstream(config: ProxyConfig) -> Result<PendingProxyState, ProxyError>` (restricted to `AssuranceTier::SovereignLocal`; calls `validate_endpoint_pre_spawn`, completes TLS/weight verification/unsealing/attestation setup, and returns `PendingProxyState` which CANNOT be passed to `serve_tls` or `router`).
     - `PendingProxyState::weights_dir(&self) -> &Path` (returns `unsealed_weights_path()` if sealed RAM weights are active, else the configured `weights_path`).
     - `PendingProxyState::verify_and_finalize(self) -> Result<ProxyState, ProxyError>` (runs full `validate_endpoint` and returns `ProxyState`).
3. **`crates/ballast-proxy/src/server.rs`, `state.rs` & `receipt.rs`:**
   - Update `serve_tls` to track active connection tasks in a `tokio::task::JoinSet`. When `shutdown` resolves, stop accepting new connections, wait up to `2s` for in-flight connections to drain, abort remaining connection tasks, and join the `JoinSet` before returning.
   - Track all blocking receipt writes (both normal settlement and `ClientAborted` drop writes) via `ProxyState::wait_pending_receipts(timeout)`, and wrap `ram_weights` in `Mutex<Option<RamWeightsGuard>>` with `ProxyState::wipe_ram_weights(&self)` so shutdown deterministically wipes RAM weights after the backend exits even if an unrelated blocking receipt write exceeds the drain timeout.

### 4.2 CLI Flags on `ServeArgs` (`crates/ballast/src/commands.rs`)
- `--spawn-bin <PATH>`: Optional absolute path to backend executable (`sovereign-local` tier ONLY; fails closed on `confidential-cpu` / `confidential-gpu`).
- `--spawn-arg <ARG>` (repeatable, requires `--spawn-bin`): Passed directly to `argv` (no shell; never pass secrets on argv, as `/proc/<pid>/cmdline` is readable by local users). Deterministic placeholder substitution:
  - `{BALLAST_UPSTREAM_UDS}` → configured `--upstream-uds` path (error if not set)
  - `{BALLAST_UPSTREAM_LOOPBACK}` → configured `--upstream-loopback` `ip:port` (error if not set)
  - `{BALLAST_WEIGHTS_DIR}` → `pending.weights_dir()` (accurate for both `--weights-path` and sealed RAM weights `weights/` subdirectory)
- `--spawn-env <NAME>` (repeatable, requires `--spawn-bin`): Additional inherited environment variable names.
  - Supervisor calls `env_clear()`, sets fixed trusted `PATH` (`/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin`), minimal safe `HOME`/`TMPDIR`/`LANG` (if present), plus allowlisted `--spawn-env` names.
  - Hard-denied names/prefixes (rejected at config validation time): `PATH`, `LD_*`, `DYLD_*`, `PYTHON*`, `BALLAST_*`, `OAGS_*`, `GCONV_PATH`, `IFS`, `ENV`, `BASH_ENV`.
- `--spawn-ready-timeout-secs <u64>` (optional, default `120`, range `1..=600`, requires `--spawn-bin`).
- `--spawn-bin` validation & execution binding: open the executable by walking from `/` component-by-component via `rustix::fs::openat` with `OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::DIRECTORY | OFlags::CLOEXEC`, verifying `fstat` on every directory fd (owned by `root` or `euid`, `(mode & 0o022) == 0` unless sticky `0o1000` on non-immediate ancestors; immediate parent strictly `(mode & 0o022) == 0`), and opening the final leaf via `openat(&parent_fd, leaf, OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC, Mode::empty())` verifying regular file, owner `0` or `euid`, `(mode & 0o022) == 0`, `(mode & 0o111) != 0`. On Linux (`#[cfg(target_os = "linux")]`), clear `FD_CLOEXEC` and spawn via `/proc/self/fd/<fd>` (binding execution to the verified fd). On non-Linux Unix, verify the full `openat` chain immediately before spawn.

### 4.3 Lifecycle & Fail-Closed Guarantees (`crates/ballast/src/supervisor.rs`)
1. **Signal registration first:** Construct Unix `signal(SignalKind::interrupt())` and `signal(SignalKind::terminate())` streams BEFORE weight loading or spawning (never lazy `ctrl_c()`) so shutdown signals during startup, readiness wait, or serving are always caught cleanly.
2. **Exclusive UDS lock & stale-socket check (when `--upstream-uds` is set):**
   - Acquire exclusive non-blocking `flock` on `<socket-dir>/.ballast-upstream.lock` (`O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC`, `0o600`, never inherited by child). Fail closed if another Ballast instance holds it.
   - If the UDS path exists: capture `(dev, ino)` via `symlink_metadata`, verify non-symlink + `is_socket()` + euid owner; attempt non-blocking `UnixStream::connect` — unlink ONLY if connect fails with `ConnectionRefused` AND a fresh `symlink_metadata` confirms identical `(dev, ino)`, non-symlink, `is_socket()`, and euid owner; otherwise fail closed.
   - Set `umask(0o077)` via `rustix::process::umask` so any socket created by the backend starts with zero group/world access (`0o700` on Linux, `0o700`/`0o600` on macOS).
3. **Spawn & interruptible, retryable readiness loop:**
   - Build `PendingProxyState` via `ProxyState::new_pending_upstream(proxy_cfg)?`.
   - Substitute `{BALLAST_WEIGHTS_DIR}` from `pending.weights_dir()`.
   - Spawn child with `CommandExt::process_group(0)`, `stdin(Stdio::null())`, `stdout(Stdio::null())`, `stderr(Stdio::null())`, `kill_on_drop(true)`. Capture `pgid = child.id()` immediately into a process-group guard.
   - Compute single absolute `ready_deadline = Instant::now() + ready_timeout`.
   - Track `state: Option<Arc<ProxyState>>` (finalized once as soon as `validate_endpoint` succeeds).
   - Loop in `tokio::select!` (biased on shutdown signal and leader exit):
     - Shutdown signal (`SIGINT` / `SIGTERM`) → terminate child process group (`pgid`) before reaping leader, clean up UDS, wipe RAM weights, return cleanly.
     - Leader exit observed WITHOUT reaping (`waitid(WaitId::Pid(pid), EXITED | NOWAIT)` so `pgid` remains kernel-reserved) → unconditionally `SIGKILL` `pgid`, THEN call `child.wait().await` to reap leader, clean up UDS, wipe RAM weights, fail closed (`SupervisorError::ExitedBeforeReady`).
     - `tokio::time::sleep_until(ready_deadline)` → terminate `pgid`, reap leader, clean up UDS, wipe RAM weights, return `SupervisorError::ReadyTimeout`.
     - Readiness probe branch (runs as a cancellable future inside `select!`, so signals and child exit interrupt it immediately):
       - If `state` is `None`:
         - If `--upstream-uds` exists as a non-symlink Unix socket owned by euid with `(mode & 0o077) == 0` and mode `!= 0o600` (e.g., Linux `bind()` creating `0o700` under `umask(0o077)`), explicitly tighten it to `0o600` (`set_permissions`) before validating.
         - Run `validate_endpoint`: retry after `200ms` ONLY on `EndpointError::SocketNotFound`; fail closed immediately on `SocketIsSymlink`, `NotAUnixSocket`, `InsecureSocketPermissions`, `InsecureParentDirectory`, or any other error.
         - Once `validate_endpoint` succeeds, record the UDS `(dev, ino)` and finalize `let mut ready = pending.verify_and_finalize()?; ready.spawn_configured_exporters()?; state = Some(Arc::new(ready));`.
       - Once `state` is `Some(ref s)`:
         - Call `verify_upstream_model(s).await` (interruptible by the outer `select!`).
         - On `Ok(())` → backend is ready, break!
         - On transient startup errors (`ProxyError::UpstreamConnect`, `ProxyError::UpstreamStatus(502 | 503 | 504)`, `ProxyError::UpstreamTimeout`) → sleep `200ms` (interruptible) and retry until `ready_deadline`.
         - On permanent errors (e.g. model mismatch / invalid response) → terminate `pgid`, fail closed immediately.
4. **Serving & unconditional process-group teardown:**
   - Retain a supervisor-owned `Arc<ProxyState>` alongside `serve_tls`.
   - Bind public TLS listener and run `tokio::select!` over:
     - `serve_tls(listener, Arc::clone(&state), shutdown_rx)`
     - `shutdown_signal` (`SIGINT` / `SIGTERM`) → trigger `shutdown_tx`
     - Leader exit observed WITHOUT reaping (`waitid(WaitId::Pid(pid), EXITED | NOWAIT)`) → unexpected child exit triggers `shutdown_tx` (fail closed) and marks `exited_unexpectedly = true`, keeping `pgid` reserved until teardown finishes.
   - Exact teardown order on EVERY exit path (zero PGID-reuse window):
     1. Trigger `shutdown_tx` and await `serve_tls` completion (draining/aborting in-flight connections) + `state.wait_pending_receipts(Duration::from_secs(2)).await`.
     2. Unconditionally terminate the still-reserved `pgid`: send `SIGTERM` to `pgid`, wait up to `5s` for leader/group exit (without reaping), send `SIGKILL` to `pgid`, and ONLY THEN call `child.wait().await` to reap the leader.
     3. Unlink the UDS socket ONLY if its `(dev, ino)` still matches the socket observed during readiness (non-symlink, `is_socket()`, euid owner).
     4. Call `state.wipe_ram_weights()` (deterministically wiping `RamWeightsGuard` regardless of any lingering `Arc<ProxyState>`), drop `state`, and release `.ballast-upstream.lock`.

---

## 5. Workstream C — Public OSS Launch Docs, Examples & Release Engineering

### 5.1 Documentation & Community Files
- `README.md`: Updated to `v0.4.0`, complete feature matrix, quickstart (`sovereign-local`, `confidential-cpu`, `confidential-gpu`), CLI reference (`serve`, `request`, `chat`, `attest`, `seal-weights`, `verify-weights`, `verify-receipt`, `keygen`), `ballast-gpu-collector`, links to `docs/` and `examples/`.
- `SECURITY.md`: Vulnerability reporting (`security@mindpool.io`), supported versions, threat model & explicit non-goals, Cosign verification steps pinning `--certificate-identity` (exact release workflow URI & tag ref) and `--certificate-oidc-issuer https://token.actions.githubusercontent.com`, and SLSA provenance verification.
- `CONTRIBUTING.md`: DCO (`git commit -s`), branch model (`dev` → `main`), MSRV `1.88`, verification commands, workspace lint policy.
- `CHANGELOG.md`: Keep-a-Changelog entries for `v0.1.0`, `v0.2.0`, `v0.3.0`, and `v0.4.0` (derived strictly from shipped code and tests).
- `docs/architecture.md`: Clean-room architecture & trust boundaries, 3-tier assurance table, HPKE single-shot & streaming protocol summary, OIPS/OAGS separation, dual CPU+GPU `report_data` v3 chaining, honest residual-risk notes (e.g., loopback TCP in `sovereign-local`, non-ramfs weights, host interpreter trust for GPU helper).
- `docs/backends/{vllm,sglang,mlx,llamacpp}.md`: Concrete backend flags, UDS/loopback wiring, `--spawn-bin` recipes (`sovereign-local`), and KV-offload/disk-cache disable flags for confidential tiers.

### 5.2 Examples
- `examples/sovereign-local/README.md` + `ballast-vllm.service` (systemd unit example).
- `examples/confidential-gpu/README.md` + `tee-policy.example.json` + `ballast-gpu-collector.service` (explicitly documenting same `User=` as `ballast`, GPU device group access, and `Before=ballast.service` / `Requires=ballast-gpu-collector.service` ordering) + stdin/stdout JSON helper contract.

### 5.3 Release Engineering & Container
- `Cargo.toml`: Bump `workspace.package.version` to `"0.4.0"`, update `rust-version = "1.88"`, add `"process"` to `tokio` features, add `crates/ballast-gpu-collector` to workspace members.
- `Dockerfile`: Multi-stage `rust:1.88-bookworm` builder (pinned by image digest, `cargo build --release --locked --bin ballast`) → `gcr.io/distroless/cc-debian12:nonroot` (pinned by image digest) shipping `/usr/local/bin/ballast` only (documenting that `ballast-gpu-collector` runs on the host/enclave alongside NVIDIA userspace).
- `.github/workflows/release.yml`:
  - Triggered on `v*.*.*` tags. All third-party GitHub Actions pinned by full 40-char commit SHA.
  - **Pre-publish gate job (`permissions: contents: read`):** verifies tag commit is on `main`, tag matches `Cargo.toml` version (`v<version>`), `CHANGELOG.md` contains the version heading, and runs `cargo fmt --all --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `cargo test --locked --workspace`.
  - **Build & SBOM jobs (`needs: gate`, `permissions: contents: read`):** pinned toolchain (`1.88.0`), `RUSTFLAGS="--remap-path-prefix=$HOME/.cargo=/cargo --remap-path-prefix=$PWD=/src"`, producing distinct archives + workspace CycloneDX SBOM (`cargo-cyclonedx` pinned version, generated in a read-only build job so the privileged publish job executes no third-party build code):
    - `ballast-<tag>-x86_64-unknown-linux-gnu.tar.gz` (`ballast` + `ballast-gpu-collector`)
    - `ballast-<tag>-x86_64-unknown-linux-gnu-fips.tar.gz` (`ballast` + `ballast-gpu-collector` built with `--features fips`, gated by running `cargo test --locked -p ballast-crypto --features fips tls::tests::fips_mode_active_when_enabled -- --exact` and asserting `1 passed`)
    - `ballast-<tag>-aarch64-unknown-linux-gnu.tar.gz` (`ballast` + `ballast-gpu-collector`)
    - `ballast-<tag>-aarch64-apple-darwin.tar.gz` (`ballast` only)
  - **Publish job (`needs: [build, sbom]`, `permissions: contents: write, id-token: write, attestations: write`):** writes `SHA256SUMS` covering all archives + SBOM, signs `SHA256SUMS` with Cosign keyless OIDC (`SHA256SUMS.sigstore.json`), generates GitHub SLSA build provenance (`actions/attest-build-provenance`) bound to the archives, and publishes the GitHub Release.
- `.github/workflows/ci.yml`: Add MSRV (`1.88.0`) check job alongside `stable` on Linux and macOS.

---

## 6. Verification Plan & Acceptance Criteria

### 6.1 Implementation Sequence
1. **Shared Contracts (Wave 0):** `ballast-core::endpoint::{EndpointError::SocketNotFound, validate_endpoint_pre_spawn}`, `ballast-crypto::sha256_reader`, `ballast-proxy::{PendingProxyState, server::serve_tls JoinSet drain}`, workspace `Cargo.toml` (`version = "0.4.0"`, `rust-version = "1.88"`, `tokio` `"process"`, `ballast-gpu-collector` member).
2. **GPU Collector (`crates/ballast-gpu-collector`):** Library, binary, and `#[cfg(test)]` test suite covering:
   - `0o700` dir / `0o600` socket enforcement, symlink rejection, exclusive `flock` contention, stale vs live socket handling.
   - Asymmetric request framing (no EOF wait, trailing-byte rejection, size limit, timeout).
   - `CommandBridgeTransport` SHA-256 pin verification, wrong-hash rejection, insecure-permission rejection, process-group timeout kill & permit retention, secret-marker non-leakage in error/log paths.
   - `NvidiaCcSocketCollector` end-to-end UDS round-trip (`#[cfg(target_os = "linux")]`).
3. **Backend Supervisor (`crates/ballast/src/supervisor.rs` + `commands.rs`):**
   - Rejects `--spawn-bin` on `confidential-cpu` and `confidential-gpu`.
   - Placeholder substitution (`{BALLAST_UPSTREAM_UDS}`, `{BALLAST_UPSTREAM_LOOPBACK}`, `{BALLAST_WEIGHTS_DIR}` from `PendingProxyState::weights_dir()`).
   - Environment isolation (fixed `PATH`, denied `LD_*`/`DYLD_*`/`PYTHON*`/`BALLAST_*`/`OAGS_*`).
   - Mock HTTP backend over UDS and loopback: happy path, early exit fail-closed, ready-timeout process-group kill, `SIGINT` during readiness wait, `SIGTERM` graceful shutdown, unexpected mid-serve crash fail-closed, orphan worker process-group reaping, stale vs live socket handling, open client stream abort on shutdown.
4. **OSS Docs, Examples, Dockerfile & Workflows:** Full doc set, examples, `Dockerfile`, `.github/workflows/release.yml`, `.github/workflows/ci.yml`, plus grep check confirming zero local filesystem paths or internal references.

### 6.2 Final Verification Gates
```sh
cargo fmt --all --check
cargo clippy --offline --locked --workspace --all-targets -- -D warnings
cargo clippy --offline --locked --workspace --features fips --all-targets -- -D warnings
cargo test --offline --locked --workspace
cargo test --offline --locked -p ballast-crypto --features fips tls::tests::fips_mode_active_when_enabled -- --exact
```
*(Platform scope note: Linux-only paths — `SO_PEERCRED`, `/proc/self/fd/<fd>` execution, and `NvidiaCcSocketCollector::new` — are compiled and verified on Linux CI; macOS local runs exercise cross-platform UDS protocol, process-group supervision, and FIPS tests.)*
