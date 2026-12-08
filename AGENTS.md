# Ballast — Agent & Contributor Guide

## Hard Trust Boundaries
- Ballast **never** rewrites GPU transformer kernels; it wraps upstream `vLLM`, `SGLang`, `MLX`, and `llama.cpp` over `0o600` Unix domain sockets or loopback-only channels (zero Python exposed to the network).
- Ballast **never** logs prompt bodies, response bodies, raw API keys, or upstream error bodies containing user data. All sensitive buffers must implement `zeroize` on drop.
- **Honest assurance reporting:** Never fabricate or downgrade `AssuranceTier`. `confidential-cpu` and `confidential-gpu` must fail closed on startup if hardware TEE prerequisites, FIPS TLS 1.3, pinned digests, or no-disk-KV-offload invariants are violated.
- **Weight integrity:** Never trust an unverified environment variable as proof of model weight integrity; compute streaming SHA-256 digests over actual loaded weight files or attested RAM-only unsealed artifacts.
- **Clean separation of standards:** `OIPS` signals are strictly content-free and advisory; `OAGS` grants and receipts govern execution authority and audit evidence.
- **Zero internal/commercial leakage:** Never commit internal strategy notes, private customer names, commercial pricing, or local filesystem paths.
- **Code safety:** `unsafe_code = "forbid"`, `unwrap_used = "deny"`, `expect_used = "deny"`, `panic = "deny"` workspace-wide.
- **Git hygiene:** Develop on `dev`, merge to `main` only for releases, and sign every commit with DCO (`git commit -s`).

## Verification Gates
```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
