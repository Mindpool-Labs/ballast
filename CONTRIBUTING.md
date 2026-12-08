# Contributing to Ballast

Thank you for contributing to Ballast. Ballast is licensed under the [Apache License, Version 2.0](LICENSE).

## Developer Certificate of Origin (DCO)

Every commit **must** include a DCO sign-off line (`Signed-off-by: Your Name <you@example.com>`). Pass `-s` to `git commit`:

```sh
git commit -s -m "feat(proxy): clarify error status mapping"
```

By adding `Signed-off-by`, you certify that you have the right to submit the contribution under the Apache-2.0 license as defined at <https://developercertificate.org/>.

## Branch Workflow

- Develop all changes on `dev` (or feature branches branched from `dev`).
- Do **not** commit directly to `main`. `main` is updated only for tagged releases (`vX.Y.Z`) and re-synced with `dev` afterward.
- Keep commits focused and well-scoped.

## Rust Toolchain & MSRV

- **MSRV:** Rust **1.88** (enforced in `Cargo.toml` and CI).
- **Offline & Locked Builds:** All builds and tests must pass with `--offline --locked` against the committed `Cargo.lock`. Do not add new external crates unless strictly necessary and approved in design review.
- **FIPS Build Prerequisites (Linux):** Building or testing `--features fips` requires `cmake`, `golang`, `perl`, and `libclang-dev` so `aws-lc-rs` can compile its FIPS module.

## Workspace Lint Policy

Every crate in the workspace inherits `[lints] workspace = true` from [Cargo.toml](Cargo.toml):

- `unsafe_code = "forbid"`
- `clippy::all = "deny"`
- `clippy::unwrap_used = "deny"`
- `clippy::expect_used = "deny"`
- `clippy::panic = "deny"`
- `clippy::arithmetic_side_effects = "deny"`
- `clippy::indexing_slicing = "deny"`
- `clippy::cast_possible_truncation = "deny"`
- `missing_debug_implementations = "warn"`, `clippy::pedantic = "warn"`

Handle all fallible paths explicitly with `Result` / `Option` combinators, checked/saturating arithmetic, and `.get(...)` indexing.

## Required Verification Gates

Run all verification gates before opening a pull request:

```sh
cargo fmt --all --check
cargo clippy --offline --locked --workspace --all-targets -- -D warnings
cargo clippy --offline --locked --workspace --features fips --all-targets -- -D warnings
cargo test --offline --locked --workspace
cargo test --offline --locked -p ballast-crypto --features fips tls::tests::fips_mode_active_when_enabled -- --exact
```

*(Note: `--features fips` runtime verification requires a supported FIPS build environment; CI runs it on Linux `x86_64`.)*

## Security & Clean-Room Hygiene

When modifying code, docs, or tests:
- **Zero content leakage:** Never log prompt bodies, response bodies, raw API keys, OAGS grants, or raw parser/helper errors containing untrusted user or upstream bytes.
- **Zeroize secrets:** Implement `Zeroize` / `ZeroizeOnDrop` and redacted `Debug` implementations on all secret-bearing types.
- **Honest assurance tiers:** Never downgrade or fabricate `AssuranceTier` values; confidential tiers must fail closed if hardware TEE, FIPS TLS 1.3, pinned digests, or disk-KV-offload invariants are violated.
- **Clean-room OSS posture:** Never commit internal strategy notes, private customer names, commercial pricing, or local developer filesystem paths.
