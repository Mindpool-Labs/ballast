# SPDX-License-Identifier: Apache-2.0
# Minimal non-root container image shipping only `ballast`.
# Note: `ballast-gpu-collector` must run directly on the host/enclave alongside NVIDIA userspace
# and is intentionally not included in this distroless container.
#
# Release hardening: before tagging a release, pin both base images below to immutable
# `@sha256:...` digests (e.g. via `docker buildx imagetools inspect rust:1.88-bookworm`
# and `docker buildx imagetools inspect gcr.io/distroless/cc-debian12:nonroot`).

FROM rust:1.88-bookworm AS builder

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

# Strip builder filesystem paths from compiled binary metadata and backtraces.
ENV CARGO_HOME=/usr/local/cargo
ENV RUSTFLAGS="--remap-path-prefix=/usr/local/cargo=/cargo --remap-path-prefix=/src=/src"

# To build a FIPS 140-3 image, install `cmake golang perl libclang-dev` above and pass `--features fips`.
RUN cargo build --release --locked --bin ballast

FROM gcr.io/distroless/cc-debian12:nonroot

COPY --from=builder /src/target/release/ballast /usr/local/bin/ballast

USER nonroot:nonroot
ENTRYPOINT ["/usr/local/bin/ballast"]
