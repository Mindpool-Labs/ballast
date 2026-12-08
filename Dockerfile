# SPDX-License-Identifier: Apache-2.0
# Minimal non-root container image shipping only `ballast`.
# Note: `ballast-gpu-collector` must run directly on the host/enclave alongside NVIDIA userspace
# and is intentionally not included in this distroless container.
#
# Base images are pinned to immutable multi-arch manifest list digests.

FROM rust:1.88-bookworm@sha256:af306cfa71d987911a781c37b59d7d67d934f49684058f96cf72079c3626bfe0 AS builder

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

# Strip builder filesystem paths from compiled binary metadata and backtraces.
ENV CARGO_HOME=/usr/local/cargo
ENV RUSTFLAGS="--remap-path-prefix=/usr/local/cargo=/cargo --remap-path-prefix=/src=/src"

# To build a FIPS 140-3 image, install `cmake golang perl libclang-dev` above and pass `--features fips`.
RUN cargo build --release --locked --bin ballast

FROM gcr.io/distroless/cc-debian12:nonroot@sha256:9dac0a79194e45a7da0158a9c6da57b217585af0786db3845d1f0ec1a0dd182f

COPY --from=builder /src/target/release/ballast /usr/local/bin/ballast

USER nonroot:nonroot
ENTRYPOINT ["/usr/local/bin/ballast"]
