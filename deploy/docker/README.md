# Ballast OCI images

Build from the repository root. Both profiles use Rust 1.88 and pinned
Debian 12 bases. The final image contains the Ballast binary on distroless
CC, runs as UID/GID 65532 and has no shell.

```sh
for profile in standard fips; do
  docker build -f "deploy/docker/Dockerfile.$profile" -t "ballast:$profile" .
  docker run --rm --read-only --network none "ballast:$profile" info
done
```

The standard build uses default features. The FIPS-capable build uses
`aws-lc-fips-sys` and tests TLS initialization with FIPS required in the builder.
Use `serve --require-fips` to enforce the runtime check. No CMVP validation is
claimed. Mount credentials and weights separately. Keep sockets and other
writable paths on dedicated volumes.

[OCI release](../../.github/workflows/oci-release.yml) publishes
`ghcr.io/mindpool-labs/ballast:vX.Y.Z-standard` and `-fips` on version tags.
Manual branch runs use `sha-<commit>-<profile>`. Each job uploads CycloneDX
JSON and signs the image and SBOM attestation by registry digest with GitHub
OIDC. For a tag release, set `VERSION` to the tag and `DIGEST` to the
corresponding profile digest from the job summary.

```sh
ref="ghcr.io/mindpool-labs/ballast@${DIGEST:?}"
identity="https://github.com/Mindpool-Labs/ballast/.github/workflows/oci-release.yml@refs/tags/${VERSION:?}"
issuer=https://token.actions.githubusercontent.com
cosign verify --certificate-identity "$identity" --certificate-oidc-issuer "$issuer" "$ref"
cosign verify-attestation --type cyclonedx --certificate-identity "$identity" --certificate-oidc-issuer "$issuer" "$ref"
```
