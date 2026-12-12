# Deploy Ballast

Use a cluster with NetworkPolicy enforcement. Verify the [image signature](../../docker/README.md)
and set `image.digest` to the matching profile digest. The chart requires a
site-specific backend, credential source and weights. Rendering with only
a digest lets you inspect policy. The pod cannot serve until you supply them.

```sh
helm template inference deploy/helm/ballast --set-string image.digest="$DIGEST" -f site.yaml
helm upgrade --install inference deploy/helm/ballast --set-string image.digest="$DIGEST" -f site.yaml
```

## Site values

- Use `extraVolumes` for source Secrets and model storage. Use `initContainers`
  to copy `tls.crt`, `tls.key` and `issuers.json` (schema
  `ballast.oags-issuer-keyring.v1`) into the memory volume `credentials`.
  Ballast sees it at `/etc/ballast`. Write regular files as UID 65532 with mode
  `0600`. Projected Secret symlinks fail the file checks. Restart pods after
  changing init-copied credentials or use a same-UID rotation sidecar.
- Mount `sockets` at `/run/ballast` and `weights` at `/weights` in the setup
  container. Create `uds` and `model` respectively with mode `0700`.
  For local mode populate `/weights/model` with the files the backend loads.
  Size memory limits for these files and the model workload.
- Supply a digest-pinned backend through `sidecars` with those same two
  mounts. Bind only `/run/ballast/uds/backend.sock` with mode `0600` as UID
  65532. Serve `modelId` on `/v1/models`. Ballast checks it before listening.
  Set the restricted container security context on every added container.
- Both network lists default to deny. Set `networkPolicy.allowedClientCidrs`
  for TCP 8443 and `networkPolicy.upstreamCidrs` for outbound TLS services
  on `upstreamPort` (443). The inference backend stays on the socket. DNS
  needs a separate scoped rule if used. Check other additive policies.
  Configure `resources` and the disruption budget for the replica count.

## Confidential CPU

Merge this example into site values. Replace the sample pin and claims.
Provision a separate Linux ramfs per pod through the storage driver. A
Memory emptyDir uses tmpfs and fails the ramfs check. Make the real Linux
configfs TSM report directory writable by the workload through a platform
volume at the fixed path shown. Use only nodes that support this isolation.
Leave the model directory empty for unsealing. Disable disk KV offload.

```yaml
profile: fips
tier: confidential-cpu
ramfsWeights:
  emptyDir: null
  ephemeral:
    volumeClaimTemplate:
      spec:
        storageClassName: ramfs
        accessModes: [ReadWriteOnce]
        resources:
          requests:
            storage: 32Gi
confidential:
  archive: /sealed/model.blstw
  expectedWeightSha256: "REPLACE_WITH_MEASURED_SHA256"
  dekFile: /etc/ballast/weights.dek
extraVolumes:
  - name: sealed
    persistentVolumeClaim:
      claimName: sealed-model
  - name: tsm
    persistentVolumeClaim:
      claimName: tsm-report
extraVolumeMounts:
  - {name: sealed, mountPath: /sealed, readOnly: true}
  - {name: tsm, mountPath: /sys/kernel/config/tsm/report}
```

Stage the 32-byte DEK as a private file in `credentials`. Alternatively omit
`dekFile` and set `confidential.kms.url`, `caCert` and `pinSpki` with a
mounted CA and SHA-256 pin. Permit the key service in the egress policy.

## Confidential GPU

Apply this overlay after the CPU values for an AMD host. Mount the same-UID
collector socket directory and the [vendor collateral and policy](../../nvidia-cc/README.md)
at the paths below using additional volumes and mounts. The collector runs
separately. For Intel use `--intel-root-pem`, `--intel-tcb-info-json`,
`--intel-qe-identity-json` and `--intel-tcb-signing-chain-pem` in place of AMD flags.

```yaml
tier: confidential-gpu
confidential:
  gpu:
    socketDir: /run/collector
    rootPem: /pki/nvidia.pem
    policyFile: /pki/policy.json
    crlPem: /pki/vendor.crl.pem
extraArgs: [--amd-ark-pem, /pki/ark.pem, --cpu-cert-chain-pem, /pki/vcek-ask.pem]
```
