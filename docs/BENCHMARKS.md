# Plaintext and HPKE CPU costs

Run from the repository root with the locked dependencies and default features.

```sh
./bench/hpke-overhead-bench.sh
# Equivalent Cargo command
cargo run --locked --release -p ballast-crypto --example hpke_bench
```

Measured on Apple M5 Pro (18 cores, 48 GB), macOS 27.2.1
(Darwin 27.2.0 arm64), rustc 1.98.0, release profile, single thread.
The benchmark used the crypto code at `b4fba23` with the example in this change.
Each row reports one run after 20 warmups. Mean time is elapsed wall time
divided by iterations. Throughput counts complete operations per second.

| Operation | µs/op | ops/s |
|---|---:|---:|
| Copy 1 KiB | 0.280 | 3566938.1 |
| X25519 1 KiB | 35.699 | 28012.1 |
| X-Wing 1 KiB request | 49.121 | 20357.9 |
| X-Wing 1 KiB response | 49.656 | 20138.5 |
| X-Wing 1 KiB stream | 72.541 | 13785.3 |
| Copy 8 KiB | 2.070 | 483034.5 |
| X25519 8 KiB | 41.171 | 24288.8 |
| X-Wing 8 KiB request | 55.912 | 17885.3 |
| X-Wing 8 KiB response | 57.998 | 17242.0 |
| X-Wing 8 KiB stream | 77.281 | 12939.8 |
| Copy 32 KiB | 8.052 | 124192.8 |
| X25519 32 KiB | 50.093 | 19962.8 |
| X-Wing 32 KiB request | 64.129 | 15593.5 |
| X-Wing 32 KiB response | 79.099 | 12642.4 |
| X-Wing 32 KiB stream | 86.991 | 11495.4 |
| Copy 64 tokens | 1.415 | 706928.2 |
| X25519 64 tokens | 58.136 | 17201.2 |
| Copy 256 tokens | 5.484 | 182339.0 |
| X25519 256 tokens | 125.512 | 7967.4 |
| Ed25519 receipt | 22.713 | 44027.2 |

## What one operation includes

- Copy allocates, copies, checks and zeroizes plaintext. It runs 100,000 times
  for buffers and 10,000 times for streams. Each crypto case runs 1,000 times.
- X25519 uses fresh RFC 9180 Base setup, seal and open. Each stream uses one
  setup, one synthetic chat SSE frame per token and a final `[DONE]` frame.
  Each chunk is sealed and opened. Copy uses the same frames.
- X-Wing (`0x647a`) request includes setup, seal, open and exporter key derivation.
  Response includes that request plus an equal-size encrypted reply.
  Stream includes the request plus a 64-token exporter stream and final frame.
  Each row uses fresh contexts. Do not add the rows together.
- Ed25519 signs a synthetic receipt, constructs the signed receipt and verifies it.
  Key generation is outside the timer. The example checks all recovered bytes.

At 1 KiB the X25519 and X-Wing requests took 35.419 and 48.841 µs more
than a plaintext copy. At 256 tokens X25519 added 120.028 µs per stream.
These local measurements exclude TLS, network I/O, JSON framing, attestation
and inference. Run again on the target CPU to estimate deployment costs.
