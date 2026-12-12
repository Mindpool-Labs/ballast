#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
cd "$(dirname "$0")/.."
uname -srm
rustc -V
exec cargo run --locked --release -p ballast-crypto --example hpke_bench
