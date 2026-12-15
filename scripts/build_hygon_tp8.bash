#!/usr/bin/env bash
# Optional process-local Hygon primitives. Load only one MTP ABI.
set -euo pipefail
out=$(realpath -m "${1:?pass a separate output directory}")
cd "$(dirname "$0")/.."
mkdir -p "$out"
build() {
    local src=$1 dest=$2
    shift 2
    hipcc --offload-arch=gfx936 -std=c++17 -shared -fPIC -O3 "$src" -o "$out/$dest.so" "$@"
}
dist=csrc/engine/distributed/hygon
build "$dist/peer.hip" libq9collective
build "$dist/tp8.hip" tp8
build "$dist/tp8_short.hip" tp8_short
build csrc/layers/attention/hygon/fm9g.hip libfm9g -lrocblas
