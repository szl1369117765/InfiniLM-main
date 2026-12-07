#!/usr/bin/env bash
set -eu
toolchain=${HYGON_FLASHMLA_DTK:?Set HYGON_FLASHMLA_DTK to the DTK containing AICC}
export HIP_CLANG_PATH="$toolchain/aillvm/bin"
export PATH="$HIP_CLANG_PATH:$PATH"
exec "$toolchain/bin/aicc" --ld-path="$HIP_CLANG_PATH/ld.lld" "$@"
