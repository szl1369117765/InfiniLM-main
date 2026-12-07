#!/usr/bin/env bash
# Source with the same arguments passed to build_hygon.sh.
if (( $# < 2 || $# > 3 )); then
    printf 'Usage: source %s DTK_ROOT VENV [BUILD_DIR]\n' "${BASH_SOURCE[0]}" >&2
    return 2
fi
infini_source=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
infini_dtk=$(realpath "$1")
infini_venv=$(realpath "$2")
infini_build=$(realpath -e "${3:-$(dirname -- "$infini_source")/.hygon}") || return 1
infini_native="$infini_build/InfiniLM/linux/$(uname -m)/release"

test -r "$infini_build/sdk/lib/libinfiniops.so" || return 1
test -r "$infini_native/libinfinilm_runtime.so" || return 1
unset LD_PRELOAD PYTHONPATH PYTHONHOME
source "$infini_dtk/env.sh" || return 1
source "$infini_dtk/cuda/env.sh" || return 1
source "$infini_venv/bin/activate" || return 1

export INFINI_HYGON_SOURCE="$infini_source" INFINI_HYGON_NATIVE="$infini_native"
export INFINI_HYGON_TEST_BRIDGES="$infini_build/test-bridges"
export INFINI_ROOT="$infini_build/sdk" INFINI_RT_ROOT="$infini_build/sdk"
export DTK_ROOT="$infini_dtk" ROCM_PATH="$infini_dtk" PYTHONNOUSERSITE=1
infini_torch_lib=$(python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "lib")') || return 1
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$infini_native:$DTK_ROOT/cuda/cuda/lib64:$infini_torch_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$infini_native:$infini_source/python"
unset infini_source infini_dtk infini_venv infini_build infini_native infini_torch_lib
