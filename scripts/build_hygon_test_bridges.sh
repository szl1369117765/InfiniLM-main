#!/usr/bin/env bash
set -euo pipefail
build=${1:?Usage: build_hygon_test_bridges.sh BUILD_DIR}
lm=$(cd -- "$(dirname -- "$0")/.." && pwd)
build=$(realpath -e "$build")
sdk="$build/sdk"
native="$build/InfiniLM/linux/$(uname -m)/release"
bridges="$build/test-bridges"
mkdir -p "$bridges"
py=$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')
pybind=$(python -c 'import pybind11; print(pybind11.get_include())')
suffix=$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
abi=$(python -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')

build_bridge() {
    "${CXX:-c++}" -shared -fPIC -O2 -std=c++20 "-D_GLIBCXX_USE_CXX11_ABI=$abi" \
        -I"$lm/csrc" -I"$sdk/include" -I"$py" -I"$pybind" \
        "$lm/test/runtime/hygon/$1.cpp" -L"$native" -L"$sdk/lib" \
        -linfinilm_runtime -linfiniops -linfinirt -linfiniccl \
        -Wl,-rpath,"$native" -Wl,-rpath,"$sdk/lib" -o "$bridges/$2$suffix"
}
build_bridge operator_bridge _benchmark_native
build_bridge mamba_graph_bridge _indicator5_native_graph
build_bridge qwen235b_bridge _qwen235b_native
