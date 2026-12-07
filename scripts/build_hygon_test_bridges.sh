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
torch_include=$(python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "include")')
suffix=$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
abi=$(python -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')

build_bridge() {
    local source=$1 module=$2
    shift 2
    "${CXX:-c++}" -shared -fPIC -O2 -std=c++20 "-D_GLIBCXX_USE_CXX11_ABI=$abi" \
        -I"$lm/csrc" -I"$sdk/include" -I"$py" -I"$pybind" \
        -I"$lm/third_party/json/include" -I"$torch_include" \
        "$lm/test/runtime/hygon/$source.cpp" -L"$native" -L"$sdk/lib" \
        -linfinilm_runtime -linfiniops -linfinirt -linfiniccl "$@" \
        -Wl,-rpath,"$native" -Wl,-rpath,"$sdk/lib" -o "$bridges/$module$suffix"
}
build_bridge operator_bridge _benchmark_native
build_bridge mamba_graph_bridge _indicator5_native_graph
build_bridge qwen235b_bridge _qwen235b_native
build_bridge acceptance_bridge _acceptance8910 "-l:_infinilm$suffix"
