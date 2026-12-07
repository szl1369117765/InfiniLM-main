#!/usr/bin/env bash
set -eo pipefail

if (( $# < 2 || $# > 3 )); then
    printf 'Usage: %s DTK_ROOT VENV [BUILD_DIR]\n' "$0" >&2
    exit 2
fi

lm=$(cd -- "$(dirname -- "$0")/.." && pwd)
src=$(dirname -- "$lm")
core=${INFINICORE_SOURCE:-$src/InfiniCore-main}
if [[ ! -f "$core/submodules/InfiniRT/CMakeLists.txt" ]]; then
    core="$lm/third_party/InfiniCore"
fi
dtk=$(realpath "$1")
venv=$(realpath "$2")
build=$(realpath -m "${3:-$src/.hygon}")
sdk="$build/sdk"
jobs=${BUILD_JOBS:-12}

unset LD_PRELOAD PYTHONPATH PYTHONHOME
source "$dtk/env.sh"
source "$dtk/cuda/env.sh"
source "$venv/bin/activate"
export DTK_ROOT="$dtk" ROCM_PATH="$dtk" PYTHONNOUSERSITE=1
export INFINI_ROOT="$sdk" INFINI_RT_ROOT="$sdk" CMAKE_PREFIX_PATH="$sdk"
export CUDA_HOME="$dtk/cuda/cuda" CUDA_PATH="$dtk/cuda/cuda"
torch_lib=$(python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "lib")')
export LD_LIBRARY_PATH="$sdk/lib:$CUDA_HOME/lib64:$torch_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$CUDA_HOME/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
export XMAKE_ROOT=y XMAKE_STATS=n
abi=$(python -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
arch=${HYGON_ARCH:-gfx936}
cmake_args=(-G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_PREFIX=$sdk"
    -DCMAKE_INSTALL_LIBDIR=lib -DAUTO_DETECT_DEVICES=OFF -DWITH_HYGON=ON
    "-DDTK_ROOT=$dtk" "-DHYGON_ARCH=$arch" "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=$abi")

build_component() {
    local name=$1
    shift
    cmake -S "$core/submodules/$name" -B "$build/$name" "${cmake_args[@]}" "$@"
    cmake --build "$build/$name" --parallel "$jobs"
    cmake --install "$build/$name"
}

build_component InfiniRT -DWITH_CPU=ON
build_component InfiniCCL "-DCMAKE_CXX_COMPILER=$dtk/bin/hipcc" -DAUTO_DETECT_BACKENDS=OFF \
    -DWITH_NCCL=ON -DWITH_OMPI=OFF -DBUILD_EXAMPLES=OFF -DINFINICCL_ENABLE_HYGON_PROFILING=ON \
    -DINFINICCL_BUILD_DEEPSEEK_TP8_TUNER=ON

flashmla_args=()
if [[ -n ${FLASHMLA_AICC:-} ]]; then
    flashmla_args+=("-D_flashmla_aicc=$FLASHMLA_AICC")
elif [[ -n ${HYGON_FLASHMLA_DTK:-} ]]; then
    flashmla_args+=("-D_flashmla_aicc=$lm/scripts/hygon_aicc.sh")
fi
build_component InfiniOps "${flashmla_args[@]}" -DWITH_CPU=ON -DWITH_TORCH=ON -DWITH_LINKED=ON \
    -DAUTO_DETECT_BACKENDS=OFF -DINFINI_OPS_ENABLE_HYGON_PROFILING=ON \
    "-DINFINI_OPS_ENABLE_HYGON_CACHE_WRITE_AUDIT=${HYGON_CACHE_WRITE_AUDIT:-OFF}" \
    "-DINFINI_OPS_TORCH_COMPILE_JOBS=$jobs" "-DPython_EXECUTABLE=$venv/bin/python" \
    "-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=$lm/third_party/json"

cd "$lm"
xmake f -y -c -m release --cxx11-abi="$abi" --builddir="$build/InfiniLM" \
    --pybind11-include="$(python -c 'import pybind11; print(pybind11.get_include())')" \
    --python-include="$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')"
xmake build -j "$jobs" _infinilm
lm_lib="$build/InfiniLM/linux/$(uname -m)/release"
export PYTHONPATH="$lm_lib:$lm/python"
export LD_LIBRARY_PATH="$lm_lib:$LD_LIBRARY_PATH"
python -c 'import _infinilm, infinilm; print(_infinilm.__file__); print(infinilm.__file__)'
"$lm/scripts/build_hygon_test_bridges.sh" "$build"
printf 'source %q %q %q %q\n' "$lm/scripts/activate_hygon.sh" "$dtk" "$venv" "$build" > "$build/activate.sh"
