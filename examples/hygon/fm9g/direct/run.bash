#!/usr/bin/env bash
set -eo pipefail
self=$(cd "$(dirname "$0")" && pwd)
dest=$(realpath -m "${1:?new output directory}")
kind=${2:-e2e}
[[ $kind == e2e || $kind == short || $kind == general ]] || exit 2
runtime=${FM_BUILD:?set FM_BUILD to the unified build directory}
runtime=$(realpath "$runtime")
export IND09_DEVICES=0,1,2,3,4,5,6,7
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES_IDX
export HIP_VISIBLE_DEVICES=${IND09_DEVICES:-0}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
source "${INFINI_ACTIVATE:-${self}/../../../../../.hygon/activate.sh}"
export NCCL_TOPO_FILE=/usr/local/built-in-508-topo-input-tj-default.xml
test -s "$NCCL_TOPO_FILE"
export VLLM_LOGGING_LEVEL=WARNING VLLM_WORKER_MULTIPROC_METHOD=spawn
export MODELS09=${MODELS09:-$HOME/models}


export FM_SRC="${FM_SRC:-$MODELS09/FM9G_70B_SFT_MHA}"
export FM_CACHE="$dest/metadata"
export WXY_RUN=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
unset FM_LIMIT FM_LENGTHS FM_LONG FM_ROUNDS FM_SHORT_256
ulimit -c 0
mkdir "$dest"
python -B "$self/metadata.py"
export INFINILM_REQUIRE_DEVICE_GRAPH=1 INFINIRT_POOL_NONBLOCKING=1 INFINILM_MAX_NUM_BATCHED_TOKENS=4096
for dtype in bfloat16 float16;do
    for group in short general;do
        [[ $kind == all || $kind == e2e || $kind == "$group" ]] || continue
        export FM_SET=$group
        dir="$dest/$group"
        mkdir -p "$dir"
        unset FM_SHORT_256 FM_GEMM FM_LONG
        build=$runtime
        if [[ "$group" == general && "$dtype" == bfloat16 ]];then
            export FM_LONG=2
        fi
        python -Bu "$self/vraw.py" "$dir" vllm "$dtype" > "$dir/vllm-$dtype.log" 2>&1
        (
            if [[ $dtype == bfloat16 ]];then
                export FM_GEMM=1
                if [[ $group == short ]];then export FM_SHORT_256=1;fi
            fi
            export LD_PRELOAD="$build/libq9collective.so:$build/libfm9g.so${LD_PRELOAD:+:$LD_PRELOAD}"
            export INFINILM_TP8_FIXED_BATCHES=1
            export IND09_USE_PEER=1 INFINI_Q9_MAX_SEQUENCE=8192 INFINI_Q9_FRESH_PREFILL=1
            export PYTHONPATH="$build:$PYTHONPATH" LD_LIBRARY_PATH="$build:$LD_LIBRARY_PATH" IND09_LIB="$build/libinfiniops.so"
            python -Bu "$self/infini.py" "$dir" infini "$dtype"
        ) > "$dir/infini-$dtype.log" 2>&1
    done
done
