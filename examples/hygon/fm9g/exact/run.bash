#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
D=$PWD
export IND09_DEVICES=0,1,2,3,4,5,6,7
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES_IDX
export HIP_VISIBLE_DEVICES=${IND09_DEVICES:-0}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
source "${INFINI_ACTIVATE:-$D/../../../../../.hygon/activate.sh}"
export NCCL_TOPO_FILE=/usr/local/built-in-508-topo-input-tj-default.xml
test -s "$NCCL_TOPO_FILE"
export VLLM_LOGGING_LEVEL=WARNING VLLM_WORKER_MULTIPROC_METHOD=spawn
export MODELS09=${MODELS09:-$HOME/models}

cd "$D"
export FM_SRC="${FM_SRC:-$MODELS09/FM9G_70B_SFT_MHA}"
export CUSTOM=1 FM_EXACT_WARM=1
unset EAGER
ulimit -c 0
exec python -m torch.distributed.run --standalone --nproc-per-node=8 gen_bf.py "${1:?new output directory}" 128x128x5 1024x1024x5 4096x4096x5
