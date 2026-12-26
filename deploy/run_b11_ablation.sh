#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/ACD-CLIP-Workspace"
source acd_clip_5060ti/bin/activate
export NEXTGEN_DATA_ROOT="$PWD/data" NEXTGEN_REF_REPO="$PWD/ACD-CLIP-Plus"
export NEXTGEN_HUB_DIR="$NEXTGEN_REF_REPO/dataset/hub"
export NEXTGEN_CLIP_CKPT="$NEXTGEN_DATA_ROOT/models/ViT-L-14-336px.pt"
export PYTHONPATH="$PWD:$PWD/nextgen_acd_clip" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 TMPDIR=/tmp
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
mkdir -p outputs_b11_s0/logs
log="$PWD/outputs_b11_s0/logs/b11_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "Log: $log"
trap 'echo "EXIT_CODE=$?" | tee -a "$log"' EXIT
"$PWD/acd_clip_5060ti/bin/python" -u nextgen_acd_clip/deploy/run_b11_ablation.py "$@" >"$log"
