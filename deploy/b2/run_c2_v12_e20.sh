#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/ACD-CLIP-Workspace"
source acd_clip_5060ti/bin/activate
export NEXTGEN_DATA_ROOT="$PWD/data"
export NEXTGEN_REF_REPO="$PWD/ACD-CLIP-Plus"
export NEXTGEN_HUB_DIR="$NEXTGEN_REF_REPO/dataset/hub"
export NEXTGEN_CLIP_CKPT="$NEXTGEN_DATA_ROOT/models/ViT-L-14-336px.pt"
export PYTHONPATH="$PWD/nextgen_acd_clip" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 TMPDIR=/tmp
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
mkdir -p logs
log="$PWD/logs/c2_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "Log: $log"
# TTY messages and progress use stderr. Keep stdout free of cursor escapes.
exec python -u run_c2_v12_e20.py "$@" >"$log"
