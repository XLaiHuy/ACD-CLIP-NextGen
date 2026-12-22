#!/usr/bin/env bash
# Deploy in a separate workspace (runtime/nextgen_acd_clip). The pinned B1
# runner sits alongside the worktree and anchors benchmark provenance.
set -euo pipefail
ws="$HOME/ACD-CLIP-Workspace"
repo="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$repo/.."
py="$ws/acd_clip_5060ti/bin/python"
export NEXTGEN_DATA_ROOT="$ws/data" NEXTGEN_REF_REPO="$ws/ACD-CLIP-Plus"
export NEXTGEN_HUB_DIR="$NEXTGEN_REF_REPO/dataset/hub"
export NEXTGEN_CLIP_CKPT="$NEXTGEN_DATA_ROOT/models/ViT-L-14-336px.pt"
export PYTHONPATH="$PWD:$repo" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 TMPDIR=/tmp
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
primary="$ws/outputs_b7_s0"
export B7_PRIMARY_LOCK="$primary/logs/.runner.lock"
logs="$PWD/outputs_b7_ef_s0/logs"
mkdir -p "$logs"
exec 9>"$logs/.queue.lock"
flock -n 9 || exit 2
exec > >(tee -a "$logs/queue.log")

# No CUDA context until the original job leaves training AND there is VRAM headroom.
ready() {
    "$py" - "$primary" <<'PY'
import json, sys, subprocess
from pathlib import Path
p = Path(sys.argv[1])
status = json.loads((p / "progress.json").read_text())
if status["job"] != "finished" and not (
    status.get("arch") == "B7-D" and status["job"] in ("eval", "drift", "stages")
):
    sys.exit(1)
free = int(subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.free",
                                    "--format=csv,noheader,nounits"], text=True).strip())
sys.exit(0 if free >= 11000 else 1)
PY
}

wait_for_gpu() {
    echo "$(date -Is) Waiting for B7-D evaluation and 11000 MiB free"
    until ready; do
        if [[ -f "$primary/logs/full.exit" ]] && ! grep -qx EXIT_CODE=0 "$primary/logs/full.exit"; then
            echo "Primary suite exited with errors"
            exit 1
        fi
        sleep 20
    done
}

if [[ ${1:-} == --check ]]; then
    "$py" -c 'import run_b1_3archs as r
from deploy import run_b7_ablation as ef
assert r.REPO == r.cfg.NEXTGEN_ROOT == r.bench.NEXTGEN_ROOT == ef.REPO
print(r.REPO, ef.CONTROL_COUNTS)
assert ef.ARCHIVE.is_file() and ef.REGISTRY.is_file()
assert r.cfg.CLIP_CKPT_PATH.is_file()'
    exit
fi
trap 'rc=$?; date -Is > "$logs/full.end"; echo EXIT_CODE=$rc | tee "$logs/full.exit"' EXIT
date -Is > "$logs/queue.start"
run_suite() {
    "$py" -c 'import run_b1_3archs
from deploy import run_b7_ablation as ef
with ef.split_spools():
    ef.main()' --controls "$@"
}
wait_for_gpu
echo "$(date -Is) GPU tests"
"$py" -c 'import run_b1_3archs, pytest
raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider",
                              "nextgen_acd_clip/tests/test_b7_unified_asymmetric.py"]))' | tee "$logs/pytest.log"
wait_for_gpu
echo "$(date -Is) Smoke"
run_suite --smoke | tee "$logs/smoke.log"
wait_for_gpu
echo "$(date -Is) Full run"
date -Is > "$logs/full.start"
run_suite --full "$@" | tee -a "$logs/full.log"
