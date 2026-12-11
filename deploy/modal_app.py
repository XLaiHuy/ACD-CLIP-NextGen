"""Modal 1.x GPU deployment runner for SparseSub-ProtoCoPS-ACD-CLIP (Phase 3 staged execution).

Usage examples (run from `nextgen_acd_clip/` after `pip install modal && modal setup`):
  Stage 0A (Data):   modal run deploy/modal_app.py::ingest
  Stage 0B (Check):  modal run deploy/modal_app.py::preflight
  Stage 0C (Gate):   modal run deploy/modal_app.py::cuda_gate --arm A5_full --gpu L40S
  Stage 0D (Smoke):  modal run deploy/modal_app.py::smoke_test
  Stage 0E (Base):   modal run deploy/modal_app.py::baseline_eval --baseline A15 --targets MVTec
  Stage 1  (Dev):    modal run deploy/modal_app.py::stage1_dev_ablation --parallel
  Stage 2  (3-Seed): modal run deploy/modal_app.py::train_arm --arm A5_full --source VisA --seed 1 --targets MVTec
  Stage 3  (Med-6):  modal run deploy/modal_app.py::eval_arm --arm A5_full --source VisA --seed 0 --targets Brain,Liver,Retina,Colon_clinicDB,Colon_colonDB,Colon_Kvasir
  Aggregate:         modal run deploy/modal_app.py::aggregate --baseline A15_1View --source VisA --target MVTec --score-rule cls_only
  Package:           modal run deploy/modal_app.py::package_results
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "nextgen-acd-clip-phase3"
DATA_VOLUME_NAME = "acd-clip-data"
OUTPUTS_VOLUME_NAME = "acd-clip-outputs"

CLIP_OFFICIAL_URL = (
    "https://openaipublic.azureedge.net/clip/models/"
    "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt"
)
CLIP_EXPECTED_SHA256 = "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"
VISA_OFFICIAL_URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
MVTEC_OFFICIAL_URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz"
REF_REPO_GIT_URL = "https://github.com/XLaiHuy/ACD-CLIP-Plus.git"
REF_REPO_TAG = "thesis-v1.0.2"
REF_CKPT_SHA256 = {
    "primary/family_safe_A15.pth": "727dc4813db1ef0c5a6db3a4cf15e916ad1413dcf629913358419d2734edecfe",
    "baseline/acd_clip_local_e09.pth": "2d4b61cd3639110786bd66a2c1dbb372f1a34c45bc3634560d294e12d201d3da",
}
PRE_REGISTERED_ARMS = (
    "A1_subspace",
    "A2_protocops",
    "A3a_sink_sparse_noprop",
    "A3_sink_sparse",
    "A4_dual_kernel",
    "A5a_patch_ms",
    "A5_full",
)

_DEPLOY_DIR = Path(__file__).resolve().parent
_NEXTGEN_LOCAL = _DEPLOY_DIR.parent
_REF_LOCAL = _NEXTGEN_LOCAL.parent / "ACD-CLIP-Plus"

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True)
outputs_vol = modal.Volume.from_name(OUTPUTS_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "git-lfs", "curl", "tar", "xz-utils", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "numpy>=1.26.4,<2.3",
        "scipy>=1.13.0",
        "scikit-learn>=1.5.0",
        "torchmetrics==1.8.2",
        "ftfy==6.3.1",
        "regex>=2024.5.15",
        "Pillow>=10.0.0",
        "pandas>=2.2.2",
        "tabulate>=0.9.0",
        "tqdm>=4.66.0",
        "pytest>=8.0.0",
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
    .env(
        {
            "NEXTGEN_DATA_ROOT": "/vol/data",
            "NEXTGEN_REF_REPO": "/workspace/ACD-CLIP-Plus",
            "NEXTGEN_HUB_DIR": "/workspace/ACD-CLIP-Plus/dataset/hub",
            "NEXTGEN_CLIP_CKPT": "/vol/data/models/ViT-L-14-336px.pt",
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
        }
    )
    .add_local_dir(
        str(_NEXTGEN_LOCAL),
        remote_path="/workspace/nextgen_acd_clip",
        ignore=[
            ".venv",
            ".venv/**",
            "outputs",
            "outputs/**",
            ".pytest_cache",
            ".pytest_cache/**",
            "**/__pycache__",
            ".git",
            ".git/**",
        ],
    )
    .add_local_dir(
        str(_REF_LOCAL),
        remote_path="/workspace/ACD-CLIP-Plus",
        ignore=[
            ".git",
            ".git/**",
            "figures",
            "figures/**",
            "checkpoints",
            "checkpoints/**",
            "outputs",
            "outputs/**",
            "data",
            "data/**",
            "**/__pycache__",
        ],
    )
)

VOLUMES = {
    "/vol/data": data_vol,
    "/vol/outputs": outputs_vol,
}
RUNNER_SCRIPT = "/workspace/nextgen_acd_clip/skills/zsad-benchmark/scripts/run_benchmark.py"
AGG_SCRIPT = "/workspace/nextgen_acd_clip/skills/zsad-benchmark/scripts/aggregate_runs.py"
VERIFY_SCRIPT = "/workspace/nextgen_acd_clip/scripts/verify_data_integrity.py"
DIAG_SCRIPT = "/workspace/nextgen_acd_clip/scripts/diagnose_dev_checkpoint.py"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "nextgen-acd-clip-phase3/1.0"})
    with urllib.request.urlopen(req, timeout=1800) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)
    tmp.replace(dst)


def _ensure_ref_checkpoints_link() -> None:
    vol_ckpts = Path("/vol/data/ref_checkpoints")
    ref_ckpts = Path("/workspace/ACD-CLIP-Plus/checkpoints")
    if ref_ckpts.is_symlink() or ref_ckpts.exists():
        return
    if vol_ckpts.exists():
        os.symlink(str(vol_ckpts), str(ref_ckpts))


def _start_periodic_commit(stop_event: threading.Event, interval_sec: int = 180) -> threading.Thread:
    def _loop() -> None:
        while not stop_event.wait(interval_sec):
            try:
                outputs_vol.commit()
            except Exception as exc:
                print(f"[modal] periodic outputs_vol.commit warning: {exc}")

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t


def _merge_shards_into_runs_jsonl() -> Path:
    """Rebuild canonical /vol/outputs/results/runs.jsonl strictly from shards/, keeping latest record per (run_id, status)."""
    results_dir = Path("/vol/outputs/results")
    shards_dir = results_dir / "shards"
    merged_path = results_dir / "runs.jsonl"
    results_dir.mkdir(parents=True, exist_ok=True)

    shard_files = sorted(shards_dir.glob("*.jsonl")) if shards_dir.exists() else []
    sources: list[Path] = shard_files if shard_files else ([merged_path] if merged_path.exists() else [])

    latest_by_key: dict[tuple[str, str], tuple[str, str]] = {}
    fallback_rows: list[tuple[str, str]] = []
    seen_fallback: set[str] = set()

    for src in sources:
        for raw in src.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                rid = str(rec.get("run_id", ""))
                st = str(rec.get("status", "COMPLETED"))
                ts = str(rec.get("timestamp_utc", ""))
            except Exception:
                if line not in seen_fallback:
                    seen_fallback.add(line)
                    fallback_rows.append(("", line))
                continue
            if not rid:
                if line not in seen_fallback:
                    seen_fallback.add(line)
                    fallback_rows.append((ts, line))
                continue
            key = (rid, st)
            prev = latest_by_key.get(key)
            if prev is None or ts >= prev[0]:
                latest_by_key[key] = (ts, json.dumps(rec, ensure_ascii=False))

    rows = list(latest_by_key.values()) + fallback_rows
    rows.sort(key=lambda pair: pair[0])
    tmp_path = merged_path.with_suffix(".jsonl.tmp")
    tmp_path.write_text("\n".join(line for _, line in rows) + ("\n" if rows else ""), encoding="utf-8")
    tmp_path.replace(merged_path)
    return merged_path


def _run_cmd(cmd: list[str], *, check: bool = True) -> int:
    print("[modal] RUN:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd="/workspace/nextgen_acd_clip", check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")
    return int(proc.returncode)


@app.function(image=image, cpu=4, memory=8192, volumes=VOLUMES, timeout=3600)
def ingest_official_data_remote(
    mvtec_url: str = MVTEC_OFFICIAL_URL,
    download_visa: bool = True,
    download_clip: bool = True,
    download_ref_ckpts: bool = True,
    extract_med6_tar: bool = True,
) -> dict:
    """Stage 0A (CPU-only): Pull official CLIP, VisA, MVTec AD, ref checkpoints, and extract uploaded med6.tar."""
    data_vol.reload()
    data_root = Path("/vol/data")
    report: dict[str, str] = {}

    # 1. Official OpenAI CLIP ViT-L-14-336px.pt
    clip_dst = data_root / "models" / "ViT-L-14-336px.pt"
    if download_clip:
        if clip_dst.exists() and _sha256_file(clip_dst) == CLIP_EXPECTED_SHA256:
            report["clip"] = f"OK (cached, sha256={CLIP_EXPECTED_SHA256[:12]})"
        else:
            print("[ingest] Downloading official OpenAI CLIP ViT-L-14-336px.pt ...")
            _download_file(CLIP_OFFICIAL_URL, clip_dst)
            got = _sha256_file(clip_dst)
            if got != CLIP_EXPECTED_SHA256:
                clip_dst.unlink(missing_ok=True)
                raise RuntimeError(f"CLIP SHA-256 mismatch: {got} != {CLIP_EXPECTED_SHA256}")
            report["clip"] = f"DOWNLOADED (sha256={got[:12]})"

    # 2. Official Amazon Science VisA_20220922.tar
    visa_dir = data_root / "VisA_20220922"
    if download_visa:
        if (visa_dir / "candle").exists() and (visa_dir / "pipe_fryum").exists():
            report["visa"] = "OK (already extracted)"
        else:
            tar_path = Path("/tmp/VisA_20220922.tar")
            print("[ingest] Downloading official Amazon Science VisA_20220922.tar ...")
            _download_file(VISA_OFFICIAL_URL, tar_path)
            print("[ingest] Extracting VisA_20220922.tar ...")
            with tarfile.open(tar_path, "r:*") as tf:
                tf.extractall(path=data_root)
            tar_path.unlink(missing_ok=True)
            if not (visa_dir / "candle").exists():
                if (data_root / "candle").exists():
                    visa_dir.mkdir(parents=True, exist_ok=True)
                    for item in list(data_root.iterdir()):
                        if item.name in {
                            "candle", "capsules", "cashew", "chewinggum", "fryum",
                            "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4",
                            "pipe_fryum", "split_csv", "LICENSE-DATASET",
                        }:
                            shutil.move(str(item), str(visa_dir / item.name))
            report["visa"] = "DOWNLOADED_AND_EXTRACTED"

    # 3. Official MVTec AD (.tar.xz) via verified official URL (HTTP 200, ~4.90 GiB)
    mvtec_dir = data_root / "mvtec_ad"
    mvtec_sample = mvtec_dir / "bottle" / "test" / "good" / "000.png"
    if mvtec_sample.exists() and mvtec_sample.stat().st_size > 10_000:
        report["mvtec_ad"] = "OK (already extracted, non-placeholder)"
    elif mvtec_url.strip():
        mv_tar = Path("/tmp/mvtec_anomaly_detection.tar.xz")
        print(f"[ingest] Downloading official MVTec AD from {mvtec_url} ...")
        _download_file(mvtec_url.strip(), mv_tar)
        mvtec_dir.mkdir(parents=True, exist_ok=True)
        print("[ingest] Extracting MVTec AD archive into /vol/data/mvtec_ad ...")
        with tarfile.open(mv_tar, "r:*") as tf:
            tf.extractall(path=mvtec_dir)
        mv_tar.unlink(missing_ok=True)
        nested = mvtec_dir / "mvtec_anomaly_detection"
        if nested.is_dir() and (nested / "bottle").is_dir():
            for child in list(nested.iterdir()):
                dst_child = mvtec_dir / child.name
                if dst_child.exists():
                    shutil.rmtree(dst_child) if dst_child.is_dir() else dst_child.unlink()
                shutil.move(str(child), str(dst_child))
            nested.rmdir()
        report["mvtec_ad"] = "DOWNLOADED_AND_EXTRACTED"
    else:
        report["mvtec_ad"] = "MISSING (pass --mvtec-url)"

    # 4. Official reference checkpoints from GitHub LFS (XLaiHuy/ACD-CLIP-Plus thesis-v1.0.2)
    ref_ckpt_root = data_root / "ref_checkpoints"
    if download_ref_ckpts:
        all_ok = all(
            (ref_ckpt_root / rel).exists() and _sha256_file(ref_ckpt_root / rel) == sha
            for rel, sha in REF_CKPT_SHA256.items()
        )
        if all_ok:
            report["ref_checkpoints"] = "OK (cached, SHA-256 verified)"
        else:
            clone_dir = Path("/tmp/ref_lfs_clone")
            shutil.rmtree(clone_dir, ignore_errors=True)
            print(f"[ingest] Cloning {REF_REPO_GIT_URL}@{REF_REPO_TAG} (LFS checkpoints) ...")
            subprocess.run(["git", "lfs", "install"], check=True)
            subprocess.run(
                [
                    "git", "clone", "--depth", "1", "--branch", REF_REPO_TAG,
                    "--filter=blob:none", "--sparse", REF_REPO_GIT_URL, str(clone_dir),
                ],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(clone_dir), "sparse-checkout", "set", "checkpoints/primary", "checkpoints/baseline"],
                check=True,
            )
            subprocess.run(["git", "-C", str(clone_dir), "lfs", "pull"], check=True)
            for rel, expected_sha in REF_CKPT_SHA256.items():
                src_f = clone_dir / "checkpoints" / rel
                dst_f = ref_ckpt_root / rel
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, dst_f)
                got_sha = _sha256_file(dst_f)
                if got_sha != expected_sha:
                    raise RuntimeError(f"Ref checkpoint {rel} SHA-256 mismatch: {got_sha} != {expected_sha}")
            shutil.rmtree(clone_dir, ignore_errors=True)
            report["ref_checkpoints"] = "DOWNLOADED_AND_VERIFIED"

    # 5. Extract uploaded med6.tar (MedAD + Colon)
    med6_tar = data_root / "med6.tar"
    if extract_med6_tar and med6_tar.exists():
        print("[ingest] Extracting /vol/data/med6.tar ...")
        with tarfile.open(med6_tar, "r:*") as tf:
            tf.extractall(path=data_root)
        med6_tar.unlink(missing_ok=True)
        report["med6_tar"] = "EXTRACTED_AND_CLEANED"
    else:
        med_ok = (data_root / "MedAD" / "Brain_AD").exists() and (data_root / "Colon" / "Kvasir").exists()
        report["med6"] = "OK (already extracted)" if med_ok else "MISSING (upload med6.tar to acd-clip-data volume)"

    data_vol.commit()
    print(json.dumps(report, indent=2))
    return report


@app.function(image=image, cpu=4, memory=8192, volumes=VOLUMES, timeout=1800)
def preflight_remote(
    datasets_csv: str = "VisA,MVTec,Brain,Liver,Retina,Colon_clinicDB,Colon_colonDB,Colon_Kvasir",
    full_verify: bool = False,
) -> int:
    """Stage 0B (CPU-only): Verify CLIP SHA-256, non-placeholder images, and manifests on Modal Volume."""
    data_vol.reload()
    _ensure_ref_checkpoints_link()
    datasets = [d.strip() for d in datasets_csv.split(",") if d.strip()]
    rc1 = _run_cmd(["python", RUNNER_SCRIPT, "preflight", "--datasets"] + datasets, check=False)
    rc2 = _run_cmd(["python", VERIFY_SCRIPT], check=False) if full_verify else 0
    if rc1 != 0 or rc2 != 0:
        raise RuntimeError(f"Preflight failed (preflight_rc={rc1}, verify_rc={rc2})")
    return 0


@app.function(image=image, gpu="L40S", cpu=4, memory=16384, volumes=VOLUMES, timeout=1800)
def cuda_gate_remote(
    arm_name: str = "A5_full",
    gpu_label: str = "L40S",
    batch_sizes_csv: str = "4,8",
    warmup: int = 3,
    iters: int = 10,
) -> int:
    """Stage 0C (GPU): Run CUDA throughput & parameter gate (logs candidate_dense + A15 1-View & 4-TTA)."""
    data_vol.reload()
    outputs_vol.reload()
    _ensure_ref_checkpoints_link()
    shard = Path(f"/vol/outputs/results/shards/gate_{gpu_label}_{arm_name}.jsonl")
    shard.parent.mkdir(parents=True, exist_ok=True)
    bs_list = [b.strip() for b in batch_sizes_csv.split(",") if b.strip()]
    rc = _run_cmd(
        [
            "python", RUNNER_SCRIPT,
            "--runs_path", str(shard),
            "cuda-gate",
            "--arm_name", arm_name,
            "--batch_sizes", *bs_list,
            "--warmup", str(warmup),
            "--iters", str(iters),
        ],
        check=False,
    )
    outputs_vol.commit()
    return rc


@app.function(image=image, gpu="L40S", cpu=4, memory=16384, volumes=VOLUMES, timeout=600)
def smoke_test_remote(seed: int = 0) -> dict:
    """30-45s end-to-end GPU sanity check (~$0.03): 4 steps train -> save -> --resume -> clean up."""
    data_vol.reload()
    outputs_vol.reload()
    _ensure_ref_checkpoints_link()
    smoke_root = Path("/vol/outputs/_smoke_test")
    shutil.rmtree(smoke_root, ignore_errors=True)
    smoke_ckpt_dir = smoke_root / "ckpt"
    smoke_runs = smoke_root / "runs.jsonl"
    smoke_ckpt_dir.mkdir(parents=True, exist_ok=True)
    try:
        _run_cmd(
            [
                "python", RUNNER_SCRIPT,
                "--runs_path", str(smoke_runs),
                "train",
                "--arm_name", "A5_full",
                "--dataset", "VisA",
                "--epochs", "1",
                "--batch_size", "6",
                "--seed", str(seed),
                "--save_path", str(smoke_ckpt_dir),
                "--max_steps_per_epoch", "4",
                "--extra_train_args", "--amp", "--amp_dtype", "bf16", "--num_workers", "4",
            ],
            check=True,
        )
        e1 = smoke_ckpt_dir / "adapter_e01.pth"
        res_ckpt = smoke_ckpt_dir / "resume_latest.pth"
        hist_p = smoke_ckpt_dir / "train_history.json"
        if not (e1.exists() and res_ckpt.exists() and hist_p.exists()):
            raise RuntimeError("Smoke train did not emit adapter_e01.pth, resume_latest.pth, and train_history.json")
        e1_mb = e1.stat().st_size / (1024.0 * 1024.0)
        if e1_mb >= 10.0:
            raise RuntimeError(f"Smoke adapter_e01.pth exceeded 10 MB contract: {e1_mb:.2f} MB")

        _run_cmd(
            [
                "python", RUNNER_SCRIPT,
                "--runs_path", str(smoke_runs),
                "train",
                "--arm_name", "A5_full",
                "--dataset", "VisA",
                "--epochs", "2",
                "--batch_size", "6",
                "--seed", str(seed),
                "--save_path", str(smoke_ckpt_dir),
                "--max_steps_per_epoch", "2",
                "--extra_train_args", "--amp", "--amp_dtype", "bf16", "--num_workers", "4", "--resume", str(res_ckpt),
            ],
            check=True,
        )
        e2 = smoke_ckpt_dir / "adapter_e02.pth"
        hist_rows = json.loads(hist_p.read_text(encoding="utf-8"))
        if not e2.exists() or len(hist_rows) != 2:
            raise RuntimeError(f"Smoke resume verification failed (e2={e2.exists()}, history_len={len(hist_rows)})")
        rep = {"ok": True, "adapter_mb": round(e1_mb, 2), "epochs_logged": len(hist_rows)}
        print(json.dumps(rep, indent=2))
        return rep
    finally:
        shutil.rmtree(smoke_root, ignore_errors=True)
        outputs_vol.commit()


@app.function(image=image, gpu="L40S", cpu=4, memory=24576, volumes=VOLUMES, timeout=1800)
def diagnose_dev_remote(
    ckpt_dir: str = "/vol/outputs/checkpoints/A5_full_VisA_s0_g3",
    batch_size: int = 32,
    num_workers: int = 4,
    epochs_probe: str = "5,10",
    only_epoch_curve: bool = False,
) -> int:
    """Fast causal MVTec Dev diagnostic over saved A5_full checkpoints (ZERO Medical-6 access)."""
    data_vol.reload()
    outputs_vol.reload()
    cmd = [
        "python", DIAG_SCRIPT,
        "--ckpt_dir", ckpt_dir,
        "--target", "MVTec",
        "--batch_size", str(batch_size),
        "--num_workers", str(num_workers),
        "--epochs_probe", epochs_probe,
    ]
    if only_epoch_curve:
        cmd.append("--only_epoch_curve")
    _run_cmd(cmd, check=True)
    return 0


@app.function(image=image, gpu="L40S", cpu=4, memory=16384, volumes=VOLUMES, timeout=7200)
def baseline_eval_remote(
    baseline: str = "A15",
    tta_4view: bool = False,
    source_dataset: str = "VisA",
    targets_csv: str = "MVTec",
    score_rules_csv: str = "cls_only,hybrid,industrial",
    seed: int = 0,
    batch_size: int = 32,
    num_workers: int = 4,
    checkpoint: str = "",
) -> int:
    """Stage 0E (GPU): Evaluate reference ACD-CLIP (E09) or ACD-CLIP++ (A15) with 0-GPU hybrid derivation."""
    data_vol.reload()
    outputs_vol.reload()
    _ensure_ref_checkpoints_link()
    if not checkpoint.strip() and source_dataset != "VisA":
        raise ValueError(
            f"Default checkpoints (A15/E09) were trained on VisA and cannot run baseline_eval with source={source_dataset!r}."
        )
    targets = [t.strip() for t in targets_csv.split(",") if t.strip()]
    rules = [r.strip() for r in score_rules_csv.split(",") if r.strip()]
    emit_hybrid = "cls_only" in rules and "hybrid" in rules
    emit_industrial = "cls_only" in rules and "industrial" in rules
    eff_rules = ["cls_only"] if (emit_hybrid or emit_industrial) else rules
    eff_bs = min(int(batch_size), 16) if tta_4view else int(batch_size)
    med6 = {"Brain", "Liver", "Retina", "Colon_clinicDB", "Colon_colonDB", "Colon_Kvasir"}
    view_tag = "4tta" if tta_4view else "1view"
    shard = Path(f"/vol/outputs/results/shards/base_{baseline}_{view_tag}_{source_dataset}_s{seed}.jsonl")
    shard.parent.mkdir(parents=True, exist_ok=True)

    stop_evt = threading.Event()
    _start_periodic_commit(stop_evt, interval_sec=180)
    try:
        for tgt in targets:
            scope = "LOCKED_TARGET_EVAL" if tgt in med6 else "CROSS_INDUSTRIAL_DEV"
            for rule in eff_rules:
                cmd = [
                    "python", RUNNER_SCRIPT,
                    "--runs_path", str(shard),
                    "baseline-eval",
                    "--baseline", baseline,
                    "--source_dataset", source_dataset,
                    "--target_dataset", tgt,
                    "--batch_size", str(eff_bs),
                    "--num_workers", str(num_workers),
                    "--score_rule", rule,
                    "--seed", str(seed),
                    "--predictions_dir", "/vol/outputs/predictions",
                    "--scope", scope,
                ]
                if emit_hybrid and rule == "cls_only":
                    cmd.append("--also_emit_hybrid")
                if emit_industrial and rule == "cls_only":
                    cmd.append("--also_emit_industrial")
                if tta_4view:
                    cmd.append("--tta_4view")
                if checkpoint.strip():
                    cmd.extend(["--checkpoint", checkpoint.strip()])
                _run_cmd(cmd, check=True)
                outputs_vol.commit()
    finally:
        stop_evt.set()
        outputs_vol.commit()
    return 0


@app.function(image=image, gpu="L40S", cpu=4, memory=24576, volumes=VOLUMES, timeout=10800)
def train_and_eval_arm_remote(
    arm_name: str,
    source_dataset: str = "VisA",
    seed: int = 0,
    epochs: int = 12,
    batch_size: int = 6,
    eval_batch_size: int = 32,
    num_workers: int = 4,
    n_groups: int = 3,
    amp_dtype: str = "bf16",
    grad_checkpointing: bool = False,
    targets_csv: str = "MVTec",
    score_rules_csv: str = "cls_only,hybrid,industrial",
    skip_train: bool = False,
    force_retrain: bool = False,
) -> dict:
    """Train 1 (arm, source, seed) with auto-resume + periodic commits, then exact eval + 0-GPU hybrid derivation."""
    data_vol.reload()
    outputs_vol.reload()
    _ensure_ref_checkpoints_link()

    arm_tag = f"{arm_name}_g{n_groups}" if int(n_groups) != 3 else str(arm_name)
    save_dir = Path(f"/vol/outputs/checkpoints/{arm_name}_{source_dataset}_s{seed}_g{n_groups}")
    final_ckpt = save_dir / f"adapter_e{epochs:02d}.pth"
    resume_ckpt = save_dir / "resume_latest.pth"
    shard = Path(f"/vol/outputs/results/shards/{arm_name}_{source_dataset}_s{seed}_g{n_groups}.jsonl")
    shard.parent.mkdir(parents=True, exist_ok=True)

    if force_retrain and not skip_train:
        if save_dir.exists():
            arch_dir = Path("/vol/outputs/checkpoints/_archive") / f"{save_dir.name}_{int(time.time())}"
            arch_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(save_dir), str(arch_dir))
            print(f"[modal] force_retrain=True: archived prior checkpoint dir to {arch_dir}")
        if shard.exists():
            shard.unlink()
            print(f"[modal] force_retrain=True: removed prior shard {shard}")
        preds_dir = Path("/vol/outputs/predictions")
        if preds_dir.exists():
            for stale_npz in preds_dir.glob(f"eval_{arm_tag}_{source_dataset}_to_*_s{seed}_*.npz"):
                stale_npz.unlink()
                print(f"[modal] force_retrain=True: removed stale prediction {stale_npz}")
        outputs_vol.commit()

    stop_evt = threading.Event()
    _start_periodic_commit(stop_evt, interval_sec=180)
    try:
        if not skip_train and not final_ckpt.exists():
            extra_flags = ["--amp", "--amp_dtype", amp_dtype, "--num_workers", str(num_workers)]
            if grad_checkpointing:
                extra_flags.append("--grad_checkpointing")
            if resume_ckpt.exists():
                print(f"[modal] Auto-resuming from {resume_ckpt}")
                extra_flags.extend(["--resume", str(resume_ckpt)])
            train_cmd = [
                "python", RUNNER_SCRIPT,
                "--runs_path", str(shard),
                "train",
                "--arm_name", arm_name,
                "--dataset", source_dataset,
                "--epochs", str(epochs),
                "--batch_size", str(batch_size),
                "--seed", str(seed),
                "--n_groups", str(n_groups),
                "--save_path", str(save_dir),
                "--scope", "CROSS_INDUSTRIAL_DEV",
                "--extra_train_args", *extra_flags,
            ]
            _run_cmd(train_cmd, check=True)
            outputs_vol.commit()
        elif final_ckpt.exists():
            print(f"[modal] Found completed checkpoint {final_ckpt}; skipping training.")

        if not final_ckpt.exists():
            raise FileNotFoundError(f"Expected checkpoint missing: {final_ckpt}")

        targets = [t.strip() for t in targets_csv.split(",") if t.strip()]
        rules = [r.strip() for r in score_rules_csv.split(",") if r.strip()]
        emit_hybrid = "cls_only" in rules and "hybrid" in rules
        emit_industrial = "cls_only" in rules and "industrial" in rules
        eff_rules = ["cls_only"] if (emit_hybrid or emit_industrial) else rules
        med6 = {"Brain", "Liver", "Retina", "Colon_clinicDB", "Colon_colonDB", "Colon_Kvasir"}
        for tgt in targets:
            scope = "LOCKED_TARGET_EVAL" if tgt in med6 else "CROSS_INDUSTRIAL_DEV"
            for rule in eff_rules:
                eval_cmd = [
                    "python", RUNNER_SCRIPT,
                    "--runs_path", str(shard),
                    "eval",
                    "--arm_name", arm_tag,
                    "--checkpoint", str(final_ckpt),
                    "--source_dataset", source_dataset,
                    "--target_dataset", tgt,
                    "--batch_size", str(eval_batch_size),
                    "--num_workers", str(num_workers),
                    "--score_rule", rule,
                    "--seed", str(seed),
                    "--predictions_dir", "/vol/outputs/predictions",
                    "--scope", scope,
                ]
                if emit_hybrid and rule == "cls_only":
                    eval_cmd.append("--also_emit_hybrid")
                if emit_industrial and rule == "cls_only":
                    eval_cmd.append("--also_emit_industrial")
                _run_cmd(eval_cmd, check=True)
                outputs_vol.commit()
    finally:
        stop_evt.set()
        outputs_vol.commit()

    return {
        "arm_name": arm_name,
        "source_dataset": source_dataset,
        "seed": seed,
        "checkpoint": str(final_ckpt),
        "shard": str(shard),
    }


@app.function(image=image, cpu=4, memory=8192, volumes=VOLUMES, timeout=1800)
def merge_and_aggregate_remote(
    baseline: str = "A15_1View",
    source_dataset: str = "VisA",
    target_dataset: str = "MVTec",
    score_rule: str = "cls_only",
    cohort: str = "all",
    candidates_csv: str = "",
    required_seeds_csv: str = "0,1,2",
    n_resamples: int = 2000,
) -> dict:
    """Merge per-job shard ledgers into runs.jsonl and run paired Seed x Image/Cluster Bootstrap + Holm-Bonferroni."""
    outputs_vol.reload()
    merged_path = _merge_shards_into_runs_jsonl()
    out_dir = Path(f"/vol/outputs/results/tables/{source_dataset}_to_{target_dataset}_{score_rule}_{cohort}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python", AGG_SCRIPT,
        "--runs", str(merged_path),
        "--compare",
        "--baseline", baseline,
        "--source_dataset", source_dataset,
        "--target", target_dataset,
        "--score_rule", score_rule,
        "--cohort", cohort,
        "--n_resamples", str(n_resamples),
        "--out_dir", str(out_dir),
    ]
    if required_seeds_csv.strip():
        cmd.append("--required_seeds")
        cmd.extend([s.strip() for s in required_seeds_csv.split(",") if s.strip()])
    if candidates_csv.strip():
        cmd.append("--candidates")
        cmd.extend([c.strip() for c in candidates_csv.split(",") if c.strip()])

    _run_cmd(cmd, check=True)
    outputs_vol.commit()
    md_path = out_dir / "bootstrap_comparison.md"
    md_text = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
    print("\n=== AGGREGATION SUMMARY ===\n" + md_text)
    return {"merged_runs": str(merged_path), "table_dir": str(out_dir), "markdown": md_text}


@app.function(image=image, cpu=4, memory=8192, volumes=VOLUMES, timeout=1800)
def package_results_remote() -> dict:
    """CPU-only bundler: pack runs.jsonl, tables, predictions/*.npz, train_history, final & best checkpoints."""
    outputs_vol.reload()
    out_root = Path("/vol/outputs")
    merged_path = _merge_shards_into_runs_jsonl()
    runs_records = []
    if merged_path.exists():
        for raw in merged_path.read_text(encoding="utf-8").splitlines():
            if raw.strip():
                try:
                    runs_records.append(json.loads(raw))
                except Exception:
                    pass

    files_to_pack: list[tuple[Path, str]] = []
    seen_rel: set[str] = set()

    def _add_file(fp: Path) -> None:
        if not fp.is_file():
            return
        rel = fp.relative_to(out_root).as_posix()
        if rel not in seen_rel:
            seen_rel.add(rel)
            files_to_pack.append((fp, rel))

    for folder in (out_root / "results", out_root / "predictions"):
        if folder.exists():
            for fp in sorted(folder.rglob("*")):
                if fp.is_file():
                    _add_file(fp)

    selected_ckpts: dict[str, dict] = {}
    ckpt_base = out_root / "checkpoints"
    if ckpt_base.exists():
        for run_dir in sorted(p for p in ckpt_base.iterdir() if p.is_dir()):
            hist_p = run_dir / "train_history.json"
            if hist_p.exists():
                _add_file(hist_p)
            epoch_files: dict[int, Path] = {}
            for p in run_dir.glob("adapter_e*.pth"):
                m = re.match(r"^adapter_e(\d+)\.pth$", p.name)
                if m:
                    epoch_files[int(m.group(1))] = p
            chosen: dict[str, str] = {}
            if epoch_files:
                final_ep = max(epoch_files)
                _add_file(epoch_files[final_ep])
                chosen["final_epoch_ckpt"] = epoch_files[final_ep].name
            if hist_p.exists() and epoch_files:
                try:
                    hist_rows = json.loads(hist_p.read_text(encoding="utf-8"))
                    valid_rows = [
                        r for r in hist_rows
                        if int(r.get("epoch", -1)) in epoch_files and isinstance(r.get("mean_task_loss"), (int, float))
                    ]
                    if valid_rows:
                        best_loss_row = min(valid_rows, key=lambda r: float(r["mean_task_loss"]))
                        best_ep = int(best_loss_row["epoch"])
                        _add_file(epoch_files[best_ep])
                        chosen["best_source_loss_ckpt"] = epoch_files[best_ep].name
                except Exception:
                    pass
            # Also check if multiple checkpoints from this run were evaluated on Cross-Industrial Dev (never Medical-6!)
            best_dev_px_ap = -1.0
            best_dev_ckpt: Path | None = None
            for rec in runs_records:
                if rec.get("status") != "COMPLETED" or rec.get("scope") != "CROSS_INDUSTRIAL_DEV":
                    continue
                cp = rec.get("checkpoint_path")
                if not cp:
                    continue
                cp_path = Path(cp)
                if cp_path.parent == run_dir and cp_path.is_file():
                    px_ap = float((rec.get("metrics") or {}).get("pixel_ap") or -1.0)
                    if px_ap > best_dev_px_ap:
                        best_dev_px_ap = px_ap
                        best_dev_ckpt = cp_path
            if best_dev_ckpt is not None:
                _add_file(best_dev_ckpt)
                chosen["best_dev_pixel_ap_ckpt"] = best_dev_ckpt.name
            selected_ckpts[run_dir.name] = chosen

    manifest_path = out_root / "results" / "bundle_manifest.json"
    bundle_path = out_root / "modal_phase3_bundle.tar.gz"
    manifest = {
        "n_files_before_manifest": len(files_to_pack),
        "selected_checkpoints": selected_ckpts,
        "download_cmd": "modal volume get acd-clip-outputs /modal_phase3_bundle.tar.gz outputs/modal_phase3_bundle.tar.gz",
        "teardown_cmds": [
            "modal app list",
            "modal volume delete acd-clip-outputs --yes",
            "modal volume delete acd-clip-data --yes",
        ],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _add_file(manifest_path)

    tmp_bundle = out_root / "modal_phase3_bundle.tar.gz.part"
    with tarfile.open(tmp_bundle, "w:gz") as tf:
        for fp, rel in files_to_pack:
            tf.add(fp, arcname=rel)
    tmp_bundle.replace(bundle_path)
    outputs_vol.commit()

    bundle_mb = bundle_path.stat().st_size / (1024.0 * 1024.0)
    summary = {
        "bundle": str(bundle_path),
        "bundle_size_mb": round(bundle_mb, 2),
        "n_files": len(files_to_pack),
        "selected_checkpoints": selected_ckpts,
        "download_cmd": manifest["download_cmd"],
        "teardown_cmds": manifest["teardown_cmds"],
    }
    print(json.dumps(summary, indent=2))
    return summary


@app.local_entrypoint()
def ingest(
    mvtec_url: str = MVTEC_OFFICIAL_URL,
    download_visa: bool = True,
    download_clip: bool = True,
    download_ref_ckpts: bool = True,
    extract_med6_tar: bool = True,
) -> None:
    ingest_official_data_remote.remote(
        mvtec_url=mvtec_url,
        download_visa=download_visa,
        download_clip=download_clip,
        download_ref_ckpts=download_ref_ckpts,
        extract_med6_tar=extract_med6_tar,
    )


@app.local_entrypoint()
def preflight(
    datasets: str = "VisA,MVTec,Brain,Liver,Retina,Colon_clinicDB,Colon_colonDB,Colon_Kvasir",
    full_verify: bool = False,
) -> None:
    preflight_remote.remote(datasets_csv=datasets, full_verify=full_verify)


@app.local_entrypoint()
def cuda_gate(
    arm: str = "A5_full",
    gpu: str = "L40S",
    batch_sizes: str = "4,8",
    warmup: int = 3,
    iters: int = 10,
) -> None:
    fn = cuda_gate_remote.with_options(gpu=gpu)
    rc = fn.remote(arm_name=arm, gpu_label=gpu, batch_sizes_csv=batch_sizes, warmup=warmup, iters=iters)
    if rc != 0:
        raise SystemExit(rc)


@app.local_entrypoint()
def smoke_test(seed: int = 0) -> None:
    smoke_test_remote.remote(seed=seed)


@app.local_entrypoint()
def baseline_eval(
    baseline: str = "A15",
    tta_4view: bool = False,
    source: str = "VisA",
    targets: str = "MVTec",
    score_rules: str = "cls_only,hybrid,industrial",
    seed: int = 0,
    batch_size: int = 32,
    gpu: str = "L40S",
    checkpoint: str = "",
) -> None:
    fn = baseline_eval_remote.with_options(gpu=gpu)
    fn.remote(
        baseline=baseline,
        tta_4view=tta_4view,
        source_dataset=source,
        targets_csv=targets,
        score_rules_csv=score_rules,
        seed=seed,
        batch_size=batch_size,
        checkpoint=checkpoint,
    )


@app.local_entrypoint()
def train_arm(
    arm: str = "A5_full",
    source: str = "VisA",
    seed: int = 0,
    epochs: int = 12,
    batch_size: int = 6,
    eval_batch_size: int = 32,
    n_groups: int = 3,
    targets: str = "MVTec",
    score_rules: str = "cls_only,hybrid,industrial",
    gpu: str = "L40S",
    grad_checkpointing: bool = False,
    force_retrain: bool = False,
) -> None:
    fn = train_and_eval_arm_remote.with_options(gpu=gpu)
    res = fn.remote(
        arm_name=arm,
        source_dataset=source,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        n_groups=n_groups,
        grad_checkpointing=grad_checkpointing,
        targets_csv=targets,
        score_rules_csv=score_rules,
        skip_train=False,
        force_retrain=force_retrain,
    )
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def eval_arm(
    arm: str = "A5_full",
    source: str = "VisA",
    seed: int = 0,
    epochs: int = 12,
    n_groups: int = 3,
    targets: str = "Brain,Liver,Retina,Colon_clinicDB,Colon_colonDB,Colon_Kvasir",
    score_rules: str = "cls_only,hybrid,industrial",
    eval_batch_size: int = 32,
    gpu: str = "L40S",
) -> None:
    fn = train_and_eval_arm_remote.with_options(gpu=gpu)
    res = fn.remote(
        arm_name=arm,
        source_dataset=source,
        seed=seed,
        epochs=epochs,
        eval_batch_size=eval_batch_size,
        n_groups=n_groups,
        targets_csv=targets,
        score_rules_csv=score_rules,
        skip_train=True,
    )
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def stage1_dev_ablation(
    arms: str = ",".join(PRE_REGISTERED_ARMS),
    source: str = "VisA",
    target: str = "MVTec",
    seed: int = 0,
    epochs: int = 12,
    batch_size: int = 6,
    gpu: str = "L40S",
    parallel: bool = True,
    grad_checkpointing: bool = False,
    force_retrain: bool = False,
) -> None:
    """Stage 1: Run Seed-0 single-factor ablation arms on Cross-Industrial Dev (ZERO Medical-6 access)."""
    arm_list = [a.strip() for a in arms.split(",") if a.strip()]
    fn = train_and_eval_arm_remote.with_options(gpu=gpu)
    if parallel:
        handles = [
            fn.spawn(
                arm_name=arm,
                source_dataset=source,
                seed=seed,
                epochs=epochs,
                batch_size=batch_size,
                grad_checkpointing=grad_checkpointing,
                targets_csv=target,
                score_rules_csv="cls_only,hybrid,industrial",
                skip_train=False,
                force_retrain=force_retrain,
            )
            for arm in arm_list
        ]
        results = [h.get() for h in handles]
    else:
        results = [
            fn.remote(
                arm_name=arm,
                source_dataset=source,
                seed=seed,
                epochs=epochs,
                batch_size=batch_size,
                grad_checkpointing=grad_checkpointing,
                targets_csv=target,
                score_rules_csv="cls_only,hybrid,industrial",
                skip_train=False,
                force_retrain=force_retrain,
            )
            for arm in arm_list
        ]
    print(json.dumps(results, indent=2))
    for sr in ("cls_only", "hybrid", "industrial"):
        merge_and_aggregate_remote.remote(
            baseline="A15_1View",
            source_dataset=source,
            target_dataset=target,
            score_rule=sr,
            cohort="all",
            required_seeds_csv=str(seed),
        )


@app.local_entrypoint()
def aggregate(
    baseline: str = "A15_1View",
    source: str = "VisA",
    target: str = "MVTec",
    score_rule: str = "cls_only",
    cohort: str = "all",
    candidates: str = "",
    required_seeds: str = "0,1,2",
    n_resamples: int = 2000,
) -> None:
    merge_and_aggregate_remote.remote(
        baseline=baseline,
        source_dataset=source,
        target_dataset=target,
        score_rule=score_rule,
        cohort=cohort,
        candidates_csv=candidates,
        required_seeds_csv=required_seeds,
        n_resamples=n_resamples,
    )


@app.local_entrypoint()
def package_results() -> None:
    package_results_remote.remote()


@app.local_entrypoint()
def diagnose_dev(
    ckpt_dir: str = "/vol/outputs/checkpoints/A5_full_VisA_s0_g3",
    batch_size: int = 32,
    num_workers: int = 4,
    epochs_probe: str = "5,10",
    only_epoch_curve: bool = False,
    gpu: str = "L4",
) -> None:
    fn = diagnose_dev_remote.with_options(gpu=gpu)
    rc = fn.remote(
        ckpt_dir=ckpt_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        epochs_probe=epochs_probe,
        only_epoch_curve=only_epoch_curve,
    )
    if rc != 0:
        raise SystemExit(rc)
