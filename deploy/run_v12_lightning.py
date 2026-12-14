"""Run the v12 N=2 protocol on a CUDA host. See --help for mount options."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "skills/zsad-benchmark/scripts/run_benchmark.py"
MEDICAL = ("Brain", "Liver", "Retina", "Colon_clinicDB", "Colon_colonDB", "Colon_Kvasir")
ARMS = ("v12_n2_core", "v12_n2_posthoc_peer", "v12_n2_peer")
ARCHIVES = {
    "VisA_20220922": ("candle", "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"),
    "mvtec_ad": ("bottle", "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz"),
}


def find(roots, name, marker=None):
    for root in roots:
        if root.exists():
            for candidate in chain([root / name], root.rglob(name)):
                valid = candidate.is_file() if marker is None else (candidate / marker).is_dir()
                if valid:
                    return candidate.resolve()
    return None


def download(url, path):
    print(f"Downloading {url}", flush=True)
    partial = path.with_suffix(".partial")
    with urllib.request.urlopen(url, timeout=180) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out, length=2**20)
    partial.replace(path)
    return path


def prepare(args):
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    roots = [p.resolve() for p in args.mount] + [ROOT.parent / "data", ROOT.parent / "thesis-v1.0.2/model", cache]
    if os.getenv("NEXTGEN_DATA_ROOT"):
        roots.insert(0, Path(os.environ["NEXTGEN_DATA_ROOT"]))
    ref = Path(os.getenv("NEXTGEN_REF_REPO", ROOT.parent / "ACD-CLIP-Plus")).resolve()
    if not ref.exists():
        ref = cache / "reference"
        if not ref.exists():
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/XLaiHuy/ACD-CLIP-Plus.git",
                            str(ref)], check=True)
    if not (ref / "model/clip.py").exists() and not (ref / "model/clip").is_dir():
        raise FileNotFoundError(f"Set NEXTGEN_REF_REPO to a CLIP reference checkout. Checked {ref}")
    os.environ["NEXTGEN_REF_REPO"] = str(ref)
    os.environ.setdefault("NEXTGEN_HUB_DIR", str(ref / "dataset/hub"))
    data = cache / "datasets"
    data.mkdir(exist_ok=True)
    os.environ["NEXTGEN_DATA_ROOT"] = str(data)
    from src.config import CLIP_SHA256
    from src.clip_backbone import verify_clip_sha256

    filename = "ViT-L-14-336px.pt"
    clip = Path(os.environ["NEXTGEN_CLIP_CKPT"]) if "NEXTGEN_CLIP_CKPT" in os.environ else find(roots, filename)
    if not clip:
        clip = download(f"https://openaipublic.azureedge.net/clip/models/{CLIP_SHA256}/{filename}", cache / filename)
    verify_clip_sha256(clip)
    os.environ["NEXTGEN_CLIP_CKPT"] = str(clip.resolve())

    for name, marker in (("MedAD", "Brain_AD/test"), ("Colon", "Kvasir/images")):
        folder = find(roots, name, marker)
        if not folder:
            archive = find(roots, "zsad-medical6.zip")
            if archive and not (cache / "medical").exists():
                with zipfile.ZipFile(archive) as zf:
                    zf.extractall(cache / "medical")
                folder = find([cache / "medical"], name, marker)
        if not folder:
            raise FileNotFoundError(f"Mount zsad-medical6 with {name}/{marker} via --mount")
        if not (data / name).exists():
            (data / name).symlink_to(folder, target_is_directory=True)
    for name, (marker, url) in ARCHIVES.items():
        folder = find(roots, name, marker)
        if not folder:
            hit = next((p for root in roots for p in root.rglob(marker) if p.is_dir()), None)
            if hit:
                folder = hit.parent
        if not folder:
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                archive = download(url, Path(tmp) / "source.tar")
                with tarfile.open(archive) as tf:
                    tf.extractall(cache / name, filter="data")
            folder = next((cache / name).rglob(marker)).parent
        if not (data / name).exists():
            (data / name).symlink_to(folder, target_is_directory=True)

    # Resolve paths in a fresh interpreter after setting all mount variables.
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--validate"], cwd=ROOT, check=True)


def validate():
    from src.data import DATA_PATH, assert_dataset_non_placeholder, load_manifest
    for dataset in ("VisA", "MVTec", *MEDICAL):
        rows = load_manifest(dataset)
        if not rows:
            raise ValueError(f"Empty manifest for {dataset}")
        assert_dataset_non_placeholder(dataset, rows)
        for row in rows:
            for field in ("image_path", "mask_path"):
                if field == "mask_path" and not int(row["label"]):
                    continue
                path = DATA_PATH[dataset] / row[field]
                if not path.is_file():
                    raise FileNotFoundError(path)
        print(f"{dataset} validated {len(rows)} images")


def hardware(index):
    import torch
    from src.config import native_bf16_supported
    props = torch.cuda.get_device_properties(index)
    gib = props.total_memory / 2**30
    precision = "bf16" if gib >= 20 and native_bf16_supported(f"cuda:{index}") else "fp16"
    print(f"GPU {index} {props.name} sm_{props.major}{props.minor} {gib:.1f} GiB {precision}")
    return precision, gib < 20, 32 if gib >= 20 else 16


def protocol(output, dual):
    profiles = [hardware(i) for i in range(2 if dual else 1)]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")

    def launch(arm, *flags):
        gpu = int(dual and arm == ARMS[2])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=visible[gpu], PYTHONDONTWRITEBYTECODE="1", TMPDIR="/tmp")
        cmd = [sys.executable, str(BENCH), "--runs_path", str(output / arm / "runs.jsonl"), *flags]
        subprocess.run(list(map(str, cmd)), cwd=ROOT, env=env, check=True)

    def train(arm):
        dtype, checkpointing, _ = profiles[int(dual and arm == ARMS[2])]
        extra = ["--amp", "--amp_dtype", dtype, "--num_workers", "2"]
        if checkpointing:
            extra.append("--grad_checkpointing")
        if arm == ARMS[2]:
            extra.append("--use_peer_centering")
        launch(arm, "train", "--run_id", arm, "--arm_name", "A5_full", "--dataset", "VisA",
               "--epochs", 12, "--n_groups", 2, "--batch_size", 4, "--save_path", output / arm / "checkpoints",
               "--extra_train_args", *extra)

    def evaluate(arm, dataset):
        if dataset == "Brain":
            free = shutil.disk_usage("/tmp").free / 2**30
            if free < 17.5:
                raise OSError(f"Brain requires 17.5 GiB free in /tmp; found {free:.2f} GiB")
        dtype, _, batch = profiles[int(dual and arm == ARMS[2])]
        source = ARMS[0] if arm == ARMS[1] else arm
        extra = ["--override_peer_centering", "--override_peer_mode", "q25_norm_gate"] if arm == ARMS[1] else []
        launch(arm, "eval", "--run_id", f"{arm}_{dataset}_cls_only", "--arm_name", arm,
               "--checkpoint", output / source / "checkpoints/adapter_e12.pth",
               "--scope", "LOCKED_TARGET_EVAL" if dataset in MEDICAL else "CROSS_INDUSTRIAL_DEV",
               "--source_dataset", "VisA", "--target_dataset", dataset, "--batch_size", batch,
               "--num_workers", 2, "--eval_amp", "--eval_amp_dtype", dtype, "--skip_holdout_cohorts",
               "--predictions_dir", output / arm / "predictions", "--eval_decoder_mode", "domain_acd",
               "--also_eval_domain_agnostic", "--also_emit_hybrid", "--also_emit_industrial", *extra)

    def run_arm(arm):
        if arm != ARMS[1]:
            train(arm)
        for dataset in ("MVTec", *MEDICAL):
            if not dual or dataset != "Brain":
                evaluate(arm, dataset)

    if dual:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run_arm, (ARMS[0], ARMS[2])))
        run_arm(ARMS[1])
        # Both GPUs share /tmp. Reserve Brain's scratch exclusively.
        for arm in ARMS:
            evaluate(arm, "Brain")
    else:
        for arm in ARMS:
            run_arm(arm)


def report(output):
    # Historical pixel AUROC/AP from the supplied protocol, base_A15_1view_VisA_s0.jsonl,
    # and the v10/v11 Kaggle run logs. A dash denotes an unavailable endpoint.
    history = [
        ("ACD-CLIP N=2 (6.64M)", "91.70 / 44.10", "92.32 / 46.78", "—"),
        ("ACD-CLIP N=3 (9.96M)", "91.40 / 43.60", "91.55 / 43.03", "—"),
        ("A15 1-view (14.1M)", "90.04 / 45.16", "—", "—"),
        ("v9.2b", "91.86 / 44.25", "89.81 / 35.24", "72.73 / 74.15"),
        ("v10 S1", "88.84 / 41.90", "89.76 / 38.31", "69.90 / 72.00"),
        ("v11 S1", "81.29 / 40.06", "88.74 / 36.35", "70.56 / 72.01"),
        ("v11 S2", "81.56 / 39.57", "88.42 / 36.60", "70.29 / 71.10"),
    ]
    lines = ["# AnchorPeer-CLIP", "", "Values are AUROC / AP (%). Historical rows retain their original protocols."]
    for label, mode in (("Domain ACD", "domain_acd"), ("Domain-agnostic", "stationary_multiscale")):
        lines.extend(["", f"## {label}", "", "| Model | MVTec pixel | Medical-6 pixel | Med-3 hybrid image |",
                      "|---|---|---|---|"])
        lines.extend(f"| {name} | {mv} | {med} | {img} |" for name, mv, med, img in history)
        for i, arm in enumerate(ARMS, 1):
            records = map(json.loads, (output / arm / "runs.jsonl").read_text(encoding="utf8").splitlines())
            metrics = {r["target_dataset"]: r["metrics"] for r in records
                       if r["status"] == "COMPLETED" and r["score_rule"] == "hybrid"
                       and (r["metrics"]["decoder_mode"] == mode if mode != "domain_acd"
                            else r["metrics"]["decoder_mode"] in ("fixed_7x7", "fixed_9x9"))}

            def pair(datasets, kind):
                return " / ".join(f"{statistics.mean(metrics[d][kind + '_' + key] for d in datasets):.2f}"
                                  for key in ("auroc", "ap"))

            lines.append(f"| A{i} {arm} | {pair(['MVTec'], 'pixel')} | {pair(MEDICAL, 'pixel')} | "
                         f"{pair(MEDICAL[:3], 'image')} |")
    summary = "\n".join(lines) + "\n"
    print(summary)
    (output / "comparison.md").write_text(summary, encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mount", action="append", default=[], type=Path, help="Repeat for mounted dataset roots")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/anchorpeer")
    parser.add_argument("--output", type=Path, default=Path.cwd())
    parser.add_argument("--dual-t4", action="store_true")
    parser.add_argument("--validate", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    if args.validate:
        validate()
        return
    import torch
    if torch.cuda.device_count() < (2 if args.dual_t4 else 1):
        parser.error("Select a CUDA runtime with the requested number of GPUs")
    prepare(args)
    name = "outputs_v12_n2_dual_t4_kaggle" if args.dual_t4 else "outputs_v12_n2_lightning"
    output = args.output.resolve() / name
    output.mkdir(parents=True, exist_ok=True)
    protocol(output, args.dual_t4)
    report(output)
    print(shutil.make_archive(str(output), "zip", output))


if __name__ == "__main__":
    main()
