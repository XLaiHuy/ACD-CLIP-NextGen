"""Single T4 SSDF screening: one VisA train, two readouts of the same checkpoint."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

from tqdm.auto import tqdm

from run_v12_lightning import BENCH, MEDICAL, ROOT


ARMS = ("v14_ssdf_core", "v14_ssdf_posthoc_peer")
TARGETS = ("MVTec", *MEDICAL)
AUDITOR = ROOT / "skills/zsad-results-auditor/scripts/audit_runs.py"


def check_scratch():
    free = shutil.disk_usage("/tmp").free / 2**30
    if free < 17.5:
        raise OSError(f"Need >= 17.5 GiB in /tmp; found {free:.2f} GiB")


def launch(output, arm, *args):
    cmd = [sys.executable, BENCH, "--runs_path", output / arm / "runs.jsonl", *args]
    subprocess.run(list(map(str, cmd)), cwd=ROOT, check=True)


def train(output, *, smoke=False):
    arm = ARMS[0]
    epochs = 1 if smoke else 12
    checkpoints = output / arm / "checkpoints"
    amp = [] if smoke else ["--amp", "--amp_dtype", "fp16"]
    launch(output, arm, "train", "--run_id", arm, "--arm_name", "A5_full", "--dataset", "VisA",
           "--seed", 0, "--epochs", epochs, "--n_groups", 2, "--batch_size", 1 if smoke else 4,
           "--max_steps_per_epoch", int(smoke), "--save_path", checkpoints, "--extra_train_args",
           "--ssdf", "--grad_checkpointing", "--num_workers", 0 if smoke else 2, *amp)
    import torch
    path = checkpoints / f"adapter_e{epochs:02d}.pth"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    count = sum(v.numel() for v in payload["state_dict"].values())
    if (payload["arch_version"] != "v14-N2-SSDF-CLIP" or count != 3_008_930
            or not payload["ssdf"] or payload["image_levels"] != [12, 24] or payload["text_levels"] != [6, 12]
            or payload["use_peer_centering"] or not payload["center_qk_keys"]
            or payload["keep_ratios_eval"] != [1., 1.] or payload["seed"] != 0
            or payload["epoch"] != epochs):
        raise RuntimeError("Unexpected SSDF checkpoint")
    print(path, payload["arch_version"], count, flush=True)
    return path


def evaluate(output, arm, checkpoint, dataset, *, smoke=False):
    if dataset == "Brain":
        check_scratch()
    peer = ["--override_peer_centering", "--override_peer_mode", "q25_norm_gate"] if arm == ARMS[1] else []
    amp = [] if smoke else ["--eval_amp", "--eval_amp_dtype", "fp16"]
    launch(output, arm, "eval", "--run_id", f"{arm}_{dataset}_cls_only", "--arm_name", arm,
           "--checkpoint", checkpoint, "--seed", 0, "--scope",
           "LOCKED_TARGET_EVAL" if dataset in MEDICAL else "CROSS_INDUSTRIAL_DEV",
           "--source_dataset", "VisA", "--target_dataset", dataset, "--batch_size", 2 if smoke else 16,
           "--num_workers", 0 if smoke else 2, "--skip_holdout_cohorts",
           "--predictions_dir", output / arm / "predictions", "--eval_decoder_mode", "domain_acd",
           "--also_eval_domain_agnostic", "--also_emit_hybrid", *amp, *peer)


def audit(output):
    path = output / "audit_report.md"
    subprocess.run([sys.executable, "-X", "utf8", AUDITOR, "--run-dir", output, "--out", path],
                   cwd=ROOT, check=True)
    return path


def export(output):
    report = audit(output).read_text(encoding="utf8")
    warn = report.count("**PASS**") != len(ARMS) or "**WARN**" in report
    lines = ["# v14-N2-SSDF-CLIP — s0", "", "AUROC / AP (%). Screening only."]
    if warn:
        lines.extend(["", "**WARN — INCONCLUSIVE / NEEDS_FIX. See audit_report.md.**"])
    for label, stationary in [("Domain ACD", False), ("Domain-agnostic", True)]:
        lines.extend(["", f"## {label}", "", "| Arm | MVTec pixel | Medical-6 pixel | Med-3 hybrid image |",
                      "|---|---|---|---|"])
        for arm in ARMS:
            rows = (output / arm / "runs.jsonl").read_text(encoding="utf8").splitlines()
            metrics = {}
            for row in map(json.loads, rows):
                ds = row["target_dataset"]
                if ds not in TARGETS or row.get("score_rule") != "hybrid" or row["status"] != "COMPLETED":
                    continue
                m = row["metrics"]
                mode = "stationary_multiscale" if stationary else ("fixed_7x7" if ds == "MVTec" else "fixed_9x9")
                if m["decoder_mode"] != mode:
                    continue
                if (ds in metrics or row["epoch"] != 12 or row["seed"] != 0
                        or row["evaluator_mode"] != "benchmark_exact" or row["pixel_stride"] != 1
                        or row["metric_thresholds"] is not None or m["use_peer_centering"] != (arm == ARMS[1])):
                    metrics[ds] = None
                    continue
                metrics[ds] = m

            def pair(names, kind):
                if not all(metrics.get(d) for d in names):
                    return "INCOMPLETE"
                return " / ".join(f"{statistics.mean(metrics[d][kind + '_' + k] for d in names):.6f}"
                                  for k in ("auroc", "ap"))

            lines.append(f"| {arm} | {pair(['MVTec'], 'pixel')} | {pair(MEDICAL, 'pixel')} | "
                         f"{pair(MEDICAL[:3], 'image')} |")
    summary = "\n".join(lines) + "\n"
    (output / "comparison.md").write_text(summary, encoding="utf8")
    print(summary)
    return shutil.make_archive(str(output), "zip", root_dir=output)


def run(output):
    check_scratch()
    os.environ["TMPDIR"] = "/tmp"
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = train(output)
    for arm in ARMS:
        for dataset in tqdm(TARGETS, desc=arm):
            evaluate(output, arm, checkpoint, dataset)
    return export(output)
