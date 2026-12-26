"""Run the two pre-registered B11 arms on ai1, seed 0 only."""

import argparse
import fcntl
import gc
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from deploy import run_b4_ablation as shared
from deploy import run_b10_ablation as b10
from deploy.run_b4_ablation import HOME, REPO, atomic, bar, cfg, check, notice, r, train
from deploy.run_b5_ablation import epoch_metrics, mini_eval, protocol, readouts
from deploy.run_b6_ablation import ARCHIVE, REGISTRY, split_spools
from src.b3_asymmetric_folded import TAGS, load_adapter
from src.b9_precision_aligned import NORMAL_WEIGHT, TAU_UNIT
from src.b10_bounded_decoupled import SCALE_MAX, SCALE_MIN
from src.b11_anchored_det import COUNTS, AnchoredDetFolded, refresh_det_heads
from src.clip_backbone import load_frozen_clip
from src.scenario_b import UPSTREAM, restore

ROOT = HOME / "outputs_b11_s0"


def restore_resume(model, state):
    restore(model, state)
    refresh_det_heads(model)


def load_checkpoint(model, payload, spec, tag):
    load_adapter(model, payload, spec, tag)
    refresh_det_heads(model)


def gate_metrics(model):
    return {
        f"nl_eta{level}": head.effective_nl_eta()
        for level, head in zip(model.image_levels, model.image_adapter["det_proj"])
    }


def log_epoch(model, entry):
    epoch_metrics(model, entry)
    entry.update(gate_metrics(model))
    check(all(0 < entry[k] < 0.35 for k in ("nl_eta12", "nl_eta24")), "Gate range")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_protocol(smoke):
    spec = protocol(smoke)
    spec.update(
        params=COUNTS,
        lambda_norm_sem=NORMAL_WEIGHT,
        detection="CLIP anchor r32 + tanh r64, text and stage 24 detached",
        cls_weight={"B11-A": 0.0, "B11-B": 0.5},
        scale_bounds=[SCALE_MIN, SCALE_MAX],
        detach_early_det=False,
        static_gate=list(COUNTS),
        fusion="F0",
        axis="unit cross-stage T24,A - T12,N",
        softmax_tau=TAU_UNIT,
        minimax=False,
        lambda_var=0.0,
        rules=list(b10.RULES),
        primary=["e20", "e20_ema"],
    )
    for module in (b10.b6, b10.b7, b10):
        spec["hashes"][module.__file__] = digest(module.__file__)
    spec["hashes"][__file__] = digest(__file__)
    return spec


@torch.no_grad()
def sweep(model, folder, tag, spec, resume, progress):
    ck = folder / "checkpoints" / f"adapter_{tag}.pth"
    load_checkpoint(model, shared.read(ck), spec, tag)
    model.eval()
    dest = folder / "sweeps" / tag
    dest.mkdir(parents=True, exist_ok=True)
    meta = dict(
        sha=digest(ck),
        params=model.count_trainable_parameters(),
        scale=model.scales(),
        bias=model.calibration[:, 1].tolist(),
        correction_norm=model.axis.float().norm(dim=1).tolist(),
        **gate_metrics(model),
        code=train._src_code_sha256(),
        runner=digest(__file__),
        rules=list(b10.RULES),
        evaluator="benchmark_exact",
        pixel_stride=1,
        metric_thresholds=None,
    )
    diagnostics = {
        "meta": meta,
        "images": readouts(folder / (tag + "_core")),
        "stages": {},
    }
    names = list(r.COUNTS)[1:]
    with (
        ThreadPoolExecutor(3) as pool,
        bar(total=len(names), position=2, leave=False) as meter,
    ):
        for name in names:
            path = dest / (name + ".json")
            progress("sweep", checkpoint=tag, dataset=name)
            meter.set_description(f"{model.arch} {tag} {name}")
            if resume and path.exists():
                result = json.loads(path.read_text())
                check(result["meta"] == meta, "Sweep resume drift")
            else:
                # Same single vision pass, five decoders, S12/S24, forensics and
                # official F0 parity check as the B10 reference.
                result = b10.run_ds(model, name, folder, tag, pool)
                result["meta"] = meta
                json.dumps(result, allow_nan=False)
                atomic(path, result)
                notice("Sweep", model.arch, tag, name, result["parity"])
            check(
                (result["arm"], result["tag"], result["ds"]) == (model.arch, tag, name),
                "Wrong sweep identity",
            )
            item = {
                "n": result["n"],
                "sd12": result["sd"][0],
                "sd24": result["sd"][1],
                "ratio": result["ratio"],
            }
            for mode in ("acd", "agnostic"):
                scores = result["metrics"][mode]
                item[mode] = [scores[k]["pixel"][1] for k in ("S12", "S24", "F0")]
                errors = result["parity"][mode]
                check(
                    all(abs(v) < 0.01 for pair in errors.values() for v in pair),
                    "F0 parity",
                )
            diagnostics["stages"][name] = item
            meter.update()
            gc.collect()
    return diagnostics


def run_arm(model, folder, spec, resume, progress, stage):
    smoke = spec["smoke"]
    # Scope the B11 callbacks to these calls. Keep B10's training sequence,
    # optimizer, EMA, resume state and the official evaluator unchanged.
    with (
        patch.object(b10, "restore", restore_resume),
        patch.object(b10, "epoch_metrics", log_epoch),
    ):
        history = b10.fit(model, folder, smoke, stage, progress, spec)
    check(
        len(history) == spec["epochs"]
        and all(
            x["steps"] == (1 if smoke else 361)
            and not x["non_finite_skips"]
            and np.isfinite(x["means"]).all()
            for x in history
        ),
        "Incomplete training",
    )
    gc.collect()
    torch.cuda.empty_cache()
    if smoke:
        stage.set_description("Mini-eval")
        peak = mini_eval(model)
        stage.update()
        check(max(peak, history[0]["peak"]) < 10, "Smoke VRAM limit")
    else:
        with patch.object(shared, "load_adapter", load_checkpoint):
            peak = shared.assess(
                model,
                folder,
                False,
                stage,
                progress,
                history,
                spec,
                registry_args=["--registry", REGISTRY, "--mvtec-registry", ARCHIVE],
            )
        check(
            (folder / "audit_report.md").read_text().count("42/42 |") == 3,
            "Audit row count",
        )
        diagnostics = {}
        for tag in TAGS:
            stage.set_description(f"Sweep {tag}")
            diagnostics[tag] = sweep(model, folder, tag, spec, resume, progress)
            atomic(folder / "diagnostics.json", diagnostics)
            stage.update()
        r.precision_check()
    stats = {
        "params": model.count_trainable_parameters(),
        "train_peak": max(x["peak"] for x in history),
        "eval_peak": peak,
        "skips": sum(x["non_finite_skips"] for x in history),
        "oom": 0,
    }
    atomic(folder / "complete.json", stats)
    notice(model.arch, "PASS", stats)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.resume:
        parser.error("--resume requires --full")
    (ROOT / "logs").mkdir(exist_ok=True, parents=True)
    lock = (ROOT / "logs/.runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    r.PINS[HOME / "b2_upstream"] = UPSTREAM
    r.preflight(args.smoke)
    check(cfg.NEXTGEN_ROOT == REPO == r.bench.NEXTGEN_ROOT, "Mixed worktrees")
    root = ROOT / time.strftime("smoke_%Y%m%d_%H%M%S") if args.smoke else ROOT
    spec = run_protocol(args.smoke)
    if args.resume:
        check(json.loads((root / "protocol.json").read_text()) == spec, "Resume drift")
    else:
        root.mkdir(exist_ok=not args.smoke)
        check(
            all(
                p.name == "logs" or p.name.startswith("smoke_") for p in root.iterdir()
            ),
            "Previous run detected, use --full --resume",
        )
        atomic(root / "protocol.json", spec)
    notice("Output", root)
    with bar(total=len(COUNTS), position=0) as outer:
        for index, arch in enumerate(COUNTS, 1):
            outer.set_description(f"Run {index}/{len(COUNTS)} {arch}")
            folder = root / arch
            folder.mkdir(exist_ok=True)
            if args.resume and any(folder.glob("*_core")):
                check(
                    (folder / "checkpoints/resume_latest.pth").is_file(),
                    "Missing resume state",
                )

            def progress(job, arch=arch, index=index, **kw):
                atomic(
                    root / "progress.json",
                    kw | {"arch": arch, "index": index, "job": job},
                )

            cfg.seed_everything()
            r.strict_precision(torch.device("cuda"))
            model = AnchoredDetFolded(*load_frozen_clip(device="cuda"), arch).cuda()
            notice(arch, "parameters", model.count_trainable_parameters())
            with bar(total=2 if args.smoke else 44, position=1, leave=False) as stage:
                run_arm(model, folder, spec, args.resume, progress, stage)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            outer.update()
    atomic(
        root / "progress.json",
        {"job": "finished", "smoke": args.smoke, "architectures": list(COUNTS)},
    )
    notice("SMOKE PASS" if args.smoke else "FULL PASS", root)


if __name__ == "__main__":
    with split_spools():
        main()
