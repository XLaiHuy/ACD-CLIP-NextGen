"""B5 on ai1. Use run_b5_ablation.sh --smoke or --full [--resume]."""
import argparse
import fcntl
import gc
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from deploy import run_b4_ablation as shared
from deploy.run_b4_ablation import HOME, REPO, atomic, bar, cfg, check, data, notice, r, train
from src.b3_asymmetric_folded import TAGS, load_adapter
from src.b5_text_protected_folded import COUNTS, NORMAL_WEIGHT, TextProtectedFolded
from src.clip_backbone import load_frozen_clip
from src.scenario_b import UPSTREAM

REGISTRY = HOME / "code/audit/published_reference_registry.csv"
ARCHIVE = REPO / "references/published_reference_registry.csv"
AUDITOR = REPO / "skills/zsad-results-auditor/scripts/audit_runs.py"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol(smoke):
    paths = [Path(__file__), Path(shared.__file__), Path(r.__file__), AUDITOR, REGISTRY, ARCHIVE,
             *[data.resolve_manifest_path(n) for n in r.COUNTS]]
    return dict(
        source="VisA", seed=cfg.PRIMARY_SEED, epochs=1 if smoke else 20,
        batch=6, optimizer="Adam", gamma=.90, text_lr=.0005, image_lr=.001,
        lambda_norm_sem=NORMAL_WEIGHT, ema_decay=.995, ema_start=8, params=COUNTS,
        detection={"B5-1": "R1, unit scale, fully coupled",
                   "B5-2": "B-B, unit initial scale, text detached only at all epochs"},
        evaluator="benchmark_exact", pixel_stride=1, thresholds=None, arm="core",
        precision="bf16", tf32=False, upstream=UPSTREAM, smoke=smoke,
        code=train._src_code_sha256(), clip=cfg.CLIP_SHA256, torch=str(torch.__version__),
        hashes={str(p): digest(p) for p in paths},
    )


def epoch_metrics(model, entry):
    seg, det, normal = entry["means"][1:]
    s12, s24 = model.scales()
    entry.update(seg=seg, det=det, n_raw=normal, scale_12=s12, scale_24=s24)


@torch.no_grad()
def mini_eval(model):
    model.eval()
    with patch.object(r.evaluate, "iter_test_datasets_by_class", r.mini), \
            patch.object(r.evaluate, "tqdm", r.progress):
        out = r.evaluate.evaluate_dataset(
            model, "MVTec", batch_size=4, score_rule="hybrid", metric_thresholds=None,
            pixel_stride=1, amp=True, amp_dtype="bf16", skip_holdout_cohorts=True,
            eval_decoder_mode="domain_acd", also_eval_domain_agnostic=True,
            override_peer_centering=False)
    for metrics in (out, out["domain_agnostic"]):
        check(metrics["n_images"] == 4 and metrics["evaluator_mode"] == "benchmark_exact"
              and np.isfinite([metrics[k] for k in ("pixel_auroc", "pixel_ap", "image_auroc", "image_ap")]).all(),
              "Mini-eval failed")
    r.precision_check()
    return out["peak_allocated_bytes"] / shared.GIB


@torch.no_grad()
def brain_drift(model):
    ds = data.get_stratified_minibatch("Brain", 150, 150, 0)
    names, count = [], 0
    total = torch.zeros(2, dtype=torch.float64, device="cuda")
    for b in bar(iterable=torch.utils.data.DataLoader(ds, batch_size=4), desc="Brain drift",
                 position=2, leave=False):
        names.extend(b["file_name"])
        mask = torch.nn.functional.adaptive_max_pool2d(b["mask"].float().cuda(), 37).flatten(1) == 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            grids, refs, _ = model.visual(b["image"].cuda(), True)
        for i, (g, ref) in enumerate(zip(grids, refs)):
            drift = 1 - torch.nn.functional.cosine_similarity(g.float(), ref.float(), dim=-1)
            total[i] += drift[mask].double().sum()
        count += int(mask.sum())
    ids = hashlib.sha256("\n".join(names).encode()).hexdigest()
    check(len(names) == 300 and ids.startswith("672a5d6c21e610ce") and count == 399057,
          "Brain drift subset changed")
    return dict(n=len(names), ids_sha256=ids, patches=count, drift=(total/count).tolist())


def readouts(folder):
    """Recompute all three image scores without exporting prediction arrays."""
    result = {}
    rows = list(map(json.loads, (folder / "runs.jsonl").read_text().splitlines()))
    for row in rows:
        d = row["target_dataset"]
        if row["score_rule"] != "hybrid" or d not in cfg.MEDICAL_3_IMAGE_TEST:
            continue
        mode = "agnostic" if "domain_agnostic" in row["run_id"] else "acd"
        with np.load(row["predictions_path"]) as z:
            y, det, pmax = z["labels"], z["det_scores"], z["pmax_scores"]
        check(len(y) == r.COUNTS[d], "Image count mismatch")
        scores = {"Hybrid": (det+pmax)/2, "Pmax": pmax, "Det": det}
        pairs = {k: [100*roc_auc_score(y,v), 100*average_precision_score(y,v)] for k,v in scores.items()}
        check(np.allclose(pairs["Hybrid"], [row["metrics"][k] for k in ("image_auroc","image_ap")],
                          rtol=0, atol=.0001), "Hybrid parity failed")
        result.setdefault(mode, {})[d] = pairs
    check(len(result) == 2 and all(len(ds) == 3 for ds in result.values()), "Incomplete readouts")
    return result


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    smoke = args.smoke
    lock = (HOME / ".b5_ablation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    r.PINS[HOME / "b2_upstream"] = UPSTREAM
    r.preflight(smoke)
    root = HOME / ("smoke_b5_" + time.strftime("%Y%m%d_%H%M%S") if smoke else "outputs_b5_s0")
    spec = protocol(smoke)
    if args.resume:
        check(not smoke and json.loads((root/"protocol.json").read_text()) == spec, "Resume drift")
    else:
        root.mkdir(exist_ok=False)
        atomic(root/"protocol.json", spec)
    notice("Output", root)
    with bar(total=len(COUNTS), position=0) as outer:
        for index, arch in enumerate(COUNTS, 1):
            outer.set_description(f"Run {index}/2 {arch}")
            folder = root / arch
            folder.mkdir(exist_ok=True)
            if args.resume and any(folder.glob("*_core")):
                check((folder/"checkpoints/resume_latest.pth").is_file(), "Missing resume state")

            def progress(job, **kw):
                atomic(root/"progress.json", dict(arch=arch, index=index, job=job, **kw))

            cfg.seed_everything()
            r.strict_precision(torch.device("cuda"))
            model = TextProtectedFolded(*load_frozen_clip(device="cuda"), arch).cuda()
            notice(arch, "parameters", model.count_trainable_parameters())
            with bar(total=2 if smoke else 44, position=1, leave=False) as stage:
                history = shared.fit(model, folder, smoke, stage, progress, spec,
                                     epoch_metrics=epoch_metrics)
                check(len(history) == spec["epochs"] and all(
                    x["steps"] == (1 if smoke else 361) and not x["non_finite_skips"]
                    and np.isfinite(x["means"]).all() for x in history), "Incomplete training")
                gc.collect()
                torch.cuda.empty_cache()
                if smoke:
                    stage.set_description("Mini-eval")
                    peak = mini_eval(model)
                    stage.update()
                else:
                    peak = shared.assess(model, folder, False, stage, progress, history, spec,
                                         registry_args=["--registry", REGISTRY, "--mvtec-registry", ARCHIVE])
                    check((folder/"audit_report.md").read_text().count("42/42 |") == 3, "Audit row count")
                    diagnostics = {}
                    for tag in TAGS:
                        stage.set_description(f"{tag} drift")
                        progress("drift", checkpoint=tag)
                        payload = shared.read(folder/"checkpoints"/f"adapter_{tag}.pth")
                        load_adapter(model, payload, spec, tag)
                        model.eval()
                        diagnostics[tag] = dict(brain=brain_drift(model),
                                                images=readouts(folder/(tag+"_core")),
                                                scales=model.scales())
                        atomic(folder/"diagnostics.json", diagnostics)
                        stage.update()
                    r.precision_check()
            stats = dict(params=model.count_trainable_parameters(), train_peak=max(x["peak"] for x in history),
                         eval_peak=peak, skips=sum(x["non_finite_skips"] for x in history), oom=0)
            atomic(folder/"complete.json", stats)
            notice(arch, "PASS", stats)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            outer.update()
    atomic(root/"progress.json", dict(job="finished", smoke=smoke, architectures=list(COUNTS)))
    notice("SMOKE PASS" if smoke else "FULL PASS", root)


if __name__ == "__main__":
    main()
