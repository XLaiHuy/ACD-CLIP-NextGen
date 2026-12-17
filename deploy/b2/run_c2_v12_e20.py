"""C2: frozen v12 recipe. Default is validation only. --full is explicit."""
import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

import torch
from PIL import Image
from tqdm import tqdm

HOME = Path(__file__).resolve().parent
REPO = HOME / "nextgen_acd_clip"
REF = HOME / "ACD-CLIP-Plus"
sys.path.insert(0, str(REPO / "skills/zsad-benchmark/scripts"))
from src import config as cfg


def strict_precision(device):
    if device.type != "cuda" or not cfg.native_bf16_supported(device):
        raise RuntimeError("A native BF16 GPU is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


# The pinned trainer/evaluator import this function by value, so set it first.
cfg.configure_cuda_precision = strict_precision
from src import data, train, evaluate
from src.clip_backbone import verify_clip_sha256
import run_benchmark as bench

COUNTS = {"VisA": 2162, "MVTec": 1725, "Brain": 3715, "Liver": 1493,
          "Retina": 1805, "Colon_clinicDB": 612, "Colon_colonDB": 380, "Colon_Kvasir": 1000}
ARMS = ("core", "posthoc_peer")
PARAMS = 2_613_146
GIB = 2**30
FLAGS = list(bench.ABLATION_ARMS["A5_full"]) + ["--amp", "--amp_dtype", "bf16", "--num_workers", "2"]
FLAGS_HASH = hashlib.sha256(" ".join(FLAGS).encode()).hexdigest()
PINS = {REPO: "b122c7e61208f3239256c5b99e70b1242416d3f6",
        REF: "444009bd6fa71df8ceacd5dfa2f04aa9be180949"}


def notice(*values):
    text = " ".join(map(str, values))
    print(text, flush=True)
    tqdm.write(text, file=sys.stderr)


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def scratch():
    free = shutil.disk_usage("/tmp").free / GIB
    check(free >= 17.5, f"Insufficient /tmp: {free:.2f} GiB")
    return free


def precision_check():
    check(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,
          "TF32 was enabled")


def preflight():
    for repo, expected in PINS.items():
        git = ["git", "-C", str(repo)]
        sha = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
        check(sha == expected and not subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=no"]),
              f"Unexpected checkout: {repo} {sha}")
        notice(repo.name, sha, "tracked files clean")
    check(cfg.PRIMARY_SEED == 0 and FLAGS_HASH == "f7b397f0c840ae93819fc8d12b3c1133969fa6e62ad0be4033bca3cac527dde4",
          f"v12 s0 training CLI drift: {FLAGS_HASH}")
    check(FLAGS.count("--lr_gamma")==1 and FLAGS[FLAGS.index("--lr_gamma")+1]=="0.85", "gamma drift")
    FLAGS[FLAGS.index("--lr_gamma")+1]="0.90"
    check(torch.cuda.is_available(), "No CUDA device")
    strict_precision(torch.device("cuda"))
    check(train.configure_cuda_precision is evaluate.configure_cuda_precision is strict_precision,
          "Precision override not installed")
    precision_check()
    arch = torch.cuda.get_arch_list()
    check("sm_120" in arch, f"Missing Blackwell kernels: {arch}")
    x = torch.ones((512, 512), device="cuda", dtype=torch.bfloat16)
    y = x @ x
    check(y.dtype == torch.bfloat16 and bool((y == 512).all()), "BF16 GEMM failure")
    notice("torch", torch.__version__, "GPU", torch.cuda.get_device_name(), "capability",
          torch.cuda.get_device_capability(), "BF16 GEMM", y[0, 0].item(), "TF32 OFF", arch)
    notice(f"Work free {shutil.disk_usage(HOME).free/GIB:.2f} GiB /tmp free {scratch():.2f} GiB")
    verify_clip_sha256(cfg.CLIP_CKPT_PATH)
    notice("CLIP SHA256", cfg.CLIP_SHA256)
    masks = 0
    for name, n in COUNTS.items():
        rows = data.load_manifest(name)
        check(len(rows) == n, f"{name} count {len(rows)} != {n}")
        data.assert_dataset_non_placeholder(name, rows)
        pos = 0
        for row in rows:
            for field in (["image_path", "mask_path"] if row["label"] else ["image_path"]):
                p = data.DATA_PATH[name] / row[field]
                check(p.is_file() and p.stat().st_size > 0, f"Missing: {p}")
                with Image.open(p) as im:
                    im.verify()
            pos += int(row["label"])
        masks += pos
        notice(f"{name} images={n} masks={pos} missing=0")
    notice(f"DATA PASS {sum(COUNTS.values())}/12892 images + {masks} masks, missing=0")


def progress(loader, **kw):
    # The original epoch loop breaks before tqdm advances its last step in smoke mode.
    class Steps(tqdm):
        def __iter__(self):
            for item in self.iterable:
                yield item
                self.update()

        def set_postfix(self, *args, **kwargs):
            super().set_postfix(*args, **kwargs)
            if self.total == 1 and self.n == 0:
                self.update()

    kw.update(file=sys.stderr, dynamic_ncols=True, mininterval=.5, miniters=1,
              bar_format="{desc} {n_fmt}/{total_fmt} |{bar}| {elapsed} ETA {remaining} {rate_noinv_fmt}{postfix}")
    return Steps(loader, **kw)


def fit(out, smoke, use_gc):
    epochs = 1 if smoke else 20
    ck = out / "checkpoints"
    args = [str(REPO / "src/train.py"), "--dataset", "VisA", "--epochs", str(epochs),
            "--batch_size", "4", "--seed", str(cfg.PRIMARY_SEED), "--save_path", str(ck),
            "--arm_name", "A5_full_g2", "--n_groups", "2", "--max_steps_per_epoch",
            "1" if smoke else "0", *FLAGS]
    if use_gc:
        args.append("--grad_checkpointing")
    ref=json.loads((HOME/"outputs_b05_v12_e20_s0/train_argv.json").read_text())
    ref[ref.index("--lr_gamma")+1]="0.90"
    ref[ref.index("--save_path")+1]=str(ck)
    check(args==ref,"C2 CLI mismatch")
    (out / "train_argv.json").write_text(json.dumps(args, indent=2))
    original = train.train_one_step
    timings = []

    def timed_step(model, batch, source, optimizer, **kwargs):
        if not timings:
            # E1–3 temporarily freeze the prompt; count the complete adapter budget separately.
            count = model.parameter_breakdown()["total_trainable"]
            check(count == PARAMS and model.n_groups == 2 and not model.use_peer_centering, "Wrong architecture")
            check(isinstance(optimizer, torch.optim.AdamW) and source == "VisA", "Wrong optimizer/source")
            check(kwargs["use_amp"] and kwargs["amp_dtype"] == torch.bfloat16, "Wrong precision")
            precision_check()
            notice(f"CleanCore N=2 budget={count} active_E1={model.count_trainable_parameters()} "
                  f"AdamW BF16 TF32 OFF checkpointing={use_gc}")
        t = time.perf_counter()
        stats = original(model, batch, source, optimizer, **kwargs)
        if smoke:
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - t)
        return stats

    torch.cuda.reset_peak_memory_stats()
    with patch.object(sys, "argv", args), patch.object(train, "train_one_step", timed_step), \
            patch.object(train, "tqdm", progress), (out / "epoch.log").open("w") as file:
        # Suppress the trainer's long per-epoch JSON dumps; retain them on disk.
        def emit(text):
            print(text, file=file, flush=True)
            if isinstance(text, str) and text.startswith('{"epoch":'):
                row = json.loads(text)
                notice(f"Epoch {row['epoch']} loss={row['mean_task_loss']:.5f} "
                      f"steps={row['steps']} skips={row['non_finite_skips']} seconds={row['elapsed_sec']:.1f}")
        with patch.object(train, "print", emit, create=True):
            check(train.main() == 0, "Trainer failed")
    precision_check()
    h = json.loads((ck / "train_history.json").read_text())
    steps = 1 if smoke else math.ceil(COUNTS["VisA"]/4)
    check(len(h) == epochs and len(timings) == epochs * steps and
          all(r["steps"] + r["non_finite_skips"] == steps for r in h), "Incomplete training")
    notice(f"Train peak allocated={torch.cuda.max_memory_allocated()/GIB:.3f} GiB "
          f"reserved={torch.cuda.max_memory_reserved()/GIB:.3f} GiB median step={statistics.median(timings):.4f}s")
    return h


def mini(name, img_size):
    for cls, ds in data.iter_test_datasets_by_class(name, img_size):
        ds.meta = [next(r for r in ds.meta if r["label"] == i) for i in (0, 1)]
        yield cls, ds


def eval_arm(folder, ck, name, arm, smoke):
    cmd = ["--runs_path", folder / "runs.jsonl", "eval", "--run_id", f"{folder.name}_{name}_cls_only",
           "--checkpoint", ck, "--arm_name", arm, "--source_dataset", "VisA", "--target_dataset", name,
           "--scope", "CROSS_INDUSTRIAL_DEV" if name == "MVTec" else "LOCKED_TARGET_EVAL",
           "--batch_size", "8", "--num_workers", "0" if smoke else "2", "--eval_amp",
           "--eval_amp_dtype", "bf16", "--skip_holdout_cohorts", "--predictions_dir", folder / "predictions",
           "--eval_decoder_mode", "domain_acd", "--also_eval_domain_agnostic",
           "--also_emit_hybrid", "--also_emit_industrial"]
    if arm == "posthoc_peer":
        cmd += ["--override_peer_centering", "--override_peer_mode", "q25_norm_gate"]
    argv = list(map(str, cmd))
    with patch.object(sys, "argv", [bench.__file__, *argv]), (folder / "eval.log").open("a") as log, \
            contextlib.redirect_stdout(log), patch.object(evaluate, "tqdm", None):
        check(bench.cmd_eval(bench.build_parser().parse_args(argv)) == 0, f"Eval failed {name}")
    precision_check()
    gc.collect()
    torch.cuda.empty_cache()


def summarize(out, folders, targets, smoke):
    report = out / "audit_report.md"
    with (out / "audit.log").open("w") as f:
        subprocess.run([sys.executable, REPO / "skills/zsad-results-auditor/scripts/audit_runs.py",
                        "--run-dir", out, "--out", report], stdout=f, check=True)
    passed = report.read_text().count("**PASS**") == len(folders)
    lines = ["# C2 v12 s0 — E20 primary, E12 diagnostic; AUROC / AP (%)"]
    if smoke:
        lines += ["SMOKE ONLY — MVTec subset. Dataset completeness WARN expected."]
    elif not passed:
        lines += ["INCONCLUSIVE / NEEDS_FIX — inspect audit_report.md"]
    for ag in (False, True):
        lines += ["", "## " + ("Domain-agnostic" if ag else "Domain ACD"),
                  "| Arm | MVTec pixel | Medical-6 pixel | Retina pixel | Med-3 hybrid |",
                  "|---|---|---|---|---|"]
        for (epoch, arm), folder in folders.items():
            rows = list(map(json.loads, (folder / "runs.jsonl").read_text().splitlines()))
            check(len(rows) == 6*len(targets), "Wrong row count")
            d = {}
            for r in rows:
                ds = r["target_dataset"]
                check(r["status"] == "COMPLETED" and r["epoch"] == epoch and r["seed"] == 0 and
                      r["pixel_stride"] == 1 and r["metric_thresholds"] is None and
                      r["evaluator_mode"] == "benchmark_exact" and r["source_dataset"] == "VisA" and
                      Path(r["checkpoint_path"]) == out / "checkpoints" / f"adapter_e{epoch:02}.pth" and
                      Path(r["predictions_path"]).is_file() and
                      r["metrics"]["n_images"] == (30 if smoke else COUNTS[ds]), "Bad benchmark record")
                metrics = r["metrics"]
                check(metrics["use_peer_centering"] == (arm == "posthoc_peer") and
                      (arm == "core" or metrics["peer_mode"] == "q25_norm_gate"), "Incorrect peer mode")
                if ("domain_agnostic" in r["run_id"]) == ag:
                    expected = "stationary_multiscale" if ag else ("fixed_7x7" if ds == "MVTec" else "fixed_9x9")
                    check(metrics["decoder_mode"] == expected, "Incorrect decoder")
                    d[ds, r["score_rule"]] = r["metrics"]
            check(set(d) == {(n, s) for n in targets for s in ("cls_only", "hybrid", "industrial")}, "Missing result")

            def pair(names, kind="pixel"):
                if smoke and names != ["MVTec"]:
                    return "—"
                rule = "cls_only" if kind == "pixel" else "hybrid"
                return " / ".join(f"{statistics.mean(d[n, rule][kind+'_'+k] for n in names):.6f}"
                                  for k in ("auroc", "ap"))
            lines.append(f"| E{epoch} {arm} | {pair(['MVTec'])} | {pair(cfg.MEDICAL_6_LOCKED_TEST)} | "
                         f"{pair(['Retina'])} | {pair(cfg.MEDICAL_3_IMAGE_TEST, 'image')} |")
    (out / "comparison.md").write_text("\n".join(lines)+"\n")
    notice("Rows verified:", 6 * len(targets) * len(folders), "audit:", "PASS" if passed else "WARN")
    check(smoke or passed, "Audit WARN; inspect reports")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--grad_checkpointing", action="store_true")
    args = parser.parse_args()
    preflight()
    if not (args.full or args.smoke):
        return
    smoke = args.smoke
    out = HOME / ("smoke_" + time.strftime("%Y%m%d_%H%M%S") if smoke else "outputs_c2_v12_e20_s0")
    out.mkdir(exist_ok=False)
    notice("Output:", out)
    (out / "protocol.json").write_text(json.dumps(dict(
        smoke=smoke, primary_epoch=20, diagnostic_epoch=12, source="VisA", seed=cfg.PRIMARY_SEED,
        adapter_params=PARAMS, precision="bf16", tf32=False, grad_checkpointing=args.grad_checkpointing,
        torch=torch.__version__, gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
        commits={p.name: sha for p, sha in PINS.items()}, lr_gamma=0.90, flags_sha256=hashlib.sha256(" ".join(FLAGS).encode()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        manifest_sha256={n: hashlib.sha256(data.resolve_manifest_path(n).read_bytes()).hexdigest() for n in COUNTS}
    ), indent=2))
    h = fit(out, smoke, args.grad_checkpointing)
    check(all(row["non_finite_skips"]==0 for row in h),"nonfinite skips")
    gc.collect()
    torch.cuda.empty_cache()
    epochs = (1,) if smoke else (12, 20)
    targets = ["MVTec"] if smoke else ["MVTec", *cfg.MEDICAL_6_LOCKED_TEST]
    folders = {}
    with contextlib.ExitStack() as stack:
        if smoke:
            stack.enter_context(patch.object(evaluate, "iter_test_datasets_by_class", mini))
        bar = stack.enter_context(tqdm(total=len(targets)*len(epochs), desc="Eval", dynamic_ncols=True,
                                      bar_format="{desc} {n_fmt}/{total_fmt} |{bar}| {elapsed} ETA {remaining}"))
        for epoch in epochs:
            ck = out / "checkpoints" / f"adapter_e{epoch:02}.pth"
            check(ck.is_file(), f"Missing {ck}")
            for arm in ARMS:
                folder = out / f"e{epoch:02}_{arm}"
                folders[epoch, arm] = folder
                (folder / "checkpoints").mkdir(parents=True)
                # The stock auditor reads nonfinite_skips; the trainer emits non_finite_skips.
                audit_h = [dict(row, nonfinite_skips=row["non_finite_skips"]) for row in h[:epoch]]
                (folder / "checkpoints/train_history.json").write_text(json.dumps(audit_h, indent=2))
            for name in targets:
                scratch()
                for arm in ARMS:
                    bar.set_description_str(f"Eval E{epoch} {name} {arm}")
                    started = time.perf_counter()
                    eval_arm(folders[epoch, arm], ck, name, arm, smoke)
                    notice(f"E{epoch} {name} {arm} {time.perf_counter()-started:.2f}s "
                          f"peak={torch.cuda.max_memory_allocated()/GIB:.3f} GiB")
                bar.update()
    summarize(out, folders, targets, smoke)
    check(not any(r["non_finite_skips"] for r in h), "Nonfinite skips detected")
    notice("SMOKE PASS" if smoke else "C2 PASS", out)


if __name__ == "__main__":
    main()
