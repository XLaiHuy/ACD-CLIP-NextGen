"""B-1 three architectures. Default is validation only. --full is explicit."""
import argparse
import fcntl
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
from src.b1 import COUNTS as BUDGETS, phase
from src.b1_report import comparison
GIB = 2**30
FLAGS = list(bench.ABLATION_ARMS["A5_full"]) + ["--amp", "--amp_dtype", "bf16", "--num_workers", "2"]
FLAGS_HASH = hashlib.sha256(" ".join(FLAGS).encode()).hexdigest()
PINS = {
        REF: "444009bd6fa71df8ceacd5dfa2f04aa9be180949"}


def notice(*values):
    text = " ".join(map(str, values))
    print(text, flush=True)
    if sys.stderr.isatty():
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


def preflight(smoke):
    for repo, expected in PINS.items():
        git = ["git", "-C", str(repo)]
        sha = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
        check(sha == expected and not subprocess.check_output(git + ["status", "--porcelain"]),
              f"Unexpected checkout: {repo} {sha}")
        notice(repo.name, sha, "clean")
    check(cfg.PRIMARY_SEED == 0 and FLAGS_HASH == "f7b397f0c840ae93819fc8d12b3c1133969fa6e62ad0be4033bca3cac527dde4",
          f"v12 s0 training CLI drift: {FLAGS_HASH}")
    check(torch.cuda.is_available(), "No CUDA device")
    strict_precision(torch.device("cuda"))
    check(train.configure_cuda_precision is evaluate.configure_cuda_precision is strict_precision,
          "Precision override not installed")
    precision_check()
    arch = torch.cuda.get_arch_list()
    check("4060 Ti" in torch.cuda.get_device_name(), "Unexpected GPU")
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
            if smoke:
                break
            for field in (["image_path", "mask_path"] if row["label"] else ["image_path"]):
                p = data.DATA_PATH[name] / row[field]
                check(p.is_file() and p.stat().st_size > 0, f"Missing: {p}")
                with Image.open(p) as im:
                    im.verify()
            pos += int(row["label"])
        masks += pos
        if not smoke:
            notice(f"{name} images={n} masks={pos} missing=0")
    if not smoke:
        notice(f"DATA PASS {sum(COUNTS.values())}/12892 images + {masks} masks, missing=0")



def atomic(path, value):
    train._atomic_write_text(json.dumps(value, indent=2, allow_nan=False), path)


def bar(**kwargs):
    return tqdm(file=sys.stderr, disable=not sys.stderr.isatty(), dynamic_ncols=True,
                mininterval=0.5, **kwargs)


def progress(loader, **kw):
    class Steps(tqdm):
        def set_postfix(self, *args, **kwargs):
            # A nonfinite batch raises immediately in timed_step.
            kwargs.update(VRAM=f"{torch.cuda.memory_allocated()/GIB:.2f}G", skips=0)
            super().set_postfix(*args, **kwargs)

    return Steps(loader, total=kw.get("total",len(loader)), desc=kw["desc"], position=2,
                 file=sys.stderr, dynamic_ncols=True, leave=False, mininterval=.5,
                 disable=not sys.stderr.isatty(), unit="it")


def fit(out, arch, smoke, stage, update):
    ck = out / "checkpoints"
    resume = ck / "resume_latest.pth"
    epochs = 12 if smoke and arch=="arch3" and not resume.exists() else 20
    args = [str(REPO / "src/train.py"), "--dataset", "VisA", "--epochs", str(epochs),
            "--batch_size", "4", "--seed", str(cfg.PRIMARY_SEED), "--save_path", str(ck),
            "--arm_name", "A5_full_g2", "--n_groups", "2", "--max_steps_per_epoch",
            "1" if smoke else "0", "--b1", arch, *FLAGS]
    if resume.exists():
        args += ["--resume", str(resume)]
        if not smoke:
            stage.update(torch.load(resume, map_location="cpu", weights_only=False)["epoch"])
    atomic(out/"train_argv.json",args)
    original = train.train_one_step

    def timed_step(model, batch, source, optimizer, **kwargs):
        precision_check()
        check(kwargs["use_amp"] and kwargs["amp_dtype"] == torch.bfloat16, "Wrong precision")
        check(source=="VisA" and model.n_groups == 2 and not model.use_peer_centering, "Wrong core")
        stats = original(model, batch, source, optimizer, **kwargs)
        check(not stats["skipped_nonfinite"] and math.isfinite(stats["task_loss"]), "Nonfinite step")
        if model.b1_phase == "private":
            check(all(p.grad is not None for p in model.private.parameters()), "Missing spatial grad")
        return stats

    with patch.object(sys, "argv", args), patch.object(train, "train_one_step", timed_step), \
            patch.object(train, "tqdm", progress), (out / "epoch.log").open("a") as file:
        def emit(text):
            print(text, file=file, flush=True)
            if isinstance(text, str) and text.startswith('{"epoch":'):
                row = json.loads(text)
                stage.update()
                update("train", row["epoch"])
                notice(f"{arch} E{row['epoch']} {row['b1_phase']} loss={row['mean_task_loss']:.5f} "
                       f"seg={row['mean_loss_seg']:.5f} det={row['mean_loss_det']:.5f} "
                       f"skips={row['non_finite_skips']} VRAM={row['peak_allocated_bytes']/GIB:.3f}G")
        with patch.object(train, "print", emit, create=True):
            check(train.main() == 0, "Trainer failed")
    if epochs == 12:
        check(resume.is_file(), "Missing E12 restart state")
        notice("Arch-3 smoke: reloading E12 before E13")
        return fit(out, arch, smoke, stage, update)
    h = json.loads((ck/"train_history.json").read_text())
    steps = 1 if smoke else math.ceil(COUNTS["VisA"]/4)
    check(len(h)==20 and all(r["steps"]==steps and r["non_finite_skips"]==0 and
          r["epoch"]==i and r["b1_phase"]==phase(arch,i) for i,r in enumerate(h,1)), "Incomplete training")
    return h


def mini(name, img_size):
    for cls, ds in data.iter_test_datasets_by_class(name, img_size):
        ds.meta = [r for i in (0, 1) for r in [row for row in ds.meta if row["label"] == i][:2]]
        yield cls, ds
        return


def eval_arm(folder, ck, name, arm, smoke):
    cmd = ["--runs_path", folder / (name+".pending"), "eval", "--run_id", f"{folder.name}_{name}_cls_only",
           "--checkpoint", ck, "--arm_name", arm, "--source_dataset", "VisA", "--target_dataset", name,
           "--scope", "CROSS_INDUSTRIAL_DEV" if name == "MVTec" else "LOCKED_TARGET_EVAL",
           "--batch_size", "4", "--num_workers", "0" if smoke else "2", "--eval_amp",
           "--eval_amp_dtype", "bf16", "--skip_holdout_cohorts", "--predictions_dir", folder / "predictions",
           "--eval_decoder_mode", "domain_acd", "--also_eval_domain_agnostic",
           "--also_emit_hybrid", "--also_emit_industrial"]
    if arm == "posthoc_peer":
        cmd += ["--override_peer_centering", "--override_peer_mode", "q25_norm_gate"]
    argv = list(map(str, cmd))
    with patch.object(sys, "argv", [bench.__file__, *argv]), (folder / "eval.log").open("a") as log, \
            contextlib.redirect_stdout(log), patch.object(evaluate, "tqdm", progress):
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
    lines = ["# B-1 s0 — E20 primary, E12 diagnostic; AUROC / AP (%)"]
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
                      r["metrics"]["n_images"] == (4 if smoke else COUNTS[ds]), "Bad benchmark record")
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
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    smoke = args.smoke
    lock = (HOME/".b1.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    preflight(smoke)
    root = HOME / ("smoke_b1_"+time.strftime("%Y%m%d_%H%M%S") if smoke else "outputs_b1_3archs_s0")
    protocol = dict(smoke=smoke, source="VisA", seed=cfg.PRIMARY_SEED, batch=4, epochs=20,
                    precision="BF16", tf32=False, flags=FLAGS_HASH, params=BUDGETS,
                    runner=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    code=train._src_code_sha256(), torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name(), clip=cfg.CLIP_SHA256,
                    manifests={n:hashlib.sha256(data.resolve_manifest_path(n).read_bytes()).hexdigest()
                               for n in COUNTS})
    if args.resume and (smoke or not root.is_dir()):
        parser.error("--resume requires an existing full run")
    root.mkdir(exist_ok=args.resume)
    if args.resume:
        check(not smoke and json.loads((root/"protocol.json").read_text())==protocol, "Resume mismatch")
    else:
        atomic(root/"protocol.json",protocol)
    notice("Output", root)
    targets = ["MVTec"] if smoke else ["MVTec", *cfg.MEDICAL_6_LOCKED_TEST]
    names = {"arch3":"B-1*", "arch1":"DualEvidence", "arch2":"OrthoSpatial"}
    with bar(total=3, desc="Architectures", position=0) as overall:
        for idx,arch in enumerate(BUDGETS,1):
            out = root/arch
            out.mkdir(exist_ok=True)
            overall.set_description(f"Arch {idx}/3 {names[arch]}")
            def update(job, epoch, **kw):
                atomic(root/"progress.json",dict(arch=arch, index=idx, job=job,epoch=epoch,**kw))
            update("starting",0)
            if (out/"complete.json").exists():
                overall.update()
                continue
            started = time.monotonic()
            folders = {}
            with bar(total=20+4*len(targets), desc="Epoch / Eval",position=1,leave=False) as stage:
                h = fit(out,arch,smoke,stage,update)
                gc.collect()
                torch.cuda.empty_cache()
                gpu = dict(train_peak=max(r["peak_allocated_bytes"] for r in h)/GIB,
                           train_reserved=max(r["peak_reserved_bytes"] for r in h)/GIB,
                           phase_gib={str(i):h[i-1]["peak_allocated_bytes"]/GIB for i in (12,13,20)})
                notice(arch, gpu)
                torch.cuda.reset_peak_memory_stats()
                with contextlib.ExitStack() as stack:
                    if smoke:
                        stack.enter_context(patch.object(evaluate,"iter_test_datasets_by_class",mini))
                    for epoch in (12,20):
                        ck = out/"checkpoints"/f"adapter_e{epoch:02}.pth"
                        for arm in ARMS:
                            folder = out/f"e{epoch:02}_{arm}"
                            folders[epoch,arm] = folder
                            (folder/"checkpoints").mkdir(parents=True,exist_ok=True)
                            atomic(folder/"checkpoints/train_history.json",h[:epoch])
                            records = []
                            for name in targets:
                                stage.set_description(f"Eval E{epoch} {arm} {name}")
                                saved = folder/(name+".verified.json")
                                if not saved.exists():
                                    scratch()
                                    pending = folder/(name+".pending")
                                    pending.unlink(missing_ok=True)
                                    eval_arm(folder,ck,name,arm,smoke)
                                    rows = list(map(json.loads,pending.read_text().splitlines()))
                                    check(len(rows)==6 and all(r["status"]=="COMPLETED" for r in rows), "Partial evaluation")
                                    atomic(saved,rows)
                                    pending.unlink()
                                records.extend(json.loads(saved.read_text()))
                                train._atomic_write_text("".join(json.dumps(r)+"\n" for r in records),folder/"runs.jsonl")
                                stage.update()
                                update("eval",epoch,arm=arm,dataset=name)
            summarize(out,folders,targets,smoke)
            gpu.update(eval_peak=torch.cuda.max_memory_allocated()/GIB,
                       eval_reserved=torch.cuda.max_memory_reserved()/GIB,
                       seconds=time.monotonic()-started, skips=sum(r["non_finite_skips"] for r in h),
                       oom=torch.cuda.memory_stats()["num_ooms"],params=BUDGETS[arch])
            check(not gpu["oom"] and not gpu["skips"],"OOM or nonfinite skip")
            atomic(out/"complete.json",gpu)
            notice(arch,"PASS",gpu)
            update("complete",20)
            overall.update()
    comparison(root, HOME, BUDGETS, smoke)
    atomic(root/"progress.json",dict(job="finished",smoke=smoke,architectures=list(BUDGETS)))
    notice("SMOKE PASS" if smoke else "FULL PASS", root)


if __name__ == "__main__":
    main()
