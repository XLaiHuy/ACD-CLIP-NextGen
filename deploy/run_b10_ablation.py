"""Run B10 on ai1 with --smoke, --phase0 or --full [--resume]."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from deploy import (
    run_b4_ablation as shared,
    run_b6_ablation as b6,
    run_b7_ablation as b7,
)
from deploy.run_b4_ablation import (
    HOME,
    REPO,
    GIB,
    atomic,
    bar,
    cfg,
    check,
    data,
    notice,
    r,
    train,
)
from deploy.run_b5_ablation import (
    brain_drift,
    epoch_metrics,
    readouts,
    mini_eval,
    protocol,
)
from deploy.run_b6_ablation import REGISTRY, ARCHIVE, split_spools
from src.b3_asymmetric_folded import TAGS, load_adapter
from deploy.run_b8_ablation import pixel_loss
from deploy.run_b9_ablation import decode, distributions, exact_metrics, pair
from src.b9_precision_aligned import (
    AUX_WEIGHT,
    NORMAL_WEIGHT,
    TAU_UNIT,
    PrecisionAlignedFolded,
    precision_weights,
    stage_sds,
)
from src.b10_bounded_decoupled import (
    COUNTS,
    BoundedDecoupledFolded,
    SCALE_MIN,
    SCALE_MAX,
)
from src.clip_backbone import load_frozen_clip
from src.scenario_b import UPSTREAM, restore, weights, update_ema


PHASE0 = {
    "B9-A": ("e12", "d812405012b2b2cd35597728e8fdbffed09175fb1f73a8454ad8342251eacbec"),
}
REFERENCE_RUNS_SHA = "64053755ba59270c4cbcb171c50c55352f279d3e90333432f59e2da1e52b332c"
RULES = ("F0", "G2", "IVW-G2-Std-p1", "BIVW-Std-p2", "BIVW-G2-Std-p2")
ROOT = HOME / "outputs_b10_s0"


@torch.no_grad()
def run_ds(m, name, folder, tag, pool):
    dev = torch.device("cuda")
    arm = m.arch
    dsinfo = dict(arm=arm, tag=tag, ds=name)
    bench = [
        x
        for x in map(
            json.loads,
            (folder / (tag + "_core") / "runs.jsonl").read_text().splitlines(),
        )
        if x["target_dataset"] == name
    ]
    assert len(bench) == 6 and all(
        x["evaluator_mode"] == "benchmark_exact"
        and x["pixel_stride"] == 1
        and x["metric_thresholds"] is None
        and x["metrics"]["eval_batch_size"] == 4
        and x["status"] == "COMPLETED"
        for x in bench
    )
    m.precache_dataset_prototypes(name, dev, data.CLASS_NAMES[name])
    N = r.COUNTS[name]
    ids = []
    masks = np.empty((N, 518 * 518), np.bool_)
    labels = []
    dets = []
    logits = []
    zs = []
    groups = []
    i = 0
    calls = 0
    for c, ds in data.iter_test_datasets_by_class(name, img_size=m.img_size):
        begin = i
        for b in torch.utils.data.DataLoader(
            ds, batch_size=4, num_workers=2, pin_memory=True, shuffle=False
        ):
            k = len(b["image"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                grids, _, seg = m.visual(b["image"].cuda(), False)
                text = torch.stack([m.cache[v] for v in b["class_name"]], 1)
                zs.append(torch.stack(m.stage_logits(seg, text), 1).cpu())
                raw = m.detection(grids, text, TAGS[tag])
                logits.append(raw.float().cpu())
                dets.append(raw.sigmoid().float().cpu())
            calls += 1
            ids.extend(b["file_name"])
            masks[i : i + k] = b["mask"].numpy().reshape(k, -1) > 0
            labels.extend(b["label"].tolist())
            i += k
        groups.append((begin, i))
    assert len(set(ids)) == N == i
    z = torch.cat(zs)
    del zs
    y = np.array(labels)
    det = torch.cat(dets).numpy().reshape(-1)
    assert z.shape == (N, 2, 2, 37, 37) and len(det) == N

    raw = torch.cat(logits).numpy().reshape(-1)
    w = {
        "p1": precision_weights(z, 1),
        "bounded": precision_weights(z, 2, True),
    }
    sd = (
        (z[:, :, 1].double() - z[:, :, 0].double())
        .transpose(0, 1)
        .flatten(1)
        .std(dim=1, unbiased=False)
    )
    ax = []
    for i in range(2):
        norms = {
            c: (v[1, :, 1].float() - v[0, :, 0].float()).norm().item()
            for c, v in m.cache.items()
        }
        ax.append(
            sum(norms[c] * (h - l) for c, (l, h) in zip(data.CLASS_NAMES[name], groups))
            / N
        )
    out = dict(
        **dsinfo,
        n=N,
        calls=calls,
        sd=sd.tolist(),
        ratio=float(sd[0] / sd[1]),
        axis=ax,
        ids=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        metrics={},
        forensics={},
        parity={},
    )
    z = z.cuda()
    w = {k: v.cuda() for k, v in w.items()}

    for mode in ["acd", "agnostic"]:
        domain = (
            ("Industrial" if name == "MVTec" else "Medical")
            if mode == "acd"
            else "agnostic"
        )
        result = {}
        pending = []

        def drain():
            rule, job = pending.pop(0)
            result[rule]["pixel"] = job.result()

        def score(x):
            return np.mean(
                [
                    exact_metrics(x[l:h].reshape(-1), masks[l:h].reshape(-1))
                    for l, h in groups
                ],
                axis=0,
            ).tolist()

        out["forensics"][mode] = {}
        for rule in RULES + ("S12", "S24"):
            while len(pending) >= 3:
                drain()
            x = np.empty(masks.shape, dtype=np.float32)
            for j in range(0, N, 32):
                chunk = z[j : j + 32]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    prob = decode(
                        m, chunk, domain, rule, {k: v[j : j + 32] for k, v in w.items()}
                    )
                x[j : j + len(chunk)] = (
                    prob.float().reshape(len(chunk), -1).cpu().numpy()
                )
            result[rule] = {}
            if name in cfg.MEDICAL_3_IMAGE_TEST:
                p = x.max(axis=1)
                result[rule].update(
                    Det=pair(y, det), Pmax=pair(y, p), Hybrid=pair(y, (p + det) * 0.5)
                )
                if rule in ("F0", "BIVW-G2-Std-p2"):
                    out["forensics"][mode][rule] = distributions(y, det, raw, p)
            pending.append((rule, pool.submit(score, x)))
            del x
        while pending:
            drain()
        ref = next(
            x["metrics"]
            for x in bench
            if x["score_rule"] == "hybrid"
            and ("domain_agnostic" in x["run_id"]) == (mode == "agnostic")
        )
        errors = {}
        for key, level in [("pixel", "pixel"), ("Hybrid", "image")]:
            if key in result["F0"]:
                errors[key] = [
                    v - ref[level + "_" + q]
                    for v, q in zip(result["F0"][key], ["auroc", "ap"])
                ]

        check(
            max(abs(e) for v in errors.values() for e in v) < 0.01,
            f"F0 mismatch {dsinfo} {mode} {errors}",
        )
        out["metrics"][mode] = result
        out["parity"][mode] = errors
    r.precision_check()
    return out


@torch.no_grad()
def sweep(model, folder, tag, dest, resume, progress):
    ck = folder / "checkpoints" / f"adapter_{tag}.pth"
    sha = hashlib.sha256(ck.read_bytes()).hexdigest()
    if model.arch in PHASE0:
        check(
            hashlib.sha256(
                (folder / (tag + "_core") / "runs.jsonl").read_bytes()
            ).hexdigest()
            == REFERENCE_RUNS_SHA,
            "Reference runs drift",
        )
        check((tag, sha) == PHASE0[model.arch], "Reference checkpoint drift")
    p = json.loads((folder.parent / "protocol.json").read_text())
    load_adapter(model, shared.read(ck), p, tag)
    model.eval()
    check(model.count_trainable_parameters() == 2_051_076, "Parameter count")
    dest.mkdir(parents=True, exist_ok=True)
    meta = dict(
        sha=sha,
        params=model.count_trainable_parameters(),
        scale=model.scales(),
        bias=model.calibration[:, 1].tolist(),
        correction_norm=model.axis.float().norm(dim=1).tolist(),
        code=train._src_code_sha256(),
        runner=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        rules=list(RULES),
        evaluator="benchmark_exact",
        pixel_stride=1,
        metric_thresholds=None,
    )
    names = list(r.COUNTS)[1:]
    with (
        ThreadPoolExecutor(3) as pool,
        bar(total=len(names), position=2, leave=False) as meter,
    ):
        for name in names:
            file = dest / (name + ".json")
            progress("sweep", checkpoint=tag, dataset=name)
            meter.set_description(f"{model.arch} {tag} {name}")
            if resume and file.exists():
                check(
                    json.loads(file.read_text())["meta"] == meta, "Sweep resume drift"
                )
            else:
                result = run_ds(model, name, folder, tag, pool)
                result["meta"] = meta
                json.dumps(result, allow_nan=False)
                atomic(file, result)
                notice("Sweep", model.arch, tag, name, result["parity"])
            meter.update()
            gc.collect()


def phase0(resume):
    root = ROOT / "phase0"
    root.mkdir(exist_ok=True)
    if not resume:
        check(not any(root.iterdir()), "Use --phase0 --resume")
    for arm, (tag, _) in PHASE0.items():
        cfg.seed_everything()
        r.strict_precision(torch.device("cuda"))
        cls = PrecisionAlignedFolded
        model = cls(*load_frozen_clip(device="cuda"), arm).cuda()
        folder = HOME / ("outputs_" + arm[:2].lower() + "_s0") / arm

        def progress(job, **kw):
            atomic(root / "progress.json", kw | dict(job=job, arch=arm))

        sweep(model, folder, tag, root / arm, resume, progress)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    atomic(root / "progress.json", dict(job="finished", architectures=list(PHASE0)))
    notice("PHASE0 PASS", root)


def fit(model, folder, smoke, stage, progress, protocol):
    ck = folder / "checkpoints"
    ck.mkdir(exist_ok=True)
    resume = ck / "resume_latest.pth"
    text = list(model.text_adapter.parameters())
    ids = {id(p) for p in text}
    image = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    opt = torch.optim.Adam([dict(params=text, lr=0.0005), dict(params=image, lr=0.001)])
    scheduler = torch.optim.lr_scheduler.StepLR(opt, 1, gamma=0.9)
    ds = data.ZSADSourceTrainDataset("VisA", phys_aug_prob=0.0)
    check(len(ds) == 2162, "Unexpected VisA size")
    gen = torch.Generator().manual_seed(cfg.PRIMARY_SEED)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=6,
        shuffle=True,
        generator=gen,
        num_workers=2 if not smoke else 0,
        pin_memory=True,
    )
    ema, history = {}, []
    if resume.exists():
        state = shared.read(resume)
        check(
            state["protocol"] == protocol and state["arch"] == model.arch,
            "Resume drift",
        )
        check(
            state["epoch"] == len(state["history"]) == state["scheduler"]["last_epoch"]
            and 1 <= state["epoch"] <= 20
            and all(
                row["epoch"] == i
                and row["steps"] == len(loader)
                and not row["non_finite_skips"]
                for i, row in enumerate(state["history"], 1)
            ),
            "Resume history mismatch",
        )
        check(
            (state["ema"].keys() == state["state_dict"].keys())
            if state["epoch"] >= 8
            else not state["ema"],
            "Resume EMA mismatch",
        )
        restore(model, state["state_dict"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        ema = {k: v.cuda() for k, v in state["ema"].items()}
        history = state["history"]
        train.restore_rng_state(state["rng"], gen)
        stage.update(len(history))
    atomic(ck / "train_history.json", history)
    for epoch in range(len(history) + 1, protocol["epochs"] + 1):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        stage.set_description(f"{model.arch} E{epoch}/{protocol['epochs']}")
        size = 1 if smoke else len(loader)
        components = torch.zeros(6 if model.minimax else 2, device="cuda")
        seen = 0
        spread = torch.zeros(3, device="cuda", dtype=torch.float64)
        lo, hi = float("inf"), float("-inf")
        n_seen = 0
        batch_bce = []
        sums = torch.zeros(4, device="cuda")
        with bar(total=size, desc="Batch", position=2, leave=False) as steps:
            for i, b in enumerate(loader, 1):
                opt.zero_grad(set_to_none=True)
                mask = b["mask"].cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    seg, m, norm, stages, *aux = model(
                        b["image"].cuda(), b["class_name"], mask, epoch
                    )
                pix, terms = pixel_loss(seg, mask, *aux)
                if aux:
                    components += terms
                    seen += len(mask)
                det = F.binary_cross_entropy_with_logits(
                    m.float(), b["label"].cuda().float().reshape(-1)
                )
                loss = pix + det + model.lambda_norm_sem * norm
                with torch.no_grad():
                    s12, s24 = stage_sds(stages)
                    spread += torch.stack(
                        [s12.sum(), s24.sum(), (s12 / s24.clamp_min(1e-12)).sum()]
                    )
                    n_seen += len(mask)
                    lo = min(lo, m.min().item())
                    hi = max(hi, m.max().item())
                check(bool(torch.isfinite(loss)), "Nonfinite loss")
                loss.backward()
                for mod, key in [
                    (model.image_adapter, "m_i_w"),
                    (model.text_adapter, "m_t_w"),
                ]:
                    for mixer in mod[key]:
                        torch.nn.utils.clip_grad_norm_(
                            mixer.parameters(), 1.0, error_if_nonfinite=True
                        )
                torch.nn.utils.clip_grad_norm_(
                    image + text, float("inf"), error_if_nonfinite=True
                )
                opt.step()
                update_ema(model, ema, epoch)
                vals = torch.stack([loss, pix, det, norm]).detach()
                sums += vals
                metrics = dict(zip(("loss", "seg", "det", "normal"), vals.tolist()))
                metrics.update(
                    skips=0,
                    VRAM=round(torch.cuda.max_memory_allocated() / GIB, 3),
                )
                if smoke:
                    batch_bce.append(metrics["det"])
                steps.set_postfix(metrics, refresh=False)
                steps.update()
                if smoke or i in (1, 5, 10, 15, 20) or i % 50 == 0:
                    metrics.update(
                        logit_min=m.detach().min().item(),
                        logit_max=m.detach().max().item(),
                    )
                    progress("train", epoch=epoch, batch=i, metrics=metrics)
                    notice(model.arch, epoch, i, metrics)
                if i == size:
                    break
        check(i == size and (epoch < 8 or bool(ema)), "Incomplete epoch")
        scheduler.step()
        r.precision_check()
        entry = dict(
            epoch=epoch,
            steps=i,
            non_finite_skips=0,
            peak=torch.cuda.max_memory_allocated() / GIB,
            means=(sums / i).tolist(),
        )
        if smoke:
            entry["batch_bce"] = batch_bce
        if model.minimax:
            check(
                seen == (6 if smoke else 2162) and components[4:].sum().item() == seen,
                "Incomplete minimax accounting",
            )
            entry.update(
                zip(
                    (
                        "seg_fused",
                        "seg_12",
                        "seg_24",
                        "seg_worst",
                        "s12_win_frac",
                        "s24_win_frac",
                    ),
                    (components / seen).tolist(),
                )
            )
            entry["s12_wins"], entry["s24_wins"] = map(int, components[4:].tolist())
        epoch_metrics(model, entry)
        for key in ("scale_12", "scale_24"):
            check(SCALE_MIN < entry[key] < SCALE_MAX, "Scale out of bounds")
            if smoke:
                check(abs(entry[key] - 1.0) < 0.002, "Initial calibration drift")
        check(
            n_seen == (6 if smoke else 2162) and bool(spread.isfinite().all()),
            "Invalid SD accounting",
        )
        entry.update(zip(("sd12", "sd24", "sd_ratio"), (spread / n_seen).tolist()))
        entry.update(
            loss=entry["means"][0],
            normal=entry["means"][3],
            logit_min=lo,
            logit_max=hi,
            bias_12=model.calibration[0, 1].item(),
            bias_24=model.calibration[1, 1].item(),
        )
        history.append(entry)
        state = dict(
            arch=model.arch,
            epoch=epoch,
            protocol=protocol,
            state_dict=weights(model),
            seed=cfg.PRIMARY_SEED,
            source_dataset="VisA",
            arm_name=model.arch,
            keep_ratios_eval=(1.0, 1.0),
        )
        if epoch in (12, 20):
            shared.save(ck / f"adapter_e{epoch}.pth", dict(state, ema=False))
        if epoch == 20:
            shared.save(
                ck / "adapter_e20_ema.pth", dict(state, state_dict=ema, ema=True)
            )
        shared.save(
            resume,
            dict(
                state,
                ema=ema,
                history=history,
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
                rng=train.capture_rng_state(gen),
            ),
        )
        atomic(ck / "train_history.json", history)
        stage.update()
        notice(model.arch, entry)
    return history


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--phase0", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    smoke = args.smoke
    budgets = COUNTS
    root = ROOT
    (root / "logs").mkdir(exist_ok=True, parents=True)
    lock = (root / "logs" / ".runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    r.PINS[HOME / "b2_upstream"] = UPSTREAM
    r.preflight(smoke)
    if args.phase0:
        return phase0(args.resume)
    if not smoke:
        check(
            json.loads((root / "phase0/progress.json").read_text())["job"]
            == "finished",
            "Run --phase0 first",
        )
    if smoke:
        root = root / time.strftime("smoke_%Y%m%d_%H%M%S")
    spec = protocol(smoke)
    check(cfg.NEXTGEN_ROOT == REPO == r.bench.NEXTGEN_ROOT, "Mixed worktrees")
    spec.update(
        params=COUNTS,
        lambda_norm_sem=NORMAL_WEIGHT,
        detection="Stage 24 and text detached, stage 12 detached only in B10-C",
        scale_bounds=[SCALE_MIN, SCALE_MAX],
        detach_early_det={a: a == "B10-C" for a in COUNTS},
        static_gate=list(COUNTS),
        fusion="F0",
        geometric=[],
        axis="unit cross-stage T24,A - T12,N",
        softmax_tau=dict.fromkeys(COUNTS, TAU_UNIT),
        minimax_pixel={"B10-B": AUX_WEIGHT, "B10-C": AUX_WEIGHT},
        lambda_var=dict.fromkeys(COUNTS, 0.0),
        rules=list(RULES),
    )
    for path in map(Path, (b6.__file__, b7.__file__, __file__)):
        spec["hashes"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.resume:
        check(
            not smoke and json.loads((root / "protocol.json").read_text()) == spec,
            "Resume drift",
        )
    else:
        root.mkdir(exist_ok=not smoke)
        check(
            all(
                p.name in ("logs", "phase0") or p.name.startswith("smoke_")
                for p in root.iterdir()
            ),
            "Previous run detected, use --full --resume",
        )
        atomic(root / "protocol.json", spec)
    notice("Output", root)
    with bar(total=len(budgets), position=0) as outer:
        for index, arch in enumerate(budgets, 1):
            outer.set_description(f"Run {index}/{len(budgets)} {arch}")
            folder = root / arch
            folder.mkdir(exist_ok=True)
            if args.resume and (folder / "complete.json").exists():
                check(
                    (folder / "audit_report.md").read_text().count("**PASS**") == 3
                    and set(json.loads((folder / "diagnostics.json").read_text()))
                    == set(TAGS),
                    "Invalid completed arm",
                )
                outer.update()
                continue
            if args.resume and any(folder.glob("*_core")):
                check(
                    (folder / "checkpoints/resume_latest.pth").is_file(),
                    "Missing resume state",
                )

            def progress(job, **kw):
                atomic(
                    root / "progress.json", kw | dict(arch=arch, index=index, job=job)
                )

            cfg.seed_everything()
            r.strict_precision(torch.device("cuda"))
            model = BoundedDecoupledFolded(
                *load_frozen_clip(device="cuda"), arch
            ).cuda()
            notice(arch, "parameters", model.count_trainable_parameters())
            with bar(total=2 if smoke else 44, position=1, leave=False) as stage:
                history = fit(model, folder, smoke, stage, progress, spec)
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
                    peak = shared.assess(
                        model,
                        folder,
                        False,
                        stage,
                        progress,
                        history,
                        spec,
                        registry_args=[
                            "--registry",
                            REGISTRY,
                            "--mvtec-registry",
                            ARCHIVE,
                        ],
                    )
                    check(
                        (folder / "audit_report.md").read_text().count("42/42 |") == 3,
                        "Audit row count",
                    )
                    diagnostics = {}
                    for tag in TAGS:
                        stage.set_description(f"{tag} drift")
                        progress("drift", checkpoint=tag)
                        payload = shared.read(
                            folder / "checkpoints" / f"adapter_{tag}.pth"
                        )
                        load_adapter(model, payload, spec, tag)
                        model.eval()
                        diagnostics[tag] = dict(
                            brain=brain_drift(model),
                            images=readouts(folder / (tag + "_core")),
                            scales=model.scales(),
                        )
                        dst = folder / "sweeps" / tag
                        sweep(model, folder, tag, dst, args.resume, progress)
                        diagnostics[tag]["stages"] = {}
                        for ds in list(r.COUNTS)[1:]:
                            info = json.loads((dst / (ds + ".json")).read_text())
                            item = dict(
                                n=info["n"],
                                sd12=info["sd"][0],
                                sd24=info["sd"][1],
                                ratio=info["ratio"],
                            )
                            for mode, scores in info["metrics"].items():
                                item[mode] = [
                                    scores[k]["pixel"][1] for k in ("S12", "S24", "F0")
                                ]
                            diagnostics[tag]["stages"][ds] = item
                        atomic(folder / "diagnostics.json", diagnostics)
                        stage.update()
                    r.precision_check()
            stats = dict(
                params=model.count_trainable_parameters(),
                train_peak=max(x["peak"] for x in history),
                eval_peak=peak,
                skips=sum(x["non_finite_skips"] for x in history),
                oom=0,
            )
            atomic(folder / "complete.json", stats)
            notice(arch, "PASS", stats)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            outer.update()
    atomic(
        root / "progress.json",
        dict(job="finished", smoke=smoke, architectures=list(budgets)),
    )
    notice("SMOKE PASS" if smoke else "FULL PASS", root)


if __name__ == "__main__":
    with split_spools():
        main()
