"""B7 on ai1. Use run_b7_ablation.sh --smoke or --full [--resume]."""
import argparse
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from deploy import run_b4_ablation as shared
from deploy.run_b4_ablation import HOME, REPO, GIB, atomic, bar, cfg, check, data, notice, r, train
from src.b3_asymmetric_folded import TAGS, load_adapter
from src.b7_unified_asymmetric import COUNTS, CONTROL_COUNTS, NORMAL_WEIGHT, UnifiedAsymmetricFolded
from src.clip_backbone import load_frozen_clip
from src.scenario_b import UPSTREAM, restore, weights, update_ema
from deploy.run_b5_ablation import brain_drift, epoch_metrics, readouts, mini_eval, protocol
from torch.nn import functional as F
from deploy import run_b6_ablation as b6
from deploy.run_b6_ablation import REGISTRY, ARCHIVE, split_spools, exact_ap


def per_sample_seg_loss(probs, mask):
    # Preserve the upstream reductions within each image, including normal images.
    return torch.stack([
        train.compute_segmentation_loss(p.float(), y, use_pos_only_dice=False)
        for p, y in zip(probs.split(1), mask.split(1))
    ])


def pixel_loss(fused, mask, *aux):
    base = train.compute_segmentation_loss(fused.float(), mask, use_pos_only_dice=False)
    if not aux:
        return base, None
    l12, l24 = (per_sample_seg_loss(p, mask) for p in aux)
    worst = torch.maximum(l12, l24)
    stats = torch.stack([base.detach() * len(mask), l12.detach().sum(), l24.detach().sum(),
                         worst.detach().sum(), (l12 >= l24).sum(), (l24 > l12).sum()])
    return .5 * base + .5 * worst.mean(), stats


@torch.no_grad()
def stage_audit(model, folder, name):
    model.precache_dataset_prototypes(name, torch.device("cuda"), data.CLASS_NAMES[name])
    ds = data.ZSADTestDataset(name)
    check(len(ds) == r.COUNTS[name], "Incomplete diagnostic set")
    cache, masks = [], []
    for b in bar(iterable=torch.utils.data.DataLoader(ds, batch_size=4, num_workers=2),
                 desc=name, position=2, leave=False):
        masks.append(b["mask"].numpy().ravel() > 0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, seg = model.visual(b["image"].cuda(), False)
            text = torch.stack([model.cache[c] for c in b["class_name"]], 1)
            cache.append(torch.stack(model.stage_logits(seg, text), dim=1).cpu())
    cache = torch.cat(cache)
    y = np.concatenate(masks)
    del masks
    sd = (cache[:, :, 1].double() - cache[:, :, 0].double()).transpose(0, 1).flatten(1).std(1, unbiased=False)
    out = dict(n=len(ds), sd12=sd[0].item(), sd24=sd[1].item(), ratio=float(sd[0]/sd[1]))
    rows = json.loads((folder/(name+".verified.json")).read_text())
    x = np.empty((len(ds), 518*518), dtype=np.float32)
    for mode in ("acd", "agnostic"):
        scores = []
        for idx in (0, 1, None):
            start = 0
            for batch in cache.split(16):
                logits = batch.cuda().unbind(1)
                selected = logits if idx is None else [logits[idx]]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    prob = model.decode(selected, "Medical" if mode == "acd" else "agnostic")
                x[start:start+len(batch)] = prob.float().cpu().numpy().reshape(len(batch), -1)
                start += len(batch)
            scores.append(exact_ap(y, x.ravel()))
        baseline = next(row["metrics"]["pixel_ap"] for row in rows if row["score_rule"]=="cls_only"
                        and ("domain_agnostic" in row["run_id"]) == (mode=="agnostic"))
        check(abs(baseline-scores[2]) <= .01, f"Fusion parity {name} {mode}: {baseline} vs {scores}")
        out[mode] = scores
    return out


def fit(model, folder, smoke, stage, progress, protocol, *, epoch_metrics=None):
    ck = folder/"checkpoints"
    ck.mkdir(exist_ok=True)
    resume = ck/"resume_latest.pth"
    text = list(model.text_adapter.parameters())
    ids = {id(p) for p in text}
    image = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    opt = torch.optim.Adam([dict(params=text,lr=.0005), dict(params=image,lr=.001)])
    scheduler = torch.optim.lr_scheduler.StepLR(opt,1,gamma=.9)
    ds = data.ZSADSourceTrainDataset("VisA", phys_aug_prob=0.)
    gen = torch.Generator().manual_seed(cfg.PRIMARY_SEED)
    loader = torch.utils.data.DataLoader(ds,batch_size=6,shuffle=True,generator=gen,
                                        num_workers=2 if not smoke else 0,pin_memory=True)
    ema, history = {}, []
    if resume.exists():
        state = shared.read(resume)
        check(state["protocol"]==protocol and state["arch"]==model.arch,"Resume drift")
        check(state["epoch"]==len(state["history"])==state["scheduler"]["last_epoch"]
              and 1<=state["epoch"]<=20 and all(
                  row["epoch"]==i and row["steps"]==len(loader) and not row["non_finite_skips"]
                  for i,row in enumerate(state["history"],1)), "Resume history mismatch")
        check((state["ema"].keys()==state["state_dict"].keys()) if state["epoch"]>=8
              else not state["ema"], "Resume EMA mismatch")
        restore(model,state["state_dict"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        ema = {k:v.cuda() for k,v in state["ema"].items()}
        history = state["history"]
        train.restore_rng_state(state["rng"],gen)
        stage.update(len(history))
    atomic(ck/"train_history.json",history)
    for epoch in range(len(history)+1, protocol["epochs"]+1):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        stage.set_description(f"{model.arch} E{epoch}/{protocol['epochs']}")
        size = 1 if smoke else len(loader)
        components = torch.zeros(6, device='cuda')
        seen = 0
        batch_bce = []
        sums = torch.zeros(4,device="cuda")
        with bar(total=size,desc="Batch",position=2,leave=False) as steps:
            for i,b in enumerate(loader,1):
                opt.zero_grad(set_to_none=True)
                mask = b["mask"].cuda()
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    seg,m,norm,*aux = model(b["image"].cuda(),b["class_name"],mask,epoch)
                pix, terms = pixel_loss(seg, mask, *aux)
                if aux:
                    components += terms
                    seen += len(mask)
                det = F.binary_cross_entropy_with_logits(m.float(),b["label"].cuda().float().reshape(-1))
                loss = pix+det+model.lambda_norm_sem*norm
                check(bool(torch.isfinite(loss)), "Nonfinite loss")
                loss.backward()
                for mod,key in [(model.image_adapter,"m_i_w"),(model.text_adapter,"m_t_w")]:
                    for mixer in mod[key]:
                        torch.nn.utils.clip_grad_norm_(mixer.parameters(),1.,error_if_nonfinite=True)
                torch.nn.utils.clip_grad_norm_(image+text,float("inf"),error_if_nonfinite=True)
                opt.step()
                update_ema(model,ema,epoch)
                vals = torch.stack([loss,pix,det,norm]).detach()
                sums += vals
                metrics = dict(zip(("loss","seg","det","normal"),vals.tolist()))
                metrics.update(skips=0,VRAM=round(torch.cuda.max_memory_allocated()/GIB,3))
                if smoke:
                    batch_bce.append(metrics["det"])
                steps.set_postfix(metrics,refresh=False)
                steps.update()
                if smoke or i in (1,5,10,15,20) or i%50==0:
                    metrics.update(logit_min=m.detach().min().item(),logit_max=m.detach().max().item())
                    progress("train",epoch=epoch,batch=i,**metrics)
                    notice(model.arch,epoch,i,metrics)
                if i==size:
                    break
        check(i==size and (epoch<8 or bool(ema)),"Incomplete epoch")
        scheduler.step()
        r.precision_check()
        entry = dict(epoch=epoch,steps=i,non_finite_skips=0,peak=torch.cuda.max_memory_allocated()/GIB,
                     means=(sums/i).tolist())
        if smoke:
            entry["batch_bce"] = batch_bce
        if model.minimax:
            check(seen == (6 if smoke else 2162) and components[4:].sum().item() == seen,
                  "Incomplete minimax accounting")
            entry.update(zip(("seg_fused", "seg_12", "seg_24", "seg_worst",
                              "s12_win_frac", "s24_win_frac"), (components / seen).tolist()))
            entry["s12_wins"], entry["s24_wins"] = map(int, components[4:].tolist())
        if epoch_metrics is not None:
            epoch_metrics(model, entry)
        history.append(entry)
        state = dict(arch=model.arch,epoch=epoch,protocol=protocol,state_dict=weights(model),
                     seed=cfg.PRIMARY_SEED,source_dataset="VisA",arm_name=model.arch,keep_ratios_eval=(1.,1.))
        if epoch in (12,20):
            shared.save(ck/f"adapter_e{epoch}.pth",dict(state,ema=False))
        if epoch==20:
            shared.save(ck/"adapter_e20_ema.pth",dict(state,state_dict=ema,ema=True))
        shared.save(resume,dict(state,ema=ema,history=history,optimizer=opt.state_dict(),
                         scheduler=scheduler.state_dict(),rng=train.capture_rng_state(gen)))
        atomic(ck/"train_history.json",history)
        stage.update()
        notice(model.arch,entry)
    return history


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--controls", action="store_true", help="Run only B7-E then B7-F")
    args = parser.parse_args()
    smoke = args.smoke
    budgets = CONTROL_COUNTS if args.controls else COUNTS
    root = HOME / ("outputs_b7_ef_s0" if args.controls else "outputs_b7_s0")
    (root / "logs").mkdir(exist_ok=True, parents=True)
    lock = (root / "logs" / ".runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    r.PINS[HOME / "b2_upstream"] = UPSTREAM
    r.preflight(smoke)
    if smoke:
        root = root / time.strftime("smoke_%Y%m%d_%H%M%S")
    spec = protocol(smoke)
    spec.update(params=COUNTS, lambda_norm_sem=NORMAL_WEIGHT,
                detection="Stage 12 live, Stage 24 and text detached for all epochs",
                static_gate=list(COUNTS), axis="T24,A - T12,N", geometric=["B7-B", "B7-C"],
                softmax_tau={"B7-C": 5.0}, minimax_pixel={"B7-D": .5})
    helper = Path(b6.__file__)
    spec["hashes"][str(helper)] = hashlib.sha256(helper.read_bytes()).hexdigest()
    spec["hashes"][str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.controls:
        check(cfg.NEXTGEN_ROOT == REPO == r.bench.NEXTGEN_ROOT, "Mixed worktrees")
        spec.update(params=budgets, static_gate=list(budgets), axis="Ti,A - Ti,N",
                    geometric=["B7-E"], softmax_tau={}, minimax_pixel={"B7-F": .5})
    if args.resume:
        check(not smoke and json.loads((root/"protocol.json").read_text()) == spec, "Resume drift")
    else:
        root.mkdir(exist_ok=not smoke)
        check(all(p.name == "logs" or p.name.startswith("smoke_") for p in root.iterdir()),
              "Previous run detected, use --full --resume")
        atomic(root/"protocol.json", spec)
    notice("Output", root)
    with bar(total=len(budgets), position=0) as outer:
        for index, arch in enumerate(budgets, 1):
            outer.set_description(f"Run {index}/{len(budgets)} {arch}")
            folder = root / arch
            folder.mkdir(exist_ok=True)
            if args.resume and (folder / "complete.json").exists():
                check((folder / "audit_report.md").read_text().count("**PASS**") == 3 and
                      set(json.loads((folder / "diagnostics.json").read_text())) == set(TAGS),
                      "Invalid completed arm")
                outer.update()
                continue
            if args.resume and any(folder.glob("*_core")):
                check((folder/"checkpoints/resume_latest.pth").is_file(), "Missing resume state")

            def progress(job, **kw):
                atomic(root/"progress.json", dict(arch=arch, index=index, job=job, **kw))

            cfg.seed_everything()
            r.strict_precision(torch.device("cuda"))
            model = UnifiedAsymmetricFolded(*load_frozen_clip(device="cuda"), arch).cuda()
            notice(arch, "parameters", model.count_trainable_parameters())
            with bar(total=2 if smoke else 44, position=1, leave=False) as stage:
                history = fit(model, folder, smoke, stage, progress, spec,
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
                    check(max(peak, history[0]["peak"]) < 10, "Smoke VRAM limit")
                else:
                    # Only training may overlap the original suite's full evaluation.
                    if args.controls and os.environ.get("B7_PRIMARY_LOCK"):
                        progress("waiting_for_primary_eval")
                        with open(os.environ["B7_PRIMARY_LOCK"], "rb") as primary:
                            fcntl.flock(primary, fcntl.LOCK_SH)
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
                        if tag != "e12":
                            diagnostics[tag]["stages"] = {}
                            for ds in ("Brain", "Retina"):
                                progress("stages", checkpoint=tag, dataset=ds)
                                diagnostics[tag]["stages"][ds] = stage_audit(model, folder/(tag+"_core"), ds)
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
    atomic(root/"progress.json", dict(job="finished", smoke=smoke, architectures=list(budgets)))
    notice("SMOKE PASS" if smoke else "FULL PASS", root)


if __name__ == "__main__":
    with split_spools():
        main()
