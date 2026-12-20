"""Run from the workspace with run_b1_3archs.py and the pinned b2_upstream sibling."""
import argparse, contextlib, csv, fcntl, gc, hashlib, json, math, subprocess, sys, time
from pathlib import Path
from unittest.mock import patch
import torch
from torch.nn import functional as F
# B-1 resolves HOME from its deployed workspace location.
sys.path.insert(0, str(Path.home() / "ACD-CLIP-Workspace"))
import run_b1_3archs as r
from run_b1_3archs import HOME, REPO, GIB, atomic, bar, check, notice, cfg, train, data
from src import b1_report as report
from src.clip_backbone import load_frozen_clip
from src.scenario_b import UPSTREAM, weights, restore, update_ema
from src.b4_folded_calibrated import CalibratedFolded, COUNTS, TAGS, LAMBDA, load_adapter


def save(path, obj):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def read(path):
    return torch.load(path, map_location="cpu", weights_only=False)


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
        state = read(resume)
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
        # Give the anchored head more updates before each LR decay.
        size = (4 if model.arch == "S3" else 1) if smoke else len(loader)
        batch_bce = []
        sums = torch.zeros(4,device="cuda")
        with bar(total=size,desc="Batch",position=2,leave=False) as steps:
            for i,b in enumerate(loader,1):
                opt.zero_grad(set_to_none=True)
                mask = b["mask"].cuda()
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    seg,m,norm = model(b["image"].cuda(),b["class_name"],mask,epoch)
                pix = train.compute_segmentation_loss(seg.float(),mask,use_pos_only_dice=False)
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
        if epoch_metrics is not None:
            epoch_metrics(model, entry)
        history.append(entry)
        state = dict(arch=model.arch,epoch=epoch,protocol=protocol,state_dict=weights(model),
                     seed=cfg.PRIMARY_SEED,source_dataset="VisA",arm_name=model.arch,keep_ratios_eval=(1.,1.))
        if epoch in (12,20):
            save(ck/f"adapter_e{epoch}.pth",dict(state,ema=False))
        if epoch==20:
            save(ck/"adapter_e20_ema.pth",dict(state,state_dict=ema,ema=True))
        save(resume,dict(state,ema=ema,history=history,optimizer=opt.state_dict(),
                         scheduler=scheduler.state_dict(),rng=train.capture_rng_state(gen)))
        atomic(ck/"train_history.json",history)
        stage.update()
        notice(model.arch,entry)
    return history


def assess(model,folder,smoke,stage,progress,history,protocol, *, registry_args=()):
    targets = ["MVTec"] if smoke else list(r.COUNTS.keys())[1:]
    peaks = []
    for tag,epoch in TAGS.items():
        ck = folder/"checkpoints"/f"adapter_{tag}.pth"
        payload = read(ck)
        load_adapter(model,payload,protocol,tag)
        model.eval()
        sub = folder/(tag+"_core")
        (sub/"checkpoints").mkdir(exist_ok=True,parents=True)
        atomic(sub/"checkpoints/train_history.json",history[:epoch])
        records = []
        for ds in targets:
            stage.set_description(f"Eval {tag} {ds}")
            progress("eval",checkpoint=tag,dataset=ds)
            saved = sub/(ds+".verified.json")
            if not saved.exists():
                r.scratch()
                pending = sub/(ds+".pending")
                pending.unlink(missing_ok=True)
                with contextlib.ExitStack() as stack:
                    stack.enter_context(patch.object(r.bench,"load_model_from_checkpoint",return_value=(model,payload)))
                    if smoke:
                        stack.enter_context(patch.object(r.evaluate,"iter_test_datasets_by_class",r.mini))
                    r.eval_arm(sub,ck,ds,"core",smoke)
                rows = list(map(json.loads,pending.read_text().splitlines()))
            else:
                rows = json.loads(saved.read_text())
            check(len(rows)==6 and {(x["score_rule"],"domain_agnostic" in x["run_id"]) for x in rows}
                  =={(rule,a) for rule in ["cls_only","industrial","hybrid"] for a in (False,True)},"Missing variants")
            for x in rows:
                metric=x["metrics"]
                expected="stationary_multiscale" if "domain_agnostic" in x["run_id"] else (
                    "fixed_7x7" if ds=="MVTec" else "fixed_9x9")
                check(x["status"]=="COMPLETED" and x["epoch"]==epoch and x["seed"]==0 and
                      x["pixel_stride"]==1 and x["metric_thresholds"] is None and
                      x["evaluator_mode"]=="benchmark_exact" and x["target_dataset"]==ds and
                      x["source_dataset"]=="VisA" and Path(x["checkpoint_path"])==ck and
                      Path(x["predictions_path"]).is_file() and metric["decoder_mode"]==expected and
                      not metric["use_peer_centering"] and metric["n_images"]==(4 if smoke else r.COUNTS[ds]),
                      "Protocol drift")
                peaks.append(metric["peak_allocated_bytes"]/GIB)
            atomic(saved,rows)
            records.extend(rows)
            train._atomic_write_text("".join(json.dumps(x)+"\n" for x in records),sub/"runs.jsonl")
            stage.update()
    audit=folder/"audit_report.md"
    with (folder/"audit.log").open("w") as log:
        subprocess.run([sys.executable,REPO/"skills/zsad-results-auditor/scripts/audit_runs.py",
                        "--run-dir",folder,"--out",audit,*registry_args],stdout=log,check=True)
    if smoke:
        check(audit.read_text().count("6/6 |")==3 and
              audit.read_text().count("| 0 | 0 | PASS | PASS | FAIL | **WARN**")==3,
              "Expected only incomplete dataset coverage in smoke")
    else:
        check(audit.read_text().count("**PASS**")==3,"Strict audit failed")
    return max(peaks)


def comparison(root,done,smoke):
    lines=["# B-4 | AUROC / AP (%)","Smoke subset only" if smoke else "Core only. B-B uses E20 EMA. Deltas in percentage points."]
    with (report.REF/"published_reference_registry.csv").open() as f:
        pub={(x["dataset"],x["level"]):(float(x["auc"]),float(x["ap"])) for x in csv.DictReader(f)
             if x["method"]=="ACD-CLIP (N=2)"}
    refs={(d,l):pub[n,l] for d,n in report.ALIASES.items() for l in ["pixel","image"] if (n,l) in pub}
    refs.update({("Med-6","pixel"):(92.32,46.78),("Med-3","image"):(77.90,79.00)})
    for ag in (False,True):
        base=[refs,report.summarize(json.loads((report.REF/"b0_e20.json").read_text()),ag),
              report.summarize(report.read(HOME/"outputs_b05_v12_e20_s0/e20_core"),ag),
              report.summarize(report.read(HOME/"outputs_scenario_b_s0/B-B/e20_ema_core"),ag),
              report.summarize(report.read(HOME/"outputs_b3_s0/R1/e20_core"),ag)]
        lines+=["","## "+("Domain-agnostic" if ag else "Domain ACD"),"",
                "|Model|Checkpoint|Metric|Score|Published N=2|B-0 E20|B-0.5 E20|B-B EMA|R1 E20|Δ Published|Δ B-0|Δ B-0.5|Δ B-B EMA|\u0394 R1 E20|",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arch in done:
            for tag in TAGS:
                vals=report.summarize(report.read(root/arch/(tag+"_core")),ag,smoke)
                for k,(u,v) in vals.items():
                    cells=[arch,tag," ".join(k),f"{u:.2f} / {v:.2f}"]
                    cells+=["—"]*10 if smoke else ([f"{b[k][0]:.2f} / {b[k][1]:.2f}" for b in base]+
                         [f"{u-b[k][0]:+.2f} / {v-b[k][1]:+.2f}" for b in base])
                    lines.append("|"+"|".join(cells)+"|")
    train._atomic_write_text("\n".join(lines)+"\n",root/"comparison_b4_s0.md")


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--full",action="store_true")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    smoke=args.smoke
    lock=(HOME/".b4_ablation.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    r.PINS[HOME/"b2_upstream"]=UPSTREAM
    r.preflight(smoke)
    root=HOME/("smoke_b4_"+time.strftime("%Y%m%d_%H%M%S") if smoke else "outputs_b4_s0")
    protocol=dict(source="VisA",seed=cfg.PRIMARY_SEED,epochs=20,batch=6,optimizer="Adam",gamma=.90,
                  text_lr=.0005,image_lr=.001,lambda_norm_sem=LAMBDA,ema_decay=.995,ema_start=8,
                  detached=[],scale_init=10.,bias_init=0.,calibration="per-stage log scale and bias",
                  head="S1/S2 B-0 pooling, S3 v12 Post-LN rank 32/256 equal CLS and patch mean",
                  evaluator="benchmark_exact",pixel_stride=1,thresholds=None,arm="core",
                  precision="bf16",tf32=False,upstream=UPSTREAM,smoke=smoke,params=COUNTS,
                  code=train._src_code_sha256(),clip=cfg.CLIP_SHA256,torch=str(torch.__version__),
                  hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [Path(__file__),Path(r.__file__),*[data.resolve_manifest_path(n) for n in r.COUNTS]]})
    if args.resume:
        check(not smoke and json.loads((root/"protocol.json").read_text())==protocol,"Resume protocol drift")
    else:
        root.mkdir(exist_ok=False)
        atomic(root/"protocol.json",protocol)
    notice("Output",root)
    done=[]
    with bar(total=len(COUNTS),position=0) as outer:
        for index,arch in enumerate(COUNTS,1):
            outer.set_description(f"Run {index}/3 {arch}")
            folder=root/arch
            folder.mkdir(exist_ok=True)
            if args.resume and any(folder.glob("*_core")):
                check((folder/"checkpoints/resume_latest.pth").is_file(),"Missing resume state")
            def progress(job,**kw):
                atomic(root/"progress.json",dict(arch=arch,index=index,job=job,**kw))
            cfg.seed_everything()
            r.strict_precision(torch.device("cuda"))
            model=CalibratedFolded(*load_frozen_clip(device="cuda"),arch).cuda()
            notice(arch,"parameters",model.count_trainable_parameters())
            with bar(total=20+len(TAGS)*(1 if smoke else 7),position=1,leave=False) as stage:
                h=fit(model,folder,smoke,stage,progress,protocol)
                gc.collect()
                torch.cuda.empty_cache()
                peak=assess(model,folder,smoke,stage,progress,h,protocol)
            stats=dict(params=model.count_trainable_parameters(),train_peak=max(x["peak"] for x in h),
                       eval_peak=peak,skips=sum(x["non_finite_skips"] for x in h),oom=0)

            done.append(arch)
            comparison(root,done,smoke)
            if smoke:
                det=[bce for row in h for bce in row["batch_bce"]]
                window=len(det)//4
                early,late=sum(det[:window])/window,sum(det[-window:])/window
                notice(arch,"BCE first/last quarter",early,late,"min",min(det))
                check(late<early and min(det)<.65,"Detection smoke did not improve")
            atomic(folder/"complete.json",stats)
            notice(arch,"PASS",stats)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            outer.update()
    atomic(root/"progress.json",dict(job="finished",smoke=smoke,architectures=done))
    notice("SMOKE PASS" if smoke else "FULL PASS",root)


if __name__=="__main__":
    main()
