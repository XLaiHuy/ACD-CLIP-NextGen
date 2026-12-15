"""Pinned upstream N=2 control. Run in a fresh process, never import the reference model."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "skills/zsad-benchmark/scripts"))
from src.config import CLIP_CKPT_PATH, CLIP_SHA256, IMG_SIZE, PRIMARY_SEED, seed_everything
from src.data import DATA_PATH, load_manifest, resolve_manifest_path
from src.evaluate import evaluate_dataset
from src.modules.sink_safe_pruning import ScaleAdaptiveDualKernelDecoder
from run_benchmark import append_run_record, derive_score_rule_from_cls_only_record
from deploy.b0_protocol import EXPECTED, IMAGE_TARGETS, MEDICAL, PROMPT_ALIASES, RETINA

UPSTREAM = "2685a6633d5466ff0255733d799ab9ce7b65a59a"
COUNT = 6_639_624


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_upstream(path, device):
    git = ["git", "-C", str(path)]
    if (subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != UPSTREAM
            or subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=no"])):
        raise ValueError("Unexpected upstream source")
    if sha(CLIP_CKPT_PATH) != CLIP_SHA256:
        raise ValueError("Unexpected CLIP weights")
    sys.path.insert(0, str(path))
    import dataset
    import utils
    from model import clip, adapter
    for module in (dataset, utils, clip, adapter):
        if not Path(module.__file__).resolve().is_relative_to(path):
            raise ImportError(module.__file__)
    clip._MODEL_CKPT_PATHS["ViT-L-14-336"] = CLIP_CKPT_PATH
    backbone = clip.create_model("ViT-L-14-336", img_size=IMG_SIZE, device=device,
                                 pretrained="openai", require_pretrained=True)
    backbone.eval().requires_grad_(False)
    model = adapter.ACDCLIP(backbone, n_groups=2, image_adapt_weight=.2, text_adapt_weight=.2,
                            lora_rank=16, lora_alpha=2., conv_lora_rank=8, conv_lora_alpha=2.,
                            conv_kernel_size_list=[3, 5]).to(device).eval()
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("N=2 trainable adapters:", count, "device:", device, flush=True)
    adapters = list(model.image_adapter.parameters()) + list(model.text_adapter.parameters())
    if (count != COUNT or model.image_levels != [12, 24] or model.text_levels != [6, 12]
            or {id(p) for p in adapters} != {id(p) for p in model.parameters() if p.requires_grad}):
        raise ValueError("Incorrect N=2 model")
    # Upstream calls individual blocks directly, bypassing Transformer.forward.
    def wrap(forward):
        def call(x, attn_mask=None):
            if torch.is_grad_enabled() and x.requires_grad:
                return checkpoint(forward, x, use_reentrant=False, attn_mask=attn_mask)
            return forward(x, attn_mask=attn_mask)
        return call
    for tower in (backbone.visual.transformer, backbone.transformer):
        for block in tower.resblocks:
            block.forward = wrap(block.forward)
    return model, dataset, utils


def detection(det, text):
    logits = [torch.bmm(v.float().unsqueeze(1), t.float()).squeeze(1) for v, t in zip(det, text)]
    return torch.stack(logits).mean(0)


def native_loss(model, utils, batch, sl, device):
    names = batch["class_name"][sl]
    images = batch["image"][sl].to(device)
    mask = batch["mask"][sl].to(device)
    labels = batch["label"][sl].to(device)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        bank = {name: utils.get_multiple_adapted_single_class_text_embedding(model, "VisA", name, device)
                for name in sorted(set(names))}
        text = torch.stack([bank[name] for name in names], 1).float()
        seg, det = model(images)
    # Large Dice reductions and probability/log operations must stay in FP32.
    probs = model.vision_text_fusion_gate_seg(torch.stack(seg).float(), text)
    return nn.functional.cross_entropy(detection(det, text), labels) + utils.calculate_seg_loss(probs, mask)


def accumulate(size, micro, loss_fn, scaler):
    total = 0.
    for start in range(0, size, micro):
        stop = min(start + micro, size)
        loss = loss_fn(slice(start, stop)) * ((stop - start) / size)
        scaler.scale(loss).backward()
        total += loss.detach().item()
    return total


def backward_with_retry(opt, size, micro, loss_fn, scaler):
    opt.zero_grad(set_to_none=True)
    try:
        return accumulate(size, micro, loss_fn, scaler), micro
    except torch.cuda.OutOfMemoryError:
        if micro != 6 or size <= 3:
            raise
    # Leave the exception scope before freeing activations. Replay the same augmented batch.
    opt.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    print("OOM before update: switching to micro=3, accumulation=2", flush=True)
    return accumulate(size, 3, loss_fn, scaler), 3


def update(model, opt, scaler, loss, epoch, step, log):
    scaler.unscale_(opt)
    grads = [(n, p.grad) for n, p in model.named_parameters() if p.grad is not None]
    if not grads:
        raise RuntimeError("Missing adapter gradients")
    norms = torch.stack(torch._foreach_norm([g for _, g in grads]))
    before = scaler.get_scale()
    bad = (~torch.isfinite(norms)).nonzero().flatten().tolist()
    if bad or not torch.isfinite(torch.tensor(loss)):
        scaler.update(new_scale=before * .5)
        event = dict(epoch=epoch, step=step, loss=str(loss), scale_before=before,
                     scale_after=scaler.get_scale(),
                     offenders={grads[i][0]: str(norms[i].item()) for i in bad})
        print("NONFINITE_SKIP", event, flush=True)
        with log.open("a") as f:
            print(json.dumps(event), file=f)
        opt.zero_grad(set_to_none=True)
        return False
    for group in (model.image_adapter["m_i_w"], model.text_adapter["m_t_w"]):
        for module in group:
            nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
    scaler.step(opt)
    scaler.update()
    if scaler.get_scale() < before:
        raise RuntimeError(f"Unexplained GradScaler backoff at {epoch}:{step}")
    return True


def train(model, dataset, utils, output, device, epochs, smoke):
    source = dataset.TextAndImageDataset(str(DATA_PATH["VisA"]), str(resolve_manifest_path("VisA")), IMG_SIZE)
    if len(source) != 2162:
        raise ValueError("Incomplete VisA")
    loader = torch.utils.data.DataLoader(source, batch_size=6, shuffle=True)
    opt = torch.optim.Adam([{"params": model.text_adapter.parameters(), "lr": .0005},
                            {"params": model.image_adapter.parameters(), "lr": .001}], foreach=False)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=.90)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=8192., growth_interval=4000)
    history = []
    micro = 3 if smoke else 6
    for epoch in range(1, max(epochs) + 1):
        losses, skips = [], 0
        for step, batch in enumerate(loader, 1):
            loss, micro = backward_with_retry(opt, len(batch["label"]), micro,
                lambda sl: native_loss(model, utils, batch, sl, device), scaler)
            if update(model, opt, scaler, loss, epoch, step, output / "nonfinite.jsonl"):
                losses.append(loss)
            else:
                skips += 1
            if step == 1 or step % 50 == 0:
                print(epoch, step, "loss", loss, "micro", micro, "skips", skips, flush=True)
            if smoke:
                break
        if not losses:
            raise RuntimeError("No successful optimizer steps")
        history.append(dict(epoch=epoch, steps=step, nonfinite_skips=skips, mean_loss=statistics.mean(losses),
                            optimizer_steps=len(losses), scaler=scaler.get_scale(),
                            lr=scheduler.get_last_lr(), micro_batch=micro, effective_batch=6,
                            peak_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0))
        scheduler.step()
        (output / "train_history.json").write_text(json.dumps(history, indent=2))
        if epoch in epochs:
            folder = output / f"b0_e{epoch:02}" / "checkpoints"
            folder.mkdir(parents=True)
            shutil.copy(output / "train_history.json", folder)
            torch.save(dict(epoch=epoch, upstream=UPSTREAM, seed=PRIMARY_SEED, n_groups=2,
                            image_adapter=model.image_adapter.state_dict(),
                            text_adapter=model.text_adapter.state_dict()), folder / f"adapter_{epoch}.pth")
    opt.zero_grad(set_to_none=True)


class Bridge(nn.Module):
    img_size = IMG_SIZE
    use_peer_centering = False
    peer_mode = None

    def __init__(self, model, utils):
        super().__init__()
        self.model, self.utils = model, utils
        self.decoder = ScaleAdaptiveDualKernelDecoder(mid_sigma=1.15, bounded_gates=False)
        self.agnostic = ScaleAdaptiveDualKernelDecoder(mid_sigma=1.15, bounded_gates=False)

    def precache_dataset_prototypes(self, target, device, names):
        self.bank = self.utils.get_multiple_adapted_text_embedding(self.model, target, device)
        if target in PROMPT_ALIASES:
            self.bank[target] = self.bank[PROMPT_ALIASES[target]]
        if set(names) - self.bank.keys():
            raise ValueError(f"Missing prompts: {set(names) - self.bank.keys()}")
        self.checked = False

    def forward_predict(self, images, *, dataset_name, class_names, **kwargs):
        seg, det = self.model(images)
        with torch.autocast(images.device.type, enabled=False):
            text = torch.stack([self.bank[n] for n in class_names], 1).float()
            tokens = torch.stack(seg).float()
            domain = "Industrial" if dataset_name == "MVTec" else "Medical"
            acd = self.model.vision_text_fusion_gate_seg(tokens, text, test_mode=True, domain=domain)
            stages = []
            for feat, gate in zip(tokens, self.model.image_adapter["vision_text_gate"]):
                w = gate(feat.mean(1, keepdim=True)).reshape(-1, 2, 2).softmax(1)
                fused = (text.transpose(0, 1) * w.unsqueeze(2)).sum(1)
                stages.append(((10 * feat) @ fused).transpose(1, 2).reshape(-1, 2, 37, 37))
            if not self.checked:
                torch.testing.assert_close(self.decoder(stages, test_mode=True), acd, atol=2e-6, rtol=1e-5)
                self.checked = True
            alt = self.agnostic(stages, test_mode=True)
            prob = detection(det, text).softmax(1)[:, 1]
            return acd, prob, {"stationary_multiscale": alt}


def evaluate(bridge, folder, epoch, target, smoke):
    ck = folder / "checkpoints" / f"adapter_{epoch}.pth"
    path = folder / "predictions" / f"{target}_domain_acd.npz"
    path.parent.mkdir(exist_ok=True)
    if not smoke and shutil.disk_usage("/tmp").free < 17.5 * 2**30:
        raise OSError("Need >=17.5 GiB in /tmp for exact metrics")
    metrics = evaluate_dataset(bridge, target, batch_size=2 if smoke else 6, amp=not smoke,
                               pixel_stride=1, metric_thresholds=None,
                               eval_decoder_mode="domain_acd", also_eval_domain_agnostic=True,
                               skip_holdout_cohorts=True, save_predictions_path=path)
    alt = metrics.pop("domain_agnostic")
    for mode, m in (("domain_acd", metrics), ("domain_agnostic", alt)):
        if not smoke and m["n_images"] != EXPECTED[target]:
            raise ValueError(f"Wrong count: {target}")
        base = Path(m["predictions_path"])
        for rule in (["cls_only", "hybrid", "industrial"] if target == "MVTec" else ["cls_only", "hybrid"]):
            result, pred = m, base
            if rule != "cls_only":
                result, pred = derive_score_rule_from_cls_only_record(
                    m, base, base.with_name(base.stem + "_" + rule + ".npz"), score_rule=rule)
            append_run_record(run_id=f"{folder.name}_{target}_{mode}_{rule}", model_name="ACD-CLIP-N2",
                epoch=epoch, scope="LOCKED_TARGET_EVAL" if target in MEDICAL else "CROSS_INDUSTRIAL_DEV",
                source_dataset="VisA", target_dataset=target, metrics=result, score_rule=rule,
                checkpoint_path=str(ck), predictions_path=str(pred), cli=" ".join(sys.argv),
                notes=f"upstream={UPSTREAM} smoke={smoke}", runs_path=folder / "runs.jsonl")
        print(epoch, target, mode, m["pixel_auroc"], m["pixel_ap"], flush=True)


def report(output, epochs, smoke):
    audit = output / "audit_report.md"
    subprocess.run([sys.executable, ROOT / "skills/zsad-results-auditor/scripts/audit_runs.py",
                    "--run-dir", output, "--out", audit], check=True)
    lines = ["# B-0 screening — AUROC / AP (%)",
             "VisA s0. E20 primary; E12 diagnostic. Native ACD / external stationary decoder."]
    if smoke or audit.read_text().count("**PASS**") != len(epochs):
        lines.append("**WARN: INCONCLUSIVE / NEEDS_FIX**")
    for mode in ("domain_acd", "domain_agnostic"):
        lines += ["", "## " + mode, "| Epoch | MVTec pixel | Medical-6 pixel | Retina pixel | Med-3 hybrid |",
                  "|---|---|---|---|---|"]
        for epoch in epochs:
            path = output / f"b0_e{epoch:02}" / "runs.jsonl"
            rows = list(map(json.loads, path.read_text().splitlines()))
            if len(rows) != (6 if smoke else 30) or any(r["status"] != "COMPLETED" for r in rows):
                raise RuntimeError("Incomplete results")
            data = {(r["target_dataset"], r["score_rule"]): r["metrics"] for r in rows if mode in r["run_id"]}

            def pair(names, kind="pixel"):
                rule = "cls_only" if kind == "pixel" else "hybrid"
                if smoke and names != ["MVTec"]:
                    return "N/A"
                return " / ".join(f"{statistics.mean(data[n, rule][kind+'_'+k] for n in names):.6f}"
                                  for k in ("auroc", "ap"))

            lines.append(f"| {epoch} | {pair(['MVTec'])} | {pair(MEDICAL)} | {pair([RETINA])} | "
                         f"{pair(IMAGE_TARGETS, 'image')} |")
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device("cpu" if args.smoke else "cuda")
    if not args.smoke and ("T4" not in torch.cuda.get_device_name(0)
                           or shutil.disk_usage("/tmp").free < 17.5 * 2**30):
        raise RuntimeError("Full B-0 requires T4 and >=17.5 GiB scratch")
    seed_everything(PRIMARY_SEED)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    epochs = (1,) if args.smoke else (12, 20)
    targets = ["MVTec"] if args.smoke else list(EXPECTED)
    upstream = args.upstream.resolve()
    for name in ["VisA", *targets]:
        if not args.smoke and name in ("VisA", "MVTec"):
            native = (upstream / "dataset/hub" / f"{name}.jsonl").read_text().splitlines()
            if list(map(json.loads, native)) != load_manifest(name):
                raise ValueError(f"Manifest mismatch: {name}")
    provenance = dict(upstream=UPSTREAM, params=COUNT, seed=PRIMARY_SEED, smoke=args.smoke,
                      precision="fp32" if args.smoke else "amp_fp16", grad_checkpointing=True,
                      device="cpu" if args.smoke else torch.cuda.get_device_name(0),
                      wrapper=sha(Path(__file__)), torch=torch.__version__, clip=CLIP_SHA256,
                      manifests={n: sha(resolve_manifest_path(n)) for n in ["VisA", *targets]})
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    model, dataset, utils = load_upstream(upstream, device)
    train(model, dataset, utils, output, device, epochs, args.smoke)
    bridge = Bridge(model, utils)
    bridge.to(device).eval()
    with torch.no_grad():
        for epoch in epochs:
            folder = output / f"b0_e{epoch:02}"
            ck = torch.load(folder / "checkpoints" / f"adapter_{epoch}.pth", map_location="cpu", weights_only=True)
            if ck["epoch"] != epoch:
                raise ValueError("Wrong checkpoint")
            for key in ("image_adapter", "text_adapter"):
                getattr(model, key).load_state_dict(ck[key], strict=True)
            for target in targets:
                evaluate(bridge, folder, epoch, target, args.smoke)
    report(output, epochs, args.smoke)


if __name__ == "__main__":
    main()
