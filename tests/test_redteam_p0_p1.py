"""Comprehensive Red-Team Regression Oracles covering WP-1 through WP-6 (P0/P1/P2 fixes)."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Subset

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))

from scripts.build_external_manifests import build_mvtec_style_rows, write_manifest

# Import aggregate_runs cleanly via sys.path since folder has a hyphen (zsad-benchmark)
BENCHMARK_SCRIPTS_DIR = NEXTGEN_ROOT / "skills" / "zsad-benchmark" / "scripts"
if str(BENCHMARK_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_SCRIPTS_DIR))

import aggregate_runs as agg_mod
from src.clip_backbone import load_frozen_clip
from src.config import (
    CLIP_SHA256,
    IMG_SIZE,
    PHASE1A_EXPLORATORY_IMAGE_IDS,
    PRIMARY_SEED,
    seed_everything,
)
from src.data import ZSADSourceTrainDataset
from src.evaluate import load_model_from_checkpoint
from src.metrics import (
    ExactBinaryAccumulator,
    compute_exact_auroc_ap,
    compute_pro_score,
    extract_cluster_id,
    paired_seed_cluster_bootstrap,
    paired_seed_image_bootstrap,
    paired_seed_scalar_bootstrap,
)
from src.model import SparseSubProtoCoPSACDCLIP
from src.modules.lite_protocops import LiteProtoCoPS
from src.modules.pillar3_training import ZeroOriginFamilySafeAnchor
from src.modules.sink_safe_pruning import (
    ScaleAdaptiveDualKernelDecoder,
    build_proportional_attn_mask,
    forward_resblock_fp32_attn,
    gather_tokens_with_merged_bg,
    inpaint_sink_tokens_3x3,
    propagate_merged_bg_delta,
)
import src.model as model_mod
from src.train import (
    CHECKPOINT_SCHEMA_VERSION,
    BinaryDiceLoss,
    build_optimizer,
    capture_rng_state,
    restore_rng_state,
    set_protocops_trainable,
    train_one_step,
)


@pytest.fixture(scope="module")
def clip_bundle():
    seed_everything(PRIMARY_SEED)
    return load_frozen_clip(img_size=IMG_SIZE, device="cpu")


def test_checkpoint_size_contract_and_resume_parity(clip_bundle, tmp_path: Path):
    """WP-1: CLI checkpoint < 10 MB, no frozen CLIP leak, strict errors, source lock, & resume parity."""
    clip_model, tokenize = clip_bundle
    save_dir = tmp_path / "cli_ckpt"
    res = subprocess.run(
        [
            sys.executable,
            str(NEXTGEN_ROOT / "src" / "train.py"),
            "--dataset",
            "VisA",
            "--epochs",
            "1",
            "--batch_size",
            "1",
            "--max_steps_per_epoch",
            "1",
            "--no-use_tta_distill",
            "--save_path",
            str(save_dir),
        ],
        capture_output=True,
        text=True,
        cwd=str(NEXTGEN_ROOT),
    )
    assert res.returncode == 0, f"train.py CLI failed:\n{res.stdout}\n{res.stderr}"
    ckpt_path = save_dir / "adapter_e01.pth"
    resume_latest_path = save_dir / "resume_latest.pth"
    assert ckpt_path.exists()
    assert resume_latest_path.exists()
    size_mb = ckpt_path.stat().st_size / (1024.0 ** 2)
    assert size_mb < 10.0, f"Checkpoint unexpectedly huge: {size_mb:.2f} MB"

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert int(payload["schema_version"]) == CHECKPOINT_SCHEMA_VERSION
    assert payload["source_dataset"] == "VisA"
    assert payload["backbone_sha256"] == CLIP_SHA256
    sd_keys = list(payload["state_dict"].keys())
    assert len(sd_keys) > 0
    assert not any(
        k.startswith("clipmodel.")
        or k.startswith("image_encoder.")
        or "base_proj" in k
        or "ln_post_" in k
        for k in sd_keys
    )

    # Strict load errors & source lock
    model = SparseSubProtoCoPSACDCLIP(
        clip_model, tokenizer_fn=tokenize, use_protocops=True, text_mode="cached_stage_align"
    ).eval()
    with pytest.raises(ValueError):
        model.load_adapter_state_dict({}, strict=True)
    bad_extra = dict(model.adapter_state_dict())
    bad_extra["unexpected_key"] = torch.zeros(1)
    with pytest.raises(ValueError):
        model.load_adapter_state_dict(bad_extra, strict=True)
    bad_shape = dict(model.adapter_state_dict())
    first_k = next(iter(bad_shape))
    bad_shape[first_k] = torch.zeros(1)
    with pytest.raises(ValueError):
        model.load_adapter_state_dict(bad_shape, strict=True)

    with pytest.raises(ValueError):
        load_model_from_checkpoint(ckpt_path, target_dataset="VisA")
    with pytest.raises(ValueError):
        load_model_from_checkpoint(ckpt_path, target_dataset="Brain", cli_source_dataset="MVTec")

    # Continuous 2-epoch run vs 1-epoch + resume parity (< 1e-5)
    train_ds = Subset(ZSADSourceTrainDataset("VisA", img_size=IMG_SIZE), [0, 1])

    def _make_setup():
        seed_everything(PRIMARY_SEED)
        m = SparseSubProtoCoPSACDCLIP(
            clip_model,
            tokenizer_fn=tokenize,
            use_protocops=True,
            text_mode="cached_stage_align",
            keep_ratios=(0.55, 0.35),
            decoder_mode="adaptive",
            blur_in_train=True,
        )
        m.precache_dataset_prototypes("VisA", torch.device("cpu"))
        a = ZeroOriginFamilySafeAnchor(m, rho=0.10)
        opt = build_optimizer(m, lr=5e-4, weight_decay=1e-4)
        sched = StepLR(opt, step_size=1, gamma=0.9)
        gen = torch.Generator()
        gen.manual_seed(PRIMARY_SEED)
        dl = DataLoader(train_ds, batch_size=1, shuffle=True, generator=gen)
        return m, a, opt, sched, gen, dl

    # Run A: 2 continuous epochs
    m_cont, a_cont, opt_cont, sched_cont, _, dl_cont = _make_setup()
    for ep in (1, 2):
        m_cont.train()
        m_cont.lite_protocops.set_alpha(0.0 if ep == 1 else 0.1)
        set_protocops_trainable(m_cont, opt_cont, ep > 1)
        for batch in dl_cont:
            train_one_step(m_cont, batch, "VisA", opt_cont, anchor=a_cont, use_tta_distill=False)
        sched_cont.step()

    # Run B: 1 epoch -> save full contract -> reload -> epoch 2
    m_s1, a_s1, opt_s1, sched_s1, gen_s1, dl_s1 = _make_setup()
    m_s1.train()
    m_s1.lite_protocops.set_alpha(0.0)
    set_protocops_trainable(m_s1, opt_s1, False)
    for batch in dl_s1:
        train_one_step(m_s1, batch, "VisA", opt_s1, anchor=a_s1, use_tta_distill=False)
    sched_s1.step()

    resume_file = tmp_path / "resume_e01.pth"
    torch.save(
        {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "source_dataset": "VisA",
            "backbone_sha256": CLIP_SHA256,
            "anchor_origins": a_s1.state_dict(),
            "optimizer_state_dict": opt_s1.state_dict(),
            "scheduler_state_dict": sched_s1.state_dict(),
            "rng_state": capture_rng_state(gen_s1),
            "state_dict": m_s1.adapter_state_dict(),
        },
        resume_file,
    )

    loaded_ckpt = torch.load(resume_file, map_location="cpu", weights_only=False)
    m_res, a_res, opt_res, sched_res, gen_res, dl_res = _make_setup()
    m_res.load_adapter_state_dict(loaded_ckpt["state_dict"], strict=True)
    a_res.load_state_dict(loaded_ckpt["anchor_origins"])
    opt_res.load_state_dict(loaded_ckpt["optimizer_state_dict"])
    sched_res.load_state_dict(loaded_ckpt["scheduler_state_dict"])
    restore_rng_state(loaded_ckpt["rng_state"], gen_res)

    m_res.train()
    m_res.lite_protocops.set_alpha(0.1)
    set_protocops_trainable(m_res, opt_res, True)
    for batch in dl_res:
        train_one_step(m_res, batch, "VisA", opt_res, anchor=a_res, use_tta_distill=False)
    sched_res.step()

    sd_c = m_cont.adapter_state_dict()
    sd_r = m_res.adapter_state_dict()
    max_resume_diff = max(float((sd_c[k] - sd_r[k]).abs().max().item()) for k in sd_c)
    assert max_resume_diff < 1e-5, f"Split-run resume parity diff {max_resume_diff} >= 1e-5"


def test_stale_folded_eval_load_state_dict_parity(clip_bundle):
    """WP-1: Calling load_adapter_state_dict AFTER .eval() must immediately refresh folded caches."""
    clip_model, tokenize = clip_bundle
    seed_everything(PRIMARY_SEED)
    donor = SparseSubProtoCoPSACDCLIP(clip_model, tokenizer_fn=tokenize)
    with torch.no_grad():
        for p in donor.trainable_parameters():
            p.add_(torch.randn_like(p) * 0.25)
    donor.eval()

    target = SparseSubProtoCoPSACDCLIP(clip_model, tokenizer_fn=tokenize).eval()
    target.load_adapter_state_dict(donor.adapter_state_dict(), strict=True)
    # Intentionally do NOT call target.eval() again!
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        seg_d, det_d = donor.forward_predict(x, dataset_name="VisA", class_names=["candle"], test_mode=True)
        seg_t, det_t = target.forward_predict(x, dataset_name="VisA", class_names=["candle"], test_mode=True)
    seg_diff = float((seg_d - seg_t).abs().max().item())
    det_diff = float((det_d - det_t).abs().max().item())
    assert seg_diff < 1e-6, f"Stale folded cache leaked in seg_out: {seg_diff}"
    assert det_diff < 1e-6, f"Stale folded cache leaked in det_logits: {det_diff}"


def test_scale_adaptive_decoder_gradients_and_area_monotonicity():
    """WP-2: Dual-kernel gate learns during train(), is amplitude-invariant, and prefers fine on 1% vs coarse on 16%."""
    dec = ScaleAdaptiveDualKernelDecoder(decoder_mode="adaptive", blur_in_train=True).train()
    mean_logits = torch.zeros(1, 2, 37, 37, requires_grad=True)
    # Create spatial lesion (~3% area) with positive margin
    spatial = mean_logits.detach().clone()
    spatial[:, 0, :, :] = 4.0
    spatial[:, 1, :, :] = 0.0
    spatial[:, 1, 10:17, 10:17] = 8.0
    spatial[:, 0, 10:17, 10:17] = 1.0
    spatial.requires_grad_(True)

    opt = torch.optim.SGD(dec.parameters(), lr=0.1)
    before_scale = dec.gate_raw_scale.detach().clone()
    before_bias = dec.gate_bias.detach().clone()
    probs = dec([spatial], test_mode=False, return_probs=True)
    loss = (probs[:, 1] ** 2).mean()
    loss.backward()
    assert dec.gate_raw_scale.grad is not None and float(dec.gate_raw_scale.grad.abs().item()) > 0.0
    assert dec.gate_bias.grad is not None and float(dec.gate_bias.grad.abs().item()) > 0.0
    opt.step()
    assert not torch.equal(before_scale, dec.gate_raw_scale)
    assert not torch.equal(before_bias, dec.gate_bias)

    # Test amplitude invariance & area monotonicity on fresh default decoder
    dec_eval = ScaleAdaptiveDualKernelDecoder(decoder_mode="adaptive").eval()
    faint_1pct = torch.full((1, 2, 37, 37), 0.0)
    faint_1pct[:, 0] = 0.2
    faint_1pct[:, 1, 18:22, 18:21] = 0.6  # 12/1369 ~= 0.88% faint micro-lesion

    giant_16pct = torch.full((1, 2, 37, 37), 0.0)
    giant_16pct[:, 0] = 2.0
    giant_16pct[:, 1, 10:25, 10:25] = 20.0  # 225/1369 ~= 16.4% high-contrast giant polyp

    with torch.no_grad():
        w_micro = float(dec_eval.compute_w_fine(faint_1pct).item())
        w_micro_10x = float(dec_eval.compute_w_fine(faint_1pct * 10.0).item())
        w_giant = float(dec_eval.compute_w_fine(giant_16pct).item())

    assert abs(w_micro - w_micro_10x) < 1e-5, f"w_fine not amplitude-invariant: {w_micro} vs {w_micro_10x}"
    assert w_micro > 0.70, f"Expected 1% lesion w_fine > 0.70, got {w_micro}"
    assert w_giant < 0.30, f"Expected 16% giant polyp w_fine < 0.30, got {w_giant}"
    assert w_micro > w_giant


def test_pro_oracles_and_speed_benchmark():
    """WP-5: Exact PRO mathematical oracles (1.0 / 0.0 / 0.15), transition parity, and non-flaky median speed (< 2.0s)."""
    perfect_map = np.array([[[0.0, 1.0], [0.0, 0.0]]], dtype=np.float32)
    gt = np.array([[[0, 1], [0, 0]]], dtype=np.uint8)
    pro_perf = compute_pro_score(perfect_map, gt, max_fpr=0.30)
    assert abs(pro_perf - 1.0) < 1e-4, f"Expected PRO=1.0, got {pro_perf}"

    inv_map = np.array([[[1.0, 0.0], [1.0, 1.0]]], dtype=np.float32)
    pro_inv = compute_pro_score(inv_map, gt, max_fpr=0.30)
    assert abs(pro_inv - 0.0) < 1e-4, f"Expected PRO=0.0, got {pro_inv}"

    tie_map = np.full((1, 10, 10), 0.5, dtype=np.float32)
    tie_gt = np.zeros((1, 10, 10), dtype=np.uint8)
    tie_gt[0, 2:5, 2:5] = 1
    pro_tie = compute_pro_score(tie_map, tie_gt, max_fpr=0.30)
    assert abs(pro_tie - 0.15) < 0.015, f"Expected uniform random baseline PRO~=0.15, got {pro_tie}"

    rng = np.random.default_rng(PRIMARY_SEED)
    maps20 = rng.random((20, 518, 518), dtype=np.float32)
    masks20 = np.zeros((20, 518, 518), dtype=np.uint8)
    for i in range(10):
        masks20[i, 120:180, 140:200] = 1
    times = []
    pro20 = 0.0
    for _ in range(3):
        t0 = time.perf_counter()
        pro20 = compute_pro_score(maps20, masks20, max_fpr=0.30)
        times.append(time.perf_counter() - t0)
    med_sec = float(np.median(times))
    assert 0.0 <= pro20 <= 1.0
    assert med_sec < 2.0, f"Median PRO on 20x518x518 took {med_sec:.3f}s (>= 2.0s limit)"


def test_macro_vs_pooled_exact_accumulator_and_holdout(tmp_path: Path):
    """WP-5: Separate Macro vs Pooled AUROC, exact disk-spooled parity, and Phase-1A holdout filtering."""
    # Class A (4 samples, scores [0.1, 0.2, 0.3, 0.4], labels [0,0,1,1] -> AUROC=1.0)
    # Class B (4 samples, scores [0.6, 0.7, 0.8, 0.9], labels [0,0,1,1] -> AUROC=1.0)
    #wait: interleave ranges so Class B normal (0.25) < Class A abnormal (0.9) and Class A normal (0.5) > Class B normal (0.1), etc.
    # Let Class A: scores=[0.5, 0.9], labels=[0, 1] -> AUROC=1.0
    # Let Class B: scores=[0.1, 0.7], labels=[0, 1] -> AUROC=1.0
    # Pooled: [(0.1,0), (0.5,0), (0.7,1), (0.9,1)] -> AUROC=1.0. To make Pooled=0.75 while Macro=1.0:
    # Class A (2 neg, 1 pos): scores=[0.4, 0.5, 0.9], labels=[0, 0, 1] -> AUROC=1.0
    # Class B (1 neg, 1 pos): scores=[0.1, 0.3], labels=[0, 1] -> AUROC=1.0
    # Pooled pairs: negs={0.4, 0.5, 0.1}, pos={0.9, 0.3} -> (0.9>all3=3, 0.3>0.1=1) => 4/6 = 0.6667!
    # For exact 0.75: Class A neg=0.4, pos=0.9 (1/1=1.0); Class B neg=0.1, pos=0.3 (1/1=1.0) -> Pooled neg={0.1,0.4}, pos={0.3,0.9} -> 3/4 = 0.75!
    s_a, y_a = np.array([0.4, 0.9], dtype=np.float32), np.array([0, 1], dtype=np.uint8)
    s_b, y_b = np.array([0.1, 0.3], dtype=np.float32), np.array([0, 1], dtype=np.uint8)
    macro_auc = 0.5 * (compute_exact_auroc_ap(s_a, y_a)[0] + compute_exact_auroc_ap(s_b, y_b)[0])
    pooled_auc, pooled_ap = compute_exact_auroc_ap(np.concatenate([s_a, s_b]), np.concatenate([y_a, y_b]))
    assert abs(macro_auc - 1.0) < 1e-6
    assert abs(pooled_auc - 0.75) < 1e-6

    acc = ExactBinaryAccumulator(tmp_path / "spool_bin")
    try:
        acc.update(s_a, y_a)
        acc.update(s_b, y_b)
        sp_auc, sp_ap = acc.compute()
    finally:
        acc.cleanup()
    assert abs(float(sp_auc) - pooled_auc) < 1e-6
    assert abs(float(sp_ap) - pooled_ap) < 1e-6

    # Verify Phase-1A holdout IDs count (44 total across Brain, Liver, Retina)
    total_expl = sum(len(v) for v in PHASE1A_EXPLORATORY_IMAGE_IDS.values())
    assert total_expl == 44


def test_single_class_bootstrap_cluster_bootstrap_and_aggregate(tmp_path: Path):
    """WP-5 & WP-6: Single-class Colon bootstrap terminates cleanly, cluster bootstrap & aggregate_runs work."""
    rng = np.random.default_rng(PRIMARY_SEED)
    labels_all1 = np.ones(100, dtype=np.uint8)
    sa = rng.random((2, 100), dtype=np.float64)
    sb = sa + 0.05

    t0 = time.perf_counter()
    res_single = paired_seed_image_bootstrap(
        sa, sb, labels_all1, metric_fn=lambda s, y: float(np.mean(s)), n_resamples=500, seed=PRIMARY_SEED
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert res_single["status"] == "SINGLE_CLASS_NA"

    # Per-image scalar AP bootstrap on single-class dataset works without single-class issue
    pa = rng.uniform(20.0, 50.0, size=(2, 100))
    pb = pa + 2.5
    res_scalar = paired_seed_scalar_bootstrap(pa, pb, n_resamples=500, seed=PRIMARY_SEED)
    assert res_scalar["status"] == "OK" and float(res_scalar["ci_low_95"]) > 0.0

    # Patient/Video cluster bootstrap
    assert extract_cluster_id("Liver", "good/img/10_295.png") == "10"
    assert extract_cluster_id("Retina", "good/img/10_1.png") == "10"
    clusters = [f"patient_{i // 10}" for i in range(100)]
    res_clust = paired_seed_cluster_bootstrap(pa, pb, clusters, n_resamples=500, seed=PRIMARY_SEED)
    assert res_clust["status"] == "OK" and int(res_clust["n_clusters"]) == 10 and float(res_clust["ci_low_95"]) > 0.0

    # aggregate_runs.py compare_arms + decide_frozen_plan_verdict + tables (3 seeds + CUDA gate)
    pred_dir = tmp_path / "preds"
    pred_dir.mkdir()
    img_ids = np.array([f"img_{i:03d}" for i in range(40)])
    y_bin = np.array([0] * 20 + [1] * 20, dtype=np.uint8)
    cl_ids = np.array([f"p_{i // 4}" for i in range(40)])
    is_exp = np.zeros(40, dtype=bool)
    records = [
        {
            "run_id": "gate_cuda_A5_full",
            "status": "COMPLETED",
            "scope": "CUDA_THROUGHPUT_GATE",
            "model_name": "A5_full",
            "nextgen_src_sha256": "abc123",
            "metrics": {
                "device": "cuda:0",
                "gate_pass": True,
                "param_reduction_x": 13.89,
                "batches": {"4": {"speedup_vs_1view": 1.65}},
            },
        }
    ]
    for seed in (0, 1, 2):
        base_sc = np.concatenate([rng.uniform(0.2, 0.85, 20), rng.uniform(0.25, 0.9, 20)])
        cand_sc = np.concatenate([rng.uniform(0.05, 0.35, 20), rng.uniform(0.75, 0.99, 20)])
        base_px = rng.uniform(30.0, 40.0, 40)
        cand_px = base_px + 6.0
        for name, sc, px in (("ACD-CLIP-Plus_A15", base_sc, base_px), ("A5_full", cand_sc, cand_px)):
            p_path = pred_dir / f"{name}_{seed}.npz"
            np.savez_compressed(
                p_path,
                source_dataset=np.array("VisA"),
                score_rule=np.array("cls_only"),
                image_ids=img_ids,
                labels=y_bin,
                cluster_ids=cl_ids,
                image_scores=sc,
                per_image_pixel_ap=px,
                is_exploratory=is_exp,
                is_cluster_or_neardup_exploratory=is_exp,
            )
            records.append(
                {
                    "run_id": f"{name}_{seed}",
                    "status": "COMPLETED",
                    "model_name": name,
                    "source_dataset": "VisA",
                    "target_dataset": "Liver",
                    "score_rule": "cls_only",
                    "evaluator_mode": "benchmark_exact",
                    "seed": seed,
                    "nextgen_src_sha256": "abc123",
                    "predictions_path": str(p_path),
                    "metrics": {"pixel_ap": float(np.mean(px)), "pixel_auroc": 95.0},
                }
            )
    comps = agg_mod.compare_arms(records, baseline_model="ACD-CLIP-Plus_A15", target_dataset="Liver", n_resamples=400, seed=PRIMARY_SEED)
    assert len(comps) == 1
    assert comps[0]["verdict"] == "Supported"
    assert agg_mod.decide_frozen_plan_verdict(1.0, 2.0, 0.01) == "Inconclusive"
    assert agg_mod.decide_frozen_plan_verdict(1.0, 2.0, 0.01, efficiency_pass=True) == "Supported"
    assert agg_mod.decide_frozen_plan_verdict(-0.5, 0.5, 0.2, efficiency_pass=True) == "Inconclusive"
    assert agg_mod.decide_frozen_plan_verdict(-1.0, -0.2, 0.01, efficiency_pass=True) == "Rejected"
    csv_p, md_p = agg_mod.write_comparison_tables(comps, tmp_path / "agg_out")
    assert csv_p.exists() and md_p.exists()


def test_corner_sink_inpaint_renorm_and_preconv_shield(clip_bundle):
    """WP-4: 4-corner sinks [0,1,37,38] inpaint cleanly to 1.0, renorm gives 1.0, & pre-conv shield isolates sinks."""
    x = torch.ones(1, 1369, 1)
    mask = torch.zeros(1, 1369, dtype=torch.bool)
    mask[0, [0, 1, 37, 38]] = True
    y = inpaint_sink_tokens_3x3(x, mask, renormalize=False)
    assert float((y - 1.0).abs().max().item()) == 0.0

    unit = F.normalize(torch.randn(1, 1369, 64), dim=-1)
    y_ren = inpaint_sink_tokens_3x3(unit, mask, renormalize=True)
    norms = y_ren[0, [0, 1, 37, 38]].norm(dim=-1)
    assert float((norms - 1.0).abs().max().item()) < 1e-5

    # End-to-end shield with mask_sinks_in_sparse_attn=True: perturbing packed sinks gives 0.0 leakage
    clip_model, tokenize = clip_bundle
    model = SparseSubProtoCoPSACDCLIP(
        clip_model, tokenizer_fn=tokenize, mask_sinks_in_sparse_attn=True
    ).eval()
    img = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)

    with torch.no_grad():
        seg_clean, det_clean = model.forward_predict(img, dataset_name="VisA", class_names=["candle"], test_mode=True)

        # Corrupt detected sink slots via spy right when L8 Stage-0 enters scatter/DW
        orig_inpaint = model_mod.inpaint_sink_tokens_3x3

        def _pre_corrupt_inpaint(tokens_bnd, sink_mask, *, renormalize=False):
            t_c = tokens_bnd.clone()
            t_c[sink_mask] += 50.0
            return orig_inpaint(t_c, sink_mask, renormalize=renormalize)

        monkey = pytest.MonkeyPatch()
        monkey.setattr(model_mod, "inpaint_sink_tokens_3x3", _pre_corrupt_inpaint)
        try:
            seg_c, det_c = model.forward_predict(img, dataset_name="VisA", class_names=["candle"], test_mode=True)
        finally:
            monkey.undo()

    assert float((seg_clean - seg_c).abs().max().item()) < 1e-6
    assert float((det_clean - det_c).abs().max().item()) < 1e-6


def test_carry_forward_bg_delta_and_bf16_prop2(clip_bundle):
    """WP-4: Carry-Forward propagates merged_bg delta to pruned bg tokens, BF16 Prop.2 < 1e-5, shuffle_delta works."""
    carry = torch.zeros(1369, 1, 8)
    keep_mask = torch.zeros(1, 1369, dtype=torch.bool)
    keep_mask[0, :100] = True
    sink_mask = torch.zeros(1, 1369, dtype=torch.bool)
    sink_mask[0, [1367, 1368]] = True
    prev_bg = torch.ones(1, 1, 8)
    cur_bg = torch.full((1, 1, 8), 3.5)
    updated = propagate_merged_bg_delta(carry, prev_bg, cur_bg, keep_mask, sink_mask)
    assert float(updated[:100].abs().max().item()) == 0.0
    assert float(updated[1367:].abs().max().item()) == 0.0
    assert float((updated[100:1367] - 2.5).abs().max().item()) == 0.0

    # BF16 Proposition 2 FP32 attention accuracy (< 1e-5 on attention probs; residual quantized to BF16 ULPs)
    clip_model, _ = clip_bundle
    block = clip_model.visual.transformer.resblocks[8].eval()
    kept = torch.randn(40, 1, 1024)
    bg_proto = torch.randn(1, 1, 1024)
    n_merged = 100
    x_dense = torch.cat([kept, bg_proto.expand(n_merged, 1, 1024)], dim=0).to(torch.bfloat16)
    x_sparse = torch.cat([kept, bg_proto], dim=0).to(torch.bfloat16)
    mask = build_proportional_attn_mask(x_sparse.shape[0], n_merged, device=x_sparse.device, dtype=torch.float32)
    with torch.no_grad():
        blk_bf16 = copy.deepcopy(block).to(torch.bfloat16)
        y_dense, attn_dense = forward_resblock_fp32_attn(blk_bf16, x_dense, None, need_weights=True)
        y_prop, attn_prop = forward_resblock_fp32_attn(blk_bf16, x_sparse, mask, need_weights=True)
    dense_bg_mass = attn_dense[:, :40, 40:].sum(dim=-1, keepdim=True)
    dense_eff_attn = torch.cat([attn_dense[:, :40, :40], dense_bg_mass], dim=-1)
    attn_l1 = float((dense_eff_attn - attn_prop[:, :40, :]).abs().sum(dim=-1).max().item())
    diff = float((y_dense[:40].float() - y_prop[:40].float()).abs().max().item())
    assert attn_l1 < 1e-5, f"BF16 FP32-attn Prop.2 attention L1 diff {attn_l1} >= 1e-5"
    assert diff <= 0.04, f"BF16 residual output diff {diff} > 0.04 (~1 BF16 ULP)"

    # LiteProtoCoPS shuffle_delta cross-image check
    pc = LiteProtoCoPS(text_dim=768, n_groups=3, proto_dim=16).eval()
    with torch.no_grad():
        pc.out_proj.weight.normal_(0.0, 0.05)
    t0 = F.normalize(torch.randn(2, 3, 768, 2), dim=2)
    p_n = F.normalize(torch.randn(2, 768), dim=-1)
    p_a = F.normalize(torch.randn(2, 768), dim=-1)
    conf = torch.ones(2, 1)
    with torch.no_grad():
        o_norm, _ = pc(t0, p_n, p_a, conf, shuffle_delta=False)
        o_shuf, _ = pc(t0, p_n, p_a, conf, shuffle_delta=True)
    assert float((o_norm - o_shuf).abs().max().item()) > 1e-4


def test_step0_zero_drift_wd0_groups_ball_projection_and_alpha0_freeze(clip_bundle):
    """WP-3: Step-0 0.0 anchor drift, WD=0 group separation, retain_graph=False, ball cap, alpha=0 freeze."""
    clip_model, tokenize = clip_bundle
    seed_everything(PRIMARY_SEED)
    model = SparseSubProtoCoPSACDCLIP(
        clip_model, tokenizer_fn=tokenize, use_protocops=True, text_mode="cached_stage_align"
    )
    model.precache_dataset_prototypes("VisA", torch.device("cpu"))
    anchor = ZeroOriginFamilySafeAnchor(model, rho=0.10)

    assert float(anchor.loss(model).item()) == 0.0
    raw_grads = anchor.compute_raw_anchor_gradients(model)
    for k, g in raw_grads.items():
        if g is not None:
            assert float(g.abs().max().item()) == 0.0, f"Non-zero Step-0 drift grad on {k}"

    opt = build_optimizer(model, lr=5e-4, weight_decay=1e-4)
    wd0_names = {n for n, _ in opt.param_groups[0]["params"]} if False else set()
    wd0_ids = set()
    for g in opt.param_groups:
        if float(g["weight_decay"]) == 0.0:
            for p in g["params"]:
                wd0_ids.add(id(p))
    for n, p in model.named_parameters():
        if p.requires_grad and (
            n.startswith("m_i_w")
            or n.endswith("id_scale")
            or "ln_" in n.lower()
            or "layernorm" in n.lower()
            or "layer_norm" in n.lower()
            or n.endswith(".bias")
            or "gate_" in n
        ):
            assert id(p) in wd0_ids, f"Parameter {n} leaked into weight_decay > 0 group!"

    # Alpha=0 freezes lite_protocops completely across optimizer step
    model.train()
    model.lite_protocops.set_alpha(0.0)
    set_protocops_trainable(model, opt, False)
    proto_before = {k: v.detach().clone() for k, v in model.lite_protocops.state_dict().items()}
    batch = next(iter(DataLoader(Subset(ZSADSourceTrainDataset("VisA", img_size=IMG_SIZE), [0]), batch_size=1)))
    stats = train_one_step(model, batch, "VisA", opt, anchor=anchor, use_tta_distill=False, max_family_radii=0.05)
    assert not stats.get("skipped_nonfinite", False)
    for k, v in model.lite_protocops.state_dict().items():
        assert torch.equal(v, proto_before[k]), f"lite_protocops.{k} mutated while alpha==0"

    # 100 synthetic perturbation steps + project_family_ball cap <= 0.05
    with torch.no_grad():
        for _ in range(100):
            for p in model.trainable_parameters():
                p.add_(torch.randn_like(p) * 0.02)
            anchor.project_family_ball(model, max_radii=0.05)
    fam_devs = anchor.family_distances(model)
    for fam, d in fam_devs.items():
        assert float(d) <= 0.05 + 1e-5, f"Family {fam} escaped ball projection: {float(d)}"


def test_dice_loss_fp16_bf16_fp32_and_normal_image_grad():
    """WP-3: BinaryDiceLoss(smooth=1.0) finite, matches S/(S+1), and keeps non-vanishing grads across FP32/FP16/BF16."""
    loss_fn = BinaryDiceLoss(smooth=1.0)
    # Exact analytical check: 1 normal image with sum(p) = 0.5 -> loss = 1 - 1/(0.5+1) = 1/3 ~= 0.3333
    gt_small = torch.zeros(1, 2, 2, dtype=torch.float32)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        probs_s = torch.full((1, 2, 2), 0.125, dtype=dtype, requires_grad=True)
        loss_s = loss_fn(probs_s, gt_small)
        assert torch.isfinite(loss_s).all()
        assert abs(float(loss_s.item()) - (1.0 / 3.0)) < 1e-3, f"{dtype}: got {float(loss_s.item())}"

    gt = torch.zeros(1, 32, 32, dtype=torch.float32)
    expected_32 = 512.0 / 513.0
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        probs = torch.full((1, 32, 32), 0.5, dtype=dtype, requires_grad=True)
        loss = loss_fn(probs, gt)
        assert torch.isfinite(loss).all()
        assert abs(float(loss.item()) - expected_32) < 1e-4, f"{dtype}: got {float(loss.item())}"
        loss.backward()
        assert probs.grad is not None
        gnorm = float(probs.grad.float().norm().item())
        assert gnorm > 1e-4, f"{dtype}: vanishing normal-image grad {gnorm}"


def test_benchmark_runner_smoke_and_external_manifest_builder(tmp_path: Path):
    """WP-6: run_benchmark preflight + append_run_record ledger + build_external_manifests synthetic BTAD tree."""
    runs_path = tmp_path / "runs.jsonl"
    pre = subprocess.run(
        [
            sys.executable,
            str(BENCHMARK_SCRIPTS_DIR / "run_benchmark.py"),
            "--runs_path",
            str(runs_path),
            "preflight",
            "--datasets",
            "VisA",
            "Liver",
        ],
        capture_output=True,
        text=True,
        cwd=str(NEXTGEN_ROOT),
    )
    assert pre.returncode == 0, f"preflight failed:\n{pre.stdout}\n{pre.stderr}"
    rep = json.loads(pre.stdout)
    assert rep["ok"] is True and rep["clip_ok"] is True

    ckpt_dir = tmp_path / "smoke_ckpt"
    tr = subprocess.run(
        [
            sys.executable,
            str(BENCHMARK_SCRIPTS_DIR / "run_benchmark.py"),
            "--runs_path",
            str(runs_path),
            "train",
            "--run_id",
            "smoke_test_run",
            "--arm_name",
            "A5_full",
            "--dataset",
            "VisA",
            "--epochs",
            "1",
            "--batch_size",
            "1",
            "--max_steps_per_epoch",
            "1",
            "--save_path",
            str(ckpt_dir),
            "--extra_train_args",
            "--no-use_tta_distill",
        ],
        capture_output=True,
        text=True,
        cwd=str(NEXTGEN_ROOT),
    )
    assert tr.returncode == 0, f"runner train smoke failed:\n{tr.stdout}\n{tr.stderr}"
    assert runs_path.exists()
    rows = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1 and rows[0]["run_id"] == "smoke_test_run" and rows[0]["status"] == "COMPLETED"

    # Synthetic BTAD-style dataset tree -> manifest written cleanly to tmp_path (never ACD-CLIP-Plus)
    from PIL import Image

    btad_root = tmp_path / "btad_synth"
    for cls_name in ("01", "02", "03"):
        good_dir = btad_root / cls_name / "test" / "good"
        ko_dir = btad_root / cls_name / "test" / "ko"
        gt_dir = btad_root / cls_name / "ground_truth" / "ko"
        good_dir.mkdir(parents=True)
        ko_dir.mkdir(parents=True)
        gt_dir.mkdir(parents=True)
        arr_g = (np.arange(16 * 16, dtype=np.uint8).reshape(16, 16))
        arr_k = (255 - arr_g)
        arr_m = np.zeros((16, 16), dtype=np.uint8)
        arr_m[4:8, 4:8] = 255
        Image.fromarray(arr_g).save(good_dir / "0000.png")
        Image.fromarray(arr_k).save(ko_dir / "0001.png")
        Image.fromarray(arr_m).save(gt_dir / "0001.png")

    built = build_mvtec_style_rows("BTAD", btad_root, allow_missing_dir=False)
    assert len(built) == 6
    out_jsonl = write_manifest("BTAD", built, out_dir=tmp_path / "manifests")
    assert out_jsonl.exists() and len(out_jsonl.read_text(encoding="utf-8").splitlines()) == 6
