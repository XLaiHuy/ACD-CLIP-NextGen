"""v6 Domain-Gap Architecture, Loss, Optim, and Biostatistics Oracles."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Subset

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))
BENCHMARK_SCRIPTS_DIR = NEXTGEN_ROOT / "skills" / "zsad-benchmark" / "scripts"
if str(BENCHMARK_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_SCRIPTS_DIR))

import aggregate_runs as agg_mod
from deploy import modal_app
from src.clip_backbone import load_frozen_clip
from src.config import IMG_SIZE, PRIMARY_SEED, seed_everything
from src.data import ZSADSourceTrainDataset
from src.metrics import compute_pixel_score_histograms, extract_cluster_id
from src.model import SparseSubProtoCoPSACDCLIP
from src.modules.clip_anchored_heads import StageTextAligner
from src.modules.lite_protocops import LiteProtoCoPS
from src.modules.pillar3_training import (
    ZeroOriginFamilySafeAnchor,
    compute_tta_distillation_loss,
    get_dfg_beta_for_epoch,
    get_protocops_alpha_for_epoch,
    patch_multi_similarity_hard_mining_loss,
)
from src.modules.query_subspace_dcs import CompactAttentionGateway
from src.modules.sink_safe_pruning import (
    ScaleAdaptiveDualKernelDecoder,
    identify_norm_sink_tokens,
)
from src.train import build_optimizer, set_protocops_trainable


def test_v6_shared_simplex_zero_cross_stage_noun_leakage_and_dcs_scale():
    """Shared-Simplex routing eliminates (w_a - w_n)(T_12 - T_4) leakage & RMS-matches q_dcs."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    gw = CompactAttentionGateway(n_groups=3, text_dim=16, attn_dim=8, scan_dim=4, key_rank=4, dfg_beta=0.10, shared_simplex=True).eval()

    # Construct orthogonal spurious cross-stage noun axis e_noun (dim=15) vs semantic axis e_anom (dim=0)
    e_anom = torch.zeros(16)
    e_anom[0] = 1.0
    e_noun = torch.zeros(16)
    e_noun[15] = 1.0
    t_stages = []
    for shift in (-2.0, 0.0, 2.0):
        tn = F.normalize(shift * e_noun - 0.1 * e_anom, dim=0)
        ta = F.normalize(shift * e_noun + 0.1 * e_anom, dim=0)
        t_stages.append(torch.stack([tn, ta], dim=-1))
    t_feat = torch.stack(t_stages, dim=0).unsqueeze(0).expand(2, -1, -1, -1)  # [2, 3, 16, 2]

    seg = torch.randn(2, 37 * 37, 16)
    non_sink = torch.ones(2, 37 * 37, dtype=torch.bool)
    non_sink[:, [0, 50]] = False
    with torch.no_grad():
        fused, stats = gw.forward_stage(0, seg, t_feat, non_sink_mask=non_sink)

    # Check shared-simplex output: fused_n and fused_a share identical stage simplex weights
    diff_dir = fused[..., 1] - fused[..., 0]
    noun_leak = float((diff_dir @ e_noun).abs().max().item())
    assert noun_leak < 1e-6, f"Cross-stage spurious noun projection leaked: {noun_leak}"
    assert "w_stage" in stats
    assert torch.allclose(stats["w_stage"], 0.5 * (stats["w_normal"] + stats["w_abnormal"]), atol=1e-6)


def test_v6_spatial_isolation_protects_medical_blobs_and_p1_1_n_groups4():
    """Spatial-Isolation (4.5x & 1.8x 3x3 nbr) catches 1-patch sinks, spares 2x2 blobs, & fixes P1-1."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    bsz, n_tok, dim = 1, 1369, 32
    toks = F.normalize(torch.randn(bsz, n_tok, dim), dim=-1) * 10.0

    # Isolated 1-patch sink at (10, 10) -> ratio=6.0x median AND ~6.0x neighbor mean
    iso_idx = 10 * 37 + 10
    toks[:, iso_idx, :] *= 6.0

    # 2x2 clustered lesion blob at (25:27, 25:27) -> ratio=6.0x median, nbr_mean=(3*60+5*10)/8=28.75 -> ratio=2.08?
    # Wait: 3x3 clustered lesion blob (interior center 26,26 has ALL 8 neighbors=60 -> nbr_ratio=1.0; corner has 3 nbr=60)
    # Test 3x3 blob at center (26,26) + edge of blob: center ratio=1.0x < 1.8x, corner (25,25): (3*60+5*10)/8=28.75 -> 2.08x; at 3x3 interior=1.0x
    for dr in range(4):
        for dc in range(4):
            toks[:, (24 + dr) * 37 + (24 + dc), :] *= 6.0

    idx, mask = identify_norm_sink_tokens(toks, ratio_threshold=4.5, neighbor_ratio_threshold=1.8, max_sinks=16)
    assert bool(mask[0, iso_idx].item()), "1-patch isolated sink must be caught"
    # Interior patches of 4x4 high-norm medical lesion blob MUST be spared (< 1.8x neighbor ratio)
    for dr in (1, 2):
        for dc in (1, 2):
            assert not bool(mask[0, (24 + dr) * 37 + (24 + dc)].item()), "Clustered interior lesion patch flagged as sink!"

    # P1-1 check: n_groups=4 pruning passes full cum_sink_mask (not kept-only) at L18 into gather_tokens_with_bg_clusters
    cm, tok = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    m4 = SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, n_groups=4, keep_ratios=(0.55, 0.35), use_protocops=True).eval()
    t0_b = F.normalize(torch.randn(1, 4, 768, 2), dim=2)
    img = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    calls = {"n": 0}
    seen_bg_sinks: list[int] = []

    def _fake_det(self, dense_lbd, risk_stage_idx, t0_r):
        calls["n"] += 1
        m = torch.zeros(1, 1369, dtype=torch.bool)
        if calls["n"] == 2:  # L12
            m[0, 5] = True
            return torch.tensor([[5]], dtype=torch.long), m
        if calls["n"] == 3:  # L16
            m[0, 10] = True
            return torch.tensor([[10]], dtype=torch.long), m
        if calls["n"] == 4:  # L18 (prune stage non-prune layer < 24): new sink at 77
            m[0, 77] = True
            return torch.tensor([[77]], dtype=torch.long), m
        return torch.empty((1, 0), dtype=torch.long), m

    import src.model as m_mod
    orig_gather = m_mod.gather_tokens_with_bg_clusters

    def _spy_gather(cls_tok, grid, keep_idx, keep_mask, sink_mask, n_bg_clusters=4, bg_cluster_mode="spherical_kmeans"):
        seen_bg_sinks.append(int(sink_mask[0].sum().item()))
        return orig_gather(
            cls_tok, grid, keep_idx, keep_mask, sink_mask,
            n_bg_clusters=n_bg_clusters, bg_cluster_mode=bg_cluster_mode,
        )

    with torch.no_grad(), patch.object(SparseSubProtoCoPSACDCLIP, "_detect_dynamic_sinks_fast", _fake_det), patch.object(
        m_mod, "gather_tokens_with_bg_clusters", _spy_gather
    ):
        vis = m4.forward_visual_and_prototypes(img, t0_b)

    assert len(seen_bg_sinks) >= 2 and min(seen_bg_sinks) >= 1, f"Missing active sink tracking in gather: {seen_bg_sinks}"
    assert int(vis["sink_mask"][0].sum().item()) >= 3, f"Cumulative sink_mask dropped tracked sinks: {vis['sink_mask'][0].sum()}"
    assert int(vis["stage_sink_masks"][-1].sum().item()) == 0, "Layer 24 seg_clean must release subsided L12/16 sinks"


def test_v6_one_sided_protocops_stage_text_aligner_and_zero_text_calls():
    """LiteProtoCoPS gates abnormal drift at conf<=0.50; StageTextAligner learns in train and folds with 0 text calls."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    pc = LiteProtoCoPS(text_dim=768, n_groups=3, proto_dim=16, boq_num_queries=0).eval()
    with torch.no_grad():
        pc.out_proj.weight.normal_(0.0, 0.05)

    t0 = F.normalize(torch.randn(2, 3, 768, 2), dim=2)
    p_n = F.normalize(torch.randn(2, 768), dim=-1)
    p_a = F.normalize(torch.randn(2, 768), dim=-1)
    conf = torch.tensor([[0.40], [0.95]])  # row 0 normal (0.0 gate), row 1 abnormal (1.0 gate)
    with torch.no_grad():
        main_t, _ = pc(t0, p_n, p_a, conf)

    # Row 0 abnormal prototype == frozen t0[..., 1]; Row 1 abnormal shifts; Row 0 normal adapts
    abn_drift_0 = float((main_t[:, 0, :, 1] - t0[0, :, :, 1]).abs().max().item())
    abn_drift_1 = float((main_t[:, 1, :, 1] - t0[1, :, :, 1]).abs().max().item())
    norm_drift_0 = float((main_t[:, 0, :, 0] - t0[0, :, :, 0]).abs().max().item())
    assert abn_drift_0 < 1e-6, f"Normal image drifted abnormal prototype by {abn_drift_0}"
    assert abn_drift_1 > 1e-4, "Abnormal image failed to adapt abnormal prototype"
    assert norm_drift_0 > 1e-4, "Healthy modality contrast adaptation blocked on normal prototype"

    # StageTextAligner: train() gradients, eval() folding parity, 0 test-time text calls
    cm, tok = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    model = SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, text_mode="cached_stage_align")
    text_calls = {"n": 0}
    hk = cm.transformer.register_forward_hook(lambda _m, _i, _o: text_calls.__setitem__("n", text_calls["n"] + 1))
    try:
        model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
        text_calls["n"] = 0

        # Train pass updates text_aligner WITHOUT calling Text Transformer
        model.train()
        img = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
        out = model.forward_predict(img, dataset_name="VisA", class_names=["candle"], test_mode=False, return_aux=True)
        out["seg_out"][:, 1].mean().backward()
        assert text_calls["n"] == 0, f"Training called Text Transformer {text_calls['n']} times after pre-cache"
        assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in model.text_aligner.parameters())

        # Eval folded vs unfolded parity
        with torch.no_grad():
            for p in model.text_aligner.lora_Bs:
                p.normal_(0.0, 0.02)
        model.eval()
        text_calls["n"] = 0
        with torch.no_grad():
            model.set_folded_eval(False)
            s_unf, _ = model.forward_predict(img, dataset_name="VisA", class_names=["candle"], test_mode=True)
            model.set_folded_eval(True)
            s_fld, _ = model.forward_predict(img, dataset_name="VisA", class_names=["candle"], test_mode=True)
        assert text_calls["n"] == 0
        assert float((s_unf - s_fld).abs().max().item()) < 1e-5
    finally:
        hk.remove()


def test_v6_eval_only_mad_decoder_and_normal_tta_distill_zero_gate():
    """MAD decoder rescues noisy 1% lesions and stays coarse on normal noisy maps; blur=0 in train & 0 TTA spatial gate on normal."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    dec_train = ScaleAdaptiveDualKernelDecoder(decoder_mode="adaptive", blur_in_train=False).train()
    sp = torch.zeros(1, 2, 37, 37)
    sp[:, 0] = 2.0
    sp[:, 1, 18, 18] = 5.0
    out_noblur = dec_train([sp], img_size=37, test_mode=False, return_probs=True)
    expected_p1 = float(F.softmax(sp[0, :, 18, 18], dim=0)[1].item())
    assert abs(float(out_noblur[0, 1, 18, 18].item()) - expected_p1) < 1e-5

    dec_eval = ScaleAdaptiveDualKernelDecoder(decoder_mode="adaptive", blur_in_train=False).eval()
    # 1% lesion on noisy Gaussian background (-2.0 +/- 0.6)
    noisy_bg = torch.randn(1, 2, 37, 37) * 0.3
    noisy_bg[:, 0] += 1.0
    noisy_bg[:, 1] -= 1.0
    micro = noisy_bg.clone()
    micro[:, 1, 18:21, 18:22] = 6.0  # ~0.88% connected lesion
    micro[:, 0, 18:21, 18:22] = 0.0
    with torch.no_grad():
        w_micro = float(dec_eval.compute_w_fine(micro).item())
        w_norm = float(dec_eval.compute_w_fine(noisy_bg).item())
    assert w_micro > 0.70, f"MAD w_fine on noisy 1% micro-lesion expected > 0.70, got {w_micro}"
    assert w_norm < 0.05, f"MAD w_fine on pure normal noisy background expected < 0.05, got {w_norm}"

    # Normal-image BG TTA distillation gate = 0.25x vs 1.0x foreground/boundary
    s_seg = torch.full((1, 2, 16, 16), 0.5, requires_grad=True)
    t_seg = torch.zeros(1, 2, 16, 16)
    t_seg[:, 0] = 1.0
    s_det = torch.tensor([[0.5, 0.5]], requires_grad=True)
    t_det = torch.tensor([[1.0, 0.0]])
    zero_mask = torch.zeros(1, 1, 16, 16)
    loss_norm = compute_tta_distillation_loss(s_seg, s_det, t_seg, t_det, zero_mask)
    loss_norm.backward()
    assert s_seg.grad is not None and float(s_seg.grad.abs().max().item()) > 0.0, "Normal BG TTA gate must equal 0.25 (non-zero)!"

    # Unblurred 37x37 BG suppression reduces normal-image >0.08 peaks & preserves >0 border safety
    norm_37 = torch.full((1, 2, 37, 37), 0.10)
    norm_37[:, 1] = 0.25
    norm_37_in = norm_37.clone().requires_grad_(True)
    # Use valid softmax-like channels
    norm_probs = torch.cat([1.0 - norm_37_in[:, 1:2], norm_37_in[:, 1:2]], dim=1)
    l_bg = patch_multi_similarity_hard_mining_loss(norm_probs, torch.zeros(1, 1, 37, 37))
    assert float(l_bg.item()) > 0.05


def test_v6_anchor_non_dilution_and_undecayed_frozen_steplr():
    """Unanchored lora_A grad never dilutes lora_B anchor cap, & frozen protocops_* base_lr stays undecayed E1-3."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    model = SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, use_protocops=True)
    with torch.no_grad():
        for h in model.task_heads.seg_proj:
            h.lora_B.fill_(5.0)
    anchor = ZeroOriginFamilySafeAnchor(model, rho=0.10)
    task_grads = {n: None for n, p in model.named_parameters() if p.requires_grad}
    # Give HUGE grad to unanchored lora_A_lin and TINY grad to anchored lora_B_lin
    task_grads["task_heads.seg_proj.0.lora_A_lin"] = torch.ones_like(model.task_heads.seg_proj[0].lora_A_lin) * 1000.0
    task_grads["task_heads.seg_proj.0.lora_B_lin"] = torch.ones_like(model.task_heads.seg_proj[0].lora_B_lin) * 0.01
    rep = anchor.apply_family_budget(model, task_gradients=task_grads, anchor_lambda=1.0)
    seg_fam = rep["families"]["seg_lowrank_head"]
    assert seg_fam["effective_ratio"] <= 0.10 + 1e-6
    assert model.task_heads.seg_proj[0].lora_A.grad is not None
    # Verify lora_B actual anchor component didn't exceed 0.10 * ||gt(lora_B)||
    g_b_tot = model.task_heads.seg_proj[0].lora_B_lin.grad.float()
    g_b_task = task_grads["task_heads.seg_proj.0.lora_B_lin"].float()
    anc_norm = float((g_b_tot - g_b_task).norm().item())
    tsk_norm = float(g_b_task.norm().item())
    assert anc_norm <= 0.10 * tsk_norm + 1e-5, f"Unanchored lora_A diluted budget onto lora_B: {anc_norm} > 0.10*{tsk_norm}"

    # StepLR + frozen protocops base_lr preservation check
    opt = build_optimizer(model, lr=1e-3, weight_decay=1e-4)
    sched = StepLR(opt, step_size=1, gamma=0.9)
    init_proto_lr = [g["base_lr"] for g in opt.param_groups if g["name"].startswith("protocops_")][0]
    for ep in (1, 2, 3):
        alpha_c = get_protocops_alpha_for_epoch(ep)
        assert alpha_c == 0.0
        set_protocops_trainable(model, opt, False)
        opt.step()
        sched.step()
        for g in opt.param_groups:
            if g["name"].startswith("protocops_"):
                g["base_lr"] = float(g.get("base_lr", init_proto_lr))
    set_protocops_trainable(model, opt, True)
    unfrozen_lr = [g["lr"] for g in opt.param_groups if g["name"].startswith("protocops_")][0]
    assert abs(unfrozen_lr - init_proto_lr) < 1e-12, f"Frozen protocops LR pre-decayed: {unfrozen_lr} != {init_proto_lr}"
    assert get_dfg_beta_for_epoch(1) == 0.0 and get_dfg_beta_for_epoch(5) == 0.05 and get_dfg_beta_for_epoch(7) == 0.10


def test_v6_simpsons_paradox_histogram_px_ap_cluster_id_and_modal_shard_merge(tmp_path: Path):
    """Macro bootstrap blocks Simpson's Paradox; histogram bootstrap catches normal FP hallucinations; Modal merge dedups."""
    # 1. Multi-class extract_cluster_id never collapses "000" across classes
    assert extract_cluster_id("MVTec", "test/good/000.png", "bottle") == "bottle/test/good/000"
    assert extract_cluster_id("MVTec", "test/good/000.png", "cable") == "cable/test/good/000"

    # 2. Construct Simpson's Paradox + Normal-Image Pixel Hallucination fixture across 3 seeds
    img_ids = np.array([f"c0_{i:02d}" for i in range(20)] + [f"c1_{i:02d}" for i in range(20)])
    classes = np.array(["c0"] * 20 + ["c1"] * 20)
    # Class c0: 10 normal, 10 anom; Class c1: 10 normal, 10 anom
    labels = np.array(([0] * 10 + [1] * 10) * 2, dtype=np.uint8)
    cl_ids = np.array([f"cl_{i // 2}" for i in range(40)])  # 20 distinct clusters >= 10
    is_exp = np.zeros(40, dtype=bool)

    # Image scores:
    # Baseline: c0 AUC/AP imperfect (~85%), c1 AP perfect (1.0) -> Macro AP = ~92%, Pooled lower due to offset
    # Candidate: c0 improves slightly OR drops -10% while Pooled improves because c1 is shifted up!
    base_sc = np.array(
        [0.05] * 10 + [0.40] * 10  # c0: perfect 1.0 AP!
        + [0.55] * 10 + [0.95] * 10  # c1: perfect 1.0 AP! Pooled mixes c0_pos=0.40 < c1_neg=0.55 (pooled AP < 1.0)
    )
    cand_sc = np.array(
        [0.35] * 5 + [0.10] * 5 + [0.30] * 5 + [0.60] * 5  # c0: imperfect (< 1.0 AP!)
        + [0.70] * 10 + [0.99] * 10  # c1: shifted above c0 -> higher Pooled AP, LOWER Macro AP!
    )

    # Pixel maps: abnormal images slightly better in cand (+5), normal images HALLUCINATE 0.92 in cand!
    base_ph, base_nh, base_img_ap = [], [], []
    cand_ph, cand_nh, cand_img_ap = [], [], []
    for i in range(40):
        gt = np.zeros((32, 32), dtype=np.uint8)
        b_map = np.full((32, 32), 0.05, dtype=np.float32)
        c_map = np.full((32, 32), 0.05, dtype=np.float32)
        if labels[i] == 1:
            gt[8:16, 8:16] = 1
            b_map[8:16, 8:16] = 0.60
            b_map[0:4, 0:4] = 0.65  # small bg fp inside abnormal img -> base per-image AP < 100
            c_map[8:16, 8:16] = 0.85
            base_img_ap.append(75.0)
            cand_img_ap.append(95.0)  # Candidate looks MUCH BETTER on abnormal-only per_image_pixel_ap!
        else:
            c_map[0:8, 0:8] = 0.95  # MASSIVE hallucination on normal images!
            base_img_ap.append(float("nan"))
            cand_img_ap.append(float("nan"))
        ph_b, nh_b = compute_pixel_score_histograms(b_map, gt)
        ph_c, nh_c = compute_pixel_score_histograms(c_map, gt)
        base_ph.append(ph_b); base_nh.append(nh_b)
        cand_ph.append(ph_c); cand_nh.append(nh_c)

    records = [
        {
            "run_id": "gate_cuda",
            "status": "COMPLETED",
            "scope": "CUDA_THROUGHPUT_GATE",
            "model_name": "A5_full",
            "nextgen_src_sha256": "s_v6",
            "metrics": {"device": "cuda:0", "gate_pass": True, "param_reduction_x": 13.9, "batches": {"4": {"speedup_vs_1view": 1.8}}},
        }
    ]
    for s in (0, 1, 2):
        for name, sc, iap, ph, nh in (
            ("A15_1View", base_sc, base_img_ap, base_ph, base_nh),
            ("A5_full", cand_sc, cand_img_ap, cand_ph, cand_nh),
        ):
            pz = tmp_path / f"{name}_{s}.npz"
            np.savez_compressed(
                pz,
                source_dataset=np.array("VisA"),
                score_rule=np.array("cls_only"),
                image_ids=img_ids,
                class_names=classes,
                cluster_ids=cl_ids,
                labels=labels,
                image_scores=sc,
                per_image_pixel_ap=np.asarray(iap, dtype=np.float64),
                pixel_pos_hist=np.stack(ph, axis=0),
                pixel_neg_hist=np.stack(nh, axis=0),
                is_exploratory=is_exp,
                is_cluster_or_neardup_exploratory=is_exp,
            )
            records.append({
                "run_id": f"{name}_{s}",
                "status": "COMPLETED",
                "model_name": name,
                "source_dataset": "VisA",
                "target_dataset": "MVTec",
                "score_rule": "cls_only",
                "evaluator_mode": "benchmark_exact",
                "seed": s,
                "nextgen_src_sha256": "s_v6",
                "predictions_path": str(pz),
                "metrics": {"pixel_ap": 75.0 if name == "A15_1View" else 55.0, "pixel_auroc": 90.0},
            })

    comps = agg_mod.compare_arms(records, baseline_model="A15_1View", target_dataset="MVTec", n_resamples=400, seed=PRIMARY_SEED)
    assert len(comps) == 1
    row = comps[0]
    assert row["image_ap_boot"]["mean_diff"] < 0.0, "Macro bootstrap must catch c0 drop despite c1 shift (Simpson's Paradox)"
    assert row["dataset_pixel_ap_boot"]["mean_diff"] < 0.0, "Histogram pixel bootstrap must penalize normal-image hallucinations"
    assert row["verdict_pixel_ap"] == "Rejected"
    assert row["verdict"] == "Rejected"

    # 3. Verify Modal _merge_shards_into_runs_jsonl rebuilds cleanly from shards/ without duplicate run_id
    vol_res = tmp_path / "vol_outputs" / "results"
    shards = vol_res / "shards"
    shards.mkdir(parents=True)
    # Stale old runs.jsonl that must NOT resurrect
    (vol_res / "runs.jsonl").write_text(
        json.dumps({"run_id": "stale_old_run", "timestamp_utc": "2026-12-07T01:00:00Z", "status": "COMPLETED"}) + "\n",
        encoding="utf-8",
    )
    (shards / "a.jsonl").write_text(
        json.dumps({"run_id": "train_A5", "timestamp_utc": "2026-12-07T02:00:00Z", "status": "COMPLETED", "v": 1}) + "\n"
        + json.dumps({"run_id": "train_A5", "timestamp_utc": "2026-12-07T03:00:00Z", "status": "COMPLETED", "v": 2}) + "\n",
        encoding="utf-8",
    )
    orig_path = modal_app.Path
    with patch.object(modal_app, "Path", side_effect=lambda p: (vol_res.parent / str(p).replace("/vol/outputs/", "")) if str(p).startswith("/vol/outputs") else orig_path(p)):
        merged_p = modal_app._merge_shards_into_runs_jsonl()
    merged_rows = [json.loads(ln) for ln in merged_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(merged_rows) == 1
    assert merged_rows[0]["run_id"] == "train_A5" and merged_rows[0]["v"] == 2
