"""Pre-GPU v4 Refinement Tests: Dynamic Ratio Sinks, Layer-12 Pruning, BoQ-Lite, Patch-MS Loss & Round-3 Closures."""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))
BENCHMARK_SCRIPTS_DIR = NEXTGEN_ROOT / "skills" / "zsad-benchmark" / "scripts"
if str(BENCHMARK_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_SCRIPTS_DIR))

import aggregate_runs as agg_mod
import run_benchmark as run_mod
from src.clip_backbone import load_frozen_clip
from src.config import DEFAULT_KEEP_RATIOS, DEFAULT_PRUNING_LAYERS, IMG_SIZE, PRIMARY_SEED, seed_everything
from src.data import get_stratified_minibatch
from src.model import SparseSubProtoCoPSACDCLIP
from src.modules import (
    LiteProtoCoPS,
    ZeroOriginFamilySafeAnchor,
    build_proportional_attn_mask,
    compute_prop2_variance_scores,
    forward_resblock_fp32_attn,
    identify_norm_sink_tokens,
    patch_multi_similarity_hard_mining_loss,
    score_patches_for_pruning,
)
from src.modules.sink_safe_pruning import select_keep_indices
from src.train import hard_background_patch_ranking_loss


@pytest.fixture(scope="module")
def clip_bundle():
    seed_everything(PRIMARY_SEED, num_threads=2)
    return load_frozen_clip(img_size=IMG_SIZE, device="cpu")


def test_v4_dynamic_ratio_sink_detection_synthetic_and_real_clip(clip_bundle):
    seed_everything(PRIMARY_SEED, num_threads=2)
    bsz, n_tokens, dim = 2, 1369, 64

    # 1. Shallow-layer regime (max/median ~= 1.2x) -> 0 sinks detected
    uniform_tok = F.normalize(torch.randn(bsz, n_tokens, dim), dim=-1) * 10.0
    uniform_tok[:, 0, :] *= 1.2
    idx_u, mask_u = identify_norm_sink_tokens(uniform_tok, ratio_threshold=3.0, max_sinks=8)
    assert int(mask_u.sum().item()) == 0
    assert tuple(idx_u.shape) == (bsz, 0)

    # 2. Mixed sink + high-risk anomaly: 4 real sinks at 14x + 1 anomaly at 3.5x with risk=0.95 -> anomaly spared
    mixed_tok = F.normalize(torch.randn(bsz, n_tokens, dim), dim=-1) * 10.0
    sink_pos = [5, 100, 700, 1300]
    for p in sink_pos:
        mixed_tok[:, p, :] = F.normalize(mixed_tok[:, p, :], dim=-1) * 140.0
    anom_pos = 400
    mixed_tok[:, anom_pos, :] = F.normalize(mixed_tok[:, anom_pos, :], dim=-1) * 35.0
    risk = torch.zeros(bsz, n_tokens)
    risk[:, anom_pos] = 0.95  # 3.5 * 10 * (1 - 0.8 * 0.95) = 8.4 < 3.0 * 10 = 30.0
    idx_m, mask_m = identify_norm_sink_tokens(mixed_tok, risk=risk, ratio_threshold=3.0, max_sinks=8)
    assert tuple(idx_m.shape) == (bsz, 4)
    for b in range(bsz):
        assert set(idx_m[b].tolist()) == set(sink_pos)
        assert not bool(mask_m[b, anom_pos].item())

    # 3. Capped at max_sinks=8 when 12 outliers exist
    many_tok = F.normalize(torch.randn(1, n_tokens, dim), dim=-1) * 10.0
    for p in range(12):
        many_tok[:, p * 50, :] = F.normalize(many_tok[:, p * 50, :], dim=-1) * 200.0
    idx_cap, mask_cap = identify_norm_sink_tokens(many_tok, ratio_threshold=3.0, max_sinks=8)
    assert int(mask_cap.sum().item()) == 8
    assert tuple(idx_cap.shape) == (1, 8)

    # 4. Real CLIP ViT-L-14-336px forward on real VisA: (16, 20) + (0.55, 0.35), GFLOPs speedup & Rec@55%
    clip_model, tokenize = clip_bundle
    assert DEFAULT_KEEP_RATIOS == (1.0, 1.0)
    model = SparseSubProtoCoPSACDCLIP(
        clip_model, tokenizer_fn=tokenize, keep_ratios=(0.55, 0.35), use_protocops=True, use_vlad=True
    ).eval()
    assert model.pruning_layers == DEFAULT_PRUNING_LAYERS == (16, 20)
    assert model.keep_ratios == (0.55, 0.35)

    ds = get_stratified_minibatch("VisA", n_normal=1, n_abnormal=0, seed=PRIMARY_SEED, img_size=IMG_SIZE)
    batch = next(iter(DataLoader(ds, batch_size=1, shuffle=False)))
    model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=list(batch["class_name"]))
    with FlopCounterMode(display=False) as fc_dense, torch.no_grad():
        model.forward_predict(
            batch["image"],
            dataset_name="VisA",
            class_names=list(batch["class_name"]),
            force_dense=True,
            test_mode=True,
        )
    with FlopCounterMode(display=False) as fc_sparse, torch.no_grad():
        aux = model.forward_predict(
            batch["image"],
            dataset_name="VisA",
            class_names=list(batch["class_name"]),
            return_aux=True,
        )
    g_dense = fc_dense.get_total_flops() / 1e9
    g_sparse = fc_sparse.get_total_flops() / 1e9
    flop_ratio = g_dense / max(g_sparse, 1e-9)
    print(f"[v7-VPR GFLOPs] Dense={g_dense:.1f} vs Sparse={g_sparse:.1f} ({flop_ratio:.2f}x)")
    assert flop_ratio >= 1.18, f"Expected late-tier GFLOPs speedup >= 1.18x at (16,20)/(0.55,0.35), got {flop_ratio:.2f}x"

    meta = aux["pruning_meta"]
    assert meta["pruning_layers"] == [16, 20]
    sinks_ckpt = meta["sinks_per_checkpoint"]
    print(f"[Real VisA CLIP Checkpoints] sinks_per_checkpoint={sinks_ckpt}, tokens_set={sorted(set(meta['tokens_per_block']))}")
    assert set(sinks_ckpt.keys()) == {"8", "16", "20", "24"}
    assert 0 <= sinks_ckpt["8"] <= 8, f"Expected <= 8 sinks at Layer 8, got {sinks_ckpt}"
    assert sinks_ckpt["16"] >= 4, f"Expected >= 4 real sinks at Layer 16, got {sinks_ckpt}"
    assert sinks_ckpt["20"] >= 4, f"Expected >= 4 real sinks at Layer 20, got {sinks_ckpt}"
    assert sinks_ckpt["24"] >= 2, f"Expected >= 2 real sinks at Layer 24, got {sinks_ckpt}"
    assert int(aux["stage_sink_masks"][0].sum().item()) == sinks_ckpt["8"]
    assert int(aux["stage_sink_masks"][2].sum().item()) >= sinks_ckpt["24"]
    assert int(aux["sink_indices"].shape[1]) == int(aux["sink_mask"].sum(dim=1).max().item())

    # Folded eval vs unfolded parity on real VisA image
    model.train()
    with torch.no_grad():
        aux_unfolded = model.forward_predict(
            batch["image"],
            dataset_name="VisA",
            class_names=list(batch["class_name"]),
            return_aux=True,
        )
    model.eval()
    assert float((aux["seg_out"] - aux_unfolded["seg_out"]).abs().max().item()) < 1e-5
    assert float((aux["det_logits"] - aux_unfolded["det_logits"]).abs().max().item()) < 1e-5

    tpb = meta["tokens_per_block"]
    assert len(tpb) == 24
    assert all(t == 1370 for t in tpb[:16]), f"Expected 16 dense blocks (1370 tokens), got {tpb[:16]}"
    k1 = int(round(0.55 * 1369)) + 5  # 1 CLS + 4 spherical K-means BG clusters
    k2 = int(round(0.35 * 1369)) + 5
    assert all(t == k1 for t in tpb[16:20]), f"Expected tier-1 ({k1} tokens) on blocks 17-20, got {tpb[16:20]}"
    assert all(t == k2 for t in tpb[20:]), f"Expected tier-2 ({k2} tokens) on blocks 21-24, got {tpb[20:]}"

    # Anomaly Patch Recall@55% on 4 real anomalous VisA images using Late-Tier L16 prop2+risk+vlad
    ds_anom = get_stratified_minibatch("VisA", n_normal=0, n_abnormal=4, seed=PRIMARY_SEED, img_size=IMG_SIZE)
    b_anom = next(iter(DataLoader(ds_anom, batch_size=4, shuffle=False)))
    with torch.no_grad():
        t0_a = torch.stack([model.build_class_t0("VisA", c, torch.device("cpu")) for c in b_anom["class_name"]], dim=0)
        vis_a = model.forward_visual_and_prototypes(b_anom["image"], t0_a, force_dense=True)
        d_glob = compute_prop2_variance_scores(vis_a["proto_patch_tokens"], vis_a["proto_sink_mask"])
        comb = 0.4 * d_glob + 0.4 * vis_a["stage1_stats"]["risk"] + 0.2 * vis_a["r_vlad_01"]
        prio_a = score_patches_for_pruning(comb, grid_side=37)
        _, km55 = select_keep_indices(prio_a, vis_a["proto_sink_mask"], int(round(0.55 * 1369)))
    gt37 = (F.adaptive_max_pool2d(b_anom["mask"], (37, 37)) > 0.5).view(4, -1)
    rec55 = [(km55[i] & gt37[i]).sum().item() / max(gt37[i].sum().item(), 1) for i in range(4)]
    mean_rec55 = sum(rec55) / len(rec55)
    print(f"[v7-VPR Anomaly Recall@55%] per_img={[round(r, 2) for r in rec55]}, mean={mean_rec55:.2f}")
    assert mean_rec55 >= 0.90, f"Expected v7-VPR Tier-1 mean recall >= 0.90, got {mean_rec55:.3f}"


def test_v4_fused_sdpa_prop2_parity_and_bf16_blocks1_12(clip_bundle):
    seed_everything(PRIMARY_SEED, num_threads=2)
    clip_model, _ = clip_bundle
    block = clip_model.visual.transformer.resblocks[12].eval()
    x = torch.randn(5, 2, 1024)
    mask_2d = build_proportional_attn_mask(5, 10, device=x.device, dtype=torch.float32)

    for dtype in (torch.float32, torch.bfloat16):
        with torch.no_grad(), torch.autocast("cpu", dtype=dtype, enabled=(dtype != torch.float32)):
            o_eager, _ = forward_resblock_fp32_attn(block, x, attn_mask=mask_2d, need_weights=True)
            o_fused, aw_fused = forward_resblock_fp32_attn(block, x, attn_mask=mask_2d, need_weights=False)
            assert aw_fused is None
            diff = float((o_eager - o_fused).abs().max().item())
            assert diff < 1e-5, f"{dtype}: fused FP32 masked SDPA diff {diff} >= 1e-5"

            o_dense, aw_dense = forward_resblock_fp32_attn(block, x, attn_mask=None, need_weights=False)
            assert aw_dense is None and torch.isfinite(o_dense).all()


def test_v4_boq_lite_protocops_params_drift_sink_immunity_and_zero_text_calls(clip_bundle):
    seed_everything(PRIMARY_SEED, num_threads=2)
    clip_model, tokenize = clip_bundle
    model = SparseSubProtoCoPSACDCLIP(clip_model, tokenizer_fn=tokenize).eval()
    breakdown = model.parameter_breakdown()
    total_params = breakdown["total_trainable"]
    print(f"[v8.5-HybridVV Parameter Breakdown] {breakdown}")
    assert 1_700_000 <= total_params <= 2_220_000, f"Out-of-budget M4 param ceiling: {total_params}"
    assert total_params == 1_856_480, f"Expected exact 1,856,480 v8.5 A5_full trainable params, got {total_params}"

    # Zero-Origin FamilySafe anchor checks at Step 0
    anchor = ZeroOriginFamilySafeAnchor(model, rho=0.10)
    assert float(anchor.loss(model).item()) == 0.0
    for name, grad in anchor.compute_raw_anchor_gradients(model).items():
        if grad is not None:
            assert float(grad.abs().max().item()) == 0.0, f"Non-zero Step-0 grad on {name}"

    # Step-0 LiteProtoCoPS with patch_tokens produces 0.0 drift vs T_0
    bsz, n_tok, dim = 2, 1369, 768
    t0 = F.normalize(torch.randn(bsz, 3, dim, 2), dim=2)
    p_n = F.normalize(torch.randn(bsz, dim), dim=-1)
    p_a = F.normalize(torch.randn(bsz, dim), dim=-1)
    conf = torch.rand(bsz, 1)
    patches = F.normalize(torch.randn(bsz, n_tok, dim), dim=-1, eps=1e-6)
    sink_mask = torch.zeros(bsz, n_tok, dtype=torch.bool)
    sink_mask[:, [7, 300, 900, 1300]] = True

    pc0 = LiteProtoCoPS(text_dim=768, n_groups=3, proto_dim=16).eval()
    with torch.no_grad():
        main0, synth0 = pc0(t0, p_n, p_a, conf, patch_tokens=patches, sink_mask=sink_mask)
    t0_ref = t0.permute(1, 0, 2, 3)
    assert float((synth0 - t0_ref).abs().max().item()) < 1e-6
    assert float((main0 - t0_ref).abs().max().item()) < 1e-6

    # With non-zero out_proj: exact 0.0 sink value/grad leakage & active BoQ query gradients
    pc = LiteProtoCoPS(text_dim=768, n_groups=3, proto_dim=16, boq_num_queries=4, boq_dim=8).train()
    with torch.no_grad():
        pc.out_proj.weight.normal_(0.0, 0.05)

    patches_req = patches.clone().requires_grad_(True)
    main_clean, synth_clean = pc(t0, p_n, p_a, conf, patch_tokens=patches_req, sink_mask=sink_mask)
    (main_clean.sum() + synth_clean.sum()).backward()
    assert float(patches_req.grad[sink_mask].abs().max().item()) == 0.0
    for qname in ("boq_queries", "boq_k_proj.weight", "boq_v_proj.weight", "boq_fuse.weight"):
        p_q = dict(pc.named_parameters())[qname]
        assert p_q.grad is not None and torch.isfinite(p_q.grad).all()
        assert float(p_q.grad.abs().max().item()) > 0.0, f"Expected non-zero BoQ grad for {qname}"

    patches_corrupt = patches.clone()
    patches_corrupt[sink_mask] = 1e4
    with torch.no_grad():
        main_corrupt, synth_corrupt = pc(t0, p_n, p_a, conf, patch_tokens=patches_corrupt, sink_mask=sink_mask)
    assert float((main_clean.detach() - main_corrupt).abs().max().item()) == 0.0
    assert float((synth_clean.detach() - synth_corrupt).abs().max().item()) == 0.0

    # Decoupled BoQ-lite shifts normal-vs-abnormal contrast direction rather than cancelling out
    patches_alt = F.normalize(torch.randn(bsz, n_tok, dim), dim=-1, eps=1e-6)
    with torch.no_grad():
        main_alt, _ = pc(t0, p_n, p_a, conf, patch_tokens=patches_alt, sink_mask=sink_mask)
    contrast_clean = main_clean.detach()[..., 1] - main_clean.detach()[..., 0]
    contrast_alt = main_alt[..., 1] - main_alt[..., 0]
    assert float((contrast_clean - contrast_alt).abs().max().item()) > 1e-4, "Decoupled BoQ must shift class boundary"

    # Zero test-time Text Encoder calls
    text_calls = {"count": 0}
    h1 = clip_model.transformer.register_forward_hook(lambda _m, _i, _o: text_calls.__setitem__("count", text_calls["count"] + 1))
    try:
        model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
        text_calls["count"] = 0
        with torch.no_grad():
            model.forward_predict(torch.randn(1, 3, IMG_SIZE, IMG_SIZE), dataset_name="VisA", class_names=["candle"], test_mode=True)
        assert text_calls["count"] == 0
    finally:
        h1.remove()


def test_v4_patch_ms_hard_mining_loss_buffer_and_gradients():
    seed_everything(PRIMARY_SEED, num_threads=2)

    # 1. 37x37 grid test: positive at center (18, 18), 1-patch buffer ring [17:20, 17:20] excluded from negatives
    mask = torch.zeros(1, 1, 37, 37)
    mask[0, 0, 18, 18] = 1.0
    base_anom = torch.full((1, 1, 37, 37), 0.10)
    base_anom[0, 0, 18, 18] = 0.85

    p_clean = torch.cat([1.0 - base_anom, base_anom], dim=1).requires_grad_(True)
    loss_clean = patch_multi_similarity_hard_mining_loss(p_clean, mask)
    assert abs(float(loss_clean.item())) < 1e-4

    # Perturb border buffer patch (18, 19) to 0.99 -> exact 0.0 change & exact 0.0 grad on border
    p_buf = base_anom.clone()
    p_buf[0, 0, 18, 19] = 0.99
    p_buf_in = torch.cat([1.0 - p_buf, p_buf], dim=1).requires_grad_(True)
    loss_buf = patch_multi_similarity_hard_mining_loss(p_buf_in, mask)
    loss_buf.backward()
    assert abs(float(loss_buf.item()) - float(loss_clean.item())) == 0.0
    assert float(p_buf_in.grad[0, 1, 18, 19].abs().item()) == 0.0

    # Far hard negative (5, 5) = 0.82 (> min_pos - 0.10 = 0.75) + border patch 0.99 -> active loss on (5,5), 0.0 grad on border
    p_hard = p_buf.clone()
    p_hard[0, 0, 5, 5] = 0.82
    p_hard_in = torch.cat([1.0 - p_hard, p_hard], dim=1).requires_grad_(True)
    loss_hard = patch_multi_similarity_hard_mining_loss(p_hard_in, mask)
    loss_hard.backward()
    assert float(loss_hard.item()) > 0.05
    assert float(p_hard_in.grad[0, 1, 5, 5].item()) > 0.0
    assert float(p_hard_in.grad[0, 1, 18, 19].abs().item()) == 0.0

    # 2. Normal-only image (all-zero mask)
    zero_mask = torch.zeros(1, 1, 37, 37)
    norm_clean = torch.full((1, 1, 37, 37), 0.05)
    assert float(patch_multi_similarity_hard_mining_loss(torch.cat([1.0 - norm_clean, norm_clean], dim=1), zero_mask).item()) == 0.0
    norm_fp = norm_clean.clone()
    norm_fp[0, 0, 10, 10] = 0.85
    norm_fp_in = torch.cat([1.0 - norm_fp, norm_fp], dim=1).requires_grad_(True)
    loss_fp = patch_multi_similarity_hard_mining_loss(norm_fp_in, zero_mask)
    loss_fp.backward()
    assert float(loss_fp.item()) > 0.1
    assert float(norm_fp_in.grad[0, 1, 10, 10].item()) > 0.0

    # 3. Full 518x518 downsampling path across FP32 & BF16 via hard_background_patch_ranking_loss wrapper
    full_mask = torch.zeros(2, 1, 518, 518)
    full_mask[0, 0, 200:230, 200:230] = 1.0
    for dtype in (torch.float32, torch.bfloat16):
        logits = torch.randn(2, 2, 518, 518, dtype=dtype, requires_grad=True)
        probs = F.softmax(logits.float(), dim=1).to(dtype=dtype)
        l_ms = hard_background_patch_ranking_loss(probs, full_mask)
        assert l_ms.dtype == torch.float32 and torch.isfinite(l_ms).all()
        l_ms.backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_v4_round3_signoff_closures(tmp_path: Path):
    # 1. Family size == 7 == len(ABLATION_ARMS)
    sig_default = inspect.signature(agg_mod.compare_arms).parameters["pre_registered_family_size"].default
    assert sig_default == 7 == len(run_mod.ABLATION_ARMS)

    # 2. parse_arm_model_kwargs reflects arm-specific single-factor flags cleanly
    a1 = run_mod.parse_arm_model_kwargs("A1_subspace")
    assert a1["use_protocops"] is False
    assert a1["decoder_mode"] == "fixed_7x7"
    assert a1["propagate_merged_bg"] is False
    assert a1["keep_ratios"] == (1.0, 1.0)
    assert a1["use_hpa_dsr"] is False

    a5a = run_mod.parse_arm_model_kwargs("A5a_patch_ms")
    assert a5a["use_protocops"] is False
    assert a5a["use_tta_distill"] is False
    assert a5a["use_hpa_dsr"] is False
    assert a5a["decoder_mode"] == "stationary_multiscale"
    assert a5a["propagate_merged_bg"] is True
    assert a5a["keep_ratios"] == (1.0, 1.0)
    assert a5a["n_bg_clusters"] == 4

    a5 = run_mod.parse_arm_model_kwargs("A5_full")
    assert a5["use_protocops"] is False
    assert a5["use_tta_distill"] is False
    assert a5["use_hpa_dsr"] is False
    assert a5["use_inter_pmax"] is False
    assert a5["use_vv_seg"] is False
    assert a5["vv_mode"] == "hybrid19"
    assert a5["image_levels"] == [12, 24]
    assert a5["text_levels"] == [6, 12]
    assert a5["decoder_mode"] == "stationary_multiscale"
    assert a5["blur_in_train"] is False
    assert a5["prob_space_smoothing"] is False
    assert a5["decoder_bounded_gates"] is False
    assert a5["decoder_mid_kernel"] == 7
    assert a5["decoder_mid_sigma"] == 1.15
    assert a5["unit_axis_seg_head"] is True
    assert a5["ortho_seg_diff"] is True
    assert a5["use_seg_prior_bias"] is False
    assert a5["unit_axis_eps_delta"] == 0.15
    assert a5["smooth_calib_bounds"] is True
    assert a5["seg_calib_init_scale"] == 10.0
    assert a5["seg_calib_init_bias"] == 0.0
    assert a5["seg_calib_min_scale"] == 2.0
    assert a5["seg_calib_max_scale"] == 11.5
    assert a5["seg_calib_min_bias"] == -0.10
    assert a5["seg_calib_max_bias"] == 0.25
    assert a5["seg_calib_threshold_centered"] is True
    assert a5["calib_lr"] == 5e-4
    assert a5["unit_axis_det_head"] is True
    assert a5["ortho_det_diff"] is True
    assert a5["det_calib_threshold_centered"] is True
    assert a5["det_calib_init_scale"] == 4.5
    assert a5["det_calib_init_bias"] == 0.0
    assert a5["det_calib_min_scale"] == 1.5
    assert a5["det_calib_max_scale"] == 8.0
    assert a5["det_calib_min_bias"] == -0.10
    assert a5["det_calib_max_bias"] == 0.50
    assert a5["det_gem_beta_max"] == 0.25
    assert a5["det_gem_beta_shift"] == 1.2
    assert a5["det_seg_attn_tau"] == 0.0
    assert a5["det_gem_on_seg"] is False
    assert a5["det_tri_evidence"] is False
    assert a5["det_seg_peak_fusion"] is False
    assert a5["det_seg_peak_weight"] == 0.35
    assert a5["det_seg_peak_center"] == 0.5
    assert a5["det_seg_peak_scale"] == 3.0
    assert a5["det_label_smoothing"] == 0.05
    assert a5["det_class_balance"] is True
    assert a5["head_nl_rank"] == a5["head_nl_alpha"] == 256
    assert a5["attn_dim"] == 128 and a5["dw_lora_rank"] == 32
    assert a5["det_nl_rank"] == a5["det_nl_alpha"] == 256
    assert a5["seg_nl_act"] == "tanh"
    assert a5["det_nl_act"] == "tanh"
    assert a5["head_nl_dropout"] == 0.0
    assert a5["zero_head_ln_bias"] is True
    assert a5["smooth_head_gamma_w0"] is True
    assert a5["train_blur_fine_only"] is False
    assert a5["smooth_dw_gate"] is True
    assert a5["seg_stage2_post_ln"] is False
    assert a5["nl_gate_max"] == 0.35
    assert a5["nl_gate_init"] == -1.1
    assert a5["dw_lora_alpha"] == 1.0
    assert a5["dw_trust_mu"] == 2.5
    assert a5["dw_max_w"] == 0.25
    assert a5["text_trust_mu"] == 2.5
    assert a5["text_max_w"] == 0.35
    assert a5["text_anchor_hinge_diff"] is True
    assert a5["text_cone_margin"] == 0.78
    assert a5["text_gram_weight"] == 0.50
    assert a5["text_stage_uniform"] is True
    assert a5["hybrid_alpha_max"] == 0.10
    assert a5["attn_tau"] == 1.20
    assert a5["use_cosine_qk"] is True
    assert a5["center_qk_keys"] is True
    assert a5["norm_before_dfg_fusion"] is True
    assert a5["shared_simplex"] is False
    assert a5["use_dcs"] is True
    assert a5["post_ln_head_mode"] is True
    assert a5["seg_gamma_w0_inits"] == (0.65, 0.80)
    assert a5["det_gamma_w0_inits"] == (0.65, 0.80)
    assert a5["seg_gamma_w0_mins"] == (0.55, 0.65)
    assert a5["det_gamma_w0_mins"] == (0.55, 0.65)
    assert a5["seg_gamma_w0_maxs"] == (0.90, 0.95)
    assert a5["det_gamma_w0_maxs"] == (0.90, 0.95)
    assert a5["use_peer_centering"] is False
    assert a5["peer_centering_weight"] == 0.50
    assert a5["peer_topk"] == 16
    assert a5["peer_excl_radius"] == 10
    assert a5["peer_sim_thresh"] == 0.80
    assert a5["peer_mode"] == "q25_norm_gate"
    assert a5["include_grayscale"] is True
    assert a5["use_pos_only_dice"] is False
    assert a5["use_squared_dice"] is True
    assert a5["hybrid_squared_fg_dice"] is False
    assert a5["lambda_bal_bce"] == 0.0
    assert a5["bal_bce_fg_weight"] == 0.15
    assert a5["bal_bce_any_fg"] is False
    assert a5["lambda_stage_seg"] == 0.0
    assert a5["stage_seg_clean"] is False
    assert a5["det_tri_weights"] == (0.50, 0.50, 0.00)
    assert a5["lambda_stage_det"] == 0.20
    assert a5["lambda_det_margin_cap"] == 0.0
    assert a5["det_margin_cap"] == 4.0
    assert a5["lambda_det_patch_contrast"] == 0.0
    assert a5["use_logit_norm_cap"] is False
    assert a5["logit_norm_cap_lambda"] == 0.15
    assert a5["logit_norm_cap_norm_cap"] == -1.5
    assert a5["logit_norm_cap_margin_cap"] == 6.0
    assert a5["logit_norm_cap_norm_weight"] == 0.20
    assert a5["logit_norm_cap_inter_margin"] == 3.0
    assert a5["logit_norm_cap_zero_offset"] is True
    assert a5["logit_norm_cap_intra_auc"] == 0.15
    assert a5["logit_norm_cap_pos_margin_cap"] == 6.0
    assert a5["logit_norm_cap_neg_margin_cap"] == 8.5
    assert a5["logit_norm_cap_bg_pos_weight"] == 0.10
    assert a5["det_logit_scale"] == 2.5
    assert a5["propagate_merged_bg"] is True
    assert a5["keep_ratios"] == (1.0, 1.0)
    assert a5["n_bg_clusters"] == 4
    assert a5["anchor_mode"] == "epoch1"
    assert a5["anchor_lora_a"] is True
    assert a5["anchor_text_and_qk"] is True
    assert a5["anchor_keep_lora_b_zero"] is False
    assert a5["anchor_calib"] is True

    with pytest.raises(ValueError, match="Unknown ablation arm_name"):
        run_mod.parse_arm_model_kwargs("nonexistent_arm")

    # 2b. Verify cmd_train auto-prepends ABLATION_ARMS[arm] & parser accepts GPU/multi-seed flags
    captured_cmds: list[list[str]] = []
    fake_hist = tmp_path / "tr_out"
    fake_hist.mkdir()
    (fake_hist / "train_history.json").write_text("[]", encoding="utf-8")
    tr_args = types.SimpleNamespace(
        run_id="probe_tr",
        arm_name="A1_subspace",
        dataset="VisA",
        epochs=1,
        batch_size=2,
        seed=0,
        save_path=fake_hist,
        n_groups=3,
        max_steps_per_epoch=1,
        extra_train_args=["--amp", "--amp_dtype", "bf16"],
        scope="CROSS_INDUSTRIAL_DEV",
        runs_path=tmp_path / "tr_runs.jsonl",
    )
    with patch.object(run_mod.subprocess, "run", side_effect=lambda cmd, check=True: captured_cmds.append(cmd)):
        assert run_mod.cmd_train(tr_args) == 0
    assert "--no-use_protocops" in captured_cmds[0]
    assert "--amp" in captured_cmds[0] and "bf16" in captured_cmds[0]

    cli_parser = run_mod.build_parser()
    ns_suite = cli_parser.parse_args(
        ["run-suite", "--amp", "--amp_dtype", "bf16", "--grad_checkpointing", "--num_workers", "4", "--eval_batch_size", "16"]
    )
    assert ns_suite.amp is True and ns_suite.amp_dtype == "bf16"
    assert ns_suite.grad_checkpointing is True and ns_suite.num_workers == 4 and ns_suite.eval_batch_size == 16
    ns_base = cli_parser.parse_args(
        ["baseline-eval", "--target_dataset", "VisA", "--source_dataset", "MVTec", "--checkpoint", "ckpt.pth", "--seed", "2", "--num_workers", "4"]
    )
    assert ns_base.source_dataset == "MVTec" and str(ns_base.checkpoint) == "ckpt.pth" and ns_base.seed == 2 and ns_base.num_workers == 4

    # 3. cmd_cuda_gate releases a15_model BEFORE allocating candidate model & passes arm kwargs
    lifecycle: list[str] = []

    class _FakeA15(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(4))
            lifecycle.append("a15_init")

        def parameters(self, recurse=True):
            return [self.w]

        def __del__(self):
            lifecycle.append("a15_del")

        def forward(self, x):
            bsz = x.shape[0]
            return [torch.ones(bsz, 4, 768)] * 3, [torch.ones(bsz, 4, 768)] * 3

        def vision_text_fusion_gate_seg(self, sf, t_rep, test_mode=True, domain="Industrial"):
            return torch.zeros(sf.shape[1], 8, 8)

    class _FakeCand(torch.nn.Module):
        constructed_kwargs: dict = {}

        def __init__(self, clip_model, **kw):
            super().__init__()
            _FakeCand.constructed_kwargs = dict(kw)
            lifecycle.append("cand_init")
            self.p = torch.nn.Parameter(torch.zeros(2))
            self.pruning_layers = (12, 18)

        def precache_dataset_prototypes(self, *args, **kwargs):
            pass

        def trainable_parameters(self):
            return [self.p]

        def forward_predict(self, x, **kwargs):
            return torch.zeros(x.shape[0], 8, 8), torch.zeros(x.shape[0])

    fake_batch = [{"image": torch.zeros(3, 8, 8), "class_name": "candle"} for _ in range(4)]
    gate_args = types.SimpleNamespace(
        arm_name="A1_subspace",
        batch_sizes=[4],
        warmup=1,
        iters=1,
        runs_path=tmp_path / "gate_runs.jsonl",
    )
    with patch.object(
        run_mod,
        "_build_ref_baseline_model",
        side_effect=lambda *a, **k: (_FakeA15(), lambda m, ds, dev: {"candle": torch.ones(3, 768, 2)}),
    ), patch.object(
        run_mod,
        "load_frozen_clip",
        return_value=(torch.nn.Identity(), lambda s: s),
    ), patch.object(
        run_mod,
        "SparseSubProtoCoPSACDCLIP",
        side_effect=lambda cm, **kw: _FakeCand(cm, **kw),
    ), patch.object(
        run_mod,
        "get_stratified_minibatch",
        return_value=fake_batch,
    ):
        rc = run_mod.cmd_cuda_gate(gate_args)

    assert rc == 2  # CPU gate cleanly exits 2 without fabricating CUDA pass
    assert lifecycle.index("a15_del") < lifecycle.index("cand_init"), f"a15 not freed before cand init: {lifecycle}"
    assert _FakeCand.constructed_kwargs["keep_ratios"] == (1.0, 1.0)
    assert _FakeCand.constructed_kwargs["decoder_mode"] == "fixed_7x7"
    assert _FakeCand.constructed_kwargs["use_protocops"] is False

    # 4. frozen_plan.md & frozen_plan_sha256.json v7-VPR lock integrity & disclosures
    plan_text = (NEXTGEN_ROOT / "frozen_plan.md").read_text(encoding="utf-8")
    plan_sha = hashlib.sha256((NEXTGEN_ROOT / "frozen_plan.md").read_bytes()).hexdigest()
    lock_json = json.loads((NEXTGEN_ROOT / "outputs" / "audit" / "frozen_plan_sha256.json").read_text(encoding="utf-8"))
    assert lock_json["sha256"] == plan_sha
    assert lock_json["v7_sha256"] == plan_sha
    assert "m = 7" in plan_text
    assert "tta_start_epoch=11" in plan_text
    assert "10,000,000" in plan_text or "10M" in plan_text
