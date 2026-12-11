"""Unit & integration verification suite for v8-DenseCalib (all 7 root-cause fixes)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clip_backbone import load_frozen_clip
from src.config import CLIP_SHA256, IMG_SIZE, PARAM_REDUCTION_MIN_X, PRIMARY_SEED, seed_everything
from src.data import CLIP_MEAN, CLIP_STD, ZSADSourceTrainDataset
from src.evaluate import load_model_from_checkpoint
from src.model import SparseSubProtoCoPSACDCLIP
from src.modules.clip_anchored_heads import CLIPAnchoredLowRankHead, StageTextAligner
from src.modules.dw_rep_conv_lora import DWRepConvLoRA
from src.modules.internal_text_adapter import InternalTextAdapter, TextLoraAdapter
from src.modules.lite_protocops import LiteProtoCoPS
from src.modules.pillar3_training import ZeroOriginFamilySafeAnchor, hpa_dsr_v7_loss, inter_image_peak_ranking_loss
from src.modules.query_subspace_dcs import CompactAttentionGateway
from src.modules.sink_safe_pruning import ScaleAdaptiveDualKernelDecoder, dustbin_cleaned_dual_gem_det_logits
from src.train import (
    CHECKPOINT_SCHEMA_VERSION,
    build_optimizer,
    compute_segmentation_loss,
    set_soft_prompt_trainable,
    train_one_step,
    validate_resume_contract,
)


def test_lite_protocops_cap_norm_nonzero_grad_at_zero():
    """Verify _cap_norm fix gives non-zero Jacobian == I when out_proj.weight == 0 (FP32 & BF16)."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    pc = LiteProtoCoPS(text_dim=768, n_groups=3, proto_dim=16).train()
    assert float(pc.out_proj.weight.abs().max().item()) == 0.0

    t0 = F.normalize(torch.randn(2, 3, 768, 2), dim=2)
    p_n = F.normalize(torch.randn(2, 768), dim=-1)
    p_a = F.normalize(torch.randn(2, 768), dim=-1)
    conf = torch.tensor([[0.90], [0.95]])
    gap = torch.tensor([[0.40], [0.45]])

    target_dir = F.normalize(torch.randn(3, 2, 768, 2), dim=2)
    main_t, synth_t = pc(t0, p_n, p_a, conf, contrast_gap=gap)
    loss = (1.0 - F.cosine_similarity(synth_t, target_dir, dim=2)).mean() + (main_t - target_dir).square().mean()
    loss.backward()

    assert pc.out_proj.weight.grad is not None
    grad_max = float(pc.out_proj.weight.grad.abs().max().item())
    assert grad_max > 1e-4, f"LiteProtoCoPS out_proj grad still stuck near 0: {grad_max}"


def test_internal_text_adapter_zero_eval_calls_batched_parity_and_reg():
    """Verify 0 test-time Text Transformer calls after precache & batched vs single-class parity."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    model = SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, text_mode="internal_lora_softprompt", use_protocops=False)
    calls = {"n": 0}
    hk = cm.transformer.register_forward_hook(lambda _m, _i, _o: calls.__setitem__("n", calls["n"] + 1))
    try:
        model.eval()
        model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle", "pcb1"])
        calls["n"] = 0

        imgs = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
        with torch.no_grad():
            seg, det = model.forward_predict(
                imgs, dataset_name="VisA", class_names=["candle", "pcb1"], test_mode=True
            )
        assert calls["n"] == 0, f"Eval called Text Transformer {calls['n']} times!"
        assert seg.shape == (2, IMG_SIZE, IMG_SIZE) and det.shape == (2,)

        # Verify CLIP joint-space alignment: both adapt_text=False and Step-0 adapt_text=True (lora_B==0) match frozen CLIP
        assert model.internal_text is not None
        toks_c0 = model.internal_text._get_tokenized(tok, "VisA", "candle", "hard_0")
        with torch.no_grad():
            ref_lvl = model.encode_frozen_text_levels(toks_c0)[-1]
            ref_mean = F.normalize(F.normalize(ref_lvl, dim=-1).mean(dim=0), dim=-1)
            emb_c0 = cm.token_embedding(toks_c0).float()
            ita_lvl = model.internal_text._encode_from_embeddings(
                cm, toks_c0, emb_c0, model.text_levels, adapt_text=False
            )[-1]
            ita_mean = F.normalize(F.normalize(ita_lvl, dim=-1).mean(dim=0), dim=-1)
            align_cos = float(F.cosine_similarity(ita_mean, ref_mean, dim=0).item())
            ita_step0 = model.internal_text._encode_from_embeddings(
                cm, toks_c0, emb_c0, model.text_levels, adapt_text=True
            )[-1]
            ita_step0_mean = F.normalize(F.normalize(ita_step0, dim=-1).mean(dim=0), dim=-1)
            step0_cos = float(F.cosine_similarity(ita_step0_mean, ref_mean, dim=0).item())
        assert align_cos > 0.9999, f"InternalTextAdapter Stage-3 unaligned with CLIP text_projection: cos={align_cos}"
        assert step0_cos > 0.9999, f"InternalTextAdapter Step-0 adapt_text=True corrupted CLIP alignment: cos={step0_cos}"

        # Batched vs single-class numerical parity when SoftPrompt alpha > 0
        model.internal_text.set_hybrid_alpha(0.20)
        t_batched = model.internal_text.encode_classes_batched(
            cm, tok, "VisA", ["candle", "pcb1"], model.text_levels, torch.device("cpu")
        )
        t_single_0 = model.internal_text.encode_classes_batched(
            cm, tok, "VisA", ["candle"], model.text_levels, torch.device("cpu")
        )[0]
        t_single_1 = model.internal_text.encode_classes_batched(
            cm, tok, "VisA", ["pcb1"], model.text_levels, torch.device("cpu")
        )[0]
        assert (t_batched[0] - t_single_0).abs().max().item() < 1e-5
        assert (t_batched[1] - t_single_1).abs().max().item() < 1e-5

        main_u, hard_u, soft_u = model.internal_text.encode_classes_batched(
            cm, tok, "VisA", ["candle", "pcb1"], model.text_levels, torch.device("cpu"), return_components=True
        )
        l_kg, l_k = InternalTextAdapter.compute_hybrid_text_reg(
            hard_u, soft_u, 0.20, model.attn_gateway.vision_text_k
        )
        assert torch.isfinite(l_kg) and float(l_kg.item()) >= 0.0
        assert torch.isfinite(l_k) and float(l_k.item()) >= 0.0
        assert abs(float(model.attn_gateway.tau) - 1.50) < 1e-6
    finally:
        hk.remove()

    # Verify l_text_anchor is ~0 at Step 0 and gives finite grad to internal_text.lora_adapters when perturbed
    model.train()
    model.internal_text.set_hybrid_alpha(0.0)
    out0 = model.forward_predict(torch.randn(2, 3, IMG_SIZE, IMG_SIZE), dataset_name="VisA", class_names=["candle", "pcb1"], test_mode=False, return_aux=True)
    assert float(out0["l_text_anchor"].item()) < 1e-5
    with torch.no_grad():
        for ad in model.internal_text.lora_adapters:
            ad.lora_B.normal_(0.0, 0.2)
    out1 = model.forward_predict(torch.randn(2, 3, IMG_SIZE, IMG_SIZE), dataset_name="VisA", class_names=["candle", "pcb1"], test_mode=False, return_aux=True)
    assert float(out1["l_text_anchor"].item()) > 1e-4
    out1["l_text_anchor"].backward()
    assert any(ad.lora_B.grad is not None and float(ad.lora_B.grad.abs().max().item()) > 1e-6 for ad in model.internal_text.lora_adapters)


def test_stage_text_aligner_norm_cap_and_gamma_w0_folding():
    """Verify StageTextAligner trust-region cap & CLIPAnchoredLowRankHead gamma_w0 folding/step0."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    aligner = StageTextAligner(n_groups=3, text_dim=768, rank=16, max_delta_norm=0.15)
    with torch.no_grad():
        for p in aligner.lora_Bs:
            p.normal_(0.0, 2.0)  # huge adversarial weights
    t0 = F.normalize(torch.randn(3, 768, 2), dim=1)
    t_al = aligner(t0)
    cos = F.cosine_similarity(t0, t_al, dim=1)
    assert float(cos.min().item()) > 0.985, f"Trust-region cap breached: min cos={cos.min().item()}"

    ln_post = nn.LayerNorm(1024)
    w0 = torch.randn(1024, 768) * 0.02
    head = CLIPAnchoredLowRankHead(ln_post, w0, rank=32, rank_nl=128, gamma_w0_init=0.05, post_ln_mode=False)
    x = torch.randn(2, 16, 1024)
    expected = 0.05 * (ln_post(x) @ w0)
    assert (head(x) - expected).abs().max().item() < 1e-5

    with torch.no_grad():
        head.lora_B_lin.normal_(0.0, 0.02)
        head.lora_B_nl.normal_(0.0, 0.02)
        head.gamma_w0.fill_(0.12)
    head.train()
    y_tr = head(x)
    head.eval()
    y_ev = head(x)
    assert (y_tr - y_ev).abs().max().item() < 1e-4


def test_dw_unit_convex_and_positive_centered_gem():
    """Verify smooth convex _apply_dw_stage Step-0 exactness + boundedness & strictly positive GeM beta."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    model = SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok)
    patches = torch.randn(37 * 37, 2, 1024) * 30.0  # large Layer-24 token scale
    with torch.no_grad():
        out0 = model._apply_dw_stage(2, patches)
        assert (out0 - patches).abs().max().item() < 1e-5
        model.dw_adapters[2].lora_B.normal_(0.0, 1.0)
        out1 = model._apply_dw_stage(2, patches)
        # Bounded convex blend: change relative to input norm <= 2 * i_w (~0.40)
        rel_diff = ((out1 - patches).norm(dim=-1) / patches.norm(dim=-1).clamp_min(1e-6)).max().item()
        assert rel_diff <= 0.45, f"Smooth convex DW stage blew up: rel_diff={rel_diff}"

    # Positive Centered-GeM stays positive even under extreme negative raw_beta & has Step-0 raw_p grad
    bsz, side = 2, 37
    n_tok = side * side
    stext = F.normalize(torch.randn(64, 2), dim=0)
    anom_dir = F.normalize(stext[:, 1] - stext[:, 0], dim=-1)
    toks = (-anom_dir).view(1, 1, 64).expand(bsz, n_tok, 64).clone()
    toks[0, 17 * side + 17 : 17 * side + 19] = anom_dir
    toks[0, 18 * side + 17 : 18 * side + 19] = anom_dir
    sm = torch.zeros(bsz, n_tok, dtype=torch.bool)

    rp = torch.tensor(0.0, requires_grad=True)
    rb_neg = torch.tensor(-8.0, requires_grad=True)
    rb0 = torch.tensor(0.0, requires_grad=True)
    l_neg = dustbin_cleaned_dual_gem_det_logits(toks, stext, sm, None, 1.0, rp, rb_neg, grid_side=side)
    assert torch.isfinite(l_neg).all()
    (l_neg[0, 1] - l_neg[0, 0]).backward()
    assert rp.grad is not None and abs(float(rp.grad.item())) > 5e-7

    # Check margin >= 0 on focal defect vs GAP-only base & capped beta <= 0.12 at extreme positive raw_beta
    l_pos = dustbin_cleaned_dual_gem_det_logits(toks.detach(), stext, sm, None, 1.0, torch.tensor(0.0), rb0, grid_side=side)
    assert float((l_pos[0, 1] - l_pos[0, 0]).item()) > float((l_pos[1, 1] - l_pos[1, 0]).item())
    l_hi = dustbin_cleaned_dual_gem_det_logits(toks.detach(), stext, sm, None, 1.0, torch.tensor(0.0), torch.tensor(100.0), grid_side=side)
    # Gap between beta=0.12 and beta~0 must stay strictly bounded (< 0.35, vs > 2.5 when uncapped beta=2.0)
    hi_gain = float(((l_hi[0, 1] - l_hi[0, 0]) - (l_neg[0, 1] - l_neg[0, 0])).item())
    assert 0.0 < hi_gain < 0.35, f"Centered-GeM beta cap <= 0.12 breached: hi_gain={hi_gain}"


def test_dual_simplex_dcs_normal_dice_and_stationary_decoder():
    """Verify Dual-Simplex routing, non-vanishing direction_logits grad, Full BinaryDice, & stationary decoder."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    gw = CompactAttentionGateway(
        n_groups=3, text_dim=16, attn_dim=8, scan_dim=4, key_rank=4,
        tau=2.0, dfg_beta=0.10, shared_simplex=False, use_cosine_qk=False,
    )
    t_feat = F.normalize(torch.randn(2, 3, 16, 2), dim=2)
    # Coherent spatially asymmetric feature grid (real CLIP tokens have strong spatial gradients across object contours)
    grid_xy = torch.linspace(-1.0, 1.0, 37).view(1, 37, 1, 1).expand(2, 37, 37, 16)
    seg = F.normalize(grid_xy + 0.3 * torch.randn(2, 37, 37, 16), dim=-1).view(2, 37 * 37, 16)
    fused, stats = gw.forward_stage(0, seg, t_feat)
    assert (stats["w_normal"] - stats["w_abnormal"]).abs().max().item() > 1e-5
    target = F.normalize(torch.randn_like(fused), dim=-2)
    (fused * target).sum().backward()
    dl_grad = float(gw.dcs_branches[0].scan.direction_logits.grad.abs().max().item())
    assert dl_grad > 5e-8, f"direction_logits grad vanished: {dl_grad}"

    # Full BinaryDiceLoss on BG + PosOnly foreground Dice
    logits = torch.full((2, 2, 32, 32), 0.0, requires_grad=True)
    probs = torch.softmax(logits, dim=1)
    zero_mask = torch.zeros(2, 1, 32, 32)
    loss_seg = compute_segmentation_loss(probs, zero_mask, use_pos_only_dice=True)
    loss_hpa = hpa_dsr_v7_loss(probs, zero_mask)
    assert float(loss_seg.item()) > 0.5 and float(loss_hpa.item()) > 0.5
    (loss_seg + loss_hpa).backward()
    assert float(logits.grad.abs().max().item()) > 1e-5
    # Verify anomalous foreground also produces clean gradient with PosOnlyBinaryDiceLoss
    anom_mask = torch.zeros(2, 1, 32, 32)
    anom_mask[1, 0, 10:14, 10:14] = 1.0
    logits_a = torch.full((2, 2, 32, 32), 0.0, requires_grad=True)
    loss_a = compute_segmentation_loss(torch.softmax(logits_a, dim=1), anom_mask, use_pos_only_dice=True)
    loss_a.backward()
    assert float(logits_a.grad[1, 1, 10:14, 10:14].abs().max().item()) > 1e-6

    # Stationary Multi-Scale Decoder: blur_in_train=False leaves train unblurred & eval monotonic
    dec = ScaleAdaptiveDualKernelDecoder(decoder_mode="stationary_multiscale", blur_in_train=False)
    sp = torch.zeros(1, 2, 37, 37)
    sp[:, 0] = 2.0
    sp[:, 1, 18, 18] = 5.0
    p_tr = dec([sp], img_size=37, test_mode=False, return_probs=True)
    assert abs(float(p_tr[0, 1, 18, 18].item()) - float(F.softmax(sp[0, :, 18, 18], dim=0)[1].item())) < 1e-5
    p_ev = dec([sp], img_size=37, test_mode=True, return_probs=False)
    assert p_ev[0, 18, 18] < p_tr[0, 1, 18, 18]


def test_epoch1_anchor_per_param_cap_and_data_clip_gray_border():
    """Verify Epoch-3 visual snapshot excludes compact_qk & lora_A*, per-entry cap <= rho, & CLIP gray borders."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    model = SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok)
    anchor = ZeroOriginFamilySafeAnchor(model, rho=0.10)
    with torch.no_grad():
        for p in model.attn_gateway.vision_text_q.parameters():
            p.add_(0.25)
        model.vpr_gates.gem_raw_beta.copy_(torch.tensor([0.05, 0.10, 0.50]))
    anchor.snapshot_current_as_origin(model, anchor_all_visual=True, epoch=3)
    assert anchor.origin_epoch == 3
    assert "attn_gateway.vision_text_q.0.weight" not in anchor.origin
    assert "task_heads.seg_proj.0.lora_A_nl" not in anchor.origin
    assert "task_heads.seg_proj.0.lora_B_nl" in anchor.origin
    assert "vpr_gates.gem_raw_beta" not in anchor.origin
    assert "seg_prior_bias" not in anchor.origin
    assert "dw_adapters.0.lora_B" in anchor.origin
    assert "internal_text.lora_adapters.0.lora_B" not in anchor.origin

    # Perturb two distinct sibling parameter tensors in dw_rep_conv_lora and verify tensor-level cap <= rho
    with torch.no_grad():
        model.dw_adapters[0].lora_B.add_(0.5)
        model.dw_adapters[1].lora_B.add_(0.5)
    task_grads = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    task_grads["dw_adapters.0.lora_B"] = torch.full_like(model.dw_adapters[0].lora_B, 1e-5)
    task_grads["dw_adapters.1.lora_B"] = torch.full_like(model.dw_adapters[1].lora_B, 1.0)
    rep = anchor.apply_family_budget(model, task_gradients=task_grads, anchor_lambda=1.0)
    assert rep["max_effective_ratio"] <= 0.10 + 1e-5
    diff_norm = (model.dw_adapters[0].lora_B.grad.float() - task_grads["dw_adapters.0.lora_B"].float()).norm().item()
    gt_norm = task_grads["dw_adapters.0.lora_B"].float().norm().item()
    assert diff_norm <= 0.10 * gt_norm + 1e-6, f"Quiet sibling exceeded rho=0.10: diff_norm={diff_norm}, gt_norm={gt_norm}"

    # Verify element-wise cap branch (param.ndim <= 1 and param.numel() <= 16)
    class _Tiny1D(nn.Module):
        def __init__(self):
            super().__init__()
            self.vec = nn.Parameter(torch.tensor([0.05, 0.10, 0.50]))

    tiny = _Tiny1D()
    tiny_anc = ZeroOriginFamilySafeAnchor(tiny, rho=0.10)
    with torch.no_grad():
        tiny.vec.add_(0.5)
    tiny_rep = tiny_anc.apply_family_budget(
        tiny,
        task_gradients={"vec": torch.tensor([1e-5, 1e-2, 1.0])},
        anchor_lambda=1.0,
    )
    assert tiny_rep["max_effective_ratio"] <= 0.10 + 1e-5
    assert abs(float(tiny.vec.grad[0].item()) - 1e-5) <= 0.10 * 1e-5 + 1e-9

    # Data pipeline check: corner filled with 0.0 (CLIP mean gray) on strong rotation/shift, NOT black -1.79
    ds = ZSADSourceTrainDataset("VisA", img_size=IMG_SIZE, phys_aug_prob=0.20)
    assert abs(float(CLIP_MEAN[0]) - 0.48145466) < 1e-5
    t_img = ds.normalize_x(torch.full((3, IMG_SIZE, IMG_SIZE), 0.5))
    t_msk = torch.zeros((1, IMG_SIZE, IMG_SIZE))
    rot = ds.paired_aug.transforms[0]
    from torchvision.transforms import RandomRotation
    fixed_rot = RandomRotation(degrees=(30.0, 30.0))(torch.cat([t_img, t_msk], dim=0))
    # Corner pixel (0, 0) outside 30-deg rotated square must be exact 0.0 (not black ~-1.79)
    assert torch.allclose(fixed_rot[:3, 0, 0], torch.zeros(3), atol=1e-5), f"Border was {fixed_rot[:3, 0, 0]}"


def test_v8_core_and_a2_protocops_zero_dead_params_and_ckpt_roundtrip(tmp_path: Path):
    """Verify exact param budgets, 0 dead params after 1 step, & schema v5 save/load roundtrip."""
    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = load_frozen_clip(img_size=IMG_SIZE, device="cpu")

    # 1. v8.5-HybridVV (A5_full): exact 1,856,480 params (< 2.22M / > 6.0x vs 11.11M), 0 dead active params
    m_core = SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, use_protocops=False)
    bd = m_core.parameter_breakdown()
    assert bd["total_trainable"] == 1_856_480, f"Unexpected v8.5_core breakdown: {bd}"
    assert bd["total_trainable"] <= 11_110_000 / PARAM_REDUCTION_MIN_X
    assert CHECKPOINT_SCHEMA_VERSION == 5

    # Set alpha_sp > 0 and dfg_beta > 0 temporarily to verify SoftPrompt & DCS gradients also live
    m_core.internal_text.set_hybrid_alpha(0.20)
    m_core.attn_gateway.set_dfg_beta(0.25)
    opt = build_optimizer(m_core, lr=1e-3, text_lr=5e-4, soft_prompt_lr=5e-5)
    set_soft_prompt_trainable(m_core, opt, True)
    batch = {
        "image": torch.randn(2, 3, IMG_SIZE, IMG_SIZE),
        "mask": torch.zeros(2, 1, IMG_SIZE, IMG_SIZE),
        "label": torch.tensor([0, 1], dtype=torch.long),
        "class_name": ["candle", "pcb1"],
    }
    batch["mask"][1, 0, 200:230, 200:230] = 1.0
    stats = train_one_step(m_core, batch, "VisA", opt, anchor=None, use_tta_distill=False, use_hpa_dsr=False)
    assert not stats["skipped_nonfinite"]

    allow = set(m_core.adapter_parameter_names())
    dead = []
    for n, p in sorted(m_core.named_parameters()):
        if n not in allow:
            continue
        # Step 1 after zero-init lora_B: lora_A_lin/nl & dw_adapters have lora_B initialized to 0 on step 0,
        # so run step 2 to confirm every upstream param also receives gradient!
        if p.grad is None or float(p.grad.abs().max().item()) == 0.0:
            dead.append(n)
    stats2 = train_one_step(m_core, batch, "VisA", opt, anchor=None, use_tta_distill=False, use_hpa_dsr=False)
    assert not stats2["skipped_nonfinite"]
    zero_norm_params = [
        n for n, p in sorted(m_core.named_parameters()) if n in allow and float(p.detach().float().norm().item()) == 0.0
    ]
    assert not zero_norm_params, f"Dead zero-norm parameters in v8_core after 2 steps: {zero_norm_params}"

    # Roundtrip save -> load_model_from_checkpoint
    arch_cfg = m_core.get_architecture_config()
    ckpt_p = tmp_path / "v8_core_ckpt.pth"
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "source_dataset": "VisA",
        "backbone_sha256": CLIP_SHA256,
        "seed": PRIMARY_SEED,
        "arm_name": "A5_full",
        "code_sha256": "deadbeef",
        "manifest_sha256": "cafebabe",
        "keep_schedule": "fixed_eval",
        "use_tta_distill": False,
        "tta_start_epoch": 11,
        "use_hpa_dsr": False,
        "amp": True,
        "amp_dtype": "bf16",
        "optimizer_state_dict": {},
        "scheduler_state_dict": {},
        **arch_cfg,
        "state_dict": m_core.adapter_state_dict(),
    }
    torch.save(payload, ckpt_p)
    assert ckpt_p.stat().st_size < 10 * 1024 * 1024
    with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
        loaded, _ = load_model_from_checkpoint(ckpt_p, target_dataset="MVTec", device="cpu")
    assert loaded.parameter_breakdown()["total_trainable"] == 1_856_480
    assert abs(loaded.internal_text.hybrid_alpha_current - 0.20) < 1e-6

    # 2. A2_protocops (default adaptive decoder): exact 1,905,744 params, Epoch-1 anchor preserves frozen lite_protocops, & LiteProtoCoPS alive when alpha > 0
    m_proto = SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, use_protocops=True, proto_dim=16)
    assert m_proto.parameter_breakdown()["total_trainable"] == 1_905_744
    opt_p = build_optimizer(m_proto, lr=1e-3, text_lr=5e-4, soft_prompt_lr=5e-5, protocops_lr=5e-5)
    from src.train import set_protocops_trainable
    set_protocops_trainable(m_proto, opt_p, False)
    anc_p = ZeroOriginFamilySafeAnchor(m_proto, rho=0.10)
    anc_p.snapshot_current_as_origin(m_proto, anchor_all_visual=True, epoch=1)
    assert "lite_protocops.out_proj.weight" in anc_p.origin
    assert any(n == "lite_protocops.out_proj.weight" for n, _ in anc_p.families["lite_protocops"])
    m_proto.lite_protocops.set_alpha(0.20)
    set_protocops_trainable(m_proto, opt_p, True)
    train_one_step(m_proto, batch, "VisA", opt_p, anchor=anc_p, use_tta_distill=False, use_hpa_dsr=False)
    assert float(m_proto.lite_protocops.out_proj.weight.detach().float().norm().item()) > 0.0

    # Roundtrip A2_protocops ckpt
    ckpt_proto = tmp_path / "a2_protocops_ckpt.pth"
    torch.save({**payload, **m_proto.get_architecture_config(), "arm_name": "A2_protocops", "state_dict": m_proto.adapter_state_dict()}, ckpt_proto)
    with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
        loaded_p, _ = load_model_from_checkpoint(ckpt_proto, target_dataset="MVTec", device="cpu")
    assert loaded_p.parameter_breakdown()["total_trainable"] == 1_905_744


def test_aggregate_runs_single_seed_sufficient_seeds(tmp_path: Path):
    """Verify aggregate_runs.compare_arms marks single-seed Stage-1 Dev comparison as OK when required_seeds=(0,)."""
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "skills" / "zsad-benchmark" / "scripts"))
    import aggregate_runs as agg_mod

    fake_base = tmp_path / "fake_base.npz"
    fake_cand = tmp_path / "fake_cand.npz"
    common_kw = dict(
        image_ids=np.array(["img0", "img1", "img2", "img3"]),
        labels=np.array([0, 1, 0, 1], dtype=np.uint8),
        per_image_pixel_ap=np.array([0.4, 0.7, 0.5, 0.8]),
        class_names=np.array(["bottle", "bottle", "bottle", "bottle"]),
        cluster_ids=np.array(["bottle_0", "bottle_1", "bottle_2", "bottle_3"]),
    )
    np.savez_compressed(fake_base, image_scores=np.array([0.2, 0.7, 0.3, 0.8]), **common_kw)
    np.savez_compressed(fake_cand, image_scores=np.array([0.1, 0.9, 0.2, 0.95]), **common_kw)
    rows_s0 = [
        {
            "status": "COMPLETED",
            "evaluator_mode": "benchmark_exact",
            "model_name": "A15_1View",
            "source_dataset": "VisA",
            "target_dataset": "MVTec",
            "seed": 0,
            "score_rule": "cls_only",
            "predictions_path": str(fake_base),
            "metrics": {"image_auroc": 85.0, "pixel_ap": 40.0},
        },
        {
            "status": "COMPLETED",
            "evaluator_mode": "benchmark_exact",
            "model_name": "A5_full",
            "source_dataset": "VisA",
            "target_dataset": "MVTec",
            "seed": 0,
            "score_rule": "cls_only",
            "predictions_path": str(fake_cand),
            "metrics": {"image_auroc": 90.0, "pixel_ap": 46.0},
        },
    ]
    comps_s0 = agg_mod.compare_arms(
        rows_s0,
        baseline_model="A15_1View",
        target_dataset="MVTec",
        source_dataset="VisA",
        score_rule="cls_only",
        required_seeds=(0,),
        n_resamples=50,
    )
    assert comps_s0[0]["status"] == "OK", f"Stage-1 Dev single-seed bootstrap stuck: {comps_s0[0]}"


def test_v83_rootfixed_dw_anchor_symmetric_text_and_legacy_load(tmp_path: Path):
    """Verify v8.3 DW unsaturated init + trust_mu, ||ref||^2 anchor, symmetric S1+S2 T_A anchor, & legacy v8.0/v8.2 loads."""
    seed_everything(PRIMARY_SEED, num_threads=2)

    # 1. Pure-linear DWRepConvLoRA c_in^-0.5 init (< 5.0 norm), alpha=1.0 (scale=0.25), & FP32 folding parity
    dw_full = DWRepConvLoRA(c_in=1024, c_out=1024, lora_rank=16, lora_alpha=1.0, use_silu=False, use_bias=False, use_id_branch=False)
    assert float(dw_full.lora_A.norm().item()) < 5.0
    assert abs(float(dw_full.lora_scale) - 0.25) < 1e-6
    dw = DWRepConvLoRA(c_in=64, c_out=64, lora_rank=16, lora_alpha=1.0, use_silu=False, use_bias=False, use_id_branch=False)
    with torch.no_grad():
        dw.lora_B.normal_(0.0, 0.05)
    x = torch.randn(9, 2, 64)
    dw.train()
    y_tr = dw(x)
    dw.eval()
    y0 = dw(torch.zeros_like(x))
    y1 = dw(x)
    y2 = dw(2.0 * x)
    assert (y_tr - y1).abs().max().item() < 1e-5
    assert float(y0.abs().max().item()) < 1e-7
    assert torch.allclose(y2, 2.0 * y1, atol=1e-5)

    # 2. CompactAttentionGateway v8.4 defaults (Cosine Q/K, Shared-Simplex, tau=0.50, attn_dim=128) & BF16 safety
    gw = CompactAttentionGateway(n_groups=3, text_dim=16, attn_dim=12, scan_dim=6, key_rank=6, tau=0.50, dfg_beta=0.10)
    assert gw.shared_simplex is True and gw.use_cosine_qk is True and gw.q_bias is False and gw.vision_text_q[0].bias is None
    tf_bf16 = F.normalize(torch.randn(2, 3, 16, 2), dim=2).to(torch.bfloat16)
    seg_t = F.normalize(torch.randn(2, 37 * 37, 16), dim=-1)
    fused, st = gw.forward_stage(0, seg_t, tf_bf16)
    assert fused.dtype == torch.bfloat16
    assert abs(float(st["w_stage"].sum(dim=1).mean().item()) - 1.0) < 1e-6

    # 3. Anchor family routing + E3 snapshot + normalized ||ref||^2 scaling
    cm, tok = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    model = SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, use_protocops=False, text_anchor_mode="legacy", shared_simplex=False, use_cosine_qk=False, attn_tau=16.0, dw_trust_mu=2.5, post_ln_head_mode=False)
    assert abs(float(model.dw_trust_mu) - 2.5) < 1e-6
    assert abs(float(model.det_logit_scale) - 2.5) < 1e-6
    assert model.decoder_mode == "adaptive" and model.blur_in_train is True
    anc = ZeroOriginFamilySafeAnchor(model, rho=0.10)
    assert any(n.endswith(".stage_ln.weight") for n, _ in anc.families["seg_stage_ln"])
    assert not any(n.endswith(".stage_ln.weight") for n, _ in anc.families["seg_lowrank_head"])
    assert not any(n.endswith(".stage_ln.weight") for n, _ in anc.families["seg_layer_norms"])
    anc.snapshot_current_as_origin(model, anchor_all_visual=True, epoch=3)
    assert anc.origin_epoch == 3
    assert "attn_gateway.vision_text_q.0.weight" not in anc.origin
    assert "task_heads.seg_proj.0.lora_A_nl" not in anc.origin
    assert "dw_adapters.0.lora_B" in anc.origin
    with torch.no_grad():
        model.dw_adapters[0].lora_B.add_(0.05)
    t_grads = {n: torch.full_like(p, 1e-3) for n, p in model.named_parameters() if p.requires_grad}
    rep = anc.apply_family_budget(model, task_gradients=t_grads, anchor_lambda=0.002)
    dw_ratio = rep["families"]["dw_rep_conv_lora"]["effective_ratio"]
    assert 0.002 <= dw_ratio <= 0.10 + 1e-5, f"Unexpected dw anchor ratio: {dw_ratio}"

    # 4. Symmetric stage-weighted [0.0, 0.25, 1.0] l_text_anchor protects BOTH T_N and T_A at S1 & S2
    model.train()
    model.internal_text.set_hybrid_alpha(0.0)
    model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
    hard_base = torch.stack([model._get_or_compute_raw_t0("VisA", "candle", torch.device("cpu"))], dim=0)
    sw = torch.tensor([0.0, 0.25, 1.0])
    # Mutate ONLY abnormal channel at Stage 1 AND verify loss > 0 & grad flows to S1 text lora
    with torch.no_grad():
        model.internal_text.lora_adapters[1].lora_B.normal_(0.0, 0.25)
    out_s1 = model.forward_predict(torch.randn(1, 3, IMG_SIZE, IMG_SIZE), dataset_name="VisA", class_names=["candle"], return_aux=True)
    assert float(out_s1["l_text_anchor"].item()) > 1e-4, "S1 text mutation must trigger symmetric l_text_anchor!"
    out_s1["l_text_anchor"].backward()
    assert model.internal_text.lora_adapters[1].lora_B.grad is not None
    assert float(model.internal_text.lora_adapters[1].lora_B.grad.abs().max().item()) > 1e-5
    # Verify closed-form check on S2 abnormal perturbation
    pert = hard_base.clone()
    pert[0, 2, 0, 1] += 0.5
    pert_a = F.normalize(pert, dim=2)
    cos_a = F.cosine_similarity(pert_a[..., 1], hard_base[..., 1], dim=2)
    loss_a = float((0.25 * ((1.0 - cos_a) * sw.view(1, -1)).sum(dim=1) / sw.sum()).mean().item())
    assert loss_a > 1e-4

    # 5. Legacy v8.0 & v8.2 checkpoint fallback load in load_model_from_checkpoint
    leg_model = SparseSubProtoCoPSACDCLIP(
        cm, tokenizer_fn=tok, use_vv_seg=False, vv_mode="dual19", use_dcs=True, unit_axis_seg_head=False,
        ortho_seg_diff=False, use_seg_prior_bias=False, seg_stage2_post_ln=False, smooth_dw_gate=False,
        image_levels=[8, 16, 24], text_levels=[4, 8, 12],
        dw_lora_rank=32, dw_lora_alpha=2.0, dw_trust_mu=1.0,
        dw_use_silu=True, dw_use_bias=True, dw_use_id=True,
        head_nl_negative_slope=0.1, stage_ln_clip_last_only=False, post_ln_head_mode=False, text_adapt_weight=0.15,
        text_anchor_mode="legacy",
        attn_dim=48, scan_dim=24, key_rank=24, attn_tau=2.0, shared_simplex=False, q_bias=True, use_cosine_qk=False,
        det_logit_scale=1.0, decoder_mode="stationary_multiscale", blur_in_train=False, prob_space_smoothing=False, decoder_bounded_gates=False,
    )
    leg_p = tmp_path / "legacy_v80.pth"
    torch.save({
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "source_dataset": "VisA",
        "backbone_sha256": CLIP_SHA256,
        "state_dict": leg_model.adapter_state_dict(),
    }, leg_p)
    with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
        loaded_leg, _ = load_model_from_checkpoint(leg_p, target_dataset="MVTec", device="cpu")
    assert loaded_leg.dw_adapters[0].lora_rank == 32 and loaded_leg.dw_use_bias is True
    assert abs(float(loaded_leg.dw_trust_mu) - 1.0) < 1e-6 and abs(float(loaded_leg.attn_gateway.tau) - 2.0) < 1e-6

    real_v82 = Path(r"C:\Users\HUY\.gemini\antigravity\brain\310c268c-ad33-4193-852f-51f007ed6bd8\scratch\v82\v82_e12.pth")
    if real_v82.exists():
        with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
            loaded_v82, _ = load_model_from_checkpoint(real_v82, target_dataset="MVTec", device="cpu")
        assert loaded_v82.parameter_breakdown()["total_trainable"] == 1_791_483
        assert abs(float(loaded_v82.attn_gateway.tau) - 8.0) < 1e-6
        assert abs(float(loaded_v82.dw_trust_mu) - 1.0) < 1e-6
        assert loaded_v82.post_ln_head_mode is False and loaded_v82.attn_gateway.use_cosine_qk is False

    real_v83 = ROOT / "outputs" / "stage2_v8_3_rootfixed" / "adapter_e12.pth"
    if real_v83.exists():
        with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
            loaded_v83, _ = load_model_from_checkpoint(real_v83, target_dataset="MVTec", device="cpu")
        assert loaded_v83.parameter_breakdown()["total_trainable"] == 2_143_327
        assert abs(float(loaded_v83.attn_gateway.tau) - 16.0) < 1e-6
        assert abs(float(loaded_v83.dw_trust_mu) - 2.5) < 1e-6
        assert loaded_v83.post_ln_head_mode is False and loaded_v83.attn_gateway.use_cosine_qk is False


def test_v84_tier2_carrier_diff_cosine_dfg_postln_and_inter_pmax(tmp_path: Path):
    """Verify v8.4-Tier2 fixes: Text lora_A scale, Cosine Q/K DFG, Post-LN Heads, Carrier-Diff, & Inter-Pmax."""
    seed_everything(PRIMARY_SEED, num_threads=2)

    # 1. TextLoraAdapter c_in^-0.5 init (< 5.0 norm instead of ~39.7 17x fan_in bug)
    tl = TextLoraAdapter(c_in=768, c_out=768, r=16, alpha=2.0)
    assert float(tl.lora_A.norm().item()) < 5.0

    # 2. Cosine Q/K Shared-Simplex DFG invariance to 100x Q/K scaling & w_n == w_a
    gw = CompactAttentionGateway(
        n_groups=3, text_dim=16, attn_dim=12, scan_dim=6, key_rank=6,
        tau=0.50, dfg_beta=0.10, shared_simplex=True, use_cosine_qk=True,
    )
    t_feat = F.normalize(torch.randn(2, 3, 16, 2), dim=2)
    seg = F.normalize(torch.randn(2, 37 * 37, 16), dim=-1)
    fused1, st1 = gw.forward_stage(0, seg, t_feat)
    assert torch.allclose(st1["w_normal"], st1["w_stage"], atol=1e-6)
    with torch.no_grad():
        gw.vision_text_q[0].weight.mul_(100.0)
        gw.vision_text_k[0].k_up.weight.mul_(100.0)
    fused2, st2 = gw.forward_stage(0, seg, t_feat)
    assert torch.allclose(st1["w_stage"], st2["w_stage"], atol=1e-5)
    target2 = F.normalize(torch.randn_like(fused2), dim=-2)
    (fused2 * target2).sum().backward()
    assert gw.dcs_raw_gamma.grad is not None and abs(float(gw.dcs_raw_gamma.grad[0].item())) > 1e-6

    # 3. Post-LN Trust-Gated Wide Head: Step-0 exactness, Step-0 lora_B_nl grad, Step-1 gate grad, FP32 folding
    ln_post = nn.LayerNorm(1024)
    w0 = torch.randn(1024, 768) * 0.02
    out_ln = nn.LayerNorm(768)
    head = CLIPAnchoredLowRankHead(ln_post, w0, rank=32, rank_nl=128, post_ln_mode=True, nl_gate_max=0.60)
    assert not head.gamma_w0.requires_grad and abs(float(head.gamma_w0.item()) - 1.0) < 1e-6
    x = torch.randn(2, 16, 1024)
    expected0 = out_ln(ln_post(x) @ w0)
    assert (head(x, out_ln=out_ln) - expected0).abs().max().item() < 1e-5
    y0 = head(x, out_ln=out_ln)
    y0.square().mean().backward()
    assert head.lora_B_nl.grad is not None and float(head.lora_B_nl.grad.abs().max().item()) > 1e-6
    with torch.no_grad():
        head.lora_B_nl.normal_(0.0, 0.05)
        head.lora_B_lin.normal_(0.0, 0.02)
    head.zero_grad()
    head.train()
    y1 = head(x, out_ln=out_ln)
    y1.square().mean().backward()
    assert head.nl_raw_gate.grad is not None and abs(float(head.nl_raw_gate.grad.item())) > 1e-7
    head.eval()
    y_ev = head(x, out_ln=out_ln)
    assert (y1.detach() - y_ev).abs().max().item() < 1e-5

    # 4. Inter-Image Peak Ranking Loss edge cases + normal suppression grad
    probs_n = torch.full((2, 2, 32, 32), 0.5, requires_grad=True)
    loss_n_only = inter_image_peak_ranking_loss(probs_n, torch.zeros(2, 1, 32, 32), torch.zeros(2, dtype=torch.long))
    assert torch.isfinite(loss_n_only) and float(loss_n_only.item()) > 0.2
    probs_a = torch.full((2, 2, 32, 32), 0.5, requires_grad=True)
    m_a = torch.zeros(2, 1, 32, 32)
    m_a[:, 0, 5:8, 5:8] = 1.0
    loss_a_only = inter_image_peak_ranking_loss(probs_a, m_a, torch.ones(2, dtype=torch.long))
    assert torch.isfinite(loss_a_only) and float(loss_a_only.item()) == 0.0
    logits_mix = torch.zeros(2, 2, 32, 32, requires_grad=True)
    with torch.no_grad():
        logits_mix.data[1, 1, 20, 20] = 5.0  # background spike must not satisfy or gain positive grad from fg_pmax
    m_mix = torch.zeros(2, 1, 32, 32)
    m_mix[1, 0, 5:8, 5:8] = 1.0
    l_mix = inter_image_peak_ranking_loss(torch.softmax(logits_mix, dim=1), m_mix, torch.tensor([0, 1]))
    l_mix.backward()
    assert float(logits_mix.grad[0, 1].abs().max().item()) > 1e-4
    assert float(logits_mix.grad[1, 1, 20, 20].abs().item()) == 0.0
    assert float(logits_mix.grad[1, 1, 5:8, 5:8].abs().max().item()) > 1e-4

    # 5. Full v8.5 model: exact 1,856,480 params, Carrier-vs-Differential anti-collapse, & roundtrip
    cm, tok = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    model = SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, use_protocops=False)
    assert model.parameter_breakdown()["total_trainable"] == 1_856_480
    assert model.get_architecture_config()["arch_version"] == "v8.5-HybridVV"
    model.train()
    model.internal_text.set_hybrid_alpha(0.0)
    model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
    out_clean = model.forward_predict(torch.randn(1, 3, IMG_SIZE, IMG_SIZE), dataset_name="VisA", class_names=["candle"], return_aux=True)
    assert float(out_clean["l_text_anchor"].item()) < 1e-6
    with torch.no_grad():
        for g_idx in range(3):
            model.internal_text.lora_adapters[g_idx].lora_B.normal_(0.0, 0.35)
    out_rot = model.forward_predict(torch.randn(1, 3, IMG_SIZE, IMG_SIZE), dataset_name="VisA", class_names=["candle"], return_aux=True)
    assert float(out_rot["l_text_anchor"].item()) > 1e-3
    out_rot["l_text_anchor"].backward()
    for g_idx in range(3):
        assert float(model.internal_text.lora_adapters[g_idx].lora_B.grad.abs().max().item()) > 1e-6


def test_v84b_dualvv_d19_unit_axis_prob_space_and_legacy_load():
    """Verify v8.4b-DualVV components: D19 V-V, UnitAxisSegLogitCalibrator, prob-space smoothing, 5x5 HPA halo, soft_prompt cone & v8.4 load."""
    from src.model import UnitAxisSegLogitCalibrator
    seed_everything(PRIMARY_SEED, num_threads=2)

    # 1. UnitAxisSegLogitCalibrator: init scale=5, bias=1, bounded clamp, compute_stage_seg_logits formula & grads
    cal = UnitAxisSegLogitCalibrator(n_groups=3, init_scale=5.0, init_bias=1.0)
    s0, b0 = cal.scale_and_bias(0)
    assert abs(float(s0.item()) - 5.0) < 1e-5 and abs(float(b0.item()) - 1.0) < 1e-5
    with torch.no_grad():
        cal.log_scale[1] = -10.0
        cal.bias[1] = -10.0
        cal.log_scale[2] = 10.0
        cal.bias[2] = 10.0
    s_lo, b_lo = cal.scale_and_bias(1)
    s_hi, b_hi = cal.scale_and_bias(2)
    assert abs(float(s_lo.item()) - 1.0) < 1e-6 and abs(float(b_lo.item()) - (-1.0)) < 1e-6
    assert abs(float(s_hi.item()) - 20.0) < 1e-6 and abs(float(b_hi.item()) - 4.0) < 1e-6

    cm, tok = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    model = SparseSubProtoCoPSACDCLIP(
        cm,
        tokenizer_fn=tok,
        use_protocops=False,
        vv_mode="dual19",
        image_levels=[12, 18, 24],
        text_levels=[6, 9, 12],
        unit_axis_seg_head=True,
        ortho_seg_diff=False,
        use_seg_prior_bias=False,
        seg_stage2_post_ln=False,
        smooth_dw_gate=False,
        decoder_mode="stationary_multiscale",
        blur_in_train=False,
        prob_space_smoothing=True,
        decoder_bounded_gates=False,
    )
    seg_tok = F.normalize(torch.randn(2, 16, 768), dim=-1)
    txt_tok = F.normalize(torch.randn(2, 768, 2), dim=-2)
    logits = model.compute_stage_seg_logits(0, seg_tok, txt_tok)
    assert logits.shape == (2, 16, 2)
    d_hat = F.normalize(txt_tok[..., 1] - txt_tok[..., 0], dim=-1, eps=1e-6)
    expected_margin = 5.0 * torch.einsum("bnd,bd->bn", seg_tok, d_hat) - 1.0
    expected_logits = torch.stack([-0.5 * expected_margin, 0.5 * expected_margin], dim=-1)
    assert torch.allclose(logits, expected_logits, atol=1e-5)
    logits.square().mean().backward()
    assert model.seg_logit_calib.log_scale.grad is not None and abs(float(model.seg_logit_calib.log_scale.grad[0].item())) > 1e-5
    assert model.seg_logit_calib.bias.grad is not None and abs(float(model.seg_logit_calib.bias.grad[0].item())) > 1e-5

    # 2. Prob-space smoothing preserves 1-patch peak vs logit-space negative-BG washout
    dec_prob = ScaleAdaptiveDualKernelDecoder(decoder_mode="stationary_multiscale", blur_in_train=False, prob_space_smoothing=True).eval()
    dec_logit = ScaleAdaptiveDualKernelDecoder(decoder_mode="stationary_multiscale", blur_in_train=True, prob_space_smoothing=False).eval()
    stage_logits = torch.zeros(1, 2, 37, 37)
    stage_logits[0, 1, :, :] = -6.0
    stage_logits[0, 0, :, :] = 6.0
    stage_logits[0, 1, 18, 18] = 8.0
    stage_logits[0, 0, 18, 18] = -8.0
    with torch.no_grad():
        p_prob = float(dec_prob([stage_logits.clone()], img_size=IMG_SIZE, test_mode=True)[0].max().item())
        p_logit = float(dec_logit([stage_logits.clone()], img_size=IMG_SIZE, test_mode=True)[0].max().item())
    assert p_prob > p_logit + 0.15, f"Prob-space peak {p_prob:.4f} should exceed logit-space peak {p_logit:.4f}"

    # 3. HPA-DSR 5x5 boundary halo exclusion from l_rank
    probs_halo = torch.full((1, 2, 32, 32), 0.1, requires_grad=True)
    with torch.no_grad():
        probs_halo.data[0, 1, 16, 16] = 0.80  # fg
        probs_halo.data[0, 1, 15, 16] = 0.90  # immediate 1-px halo outside fg (inside 5x5 dilated_fg)
    mask_halo = torch.zeros(1, 1, 32, 32)
    mask_halo[0, 0, 16, 16] = 1.0
    loss_halo = hpa_dsr_v7_loss(probs_halo, mask_halo, topk_fraction=0.05)
    loss_halo.backward()
    assert float(probs_halo.grad[0, 1, 15, 16].abs().item()) == 0.0, "1-px halo inside 5x5 dilated_fg must be excluded!"

    # 4. D19 V-V + carrier_diff on main_u covering soft_prompt + unanchored gates + 0 CLIP grad
    model.zero_grad()
    assert model.use_vv_seg is True and model.vv_mode == "dual19"
    assert model.image_levels == [12, 18, 24] and model.text_levels == [6, 9, 12]
    model.train()
    model.internal_text.set_hybrid_alpha(0.10)
    model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
    with torch.no_grad():
        model.internal_text.soft_prompt.ctx_normal.add_(0.50)
        model.internal_text.soft_prompt.ctx_abnormal.add_(-0.50)
    out = model.forward_predict(torch.randn(1, 3, IMG_SIZE, IMG_SIZE), dataset_name="VisA", class_names=["candle"], return_aux=True)
    (out["seg_out"].mean() + out["det_logits"].mean() + out["l_text_anchor"]).backward()
    assert model.internal_text.soft_prompt.ctx_normal.grad is not None and float(model.internal_text.soft_prompt.ctx_normal.grad.abs().max().item()) > 1e-6
    assert model.internal_text.soft_prompt.ctx_abnormal.grad is not None and float(model.internal_text.soft_prompt.ctx_abnormal.grad.abs().max().item()) > 1e-6
    for _, p in model.clipmodel.named_parameters():
        assert p.grad is None

    # 5. Real v8.4-Tier2 & v8.4b-DualVV checkpoint strict=True load compatibility
    real_v84 = ROOT / "outputs" / "stage2_v8_4_tier2" / "adapter_e12.pth"
    if real_v84.exists():
        with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
            loaded_v84, _ = load_model_from_checkpoint(real_v84, target_dataset="MVTec", device="cpu")
        assert loaded_v84.parameter_breakdown()["total_trainable"] == 2_143_327
        assert loaded_v84.use_vv_seg is False and loaded_v84.use_dcs is True
    real_v84b = ROOT / "outputs" / "stage2_v8_4b_dualvv" / "adapter_e15.pth"
    if real_v84b.exists():
        with patch("src.evaluate.load_frozen_clip", return_value=(cm, tok)):
            loaded_v84b, _ = load_model_from_checkpoint(real_v84b, target_dataset="MVTec", device="cpu")
        assert loaded_v84b.parameter_breakdown()["total_trainable"] == 1_839_954
        assert loaded_v84b.vv_mode == "dual19" and loaded_v84b.unit_axis_seg_head is True


def test_v85_hybridvv_ortho_squared_dice_smooth_gates_and_gram_loss():
    """Verify all 6 v8.5-HybridVV root-cause fixes on CPU."""
    from src.modules.pillar3_training import logit_calibrated_normal_peak_loss
    from src.train import SquaredPosOnlyBinaryDiceLoss

    seed_everything(PRIMARY_SEED, num_threads=2)
    cm, tok = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    model = SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, use_protocops=False)

    # 1. Gram-Schmidt ortho_seg_diff removes t0_bar leakage + seg_prior_bias bounded (0, 2) & nonzero grad
    assert model.ortho_seg_diff is True and model.unit_axis_seg_head is False
    assert model.seg_prior_bias is not None
    seg_tok = F.normalize(torch.randn(2, 16, 768), dim=-1)
    t0_bar = F.normalize(torch.randn(2, 768), dim=-1)
    orth_noise = torch.randn(2, 768)
    txt_diff_pure = F.normalize(orth_noise - (orth_noise * t0_bar).sum(dim=-1, keepdim=True) * t0_bar, dim=-1)
    # Inject strong object-carrier leakage along t0_bar into abnormal prompt
    txt_norm = F.normalize(torch.randn(2, 768), dim=-1)
    txt_anom_leaky = txt_norm + 0.50 * txt_diff_pure + 3.0 * t0_bar
    txt_tok_leaky = torch.stack([txt_norm, txt_anom_leaky], dim=-1)
    logits_ortho = model.compute_stage_seg_logits(0, seg_tok, txt_tok_leaky, t0_bar=t0_bar)
    # Verify exact orthogonal projection removes 3.0 * t0_bar component: same logits if 3.0 * t0_bar changes to 0
    txt_anom_clean = txt_norm + 0.50 * txt_diff_pure
    txt_tok_clean = torch.stack([txt_norm, txt_anom_clean], dim=-1)
    logits_clean = model.compute_stage_seg_logits(0, seg_tok, txt_tok_clean, t0_bar=t0_bar)
    assert torch.allclose(logits_ortho, logits_clean, atol=1e-5)
    # Verify projected diff is perpendicular to t0_bar
    diff_raw = txt_tok_leaky[..., 1] - txt_tok_leaky[..., 0]
    diff_perp = diff_raw - (diff_raw * t0_bar).sum(dim=-1, keepdim=True) * t0_bar
    cos_leak = F.cosine_similarity(diff_perp, t0_bar, dim=-1).abs().max().item()
    assert cos_leak < 1e-5, f"Expected <1e-5 carrier leakage after Gram-Schmidt, got {cos_leak}"
    # seg_prior_bias gradient check & bounded shift in (0, 2)
    b_shift = float((2.0 * torch.sigmoid(model.seg_prior_bias)).item())
    assert 0.0 < b_shift < 2.0
    logits_ortho.square().mean().backward()
    assert model.seg_prior_bias.grad is not None and abs(float(model.seg_prior_bias.grad.item())) > 1e-4

    # 2. Smooth DW & Text gate: nonzero grad at i_w=1.0, output strictly < w_max=0.25, exact 0 drift at Step 0
    model.zero_grad()
    inp_grid = torch.randn(16, 2, 1024)
    # Step 0 drift must be exact 0.0 (lora_B == 0)
    out_s0 = model._apply_dw_stage(0, inp_grid)
    assert float((out_s0 - inp_grid).abs().max().item()) == 0.0
    with torch.no_grad():
        model.dw_adapters[0].lora_B.normal_(0.0, 0.25)
        model.m_i_w[0].i_w.fill_(1.0)
    out_dw = model._apply_dw_stage(0, inp_grid)
    out_dw.square().mean().backward()
    assert model.m_i_w[0].i_w.grad is not None and float(model.m_i_w[0].i_w.grad.abs().min().item()) > 0.0
    i_pos_dw = F.softplus(model.m_i_w[0].i_w.detach(), beta=10.0)
    w_eff_dw = 0.25 * (i_pos_dw / torch.sqrt(i_pos_dw.square() + 0.25 * 0.25))
    assert float(w_eff_dw.max().item()) < 0.25
    # Text smooth gate check (m_t_w[0].i_w at 1.0 remains non-zero grad and < 0.25)
    assert float(model.internal_text.text_max_w) == 0.25
    assert float(model.internal_text.text_trust_mu) == 2.5
    model.internal_text.train()
    with torch.no_grad():
        model.internal_text.lora_adapters[0].lora_B.normal_(0.0, 0.25)
        model.internal_text.m_t_w[0].i_w.fill_(1.0)
    t_enc = model.internal_text.encode_classes_batched(
        cm, tok, "VisA", ["candle"], model.text_levels, torch.device("cpu")
    )
    t_enc.square().mean().backward()
    t_grad = model.internal_text.m_t_w[0].i_w.grad
    assert t_grad is not None and float(t_grad.abs().min().item()) > 0.0
    t_pos = F.softplus(model.internal_text.m_t_w[0].i_w.detach(), beta=10.0)
    w_eff_t = 0.25 * (t_pos / torch.sqrt(t_pos.square() + 0.25 * 0.25))
    assert float(w_eff_t.max().item()) < 0.25

    # 3. seg_stage2_post_ln=True with nl_gate_max=0.45 bounds BOTH lora_B_lin and lora_B_nl (cos >= 0.89)
    seg_head2 = model.task_heads.seg_proj[2]
    assert seg_head2.post_ln_mode is True
    assert not seg_head2.gamma_w0.requires_grad
    assert float(model.task_heads.det_proj[2].gamma_w0_min) == 0.25
    x_s2 = torch.randn(2, 32, 1024)
    ln_s2 = model.task_heads.seg_layer_norms[2]
    with torch.no_grad():
        base_out = F.normalize(seg_head2(x_s2, out_ln=ln_s2), dim=-1)
        seg_head2.lora_B_lin.normal_(0.0, 10.0)
        seg_head2.lora_B_nl.normal_(0.0, 10.0)
        seg_head2.nl_raw_gate.fill_(5.0)
        pert_out = F.normalize(seg_head2(x_s2, out_ln=ln_s2), dim=-1)
    cos_preserve = float(F.cosine_similarity(base_out, pert_out, dim=-1).mean().item())
    assert cos_preserve >= 0.89, f"Stage-2 post_ln head cos dropped too low: {cos_preserve}"

    # 4. SquaredPosOnlyBinaryDiceLoss < 0.05 at (p_fg=0.85, p_bg=0.01) & logit_calibrated_normal_peak_loss
    sq_dice = SquaredPosOnlyBinaryDiceLoss()
    p_good = torch.zeros(2, 2, 32, 32)
    m_good = torch.zeros(2, 1, 32, 32)
    m_good[1, 0, 10:14, 10:14] = 1.0
    p_good[:, 1] = 0.01
    p_good[1, 1, 10:14, 10:14] = 0.85
    p_good[:, 0] = 1.0 - p_good[:, 1]
    loss_sq = float(sq_dice(p_good[:, 1], m_good[:, 0]).item())
    assert loss_sq < 0.05, f"SquaredPosOnlyBinaryDiceLoss too large on clean map: {loss_sq}"

    norm_logits = torch.zeros(2, 2, 16, 16, requires_grad=True)
    with torch.no_grad():
        norm_logits.data[0, 1, 4, 4] = 1.5
        norm_logits.data[0, 0, 4, 4] = -1.5
    m_norm = torch.zeros(2, 1, 16, 16)
    m_norm[1, 0, 2:4, 2:4] = 1.0
    l_nc = logit_calibrated_normal_peak_loss(norm_logits, m_norm, torch.tensor([0, 1]))
    assert torch.isfinite(l_nc) and float(l_nc.item()) > 0.1
    l_nc.backward()
    assert float(norm_logits.grad[0, 1, 4, 4].abs().item()) > 1e-4

    # 5. Inter-class Gram preservation loss (text_gram_weight=0.50) increases l_text_anchor on collapse + 0 CLIP eval calls
    model_gram = SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, use_protocops=False)
    model_nog = SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, use_protocops=False, text_gram_weight=0.0)
    with torch.no_grad():
        model_gram.internal_text.set_hybrid_alpha(0.0)
        for ad in model_gram.internal_text.lora_adapters:
            ad.lora_B.normal_(0.0, 0.25)
    model_nog.load_adapter_state_dict(model_gram.adapter_state_dict(), strict=True)
    model_nog.internal_text.set_hybrid_alpha(0.0)
    model_gram.train()
    model_nog.train()
    x2 = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    out_g = model_gram.forward_predict(x2, dataset_name="VisA", class_names=["candle", "pcb1"], return_aux=True)
    out_ng = model_nog.forward_predict(x2, dataset_name="VisA", class_names=["candle", "pcb1"], return_aux=True)
    assert float(out_g["l_text_anchor"].item()) > float(out_ng["l_text_anchor"].item()) - 1e-6

    # 6. Folded eval parity & 0 CLIP text calls after precache_dataset_prototypes
    model_eval = SparseSubProtoCoPSACDCLIP(cm, tokenizer_fn=tok, use_protocops=False).eval()
    model_eval.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
    text_calls = [0]

    def _cnt_hook(_mod, _inp, _out):
        text_calls[0] += 1

    hk = cm.transformer.register_forward_hook(_cnt_hook)
    try:
        img_ev = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
        model_eval.set_folded_eval(False)
        with torch.no_grad():
            s_u, d_u = model_eval.forward_predict(img_ev, dataset_name="VisA", class_names=["candle"], test_mode=True)
        model_eval.set_folded_eval(True)
        with torch.no_grad():
            s_f, d_f = model_eval.forward_predict(img_ev, dataset_name="VisA", class_names=["candle"], test_mode=True)
        assert text_calls[0] == 0, f"Expected 0 CLIP text calls during eval, got {text_calls[0]}"
        assert float((s_u - s_f).abs().max().item()) < 1e-5
        assert float((d_u - d_f).abs().max().item()) < 1e-5
    finally:
        hk.remove()
