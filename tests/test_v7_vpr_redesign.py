import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clip_backbone import load_frozen_clip
from src.config import (
    CLIP_SHA256,
    DEFAULT_BG_CLUSTER_MODE,
    DEFAULT_KEEP_RATIOS,
    DEFAULT_PRUNING_LAYERS,
    IMG_SIZE,
    PARAM_REDUCTION_MIN_X,
    PRIMARY_SEED,
    SINK_MAX_COUNT,
    seed_everything,
)
from src.data import (
    RandomGrayscaleTransform,
    RandomMultiplicativeSpeckleTransform,
    RandomSmoothBiasFieldTransform,
    RandomWindowGammaContrastTransform,
    assert_no_source_target_leakage,
)
from src.evaluate import load_model_from_checkpoint
from src.model import SparseSubProtoCoPSACDCLIP
from src.modules.clip_anchored_heads import CLIPAnchoredLowRankHead, DualCLIPAnchoredWideHeadsV7
from src.modules.dw_rep_conv_lora import DWRepConvLoRA, RepConvLoRAV7
from src.modules.lite_protocops import LiteProtoCoPS, SafeProtoCoPSV7, extract_stage1_prototypes
from src.modules.pillar3_training import (
    ZeroOriginFamilySafeAnchor,
    compute_tta_distillation_loss,
    hpa_dsr_v7_loss,
)
from src.modules.sink_safe_pruning import (
    CalibratedDualKernelDecoderV7,
    ScaleAdaptiveDualKernelDecoder,
    compute_normal_bank_vlad_residual,
    compute_soft_dustbin_weights,
    dustbin_cleaned_dual_gem_det_logits,
    gather_tokens_with_bg_clusters,
    identify_norm_sink_tokens,
)
from src.train import CHECKPOINT_SCHEMA_VERSION, PosOnlyBinaryDiceLoss, validate_resume_contract


def _make_tiny_stub_backbone(d_model: int = 1024, d_out: int = 768):
    ln_post = nn.LayerNorm(d_model)
    nn.init.ones_(ln_post.weight)
    nn.init.zeros_(ln_post.bias)
    base_proj = torch.randn(d_model, d_out) * 0.02
    return ln_post, base_proj


def test_v7_vpr_config_defaults():
    assert DEFAULT_PRUNING_LAYERS == (16, 20)
    assert DEFAULT_KEEP_RATIOS == (1.0, 1.0)
    assert DEFAULT_BG_CLUSTER_MODE == "spherical_kmeans"
    assert SINK_MAX_COUNT == 24
    assert PARAM_REDUCTION_MIN_X == 5.0
    assert CHECKPOINT_SCHEMA_VERSION == 5


def test_dw_rep_conv_lora_folding_parity():
    seed_everything(PRIMARY_SEED)
    mod = RepConvLoRAV7(c_in=1024, c_out=1024, lora_rank=24, groups=1)
    assert isinstance(mod, DWRepConvLoRA)
    assert hasattr(mod, "conv_3x3")
    assert hasattr(mod, "conv_5x5")

    with torch.no_grad():
        for p in mod.parameters():
            p.normal_(0.0, 0.02)

    x = torch.randn(9 * 9, 2, 1024)  # [H*W, B, C_in]
    mod.train()
    y_train = mod(x)
    mod.eval()
    y_eval = mod(x)
    assert y_train.shape == (81, 2, 1024)
    assert (y_train - y_eval).abs().max().item() < 1e-4


def test_clip_anchored_wide_head_v7_folding_and_step0():
    seed_everything(PRIMARY_SEED)
    ln_post, base_proj = _make_tiny_stub_backbone()
    head = CLIPAnchoredLowRankHead(
        ln_post=ln_post,
        clip_visual_proj=base_proj,
        rank=32,
        rank_nl=64,
        nonlinear=True,
    )
    assert hasattr(head, "stage_ln")
    assert hasattr(head, "lora_A_lin")
    assert hasattr(head, "lora_B_lin")
    assert hasattr(head, "lora_A_nl")
    assert hasattr(head, "bias_A_nl")
    assert hasattr(head, "lora_B_nl")
    assert not hasattr(head, "Lat_LN")

    x = torch.randn(2, 16, 1024)
    expected = ln_post(x) @ base_proj
    out_step0 = head(x)
    assert (out_step0 - expected).abs().max().item() < 1e-5

    with torch.no_grad():
        head.lora_B_lin.normal_(0.0, 0.02)
        head.lora_B_nl.normal_(0.0, 0.02)
        head.bias_A_nl.normal_(0.0, 0.02)
    head.train()
    y_train = head(x)
    head.eval()
    y_eval = head(x)
    assert (y_train - y_eval).abs().max().item() < 1e-4

    dual = DualCLIPAnchoredWideHeadsV7(ln_post=ln_post, clip_visual_proj=base_proj)
    assert len(dual.seg_proj) == 3 and len(dual.det_proj) == 3


def test_sink_v7_corner_2patch_and_incoherent_filtering():
    seed_everything(PRIMARY_SEED)
    bsz, side = 1, 37
    n_tok = side * side
    base_dir = torch.randn(1, 1, 64)
    base_dir = base_dir / base_dir.norm(dim=-1, keepdim=True)
    tokens = base_dir + 0.08 * torch.randn(bsz, n_tok, 64)
    tokens = tokens / tokens.norm(dim=-1, keepdim=True) * 10.0

    # Coherent 2x2 bright lesion at center (rows 17..18, cols 17..18): MUST NOT be sink
    lesion_dir = -base_dir / base_dir.norm(dim=-1, keepdim=True)
    for r in (17, 18):
        for c in (17, 18):
            idx = r * side + c
            tokens[:, idx, :] = lesion_dir * 120.0

    # Isolated incoherent sink at corner (0, 0): MUST be caught as sink
    ortho_dir = torch.randn(1, 64)
    ortho_dir = ortho_dir - (ortho_dir * base_dir.squeeze(1)).sum(dim=-1, keepdim=True) * base_dir.squeeze(1)
    ortho_dir = ortho_dir / ortho_dir.norm(dim=-1, keepdim=True)
    tokens[:, 0, :] = ortho_dir * 120.0

    risk = torch.zeros(bsz, n_tok)
    sink_indices, sink_mask = identify_norm_sink_tokens(
        tokens,
        risk=risk,
        max_sinks=24,
    )
    assert sink_mask.shape == (bsz, n_tok)
    assert sink_indices.ndim == 2
    assert bool(sink_mask[0, 0].item()) is True
    for r in (17, 18):
        for c in (17, 18):
            assert bool(sink_mask[0, r * side + c].item()) is False


def test_dustbin_vlad_and_dual_gem_fp16_bf16_fp32():
    seed_everything(PRIMARY_SEED)
    bsz, side = 2, 37
    n_tok = side * side
    tokens = torch.randn(bsz, n_tok, 64)
    sink_mask = torch.zeros(bsz, n_tok, dtype=torch.bool)
    sink_mask[:, 0] = True
    prelim_risk = torch.rand(bsz, n_tok) * 0.2

    w_dust = compute_soft_dustbin_weights(tokens, sink_mask, grid_side=side)
    assert w_dust.shape == (bsz, n_tok)
    assert (w_dust[:, 0] == 1.0).all()
    assert ((1.0 - w_dust) * (~sink_mask).float()).sum(dim=-1).min().item() >= 15.9

    z_vlad, r_vlad_01 = compute_normal_bank_vlad_residual(
        tokens, sink_mask, prelim_risk, w_dust=w_dust, n_clusters=4, safe_fraction=0.75, grid_side=side
    )
    assert z_vlad.shape == (bsz, n_tok)
    assert r_vlad_01.shape == (bsz, n_tok)
    assert torch.isfinite(r_vlad_01).all() and torch.isfinite(z_vlad).all()
    assert r_vlad_01.min().item() >= 0.0 and r_vlad_01.max().item() <= 1.0

    # Prop. 2 gather with spherical_kmeans: patch_grid [N, B, D]
    cls_tok = torch.randn(1, bsz, 64)
    patch_grid = tokens.permute(1, 0, 2).contiguous()
    k_keep = int(round(0.55 * n_tok))
    keep_indices = torch.arange(k_keep, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    keep_mask = torch.zeros(bsz, n_tok, dtype=torch.bool)
    keep_mask[:, :k_keep] = True

    seq_lbd, bg_counts, cluster_masks = gather_tokens_with_bg_clusters(
        cls_tok,
        patch_grid,
        keep_indices,
        keep_mask,
        sink_mask,
        n_bg_clusters=4,
        bg_cluster_mode="spherical_kmeans",
    )
    assert seq_lbd.shape == (1 + k_keep + 4, bsz, 64)
    assert bg_counts.shape == (bsz, 4)
    assert cluster_masks is not None and cluster_masks.shape == (bsz, 4, n_tok)
    assert torch.isfinite(seq_lbd).all()

    # Dual-Scale GAP + Centered-GeM across FP32, BF16, FP16
    stage_text = torch.randn(64, 2)
    stage_text = stage_text / stage_text.norm(dim=0, keepdim=True)
    raw_p = torch.tensor(0.0, requires_grad=True)
    raw_beta = torch.tensor(0.0, requires_grad=True)

    for dt in (torch.float32, torch.bfloat16, torch.float16):
        dtok = tokens.to(dt)
        stext = stage_text.to(dt)
        wd = w_dust.to(dt)
        out = dustbin_cleaned_dual_gem_det_logits(
            dtok, stext, sink_mask, wd, det_logit_scale=10.0, raw_p=raw_p, raw_beta=raw_beta, grid_side=side
        )
        assert out.shape == (bsz, 2)
        assert torch.isfinite(out).all()

    out32 = dustbin_cleaned_dual_gem_det_logits(
        tokens, stage_text, sink_mask, w_dust, det_logit_scale=10.0, raw_p=raw_p, raw_beta=raw_beta, grid_side=side
    )
    loss = out32[:, 1].sum()
    loss.backward()
    assert raw_p.grad is not None and torch.isfinite(raw_p.grad)
    assert raw_beta.grad is not None and torch.isfinite(raw_beta.grad)


def test_safe_protocops_v7_and_decoder_v7():
    seed_everything(PRIMARY_SEED)
    bsz, side = 2, 37
    n_tok = side * side
    seg_norm = torch.randn(bsz, n_tok, 768)
    seg_norm = seg_norm / seg_norm.norm(dim=-1, keepdim=True)
    text_emb = torch.randn(3, 768, 2)
    text_emb = text_emb / text_emb.norm(dim=1, keepdim=True)
    sink_mask = torch.zeros(bsz, n_tok, dtype=torch.bool)
    w_dust = torch.zeros(bsz, n_tok)

    s1 = extract_stage1_prototypes(
        seg_norm, text_emb[-1], sink_mask=sink_mask, w_dust=w_dust
    )
    assert s1["normal_proto"].shape == (bsz, 768)
    assert s1["abnormal_proto"].shape == (bsz, 768)
    assert s1["anom_confidence"].shape == (bsz, 1)
    assert s1["contrast_gap"].shape == (bsz, 1)

    pc = SafeProtoCoPSV7(text_dim=768, n_groups=3, proto_dim=24)
    assert isinstance(pc, LiteProtoCoPS)
    main_text, synth_text = pc(
        text_emb,
        s1["normal_proto"],
        s1["abnormal_proto"],
        s1["anom_confidence"],
        contrast_gap=s1["contrast_gap"],
        patch_tokens=seg_norm,
        sink_mask=sink_mask,
    )
    assert main_text.shape == (3, bsz, 768, 2)
    assert synth_text.shape == (3, bsz, 768, 2)

    dec = CalibratedDualKernelDecoderV7(blur_in_train=True)
    assert isinstance(dec, ScaleAdaptiveDualKernelDecoder)
    logits = torch.randn(bsz, 2, side, side)
    out_train = dec([logits, logits, logits], img_size=518, test_mode=False, return_probs=True)
    out_test = dec([logits, logits, logits], img_size=518, test_mode=True, return_probs=False)
    assert out_train.shape == (bsz, 2, 518, 518)
    assert out_test.shape == (bsz, 518, 518)

    # Scale invariance 1x == 10x
    w_f_1 = dec.compute_w_fine(logits)
    w_f_10 = dec.compute_w_fine(logits * 10.0)
    assert (w_f_1 - w_f_10).abs().max().item() < 1e-5

    # Regression (VPR Reviewer): negative-shifted OOD map (med=-3.0, mad=0.35, focal 2x2 peak=-0.2)
    # must NOT collapse into coarse 9x9 blur (a_hat=0.50 fallback)
    ood_logits = torch.zeros(1, 2, side, side)
    ood_logits[0, 0] = 3.0
    ood_logits[0, 1] = 0.0  # margin = -3.0 everywhere
    ood_logits[0, 1, 17:19, 17:19] = 2.8  # focal peak margin = -0.2 (+2.8 > 2.5*mad above med)
    w_f_ood = dec.compute_w_fine(ood_logits)
    assert float(w_f_ood.item()) > 0.50, f"Negative-shifted OOD focal peak collapsed w_fine={w_f_ood.item()}"

    # Regression (VPR Reviewer): <1% micro-lesion at det_logit_scale=3.0 preserves GeM contrast & <1% ProtoCoPS conf
    base_tok = F.normalize(torch.randn(1, 1, 64), dim=-1).expand(1, n_tok, 64).clone()
    det_t = F.normalize(torch.randn(64, 2), dim=0)
    det_t = det_t / det_t.norm(dim=0, keepdim=True)
    # Set focal 2x2 lesion aligned with det_t[:, 1]
    anom_dir = F.normalize(det_t[:, 1] - det_t[:, 0], dim=-1)
    norm_dir = -anom_dir
    micro_tok = norm_dir.view(1, 1, 64).expand(1, n_tok, 64).clone()
    micro_tok[:, 17 * side + 17, :] = anom_dir
    micro_tok[:, 17 * side + 18, :] = anom_dir
    micro_tok[:, 18 * side + 17, :] = anom_dir
    micro_tok[:, 18 * side + 18, :] = anom_dir
    rp = torch.tensor(0.0)
    rb = torch.tensor(1.0)
    rb0 = torch.tensor(0.0)
    sm0 = torch.zeros(1, n_tok, dtype=torch.bool)
    l_gap = dustbin_cleaned_dual_gem_det_logits(micro_tok, det_t, sm0, None, 3.0, rp, rb0)
    l_gem = dustbin_cleaned_dual_gem_det_logits(micro_tok, det_t, sm0, None, 3.0, rp, rb)
    margin_gain = float((l_gem[:, 1] - l_gem[:, 0]) - (l_gap[:, 1] - l_gap[:, 0]))
    assert margin_gain > 0.015, f"Centered-GeM collapsed on <1% lesion at det_logit_scale=3.0: gain={margin_gain}"


def test_hpa_dsr_v7_and_pos_only_dice():
    seed_everything(PRIMARY_SEED)
    seg_logits = torch.randn(2, 2, 518, 518, requires_grad=True)
    seg_probs = torch.softmax(seg_logits, dim=1)
    gt_mask = torch.zeros(2, 1, 518, 518)
    gt_mask[0, 0, 200:220, 200:220] = 1.0  # image 0 positive, image 1 pure normal

    hpa = hpa_dsr_v7_loss(seg_probs, gt_mask)
    dice_fn = PosOnlyBinaryDiceLoss()
    dice = dice_fn(seg_probs[:, 1], gt_mask[:, 0], active_mask=gt_mask)
    assert torch.isfinite(hpa) and hpa.item() >= 0.0
    assert torch.isfinite(dice) and dice.item() >= 0.0
    (hpa + dice).backward()
    assert seg_logits.grad is not None and torch.isfinite(seg_logits.grad).all()

    s_det = torch.softmax(torch.randn(2, 2), dim=-1)
    t_det = torch.softmax(torch.randn(2, 2), dim=-1)
    t_seg = torch.softmax(torch.randn(2, 2, 518, 518), dim=1)
    tta = compute_tta_distillation_loss(seg_probs, s_det, t_seg, t_det, gt_mask)
    assert torch.isfinite(tta) and tta.item() >= 0.0
    tta_zero = compute_tta_distillation_loss(seg_probs, s_det, seg_probs.detach(), s_det.detach(), torch.zeros_like(gt_mask))
    assert tta_zero.item() < 1e-6


def test_physics_augmentations_shape_and_range():
    seed_everything(PRIMARY_SEED)
    arr = (np.random.rand(518, 518, 3) * 255.0).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    img_gray = Image.fromarray(arr[:, :, 0], mode="L")
    t_gray = RandomGrayscaleTransform(p=1.0)
    t_bias = RandomSmoothBiasFieldTransform(p=1.0)
    t_win = RandomWindowGammaContrastTransform(p=1.0)
    t_speckle = RandomMultiplicativeSpeckleTransform(p=1.0)

    for tr in (t_gray, t_bias, t_win, t_speckle):
        out = tr(img.copy())
        assert isinstance(out, Image.Image)
        assert out.size == img.size
        out_arr = np.asarray(out)
        assert out_arr.shape == (518, 518, 3)
        assert int(out_arr.min()) >= 0 and int(out_arr.max()) <= 255

        # Regression (PyTorch Engineer): direct grayscale "L" image input must not crash
        out_l = tr(img_gray.copy())
        assert isinstance(out_l, Image.Image) and out_l.size == img_gray.size

    # Symmetric MVTec leakage check
    with pytest.raises(ValueError, match="leaked"):
        assert_no_source_target_leakage("MVTec", "MVTec_all_supervised")


def test_full_v7_vpr_param_budget_step0_and_ckpt_roundtrip(tmp_path: Path):
    seed_everything(PRIMARY_SEED)
    clip_model, tokenize = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    model = SparseSubProtoCoPSACDCLIP(clip_model, tokenizer_fn=tokenize)
    bd = model.parameter_breakdown()
    assert bd["total_trainable"] == 1_856_480
    assert bd["active_requires_grad"] == 1_856_480
    assert bd["vpr_gates"] == 6
    assert bd["scale_decoder_gate"] == 4
    assert bd["total_trainable"] <= 11_110_000 / PARAM_REDUCTION_MIN_X

    anchor = ZeroOriginFamilySafeAnchor(model)
    assert anchor.loss(model).item() < 1e-7

    # Regression (CVPR Reviewer): AddWeight(change_x=False) preserves exact 1.0x Step-0 feature norm
    imgs = torch.randn(1, 3, 518, 518)
    with torch.no_grad():
        patches_in = torch.randn(37 * 37, 1, 1024)
        patches_step0 = model._apply_dw_stage(0, patches_in)
        assert (patches_step0 - patches_in).abs().max().item() < 1e-6

    model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle"])
    aux = model.forward_predict(
        imgs,
        dataset_name="VisA",
        class_names=["candle"],
        return_aux=True,
    )
    assert aux["seg_out"].shape == (1, 2, 518, 518)
    assert aux["det_logits"].shape == (1, 2)
    loss = aux["seg_out"].mean() + aux["det_logits"].mean()
    loss.backward()

    arch_cfg = model.get_architecture_config()
    assert arch_cfg["arch_version"] == "v8.5-HybridVV"
    ckpt_path = tmp_path / "v8_dense_calib_ckpt.pt"
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "source_dataset": "VisA",
        "backbone_sha256": CLIP_SHA256,
        "seed": PRIMARY_SEED,
        "arm_name": "A5_full",
        "code_sha256": "deadbeef",
        "manifest_sha256": "cafebabe",
        "keep_schedule": "curriculum",
        "use_tta_distill": False,
        "tta_start_epoch": 11,
        "use_hpa_dsr": False,
        "amp": True,
        "amp_dtype": "bfloat16",
        "optimizer_state_dict": {},
        "scheduler_state_dict": {},
        **arch_cfg,
        "state_dict": model.adapter_state_dict(),
    }
    torch.save(payload, ckpt_path)
    assert ckpt_path.stat().st_size < 10 * 1024 * 1024

    validate_resume_contract(
        payload,
        dataset="VisA",
        seed=PRIMARY_SEED,
        arm_name="A5_full",
        code_sha="deadbeef",
        manifest_sha="cafebabe",
        arch_cfg=arch_cfg,
        keep_schedule="curriculum",
        use_amp=True,
        amp_dtype="bfloat16",
        use_tta_distill=False,
        tta_start_epoch=11,
        use_hpa_dsr=False,
    )

    # Full evaluate.load_model_from_checkpoint roundtrip (reusing in-memory clip_model to keep CPU test fast)
    with patch("src.evaluate.load_frozen_clip", return_value=(clip_model, tokenize)):
        loaded_model, loaded_payload = load_model_from_checkpoint(
            ckpt_path, target_dataset="MVTec", device="cpu"
        )
    assert int(loaded_payload["schema_version"]) == 5
    assert loaded_model.parameter_breakdown()["total_trainable"] == 1_856_480
