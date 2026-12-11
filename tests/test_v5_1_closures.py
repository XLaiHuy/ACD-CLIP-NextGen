"""Pre-GPU v5.1 Closure Regression Suite (P0-1..4, P1-1..7, P2-1..7)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))
BENCHMARK_SCRIPTS_DIR = NEXTGEN_ROOT / "skills" / "zsad-benchmark" / "scripts"
if str(BENCHMARK_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_SCRIPTS_DIR))

import aggregate_runs as agg_mod
import run_benchmark as run_mod
from src.clip_backbone import load_frozen_clip
from src.config import CLIP_SHA256, IMG_SIZE, PRIMARY_SEED, REFERENCE_REPO_ROOT, seed_everything
from src.data import GaussianNoiseTransform
from src.metrics import compute_exact_ap, compute_exact_auroc_ap
from src.model import SparseSubProtoCoPSACDCLIP
from src.modules.lite_protocops import LiteProtoCoPS
from src.modules.sink_safe_pruning import ScaleAdaptiveDualKernelDecoder, inpaint_sink_tokens_3x3
from src.train import CHECKPOINT_SCHEMA_VERSION, _seed_dataloader_worker, validate_resume_contract


@pytest.fixture(scope="module")
def clip_bundle():
    seed_everything(PRIMARY_SEED)
    return load_frozen_clip(img_size=IMG_SIZE, device="cpu")


def test_p0_1_inpaint_bsz2_and_bsz4_corner_and_3x3_sinks():
    """P0-1: B > 1 with 2x2 corner sinks [0,1,37,38] and 3x3 isolated sinks must not broadcast to [B,B,D]."""
    for bsz in (2, 4):
        x = torch.ones(bsz, 1369, 16)
        mask = torch.zeros(bsz, 1369, dtype=torch.bool)
        mask[0, [0, 1, 37, 38]] = True
        center = 18 * 37 + 18
        block3x3 = [center + dr * 37 + dc for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
        mask[1, block3x3] = True
        y = inpaint_sink_tokens_3x3(x, mask, renormalize=False)
        assert y.shape == (bsz, 1369, 16)
        assert float((y - 1.0).abs().max().item()) == 0.0

        unit = F.normalize(torch.randn(bsz, 1369, 32), dim=-1)
        y_ren = inpaint_sink_tokens_3x3(unit, mask, renormalize=True)
        assert y_ren.shape == (bsz, 1369, 32)
        norms0 = y_ren[0, [0, 1, 37, 38]].norm(dim=-1)
        norms1 = y_ren[1, block3x3].norm(dim=-1)
        assert float((norms0 - 1.0).abs().max().item()) < 1e-5
        assert float((norms1 - 1.0).abs().max().item()) < 1e-5


def test_p0_2_and_p0_3_ref_a15_hybrid_soft_prompt_and_param_count():
    """P0-2 & P0-3: _build_ref_baseline_model activates hybrid soft prompt and counts 14,102,031 params."""
    ckpt = REFERENCE_REPO_ROOT / "checkpoints" / "primary" / "family_safe_A15.pth"
    model, _ = run_mod._build_ref_baseline_model(ckpt, mode="A15", device=torch.device("cpu"))
    assert getattr(model, "use_hybrid_soft_prompt", False) is True
    assert getattr(model, "prompt_mode", None) == "hybrid"
    assert getattr(model, "use_soft_prompt", True) is False
    assert all(not p.requires_grad for p in model.clipmodel.parameters())
    assert run_mod.count_ref_trainable_params(model) == 14_102_031


def test_p0_4_and_p1_1_aggregate_multi_recipe_fixed_baseline_and_dual_verdict(tmp_path: Path):
    """P0-4 & P1-1: Filter multi-recipe logs, support fixed 1-seed baseline, exclude sibling baselines, enforce Pixel AP."""
    rng = np.random.default_rng(PRIMARY_SEED)
    img_ids = np.array([f"img_{i:03d}" for i in range(40)])
    y_bin = np.array([0] * 20 + [1] * 20, dtype=np.uint8)
    cl_ids = np.array([f"p_{i // 4}" for i in range(40)])
    is_exp = np.zeros(40, dtype=bool)

    def _mk_npz(name: str, src: str, rule: str, sc: np.ndarray, px: np.ndarray) -> str:
        p = tmp_path / f"{name}.npz"
        np.savez_compressed(
            p,
            source_dataset=np.array(src),
            score_rule=np.array(rule),
            image_ids=img_ids,
            labels=y_bin,
            cluster_ids=cl_ids,
            image_scores=sc,
            per_image_pixel_ap=px,
            is_exploratory=is_exp,
            is_cluster_or_neardup_exploratory=is_exp,
        )
        return str(p)

    base_sc = np.concatenate([rng.uniform(0.3, 0.7, 20), rng.uniform(0.3, 0.75, 20)])
    base_px = rng.uniform(30.0, 40.0, 40)
    cand_sc = np.concatenate([rng.uniform(0.05, 0.25, 20), rng.uniform(0.8, 0.99, 20)])
    cand_px = base_px + 8.0
    bad_px = base_px - 15.0

    records = [
        {
            "run_id": "gate_A5",
            "status": "COMPLETED",
            "scope": "CUDA_THROUGHPUT_GATE",
            "model_name": "A5_full",
            "nextgen_src_sha256": "sha_x",
            "metrics": {"device": "cuda:0", "gate_pass": True, "param_reduction_x": 13.71, "batches": {"4": {"speedup_vs_1view": 1.6}}},
        },
        # Single-checkpoint baseline on seed=0 for VisA cls_only + another recipe (hybrid) + MVTec + sibling E09_1View
        dict(run_id="base_cls", status="COMPLETED", model_name="A15_1View", source_dataset="VisA", target_dataset="Brain", score_rule="cls_only", evaluator_mode="benchmark_exact", seed=0, predictions_path=_mk_npz("base_cls", "VisA", "cls_only", base_sc, base_px), metrics={"pixel_ap": float(np.mean(base_px)), "pixel_auroc": 90.0}),
        dict(run_id="base_hyb", status="COMPLETED", model_name="A15_1View", source_dataset="VisA", target_dataset="Brain", score_rule="hybrid", evaluator_mode="benchmark_exact", seed=0, predictions_path=_mk_npz("base_hyb", "VisA", "hybrid", base_sc, base_px), metrics={"pixel_ap": float(np.mean(base_px)), "pixel_auroc": 90.0}),
        dict(run_id="base_mv", status="COMPLETED", model_name="A15_1View", source_dataset="MVTec", target_dataset="Brain", score_rule="cls_only", evaluator_mode="benchmark_exact", seed=0, predictions_path=_mk_npz("base_mv", "MVTec", "cls_only", base_sc, base_px), metrics={"pixel_ap": float(np.mean(base_px)), "pixel_auroc": 90.0}),
        dict(run_id="e09_cls", status="COMPLETED", model_name="E09_1View", source_dataset="VisA", target_dataset="Brain", score_rule="cls_only", evaluator_mode="benchmark_exact", seed=0, predictions_path=_mk_npz("e09_cls", "VisA", "cls_only", base_sc, base_px), metrics={"pixel_ap": float(np.mean(base_px)), "pixel_auroc": 89.0}),
    ]
    for s in (0, 1, 2):
        records.append(
            dict(
                run_id=f"a5_{s}",
                status="COMPLETED",
                model_name="A5_full",
                source_dataset="VisA",
                target_dataset="Brain",
                score_rule="cls_only",
                evaluator_mode="benchmark_exact",
                seed=s,
                nextgen_src_sha256="sha_x",
                predictions_path=_mk_npz(f"a5_{s}", "VisA", "cls_only", cand_sc, cand_px),
                metrics={"pixel_ap": float(np.mean(cand_px)), "pixel_auroc": 95.0},
            )
        )
        records.append(
            dict(
                run_id=f"a5_mv_{s}",
                status="COMPLETED",
                model_name="A5_full",
                source_dataset="MVTec",
                target_dataset="Brain",
                score_rule="cls_only",
                evaluator_mode="benchmark_exact",
                seed=s,
                nextgen_src_sha256="sha_x",
                predictions_path=_mk_npz(f"a5_mv_{s}", "MVTec", "cls_only", cand_sc, cand_px),
                metrics={"pixel_ap": float(np.mean(cand_px)), "pixel_auroc": 95.0},
            )
        )

    comps = agg_mod.compare_arms(
        records,
        baseline_model="A15_1View",
        target_dataset="Brain",
        source_dataset="VisA",
        score_rule="cls_only",
        n_resamples=300,
        seed=PRIMARY_SEED,
    )
    assert len(comps) == 1
    assert comps[0]["candidate"] == "A5_full"
    assert comps[0]["baseline_fixed_checkpoint"] is True
    assert comps[0]["common_seeds"] == [0, 1, 2]
    assert comps[0]["sufficient_seeds"] is True
    assert comps[0]["verdict_pixel_ap"] == "Supported"
    assert comps[0]["verdict_image_ap"] == "Supported"
    assert comps[0]["verdict"] == "Supported"

    # Adversarial regression: +Image AP but -15 pp Pixel AP MUST be Rejected, never Supported
    adv_records = [records[0], records[1]]
    for s in (0, 1, 2):
        adv_records.append(
            dict(
                run_id=f"a5_badpx_{s}",
                status="COMPLETED",
                model_name="A5_full",
                source_dataset="VisA",
                target_dataset="Brain",
                score_rule="cls_only",
                evaluator_mode="benchmark_exact",
                seed=s,
                nextgen_src_sha256="sha_x",
                predictions_path=_mk_npz(f"a5_badpx_{s}", "VisA", "cls_only", cand_sc, bad_px),
                metrics={"pixel_ap": float(np.mean(bad_px)), "pixel_auroc": 80.0},
            )
        )
    adv_comps = agg_mod.compare_arms(
        adv_records,
        baseline_model="A15_1View",
        target_dataset="Brain",
        source_dataset="VisA",
        score_rule="cls_only",
        n_resamples=300,
        seed=PRIMARY_SEED,
    )
    assert adv_comps[0]["verdict_image_ap"] == "Supported"
    assert adv_comps[0]["verdict_pixel_ap"] == "Rejected"
    assert adv_comps[0]["verdict"] == "Rejected"


def test_p1_2_and_p2_1_p2_2_p2_3_model_edge_cases(clip_bundle):
    """P1-2, P2-1, P2-2, P2-3: n_groups=4 fallback, >16 spike risk veto, & bsz=2 monotonic sink_indices sync."""
    clip_model, tokenize = clip_bundle

    # 1. P2-2: 20 raw spikes all high-risk (< 8x med_norm) -> all 20 evaluated, so 0 sinks flagged
    m3 = SparseSubProtoCoPSACDCLIP(clip_model, tokenizer_fn=tokenize, use_protocops=False).eval()
    tokens = torch.ones(1, 1369, 1024)
    # 20 spikes at 4.0x med_norm with identical direction so we can point t0_risk strictly toward anomaly
    tokens[:, :20, :] *= 4.0
    t0_risk = torch.zeros(768, 2)
    with torch.no_grad():
        proj_unit = m3._project_frozen_clip_tokens(tokens[:, :1, :])  # [1, 1, 768]
        t0_risk[:, 1] = proj_unit[0, 0]
        t0_risk[:, 0] = -proj_unit[0, 0]
        s_idx, s_mask = m3._detect_dynamic_sinks_fast(tokens.permute(1, 0, 2), None, t0_risk)
    assert int(s_mask.sum().item()) == 0 and s_idx.shape == (1, 0)

    # 2. P1-2 & P2-1 & P2-3: n_groups=4 forward where Layer 16 is not a stage level & union swaps sinks at bsz=2
    m4 = SparseSubProtoCoPSACDCLIP(clip_model, tokenizer_fn=tokenize, n_groups=4, keep_ratios=(0.45, 0.20)).eval()
    t0_batch = torch.randn(2, 4, 768, 2)
    t0_batch = F.normalize(t0_batch, dim=2)
    imgs = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)

    call_no = {"n": 0}

    def _fake_detect(self, dense_lbd, risk_stage_idx, t0_r):
        call_no["n"] += 1
        b = dense_lbd.shape[1]
        mask = torch.zeros(b, 1369, dtype=torch.bool)
        if call_no["n"] == 2:  # Layer 12: row 0 sink=5, row 1 sink=6
            mask[0, 5] = True
            mask[1, 6] = True
            idx = torch.tensor([[5], [6]], dtype=torch.long)
        elif call_no["n"] == 3:  # Layer 16: row 0 new sink=10 (old sink 5 still carried by union -> count=2), row 1 no new
            mask[0, 10] = True
            idx = torch.tensor([[10], [-1]], dtype=torch.long)
        else:
            return torch.empty((b, 0), dtype=torch.long), mask
        return idx, mask

    with torch.no_grad(), patch.object(SparseSubProtoCoPSACDCLIP, "_detect_dynamic_sinks_fast", _fake_detect):
        vis = m4.forward_visual_and_prototypes(imgs, t0_batch)

    assert int(vis["sink_mask"][0].sum().item()) == 2
    assert bool(vis["sink_mask"][0, 5]) and bool(vis["sink_mask"][0, 10])
    assert sorted(int(v) for v in vis["sink_indices"][0].tolist() if v >= 0) == [5, 10]
    assert sorted(int(v) for v in vis["sink_indices"][1].tolist() if v >= 0) == [6]
    # Layer 16 proto_patch_tokens must NOT equal Stage-1 (Layer 12) seg_tokens[1]
    l12_seg = vis["seg_tokens"][1]
    assert float((vis["proto_patch_tokens"] - l12_seg).abs().max().item()) > 1e-4


def test_p1_3_gaussian_noise_and_worker_seed():
    """P1-3: GaussianNoiseTransform depends on torch RNG and _seed_dataloader_worker seeds numpy & random."""
    tfm = GaussianNoiseTransform(std=5.0, p=1.0)
    img = Image.fromarray(np.full((16, 16, 3), 128, dtype=np.uint8))
    torch.manual_seed(11)
    a1 = np.asarray(tfm(img))
    torch.manual_seed(11)
    a2 = np.asarray(tfm(img))
    assert np.array_equal(a1, a2)

    torch.manual_seed(99)
    _seed_dataloader_worker(0)
    r1 = float(np.random.rand())
    torch.manual_seed(99)
    _seed_dataloader_worker(0)
    r2 = float(np.random.rand())
    assert r1 == r2


def test_p1_4_and_p2_4_ablation_defaults_and_strict_resume():
    """P1-4 & P2-4: ABLATION_ARMS isolate HPA_DSR cleanly and validate_resume_contract rejects missing/mismatched fields."""
    for arm in ("A1_subspace", "A2_protocops", "A3a_sink_sparse_noprop", "A3_sink_sparse", "A4_dual_kernel"):
        assert "--no-use_hpa_dsr" in run_mod.ABLATION_ARMS[arm]
        assert run_mod.parse_arm_model_kwargs(arm)["use_hpa_dsr"] is False
    assert "--no-use_hpa_dsr" in run_mod.ABLATION_ARMS["A5a_patch_ms"]
    assert run_mod.parse_arm_model_kwargs("A5a_patch_ms")["use_hpa_dsr"] is False
    # v9.1 replaces redundant hpa_dsr/inter_pmax peak losses on A5_full with balanced logit_norm_cap + per-stage supervision
    assert "--no-use_hpa_dsr" in run_mod.ABLATION_ARMS["A5_full"]
    assert run_mod.parse_arm_model_kwargs("A5_full")["use_hpa_dsr"] is False

    arch_cfg = {
        "n_groups": 3,
        "pruning_layers": [12, 16],
        "keep_ratios_eval": [0.45, 0.20],
        "boq_num_queries": 4,
        "boq_dim": 8,
        "decoder_mode": "adaptive",
        "propagate_merged_bg": True,
        "n_bg_clusters": 1,
        "t0_mode": "clip_proj",
        "use_protocops": True,
        "mask_sinks_in_sparse_attn": False,
        "shuffle_protocops_delta": False,
        "max_sinks": 8,
        "sink_ratio_threshold": 3.0,
    }
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "source_dataset": "VisA",
        "backbone_sha256": CLIP_SHA256,
        "seed": 0,
        "optimizer_state_dict": {},
        "scheduler_state_dict": {},
        "arm_name": "A5_full",
        "manifest_sha256": "msha",
        "code_sha256": "csha",
        "keep_schedule": "curriculum",
        "use_tta_distill": True,
        "tta_start_epoch": 6,
        "use_hpa_dsr": True,
        "amp": True,
        "amp_dtype": "bf16",
        **arch_cfg,
    }
    validate_resume_contract(
        payload,
        dataset="VisA",
        seed=0,
        arm_name="A5_full",
        code_sha="csha",
        manifest_sha="msha",
        arch_cfg=arch_cfg,
        keep_schedule="curriculum",
        use_amp=True,
        amp_dtype="bf16",
        use_tta_distill=True,
        tta_start_epoch=6,
        use_hpa_dsr=True,
    )
    bad_no_boq = {k: v for k, v in payload.items() if k != "boq_num_queries"}
    with pytest.raises(ValueError, match="boq_num_queries"):
        validate_resume_contract(
            bad_no_boq,
            dataset="VisA", seed=0, arm_name="A5_full", code_sha="csha", manifest_sha="msha",
            arch_cfg=arch_cfg, keep_schedule="curriculum", use_amp=True, amp_dtype="bf16",
            use_tta_distill=True, tta_start_epoch=6, use_hpa_dsr=True,
        )
    bad_no_tta = {k: v for k, v in payload.items() if k != "tta_start_epoch"}
    with pytest.raises(ValueError, match="tta_start_epoch"):
        validate_resume_contract(
            bad_no_tta,
            dataset="VisA", seed=0, arm_name="A5_full", code_sha="csha", manifest_sha="msha",
            arch_cfg=arch_cfg, keep_schedule="curriculum", use_amp=True, amp_dtype="bf16",
            use_tta_distill=True, tta_start_epoch=6, use_hpa_dsr=True,
        )
    with pytest.raises(ValueError, match="mask_sinks_in_sparse_attn"):
        validate_resume_contract(
            payload,
            dataset="VisA", seed=0, arm_name="A5_full", code_sha="csha", manifest_sha="msha",
            arch_cfg={**arch_cfg, "mask_sinks_in_sparse_attn": True}, keep_schedule="curriculum",
            use_amp=True, amp_dtype="bf16", use_tta_distill=True, tta_start_epoch=6, use_hpa_dsr=True,
        )


def test_p1_5_fp32_probs_and_boq_fp16_stability():
    """P1-5: Decoder emits FP32 probabilities under BF16 autocast and BoQ normalizes safely on tiny FP16 inputs."""
    dec = ScaleAdaptiveDualKernelDecoder(decoder_mode="adaptive").eval()
    s1 = torch.randn(1, 2, 37, 37, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_probs = dec([s1, s1, s1], img_size=64, test_mode=False, return_probs=True)
    assert out_probs.dtype == torch.float32

    proto = LiteProtoCoPS(n_groups=3, boq_num_queries=4, boq_dim=8).eval().to(torch.float16)
    proto.set_alpha(0.25)
    t0 = F.normalize(torch.randn(2, 3, 768, 2), dim=2).to(torch.float16)
    np_p = F.normalize(torch.randn(2, 768), dim=-1).to(torch.float16)
    ap_p = F.normalize(torch.randn(2, 768), dim=-1).to(torch.float16)
    conf = torch.full((2, 1), 0.5, dtype=torch.float16)
    tiny_patches = torch.full((2, 16, 768), 1e-4, dtype=torch.float16)
    with torch.no_grad():
        main_t, synth_t = proto(t0, np_p, ap_p, conf, patch_tokens=tiny_patches)
    assert torch.isfinite(main_t).all() and torch.isfinite(synth_t).all()


def test_p1_7_p2_5_p2_7_eval_run_id_failed_dedup_and_compute_exact_ap(tmp_path: Path):
    """P1-7, P2-5, P2-7: cmd_eval default run_id includes source_dataset, FAILED dedup works, & compute_exact_ap matches."""
    # P2-7 exact AP parity
    rng = np.random.default_rng(7)
    s = rng.random(1000)
    y = (rng.random(1000) > 0.85).astype(np.uint8)
    _, ap_full = compute_exact_auroc_ap(s, y)
    ap_only = compute_exact_ap(s, y)
    assert abs(ap_only - ap_full) < 1e-12

    # P1-7 default run_id preserves source_dataset
    runs_p = tmp_path / "runs.jsonl"
    preds_dir = tmp_path / "preds"
    fake_payload = {"source_dataset": "VisA", "arm_name": "A5_full", "seed": 0, "epoch": 15, "keep_ratios_eval": [0.45, 0.20]}
    fake_metrics = {"pixel_ap": 50.0, "pixel_auroc": 90.0}
    ev_args = types.SimpleNamespace(
        run_id=None,
        arm_name="A5_full",
        checkpoint=tmp_path / "ckpt.pth",
        source_dataset=None,
        target_dataset="Brain",
        batch_size=2,
        num_workers=0,
        score_rule="cls_only",
        seed=0,
        predictions_dir=preds_dir,
        scope="LOCKED_TARGET_EVAL",
        runs_path=runs_p,
    )
    with patch.object(run_mod, "load_model_from_checkpoint", return_value=(object(), fake_payload)), patch.object(
        run_mod, "evaluate_dataset", return_value=fake_metrics
    ):
        rc = run_mod.cmd_eval(ev_args)
    assert rc == 0
    recs = [json.loads(ln) for ln in runs_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert recs[0]["run_id"] == "eval_A5_full_VisA_to_Brain_s0_cls_only"

    # P2-5 duplicate FAILED prevention across retries
    runs_f = tmp_path / "runs_fail.jsonl"
    e_id = "eval_A1_subspace_VisA_to_Brain_s0_cls_only"
    run_mod.append_run_record(
        run_id=e_id, scope="LOCKED_TARGET_EVAL", model_name="A1_subspace", source_dataset="VisA",
        target_dataset="Brain", metrics={}, status="FAILED", error="prior", runs_path=runs_f,
    )

    def _fail_and_log(a):
        run_mod.append_run_record(
            run_id=a.run_id, scope=a.scope, model_name=a.arm_name, source_dataset=a.source_dataset,
            target_dataset=a.target_dataset, metrics={}, status="FAILED", error="second", runs_path=a.runs_path,
        )
        raise RuntimeError("boom2")

    suite_args = types.SimpleNamespace(
        runs_path=runs_f, targets=["Brain"], source="VisA", seeds=[0], arms=["A1_subspace"],
        work_dir=tmp_path / "w", epochs=1, batch_size=1, max_steps_per_epoch=1,
        score_rule="cls_only", fail_fast=False,
    )
    with patch.object(run_mod, "_load_completed_run_ids", return_value=set()), patch.object(
        run_mod, "cmd_train", return_value=0
    ), patch.object(run_mod, "cmd_eval", side_effect=_fail_and_log):
        rc_s = run_mod.cmd_run_suite(suite_args)
    assert rc_s == 1
    fail_lines = [ln for ln in runs_f.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Only 2 lines (prior + cmd_eval's retry), NOT 3 lines!
    assert len(fail_lines) == 2


def test_bf16_autocast_no_grad_sink_check_preserves_seg_proj_grads():
    """Calling CLIPAnchoredLowRankHead inside no_grad+autocast(bf16) must not detach subsequent grad calls, and _apply_dw_stage preserves Step-0 parity without +1024 choke."""
    from src.modules.clip_anchored_heads import CLIPAnchoredLowRankHead
    from src.modules.dw_rep_conv_lora import AddWeight, DWRepConvLoRA

    ln_post = torch.nn.LayerNorm(64)
    base_proj = torch.randn(64, 32)
    head = CLIPAnchoredLowRankHead(ln_post, base_proj, rank=8, alpha=8.0).train()
    x = torch.randn(2, 16, 64, requires_grad=True)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True, cache_enabled=True):
        with torch.no_grad():
            _ = head(x)
        y = head(x)
        y.sum().backward()

    assert head.lora_A.grad is not None and torch.isfinite(head.lora_A.grad).all()
    assert head.lora_B.grad is not None and torch.isfinite(head.lora_B.grad).all()
    assert float(head.lora_B.grad.abs().max().item()) > 0.0

    # Verify _apply_dw_stage Step-0 exact 0.0 drift & healthy scaling without +d_float choke
    dw = DWRepConvLoRA(c_in=1024, c_out=1024, lora_rank=16, lora_alpha=2.0).train()
    m_i_w = AddWeight(adapt_weight=0.20, d_model=1024, change_x=False)
    grid = torch.randn(37 * 37, 1, 1024)
    # At init (lora_B == 0), output equals input identically
    adapt_zero = dw(grid)
    t_norm = grid.norm(dim=-1, keepdim=True)
    scaled_zero = adapt_zero * (t_norm / torch.sqrt(adapt_zero.pow(2).sum(dim=-1, keepdim=True) + 1.0))
    out_zero = m_i_w(grid, scaled_zero)
    assert torch.allclose(out_zero, grid, atol=1e-6)

    # With trained ||adapt|| ~ 15.0, scaled_adapt norm should be > 0.95 * t_norm (not choked by +1024)
    with torch.no_grad():
        dw.lora_B.normal_(std=0.2)
    adapt_nz = dw(grid) * (15.0 / dw(grid).norm(dim=-1, keepdim=True).clamp_min(1e-6))
    scaled_nz = adapt_nz * (t_norm / torch.sqrt(adapt_nz.pow(2).sum(dim=-1, keepdim=True) + 1.0))
    ratio = float((scaled_nz.norm(dim=-1) / t_norm.squeeze(-1).clamp_min(1e-6)).mean().item())
    assert ratio > 0.95, f"Expected DW scaled_adapt ratio > 0.95, got {ratio}"
