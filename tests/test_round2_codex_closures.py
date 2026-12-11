"""Round-2 Codex Closure Verification Tests (R1-R10 & R6)."""

from __future__ import annotations

import json
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

import sys

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))
BENCHMARK_SCRIPTS_DIR = NEXTGEN_ROOT / "skills" / "zsad-benchmark" / "scripts"
if str(BENCHMARK_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_SCRIPTS_DIR))

import aggregate_runs as agg_mod
import run_benchmark as run_mod
from src.clip_backbone import load_frozen_clip
from src.config import CLIP_SHA256, IMG_SIZE, PHASE1A_EXPLORATORY_IMAGE_IDS, PRIMARY_SEED, seed_everything
from src.data import DATA_PATH, compute_exploratory_exclusion_sets, load_manifest
from src.metrics import (
    StreamingPROAccumulator,
    _integrate_pro_curve,
    compute_pro_score,
    extract_cluster_id,
    paired_seed_scalar_bootstrap,
)
from src.modules.sink_safe_pruning import build_proportional_attn_mask, forward_resblock_fp32_attn
from src.train import CHECKPOINT_SCHEMA_VERSION, resolve_epoch_keep_ratios, train_one_step, validate_resume_contract


@pytest.fixture(scope="module")
def clip_bundle():
    seed_everything(PRIMARY_SEED)
    return load_frozen_clip(img_size=IMG_SIZE, device="cpu")


def test_r1_fp32_attn_under_bf16_and_fp16_autocast(clip_bundle):
    """R1: Disable autocast strictly around attention matmuls so BF16/FP16 autocast runs matmul in FP32 with L1 < 1e-5."""
    clip_model, _ = clip_bundle
    block = clip_model.visual.transformer.resblocks[8]
    x = torch.randn(5, 2, 1024)
    d = torch.cat((x[:4], x[4:].repeat(10, 1, 1)), dim=0)
    mask_2d = build_proportional_attn_mask(5, 10, device=x.device, dtype=x.dtype)
    mask_3d = mask_2d.unsqueeze(0).expand(2 * block.attn.num_heads, -1, -1)

    orig_matmul = torch.matmul
    for mode in (False, True):
        block.train(mode)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            dtypes: list[str] = []

            def _trace(*args, **kwargs):
                z = orig_matmul(*args, **kwargs)
                dtypes.append(str(z.dtype))
                return z

            with torch.autocast("cpu", dtype=dtype, enabled=(dtype != torch.float32)), patch.object(
                torch, "matmul", side_effect=_trace
            ):
                x_s = x.clone().requires_grad_(mode)
                d_s = torch.cat((x_s[:4], x_s[4:].repeat(10, 1, 1)), dim=0)
                with torch.set_grad_enabled(mode):
                    o_d, a_d = forward_resblock_fp32_attn(block, d_s, attn_mask=None, need_weights=True)
                    o_2d, a_2d = forward_resblock_fp32_attn(block, x_s, attn_mask=mask_2d, need_weights=True)
                    o_3d, _ = forward_resblock_fp32_attn(block, x_s, attn_mask=mask_3d, need_weights=True)
                    if mode:
                        o_2d.sum().backward()
                        assert x_s.grad is not None and torch.isfinite(x_s.grad).all()
                # Also exercise default SDPA route (attn_mask=None, need_weights=False)
                with torch.no_grad():
                    o_sdpa, aw_sdpa = forward_resblock_fp32_attn(block, d, attn_mask=None, need_weights=False)
                    assert aw_sdpa is None and torch.isfinite(o_sdpa).all()

            assert dtypes[:4] == ["torch.float32"] * 4, f"Unexpected matmul dtypes under {dtype}: {dtypes[:4]}"
            agg = torch.cat((a_d[:, :4, :4], a_d[:, :4, 4:].sum(dim=-1, keepdim=True)), dim=-1)
            attn_l1 = float((agg - a_2d[:, :4]).abs().sum(dim=-1).max().item())
            diff_2d_3d = float((o_2d - o_3d).abs().max().item())
            assert attn_l1 < 1e-5, f"mode={mode}, dtype={dtype}: attention L1={attn_l1}"
            assert diff_2d_3d < 1e-6, f"2D vs 3D mask diff {diff_2d_3d}"
    block.eval()


def test_r2_r6_aggregate_strict_contract_and_mc_pvalue(tmp_path: Path):
    """R2 & R6: Enforce recipe alignment, seed support, unique IDs per seed, CUDA gate, cohort filter, & (k+1)/(B+1)."""
    # 1. R6: (k+1)/(B+1) MC p-value must never equal 0.0
    boot_mc = paired_seed_scalar_bootstrap(np.zeros((3, 4)), np.ones((3, 4)), n_resamples=2000, seed=0)
    expected_p = 2.0 * (0.0 + 1.0) / (2000.0 + 1.0)
    assert abs(float(boot_mc["p_value"]) - expected_p) < 1e-12
    assert float(boot_mc["p_value"]) > 0.0
    assert float(boot_mc["raw_tail_fraction"]) == 0.0

    # 2. Missing efficiency_pass defaults to Inconclusive even with positive CI & p<0.05
    assert agg_mod.decide_frozen_plan_verdict(1.0, 2.0, 0.01) == "Inconclusive"
    assert agg_mod.decide_frozen_plan_verdict(1.0, 2.0, 0.01, efficiency_pass=False) == "Inconclusive"

    # 3. Mismatched source_dataset / score_rule rejected
    p_a = tmp_path / "a.npz"
    p_b = tmp_path / "b.npz"
    np.savez(p_a, image_ids=["exp", "hold1"], labels=[0, 1], cluster_ids=["c0", "c1"], image_scores=[1.0, 0.0], per_image_pixel_ap=[10.0, 20.0], is_exploratory=[True, False], is_cluster_or_neardup_exploratory=[True, False])
    np.savez(p_b, image_ids=["exp", "hold1"], labels=[0, 1], cluster_ids=["c0", "c1"], image_scores=[0.0, 1.0], per_image_pixel_ap=[10.0, 25.0], is_exploratory=[True, False], is_cluster_or_neardup_exploratory=[True, False])
    bad_recs = [
        dict(run_id="r1", status="COMPLETED", model_name="A15_1View", source_dataset="VisA", target_dataset="Brain", score_rule="cls_only", evaluator_mode="benchmark_exact", seed=0, predictions_path=str(p_a)),
        dict(run_id="r2", status="COMPLETED", model_name="A5_full", source_dataset="MVTec", target_dataset="Brain", score_rule="hybrid", evaluator_mode="benchmark_exact", seed=0, predictions_path=str(p_b)),
    ]
    with pytest.raises(ValueError):
        agg_mod.compare_arms(bad_recs, baseline_model="A15_1View", target_dataset="Brain", n_resamples=20)

    # 4. Duplicate image IDs [i, j, j] rejected
    p_dup = tmp_path / "dup.npz"
    np.savez(p_dup, image_ids=["i", "j", "j"], labels=[0, 1, 1], cluster_ids=["c0", "c1", "c1"], image_scores=[0.1, 0.2, 0.3], per_image_pixel_ap=[1.0, 2.0, 3.0], is_exploratory=[False, False, False], is_cluster_or_neardup_exploratory=[False, False, False])
    dup_base = [dict(run_id="ra", status="COMPLETED", model_name="A15_1View", source_dataset="VisA", target_dataset="Brain", score_rule="cls_only", evaluator_mode="benchmark_exact", seed=7, predictions_path=str(p_a))]
    dup_cand = [dict(run_id="rb", status="COMPLETED", model_name="A5_full", source_dataset="VisA", target_dataset="Brain", score_rule="cls_only", evaluator_mode="benchmark_exact", seed=7, predictions_path=str(p_dup))]
    with pytest.raises(ValueError, match="Duplicate image_ids"):
        agg_mod._load_aligned_predictions(dup_base, dup_cand)

    # 5. Valid recipe with only 1 seed & no CUDA gate -> INSUFFICIENT_SEEDS & Inconclusive; cohort filter excludes exploratory row
    p_c0 = tmp_path / "c0.npz"
    p_c1 = tmp_path / "c1.npz"
    np.savez(p_c0, source_dataset=np.array("VisA"), score_rule=np.array("cls_only"), image_ids=["exp", "h1", "h2"], labels=[0, 0, 1], cluster_ids=["c0", "c1", "c2"], image_scores=[0.9, 0.8, 0.2], per_image_pixel_ap=[50.0, 10.0, 20.0], is_exploratory=[True, False, False], is_cluster_or_neardup_exploratory=[True, False, False])
    np.savez(p_c1, source_dataset=np.array("VisA"), score_rule=np.array("cls_only"), image_ids=["exp", "h1", "h2"], labels=[0, 0, 1], cluster_ids=["c0", "c1", "c2"], image_scores=[0.1, 0.1, 0.9], per_image_pixel_ap=[0.0, 30.0, 40.0], is_exploratory=[True, False, False], is_cluster_or_neardup_exploratory=[True, False, False])
    recs_1seed = [
        dict(run_id="b0", status="COMPLETED", model_name="A15_1View", source_dataset="VisA", target_dataset="Brain", score_rule="cls_only", evaluator_mode="benchmark_exact", seed=0, predictions_path=str(p_c0)),
        dict(run_id="a0", status="COMPLETED", model_name="A5_full", source_dataset="VisA", target_dataset="Brain", score_rule="cls_only", evaluator_mode="benchmark_exact", seed=0, predictions_path=str(p_c1)),
    ]
    comps = agg_mod.compare_arms(recs_1seed, baseline_model="A15_1View", target_dataset="Brain", n_resamples=50, cohort="cluster_excluded")
    assert len(comps) == 1
    assert comps[0]["status"] == "INSUFFICIENT_SEEDS"
    assert comps[0]["efficiency_pass"] is False
    assert comps[0]["verdict"] == "Inconclusive"
    assert comps[0]["image_ap_boot"]["n_images"] == 2  # 'exp' row strictly excluded


def test_r3_cluster_and_neardup_disjoint_holdout():
    """R3: Conservative holdout excludes all shared proxy clusters AND any row with 32x32 grayscale r >= 0.95."""
    def _vec(path: Path) -> np.ndarray:
        with Image.open(path) as im:
            x = np.asarray(im.convert("L").resize((32, 32)), dtype=np.float32).ravel()
        x -= x.mean()
        return x / max(float(np.linalg.norm(x)), 1e-8)

    for ds_name in ("Liver", "Retina", "Brain", "Colon_colonDB"):
        rows = load_manifest(ds_name)
        expl_exact, clust_or_nd = compute_exploratory_exclusion_sets(ds_name, rows=rows, corr_threshold=0.95)
        assert expl_exact == set(PHASE1A_EXPLORATORY_IMAGE_IDS[ds_name])
        assert expl_exact.issubset(clust_or_nd)

        retained = [r for r in rows if r["image_path"] not in clust_or_nd]
        assert len(retained) > 0, f"{ds_name} holdout emptied!"

        expl_clusters = {extract_cluster_id(ds_name, p) for p in expl_exact}
        retained_clusters = {extract_cluster_id(ds_name, r["image_path"]) for r in retained}
        assert len(expl_clusters & retained_clusters) == 0, f"{ds_name} leaked shared clusters!"

        # Independently verify ZERO remaining rows exceed r >= 0.95 correlation threshold
        expl_mat = np.stack([_vec(DATA_PATH[ds_name] / p) for p in sorted(expl_exact)], axis=0)
        ret_mat = np.stack([_vec(DATA_PATH[ds_name] / r["image_path"]) for r in retained], axis=0)
        max_corr = float((expl_mat @ ret_mat.T).max())
        assert max_corr < 0.95, f"{ds_name} retained near-duplicate with r={max_corr}"


def test_r4_streaming_pro_matches_transition_oracle_seed2026(tmp_path: Path):
    """R4: StreamingPROAccumulator & compute_pro_score match Codex seed=2026 transition oracle (< 1e-6)."""
    rng = np.random.default_rng(2026)
    x = rng.random((20, 518, 518), dtype=np.float32)
    y = np.zeros_like(x, dtype=np.uint8)
    y[:, 0, 0] = 1
    pos = x[:, 0, 0]
    bg = x[y == 0]
    n = len(bg)
    p = np.sort(pos)
    g = np.sort(bg)
    # Full all-threshold oracle (all distinct float32 score values in the FPR<=0.305 tail)
    th_all = np.unique(np.r_[pos[pos >= 0.69], bg[bg >= 0.69]])[::-1]
    oracle_all = _integrate_pro_curve(
        (n - np.searchsorted(g, th_all)) / n,
        (len(p) - np.searchsorted(p, th_all)) / len(p),
        0.30,
    )
    k_l = np.searchsorted(g, p, side="left")
    k_r = np.searchsorted(g, p, side="right")
    th_lr = np.unique(np.r_[p, g[np.maximum(k_l - 1, 0)], g[np.minimum(k_l, n - 1)], g[np.minimum(k_r, n - 1)], g[0], g[-1]])[::-1]
    oracle_lr = _integrate_pro_curve(
        (n - np.searchsorted(g, th_lr)) / n,
        (len(p) - np.searchsorted(p, th_lr)) / len(p),
        0.30,
    )

    acc = StreamingPROAccumulator(tmp_path / "pro_2026")
    try:
        acc.update(x, y)
        stream_pro = acc.compute()
    finally:
        acc.cleanup()
    mem_pro = compute_pro_score(x, y)

    assert abs(stream_pro - oracle_all) < 1e-9, f"Stream PRO diff vs exact_all {abs(stream_pro - oracle_all)}"
    assert abs(stream_pro - oracle_lr) < 1e-9, f"Stream PRO diff vs oracle_lr {abs(stream_pro - oracle_lr)}"
    assert abs(mem_pro - oracle_all) < 1e-9, f"In-mem PRO diff vs exact_all {abs(mem_pro - oracle_all)}"

    # Codex's 710x710 num_thresholds=2 spike fixture: 29.99% bg=0.9 > pos=0.7 > 0.02% bg=0.6 > bg=0.1
    # Exact analytical AUPRO on [0, 0.30] is (0.30 - count(0.9)/len(bg2)) / 0.30 ~= 0.00033525
    x2 = np.zeros((1, 710, 710), np.float32)
    y2 = np.zeros_like(x2, dtype=np.uint8)
    y2[0, 0, 0] = 1
    bg2 = x2.ravel()[1:]
    n_above = int(0.2999 * len(bg2))
    bg2[:n_above] = 0.9
    bg2[n_above : int(0.3001 * len(bg2))] = 0.6
    bg2[int(0.3001 * len(bg2)) :] = 0.1
    x2[0, 0, 0] = 0.7
    expected_spike = (0.30 - float(n_above) / float(len(bg2))) / 0.30
    acc2 = StreamingPROAccumulator(tmp_path / "pro_710", num_thresholds=2)
    try:
        acc2.update(x2, y2)
        assert abs(acc2.compute() - expected_spike) < 1e-9
    finally:
        acc2.cleanup()
    assert abs(compute_pro_score(x2, y2, num_thresholds=2) - expected_spike) < 1e-9


def test_r5_run_suite_returns_nonzero_on_eval_failure_or_rc17(tmp_path: Path):
    """R5: cmd_run_suite MUST return non-zero and log FAILED on RuntimeError (fail_fast=False) AND nonzero returncode (fail_fast=True)."""
    runs1 = tmp_path / "runs1.jsonl"
    args1 = types.SimpleNamespace(
        runs_path=runs1,
        targets=["Brain"],
        source="VisA",
        seeds=[0],
        arms=["A1_subspace"],
        work_dir=tmp_path / "w1",
        epochs=1,
        batch_size=1,
        max_steps_per_epoch=1,
        score_rule="cls_only",
        fail_fast=False,
    )
    with patch.object(run_mod, "_load_completed_run_ids", return_value=set()), patch.object(
        run_mod, "cmd_train", return_value=0
    ), patch.object(run_mod, "cmd_eval", side_effect=RuntimeError("boom")):
        rc1 = run_mod.cmd_run_suite(args1)
    assert rc1 != 0
    recs1 = [json.loads(ln) for ln in runs1.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(recs1) == 1 and recs1[0]["status"] == "FAILED"

    runs2 = tmp_path / "runs2.jsonl"
    args2 = types.SimpleNamespace(**{**vars(args1), "runs_path": runs2, "work_dir": tmp_path / "w2", "fail_fast": True})
    with patch.object(run_mod, "_load_completed_run_ids", return_value=set()), patch.object(
        run_mod, "cmd_train", return_value=0
    ), patch.object(run_mod, "cmd_eval", return_value=17):
        rc2 = run_mod.cmd_run_suite(args2)
    assert rc2 != 0


def test_r8_r9_r10_ablation_density_nonfinite_guard_and_strict_resume():
    """R8, R9, R10: Single-factor ablation keep schedule, FP32/BF16 Inf grad skip, and strict resume validation."""
    # R8: A1/A2 fixed_eval keep schedule stays (1.0, 1.0) across all epochs 1..15
    assert "--keep_schedule" in run_mod.ABLATION_ARMS["A1_subspace"]
    assert "fixed_eval" in run_mod.ABLATION_ARMS["A1_subspace"]
    assert "fixed_eval" in run_mod.ABLATION_ARMS["A2_protocops"]
    assert "A3a_sink_sparse_noprop" in run_mod.ABLATION_ARMS
    for ep in (1, 4, 8, 15):
        assert resolve_epoch_keep_ratios(ep, keep_schedule="fixed_eval", keep_ratios_eval=(1.0, 1.0)) == (1.0, 1.0)
    assert resolve_epoch_keep_ratios(8, keep_schedule="curriculum", keep_ratios_eval=(0.65, 0.35)) == (0.65, 0.35)
    assert resolve_epoch_keep_ratios(8, keep_schedule="curriculum", keep_ratios_eval=(0.55, 0.35)) == (0.55, 0.35)

    # R9: Inject Inf gradient -> skipped_nonfinite=True & weight preserved in both FP32 and BF16 autocast
    class _ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(0.5))
            self.lite_protocops = types.SimpleNamespace(alpha_current=0.0)

        def forward_predict(self, images, **kw):
            p = torch.stack((1.0 - self.w.sigmoid(), self.w.sigmoid())).view(1, 2, 1, 1)
            return {"seg_out": p, "det_logits": p.view(1, 2), "l_kg": self.w * 0.0, "l_k": self.w * 0.0}

    for use_amp in (False, True):
        m = _ToyModel()
        m.w.register_hook(lambda grad: torch.full_like(grad, float("inf")))
        batch = {"image": torch.ones(1, 3, 1, 1), "mask": torch.ones(1, 1, 1, 1), "label": torch.tensor([1]), "class_name": ["probe"]}
        out = train_one_step(m, batch, "VisA", torch.optim.AdamW(m.parameters()), use_tta_distill=False, use_amp=use_amp)
        assert out["skipped_nonfinite"] is True
        assert abs(float(m.w.item()) - 0.5) < 1e-7

    # R10: Strict resume contract rejects mismatched code, manifest, arm, keep_schedule, keep_ratios_eval, use_tta_distill, tta_start_epoch, use_hpa_dsr, & amp_dtype
    base_arch = {
        "n_groups": 3,
        "pruning_layers": [12, 16],
        "keep_ratios_eval": [0.45, 0.20],
        "boq_num_queries": 4,
        "decoder_mode": "adaptive",
        "propagate_merged_bg": True,
        "n_bg_clusters": 1,
        "t0_mode": "clip_proj",
        "use_protocops": True,
    }
    valid_payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "source_dataset": "VisA",
        "backbone_sha256": CLIP_SHA256,
        "seed": 0,
        "optimizer_state_dict": {},
        "scheduler_state_dict": {},
        "arm_name": "A5_full",
        "manifest_sha256": "data_sha_1",
        "code_sha256": "code_sha_1",
        "keep_schedule": "curriculum",
        "use_tta_distill": True,
        "tta_start_epoch": 6,
        "use_hpa_dsr": False,
        "amp": True,
        "amp_dtype": "bf16",
        **base_arch,
    }
    validate_resume_contract(
        valid_payload,
        dataset="VisA",
        seed=0,
        arm_name="A5_full",
        code_sha="code_sha_1",
        manifest_sha="data_sha_1",
        arch_cfg=base_arch,
        keep_schedule="curriculum",
        use_amp=True,
        amp_dtype="bf16",
        use_tta_distill=True,
        tta_start_epoch=6,
        use_hpa_dsr=False,
    )
    for bad_kw, err_match in (
        ({"code_sha": "different_code"}, "code_sha256"),
        ({"manifest_sha": "different_data"}, "manifest_sha256"),
        ({"arm_name": "A1_subspace"}, "arm_name"),
        ({"keep_schedule": "fixed_eval"}, "keep_schedule"),
        ({"amp_dtype": "fp16"}, "amp_dtype"),
        ({"use_tta_distill": False}, "use_tta_distill"),
        ({"tta_start_epoch": 4}, "tta_start_epoch"),
        ({"use_hpa_dsr": True}, "use_hpa_dsr"),
        ({"arch_cfg": {**base_arch, "boq_num_queries": 0}}, "boq_num_queries"),
        ({"arch_cfg": {**base_arch, "keep_ratios_eval": [0.65, 0.35]}}, "keep_ratios_eval"),
    ):
        kw = dict(
            dataset="VisA",
            seed=0,
            arm_name="A5_full",
            code_sha="code_sha_1",
            manifest_sha="data_sha_1",
            arch_cfg=base_arch,
            keep_schedule="curriculum",
            use_amp=True,
            amp_dtype="bf16",
            use_tta_distill=True,
            tta_start_epoch=6,
            use_hpa_dsr=False,
        )
        kw.update(bad_kw)
        with pytest.raises(ValueError, match=err_match):
            validate_resume_contract(valid_payload, **kw)
