"""Regression tests for 0-GPU hybrid derivation, baseline leakage lock, and Modal Phase 3 deployment."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))
BENCHMARK_SCRIPTS_DIR = NEXTGEN_ROOT / "skills" / "zsad-benchmark" / "scripts"
if str(BENCHMARK_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_SCRIPTS_DIR))

import run_benchmark as run_mod
from deploy import modal_app
from src.config import PRIMARY_SEED
from src.metrics import compute_ece


def test_derive_hybrid_matches_exact_hybrid_math(tmp_path: Path):
    """0-GPU derive_hybrid_from_cls_only_record matches exact AUROC/AP/ECE on 0.5*det + 0.5*pmax."""
    rng = np.random.default_rng(PRIMARY_SEED)
    n = 40
    classes = np.array(["c0"] * 20 + ["c1"] * 20)
    labels = np.array([0] * 10 + [1] * 10 + [0] * 8 + [1] * 12, dtype=np.uint8)
    det = rng.uniform(0.1, 0.9, size=n).astype(np.float64)
    pmax = rng.uniform(0.1, 0.9, size=n).astype(np.float64)
    hyb = 0.5 * det + 0.5 * pmax
    is_exp = np.array(([True, False] * 20), dtype=bool)
    is_cl = np.array(([True, True] + [False] * 38), dtype=bool)

    cls_npz = tmp_path / "cls.npz"
    hyb_npz = tmp_path / "hyb.npz"
    np.savez_compressed(
        cls_npz,
        target_dataset=np.array("MVTec"),
        source_dataset=np.array("VisA"),
        score_rule=np.array("cls_only"),
        image_ids=np.array([f"img_{i:03d}" for i in range(n)]),
        class_names=classes,
        cluster_ids=np.array([f"cl_{i // 4}" for i in range(n)]),
        labels=labels,
        det_scores=det,
        pmax_scores=pmax,
        image_scores=det,
        per_image_pixel_ap=rng.uniform(20.0, 80.0, size=n),
        is_exploratory=is_exp,
        is_cluster_or_neardup_exploratory=is_cl,
    )

    cls_metrics = {
        "target_dataset": "MVTec",
        "source_dataset": "VisA",
        "score_rule": "cls_only",
        "pixel_auroc": 91.23,
        "pixel_ap": 64.56,
        "pro": 85.11,
        "image_auroc": 0.0,
        "image_ap": 0.0,
        "image_ece": 0.0,
        "macro_image_auroc": 0.0,
        "macro_image_ap": 0.0,
        "macro_image_ece": 0.0,
        "pooled_image_auroc": 0.0,
        "pooled_image_ap": 0.0,
        "pooled_image_ece": 0.0,
        "image_exclusion_sensitivity": {"pixel_auroc": 90.0, "pixel_ap": 63.0, "image_auroc": 0.0, "image_ap": 0.0, "image_ece": 0.0},
        "cluster_disjoint_holdout": {"pixel_auroc": 90.5, "pixel_ap": 63.5, "image_auroc": 0.0, "image_ap": 0.0, "image_ece": 0.0},
        "confirmatory_holdout": {"pixel_auroc": 90.5, "pixel_ap": 63.5, "image_auroc": 0.0, "image_ap": 0.0, "image_ece": 0.0},
        "per_class": {
            "c0": {"pixel_auroc": 91.0, "pixel_ap": 64.0, "image_auroc": 0.0, "image_ap": 0.0, "image_ece": 0.0},
            "c1": {"pixel_auroc": 91.46, "pixel_ap": 65.12, "image_auroc": 0.0, "image_ap": 0.0, "image_ece": 0.0},
        },
        "predictions_path": str(cls_npz),
    }

    out, out_npz = run_mod.derive_hybrid_from_cls_only_record(cls_metrics, cls_npz, hyb_npz)
    assert out_npz == hyb_npz and hyb_npz.exists()
    assert out["score_rule"] == "hybrid"
    assert out["predictions_path"] == str(hyb_npz)
    # Pixel metrics remain untouched
    assert out["pixel_auroc"] == 91.23 and out["pixel_ap"] == 64.56 and out["pro"] == 85.11

    with np.load(hyb_npz, allow_pickle=False) as d:
        assert str(d["score_rule"].item()) == "hybrid"
        assert np.allclose(d["image_scores"], hyb, atol=1e-12)

    exp_c0_auc = roc_auc_score(labels[:20], hyb[:20]) * 100.0
    exp_c0_ap = average_precision_score(labels[:20], hyb[:20]) * 100.0
    exp_c1_auc = roc_auc_score(labels[20:], hyb[20:]) * 100.0
    exp_c1_ap = average_precision_score(labels[20:], hyb[20:]) * 100.0
    assert abs(out["per_class"]["c0"]["image_auroc"] - exp_c0_auc) < 1e-12
    assert abs(out["per_class"]["c1"]["image_ap"] - exp_c1_ap) < 1e-12
    assert abs(out["image_auroc"] - 0.5 * (exp_c0_auc + exp_c1_auc)) < 1e-12
    assert abs(out["image_ap"] - 0.5 * (exp_c0_ap + exp_c1_ap)) < 1e-12
    assert abs(out["pooled_image_auroc"] - roc_auc_score(labels, hyb) * 100.0) < 1e-12
    assert abs(out["pooled_image_ece"] - compute_ece(hyb, labels)) < 1e-12

    keep_img = ~is_exp
    assert abs(out["image_exclusion_sensitivity"]["image_ap"] - average_precision_score(labels[keep_img], hyb[keep_img]) * 100.0) < 1e-12
    keep_cl = ~is_cl
    assert abs(out["cluster_disjoint_holdout"]["image_auroc"] - roc_auc_score(labels[keep_cl], hyb[keep_cl]) * 100.0) < 1e-12
    assert out["confirmatory_holdout"] == out["cluster_disjoint_holdout"]


def test_cmd_eval_also_emit_hybrid_logs_two_records_single_eval_call(tmp_path: Path):
    """cmd_eval(..., also_emit_hybrid=True) invokes GPU evaluate_dataset ONCE and logs both cls_only + hybrid."""
    runs_p = tmp_path / "runs.jsonl"
    preds_dir = tmp_path / "preds"
    fake_payload = {"source_dataset": "VisA", "arm_name": "A5_full", "seed": 0, "epoch": 15, "keep_ratios_eval": [0.45, 0.20]}

    eval_calls = {"n": 0}

    def _fake_eval(model, tgt, *, save_predictions_path, **kw):
        eval_calls["n"] += 1
        save_predictions_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_predictions_path,
            source_dataset=np.array("VisA"),
            target_dataset=np.array(tgt),
            score_rule=np.array("cls_only"),
            image_ids=np.array(["a", "b", "c"]),
            class_names=np.array(["c0", "c0", "c0"]),
            cluster_ids=np.array(["k0", "k1", "k2"]),
            labels=np.array([0, 0, 1], dtype=np.uint8),
            det_scores=np.array([0.1, 0.2, 0.9]),
            pmax_scores=np.array([0.2, 0.3, 0.8]),
            image_scores=np.array([0.1, 0.2, 0.9]),
            per_image_pixel_ap=np.array([np.nan, np.nan, 70.0]),
            is_exploratory=np.array([False, False, False]),
            is_cluster_or_neardup_exploratory=np.array([False, False, False]),
        )
        return {
            "target_dataset": tgt,
            "source_dataset": "VisA",
            "score_rule": "cls_only",
            "pixel_auroc": 92.0,
            "pixel_ap": 70.0,
            "pro": 85.0,
            "image_auroc": 100.0,
            "image_ap": 100.0,
            "image_ece": 0.1,
            "per_class": {"c0": {"image_auroc": 100.0, "image_ap": 100.0, "image_ece": 0.1}},
        }

    args = types.SimpleNamespace(
        run_id=None,
        arm_name="A5_full",
        checkpoint=tmp_path / "adapter_e15.pth",
        source_dataset=None,
        target_dataset="MVTec",
        batch_size=8,
        num_workers=0,
        score_rule="cls_only",
        also_emit_hybrid=True,
        seed=0,
        predictions_dir=preds_dir,
        scope="CROSS_INDUSTRIAL_DEV",
        runs_path=runs_p,
    )
    with patch.object(run_mod, "load_model_from_checkpoint", return_value=(object(), fake_payload)), patch.object(
        run_mod, "evaluate_dataset", side_effect=_fake_eval
    ):
        rc = run_mod.cmd_eval(args)

    assert rc == 0
    assert eval_calls["n"] == 1
    recs = [json.loads(ln) for ln in runs_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(recs) == 2
    assert recs[0]["run_id"] == "eval_A5_full_VisA_to_MVTec_s0_cls_only"
    assert recs[0]["score_rule"] == "cls_only"
    assert recs[1]["run_id"] == "eval_A5_full_VisA_to_MVTec_s0_hybrid"
    assert recs[1]["score_rule"] == "hybrid"
    assert recs[1]["notes"] == "derived_exact_from_cls_only_0gpu"
    assert Path(recs[1]["predictions_path"]).exists()


def test_baseline_eval_blocks_default_visa_ckpt_on_mvtec_source(tmp_path: Path):
    """cmd_baseline_eval must forbid default VisA-trained A15/E09 checkpoint when source_dataset != 'VisA'."""
    args = types.SimpleNamespace(
        run_id=None,
        baseline="A15",
        checkpoint=None,
        source_dataset="MVTec",
        tta_4view=False,
        target_dataset="VisA",
        batch_size=8,
        num_workers=0,
        score_rule="cls_only",
        also_emit_hybrid=False,
        seed=0,
        predictions_dir=tmp_path / "preds",
        scope="CROSS_INDUSTRIAL_DEV",
        runs_path=tmp_path / "runs.jsonl",
    )
    with pytest.raises(ValueError, match="trained on 'VisA'"):
        run_mod.cmd_baseline_eval(args)


def test_modal_app_imports_and_entrypoints_exist():
    """Verify deploy.modal_app imports cleanly with modal SDK and exposes all Phase 3 entrypoints."""
    expected_entrypoints = (
        "ingest",
        "preflight",
        "cuda_gate",
        "smoke_test",
        "baseline_eval",
        "train_arm",
        "eval_arm",
        "stage1_dev_ablation",
        "aggregate",
        "package_results",
    )
    for name in expected_entrypoints:
        assert hasattr(modal_app, name), f"Missing modal_app entrypoint: {name}"
    assert modal_app.MVTEC_OFFICIAL_URL == "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz"
