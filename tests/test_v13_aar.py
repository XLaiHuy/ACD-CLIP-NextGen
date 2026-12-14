"""B1 segmentation-only anchor release."""

import json
from pathlib import Path
from runpy import run_path

import pytest
import torch
from torch import nn
from test_v10_balanced import _build_v10_model, _make_v10_payload, clip_bundle, run_mod

from src.evaluate import load_model_from_checkpoint
from src.modules.clip_anchored_heads import CLIPAnchoredLowRankHead


def test_auditor_detects_training_skips(tmp_path):
    audit = run_path(str(Path(__file__).resolve().parents[1] / "skills/zsad-results-auditor/scripts/audit_runs.py"))
    rows = tmp_path / "runs.jsonl"
    rows.write_text("", encoding="utf8")
    (tmp_path / "checkpoints").mkdir()
    history = tmp_path / "checkpoints/train_history.json"
    history.write_text(json.dumps([{"non_finite_skips": 1}]), encoding="utf8")
    assert not audit["audit_arm"]("core", rows)["checks"]["zero_nonfinite_skips"]


def test_release_scales_only_base_and_receives_gradient():
    head = CLIPAnchoredLowRankHead(nn.LayerNorm(4), torch.eye(4), adaptive_anchor_release=True)
    x = torch.tensor([[[0., 1., 2., 3.]]])
    base = head.stage_ln(x)
    assert head.release_gamma().item() == pytest.approx(0.875)
    torch.testing.assert_close(head(x), 0.875 * base)
    head(x).square().sum().backward()
    assert head.release_logit.grad.abs().item() > 0
    for logit in (-100., 100.):
        with torch.no_grad():
            head.release_logit.fill_(logit)
        assert 0.25 < head.release_gamma().item() < 1.


def test_b1_budget_and_strict_checkpoint(clip_bundle, tmp_path, monkeypatch):
    cfg = run_mod.parse_arm_model_kwargs("A5_full")
    cfg["adaptive_anchor_release"] = True
    model = _build_v10_model(*clip_bundle, cfg)
    assert model.count_trainable_parameters() == 2_613_148
    assert model.parameter_breakdown()["active_requires_grad"] == 2_613_148
    assert all(h.release_logit is None for h in model.task_heads.det_proj)
    for i, head in enumerate(model.task_heads.seg_proj):
        head(torch.randn(1, 4, 1024)).square().mean().backward()
        assert head.release_logit.grad.abs().item() > 0
        with torch.no_grad():
            head.release_logit.fill_(i - 0.5)
    payload = _make_v10_payload(model, cfg)
    assert payload["arch_version"] == "v13-N2-AAR-CLIP"
    path = tmp_path / "b1.pth"
    torch.save(payload, path)
    monkeypatch.setattr("src.evaluate.load_frozen_clip", lambda **kwargs: clip_bundle)
    loaded, _ = load_model_from_checkpoint(path, target_dataset="MVTec", device="cpu")
    assert loaded.adaptive_anchor_release
    assert [h.release_logit.item() for h in loaded.task_heads.seg_proj] == [-0.5, 0.5]
    del payload["state_dict"]["task_heads.seg_proj.0.release_logit"]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="key mismatch"):
        load_model_from_checkpoint(path, target_dataset="MVTec", device="cpu")
