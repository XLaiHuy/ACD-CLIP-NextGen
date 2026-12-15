import json
from pathlib import Path
from runpy import run_path

import pytest
import torch
from test_v10_balanced import _build_v10_model, _make_v10_payload, clip_bundle, run_mod
from src.evaluate import load_model_from_checkpoint


def test_stage_supervision_weights():
    from src.train import ssdf_segmentation_loss
    losses = torch.tensor([2., 4., 8.], requires_grad=True)
    total = ssdf_segmentation_loss(losses[0], losses[1:])
    assert total.item() == 4
    total.backward()
    torch.testing.assert_close(losses.grad, torch.tensor([.5, .25, .25]))


def test_overflow_diagnostic_and_recovery(capsys):
    from src.train import train_one_step

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(1, 2)

        def forward_predict(self, images, **kwargs):
            logits = self.head(images)
            return dict(seg_out=logits[:, :, None, None].expand(-1, -1, 4, 4).softmax(1),
                        det_logits=logits, l_kg=logits.new_zeros(()), l_k=logits.new_zeros(()))

    model = TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", init_scale=8192.)
    batch = dict(image=torch.ones(1, 1), label=torch.tensor([1]), mask=torch.ones(1, 1, 4, 4),
                 class_name=["candle"])
    before = model.head.weight.detach().clone()
    hook = model.head.weight.register_hook(lambda grad: grad.fill_(float("inf")))
    kwargs = dict(scaler=scaler, epoch=8, use_tta_distill=False)
    stats = train_one_step(model, batch, "VisA", optimizer, step=278, **kwargs)
    assert stats["skipped_nonfinite"] and scaler.get_scale() == 4096
    assert torch.equal(before, model.head.weight)
    msg = capsys.readouterr().out
    for token in ("head.weight", "unscale", "278", "8192", "4096", "inf"):
        assert token in msg
    hook.remove()
    stats = train_one_step(model, batch, "VisA", optimizer, step=279, **kwargs)
    assert not stats["skipped_nonfinite"] and not torch.equal(before, model.head.weight)


def test_audit_detects_nonfinite_skips(tmp_path):
    audit = run_path(str(Path(__file__).resolve().parents[1] / "skills/zsad-results-auditor/scripts/audit_runs.py"))
    rows = tmp_path / "runs.jsonl"
    rows.write_text("", encoding="utf8")
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/train_history.json").write_text(json.dumps([{"non_finite_skips": 1}]))
    assert not audit["audit_arm"]("core", rows)["checks"]["zero_nonfinite_skips"]


def test_ssdf_checkpoint_and_direct_logits(clip_bundle, tmp_path, monkeypatch):
    cfg = dict(run_mod.parse_arm_model_kwargs("A5_full"), ssdf=True)
    model = _build_v10_model(*clip_bundle, cfg)
    assert model.count_trainable_parameters() == 3_008_930
    payload = _make_v10_payload(model, cfg)
    assert payload["arch_version"] == "v14-N2-SSDF-CLIP"
    path = tmp_path / "ssdf.pth"
    torch.save(payload, path)
    monkeypatch.setattr("src.evaluate.load_frozen_clip", lambda **kwargs: clip_bundle)
    loaded, _ = load_model_from_checkpoint(path, target_dataset="MVTec", device="cpu")
    tokens = torch.zeros(1, 4, 768)
    tokens[..., 0] = 1
    text = torch.zeros(1, 2, 768, 2)
    text[0, 0, 0, 0] = 1
    text[0, 1, 0, 1] = 1
    for i, gate in enumerate(loaded.ssdf_gates):
        with torch.no_grad():
            gate[-1].weight.zero_()
            gate[-1].bias.copy_(torch.tensor([3., 1., 1., 3.]).log())
        logits = loaded.compute_stage_seg_logits(i, tokens, None, group_text=text)
        torch.testing.assert_close(logits, torch.full_like(logits, 7.5))
        logits.sum().backward()
        assert gate[-1].bias.grad.abs().sum() > 0
    del payload["state_dict"]["ssdf_gates.0.0.weight"]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="key mismatch"):
        load_model_from_checkpoint(path, target_dataset="MVTec", device="cpu")
