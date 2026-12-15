from types import SimpleNamespace

import torch

from deploy.run_b0 import Bridge, backward_with_retry, update
from src.evaluate import apply_eval_overrides


def test_retry_discards_partial_gradients_and_keeps_short_batch_mean():
    x = torch.arange(6.)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    for size in (6, 5, 2):
        weight = torch.nn.Parameter(torch.tensor(2.))
        opt = torch.optim.Adam([weight])

        def loss(sl):
            if sl.stop - sl.start > 3:
                weight.grad = torch.tensor(100.)
                raise torch.cuda.OutOfMemoryError()
            return (x[sl] * weight).square().mean()

        value, micro = backward_with_retry(opt, size, 6, loss, scaler)
        assert micro == (3 if size > 3 else 6)
        expected = 4 * x[:size].square().mean()
        torch.testing.assert_close(weight.grad, expected)
        torch.testing.assert_close(torch.tensor(value), expected)


def test_nonfinite_skips_adam_and_logs_parameter(tmp_path):
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.Adam(model.parameters())
    model.weight.grad = torch.full_like(model.weight, torch.inf)
    log = tmp_path / "events.jsonl"
    assert not update(model, opt, torch.amp.GradScaler("cuda", enabled=False), 1., 1, 9, log)
    assert not opt.state and model.weight.grad is None
    assert '"weight": "inf"' in log.read_text()


def test_external_decoder_preserves_upstream_temperature_and_class_axis():
    class Tokens(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.image_adapter = {"vision_text_gate": [torch.nn.Linear(2, 4) for _ in range(2)]}
            for gate in self.image_adapter["vision_text_gate"]:
                torch.nn.init.zeros_(gate.weight)
                torch.nn.init.zeros_(gate.bias)

        def forward(self, x):
            return [x, x], [x.mean(1), x.mean(1)]

        def vision_text_fusion_gate_seg(self, tokens, text, test_mode, domain):
            # Spatially constant margin: all normalized smoothing kernels are identity.
            return torch.full((1, 518, 518), torch.sigmoid(torch.tensor(1.)).item())

    utils = SimpleNamespace(get_multiple_adapted_text_embedding=lambda *_: {"a": torch.eye(2).repeat(2, 1, 1)})
    bridge = Bridge(Tokens(), utils).eval()
    apply_eval_overrides(bridge, "MVTec", eval_decoder_mode="domain_acd")
    bridge.precache_dataset_prototypes("MVTec", "cpu", ["a"])
    x = torch.tensor([0., .1]).expand(1, 1369, 2)
    native, det, extra = bridge.forward_predict(x, dataset_name="MVTec", class_names=["a"])
    torch.testing.assert_close(extra["stationary_multiscale"], native)
    torch.testing.assert_close(det, torch.sigmoid(torch.tensor([.1])))
