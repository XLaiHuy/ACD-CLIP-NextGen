import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from src import b1, train

ROOT = Path(__file__).resolve().parents[1]


def script(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def v12():
    bench = script("skills/zsad-benchmark/scripts/run_benchmark.py")
    cli = ["train", "--dataset", "VisA", "--n_groups", "2", *bench.ABLATION_ARMS["A5_full"]]
    # Exercise production flag parsing and construction, stopping before optimizer/data.
    class Ready(Exception):
        pass
    with patch.object(sys, "argv", cli), patch.object(train, "configure_cuda_precision"), \
            patch.object(train, "build_optimizer", side_effect=Ready) as build:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        with pytest.raises(Ready):
            train.main()
    model = build.call_args.args[0]
    assert model.count_trainable_parameters() == 2_613_146
    return model


@pytest.mark.parametrize("arch,count", [("arch3",5300122), ("arch1",3867546), ("arch2",5651482)])
def test_budget_rng_and_checkpoint(v12, arch, count, tmp_path):
    old = v12.dw_adapters
    base = v12.adapter_state_dict()
    cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
    try:
        b1.install(v12, arch)
        assert torch.equal(cpu, torch.get_rng_state())
        assert torch.equal(cuda, torch.cuda.get_rng_state())
        assert v12.count_trainable_parameters() == count <= 6640000
        state = dict(b1=b1.spec(arch, 12), epoch=12, state_dict=v12.adapter_state_dict())
        if arch != "arch2":
            assert all(torch.equal(t, base[k]) for k,t in state["state_dict"].items())
            state["private_state"] = v12.private.state_dict()
        file = tmp_path / "adapter.pth"
        torch.save(state, file)
        branch = v12.dw_adapters if arch == "arch2" else v12.private
        p = next(branch.parameters())
        expected = p.detach().clone()
        with torch.no_grad():
            p.zero_()
        loaded = torch.load(file, map_location="cpu", weights_only=True)
        b1.restore(v12, loaded)
        v12.load_adapter_state_dict(loaded["state_dict"])
        assert torch.equal(p, expected)
        if arch == "arch3":
            assert v12.b1_phase == "v12"
            assert b1.phase(arch,13) == "private"
            loaded["epoch"] = 13
            with pytest.raises(ValueError):
                b1.restore(v12, loaded)
    finally:
        v12.dw_adapters = old
        for key in ("private","b1_phase","b1_arch"):
            if hasattr(v12,key):
                delattr(v12,key)


def test_peak_and_detachment():
    a, r = torch.rand(4,32,32), torch.rand(4,32,32)
    a[0].zero_()
    r[1].zero_()
    fused = b1.peak_preserve(a,r)
    assert torch.equal(fused.amax((1,2)), a.amax((1,2)))
    x = torch.randn(2,81,768,requires_grad=True)
    t = torch.randn(2,768,2,requires_grad=True)
    branch = b1.Spatial("arch3")
    b1.residual(branch,x,t).sum().backward()
    assert x.grad is t.grad is None
    assert any(p.grad.abs().sum()>0 for p in branch.parameters())


def test_audit(tmp_path):
    audit = script("skills/zsad-results-auditor/scripts/audit_runs.py")
    runs = tmp_path/"runs.jsonl"
    runs.touch()
    with pytest.raises(FileNotFoundError):
        audit.audit_arm("b1",runs)
    (tmp_path/"checkpoints").mkdir()
    history = [{"nonfinite_skips":2},{"non_finite_skips":1}]
    (tmp_path/"checkpoints/train_history.json").write_text(json.dumps(history))
    assert audit.audit_arm("b1",runs)["skips_total"] == 3
    ref = audit.load_published_registry(ROOT/"references/published_reference_registry.csv")
    assert ref["ACD-CLIP (N=2)","MVTec","pixel"] == (91.7,44.1)


class WorkerInputs(torch.utils.data.Dataset):
    def __len__(self):
        return 16

    def __getitem__(self, index):
        import numpy as np
        import random
        return dict(values=torch.tensor([index, random.random(), np.random.rand(), torch.rand(()).item()]))


def test_persistent_worker_resume():
    from functools import partial
    def loader(gen):
        return torch.utils.data.DataLoader(
            WorkerInputs(), batch_size=4, shuffle=True, generator=gen, num_workers=2,
            persistent_workers=True, pin_memory=True, worker_init_fn=train._seed_dataloader_worker,
            collate_fn=train._b1_collate)
    gen = torch.Generator().manual_seed(79)
    uninterrupted = loader(gen)
    states = {}
    for batch in uninterrupted:
        snap = batch["_worker_rng"]
        states[snap.worker] = snap.state
    resume_gen = torch.Generator().set_state(gen.get_state())
    resumed = loader(resume_gen)
    resumed.generator = torch.Generator().set_state(resume_gen.get_state())
    resumed.worker_init_fn = partial(train._b1_worker_init, states=states)
    expected = torch.cat([b["values"] for b in uninterrupted])
    actual = torch.cat([b["values"] for b in resumed])
    assert torch.equal(actual, expected)
    assert torch.equal(gen.get_state(),resume_gen.get_state())


def test_comparison(tmp_path):
    from src.b1_report import comparison
    rows = json.loads((ROOT/"references/b0_e20.json").read_text())
    for folder in ["outputs_b05_v12_e20_s0/e20_core", *(
            f"arch3/e{e}_{arm}" for e in (12,20) for arm in ("core","posthoc_peer"))]:
        path = tmp_path/folder
        path.mkdir(parents=True)
        (path/"runs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    comparison(tmp_path,tmp_path,["arch3"],False)
    report = (tmp_path/"comparison_3archs.md").read_text()
    assert report.count("|arch3|") == 96
    assert "92.32 / 46.78" in report and "77.90 / 79.00" in report
    assert report.count("|+0.00 / +0.00|+0.00 / +0.00|") == 96
