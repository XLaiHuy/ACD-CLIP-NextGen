"""Phase 0 Harness, AST Hook, Line-Count (<200), and Reference Snapshot Tests."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = NEXTGEN_ROOT.parent
HOOK_PATH = NEXTGEN_ROOT / "hooks" / "check_code.py"
CLAUDE_HOOK_PATH = NEXTGEN_ROOT / ".claude" / "hooks" / "check_code.py"


def _run_hook_on_file(file_path: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(HOOK_PATH), "--file", str(file_path)],
        capture_output=True,
        text=True,
    )


def test_claude_and_agents_under_200_lines():
    for fname in ("CLAUDE.md", "AGENTS.md"):
        p = NEXTGEN_ROOT / fname
        assert p.exists(), f"Missing {p}"
        lines = p.read_text(encoding="utf-8").splitlines()
        assert len(lines) < 200, f"{fname} has {len(lines)} lines (must be < 200)"


def test_ast_hook_clean_on_all_nextgen_sources():
    res = subprocess.run(
        [sys.executable, str(HOOK_PATH), "--scan-all"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"AST hook failed:\n{res.stdout}\n{res.stderr}"


def test_dual_hooks_byte_identical():
    assert CLAUDE_HOOK_PATH.exists() and HOOK_PATH.exists()
    sha_claude = hashlib.sha256(CLAUDE_HOOK_PATH.read_bytes()).hexdigest()
    sha_hooks = hashlib.sha256(HOOK_PATH.read_bytes()).hexdigest()
    assert sha_claude == sha_hooks, "hooks/check_code.py and .claude/hooks/check_code.py drifted!"
    res = subprocess.run(
        [sys.executable, str(CLAUDE_HOOK_PATH), "--scan-all"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Claude AST hook failed:\n{res.stdout}\n{res.stderr}"


def test_ast_hook_blocks_violations(tmp_path: Path):
    # 1. Hardcoded seed -> exit code 1
    bad_seed = tmp_path / "bad_seed.py"
    bad_seed.write_text("import torch\ntorch.manual_seed(42)\n", encoding="utf-8")
    assert _run_hook_on_file(bad_seed).returncode == 1

    # 2. Split outside src/data.py -> exit code 2
    bad_split = tmp_path / "bad_split.py"
    bad_split.write_text("from sklearn.model_selection import train_test_split\ntrain_test_split([1,2,3])\n", encoding="utf-8")
    assert _run_hook_on_file(bad_split).returncode == 2

    # 3. Binned thresholds=1000 / pixel_stride=4 -> exit code 2
    bad_metric = tmp_path / "bad_metric.py"
    bad_metric.write_text("def eval_fn(metric_thresholds=1000, pixel_stride=4):\n    pass\n", encoding="utf-8")
    assert _run_hook_on_file(bad_metric).returncode == 2

    # 4. Medical-6 literal inside tuning/train script -> exit code 2
    bad_tune = tmp_path / "tune_bad.py"
    bad_tune.write_text('TARGET = "Liver"\n', encoding="utf-8")
    assert _run_hook_on_file(bad_tune).returncode == 2

    # 5a. Bypass 1: AnnAssign metric_thresholds: int = 1000 -> exit code 2
    bypass_ann = tmp_path / "bypass_ann.py"
    bypass_ann.write_text("metric_thresholds: int = 1000\n", encoding="utf-8")
    assert _run_hook_on_file(bypass_ann).returncode == 2

    # 5b. Bypass 2: Variable alias N = 1000; f(metric_thresholds=N) -> exit code 2
    bypass_var = tmp_path / "bypass_var.py"
    bypass_var.write_text("N = 1000\nf(metric_thresholds=N)\n", encoding="utf-8")
    assert _run_hook_on_file(bypass_var).returncode == 2

    # 5c. Bypass 3: **kwargs unpacking (resolved dict and unresolved **dyn_cfg) -> exit code 2
    bypass_kw1 = tmp_path / "bypass_kw1.py"
    bypass_kw1.write_text('cfg = {"thresholds": 1000}\nf(**cfg)\n', encoding="utf-8")
    assert _run_hook_on_file(bypass_kw1).returncode == 2
    bypass_kw2 = tmp_path / "bypass_kw2.py"
    bypass_kw2.write_text("f(**dyn_cfg)\n", encoding="utf-8")
    assert _run_hook_on_file(bypass_kw2).returncode == 2

    # 5d. Bypass 4: Aliased train_test_split import/call -> exit code 2
    bypass_alias_split = tmp_path / "bypass_alias_split.py"
    bypass_alias_split.write_text(
        "from sklearn.model_selection import train_test_split as tts\ntts([1, 2, 3])\n",
        encoding="utf-8",
    )
    assert _run_hook_on_file(bypass_alias_split).returncode == 2

    # 5e. Bypass 5: Unprefixed training/tuning scripts touching MEDICAL_6_LOCKED_TEST or Medical literal -> exit code 2
    bypass_unprefixed = tmp_path / "my_runner.py"
    bypass_unprefixed.write_text(
        "from src.config import MEDICAL_6_LOCKED_TEST\nopt = Adam([])\n",
        encoding="utf-8",
    )
    assert _run_hook_on_file(bypass_unprefixed).returncode == 2
    bypass_sweep = tmp_path / "sweep_run.py"
    bypass_sweep.write_text('TARGET = "Liver"\n', encoding="utf-8")
    assert _run_hook_on_file(bypass_sweep).returncode == 2

    # 5f. Bypass 6: test_*.py outside tests/ directory must NOT bypass AST checks -> exit code 2
    bypass_test_name = tmp_path / "test_bypass.py"
    bypass_test_name.write_text("def eval_fn(pixel_stride=4):\n    pass\n", encoding="utf-8")
    assert _run_hook_on_file(bypass_test_name).returncode == 2


def test_reference_acd_clip_plus_unmodified():
    ref_root = WORKSPACE_ROOT / "ACD-CLIP-Plus"
    res = subprocess.run(
        [sys.executable, "docs/research_workflow/snapshot_sources.py", "--check"],
        cwd=str(ref_root),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Snapshot check failed: {res.stdout}\n{res.stderr}"
    assert "PASS:" in res.stdout
