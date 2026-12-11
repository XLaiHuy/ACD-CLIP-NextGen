"""Static AST and CLI guard hook enforcing scientific integrity rules."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

SPLIT_FUNCS = {"train_test_split", "random_split", "KFold", "StratifiedKFold"}
SEED_FUNCS = {"seed", "manual_seed", "manual_seed_all", "RandomState", "default_rng"}
SEED_KWARGS = {"random_state", "seed"}
MEDICAL_6_LITERALS = {
    "Brain",
    "Liver",
    "Retina",
    "Colon_clinicDB",
    "Colon_colonDB",
    "Colon_Kvasir",
}
MEDICAL_6_SYMBOLS = {"MEDICAL_6_LOCKED_TEST", "MEDICAL_3_IMAGE_TEST", "PHASE1A_EXPLORATORY_IMAGE_IDS"}

ALLOWED_SPLIT_FILES = {("src", "data.py")}
ALLOWED_SEED_FILES = {("src", "config.py")}
ALLOWED_MED6_FILES = {
    ("src", "config.py"),
    ("src", "data.py"),
    ("src", "evaluate.py"),
    ("src", "metrics.py"),
    ("scripts", "verify_data_integrity.py"),
    ("scripts", "run_phase1a_forensics.py"),
    ("scripts", "run_benchmark.py"),
}
TUNING_OR_TRAIN_PREFIXES = ("train", "tune_", "select_", "sweep_", "search_", "opt_", "hpo_", "find_best")
THRESHOLDS_EXEMPT_FILES = {"run_phase1a_forensics.py"}
SELF_EXEMPT_FILES = {"check_code.py"}
STARSTAR_SAFE_FILES = {("src", "train.py"), ("src", "model.py"), ("scripts", "run_benchmark.py")}


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _is_numeric_literal(node: ast.AST | None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_numeric_literal(node.operand)
    return False


def _resolve_value(node: ast.AST | None, const_env: dict[str, object]):
    if node is None:
        return None
    if isinstance(node, ast.Name) and node.id in const_env:
        return const_env[node.id]
    try:
        return ast.literal_eval(node)
    except Exception:
        if isinstance(node, ast.Call) and _call_name(node) == "dict" and not node.args:
            out = {}
            for kw in node.keywords:
                if kw.arg is not None:
                    out[kw.arg] = _resolve_value(kw.value, const_env)
            return out
        return None


def _rel_parts(path: Path) -> tuple[str, ...]:
    norm = path.as_posix().replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    return tuple(parts[-2:]) if len(parts) >= 2 else tuple(parts)


def check_file(path: Path) -> tuple[list[str], list[str]]:
    """Return (hard_errors_exit2, seed_warnings_exit1) for a Python file."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    parts = _rel_parts(path)
    filename = path.name
    if filename in SELF_EXEMPT_FILES or path.parent.name == "tests":
        return [], []

    hard_errors: list[str] = []
    seed_warnings: list[str] = []

    alias_map: dict[str, str] = {}
    const_env: dict[str, object] = {}
    has_train_calls = False

    # Pass 1: collect imports, aliases, constant assignments, and training markers
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                bound = al.asname or al.name.split(".")[0]
                alias_map[bound] = al.name
        elif isinstance(node, ast.ImportFrom):
            for al in node.names:
                bound = al.asname or al.name
                alias_map[bound] = al.name
                if al.name in SPLIT_FUNCS and parts not in ALLOWED_SPLIT_FILES:
                    hard_errors.append(
                        f"{path}:{node.lineno}: forbidden split import '{al.name}' outside src/data.py"
                    )
        elif isinstance(node, ast.Assign):
            val = _resolve_value(node.value, const_env)
            for target in node.targets:
                if isinstance(target, ast.Name) and val is not None:
                    const_env[target.id] = val
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.value is not None:
                val = _resolve_value(node.value, const_env)
                if val is not None:
                    const_env[node.target.id] = val
        elif isinstance(node, ast.Call):
            cname = _call_name(node)
            if cname in {"train_one_step", "ZSADSourceTrainDataset", "Adam", "AdamW", "backward"}:
                has_train_calls = True

    is_train_or_tune = (
        parts not in ALLOWED_MED6_FILES
        and (
            parts == ("src", "train.py")
            or any(filename.startswith(prefix) for prefix in TUNING_OR_TRAIN_PREFIXES)
            or any(tag in filename for tag in ("best_epoch", "tune", "sweep"))
            or has_train_calls
        )
    )
    is_metric_checked = filename not in THRESHOLDS_EXEMPT_FILES

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            raw_name = _call_name(node)
            resolved_name = alias_map.get(raw_name, raw_name)
            if resolved_name in SPLIT_FUNCS and parts not in ALLOWED_SPLIT_FILES:
                hard_errors.append(
                    f"{path}:{node.lineno}: forbidden split call '{raw_name}(...)' (resolved '{resolved_name}') outside src/data.py"
                )
            if parts not in ALLOWED_SEED_FILES:
                if resolved_name in SEED_FUNCS and node.args and _is_numeric_literal(node.args[0]):
                    seed_warnings.append(
                        f"{path}:{node.lineno}: hardcoded numeric seed in '{ast.unparse(node)}' (must use src/config.py)"
                    )
                for kw in node.keywords:
                    if kw.arg in SEED_KWARGS and _is_numeric_literal(kw.value):
                        seed_warnings.append(
                            f"{path}:{node.lineno}: hardcoded {kw.arg}={ast.unparse(kw.value)} in '{raw_name}(...)'"
                        )
            if is_metric_checked:
                for kw in node.keywords:
                    if kw.arg in {"metric_thresholds", "thresholds"}:
                        rval = _resolve_value(kw.value, const_env)
                        if isinstance(rval, (int, float)) and not isinstance(rval, bool):
                            hard_errors.append(
                                f"{path}:{node.lineno}: forbidden binned {kw.arg}={rval!r}"
                            )
                    elif kw.arg == "pixel_stride":
                        rval = _resolve_value(kw.value, const_env)
                        if isinstance(rval, (int, float)) and not isinstance(rval, bool) and rval != 1:
                            hard_errors.append(
                                f"{path}:{node.lineno}: forbidden pixel_stride={rval} (must be 1)"
                            )
                    elif kw.arg is None:
                        # Block **kwargs unpacking when it carries banned keys or is unresolved outside safe modules
                        rval = _resolve_value(kw.value, const_env)
                        if isinstance(rval, dict):
                            for bk in ("metric_thresholds", "thresholds"):
                                if bk in rval and isinstance(rval[bk], (int, float)) and not isinstance(rval[bk], bool):
                                    hard_errors.append(
                                        f"{path}:{node.lineno}: forbidden binned {bk}={rval[bk]!r} via **kwargs"
                                    )
                            if "pixel_stride" in rval and isinstance(rval["pixel_stride"], (int, float)) and rval["pixel_stride"] != 1:
                                hard_errors.append(
                                    f"{path}:{node.lineno}: forbidden pixel_stride={rval['pixel_stride']} via **kwargs"
                                )
                        elif parts not in STARSTAR_SAFE_FILES:
                            hard_errors.append(
                                f"{path}:{node.lineno}: unresolved **kwargs unpacking '{ast.unparse(kw.value)}' bypasses static audit"
                            )

        if isinstance(node, (ast.Assign, ast.AnnAssign)) and is_metric_checked:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            val_node = node.value
            rval = _resolve_value(val_node, const_env)
            for target in targets:
                if isinstance(target, ast.Name):
                    if target.id in {"METRIC_THRESHOLDS", "metric_thresholds"} and isinstance(rval, (int, float)) and not isinstance(rval, bool):
                        hard_errors.append(
                            f"{path}:{node.lineno}: {target.id} set to binned integer {rval!r}"
                        )
                    if target.id in {"PIXEL_STRIDE", "pixel_stride"} and isinstance(rval, (int, float)) and not isinstance(rval, bool) and rval != 1:
                        hard_errors.append(
                            f"{path}:{node.lineno}: {target.id}={rval} (must be 1)"
                        )

        if is_metric_checked and isinstance(node, ast.FunctionDef):
            defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
            args_names = [a.arg for a in node.args.args[-len(node.args.defaults):]] + [
                a.arg for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults) if d is not None
            ]
            for arg_name, default_node in zip(args_names, defaults):
                if arg_name in {"metric_thresholds", "thresholds"} and _is_numeric_literal(default_node):
                    hard_errors.append(
                        f"{path}:{node.lineno}: default {arg_name}={ast.unparse(default_node)} in {node.name}"
                    )
                if arg_name == "pixel_stride" and _is_numeric_literal(default_node):
                    val = ast.literal_eval(default_node)
                    if val != 1:
                        hard_errors.append(
                            f"{path}:{node.lineno}: default pixel_stride={val} in {node.name}"
                        )

        if is_train_or_tune:
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in MEDICAL_6_LITERALS:
                hard_errors.append(
                    f"{path}:{node.lineno}: Medical-6 dataset literal {node.value!r} referenced in train/tune code"
                )
            elif isinstance(node, ast.Name) and node.id in MEDICAL_6_SYMBOLS:
                hard_errors.append(
                    f"{path}:{node.lineno}: Medical-6 symbol {node.id!r} referenced in train/tune code"
                )
            elif isinstance(node, ast.ImportFrom):
                for al in node.names:
                    if al.name in MEDICAL_6_SYMBOLS:
                        hard_errors.append(
                            f"{path}:{node.lineno}: Medical-6 symbol {al.name!r} imported in train/tune code"
                        )

    return hard_errors, seed_warnings


def scan_paths(paths: list[Path]) -> int:
    all_hard: list[str] = []
    all_seed: list[str] = []
    for p in paths:
        if p.is_dir():
            py_files = sorted(
                f for f in p.rglob("*.py")
                if ".venv" not in f.parts and "__pycache__" not in f.parts and "outputs" not in f.parts and ".git" not in f.parts
            )
        elif p.suffix == ".py" and p.exists():
            py_files = [p]
        else:
            continue
        for pyf in py_files:
            hard, seed = check_file(pyf)
            all_hard.extend(hard)
            all_seed.extend(seed)

    for err in all_hard:
        print(f"ERROR (exit 2): {err}", file=sys.stderr)
    for warn in all_seed:
        print(f"WARNING (exit 1): {warn}", file=sys.stderr)

    if all_hard:
        return 2
    if all_seed:
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="AST scientific rule checker")
    parser.add_argument("--file", type=Path, default=None, help="Single Python file to check")
    parser.add_argument("--scan-all", action="store_true", help="Scan entire nextgen_acd_clip repository")
    args = parser.parse_args()

    if args.file is not None:
        return scan_paths([args.file])

    if args.scan_all:
        root = Path(__file__).resolve().parent.parent
        if root.name == ".claude":
            root = root.parent
        return scan_paths([root])

    raw_stdin = sys.stdin.read().strip()
    if not raw_stdin:
        return 0
    payload = json.loads(raw_stdin)
    tool_input = payload.get("tool_input", {})
    file_path = tool_input.get("file_path") or tool_input.get("path")
    if not file_path:
        return 0
    target = Path(file_path)
    if target.suffix != ".py" or not target.exists():
        return 0
    return scan_paths([target])


if __name__ == "__main__":
    raise SystemExit(main())
