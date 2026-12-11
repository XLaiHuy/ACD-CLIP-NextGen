"""Generate non-mutating JSONL manifests in nextgen_acd_clip/data_manifests/ for BTAD, MPDD, RSDD, and real MVTec."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))

from src.config import NEXTGEN_MANIFEST_DIR
from src.data import CLASS_NAMES, DATA_PATH, MVTEC_CLASS_NAMES

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _is_non_placeholder_image(path: Path) -> bool:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    return float(arr.std()) >= 1e-6


def build_mvtec_style_rows(dataset_name: str, base_dir: Path, *, allow_missing_dir: bool = True) -> list[dict]:
    if not base_dir.exists():
        if allow_missing_dir:
            return []
        raise FileNotFoundError(f"Dataset directory not found: {base_dir}")

    rows: list[dict] = []
    classes = CLASS_NAMES[dataset_name]
    for cls_name in classes:
        cls_dir = base_dir / cls_name
        test_dir = cls_dir / "test"
        gt_dir = cls_dir / "ground_truth"
        if not test_dir.exists():
            continue
        for defect_dir in sorted(d for d in test_dir.iterdir() if d.is_dir()):
            is_good = defect_dir.name.lower() == "good"
            for img_p in sorted(p for p in defect_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
                if not _is_non_placeholder_image(img_p):
                    raise RuntimeError(f"Placeholder zero-variance image found in {dataset_name}: {img_p}")
                rel_img = img_p.relative_to(base_dir).as_posix()
                mask_rel = ""
                if not is_good and gt_dir.exists():
                    cand_dir = gt_dir / defect_dir.name
                    cands = [
                        cand_dir / f"{img_p.stem}_mask{img_p.suffix}",
                        cand_dir / f"{img_p.stem}_mask.png",
                        cand_dir / f"{img_p.stem}.png",
                        cand_dir / img_p.name,
                    ]
                    found = next((c for c in cands if c.exists()), None)
                    if found is None and cand_dir.exists():
                        # BTAD uses 0000.png or 0000_mask.png in ground_truth/<defect>/
                        matches = sorted(cand_dir.glob(f"{img_p.stem}*"))
                        found = matches[0] if matches else None
                    if found is None:
                        raise FileNotFoundError(f"Missing ground-truth mask for {img_p} under {cand_dir}")
                    mask_rel = found.relative_to(base_dir).as_posix()
                rows.append({
                    "image_path": rel_img,
                    "mask_path": mask_rel,
                    "label": 0 if is_good else 1,
                    "class_name": cls_name,
                    "specie_name": defect_dir.name,
                })
    return rows


def build_rsdd_rows(base_dir: Path, *, allow_missing_dir: bool = True) -> list[dict]:
    if not base_dir.exists():
        if allow_missing_dir:
            return []
        raise FileNotFoundError(f"RSDD directory not found: {base_dir}")

    rows: list[dict] = []
    # Support class-subfolders or images/ + ground_truth/ layouts
    for cls_name in CLASS_NAMES["RSDD"]:
        cls_dir = base_dir / cls_name
        if not cls_dir.exists():
            continue
        test_dir = cls_dir / "test" if (cls_dir / "test").exists() else cls_dir
        gt_dir = cls_dir / "ground_truth"
        for img_p in sorted(p for p in test_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
            if "ground_truth" in img_p.parts or "mask" in img_p.stem.lower():
                continue
            if not _is_non_placeholder_image(img_p):
                raise RuntimeError(f"Placeholder zero-variance image found in RSDD: {img_p}")
            is_good = "good" in [x.lower() for x in img_p.parts] or "normal" in img_p.stem.lower()
            mask_rel = ""
            if not is_good and gt_dir.exists():
                matches = sorted(gt_dir.rglob(f"{img_p.stem}*"))
                if matches:
                    mask_rel = matches[0].relative_to(base_dir).as_posix()
            rows.append({
                "image_path": img_p.relative_to(base_dir).as_posix(),
                "mask_path": mask_rel,
                "label": 0 if is_good else 1,
                "class_name": cls_name,
                "specie_name": "good" if is_good else cls_name,
            })
    return rows


def write_manifest(dataset_name: str, rows: list[dict], out_dir: Path = NEXTGEN_MANIFEST_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dataset_name}.jsonl"
    with out_path.open("w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build non-mutating manifests in nextgen_acd_clip/data_manifests/.")
    parser.add_argument("--datasets", nargs="+", default=["BTAD", "MPDD", "RSDD"])
    parser.add_argument("--out_dir", type=Path, default=NEXTGEN_MANIFEST_DIR)
    parser.add_argument("--strict", action="store_true", help="Fail if any requested dataset folder is absent")
    args = parser.parse_args()

    summary: dict[str, dict] = {}
    for ds in args.datasets:
        base_dir = DATA_PATH[ds]
        if ds == "RSDD":
            rows = build_rsdd_rows(base_dir, allow_missing_dir=not args.strict)
        else:
            rows = build_mvtec_style_rows(ds, base_dir, allow_missing_dir=not args.strict)
        if rows:
            out_p = write_manifest(ds, rows, out_dir=args.out_dir)
            summary[ds] = {"status": "WRITTEN", "rows": len(rows), "path": str(out_p)}
        else:
            summary[ds] = {"status": "SKIPPED_MISSING_DIR", "rows": 0, "dir": str(base_dir)}

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
