"""Verify dataset manifests, disk integrity, mask semantics, and cross-split near-duplicates (r >= 0.95)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(NEXTGEN_ROOT))

from src.config import DATA_ROOT, HUB_DIR, MEDICAL_6_LOCKED_TEST, PRIMARY_SEED, seed_everything
from src.data import DATA_PATH, load_manifest


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image_to_norm_vec(path: Path, size: int = 32) -> np.ndarray:
    img = Image.open(path).convert("L").resize((size, size), Image.Resampling.BILINEAR)
    vec = np.asarray(img, dtype=np.float64).reshape(-1)
    vec -= vec.mean()
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return np.zeros_like(vec)
    return vec / norm


def load_dataset_vectors(dataset_name: str, max_samples: int | None = None) -> tuple[list[dict], np.ndarray, list[str]]:
    rows = load_manifest(dataset_name)
    base = DATA_PATH[dataset_name]
    rows = [r for r in rows if (base / r["image_path"]).exists()]
    if max_samples is not None and len(rows) > max_samples:
        rng = np.random.default_rng(PRIMARY_SEED)
        idx = sorted(rng.choice(len(rows), size=max_samples, replace=False).tolist())
        rows = [rows[i] for i in idx]
    vecs = np.stack([image_to_norm_vec(base / r["image_path"]) for r in rows], axis=0)
    hashes = [sha256_file(base / r["image_path"]) for r in rows]
    return rows, vecs, hashes


def max_cross_correlation(
    q_vecs: np.ndarray,
    q_hashes: list[str],
    r_vecs: np.ndarray,
    r_hashes: list[str],
    threshold: float = 0.95,
) -> dict:
    r_hash_set = set(r_hashes)
    exact_matches = sum(1 for h in q_hashes if h in r_hash_set)
    corr = q_vecs @ r_vecs.T
    max_corr = corr.max(axis=1)
    near_dups = int((max_corr >= threshold).sum())
    return {
        "exact_sha256_matches": int(exact_matches),
        "near_duplicates_r_ge_095": near_dups,
        "max_pixel_corr": float(max_corr.max()),
        "mean_top1_pixel_corr": float(max_corr.mean()),
        "query_count": int(len(q_hashes)),
        "ref_count": int(len(r_hashes)),
    }


def main() -> int:
    seed_everything(PRIMARY_SEED)
    datasets = [
        "VisA",
        "MVTec",
        "MVTec_all_supervised",
        *MEDICAL_6_LOCKED_TEST,
    ]
    manifest_stats: dict[str, dict] = {}
    vec_cache: dict[str, tuple[list[dict], np.ndarray, list[str]]] = {}

    for ds in datasets:
        rows = load_manifest(ds)
        base = DATA_PATH[ds]
        missing_images = 0
        missing_masks = 0
        pos_count = 0
        neg_count = 0
        zero_std_placeholder_images = 0
        mask_area_fracs: list[float] = []
        non_255_positive_masks = 0
        classes = sorted({r["class_name"] for r in rows})

        for r in rows:
            img_p = base / r["image_path"]
            if not img_p.exists():
                missing_images += 1
            elif ds != "MVTec_all_supervised":
                arr_img = np.asarray(Image.open(img_p).convert("L"), dtype=np.float32)
                if float(arr_img.std()) < 1e-6:
                    zero_std_placeholder_images += 1
            if int(r["label"]) == 1:
                pos_count += 1
                mask_p = base / r["mask_path"]
                if not mask_p.exists():
                    missing_masks += 1
                else:
                    arr = np.asarray(Image.open(mask_p).convert("L"))
                    nz = arr > 0
                    mask_area_fracs.append(float(nz.mean()))
                    uniq = np.unique(arr)
                    if np.any((uniq > 0) & (uniq < 255)):
                        non_255_positive_masks += 1
            else:
                neg_count += 1

        manifest_sha = sha256_file(HUB_DIR / f"{ds}.jsonl")
        manifest_stats[ds] = {
            "count": len(rows),
            "present_images": len(rows) - missing_images,
            "normal": neg_count,
            "anomalous": pos_count,
            "num_classes": len(classes),
            "classes": classes,
            "missing_images": missing_images,
            "missing_masks": missing_masks,
            "zero_std_placeholder_images": zero_std_placeholder_images if ds != "MVTec_all_supervised" else None,
            "mean_pos_mask_area": float(np.mean(mask_area_fracs)) if mask_area_fracs else 0.0,
            "min_pos_mask_area": float(np.min(mask_area_fracs)) if mask_area_fracs else 0.0,
            "non_255_positive_masks": non_255_positive_masks,
            "manifest_sha256": manifest_sha,
        }
        if ds != "MVTec_all_supervised":
            assert missing_images == 0, f"{ds} has {missing_images} missing images"
            assert missing_masks == 0, f"{ds} has {missing_masks} missing masks"

        vec_cache[ds] = load_dataset_vectors(ds)

    cross_checks = {}
    pairs = [
        ("VisA", "MVTec"),
        ("VisA", "Brain"),
        ("VisA", "Liver"),
        ("VisA", "Retina"),
        ("VisA", "Colon_clinicDB"),
        ("VisA", "Colon_colonDB"),
        ("VisA", "Colon_Kvasir"),
        ("MVTec", "Brain"),
        ("MVTec", "Liver"),
        ("MVTec", "Retina"),
        ("MVTec", "Colon_clinicDB"),
        ("MVTec", "Colon_colonDB"),
        ("MVTec", "Colon_Kvasir"),
        ("MVTec_all_supervised", "MVTec"),
    ]
    for src, tgt in pairs:
        _, qv, qh = vec_cache[tgt]
        _, rv, rh = vec_cache[src]
        cross_checks[f"{src}__vs__{tgt}"] = max_cross_correlation(qv, qh, rv, rh, threshold=0.95)

    # Extra industrial dataset directory check
    extra_dirs = {
        name: (DATA_PATH[name].exists(), len(load_manifest(name)) if (HUB_DIR / f"{name}.jsonl").exists() else 0)
        for name in ("BTAD", "MPDD", "RSDD")
    }

    report = {
        "data_root": str(DATA_ROOT),
        "hub_dir": str(HUB_DIR),
        "manifests": manifest_stats,
        "cross_split_dedup_checks": cross_checks,
        "extra_industrial_status": {
            k: {"dir_exists": v[0], "manifest_rows": v[1]} for k, v in extra_dirs.items()
        },
    }

    out_path = NEXTGEN_ROOT / "outputs" / "audit" / "data_integrity_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps({
        "counts": {k: v["count"] for k, v in manifest_stats.items()},
        "visa_non255_masks": manifest_stats["VisA"]["non_255_positive_masks"],
        "liver_mean_mask_area": round(manifest_stats["Liver"]["mean_pos_mask_area"], 4),
        "mvtec_all_vs_mvtec_exact": cross_checks["MVTec_all_supervised__vs__MVTec"]["exact_sha256_matches"],
        "visa_vs_mvtec_exact": cross_checks["VisA__vs__MVTec"]["exact_sha256_matches"],
        "visa_vs_mvtec_r095": cross_checks["VisA__vs__MVTec"]["near_duplicates_r_ge_095"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
