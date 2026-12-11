"""Dataset registry, Zero-Data-Loss source loaders, and stratified forensic samplers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .config import (
    DATA_ROOT,
    HUB_DIR,
    IMG_SIZE,
    NEXTGEN_MANIFEST_DIR,
    PHASE1A_EXPLORATORY_IMAGE_IDS,
    PRIMARY_SEED,
    SOURCE_DATASETS,
)
from .metrics import extract_cluster_id

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

MVTEC_CLASS_NAMES = [
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "transistor",
    "toothbrush",
    "wood",
    "zipper",
]

VISA_CLASS_NAMES = [
    "candle",
    "pcb3",
    "capsules",
    "pipe_fryum",
    "pcb4",
    "macaroni2",
    "pcb2",
    "chewinggum",
    "macaroni1",
    "cashew",
    "fryum",
    "pcb1",
]

DATA_PATH: dict[str, Path] = {
    "Brain": DATA_ROOT / "MedAD" / "Brain_AD" / "test",
    "Liver": DATA_ROOT / "MedAD" / "Liver_AD" / "test",
    "Retina": DATA_ROOT / "MedAD" / "Retina_RESC_AD" / "test",
    "Colon_clinicDB": DATA_ROOT / "Colon" / "CVC-ClinicDB",
    "Colon_colonDB": DATA_ROOT / "Colon" / "CVC-ColonDB",
    "Colon_Kvasir": DATA_ROOT / "Colon" / "Kvasir",
    "BTAD": DATA_ROOT / "BTech_Dataset_transformed",
    "MPDD": DATA_ROOT / "MPDD",
    "MVTec": DATA_ROOT / "mvtec_ad",
    "MVTec_all_supervised": DATA_ROOT / "mvtec_ad",
    "VisA": DATA_ROOT / "VisA_20220922",
    "RSDD": DATA_ROOT / "RSDD",
}

CLASS_NAMES: dict[str, list[str]] = {
    "Brain": ["Brain"],
    "Liver": ["Liver"],
    "Retina": ["Retina"],
    "Colon_clinicDB": ["Colon_clinicDB"],
    "Colon_colonDB": ["Colon_colonDB"],
    "Colon_Kvasir": ["Colon_Kvasir"],
    "MVTec": MVTEC_CLASS_NAMES,
    "MVTec_all_supervised": MVTEC_CLASS_NAMES,
    "VisA": VISA_CLASS_NAMES,
    "MPDD": ["connector", "tubes", "metal_plate", "bracket_white", "bracket_brown", "bracket_black"],
    "BTAD": ["01", "02", "03"],
    "RSDD": ["Dent", "Crush", "Scratch", "Damage"],
}

DOMAINS: dict[str, str] = {
    "VisA": "Industrial",
    "BTAD": "Industrial",
    "MPDD": "Industrial",
    "MVTec": "Industrial",
    "MVTec_all_supervised": "Industrial",
    "RSDD": "Industrial",
    "Brain": "Medical",
    "Liver": "Medical",
    "Retina": "Medical",
    "Colon_clinicDB": "Medical",
    "Colon_colonDB": "Medical",
    "Colon_Kvasir": "Medical",
}

REAL_NAMES: dict[str, dict[str, str]] = {
    "Brain": {"Brain": "scan"},
    "Liver": {"Liver": "scan"},
    "Retina": {"Retina": "scan"},
    "Colon_clinicDB": {"Colon_clinicDB": "colon endoscopy image"},
    "Colon_colonDB": {"Colon_colonDB": "colon endoscopy image"},
    "Colon_Kvasir": {"Colon_Kvasir": "colon endoscopy image"},
    "MVTec": {
        "bottle": "dark bottle",
        "cable": "top view of three cables",
        "capsule": "black and orange capsule",
        "carpet": "gray carpet",
        "grid": "metal or plastic mesh",
        "hazelnut": "single brown hazelnut",
        "leather": "brown leather",
        "metal_nut": "metal nut which has four notched edges",
        "pill": "oval white pill with small red speckles and the letters 'FF' engraved",
        "screw": "screw",
        "tile": "speckled tile surface",
        "transistor": "a three-legged transistor placed vertically",
        "toothbrush": "toothbrush head",
        "wood": "wood surface",
        "zipper": "a black zipper",
    },
    "VisA": {
        "candle": "candle",
        "pcb3": "infrared sensor pcb module",
        "capsules": "capsules",
        "pipe_fryum": "pipe-shaped fryum",
        "pcb4": "battery charging pcb module",
        "macaroni2": "scattered yellow macaroni",
        "pcb2": "integrated circuits board",
        "chewinggum": "chewing gum",
        "macaroni1": "orange macaroni",
        "cashew": "cashew nut",
        "fryum": "wheel-shaped fryum snack",
        "pcb1": "dual ultrasonic distance sensor pcb module",
    },
    "MPDD": {
        "connector": "metal clamps with black adjustment knobs",
        "tubes": "scattered metal objects",
        "metal_plate": "blue rectangular metal plate with a notch on one side",
        "bracket_white": "white, elongated triangular metal bracket with a smooth, matte finish",
        "bracket_brown": "brown L-shaped metal bracket with smooth, glossy finish and multiple mounting holes along its arms",
        "bracket_black": "black ornamental metal bracket with spiral design attached to a rectangular frame",
    },
    "BTAD": {
        "01": "Bright concentric rings in neon yellow and blue tones against a dark blue background, resembling a stylized wave or energy field radiating outward.",
        "02": "vertical fabric lines in warm, dusty pink and beige tones",
        "03": "oval concentric circular rings in gradient shades of blue and white",
    },
    "RSDD": {
        "Dent": "Dent",
        "Crush": "Crush",
        "Scratch": "Scratch",
        "Damage": "Damage",
    },
}
REAL_NAMES["MVTec_all_supervised"] = REAL_NAMES["MVTec"]

PROMPTS = {
    "prompt_normal": ["{}", "a {}", "the {}"],
    "prompt_abnormal": [
        "a damaged {}",
        "a broken {}",
        "a {} with flaw",
        "a {} with defect",
        "a {} with damage",
    ],
    "prompt_templates": [
        "{}.",
        "a photo of {}.",
    ],
}


def resolve_manifest_path(dataset_name: str) -> Path:
    local_meta = NEXTGEN_MANIFEST_DIR / f"{dataset_name}.jsonl"
    if local_meta.exists():
        return local_meta
    hub_meta = HUB_DIR / f"{dataset_name}.jsonl"
    if hub_meta.exists():
        return hub_meta
    raise FileNotFoundError(f"Manifest not found in {NEXTGEN_MANIFEST_DIR} or {HUB_DIR} for {dataset_name!r}")


def load_manifest(dataset_name: str) -> list[dict]:
    meta_path = resolve_manifest_path(dataset_name)
    rows: list[dict] = []
    with meta_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def assert_no_source_target_leakage(source_dataset: str, target_dataset: str) -> None:
    """Block overlapping source/target evaluations such as MVTec_all_supervised -> MVTec."""
    if source_dataset == target_dataset:
        raise ValueError(f"Forbidden same-dataset zero-shot evaluation: {source_dataset} -> {target_dataset}")
    if {"MVTec", "MVTec_all_supervised"} <= {source_dataset, target_dataset}:
        raise ValueError(
            "Forbidden leaked evaluation: MVTec_all_supervised (5,354 imgs) contains all 1,725 MVTec test images."
        )


def get_real_name(dataset_name: str, class_name: str) -> str:
    return REAL_NAMES.get(dataset_name, {}).get(class_name, class_name)


def get_prompt_sentences(real_name: str, state_idx: int) -> list[str]:
    templates = PROMPTS["prompt_normal"] if state_idx == 0 else PROMPTS["prompt_abnormal"]
    out: list[str] = []
    for state_tmpl in templates:
        phrase = state_tmpl.format(real_name)
        for sent_tmpl in PROMPTS["prompt_templates"]:
            out.append(sent_tmpl.format(phrase))
    return out


class GaussianNoiseTransform:
    """Sparse tail Gaussian noise matching ACD-CLIP++ AddGaussianNoise (~0.135% pixels when triggered)."""

    def __init__(self, std: float = 1.0, p: float = 0.7):
        self.std = float(std)
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if torch.rand(1).item() < self.p:
            return img
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        noise_mask = (torch.randn(arr.shape[:2], dtype=torch.float32) > 3.0).numpy().astype(np.float32)[..., None]
        noise = (torch.randn(arr.shape, dtype=torch.float32) * self.std).numpy()
        out = (1.0 - noise_mask) * arr + noise * arr * noise_mask
        out = np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(out)


class RandomGrayscaleTransform:
    """Break RGB saturation dependency via luminosity-preserving achromatic conversion."""

    def __init__(self, p: float = 0.30):
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if torch.rand(1).item() >= self.p:
            return img
        return img.convert("L").convert("RGB")


class RandomSmoothBiasFieldTransform:
    """Apply smooth 2D multiplicative shading gradient simulating non-uniform illumination/coil shading."""

    def __init__(self, p: float = 0.40, scale_range: tuple[float, float] = (0.65, 1.35)):
        self.p = float(p)
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))

    def __call__(self, img: Image.Image) -> Image.Image:
        if torch.rand(1).item() >= self.p:
            return img
        arr = np.asarray(img, dtype=np.float32)
        h, w = arr.shape[:2]
        lo, hi = self.scale_range
        coarse = torch.empty((1, 1, 3, 3), dtype=torch.float32).uniform_(lo, hi)
        field = torch.nn.functional.interpolate(coarse, size=(h, w), mode="bicubic", align_corners=True)[0, 0].numpy()
        field = np.clip(field, lo, hi)
        if arr.ndim == 3:
            field = field[..., None]
        return Image.fromarray(np.clip(arr * field, 0.0, 255.0).astype(np.uint8))


class RandomWindowGammaContrastTransform:
    """Simulate narrow window/level gamma & low-contrast compression without changing masks."""

    def __init__(
        self,
        p: float = 0.40,
        gamma_range: tuple[float, float] = (0.60, 1.60),
        contrast_range: tuple[float, float] = (0.45, 1.0),
    ):
        self.p = float(p)
        self.gamma_range = (float(gamma_range[0]), float(gamma_range[1]))
        self.contrast_range = (float(contrast_range[0]), float(contrast_range[1]))

    def __call__(self, img: Image.Image) -> Image.Image:
        if torch.rand(1).item() >= self.p:
            return img
        arr = np.asarray(img, dtype=np.float32) / 255.0
        g_lo, g_hi = self.gamma_range
        c_lo, c_hi = self.contrast_range
        gamma = g_lo + torch.rand(1).item() * (g_hi - g_lo)
        contrast = c_lo + torch.rand(1).item() * (c_hi - c_lo)
        arr = np.power(np.clip(arr, 1e-6, 1.0), gamma)
        mean_val = float(arr.mean())
        arr = mean_val + contrast * (arr - mean_val)
        return Image.fromarray(np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8))


class RandomMultiplicativeSpeckleTransform:
    """Apply mild multiplicative coherent speckle noise (I * (1 + N(0, sigma^2))) preserving masks."""

    def __init__(self, p: float = 0.25, sigma_range: tuple[float, float] = (0.03, 0.08)):
        self.p = float(p)
        self.sigma_range = (float(sigma_range[0]), float(sigma_range[1]))

    def __call__(self, img: Image.Image) -> Image.Image:
        if torch.rand(1).item() >= self.p:
            return img
        arr = np.asarray(img, dtype=np.float32)
        s_lo, s_hi = self.sigma_range
        sigma = s_lo + torch.rand(1).item() * (s_hi - s_lo)
        noise = (torch.randn(arr.shape[:2], dtype=torch.float32) * sigma).numpy()
        if arr.ndim == 3:
            noise = noise[..., None]
        return Image.fromarray(np.clip(arr * (1.0 + noise), 0.0, 255.0).astype(np.uint8))


def assert_dataset_non_placeholder(dataset_name: str, rows: list[dict] | None = None) -> None:
    """Fail fast if a dataset folder contains flat zero-variance dummy placeholder PNGs."""
    base = DATA_PATH[dataset_name]
    sample_rows = rows if rows is not None else load_manifest(dataset_name)
    for row in sample_rows[:5]:
        img_p = base / row["image_path"]
        if not img_p.exists():
            raise FileNotFoundError(f"Missing image in {dataset_name}: {img_p}")
        arr = np.asarray(Image.open(img_p).convert("L"), dtype=np.float32)
        if float(arr.std()) < 1e-6:
            raise RuntimeError(
                f"Dataset {dataset_name!r} appears to contain zero-variance dummy placeholder images "
                f"(e.g., {img_p} has std=0.0). Extract real images before training or evaluating."
            )


class ZSADSourceTrainDataset(Dataset):
    """100% Zero-Data-Loss source dataset for training (VisA 2,162 or MVTec 1,725)."""

    def __init__(self, dataset_name: str, img_size: int = IMG_SIZE, phys_aug_prob: float = 0.20, include_grayscale: bool = False):
        if dataset_name not in DATA_PATH:
            raise KeyError(f"Unknown dataset: {dataset_name}")
        if dataset_name not in SOURCE_DATASETS:
            raise ValueError(f"ZSADSourceTrainDataset only allows source training datasets {SOURCE_DATASETS}, got {dataset_name!r}")
        self.dataset_name = dataset_name
        self.data_path = DATA_PATH[dataset_name]
        self.img_size = int(img_size)
        self.phys_aug_prob = float(phys_aug_prob)
        self.include_grayscale = bool(include_grayscale)
        self.meta = load_manifest(dataset_name)
        assert_dataset_non_placeholder(dataset_name, self.meta)

        self.paired_aug = transforms.Compose([
            transforms.RandomApply([transforms.RandomRotation(degrees=math.degrees(math.pi / 6))], p=0.5),
            transforms.RandomApply([transforms.RandomAffine(degrees=0, translate=(0.15, 0.15))], p=0.5),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
        ])
        phys_choices = [
            RandomSmoothBiasFieldTransform(p=1.0, scale_range=(0.85, 1.15)),
            RandomWindowGammaContrastTransform(p=1.0, gamma_range=(0.80, 1.25), contrast_range=(0.55, 1.0)),
            RandomMultiplicativeSpeckleTransform(p=1.0, sigma_range=(0.02, 0.04)),
        ]
        self.physics_aug = transforms.RandomApply(
            [transforms.RandomChoice(phys_choices)],
            p=self.phys_aug_prob,
        )
        transform_steps = [
            GaussianNoiseTransform(std=1.0, p=0.7),
            self.physics_aug,
            transforms.RandomApply([transforms.ColorJitter(brightness=0.5)], p=0.7),
            transforms.RandomApply([transforms.ColorJitter(contrast=0.5)], p=0.7),
            transforms.RandomApply([transforms.ColorJitter(saturation=0.5)], p=0.7),
        ]
        if self.include_grayscale:
            transform_steps.append(RandomGrayscaleTransform(p=0.20))
        transform_steps.extend([
            transforms.Resize((self.img_size, self.img_size), InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ])
        self.transform_x = transforms.Compose(transform_steps)
        self.normalize_x = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)
        self.transform_mask = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size), InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, idx: int) -> dict:
        row = self.meta[idx]
        img = Image.open(self.data_path / row["image_path"]).convert("RGB")
        # Normalize BEFORE paired geometric augmentation so rotation/translation borders fill with 0.0 (CLIP mean gray)
        img_t = self.normalize_x(self.transform_x(img))
        if row["label"]:
            mask_img = Image.open(self.data_path / row["mask_path"]).convert("L")
            mask_t = (self.transform_mask(mask_img) > 0).float()
        else:
            mask_t = torch.zeros((1, self.img_size, self.img_size), dtype=torch.float32)

        paired = self.paired_aug(torch.cat([img_t, mask_t], dim=0))
        return {
            "image": paired[:3],
            "mask": (paired[3:4] > 0.5).float(),
            "label": torch.tensor(int(row["label"]), dtype=torch.int64),
            "file_name": row["image_path"],
            "class_name": row["class_name"],
        }


class ZSADTestDataset(Dataset):
    """Deterministic single-class or subset evaluation dataset with semantic mask > 0."""

    def __init__(
        self,
        dataset_name: str,
        class_name: str | None = None,
        img_size: int = IMG_SIZE,
        rows: list[dict] | None = None,
    ):
        self.dataset_name = dataset_name
        self.data_path = DATA_PATH[dataset_name]
        self.img_size = int(img_size)
        if rows is not None:
            self.meta = list(rows)
        else:
            manifest = load_manifest(dataset_name)
            if class_name is None:
                self.meta = manifest
            else:
                self.meta = [r for r in manifest if r["class_name"] == class_name]
        assert_dataset_non_placeholder(dataset_name, self.meta)

        self.transform_x = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size), InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ])
        self.transform_mask = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size), InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, idx: int) -> dict:
        row = self.meta[idx]
        img = Image.open(self.data_path / row["image_path"]).convert("RGB")
        img_t = self.transform_x(img)
        if row["label"]:
            mask_img = Image.open(self.data_path / row["mask_path"]).convert("L")
            mask_t = (self.transform_mask(mask_img) > 0).float()
        else:
            mask_t = torch.zeros((1, self.img_size, self.img_size), dtype=torch.float32)
        return {
            "image": img_t,
            "mask": mask_t,
            "label": torch.tensor(int(row["label"]), dtype=torch.int64),
            "file_name": row["image_path"],
            "class_name": row["class_name"],
        }


def get_stratified_minibatch(
    dataset_name: str,
    n_normal: int = 8,
    n_abnormal: int = 8,
    seed: int = PRIMARY_SEED,
    img_size: int = IMG_SIZE,
    max_abnormal_area_frac: float | None = None,
) -> ZSADTestDataset:
    """Return a deterministic balanced subset for CPU forensic/prototype diagnostics."""
    rng = np.random.default_rng(int(seed))
    rows = load_manifest(dataset_name)
    normals = [r for r in rows if int(r["label"]) == 0]
    abnormals = [r for r in rows if int(r["label"]) == 1]

    if max_abnormal_area_frac is not None and abnormals:
        data_path = DATA_PATH[dataset_name]
        filtered = []
        for r in abnormals:
            m = np.asarray(Image.open(data_path / r["mask_path"]).convert("L"))
            frac = float((m > 0).mean())
            if 0.0 < frac <= max_abnormal_area_frac:
                filtered.append(r)
        if filtered:
            abnormals = filtered

    selected: list[dict] = []
    if normals and n_normal > 0:
        idx_n = rng.choice(len(normals), size=min(n_normal, len(normals)), replace=False)
        selected.extend(normals[int(i)] for i in sorted(idx_n))
    if abnormals and n_abnormal > 0:
        idx_a = rng.choice(len(abnormals), size=min(n_abnormal, len(abnormals)), replace=False)
        selected.extend(abnormals[int(i)] for i in sorted(idx_a))
    return ZSADTestDataset(dataset_name, img_size=img_size, rows=selected)


def iter_test_datasets_by_class(dataset_name: str, img_size: int = IMG_SIZE) -> Iterable[tuple[str, ZSADTestDataset]]:
    for cls in CLASS_NAMES[dataset_name]:
        yield cls, ZSADTestDataset(dataset_name, class_name=cls, img_size=img_size)


def _img_vec32(img_path: Path) -> np.ndarray:
    with Image.open(img_path) as im:
        x = np.asarray(im.convert("L").resize((32, 32)), dtype=np.float32).ravel()
    x = x - x.mean()
    norm = float(np.linalg.norm(x))
    return x / max(norm, 1e-8)


def compute_exploratory_exclusion_sets(
    target_dataset: str,
    rows: list[dict] | None = None,
    exploratory_paths: Iterable[str] | None = None,
    *,
    corr_threshold: float = 0.95,
) -> tuple[set[str], set[str]]:
    """Return (exact_exploratory_paths, cluster_or_neardup_paths) for conservative holdout evaluation."""
    expl_exact = set(
        PHASE1A_EXPLORATORY_IMAGE_IDS.get(target_dataset, ())
        if exploratory_paths is None
        else exploratory_paths
    )
    if not expl_exact:
        return set(), set()

    manifest_rows = load_manifest(target_dataset) if rows is None else rows
    data_dir = DATA_PATH.get(target_dataset)
    expl_clusters = {extract_cluster_id(target_dataset, p) for p in expl_exact}

    expl_vecs: list[np.ndarray] = []
    if data_dir is not None and data_dir.exists():
        for p in sorted(expl_exact):
            full_p = data_dir / p
            if full_p.exists():
                expl_vecs.append(_img_vec32(full_p))
    expl_mat = np.stack(expl_vecs, axis=0) if expl_vecs else None

    cluster_or_nd = set(expl_exact)
    for row in manifest_rows:
        rel_path = str(row["image_path"])
        if rel_path in expl_exact:
            continue
        if extract_cluster_id(target_dataset, rel_path) in expl_clusters:
            cluster_or_nd.add(rel_path)
            continue
        if expl_mat is not None and data_dir is not None:
            full_p = data_dir / rel_path
            if full_p.exists():
                vec = _img_vec32(full_p)
                if float((expl_mat @ vec).max()) >= float(corr_threshold):
                    cluster_or_nd.add(rel_path)

    return expl_exact, cluster_or_nd
