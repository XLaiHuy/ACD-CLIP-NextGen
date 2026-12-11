"""Non-mutating loader for frozen OpenAI CLIP ViT-L/14@336px at adapted 518x518 resolution."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch

from .config import CLIP_CKPT_PATH, CLIP_SHA256, IMG_SIZE, REFERENCE_REPO_ROOT


def verify_clip_sha256(ckpt_path: Path = CLIP_CKPT_PATH, expected_sha256: str = CLIP_SHA256) -> str:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"CLIP checkpoint not found: {ckpt_path}")
    h = hashlib.sha256()
    with ckpt_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"CLIP SHA-256 mismatch: expected {expected_sha256}, got {digest}")
    return digest


def _ensure_reference_repo_on_path() -> None:
    ref = str(REFERENCE_REPO_ROOT)
    if ref not in sys.path:
        sys.path.insert(0, ref)


def load_frozen_clip(
    img_size: int = IMG_SIZE,
    device: str | torch.device = "cpu",
    precision: str = "fp32",
    verify_hash: bool = True,
):
    """Load CLIP ViT-L/14@336px from thesis-v1.0.2 without mutating ACD-CLIP-Plus."""
    if verify_hash:
        verify_clip_sha256(CLIP_CKPT_PATH, CLIP_SHA256)

    _ensure_reference_repo_on_path()
    import model.clip as ref_clip  # noqa: E402
    from model.tokenizer import tokenize  # noqa: E402

    ref_clip._MODEL_CKPT_PATHS["ViT-L-14-336"] = CLIP_CKPT_PATH
    clip_model = ref_clip.create_model(
        model_name="ViT-L-14-336",
        img_size=int(img_size),
        pretrained="openai",
        precision=precision,
        device=device,
        require_pretrained=True,
    )
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad = False
    return clip_model, tokenize
