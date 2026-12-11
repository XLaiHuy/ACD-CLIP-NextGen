"""Module M2 (Lite-ProtoCoPS): Zero Test-Time Text Encoder Calls & Sink Immunity Tests."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent
if str(NEXTGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NEXTGEN_ROOT))

from src.clip_backbone import load_frozen_clip
from src.config import IMG_SIZE, PRIMARY_SEED, seed_everything
from src.model import SparseSubProtoCoPSACDCLIP
from src.modules.lite_protocops import extract_stage1_prototypes


def test_zero_text_encoder_calls_after_precaching():
    seed_everything(PRIMARY_SEED)
    clip_model, tokenize = load_frozen_clip(img_size=IMG_SIZE, device="cpu")
    model = SparseSubProtoCoPSACDCLIP(clip_model, tokenizer_fn=tokenize).eval()

    text_calls = {"count": 0}

    def _hook(_mod, _inp, _out):
        text_calls["count"] += 1

    handle1 = clip_model.transformer.register_forward_hook(_hook)
    handle2 = clip_model.transformer.resblocks[0].register_forward_hook(_hook)
    try:
        model.precache_dataset_prototypes("VisA", torch.device("cpu"), class_names=["candle", "cashew"])
        calls_during_cache = text_calls["count"]
        assert calls_during_cache > 0, "Expected Text Transformer calls during one-time T_0 caching"

        text_calls["count"] = 0
        with torch.no_grad():
            for _ in range(3):
                imgs = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
                model.forward_predict(
                    imgs,
                    dataset_name="VisA",
                    class_names=["candle", "cashew"],
                    test_mode=True,
                )
        assert text_calls["count"] == 0, f"Expected 0 Text Transformer calls at inference, got {text_calls['count']}"
    finally:
        handle1.remove()
        handle2.remove()


def test_lite_protocops_sink_immunity():
    seed_everything(PRIMARY_SEED)
    bsz, n_tokens, dim = 2, 1369, 768
    seg = torch.nn.functional.normalize(torch.randn(bsz, n_tokens, dim), dim=-1)
    t0 = torch.nn.functional.normalize(torch.randn(dim, 2), dim=0)
    sink_mask = torch.zeros(bsz, n_tokens, dtype=torch.bool)
    sink_mask[:, [10, 200, 500, 1100]] = True

    out_clean = extract_stage1_prototypes(seg, t0, sink_mask)

    seg_corrupt = seg.clone()
    seg_corrupt[sink_mask] = 1e4
    out_corrupt = extract_stage1_prototypes(seg_corrupt, t0, sink_mask)

    assert float((out_clean["normal_proto"] - out_corrupt["normal_proto"]).abs().max().item()) == 0.0
    assert float((out_clean["abnormal_proto"] - out_corrupt["abnormal_proto"]).abs().max().item()) == 0.0
    assert float((out_clean["anom_confidence"] - out_corrupt["anom_confidence"]).abs().max().item()) == 0.0
