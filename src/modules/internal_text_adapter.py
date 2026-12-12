"""Internal CLIP Text Transformer LoRA + SoftPrompt adapter with 1x batched class caching (0 test-time Text Encoder calls)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..data import get_prompt_sentences, get_real_name
from .dw_rep_conv_lora import AddWeight


def get_hybrid_alpha_for_epoch(
    epoch_one_based: int,
    alpha_max: float = 0.20,
    freeze_epochs: int = 3,
) -> float:
    """Staged Hybrid SoftPrompt blend weight: 0.0 (E1-3) -> 0.25*max (E4) -> 0.50*max (E5) -> max (E6+)."""
    ep = int(epoch_one_based)
    fr = int(freeze_epochs)
    if ep <= fr:
        return 0.0
    warm = ep - fr
    if warm == 1:
        return 0.25 * float(alpha_max)
    if warm == 2:
        return 0.50 * float(alpha_max)
    return float(alpha_max)


def get_soft_prompt_sentence(real_name: str, state_idx: int, ctx_len: int = 4) -> str:
    """Construct soft-context prompt string matching ACD-CLIP++ soft prompt template."""
    ctx_prefix = " ".join(["X"] * int(ctx_len))
    state_word = "normal" if int(state_idx) == 0 else "abnormal"
    return f"{ctx_prefix} {state_word} {real_name}."


class TextLoraAdapter(nn.Module):
    """Low-rank adapter inside CLIP Text Transformer blocks matching ACD-CLIP++ TextLoraAdapter."""

    def __init__(self, c_in: int = 768, c_out: int = 768, r: int = 16, alpha: float = 2.0):
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = self.alpha / (self.r ** 0.5)

        self.lora_A = nn.Parameter(torch.empty(self.c_in, self.r))
        self.lora_B = nn.Parameter(torch.empty(self.r, self.c_out))
        self.init_weights()

    def init_weights(self) -> None:
        bound = 1.0 / math.sqrt(float(self.c_in))
        nn.init.uniform_(self.lora_A, -bound, bound)
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.lora_A.to(dtype=x.dtype, device=x.device) @ self.lora_B.to(dtype=x.dtype, device=x.device)) * self.scale


class SoftPromptLearner(nn.Module):
    """Learnable normal/abnormal prefix tokens initialized from CLIP token embeddings of 'a photo of a'."""

    def __init__(
        self,
        ctx_len: int = 4,
        text_dim: int = 768,
        init_std: float = 0.02,
        init_phrase: str = "a photo of a",
        clip_model: nn.Module | None = None,
        tokenizer_fn=None,
    ):
        super().__init__()
        self.ctx_len = int(ctx_len)
        self.text_dim = int(text_dim)
        self.init_std = float(init_std)
        self.init_phrase = str(init_phrase)
        self.ctx_normal = nn.Parameter(torch.empty(self.ctx_len, self.text_dim))
        self.ctx_abnormal = nn.Parameter(torch.empty(self.ctx_len, self.text_dim))
        self.reset_parameters(clip_model=clip_model, tokenizer_fn=tokenizer_fn)

    def reset_parameters(self, clip_model: nn.Module | None = None, tokenizer_fn=None) -> None:
        nn.init.normal_(self.ctx_normal, std=self.init_std)
        nn.init.normal_(self.ctx_abnormal, std=self.init_std)
        if clip_model is None or tokenizer_fn is None or self.init_phrase == "random":
            return
        with torch.no_grad():
            dev = clip_model.token_embedding.weight.device
            tokenized = tokenizer_fn([self.init_phrase]).to(dev)
            token_ids = tokenized[0]
            payload = token_ids[1:]
            eot_offset = int(payload.argmax().item())
            copy_len = min(self.ctx_len, max(eot_offset, 0))
            if copy_len <= 0:
                return
            token_embed = clip_model.token_embedding(tokenized).detach().float()[0, 1:1 + copy_len]
            self.ctx_normal.data[:copy_len].copy_(token_embed.to(self.ctx_normal.device))
            self.ctx_abnormal.data[:copy_len].copy_(token_embed.to(self.ctx_abnormal.device))

    def get_context(self, state_idx: int) -> torch.Tensor:
        if int(state_idx) == 0:
            return self.ctx_normal
        if int(state_idx) == 1:
            return self.ctx_abnormal
        raise ValueError(f"state_idx must be 0 or 1, got {state_idx}")


class InternalTextAdapter(nn.Module):
    """Per-stage internal CLIP Text LoRA + SoftPrompt adapter with batched class encoding and eval cache."""

    def __init__(
        self,
        n_groups: int = 3,
        text_dim: int = 768,
        lora_rank: int = 16,
        lora_alpha: float = 2.0,
        text_adapt_weight: float = 0.20,
        ctx_len: int = 4,
        init_phrase: str = "a photo of a",
        clip_model: nn.Module | None = None,
        tokenizer_fn=None,
        apply_text_projection: bool = True,
        text_trust_mu: float = 1.0,
        text_max_w: float = 1.0,
    ):
        super().__init__()
        self.n_groups = int(n_groups)
        self.text_dim = int(text_dim)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.text_adapt_weight = float(text_adapt_weight)
        self.ctx_len = int(ctx_len)
        self.apply_text_projection = bool(apply_text_projection)
        self.text_trust_mu = max(float(text_trust_mu), 1e-6)
        self.text_max_w = float(text_max_w)

        self.m_t_w = nn.ModuleList([
            AddWeight(adapt_weight=self.text_adapt_weight, d_model=self.text_dim, change_x=True)
            for _ in range(self.n_groups)
        ])
        self.lora_adapters = nn.ModuleList([
            TextLoraAdapter(self.text_dim, self.text_dim, r=self.lora_rank, alpha=self.lora_alpha)
            for _ in range(self.n_groups)
        ])
        self.layer_norms = nn.ModuleList([nn.LayerNorm(self.text_dim) for _ in range(self.n_groups)])
        if clip_model is not None and hasattr(clip_model, "ln_final"):
            with torch.no_grad():
                ln_w = clip_model.ln_final.weight.detach().float()
                ln_b = clip_model.ln_final.bias.detach().float()
                for ln in self.layer_norms:
                    ln.weight.copy_(ln_w.to(device=ln.weight.device, dtype=ln.weight.dtype))
                    ln.bias.copy_(ln_b.to(device=ln.bias.device, dtype=ln.bias.dtype))
        self.soft_prompt = SoftPromptLearner(
            ctx_len=self.ctx_len,
            text_dim=self.text_dim,
            init_phrase=init_phrase,
            clip_model=clip_model,
            tokenizer_fn=tokenizer_fn,
        )

        self.hybrid_alpha_current: float = 0.0
        self._token_cache: dict[tuple[str, str, str], torch.Tensor] = {}
        self._eval_cache: dict[tuple[str, str], torch.Tensor] = {}
        self.register_load_state_dict_post_hook(self._post_load_state_dict_hook)

    @staticmethod
    def _post_load_state_dict_hook(module: "InternalTextAdapter", incompatible_keys) -> None:
        module.clear_eval_cache()

    def clear_eval_cache(self) -> None:
        self._eval_cache.clear()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.clear_eval_cache()
        return self

    def set_hybrid_alpha(self, alpha: float) -> None:
        val = float(alpha)
        if not 0.0 <= val <= 1.0:
            raise ValueError(f"hybrid_alpha_current must be in [0, 1], got {alpha}")
        self.hybrid_alpha_current = val
        self.clear_eval_cache()

    def _get_tokenized(
        self,
        tokenizer_fn,
        dataset_name: str,
        class_name: str,
        kind: str,
    ) -> torch.Tensor:
        key = (dataset_name, class_name, kind)
        if key in self._token_cache:
            return self._token_cache[key]
        if tokenizer_fn is None:
            raise RuntimeError("tokenizer_fn is required to tokenize class prompts on cache miss")
        real_name = get_real_name(dataset_name, class_name)
        if kind == "hard_0":
            sentences = get_prompt_sentences(real_name, 0)
        elif kind == "hard_1":
            sentences = get_prompt_sentences(real_name, 1)
        elif kind == "soft_0":
            sentences = [get_soft_prompt_sentence(real_name, 0, self.ctx_len)]
        elif kind == "soft_1":
            sentences = [get_soft_prompt_sentence(real_name, 1, self.ctx_len)]
        else:
            raise ValueError(f"Unknown prompt kind: {kind!r}")
        toks = tokenizer_fn(sentences).cpu()
        self._token_cache[key] = toks
        return toks

    def _encode_from_embeddings(
        self,
        clip_model: nn.Module,
        text_tokens: torch.Tensor,
        x_emb: torch.Tensor,
        text_levels: list[int],
        *,
        adapt_text: bool,
    ) -> list[torch.Tensor]:
        """Encode tokenized prompts across CLIP Text Transformer blocks in FP32 with internal stage adapters."""
        level_to_stage = {int(lvl): idx for idx, lvl in enumerate(text_levels)}
        with torch.amp.autocast(device_type=x_emb.device.type, enabled=False):
            x = x_emb.float() + clip_model.positional_embedding.float().to(device=x_emb.device)
            x = x.permute(1, 0, 2)  # NLD -> LND
            attn_mask = (
                clip_model.attn_mask.to(device=x.device, dtype=x.dtype)
                if getattr(clip_model, "attn_mask", None) is not None
                else None
            )
            total_layers = len(clip_model.transformer.resblocks)
            out_features: list[torch.Tensor] = [None] * len(text_levels)  # type: ignore[list-item]
            use_ckpt = (
                self.training
                and torch.is_grad_enabled()
                and getattr(clip_model.transformer, "grad_checkpointing", False)
                and not torch.jit.is_scripting()
            )
            use_cuda_bf16 = (
                x_emb.device.type == "cuda"
                and torch.cuda.get_device_capability(x_emb.device)[0] >= 8
                and torch.cuda.is_bf16_supported()
            )
            for i in range(total_layers):
                resblock = clip_model.transformer.resblocks[i]
                with torch.amp.autocast(device_type=x_emb.device.type, dtype=torch.bfloat16, enabled=use_cuda_bf16):
                    if use_ckpt:
                        res = checkpoint(lambda blk, h, m: blk(h, attn_mask=m), resblock, x, attn_mask, use_reentrant=False)
                    else:
                        res = resblock(x, attn_mask=attn_mask)
                x = res[0] if isinstance(res, tuple) else res
                stage_idx = level_to_stage.get(i + 1)
                if stage_idx is not None:
                    x_f = x.float()
                    if adapt_text:
                        x_norm = x_f.norm(dim=-1, keepdim=True).detach().clamp_min(1e-6)
                        u = self.lora_adapters[stage_idx](x_f / x_norm)
                        u_scaled = u / float(self.text_trust_mu)
                        u_sq = u_scaled.square().sum(dim=-1, keepdim=True)
                        i_raw = self.m_t_w[stage_idx].i_w.float().to(device=x_f.device)
                        if self.text_max_w < 1.0:
                            w_max = float(self.text_max_w)
                            i_pos = F.softplus(i_raw, beta=10.0)
                            w = w_max * (i_pos / torch.sqrt(i_pos.square() + w_max * w_max))
                        else:
                            w = i_raw.clamp(0.0, 1.0)
                        eff_decay = w * (u_sq / (1.0 + u_sq))
                        scaled_adapt = x_norm * (u_scaled / torch.sqrt(1.0 + u_sq))
                        x_f = (1.0 - eff_decay) * x_f + w * scaled_adapt
                        x = x_f.to(dtype=x.dtype)
                    out_features[stage_idx] = x_f

            indices = text_tokens.argmax(dim=-1)
            row_idx = torch.arange(text_tokens.shape[0], device=x.device)
            projected: list[torch.Tensor] = []
            text_proj = getattr(clip_model, "text_projection", None)
            text_proj_f = None if (not self.apply_text_projection or text_proj is None) else text_proj.detach().float().to(device=x.device)
            for stage_idx, t_lnd in enumerate(out_features):
                t_nld = self.layer_norms[stage_idx](t_lnd.permute(1, 0, 2))
                t_eos_f = t_nld[row_idx, indices].float()
                if text_proj_f is not None:
                    t_eos_f = t_eos_f @ text_proj_f
                projected.append(t_eos_f)
            return projected

    def encode_classes_batched(
        self,
        clip_model: nn.Module,
        tokenizer_fn,
        dataset_name: str,
        unique_classes: list[str],
        text_levels: list[int],
        device: torch.device,
        *,
        return_components: bool = False,
    ):
        """Encode all unique classes in one batched hard forward (+ one batched soft forward when alpha > 0)."""
        n_cls = len(unique_classes)
        hard_tok_chunks: list[torch.Tensor] = []
        hard_counts: list[tuple[int, int]] = []
        for cls in unique_classes:
            t0 = self._get_tokenized(tokenizer_fn, dataset_name, cls, "hard_0")
            t1 = self._get_tokenized(tokenizer_fn, dataset_name, cls, "hard_1")
            hard_tok_chunks.append(t0)
            hard_tok_chunks.append(t1)
            hard_counts.append((int(t0.shape[0]), int(t1.shape[0])))

        hard_tokens = torch.cat(hard_tok_chunks, dim=0).to(device)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            hard_emb = clip_model.token_embedding(hard_tokens).float()
            hard_multi = self._encode_from_embeddings(
                clip_model, hard_tokens, hard_emb, text_levels, adapt_text=True
            )

            # Aggregate each class's (n0, n1) prompts cleanly per stage
            hard_stages_normed = [F.normalize(f, dim=-1) for f in hard_multi]
            hard_per_cls: list[torch.Tensor] = []
            offset = 0
            for n0, n1 in hard_counts:
                cls_stages = []
                for g_feat in hard_stages_normed:
                    f0 = g_feat[offset:offset + n0].mean(dim=0)
                    f0 = f0 / f0.norm().clamp_min(1e-6)
                    f1 = g_feat[offset + n0:offset + n0 + n1].mean(dim=0)
                    f1 = f1 / f1.norm().clamp_min(1e-6)
                    cls_stages.append(torch.stack([f0, f1], dim=-1))  # [768, 2]
                hard_per_cls.append(torch.stack(cls_stages, dim=0))  # [G, 768, 2]
                offset += n0 + n1
            hard_tensor = torch.stack(hard_per_cls, dim=0)  # [U, G, 768, 2]

            alpha = float(self.hybrid_alpha_current)
            if alpha <= 0.0:
                if return_components:
                    return hard_tensor, hard_tensor, None
                return hard_tensor

            soft_tok_chunks: list[torch.Tensor] = []
            for cls in unique_classes:
                soft_tok_chunks.append(self._get_tokenized(tokenizer_fn, dataset_name, cls, "soft_0"))
                soft_tok_chunks.append(self._get_tokenized(tokenizer_fn, dataset_name, cls, "soft_1"))
            soft_tokens = torch.cat(soft_tok_chunks, dim=0).to(device)
            if soft_tokens.shape[1] < 1 + self.ctx_len:
                raise ValueError("Tokenized soft prompt is shorter than soft_prompt_ctx_len")
            soft_emb = clip_model.token_embedding(soft_tokens).float().clone()
            ctx_n = self.soft_prompt.ctx_normal.float().to(device=device)
            ctx_a = self.soft_prompt.ctx_abnormal.float().to(device=device)
            ctx_stack = torch.stack([ctx_n, ctx_a], dim=0).repeat(n_cls, 1, 1)  # [2*U, ctx_len, 768]
            soft_emb[:, 1:1 + self.ctx_len, :] = ctx_stack

            soft_multi = self._encode_from_embeddings(
                clip_model, soft_tokens, soft_emb, text_levels, adapt_text=False
            )
            soft_stages = []
            for g_feat in soft_multi:
                g_norm = F.normalize(g_feat, dim=-1).view(n_cls, 2, self.text_dim).transpose(1, 2)  # [U, 768, 2]
                soft_stages.append(g_norm)
            soft_tensor = torch.stack(soft_stages, dim=1)  # [U, G, 768, 2]
            main_tensor = F.normalize((1.0 - alpha) * hard_tensor + alpha * soft_tensor, dim=2)
            if return_components:
                return main_tensor, hard_tensor, soft_tensor
            return main_tensor

    @staticmethod
    def compute_hybrid_text_reg(
        hard_text: torch.Tensor,
        soft_text: torch.Tensor | None,
        alpha: float,
        key_projections: nn.ModuleList | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute L_kg (cosine anchor of soft vs detached hard) and L_k (detached W_K key-space anchor)."""
        if soft_text is None or float(alpha) <= 0.0:
            z = torch.zeros((), device=hard_text.device, dtype=torch.float32)
            return z, z

        with torch.amp.autocast(device_type=hard_text.device.type, enabled=False):
            hard_det = hard_text.detach().float()  # [U, G, D, 2]
            soft_f = soft_text.float()
            l_kg = (1.0 - F.cosine_similarity(soft_f, hard_det, dim=2)).mean()

            if key_projections is None:
                return l_kg, torch.zeros((), device=hard_text.device, dtype=torch.float32)

            main_for_k = F.normalize((1.0 - float(alpha)) * hard_det + float(alpha) * soft_f, dim=2)
            t_main = main_for_k.permute(0, 1, 3, 2)  # [U, G, 2, D]
            t_ref = hard_det.permute(0, 1, 3, 2)
            k_losses = []
            for k_proj in key_projections:
                if hasattr(k_proj, "effective_weight_bias"):
                    w_eff, b_eff = k_proj.effective_weight_bias()
                    w_det = w_eff.detach().float()
                    b_det = b_eff.detach().float() if b_eff is not None else None
                else:
                    w_det = k_proj.weight.detach().float()
                    b_det = k_proj.bias.detach().float() if k_proj.bias is not None else None
                k_m = F.normalize(F.linear(t_main, w_det, b_det), dim=-1)
                k_r = F.normalize(F.linear(t_ref, w_det, b_det), dim=-1)
                k_losses.append((1.0 - F.cosine_similarity(k_m, k_r, dim=-1)).mean())
            l_k = torch.stack(k_losses).mean()
            return l_kg, l_k
