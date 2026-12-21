"""Helpers for the separate model-specific compatibility patches under saas/compat."""
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def torch_fla():
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5RMSNormGated, torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule,
    )

    def grouped(fn):
        def call(q, k, v, **kwargs):
            ratio, remainder = divmod(v.shape[2], k.shape[2])
            if remainder or not ratio or q.shape[2] != k.shape[2]:
                raise ValueError("Unsupported Qwen grouped heads")
            if ratio != 1:
                q = q.repeat_interleave(ratio, dim=2)
                k = k.repeat_interleave(ratio, dim=2)
            return fn(q, k, v, **kwargs)
        return call

    return Qwen3_5RMSNormGated, grouped(torch_chunk_gated_delta_rule), grouped(torch_recurrent_gated_delta_rule)


def x0_model(base):
    """Training only for the explicitly marked Radiance x0/16 weights."""
    class Chroma(base):
        def load_state_dict(self, state, *args, **kwargs):
            tags = ("__x0__", "__sequential__")
            if self.params.patch_size != 16 or not all(k in state and state[k].numel() == 0 for k in tags):
                raise ValueError("Expected a marked Radiance x0/16 checkpoint")
            result = super().load_state_dict({k: v for k, v in state.items() if k not in tags}, *args, **kwargs)
            if result.missing_keys or result.unexpected_keys:
                raise ValueError("Incompatible Radiance x0 weights")
            return result

        def forward(self, img, img_ids, txt, txt_ids, txt_mask, timesteps, guidance, attn_padding=1):
            if not torch.is_grad_enabled():
                raise ValueError("Disable sampling for the training-only x0 profile")
            positions = torch.zeros_like(txt_ids)
            positions[..., 0] = torch.arange(txt.shape[1], device=txt.device, dtype=txt_ids.dtype)
            x0 = super().forward(img, img_ids, txt, positions, txt_mask, timesteps, guidance, attn_padding)
            return (img - x0) / (timesteps.reshape(-1, 1, 1, 1) + 0.05)

    return Chroma
