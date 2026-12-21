"""Optional FLUX.1 experiments. Only the current job's modules are configured."""
import torch
from torch.nn import functional as F

from toolkit.lora_special import LoRAModule
from toolkit.network_mixins import broadcast_and_multiply


class MixedLoRA(LoRAModule):
    """Keep trainable weights and moments in FP32. Use BF16 for both projections."""

    def forward(self, x, *args, **kwargs):
        net = self.network_ref()
        if not net.is_active or net.is_merged_in or net._multiplier == 0:
            return super().forward(x, *args, **kwargs)
        down, up = self.lora_down, self.lora_up
        if (self.full_rank or self.dropout or self.rank_dropout or self.module_dropout
                or down.bias is not None or up.bias is not None or down.weight.ndim != 2
                or self.scale != 1 or down.out_features != 16 or x.dtype != torch.bfloat16):
            raise ValueError("mixed_lora requires BF16 linear rank=alpha=16 without dropout or bias")
        base = self.org_forward(x, *args, **kwargs)
        low = F.linear(x, down.weight.bfloat16())
        high = F.linear(low, up.weight.bfloat16())
        scale = net.torch_multiplier.to(high.dtype)
        if scale.size(0) != high.size(0):
            raise ValueError("mixed_lora requires matching multiplier and batch sizes")
        return base + broadcast_and_multiply(high * self._runtime_scale, scale)


class FluxProcessor:
    """Single-card FLUX.1 attention. Reject unsupported masks and nonstandard processors."""

    def __init__(self, backend, rms=False, rope=None):
        self.backend, self.rms, self.rope = backend, rms, rope

    def _norm(self, norm, x):
        if not self.rms:
            return norm(x)
        import torch_npu
        if norm.weight is None or norm.weight.dtype != x.dtype or x.size(-1) != 128:
            raise ValueError("Expected FLUX.1 affine RMSNorm with matching dtype")
        return torch_npu.npu_rms_norm(x, norm.weight, epsilon=norm.eps)[0]

    def _rotate(self, x, pos):
        if not self.rope:
            from diffusers.models.embeddings import apply_rotary_emb
            return apply_rotary_emb(x, pos, sequence_dim=1)
        import torch_npu
        cos, sin = (t.to(x.device, torch.float32)[None, :, None, :] for t in pos)
        source = x.float() if self.rope == "fp32" else x
        return torch_npu.npu_rotary_mul(source, cos, sin, rotary_mode="interleave").to(x.dtype)

    def _attend(self, q, k, v):
        if self.backend in ("bsnd", "bnsd"):
            import torch_npu
            if q.dtype != torch.bfloat16 or q.shape != k.shape or k.shape != v.shape:
                raise ValueError("Expected matching BF16 FLUX.1 projections")
            heads = q.shape[2]
            if self.backend == "bnsd":
                q, k, v = (x.transpose(1, 2) for x in (q, k, v))
            out = torch_npu.npu_fusion_attention(
                q, k, v, heads, self.backend.upper(), scale=q.shape[-1] ** -0.5,
                keep_prob=1.0, pre_tockens=2147483647, next_tockens=2147483647, sparse_mode=0)[0]
            return out.transpose(1, 2) if self.backend == "bnsd" else out
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        if self.backend == "native":
            return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
        from torch.nn.attention import SDPBackend, sdpa_kernel
        kernel = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
                  "cudnn": SDPBackend.CUDNN_ATTENTION}[self.backend]
        with sdpa_kernel(kernel):
            out = F.scaled_dot_product_attention(q, k, v)
        if self.backend == "cudnn" and out.requires_grad:
            out.register_hook(lambda g: g.transpose(1, 2).contiguous().transpose(1, 2))
        return out.transpose(1, 2)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 image_rotary_emb=None):
        if attention_mask is not None or attn.fused_projections:
            raise ValueError("Use unmasked, unfused QKV for the FLUX.1 profile")

        def project(x, layers, norms):
            q, k, v = (layer(x).unflatten(-1, (attn.heads, -1)) for layer in layers)
            return self._norm(norms[0], q), self._norm(norms[1], k), v

        qkv = project(hidden_states, (attn.to_q, attn.to_k, attn.to_v), (attn.norm_q, attn.norm_k))
        if encoder_hidden_states is not None:
            extra = project(encoder_hidden_states, (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj),
                            (attn.norm_added_q, attn.norm_added_k))
            qkv = [torch.cat(pair, dim=1) for pair in zip(extra, qkv)]
        q, k, v = qkv
        if image_rotary_emb is not None:
            q, k = self._rotate(q, image_rotary_emb), self._rotate(k, image_rotary_emb)
        out = self._attend(q, k, v).flatten(2).to(q.dtype)
        if encoder_hidden_states is None:
            return out
        prefix = encoder_hidden_states.shape[1]
        image = attn.to_out[1](attn.to_out[0](out[:, prefix:].contiguous()))
        return image, attn.to_add_out(out[:, :prefix].contiguous())


def configure(trainer, options):
    if trainer.arch != "flux" or trainer.multi or not trainer.train_config.disable_sampling:
        raise ValueError("saas.flux requires single-card FLUX.1 training without previews")
    if set(options) - {"mixed_lora", "sdpa", "rms", "rope"}:
        raise ValueError("Unknown FLUX.1 option")
    if options.get("mixed_lora"):
        trainer.network_config.network_kwargs = dict(trainer.network_config.network_kwargs, module_class=MixedLoRA)
    backend = options.get("sdpa", "native")
    rms, rope = options.get("rms", False), options.get("rope")
    if backend == "native" and not (rms or rope):
        return
    device = trainer.accelerator.device.type
    if device != "npu" and (rms or rope):
        raise ValueError("RMS and rotary fusion require an NPU")
    choices = {"cuda": {"flash", "efficient", "cudnn"}, "npu": {"bsnd", "bnsd"}}
    if backend not in choices.get(device, set()) | {"native"} or rope not in (None, "bf16", "fp32"):
        raise ValueError("Unsupported attention options for this device")
    from diffusers.models.transformers.transformer_flux import FluxAttnProcessor
    core = trainer.sd.unet
    if not core.attn_processors or any(type(p) is not FluxAttnProcessor for p in core.attn_processors.values()):
        raise ValueError("Expected standard FLUX.1 attention processors")
    core.set_attn_processor(FluxProcessor(backend, rms, rope))
