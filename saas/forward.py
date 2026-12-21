"""Module-local operator modes for forward and activation recomputation."""
from contextlib import ExitStack, contextmanager

import torch
from torch.nn.functional import scaled_dot_product_attention
from torch.overrides import TorchFunctionMode


_TARGETS = {
    "anima": {"Attention"},
    "flux3": {"Attention"},
    "fibo2": {"_JointAttention", "_Attention"},
    "iris3b": {"SelfAttention", "JointAttention"},
    "moss_image": {"_Block", "_TextBlock"},
    "minimax_h3_ref2va": {"MiniMaxH3Attention"},
    "qwen_image_2": {"QwenImage21Attention"},
}


def _math(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
          *, scale=None, enable_gqa=False):
    if dropout_p:
        raise ValueError("Reference attention requires zero dropout")
    # The ATen math entry point expects an additive mask, unlike functional SDPA.
    if attn_mask is not None and attn_mask.dtype == torch.bool:
        attn_mask = torch.zeros_like(attn_mask, dtype=torch.float32).masked_fill_(
            ~attn_mask, float("-inf"))

    def attention(q, k, v):
        return torch.ops.aten._scaled_dot_product_attention_math.default(
            q, k, v, attn_mask, 0.0, is_causal, None,
            scale=scale, enable_gqa=enable_gqa)[0]

    # Long video reference sequences can require >10 GiB per full score tensor.
    if query.shape[-2] * key.shape[-2] * query.shape[-3] > 2**29:
        if (query.ndim != 4 or enable_gqa or key.shape[1] != query.shape[1]
                or (attn_mask is not None and attn_mask.ndim >= 3 and attn_mask.shape[-3] != 1)):
            raise ValueError("Chunked reference attention requires matching heads and a shared mask")
        return _by_head(attention, query, key, value)
    return attention(query, key, value)


def _by_head(attention, q, k, v):
    from torch.utils.checkpoint import checkpoint

    groups = zip(*(t.split(4, dim=1) for t in (q, k, v)))
    return torch.cat([
        checkpoint(attention, *group, use_reentrant=False, preserve_rng_state=False)
        for group in groups
    ], dim=1)


class _MathAttention(TorchFunctionMode):
    calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if func is scaled_dot_product_attention and torch.is_grad_enabled():
            self.calls += 1
            return _math(*args, **kw)
        return func(*args, **kw)


@contextmanager
def module_mode(layers, mode):
    """Cover both the first forward and non-reentrant checkpoint recomputation."""
    def enter(module, inputs):
        mode.__enter__()

    def leave(module, inputs, output):
        mode.__exit__(None, None, None)

    with ExitStack() as stack:
        for layer in layers:
            stack.enter_context(layer.register_forward_pre_hook(enter, prepend=True))
            stack.enter_context(layer.register_forward_hook(leave, always_call=True))
        yield mode


def reference_attention(core, arch):
    """Use the same SDPA math kernel in both sides of a short comparison."""
    if arch not in _TARGETS:
        raise ValueError(f"No reference attention profile for {arch}")
    mode = _MathAttention()

    # FSDP2 inserts a wrapper subclass, so match against the original base too.
    layers = [m for m in core.modules()
              if any(cls.__name__ in _TARGETS[arch] for cls in type(m).__mro__)]
    if not layers:
        raise ValueError(f"No attention modules found for {arch}")
    return module_mode(layers, mode)
