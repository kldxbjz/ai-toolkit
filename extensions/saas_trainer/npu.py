"""NPU decompositions limited to the training thread and known model families."""
from contextlib import nullcontext

import torch
from torch.overrides import TorchFunctionMode

VISION = {"qwen_image_edit", "qwen_image_edit_plus", "boogu_image_edit", "moss_image", "krea2"}
ROWS = {"zimage", "zimage_l2p", "qwen_image_2", "zeta_chroma", "ming_image", "nucleus_image"}
GATHER = {"boogu_image", "boogu_image_edit", "omnigen2", "lumina2"}


def install_unit_norms(core):
    """Diffusers' non-affine RMSNorm has no gamma tensor for the NPU kernel."""
    import torch_npu
    from diffusers.models.normalization import RMSNorm

    class UnitRMSNorm(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, hidden_states):
            if hidden_states.device.type != "npu":
                return self.layer(hidden_states)
            scale = hidden_states.new_ones(self.layer.dim)
            return torch_npu.npu_rms_norm(hidden_states, scale, epsilon=self.layer.eps)[0]

    for name, layer in list(core.named_modules()):
        if (name and type(layer) is RMSNorm and layer.weight is None
                and layer.bias is None and len(layer.dim) == 1):
            core.set_submodule(name, UnitRMSNorm(layer).train(layer.training), strict=True)


def pack_patches(patches, shape):
    b, t, gh, gw, mh, mw, c, pt, ph, pw = patches.shape
    source = patches.permute(0, 1, 7, 6, 2, 4, 8, 3, 5, 9)
    spatial = source.reshape(b*t, pt*c, gh, mh, ph, gw, mw, pw)
    if spatial.requires_grad:
        spatial.register_hook(lambda grad: grad.contiguous())
    spatial = spatial.permute(0, 2, 5, 3, 6, 1, 4, 7).contiguous()
    features = spatial.view(b*t, gh*gw*mh*mw, pt, c, ph*pw)
    return features.transpose(2, 3).reshape(*shape)


def complex_rows(table, idx):
    return torch.view_as_complex(torch.view_as_real(table)[idx])


def complex_gather(table, index):
    pairs = torch.view_as_real(table)
    expanded = index.unsqueeze(-1).expand(*index.shape, 2).contiguous()
    return torch.view_as_complex(torch.gather(pairs, dim=1, index=expanded))


class NpuOperations(TorchFunctionMode):
    def __init__(self, arch):
        self.arch = arch

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if func is torch.Tensor.reshape and self.arch in VISION and len(args) == 4:
            patches, *shape = args
            if patches.device.type == "npu" and patches.ndim == 10:
                return pack_patches(patches, shape)
        if func is torch.Tensor.__getitem__ and self.arch in ROWS:
            table, idx = args
            if (table.device.type == "npu" and table.dtype == torch.complex64
                    and table.ndim == 2 and isinstance(idx, torch.Tensor)
                    and idx.dtype in (torch.int32, torch.int64) and idx.ndim in (1, 2)):
                return complex_rows(table, idx)
        if self.arch in GATHER:
            if (func is torch.gather and args and set(kw) == {"dim", "index"} and kw["dim"] == 1
                    and args[0].device.type == "npu" and args[0].is_complex() and args[0].ndim == 3):
                return complex_gather(args[0], kw["index"])
            if (func is torch.cat and args and args[0] and kw == {"dim": -1}
                    and all(t.device.type == "npu" and t.dtype == torch.complex128 for t in args[0])):
                return torch.view_as_complex(torch.cat([torch.view_as_real(t) for t in args[0]], dim=-2))
        return func(*args, **kw)


class BatchOneLinear(TorchFunctionMode):
    """ACE-Step CUDA batches of one can use a 2-D projection with the same weights."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if (func is torch.nn.functional.linear and len(args) >= 2 and torch.is_grad_enabled()
                and args[0].is_cuda and args[0].ndim == 3 and args[0].shape[0] == 1
                and args[1].ndim == 2):
            return func(args[0][0], *args[1:], **kw).unsqueeze(0)
        return func(*args, **kw)


def compatibility(device, arch):
    arch = arch.split(":")[0]
    if device == "cuda" and arch in ("ace_step_15", "ace_step_15_xl"):
        return BatchOneLinear()
    if device == "npu" and arch in VISION | ROWS | GATHER:
        return NpuOperations(arch)
    return nullcontext()
