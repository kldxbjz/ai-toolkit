"""Model-specific FSDP placement rules. No edits to the upstream model registry."""
from functools import wraps

import torch
import torch.distributed as dist
from torch import nn

ACE = {"ace_step_15", "ace_step_15_xl"}
PREDICT = ACE | {"anima", "yue2"}
LLM = {"qwen25_omni", "qwen35", "qwen38"}
I2V = {"wan21_i2v", "wan22_14b_i2v"}
DUAL = {"wan22_14b", "wan22_14b_i2v"}
PROMPTS = {"cogview4", "flex2", "flux_kontext", "lumina2"}
CPU_LOAD = LLM | I2V | DUAL | PROMPTS | ACE | {
    "auraflow", "chroma", "chroma_radiance",
    "f-lite", "flux", "hidream", "hidream_e1", "hidream_o1", "omnigen2",
    "pixart", "sd1", "sd2", "sd3", "sdxl", "wan21", "wan22_5b", "yue2",
}
BLOCKS = {
    **{key: ("decoder.layers",) for key in ACE},
    "anima": ("transformer.transformer_blocks",),
    "cogview4": ("transformer_blocks",),
    "qwen25_omni": ("model.layers",),
    "qwen35": ("model.language_model.layers",),
    "qwen38": ("model.language_model.layers",),
    "yue2": ("ar.model.layers", "nar.model.layers"),
    **{key: ("transformer_1.blocks", "transformer_2.blocks") for key in DUAL},
}


class PredictionRoot(nn.Module):
    """Enter FSDP hooks even when a model calls the backbone's children directly."""

    def __init__(self, backbone, predict):
        super().__init__()
        self.backbone = backbone
        self.predict = predict

    def forward(self, *args, **kwargs):
        return self.predict(*args, **kwargs)


def model_class(base, arch, device):
    # AI Toolkit introspects the prediction signature to decide which kwargs to pass.
    if arch == "cogview4":
        class AlignedModel(base):
            def get_bucket_divisibility(self):
                return 16

        return AlignedModel
    if arch in PREDICT:
        class PredictionModel(base):
            @wraps(base.get_noise_prediction)
            def get_noise_prediction(self, *args, **kwargs):
                return self.sharded_entry(*args, **kwargs)

            def make_root(self):
                return PredictionRoot(self.unet, super().get_noise_prediction)

        return PredictionModel
    if arch in LLM:
        class LanguageModel(base):
            def get_llm_loss(self, batch):
                return self.sharded_entry(batch)

            def make_root(self):
                return PredictionRoot(self.unet, super().get_llm_loss)

        return LanguageModel
    if arch == "ltx2.5" and device == "cuda":
        class MixedLTX(base):
            @wraps(base.get_noise_prediction)
            def get_noise_prediction(self, *args, **kwargs):
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    return super().get_noise_prediction(*args, **kwargs)

        return MixedLTX
    return base


def after_prompt_cache(trainer):
    # SDTrainer also caches a blank prompt. ACE moves its encoder for every
    # prompt, so release it only after that final cache pass, before FSDP2.
    if trainer.arch in ACE:
        trainer.sd.unet.encoder.to("cpu")


def before_prepare(trainer):
    arch, model, device = trainer.arch, trainer.sd, trainer.accelerator.device
    if arch in LLM:
        trainer.vision.to("cpu")
    if arch in PROMPTS:
        model.text_encoder_to(device)
    if arch in I2V:
        trainer.train_device_state_preset["vae"]["device"] = device
        model.vae.to(device)
    if arch in DUAL:
        model.unet.low_vram = False
    if arch == "hidream":
        synchronize_experts(model.unet, trainer.network, device)


def synchronize_experts(core, network, device):
    """Only anchor experts used on another rank. Globally unused weights keep grad=None."""
    experts = {k: m for k, m in core.named_modules()
               if ".experts." in k and k.rsplit(".", 1)[-1].isdigit()}
    if not experts:
        raise ValueError("Missing HiDream expert modules")
    visited = set()
    core.register_forward_pre_hook(lambda *unused: visited.clear())
    for key, module in experts.items():
        module.register_forward_pre_hook(lambda m, args, label=key: visited.add(label))

    def anchor(module, args, result):
        flags = torch.tensor([int(k in visited) for k in experts], dtype=torch.int32, device=device)
        dist.all_reduce(flags)
        missing = {k for k, used in zip(experts, flags.tolist()) if used} - visited
        if not missing:
            return result
        terms = [p.flatten()[0] for name, p in network.named_parameters()
                 if p.requires_grad and any(k + "." in name.replace("$$", ".") for k in missing)]
        if not terms or not isinstance(result, tuple):
            raise ValueError("Unsupported HiDream routing or LoRA targets")
        zero = torch.stack(terms).float().sum() * 0
        return (result[0] + zero.to(result[0].dtype), *result[1:])

    core.register_forward_hook(anchor)
