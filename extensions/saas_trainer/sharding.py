"""FSDP2-specific machinery. Model code stays outside the trainer."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.utils.data import DataLoader, DistributedSampler

from . import profiles


def on_cpu(value):
    if isinstance(value, DTensor):
        value = value.full_tensor()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone() if value.device.type == "cpu" else value.detach().cpu()
    if isinstance(value, dict):
        return {k: on_cpu(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(map(on_cpu, value))
    if isinstance(value, list):
        return list(map(on_cpu, value))
    return value


@dataclass
class Snapshot:
    step: int
    weights: dict
    optimizer: dict

    @classmethod
    def gather(cls, trainer):
        # Every rank must run both collectives in the same order.
        weights = on_cpu(trainer.network.state_dict())
        opt = on_cpu(trainer.optimizer.state_dict())
        return cls(trainer.step_num, weights, opt)

    @contextmanager
    def for_export(self, trainer):
        # Preserve upstream alpha, PEFT and per-model key conversion.
        def provide(module, state, prefix, metadata):
            if prefix:
                raise ValueError("Expected top-level LoRA export")
            state.clear()
            state.update(self.weights)

        with ExitStack() as stack:
            stack.enter_context(trainer.network.register_state_dict_post_hook(provide))
            opt = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
            stack.enter_context(opt.register_state_dict_post_hook(lambda opt, state: self.optimizer))
            yield


def wrap_blocks(model, paths=None):
    core = model.unet
    if not paths:
        for owner in (model, core):
            paths = getattr(owner, "get_transformer_block_names", lambda: None)()
            if paths:
                break
    if not paths:
        candidates = (("down_blocks", "up_blocks"), ("transformer_blocks", "single_transformer_blocks"),
                      ("joint_transformer_blocks", "single_transformer_blocks"),
                      ("double_blocks", "single_blocks"), ("transformer_blocks",), ("blocks",))
        paths = next((group for group in candidates if all(hasattr(core, k) for k in group)), None)
    if not paths:
        raise ValueError("No block metadata. Set saas.block_paths for this model.")
    classes = set()
    for path in paths:
        children = list(core.get_submodule(path).children())
        if not children:
            raise ValueError(f"Empty block group: {path}")
        classes.update(type(child).__name__ for child in children)
    return sorted(classes)


def prepare(trainer):
    acc = trainer.accelerator
    core = trainer.sd.unet
    profiles.after_prompt_cache(trainer)
    misplaced = next(((name, p.device) for name, p in core.named_parameters()
                      if p.device.type != "cpu"), None)
    if misplaced:
        name, device = misplaced
        raise ValueError(f"FSDP2 requires a CPU backbone before prepare. Found {name} on {device}")
    paths = trainer.options.get("block_paths", profiles.BLOCKS.get(trainer.arch))
    classes = wrap_blocks(trainer.sd, paths)
    acc.state.fsdp_plugin.transformer_cls_names_to_wrap = classes
    core.add_module("_train_lora", trainer.network)
    use_entry = trainer.arch in profiles.PREDICT | profiles.LLM
    entry = trainer.sd.make_root() if use_entry else core
    entry, trainer.optimizer = acc.prepare(entry, trainer.optimizer)
    if use_entry:
        trainer.sd.sharded_entry = entry
        trainer.sd.unet = entry.backbone
    else:
        trainer.sd.unet = entry
    if trainer.arch == "ltx2.5":
        from toolkit.util.mixed_precision import pin_stored_fp32
        pin_stored_fp32(trainer.sd.unet)
    if not all(isinstance(p, DTensor) for p in parameters(trainer)):
        raise ValueError("LoRA parameters did not enter FSDP2")
    trainer.params = trainer.optimizer.param_groups
    trainer.modules_being_trained.append(entry)
    trainer.network.can_merge_in = False
    loader = trainer.data_loader
    if loader.batch_size is not None or getattr(trainer, "data_loader_reg", None) is not None:
        raise ValueError("FSDP2 requires prebatched buckets without a regularization loader")
    seed = 1337 if trainer.training_seed is None else trainer.training_seed
    sampler = DistributedSampler(loader.dataset, seed=seed)
    trainer.data_loader = DataLoader(loader.dataset, batch_size=None,
                                     collate_fn=loader.collate_fn, sampler=sampler)


def parameters(trainer):
    return [p for g in trainer.optimizer.param_groups for p in g["params"]]


def parameter_names(trainer):
    names = {id(p): name for name, p in trainer.network.named_parameters()}
    return [names[id(p)] for p in parameters(trainer)]


def restore_adam(trainer, saved):
    """Re-shard CPU moments *after* prepare; all ranks read the same verified input."""
    groups = saved["param_groups"]
    if [len(g["params"]) for g in groups] != [len(g["params"]) for g in trainer.optimizer.param_groups]:
        raise ValueError("Checkpoint optimizer groups do not match")
    ids = [i for g in groups for i in g["params"]]
    for param, key in zip(parameters(trainer), ids):
        if key not in saved["state"]:  # A conditional branch may never have run.
            continue
        item = saved["state"][key]
        if set(item) != {"step", "exp_avg", "exp_avg_sq"} or not isinstance(param, DTensor):
            raise ValueError("FSDP2 resume expects sharded parameters and AdamW state")
        state = {"step": item["step"].clone()}
        for name in ("exp_avg", "exp_avg_sq"):
            moment = item[name]
            if moment.shape != param.shape or moment.dtype != param.dtype:
                raise ValueError(f"Incompatible {name} for optimizer ID {key}")
            state[name] = distribute_tensor(moment.to(param.device), param.device_mesh,
                                            param.placements, src_data_rank=None)
        trainer.optimizer.state[param] = state


def broadcast(acc, values):
    if acc.num_processes == 1:
        return values
    packet = torch.tensor(values, dtype=torch.int64, device=acc.device)
    dist.broadcast(packet, src=0)
    return packet.tolist()


def on_main(acc, action, width=0):
    """Run local I/O once. All ranks receive the result or exit the same boundary."""
    packet = [0] * (width + 1)
    error = None
    if acc.is_main_process:
        try:
            result = action()
            if width:
                if len(result) != width:
                    raise ValueError("Invalid control response")
                packet[1:] = [int(v or 0) for v in result]
        except Exception as exc:
            error = exc
            packet[0] = 1
    packet = broadcast(acc, packet)
    if packet[0]:
        if error is not None:
            raise error
        raise RuntimeError("Main process I/O failed. See rank 0 for the cause.")
    return packet[1:]


def reduce_losses(trainer, row):
    keys = sorted(k for k in trainer.additional_logs if k.startswith("loss/"))
    values = [row["loss"]] + [trainer.additional_logs[k] for k in keys]
    tensor = torch.tensor(values, device=trainer.accelerator.device, dtype=torch.float32)
    means = trainer.accelerator.reduce(tensor, reduction="mean").tolist()
    row["loss"] = means[0]
    trainer.additional_logs.update(zip(keys, means[1:]))
