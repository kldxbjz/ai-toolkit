"""LoRA-only extension. Controls are consumed at a common update boundary."""
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sqlite3
from uuid import uuid4

import torch
from safetensors.torch import load_file

from extensions_built_in.sd_trainer.DiffusionTrainer import DiffusionTrainer
from toolkit.accelerator import get_accelerator
from toolkit.models.base_model import BaseModel

from . import checkpoints, profiles, sharding
from .npu import BatchOneLinear, compatibility, install_unit_norms
from saas.forward import module_mode, reference_attention


class RequestedStop(Exception):
    pass


class SaasDiffusionTrainer(DiffusionTrainer):
    def save_training_config(self):
        if get_accelerator().is_main_process:
            super().save_training_config()

    def run(self):
        self.options = self.config.get("saas", {})
        self.arch = (self.model_config.arch or "sd1").split(":")[0]
        self.multi = self.accelerator.num_processes > 1
        self.main = self.accelerator.is_main_process
        self.root = Path(self.save_root)
        self._run_id = uuid4().hex
        self._snapshot = None
        self._finalized = False
        self._parent = None
        self._updates = 0
        self._sampled = None
        if self.multi and not self.accelerator.is_fsdp2:
            raise ValueError("Use the FSDP2 launch config for distributed saas_diffusion_trainer")
        if self.network_config is None or self.train_config.merge_network_on_save:
            raise ValueError("This extension requires a standalone unmerged LoRA")
        if self.train_config.gradient_accumulation_steps != 1:
            raise ValueError("Set gradient_accumulation_steps=1 for update-aligned saves")
        if self.multi and not self.model_config.low_vram:
            raise ValueError("Set model.low_vram=true before sharding")
        if self.arch == "minimax_h3_vsa" and self.model_config.model_kwargs.get("vsa", True):
            if self.accelerator.device.type == "npu":
                from extensions_built_in.diffusion_models.minimax_h3.src import vsa
                if not getattr(vsa, "NPU_SELECTED_TILES", False):
                    raise ValueError("Apply saas/compat/fasth3-npu.patch or explicitly disable VSA")
        self._save_every = self.save_config.save_every
        self._sample_every = self.sample_config.sample_every
        # Periodic and DB requests share the same *completed* step and snapshot.
        self.save_config.save_every = 0
        self.sample_config.sample_every = 0
        self._resume = None
        marker = self.root / ".resume.json"
        if marker.exists():
            self._resume = checkpoints.verify_checkpoint(self.root, json.loads(marker.read_text()))
            self._parent = self._resume["checkpoint_id"]
            if self._resume.get("arch", self.model_config.arch) != self.model_config.arch:
                raise ValueError("Requested checkpoint belongs to a different model architecture")
            if self._resume["step"] >= self.train_config.steps:
                raise ValueError("train.steps must exceed the selected checkpoint step")
        try:
            with ExitStack() as self._runtime:
                self._runtime.enter_context(compatibility(self.accelerator.device.type, self.arch))
                return super().run()
        except RequestedStop:
            if self.main:
                self.logger.finish()
            self.accelerator.end_training()
        finally:
            if hasattr(self, "_update_handle"):
                self._update_handle.remove()

    def resolve_model_class(self):
        base = super().resolve_model_class()
        return profiles.model_class(base, self.arch, self.accelerator.device.type) if self.multi else base

    def hook_after_sd_init_before_load(self):
        super().hook_after_sd_init_before_load()
        self.sd.text_embed_cache_batch = self.options.get("text_embed_cache_batch", 1)
        if self.multi:
            self.sd.defer_initial_backbone_move = True
            self.sd.collective_sampling = not self.train_config.disable_sampling
            self.sd.preserve_backbone_dtype_after_sample = True
            if not isinstance(self.sd, BaseModel) and self.sd.collective_sampling:
                raise ValueError("Legacy models require disable_sampling=true under FSDP2")
            # Legacy loaders may place the entire backbone on the device even in low_vram.
            self._loader_device = self.sd.device_torch
            self.sd.preserve_mixed_backbone_dtype = self.arch == "ltx2.5"
            default_cpu = self.arch in profiles.CPU_LOAD or not isinstance(self.sd, BaseModel)
            if self.options.get("load_on_cpu", default_cpu):
                self.sd.device_torch = torch.device("cpu")

    def get_latest_save_path(self, name=None, post="", include_pretrained_lora=True):
        if getattr(self, "_resume", None) and not post and name in (None, self.name, self.name + "_LoRA"):
            filename = next(n for n in self._resume["files"] if n.endswith(".safetensors"))
            return str(self.root / filename)
        return super().get_latest_save_path(name, post, include_pretrained_lora)

    def load_training_state_from_metadata(self, path):
        super().load_training_state_from_metadata(path)
        # Only rank 0 reads metadata upstream, but every rank schedules its own loop.
        if self.multi:
            self.step_num, self.start_step, self.epoch_num = sharding.broadcast(
                self.accelerator, [self.step_num, self.start_step, self.epoch_num])

    def hook_after_model_load(self):
        if self.multi:
            self.sd.device_torch = self._loader_device
            if self.arch in profiles.LLM:
                self.vision = next(m for k, m in self.sd.unet.named_modules()
                                   if k.rsplit(".", 1)[-1] == "visual")
                self.vision.to(self.accelerator.device)
        if self.arch in ("ltx2", "ltx2.3", "ltx2.5") and self.accelerator.device.type == "npu":
            install_unit_norms(self.sd.unet)
        super().hook_after_model_load()
        if self.options.get("flux"):
            from .flux import configure
            configure(self, self.options["flux"])

    def prepare_accelerator(self):
        if not self.multi:
            return super().prepare_accelerator()
        if self.arch in profiles.LLM:
            if not self.sd.is_llm or self.is_caching_text_embeddings or not self.is_latents_cached:
                raise ValueError("LLM profiles need latent caching without text caching")
            return
        if not self.is_caching_text_embeddings or not self.is_latents_cached:
            raise ValueError("FSDP2 needs both text and latent caching")
        # Finish the static prompt cache in SDTrainer before wrapping the backbone.

    def hook_before_train_loop(self):
        if any(x is not None for x in (self.adapter, self.embedding, self.decorator, self.ema)):
            raise ValueError("Only standalone LoRA without EMA or additional trainables is supported")
        source = self.root / "optimizer.pt"
        saved = None
        if source.is_file() and (self._resume or self.multi):
            saved = torch.load(source, map_location="cpu", weights_only=True)
            if self.multi:
                self.optimizer.state.clear()
        if self.multi:
            profiles.before_prepare(self)
        super().hook_before_train_loop()
        if self.multi:
            sharding.prepare(self)
        if self.arch in profiles.ACE and self.accelerator.device.type == "cuda":
            # Autograd re-enters these layers outside the trainer's outer mode.
            self._runtime.enter_context(module_mode(self.sd.unet.decoder.layers, BatchOneLinear()))
        if self.options.get("reference_attention", False):
            self.reference_attention = self._runtime.enter_context(
                reference_attention(self.sd.unet, self.arch))
        self._names = sharding.parameter_names(self)
        real = getattr(self.optimizer, "optimizer", self.optimizer)
        self._optimizer_name = type(real).__name__
        if self._resume:
            meta = self._resume
            if (meta["step"] != self.step_num or meta.get("names", self._names) != self._names
                    or meta.get("optimizer", self._optimizer_name) != self._optimizer_name):
                raise ValueError("Resume step, parameters or optimizer changed")
        if self.multi and saved is not None:
            sharding.restore_adam(self, saved)
        if self._resume:
            self._verify_restored(saved)
        self._updates = self.step_num
        self._update_handle = real.register_step_post_hook(self._count_update)

    def _verify_restored(self, saved):
        snapshot = sharding.Snapshot.gather(self)
        torch.testing.assert_close(snapshot.optimizer["state"], saved["state"], rtol=0, atol=0)
        filename = next(n for n in self._resume["files"] if n.endswith(".safetensors"))
        if self.arch in profiles.DUAL:
            reference = self.sd.load_lora(str(self.root / filename))
        else:
            reference = load_file(self.root / filename, device="cpu")
        with snapshot.for_export(self):
            actual = self.network.get_state_dict(dtype=torch.float32)
        torch.testing.assert_close(actual, {k: v.float() for k, v in reference.items()}, rtol=0, atol=0)
        self._event("restored", checkpoint=self._parent, adam_states=len(saved["state"]),
                    tensors=len(reference))

    def _count_update(self, *args):
        self._updates += 1

    def _event(self, kind, **values):
        if self.main:
            record = dict(event=kind, step=self.step_num, run=self._run_id, job=self.job_id, **values)
            with (self.root / "training-events.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")

    def hook_train_loop(self, batch):
        row = super().hook_train_loop(batch)
        if self.multi:
            sharding.reduce_losses(self, row)
        self._loss = float(row["loss"])
        if not math.isfinite(self._loss):
            raise FloatingPointError("Non-finite training loss")
        return row

    def maybe_stop(self):
        # Native checks also run inside main-only save/status callbacks.
        # Never issue a rank-local stop during a distributed collective.
        # Consume stop together with a possible save request in end_step_hook.
        return

    def _requests(self):
        self._event("update", loss=self._loss, parent=self._parent)
        self.update_step()
        flags = (0, 0, 0, 0)
        if self.is_ui_trainer:
            with sqlite3.connect(self.sqlite_db_path, timeout=15) as conn:
                flags = conn.execute("SELECT save_now,sample_now,stop,return_to_queue FROM Job WHERE id=?",
                                     (self.job_id,)).fetchone()
            if flags is None:
                raise RuntimeError("Missing UI job")
        return flags

    def _ack(self, field):
        if self.main and self.is_ui_trainer:
            if field not in ("save_now", "sample_now"):
                raise ValueError(field)
            with sqlite3.connect(self.sqlite_db_path, timeout=15) as conn:
                conn.execute(f"UPDATE Job SET {field}=0 WHERE id=?", (self.job_id,))

    def end_step_hook(self):
        if self._updates != self.step_num:
            raise RuntimeError("Expected one optimizer update per step, refusing a mislabeled snapshot")
        save, preview, stop, requeue = sharding.on_main(self.accelerator, self._requests, 4)
        step = self.step_num
        final = step == self.train_config.steps
        if save or final or (self._save_every and step % self._save_every == 0):
            self._snapshot = sharding.Snapshot.gather(self)
            try:
                def publish():
                    self.save(None if final else step)
                    if save:
                        self._ack("save_now")
                sharding.on_main(self.accelerator, publish)
            finally:
                self._snapshot = None
            self._finalized = final
        periodic = (self._sample_every and step >= self.sample_config.sample_start_step
                    and step % self._sample_every == 0)
        if preview and self.train_config.disable_sampling:
            def reject_preview():
                self._event("preview_rejected", reason="train.disable_sampling is true")
                self._ack("sample_now")
            sharding.on_main(self.accelerator, reject_preview)
        if not self.train_config.disable_sampling and (preview or periodic):
            self.sample(step)
            self.ensure_params_requires_grad()
            if preview:
                sharding.on_main(self.accelerator, lambda: self._ack("sample_now"))
        if stop or requeue:
            self.is_stopping = True
            self.accelerator.wait_for_everyone()
            self.thread_pool.shutdown(wait=True)

            def acknowledge_stop():
                status = "stopped" if stop else "queued"
                with sqlite3.connect(self.sqlite_db_path, timeout=15) as conn:
                    conn.execute("UPDATE Job SET status=?,info=?,step=? WHERE id=?",
                                 (status, "Stopped at update boundary", step, self.job_id))
                self._event(status)

            sharding.on_main(self.accelerator, acknowledge_stop)
            raise RequestedStop()

    def sample(self, step=None, is_first=False):
        if not is_first and step == self._sampled and self._finalized:
            return
        result = super().sample(step, is_first)
        sharding.on_main(self.accelerator, lambda: self._event("preview", first=is_first))
        self._sampled = step
        return result

    def save(self, step=None):
        if not self.main or (step is None and self._finalized):
            return
        if self._snapshot is None or self._snapshot.step != self.step_num:
            raise RuntimeError("Missing synchronized checkpoint")
        self._file_step = step
        with self._snapshot.for_export(self):
            return super().save(step)

    def post_save_hook(self, save_path):
        super().post_save_hook(save_path)
        base = self.job.name + ("_LoRA" if self.named_lora else "")
        if self._file_step is not None:
            base += f"_{self._file_step:09d}"
        files = [self.root / (base + ".safetensors")]
        if self.arch in profiles.DUAL and self.network_config.split_multistage_loras:
            files = [self.root / f"{base}_{noise}_noise.safetensors" for noise in ("high", "low")
                     if getattr(self.sd, f"train_{noise}_noise")]
        path = checkpoints.publish(
            files, self._snapshot.optimizer, self.step_num, arch=self.model_config.arch,
            names=self._names, optimizer=self._optimizer_name, parent=self._parent,
        )
        if self._resume:
            (self.root / ".resume.json").unlink(missing_ok=True)
        self._event("checkpoint", checkpoint=path.name)
        print(f"Verified LoRA checkpoint: {path}", flush=True)
