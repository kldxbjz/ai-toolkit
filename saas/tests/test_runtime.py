"""CPU contract tests. Run from the AI Toolkit checkout with its Python environment."""
import inspect
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from safetensors.torch import save_file

from extensions.saas_trainer import checkpoints, npu, profiles, sharding, tiles
from saas.control import control
from saas.verify import verify


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.weights = self.root / "demo.safetensors"
        self.tensor = torch.ones(2, 3)
        self.opt = torch.optim.AdamW([self.tensor.requires_grad_()])
        self.tensor.sum().backward()
        self.opt.step()
        self.save(self.weights)

    def save(self, path, step=1):
        save_file({"a": self.tensor.detach()}, path,
                  metadata={"training_info": json.dumps({"step": step})})

    def publish(self, weights=None):
        return checkpoints.publish(weights or self.weights, self.opt.state_dict(), 1,
                                   arch="sd1", optimizer="AdamW", names=["a"])

    def test_selected_archive_and_integrity(self):
        first = self.publish()
        self.save(self.weights, 2)
        second = checkpoints.publish(self.weights, self.opt.state_dict(), 2, arch="sd1",
                                     optimizer="AdamW", names=["a"])
        self.assertNotEqual(first, second)
        dest = self.root / "restored"
        meta = checkpoints.restore_checkpoint(first, dest)
        self.assertEqual(meta["step"], 1)
        self.assertEqual(meta, json.loads((dest / ".resume.json").read_text()))
        with self.assertRaises(FileExistsError):
            checkpoints.restore_checkpoint(second, dest)
        (first / "optimizer.pt").write_bytes(b"partial")
        with self.assertRaisesRegex(ValueError, "integrity"):
            checkpoints.restore_checkpoint(first, self.root / "bad")
        self.assertFalse((self.root / "bad").exists())

    def test_run_audit(self):
        first = self.publish()
        log = self.root / "training-events.jsonl"
        events = [dict(event="update", step=1, loss=0.4),
                  dict(event="checkpoint", step=1, checkpoint=first.name)]
        log.write_text("".join(json.dumps(e) + "\n" for e in events))
        self.assertEqual(verify(self.root)["archives"][0]["optimizer_states"], 1)
        with self.assertRaisesRegex(ValueError, "No active"):
            verify(self.root, require_vsa=True)
        with log.open("a") as f:
            f.write(json.dumps(dict(event="update", step=3, loss=0.1)) + "\n")
        with self.assertRaisesRegex(ValueError, "Missing updates"):
            verify(self.root)

    def test_split_weights(self):
        parts = [self.root / f"demo_{part}_noise.safetensors" for part in ("high", "low")]
        for part in parts:
            self.save(part)
        published = self.publish(parts)
        self.assertEqual(len(checkpoints.verify_checkpoint(published)["files"]), 3)
        (published / parts[0].name).unlink()
        with self.assertRaises(FileNotFoundError):
            checkpoints.verify_checkpoint(published)

    def test_reject_invalid_paths(self):
        with self.assertRaisesRegex(ValueError, "Expected LoRA"):
            checkpoints.verify_checkpoint(self.root, {"files": {"../demo.safetensors": {}, "optimizer.pt": {}}})

    def test_failed_publish_does_not_replace_good_archive(self):
        good = self.publish()
        self.save(self.weights, 2)
        with self.assertRaisesRegex(ValueError, "step"):
            self.publish()
        self.save(self.weights)
        self.opt.state[self.tensor]["exp_avg"][0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.publish()
        self.assertEqual(list(good.parent.iterdir()), [good])
        checkpoints.verify_checkpoint(good)

    def test_export_hooks_are_removed_after_exception(self):
        module = torch.nn.Linear(3, 2)
        t = SimpleNamespace(network=module, optimizer=self.opt, step_num=1)
        snap = sharding.Snapshot.gather(t)
        before = module.weight.clone()
        with torch.no_grad():
            module.weight.zero_()
        with self.assertRaisesRegex(RuntimeError, "test"):
            with snap.for_export(t):
                torch.testing.assert_close(module.state_dict()["weight"], before)
                raise RuntimeError("test")
        self.assertEqual(module.state_dict()["weight"].sum().item(), 0)

    def test_control_isolation(self):
        db = self.root / "job.db"
        control(db, "demo", "init")
        with self.assertRaises(FileExistsError):
            control(db, "demo", "init")
        with self.assertRaises(ValueError):
            control(db, "other", "save-stop")
        self.assertEqual(control(db, "demo", "status")["stop"], 0)
        row = control(db, "demo", "save-stop")
        self.assertEqual([row["save_now"], row["stop"]], [1, 1])
        with sqlite3.connect(db) as conn:
            conn.execute("UPDATE Job SET status='completed'")
        with self.assertRaises(ValueError):
            control(db, "demo", "preview")


class ModelTests(unittest.TestCase):
    def test_vision_pack_and_gradient(self):
        # [B,T,grid_h,grid_w,merge_h,merge_w,C,time_patch,patch_h,patch_w]
        for b, t, h, w in [(2, 1, 3, 5), (1, 2, 1, 2)]:
            x = torch.randn(b, t, h, w, 2, 2, 3, 2, 4, 4, requires_grad=True)
            shape = (b, -1, 96)
            expected = x.reshape(*shape)
            result = npu.pack_patches(x, shape)
            torch.testing.assert_close(result, expected)
            grad = torch.randn_like(result)
            torch.testing.assert_close(torch.autograd.grad(result, x, grad)[0],
                                       torch.autograd.grad(expected, x, grad)[0])

    def test_complex_ops(self):
        x = torch.randn(8, 32, dtype=torch.complex64)
        for idx in (torch.tensor([3, 0, -1]), torch.tensor([[1, 1], [-2, 3]])):
            torch.testing.assert_close(npu.complex_rows(x, idx), x[idx])
        x = x.unsqueeze(0)
        idx = torch.randint(8, size=(1, 4, 32))
        torch.testing.assert_close(npu.complex_gather(x, idx), x.gather(1, idx))

    def test_sparse_attention_forward_and_backward(self):
        torch.manual_seed(42)
        q, k, v = tensors = [torch.randn(2, 16, 2, 8, requires_grad=True) for _ in range(3)]
        mask = torch.eye(4, dtype=torch.bool).expand(2, 2, 4, 4).clone()
        mask[..., 0, :] = True
        mask[..., 0] = True
        live = torch.ones(2, 16, dtype=torch.bool)
        live[0, -2:] = False
        full = mask.repeat_interleave(4, -1).repeat_interleave(4, -2) & live[:, None, None, :]
        expected = torch.nn.functional.scaled_dot_product_attention(
            *(x.transpose(1, 2) for x in tensors), attn_mask=full, scale=0.25).transpose(1, 2)
        actual = tiles.selected_tiles(q, k, v, mask, live, 1, 1, 4, 0.25, chunk=3)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), tensors),
                                   torch.autograd.grad(expected.sum(), tensors))

    def test_ace_encoder_returns_to_cpu_before_sharding(self):
        class CachedEncoder:
            def to(self, target):
                self.device = target

        for arch in ("ace_step_15", "ace_step_15_xl", "anima"):
            with self.subTest(arch=arch):
                encoder = CachedEncoder()
                encoder.to("npu")
                trainer = SimpleNamespace(
                    arch=arch, accelerator=SimpleNamespace(device="npu"),
                    sd=SimpleNamespace(unet=SimpleNamespace(encoder=encoder)),
                )
                profiles.after_prompt_cache(trainer)
                self.assertEqual(encoder.device, "npu" if arch == "anima" else "cpu")

    def test_math_attention_covers_checkpoint_recomputation(self):
        from torch.nn.functional import scaled_dot_product_attention as sdpa
        from torch.utils.checkpoint import checkpoint
        from saas.forward import reference_attention

        class Attention(torch.nn.Module):
            def forward(self, q, k, v, mask):
                return sdpa(q, k, v, attn_mask=mask, enable_gqa=True)

        layer = Attention()
        q, k, v = [torch.randn(1, heads, 4, 8, requires_grad=True) for heads in (4, 2, 2)]
        mask = torch.tensor([[True, False, True, True]])
        expected = layer(q, k, v, mask)
        expected_grad = torch.autograd.grad(expected.square().sum(), (q, k, v))
        with reference_attention(layer, "flux3") as mode:
            actual = checkpoint(layer, q, k, v, mask, use_reentrant=False)
            actual_grad = torch.autograd.grad(actual.square().sum(), (q, k, v))
            self.assertGreaterEqual(mode.calls, 2)
            calls = mode.calls
            sdpa(q, q, q)
            self.assertEqual(calls, mode.calls)
        layer(q, k, v, mask)
        self.assertEqual(calls, mode.calls)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_grad, expected_grad)

    def test_reference_attention_splits_only_heads(self):
        from torch.utils.checkpoint import checkpoint
        from saas.forward import _by_head, _math

        # Exercise a remainder and nested activation checkpointing on CPU.
        q, k, v = [torch.randn(1, 7, n, 8, requires_grad=True) for n in (6, 5, 5)]
        def chunked(q, k, v):
            return _by_head(_math, q, k, v)

        expected = _math(q, k, v)
        actual = checkpoint(chunked, q, k, v, use_reentrant=False)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), (q, k, v)),
            torch.autograd.grad(expected.sum(), (q, k, v)))

    def test_math_attention_does_not_escape_on_error(self):
        from torch.nn.functional import scaled_dot_product_attention as sdpa
        from saas.forward import reference_attention

        class Attention(torch.nn.Module):
            def forward(self, x):
                return sdpa(x, x, x, dropout_p=0.1)

        layer = Attention()
        x = torch.randn(1, 1, 3, 4)
        with reference_attention(layer, "flux3") as mode:
            with self.assertRaisesRegex(ValueError, "zero dropout"):
                layer(x)
            sdpa(x, x, x)
            self.assertEqual(mode.calls, 1)
        self.assertFalse(layer._forward_hooks or layer._forward_pre_hooks)
        with self.assertRaisesRegex(ValueError, "No attention modules"):
            with reference_attention(torch.nn.Identity(), "flux3"):
                pass

    def test_prediction_root(self):
        class Model:
            def get_noise_prediction(self, x, batch=None):
                return self.unet[0](x) + batch

        instance = profiles.model_class(Model, "anima", "cpu")()
        instance.unet = torch.nn.Sequential(torch.nn.Linear(2, 2))
        instance.sharded_entry = instance.make_root()
        self.assertIn("batch", inspect.signature(instance.get_noise_prediction).parameters)
        order = []
        instance.sharded_entry.register_forward_pre_hook(lambda *a: order.append("root"))
        x = torch.rand(1, 2)
        torch.testing.assert_close(instance.get_noise_prediction(x, batch=x), instance.unet(x) + x)
        self.assertEqual(order, ["root"])
        self.assertIs(profiles.model_class(Model, "flux2", "cpu"), Model)

    def test_flux_processor(self):
        from diffusers.models.transformers.transformer_flux import FluxAttention, FluxAttnProcessor
        from extensions.saas_trainer.flux import FluxProcessor
        for cross in (False, True):
            layer = FluxAttention(32, heads=2, dim_head=16, added_kv_proj_dim=32 if cross else None)
            x = torch.randn(2, 8, 32, requires_grad=True)
            text = torch.randn(2, 5, 32) if cross else None
            expected = FluxAttnProcessor()(layer, x, text)
            actual = FluxProcessor("native")(layer, x, text)
            torch.testing.assert_close(actual, expected)
            loss = lambda out: (out[0] if cross else out).square().sum()
            torch.testing.assert_close(torch.autograd.grad(loss(actual), x),
                                       torch.autograd.grad(loss(expected), x))

    def test_block_detection(self):
        model = SimpleNamespace(unet=torch.nn.Module())
        model.unet.layers = torch.nn.ModuleList([torch.nn.Linear(3, 2)])
        self.assertEqual(sharding.wrap_blocks(model, ["layers"]), ["Linear"])
        with self.assertRaisesRegex(ValueError, "No block"):
            sharding.wrap_blocks(model)


if __name__ == "__main__":
    unittest.main()
