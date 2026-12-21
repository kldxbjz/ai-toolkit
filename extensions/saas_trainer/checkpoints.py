"""Portable, immutable LoRA + optimizer archives. No toolkit imports required."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4


def file_info(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def weight_step(weights):
    import torch
    from safetensors import safe_open

    with safe_open(str(weights), framework="pt", device="cpu") as f:
        if not f.keys():
            raise ValueError("Empty LoRA")
        for key in f.keys():
            if not torch.isfinite(f.get_tensor(key)).all():
                raise ValueError(f"Non-finite LoRA tensor: {key}")
        return int(json.loads(f.metadata()["training_info"])["step"])


def validate_state(state):
    import torch

    if not state["state"] or not state["param_groups"]:
        raise ValueError("Empty optimizer state")
    for entry in state["state"].values():
        for tensor in entry.values():
            if isinstance(tensor, torch.Tensor):
                if tensor.device.type != "cpu" or hasattr(tensor, "device_mesh"):
                    raise ValueError("Collect optimizer tensors on CPU before publishing")
                if not torch.isfinite(tensor).all():
                    raise ValueError("Non-finite optimizer state")


def publish(weights, state, step, *, arch, names, optimizer, parent=None):
    import torch

    parts = [weights] if isinstance(weights, Path) else list(weights)
    if not parts or len(parts) > 2:
        raise ValueError("Expected LoRA output or a high/low-noise pair")
    root = parts[0].parent / ".runner-checkpoints"
    root.mkdir(exist_ok=True)
    cid = f"step-{step:09d}-{uuid4().hex}"
    validate_state(state)
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=root) as staging:
        snapshot = Path(staging) / "snapshot"
        snapshot.mkdir()
        for part in parts:
            lora = snapshot / part.name
            shutil.copyfile(part, lora)
            if weight_step(lora) != step:
                raise ValueError("LoRA step does not match the optimizer snapshot")
        opt = snapshot / "optimizer.pt"
        torch.save(state, opt)
        verify = torch.load(opt, map_location="cpu", weights_only=True)
        torch.testing.assert_close(verify["state"], state["state"], rtol=0, atol=0)
        files = {p.name: file_info(p) for p in sorted(snapshot.iterdir())}
        manifest = dict(checkpoint_id=cid, step=step, arch=arch, optimizer=optimizer,
                        names=names, parent=parent, files=files)
        (snapshot / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        snapshot.rename(root / cid)
    return root / cid


def verify_checkpoint(archive, manifest=None):
    archive = Path(archive)
    if manifest is None:
        manifest = json.loads((archive / "manifest.json").read_text())
    files = manifest["files"]
    weights = [n for n in files if Path(n).name == n and n.endswith(".safetensors")]
    pair = (len(weights) == 2 and any(n.endswith("_high_noise.safetensors")
            and n.replace("_high_noise.safetensors", "_low_noise.safetensors") in weights
            for n in weights))
    if (len(weights) != 1 and not pair) or set(files) != {"optimizer.pt", *weights}:
        raise ValueError("Expected LoRA output and optimizer.pt")
    for name, expected in files.items():
        if (archive / name).is_symlink() or file_info(archive / name) != expected:
            raise ValueError(f"Checkpoint integrity check failed for {name}")
    if any(weight_step(archive / name) != manifest["step"] for name in weights):
        raise ValueError("Unexpected LoRA step")
    return manifest


def restore_checkpoint(archive, destination):
    """Stage into a fresh job directory. Never silently pick the most recent version."""
    archive, destination = Path(archive), Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(f"Choose a fresh save root: {destination}")
    manifest = verify_checkpoint(archive)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        restored = Path(staging) / "restore"
        restored.mkdir()
        for name in manifest["files"]:
            shutil.copyfile(archive / name, restored / name)
        verify_checkpoint(restored, manifest)
        (restored / ".resume.json").write_text(json.dumps(manifest, indent=2) + "\n")
        restored.rename(destination)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Restore a selected LoRA checkpoint before run.py")
    parser.add_argument("archive", type=Path)
    parser.add_argument("--into", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(restore_checkpoint(args.archive, args.into), indent=2))
