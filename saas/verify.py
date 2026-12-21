"""Offline checks for a completed or gracefully stopped run of the example trainer."""
import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

from extensions.saas_trainer.checkpoints import validate_state, verify_checkpoint


def inspect_archive(folder, step, require_vsa=False):
    meta = verify_checkpoint(folder)
    if meta["step"] != step or meta["checkpoint_id"] != folder.name:
        raise ValueError("Event and manifest disagree")
    opt = torch.load(folder / "optimizer.pt", map_location="cpu", weights_only=True)
    validate_state(opt)
    names = meta["names"]
    ids = [key for group in opt["param_groups"] for key in group["params"]]
    if len(ids) != len(names) or len(set(ids)) != len(ids) or not set(opt["state"]) <= set(ids):
        raise ValueError("Inconsistent optimizer parameter IDs")
    active_gates = 0
    for key, name in zip(ids, names):
        state = opt["state"].get(key)
        if state is None:
            continue
        if meta["optimizer"] == "AdamW":
            if not 0 < int(state["step"]) <= step or state["exp_avg"].shape != state["exp_avg_sq"].shape:
                raise ValueError(f"Inconsistent AdamW state for {name}")
            if "gate_compress" in name and state["exp_avg"].count_nonzero() and state["exp_avg_sq"].count_nonzero():
                active_gates += 1
    if require_vsa and not active_gates:
        raise ValueError("No active VSA gate moments")
    tensors = 0
    for name in meta["files"]:
        if name.endswith(".safetensors"):
            with safe_open(str(folder / name), framework="pt", device="cpu") as f:
                tensors += len(f.keys())
    return dict(step=step, tensors=tensors, optimizer_states=len(opt["state"]), active_gates=active_gates)


def verify(root, require_vsa=False):
    rows = [json.loads(s) for s in (root / "training-events.jsonl").read_text().splitlines()]
    if not rows:
        raise ValueError("No training events")
    rows = [row for row in rows if row.get("run") == rows[-1].get("run")]
    updates = [r for r in rows if r["event"] == "update"]
    steps = [r["step"] for r in updates]
    if not steps or steps != list(range(steps[0], steps[-1] + 1)) or not all(math.isfinite(r["loss"]) for r in updates):
        raise ValueError("Missing updates or invalid loss")
    restored = [r["step"] for r in rows if r["event"] == "restored"]
    if restored and restored != [steps[0] - 1]:
        raise ValueError("Incorrect first update after restore")
    snapshots = []
    for event in rows:
        if event["event"] != "checkpoint":
            continue
        cid = event["checkpoint"]
        if Path(cid).name != cid or not cid.startswith("step-") or event["step"] not in steps:
            raise ValueError("Unexpected checkpoint event")
        snapshots.append(inspect_archive(root / ".runner-checkpoints" / cid, event["step"], require_vsa))
    if not snapshots:
        raise ValueError("No published checkpoints in this run")
    return dict(restored=restored, first=steps[0], last=steps[-1], updates=len(steps),
                previews=[r["step"] for r in rows if r["event"] == "preview"], archives=snapshots)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--require-vsa", action="store_true")
    args = cli.parse_args()
    print(json.dumps(verify(args.root, args.require_vsa), indent=2))
