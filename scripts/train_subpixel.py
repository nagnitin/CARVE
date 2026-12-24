"""Fit both stages at native width using A1 boundaries."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from scripts.select_observers import score
from scripts.train_interfaces import indices
from src.subpixel import DEPTH, SubpixelNet, geometry_loss, objective, offsets


def augment(x, y):
    n, _, w = x.shape
    if torch.rand(()) < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    # Move each anchor independently, retaining its exact fractional phase.
    delta = torch.randint(-2, 3, (n, 2))
    delta[torch.rand(n) < 0.4] = 0
    delta[x[:, -2].amin(1) + delta[:, 1] - delta[:, 0] < 1] = 0
    position = (torch.arange(DEPTH)[None, None, :] + delta[:, :, None]).clamp(0, DEPTH - 1)
    pixels = (
        x[:, :-4].reshape(n, 2, DEPTH, w).gather(2, position[:, :, :, None].expand(-1, -1, -1, w))
    )
    x[:, :-4] = pixels.flatten(1, 2) * (0.9 + 0.2 * torch.rand(n, 1, 1)) + 0.025 * torch.randn(
        n, 1, 1
    )
    x[:, -2] += (delta[:, 1] - delta[:, 0])[:, None]
    return x, y - delta[:, :, None]


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    meta = json.loads((args.cache / "index.json").read_text())
    rows = meta["rows"]
    tr, va = indices(rows, "train"), indices(rows, "val")
    data = np.load(args.cache / "strips.npy", mmap_mode="r")
    x = torch.from_numpy(data[tr])
    y = torch.from_numpy(np.load(args.cache / "targets.npy")[tr]) / x[:, -1:]
    if not torch.isfinite(y).all(1).any(1).all():
        raise ValueError("Missing training labels")
    val = torch.from_numpy(data[va])
    base = np.load(args.cache / "baseline.npy")[va]
    refs = np.load(args.cache / "val_native.npy")
    valrows = [rows[i] for i in va]
    args.out.mkdir(parents=True, exist_ok=False)
    model = SubpixelNet()
    source = {}
    if args.geometry_from:
        previous = torch.load(args.geometry_from, map_location="cpu", weights_only=True)
        if (
            previous["archive"] != meta["archive"]
            or previous["baseline"] != meta["baseline_sha256"]
        ):
            raise ValueError("Incompatible initialization")
        model.load_state_dict(previous["model"])
        source["geometry_from"] = digest(args.geometry_from)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.96), use_buffers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00045 if source else 0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.00006)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        losses = []
        for ids in torch.randperm(len(x)).split(16):
            a, b = augment(x[ids], y[ids])
            opt.zero_grad(set_to_none=True)
            predictions = model(a)
            loss = objective(predictions, b, a[:, -2])
            if source:
                loss = 0.10 * loss + 5 * geometry_loss(predictions, b, a[:, -2])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            ema.update_parameters(model)
            losses.append(loss.detach())
        schedule.step()
        pred = offsets(ema.module, val)
        dice = score({"weight": 1.0, "sigma": 7, "scale": 1.0}, base, pred, valrows, refs)
        rec = {
            "epoch": epoch,
            "loss": float(torch.stack(losses).mean()),
            "val_dice": dice,
            "seconds": round(time.monotonic() - start, 2),
        }
        print(json.dumps(rec), flush=True)
        with (args.out / "epochs.jsonl").open("a") as f:
            print(json.dumps(rec), file=f)
        if dice > best:
            best = dice
            torch.save(
                {
                    "model": ema.module.state_dict(),
                    **source,
                    "epoch": epoch,
                    "epochs": args.epochs,
                    "seed": args.seed,
                    "baseline": meta["baseline_sha256"],
                    "archive": meta["archive"],
                    "origin": meta["origin"],
                },
                args.out / "best.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--geometry-from", type=Path, help="Fine-tune a native checkpoint with geometry supervision"
    )
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--threads", type=int, default=5)
    train(p.parse_args())
