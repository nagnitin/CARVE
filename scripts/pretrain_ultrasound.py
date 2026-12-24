"""Self-supervised masked reconstruction on training rasters only."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_interfaces import indices
from src.consensus import DEPTH, encoder, reconstruct


def patches(frames):
    n, h, w = frames.shape
    start = torch.randint(0, h - DEPTH + 1, (n, 1))
    rows = start + torch.arange(DEPTH)
    x = frames.gather(1, rows[:, :, None].expand(-1, -1, w)).float() / 255.0
    if torch.rand(()) < 0.5:
        x = x.flip(2)
    mask = torch.rand(n, DEPTH // 4, w // 8) < 0.4
    return x, mask.repeat_interleave(4, 1).repeat_interleave(8, 2)


def split_digest(cases):
    return hashlib.sha256(json.dumps(cases).encode()).hexdigest()


def pretrain(args):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    meta = json.loads((args.cache / "index.json").read_text())
    rows = meta["rows"]
    ids = indices(rows, "train")
    images = torch.from_numpy(np.load(args.cache / "image.npy", mmap_mode="r")[ids])
    model = nn.Sequential(encoder(), nn.Conv1d(40, DEPTH, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.0002)
    args.out.mkdir(parents=True, exist_ok=False)
    for epoch in range(1, args.epochs + 1):
        losses = []
        for ids_batch in torch.randperm(len(images)).split(32):
            x, mask = patches(images[ids_batch])
            loss = reconstruct(model, x, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        scheduler.step()
        record = {"epoch": epoch, "masked_mae": float(torch.stack(losses).mean())}
        print(record, flush=True)
        with (args.out / "epochs.jsonl").open("a") as f:
            print(json.dumps(record), file=f)
    torch.save(
        {
            "encoder": model[0].state_dict(),
            "archive": meta["archive"],
            "epochs": args.epochs,
            "split": split_digest([rows[i]["case"] for i in ids]),
        },
        args.out / "encoder.pt",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=12)
    for k in ("cache", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    pretrain(p.parse_args())
