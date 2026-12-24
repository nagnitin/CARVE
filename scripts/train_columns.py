"""Train the column transformer from scratch. Never load test scans for fitting."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_interfaces import counts, indices
from src.columns import ColumnTransformer, loss, native_edges


def augment(x, y):
    if torch.rand(()) < 0.5:
        x, y = x.flip(2), y.flip(2)
    shift = int(torch.randint(-14, 15, ()))
    if shift:
        x = x.roll(shift, 1)
        x[:, slice(0, shift) if shift > 0 else slice(shift, None)] = 0
        y = y + shift
    gain, offset, gamma = torch.rand(3, len(x), 1, 1)
    x = x.pow(0.8 + 0.4 * gamma) * (0.8 + 0.4 * gain) + 0.1 * (offset - 0.5)
    return (x + 0.01 * torch.randn_like(x)).clamp(0, 1), y


@torch.inference_mode()
def predict(model, images):
    model.eval()
    return torch.cat([model(batch.float() / 255.0)[0] for batch in images.split(24)]).numpy()


def validate(edges, rows, refs):
    groups = {}
    for pair, row, ref in zip(edges, rows, refs, strict=True):
        shape = row["shape"]
        tp, p, t = counts(native_edges(pair, shape), ref[:, : shape[1]])
        groups.setdefault(row["subject"], []).append(2 * tp / (p + t))
    return float(np.mean([np.mean(a) for a in groups.values()]))


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    meta = json.loads((args.cache / "index.json").read_text())
    rows = meta["rows"]
    tr, va = indices(rows, "train"), indices(rows, "val")
    images = np.load(args.cache / "images.npy", mmap_mode="r")
    labels = np.load(args.cache / "labels.npy", mmap_mode="r")
    x, y, v = (
        torch.from_numpy(images[tr]),
        torch.from_numpy(labels[tr]),
        torch.from_numpy(images[va]),
    )
    refs = np.load(args.cache / "reference.npy", mmap_mode="r")[va]
    valrows = [rows[i] for i in va]
    model = ColumnTransformer()
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.98), use_buffers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    steps = (len(tr) + args.batch - 1) // args.batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        0.0015,
        epochs=args.epochs,
        steps_per_epoch=steps,
        pct_start=0.10,
        cycle_momentum=False,
        div_factor=5,
        final_div_factor=10,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        t = time.monotonic()
        model.train()
        losses = []
        for ids in torch.randperm(len(x)).split(args.batch):
            a, b = augment(x[ids].float() / 255.0, y[ids])
            opt.zero_grad(set_to_none=True)
            objective = loss(model(a), b, model.anchors)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            ema.update_parameters(model)
            losses.append(objective.detach())
        score = validate(predict(ema.module, v), valrows, refs)
        record = {
            "epoch": epoch,
            "loss": float(torch.stack(losses).mean()),
            "val_dice": score,
            "seconds": round(time.monotonic() - t, 2),
        }
        print(json.dumps(record), flush=True)
        with (args.out / "epochs.jsonl").open("a") as f:
            print(json.dumps(record), file=f)
        if score > best:
            best = score
            torch.save(
                {
                    "model": ema.module.state_dict(),
                    "epoch": epoch,
                    "seed": args.seed,
                    "archive": meta["archive"],
                    "batch": args.batch,
                    "epochs": args.epochs,
                    "val_dice": score,
                },
                args.out / "temp.pt",
            )
            (args.out / "temp.pt").replace(args.out / "best.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())
