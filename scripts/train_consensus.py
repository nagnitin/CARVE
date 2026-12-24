"""Train calibrated residuals using individual and consensus traces."""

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
from scripts.pretrain_ultrasound import split_digest
from scripts.select_observers import score
from scripts.train_interfaces import indices
from src.consensus import DEPTH, ConsensusNet, consensus, estimates, objective


def augment(x, a, b, u):
    if torch.rand(()) < 0.5:
        x, a, b, u = [v.flip(-1) for v in (x, a, b, u)]
    n, _, w = x.shape
    dy = torch.randint(-2, 3, (n, 1, 1))
    dw = (torch.rand(n, 1, 1) - 0.5) * 0.25
    fixed = torch.rand(n) < 0.5
    dy[fixed] = 0
    dw[fixed] = 0
    index = (torch.arange(DEPTH)[None, :, None] + dy).clamp(0, DEPTH - 1)
    x[:, :DEPTH] = x[:, :DEPTH].gather(1, index.expand(-1, -1, w)) * (
        0.93 + 0.14 * torch.rand(n, 1, 1)
    )
    old = x[:, DEPTH : DEPTH + 1].clone()
    x[:, DEPTH : DEPTH + 1] *= dw.exp()
    change = (x[:, DEPTH : DEPTH + 1] - old) * 0.5
    delta = dy * x[:, DEPTH + 1 : DEPTH + 2] + torch.cat([-change, change], 1)
    return x, a - delta, b - delta, u


def train(args):
    torch.set_num_threads(5)
    torch.manual_seed(42)
    meta = json.loads((args.cache / "index.json").read_text())
    rows = meta["rows"]
    tr, va = indices(rows, "train"), indices(rows, "val")
    data = np.load(args.cache / "x.npy", mmap_mode="r")
    x = torch.from_numpy(data[tr])
    val = torch.from_numpy(data[va])
    labels = torch.from_numpy(np.load(args.cache / "targets.npy")[tr])
    mean, u = consensus(labels)
    primary = labels[:, 0]
    if not torch.isfinite(primary).all(1).any(1).all():
        raise ValueError("Missing primary annotations")
    base = np.load(args.cache / "base.npy")[va]
    refs = np.load(args.cache / "refs.npy")[va]
    valrows = [rows[i] for i in va]
    model = ConsensusNet()
    source = None
    if args.encoder:
        ssl = torch.load(args.encoder, map_location="cpu", weights_only=True)
        if ssl["archive"] != meta["archive"] or ssl["split"] != split_digest(
            [rows[i]["case"] for i in tr]
        ):
            raise ValueError("Pretraining split mismatch")
        model.encoder.load_state_dict(ssl["encoder"])
        source = digest(args.encoder)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.96), use_buffers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.00005)
    args.out.mkdir(parents=True, exist_ok=False)
    best = -1
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        losses = []
        model.train()
        for ids in torch.randperm(len(x)).split(24):
            z, a, b, d = augment(x[ids], primary[ids], mean[ids], u[ids])
            opt.zero_grad(set_to_none=True)
            cost = objective(model(z), a, b, d, z[:, DEPTH], args.single)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            ema.update_parameters(model)
            losses.append(cost.detach())
        scheduler.step()
        pred = estimates(ema.module, val)
        dice = score({"weight": 0.5, "sigma": 6, "scale": 1.0}, base, pred, valrows, refs)
        record = {
            "epoch": epoch,
            "loss": float(torch.stack(losses).mean()),
            "val_dice": dice,
            "seconds": round(time.monotonic() - start, 2),
        }
        print(record, flush=True)
        with (args.out / "epochs.jsonl").open("a") as f:
            print(json.dumps(record), file=f)
        if dice > best:
            best = dice
            torch.save(
                {
                    "model": ema.module.state_dict(),
                    "epoch": epoch,
                    "archive": meta["archive"],
                    "pyramid": meta["pyramid"],
                    "encoder": source,
                    "single": args.single,
                },
                args.out / "best.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--single", action="store_true")
    p.add_argument("--encoder", type=Path)
    p.add_argument("--epochs", type=int, default=12)
    for k in ("cache", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    train(p.parse_args())
