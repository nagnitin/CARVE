"""Lock correction strength and consensus fraction using A1 validation Dice."""

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.select_observers import score
from scripts.train_interfaces import indices
from src.consensus import ConsensusNet, blend, estimates


def select(args):
    torch.set_num_threads(4)
    meta = json.loads((args.cache / "index.json").read_text())
    ids = indices(meta["rows"], "val")
    rows = [meta["rows"][i] for i in ids]
    x, base, refs = [
        np.load(args.cache / (key + ".npy"), mmap_mode="r")[ids] for key in ("x", "base", "refs")
    ]
    ck = torch.load(args.model, map_location="cpu", weights_only=True)
    if ck["archive"] != meta["archive"] or ck["pyramid"] != meta["pyramid"]:
        raise ValueError("Wrong archive or recovery model")
    model = ConsensusNet()
    model.load_state_dict(ck["model"])
    pred = estimates(model, torch.from_numpy(x))
    trials = []
    for mix in [0.0] if ck["single"] else [0.0, 0.15, 0.35, 0.65, 1.0]:
        correction = blend(pred, mix)
        for weight, sigma, scale in product(
            (0.125, 0.25, 0.5, 0.75, 1.0), (0, 6, 12), (0.98, 1.0, 1.02)
        ):
            params = {"weight": weight, "sigma": sigma, "scale": scale}
            trials.append(
                {
                    "mix": mix,
                    "settings": params,
                    "dice": score(params, base, correction, rows, refs),
                }
            )
    best = max(trials, key=lambda r: r["dice"])
    ck.update(mix=best["mix"], settings=best["settings"], validation=best["dice"])
    report = {"best": best, "trials": trials}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.save(ck, args.out / "consensus.pt")
    print(best)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "model", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    select(p.parse_args())
