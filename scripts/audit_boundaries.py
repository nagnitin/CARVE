"""Diagnose the frozen baseline independently from training and selection."""

import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from scripts.compare_subpixel import a1
from scripts.train_interfaces import counts, indices
from src.engine import write_csv
from src.observers import READERS, annotations, refine
from src.subpixel import RADIUS, load_model, offsets


def measure(a, b, spacing):
    """Compute native strip Dice and geometry on the intersection of traced domains."""
    v = np.isfinite(a).all(0) & np.isfinite(b).all(0)
    if not v.any():
        return None
    a, b = a[:, v], b[:, v]
    tp, p, t = counts(a, np.stack([np.ceil(b[0]), np.floor(b[1])]))
    if p + t == 0:
        return None
    err = a - b
    change = err[1] - err[0]
    return {
        "dice": 2 * tp / (p + t),
        "columns": int(v.sum()),
        "center_px": np.abs(err.mean(0)).mean(),
        "width_error_px": np.abs(change).mean(),
        "width_bias_px": change.mean(),
        "reference_px": (b[1] - b[0]).mean(),
        "thickness_mae_mm": np.abs(change).mean() * spacing,
    }


def agreement(name, items):
    groups = {}
    for subject, values in items:
        groups.setdefault(subject, []).append([values["dice"], values["thickness_mae_mm"]])
    scores = np.stack([np.mean(group, axis=0) for group in groups.values()])
    dice = scores[:, 0]
    draws = np.random.default_rng(42).integers(len(scores), size=(5000, len(scores)))
    lo, hi = np.quantile(dice[draws].mean(1), [0.025, 0.975])
    return {
        "pair": name,
        "scans": len(items),
        "subjects": len(groups),
        "dice": dice.mean(),
        "low95": lo,
        "high95": hi,
        "thickness_mae_mm": scores[:, 1].mean(),
    }


def audit(args):
    torch.set_num_threads(4)
    meta = json.loads((args.cache / "index.json").read_text())
    ck = torch.load(args.control, map_location="cpu", weights_only=True)
    if not (
        meta["archive"] == digest(args.archive) == ck["archive"]
        and ck["baseline"] == meta["baseline_sha256"]
        and meta["origin"] == 0
    ):
        raise ValueError("Incompatible inputs")
    ids = indices(meta["rows"], args.split)
    x = torch.from_numpy(np.load(args.cache / "strips.npy", mmap_mode="r")[ids])
    pred = offsets(load_model(ck), x)
    base = np.load(args.cache / "baseline.npy")[ids]
    scans = []
    comparisons = {"A1-repeat": (1, 0), "A1-A2": (2, 0), "A1-A3": (3, 0), "A2-A3": (3, 2)}
    items = {name: [] for name in comparisons}
    with ZipFile(args.archive) as z:
        for j, i in enumerate(ids):
            r = meta["rows"][i]
            w = r["shape"][1]
            sp = r["spacing"]
            edges = refine(base[j, :, :w], pred[j, :, :w], sp, **ck["settings"])
            readers = annotations(z, meta["root"], r, 0).astype(float)
            for k, reader in enumerate(READERS):
                if np.isfinite(readers[k]).any():
                    # Retain the original double precision when rounding to integer rows.
                    readers[k] = a1(
                        z, meta["root"] + "SEGMENTATIONS/" + reader + "/" + r["case"], w
                    )
            row = dict(case=r["case"], subject=r["subject"], **measure(edges, readers[0], sp))
            valid = np.isfinite(readers[0]).all(0)
            distance = np.abs(readers[0][:, valid] - np.rint(base[j, :, :w][:, valid]))
            row["both_outside_fraction"] = float((distance > RADIUS).all(0).mean())
            for name, (left, right) in comparisons.items():
                m = measure(readers[left], readers[right], sp)
                row[name] = m["dice"] if m else np.nan
                if m:
                    items[name].append((r["subject"], m))
            scans.append(row)
    scans.sort(key=lambda s: s["dice"])
    n = int(np.ceil(len(scans) * 0.1))
    summary = []
    for label, subset in [
        ("lowest_10", scans[:10]),
        ("bottom_decile", scans[:n]),
        ("remaining", scans[n:]),
    ]:
        group = {"group": label, "scans": len(subset)}
        for key in list(scans[0])[2:]:
            values = [s[key] for s in subset if np.isfinite(s[key])]
            group[key] = np.mean(values) if values else ""
            if key in comparisons:
                group[key + "_n"] = len(values)
        summary.append(group)
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "ranked_local.csv", scans)
    write_csv(args.out / "groups.csv", summary)
    write_csv(args.out / "agreement.csv", [agreement(k, v) for k, v in items.items() if v])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--control", type=Path, default=Path("models/subpixel.pt"))
    p.add_argument("--split", choices=["val", "test"], required=True)
    for k in ("cache", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    audit(p.parse_args())
