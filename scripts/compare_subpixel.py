"""Run both frozen refinement heads on identical native grids and A1 references."""

import argparse
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from scripts.compare_interfaces import aggregate
from scripts.prepare_full import read
from scripts.score_full import overlap
from scripts.train_interfaces import indices
from src.engine import write_csv
from src.interfaces import rasterize
from src.observers import load_reader, predict_offsets, refine
from src.subpixel import load_model, offsets


def a1(z, prefix, w):
    curves = []
    for side in ("LI", "MA"):
        line = np.loadtxt(io.BytesIO(z.read(prefix + "-" + side + ".txt")))
        if line[0, 0] > line[-1, 0]:
            line = line[::-1]
        curves.append(np.interp(np.arange(w), *line.T, left=np.nan, right=np.nan))
    return np.stack(curves)


def distribution(pairs, names=("control", "subpixel")):
    """Describe the target at the same participant level as mean Dice."""
    grouped = {}
    for row in pairs:
        grouped.setdefault(row["subject"], []).append([row["previous_dice"], row["refined_dice"]])
    scores = np.stack([np.mean(sides, axis=0) for sides in grouped.values()])
    report = []
    for name, values in zip(names, scores.T, strict=True):
        report.append(
            {
                "model": name,
                "subjects": len(values),
                "above_90": int((values > 0.90).sum()),
                "p10": np.quantile(values, 0.1),
                "median": np.median(values),
                "p90": np.quantile(values, 0.9),
            }
        )
    return report


def compare(args):
    torch.set_num_threads(4)
    meta = json.loads((args.cache / "index.json").read_text())
    if (
        meta != json.loads((args.observers / "index.json").read_text())
        or meta["archive"] != digest(args.archive)
        or meta["origin"] != 0
    ):
        raise ValueError("Mismatched cohorts or origin")
    rows = meta["rows"]
    ids = indices(rows, "test")
    base = np.load(args.cache / "baseline.npy")[ids]
    if not np.array_equal(base, np.load(args.observers / "baseline.npy")[ids]):
        raise ValueError("Unmatched initial curves")
    results = {}
    run = {"archive": meta["archive"], "interfaces": meta["baseline_sha256"]}
    native = args.native_control
    control_source = args.cache / "strips.npy" if native else args.observers / "inputs.npy"
    for name, path, source in [
        ("previous", args.control, control_source),
        ("refined", args.checkpoint, args.cache / "strips.npy"),
    ]:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if (
            ck["archive"] != meta["archive"]
            or ck["baseline"] != meta["baseline_sha256"]
            or ck["origin"] != 0
            or ck.get("multi", False)
        ):
            raise ValueError("Expected matched A1 checkpoints")
        x = torch.from_numpy(np.load(source, mmap_mode="r")[ids])
        if name == "previous" and not native:
            pred = predict_offsets(load_reader(ck), x)
        else:
            pred = offsets(load_model(ck), x)
            if name == "refined" and native and ck.get("geometry_from") != run["previous"]:
                raise ValueError("Control does not match fine-tuning source")
            run.update(epoch=ck["epoch"], settings=ck["settings"], validation=ck["validation"])
        results[name] = pred, ck["settings"]
        run[name] = digest(path)
    pairs = []
    with ZipFile(args.archive) as z:
        for j, i in enumerate(ids):
            row = rows[i]
            case = row["case"]
            _, mask, sp = read(z, meta["root"], case, 0)
            h, w = mask.shape
            truth = a1(z, meta["root"] + "SEGMENTATIONS/Manual-A1/" + case, w)
            valid = np.isfinite(truth).all(0)
            pair = {"subject": row["subject"], "case": case}
            for name, (pred, settings) in results.items():
                edges = refine(base[j, :, :w], pred[j, :, :w], sp, **settings)
                scores = overlap(rasterize(edges, h), mask)
                errors = edges[:, valid] - truth[:, valid]
                scores["li_mae_px"], scores["ma_mae_px"] = np.abs(errors).mean(1)
                scores["thickness_mae_mm"] = np.abs(errors[1] - errors[0]).mean() * sp
                pair.update({name + "_" + k: v for k, v in scores.items()})
            pairs.append(pair)
    summary = aggregate(
        pairs,
        metrics=(
            "dice",
            "iou",
            "precision",
            "recall",
            "area_ratio",
            "li_mae_px",
            "ma_mae_px",
            "thickness_mae_mm",
        ),
    )
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "per_scan.csv", pairs)
    write_csv(args.out / "summary.csv", summary)
    names = ("subpixel", "geometry") if native else ("control", "subpixel")
    write_csv(args.out / "distribution.csv", distribution(pairs, names))
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(summary[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--control", type=Path, default=Path("models/observer_control.pt"))
    p.add_argument(
        "--native-control",
        action="store_true",
        help="Compare geometry fine-tuning to its native source",
    )
    for key in ("cache", "observers", "checkpoint", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    compare(p.parse_args())
