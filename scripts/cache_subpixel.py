"""Sample native raster strips around the frozen interface predictions."""

import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from scripts.prepare_full import read
from scripts.train_interfaces import indices
from src.subpixel import DEPTH, native_strip


def build(args):
    meta = json.loads((args.cache / "index.json").read_text())
    if digest(args.archive) != meta["archive"] or meta["origin"] != 0:
        raise ValueError("Wrong archive or origin")
    rows = meta["rows"]
    indices(rows, "train")
    base = np.load(args.cache / "baseline.npy")
    args.out.mkdir(parents=True, exist_ok=False)
    x = np.lib.format.open_memmap(
        args.out / "strips.npy", mode="w+", dtype="f", shape=(len(rows), 2 * DEPTH + 4, 800)
    )
    with ZipFile(args.archive) as z:
        for i, row in enumerate(rows):
            image, _, sp = read(z, meta["root"], row["case"], 0)
            w = image.shape[1]
            strip = native_strip(image, base[i, :, :w], sp)
            x[i, :, :w] = strip
            x[i, :, w:] = strip[:, -1:]
    x.flush()
    np.save(args.out / "baseline.npy", base)
    np.save(args.out / "targets.npy", np.load(args.cache / "targets.npy", mmap_mode="r")[:, 0])
    np.save(args.out / "val_native.npy", np.load(args.cache / "val_native.npy"))
    (args.out / "index.json").write_text(json.dumps(meta))
    print("Cached", len(rows), "scans")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    for key in ("cache", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    build(p.parse_args())
