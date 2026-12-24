"""Prepare a standalone CUBS training set directly from source rasters and LI/MA vertices."""

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from scripts.prepare_full import partition, read
from src.columns import BOTTOM, HEIGHT, STRIDE_X, TOP, WIDTH, prepare_image


def build(archive, out):
    out.mkdir(parents=True, exist_ok=False)
    records = []
    rejected = []
    seen = set()
    with ZipFile(archive) as z:
        (root,) = [
            s[: -len("readme-CUBS.txt")] for s in z.namelist() if s.endswith("readme-CUBS.txt")
        ]
        cases = sorted(
            Path(s).stem
            for s in z.namelist()
            if s.startswith(root + "IMAGES/") and s.endswith(".tiff")
        )
        split = partition(c[:-2] for c in cases)
        if len(split) != 1088 or cases != sorted(s + "_" + side for s in split for side in "LR"):
            raise ValueError("Require complete CUBS v1")
        images = np.lib.format.open_memmap(
            out / "images.npy", mode="w+", dtype="uint8", shape=(len(cases), BOTTOM - TOP, WIDTH)
        )
        target = np.full((len(cases), 2, WIDTH // STRIDE_X), np.nan, dtype="f")
        reference = np.full((len(cases), 2, 800), np.nan, dtype="f")
        for case in cases:
            try:
                image, mask, spacing = read(z, root, case, 0)
            except (KeyError, ValueError) as exc:
                rejected.append({"case": case, "reason": str(exc)})
                continue
            checksum = hashlib.sha256(image.tobytes()).digest()
            if checksum in seen:
                raise ValueError("Repeated raster")
            seen.add(checksum)
            h, w = image.shape
            i = len(records)
            images[i] = prepare_image(image)
            part = split[case[:-2]]
            if part != "test":
                xs = (np.arange(WIDTH // STRIDE_X) + 0.5) * STRIDE_X * w / WIDTH - 0.5
                for k, name in enumerate(("LI", "MA")):
                    path = root + "SEGMENTATIONS/Manual-A1/" + case + "-" + name + ".txt"
                    line = np.loadtxt(io.BytesIO(z.read(path)))
                    if line[0, 0] > line[-1, 0]:
                        line = line[::-1]
                    ys = np.interp(xs, *line.T, left=np.nan, right=np.nan)
                    target[i, k] = (ys + 0.5) * HEIGHT / h - 0.5 - TOP
                if not np.isfinite(target[i]).all(0).any():
                    raise ValueError("No shared annotated columns")
            if part == "val":
                valid = (mask >= 0).any(0)
                binary = mask == 1
                top = np.where(binary.any(0), binary.argmax(0), h)
                bottom = np.where(binary.any(0), h - 1 - binary[::-1].argmax(0), -1)
                reference[i, 0, :w] = np.where(valid, top, np.nan)
                reference[i, 1, :w] = np.where(valid, bottom, np.nan)
            records.append(
                {
                    "case": case,
                    "subject": case[:-2],
                    "shape": [h, w],
                    "split": part,
                    "spacing": spacing,
                }
            )
    images.flush()
    np.save(out / "labels.npy", target)
    np.save(out / "reference.npy", reference)
    meta = {"rows": records, "archive": digest(archive), "root": root, "excluded": rejected}
    (out / "index.json").write_text(json.dumps(meta))
    for part in ("train", "val", "test"):
        subset = [r for r in records if r["split"] == part]
        print(part, len(subset), len({r["subject"] for r in subset}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    build(a.archive, a.out)
