"""Run the complete pyramid recovery pipeline on a calibrated scan."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from scripts.prepare_full import resize
from scripts.select_interfaces import combine
from src.interfaces import boundaries, locate, locator, profiles, rasterize
from src.io import read_array
from src.observers import refine
from src.preprocess import normalize_image
from src.pyramid import Pyramid
from src.recovery import constrained_map, recover
from src.subpixel import load_model, native_strip, offsets


class Pipeline:
    def __init__(self, models, checkpoint):
        paths = [models / name for name in ("farwall.pt", "interfaces.pt", "geometry.pt")]
        self.hashes = {p.name: digest(p) for p in paths}
        self.bundle, self.geom = [
            torch.load(p, map_location="cpu", weights_only=True) for p in paths[1:]
        ]
        if (
            self.bundle["locator"] != self.hashes["farwall.pt"]
            or self.geom["baseline"] != self.hashes["interfaces.pt"]
            or self.geom["archive"] != checkpoint["config"]["archive"]
            or checkpoint.get("upstream", self.hashes) != self.hashes
        ):
            raise ValueError("Incompatible upstream models")
        self.base = locator(paths[0])
        self.fpn = Pyramid()
        self.fpn.load_state_dict(checkpoint["model"])
        self.fpn.eval().to(memory_format=torch.channels_last)
        self.head = load_model(self.geom)

    def branches(self, images, spacings):
        batch = np.stack(
            [np.rint(255 * resize(image)).clip(0, 255).astype("uint8") for image in images]
        )
        primary = locate(self.base, batch)
        proposal = locate(self.fpn, batch)
        paths = []
        features = []
        anchors = []
        for image, sp, a, b in zip(images, spacings, primary, proposal, strict=True):
            alt, path, support = constrained_map(a, b)
            paths.append((path, support))
            for prob in (a, alt):
                f, y = profiles(image, prob, sp)
                features.append(f)
                anchors.append(y)
        delta = combine(self.bundle, torch.from_numpy(np.stack(features)))
        curves = []
        strips = []
        max_width = max(800, max(image.shape[1] for image in images))
        for j, shift in enumerate(delta):
            image, sp = images[j // 2], spacings[j // 2]
            w = image.shape[1]
            e = boundaries(shift, anchors[j], sp, w).astype("f")
            curves.append(e)
            strip = native_strip(image, e, sp)
            strips.append(np.pad(strip, ((0, 0), (0, max_width - w)), mode="edge"))
        corrections = offsets(self.head, torch.from_numpy(np.stack(strips)))
        edges = [
            refine(e, p[:, : e.shape[1]], spacings[j // 2], **self.geom["settings"])
            for j, (e, p) in enumerate(zip(curves, corrections, strict=True))
        ]
        return [
            (edges[2 * j], edges[2 * j + 1], *info, len(images[j])) for j, info in enumerate(paths)
        ]


def predict(image, spacing, models, out):
    if image.ndim == 3 and image.shape[-1] == 3:
        image = image @ [0.299, 0.587, 0.114]
    if image.ndim != 2:
        raise ValueError("Expected grayscale or RGB")
    ck = torch.load(models / "pyramid.pt", map_location="cpu", weights_only=True)
    pipe = Pipeline(models, ck)
    pair = pipe.branches([normalize_image(image)], [spacing])[0]
    edges, trigger = recover(*pair, **ck["recovery"])
    mask = rasterize(edges, len(image))
    out.mkdir(parents=True, exist_ok=False)
    Image.fromarray(mask.astype("uint8") * 255).save(out / "mask.png")
    np.savetxt(
        out / "interfaces.csv",
        np.column_stack(
            [np.arange(mask.shape[1]), edges.T, (edges[1] - edges[0]) * spacing, trigger]
        ),
        delimiter=",",
        comments="",
        header="x_px,li_y_px,ma_y_px,thickness_mm,trigger",
        fmt=["%d", "%.7f", "%.7f", "%.7f", "%d"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--spacing", type=float, required=True)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    predict(read_array(a.image), a.spacing, a.models, a.out)
