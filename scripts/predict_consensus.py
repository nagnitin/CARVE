"""Predict A1-aligned contours, reader consensus and disagreement in one pass."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cache_profiles import digest
from scripts.predict_recovery import Pipeline
from src.consensus import ConsensusNet, blend, estimates, profiles
from src.interfaces import rasterize
from src.io import read_array
from src.observers import refine
from src.preprocess import normalize_image
from src.recovery import recover


class ConsensusPipeline:
    def __init__(self, models):
        pyramid = models / "pyramid.pt"
        self.ck = torch.load(models / "consensus.pt", map_location="cpu", weights_only=True)
        if self.ck["single"] or not self.ck["encoder"] or self.ck["pyramid"] != digest(pyramid):
            raise ValueError("Expected a pretrained consensus head and matching pyramid")
        self.control = torch.load(pyramid, map_location="cpu", weights_only=True)
        self.pipe = Pipeline(models, self.control)
        self.model = ConsensusNet()
        self.model.load_state_dict(self.ck["model"])

    def batch(self, images, spacings):
        pairs = self.pipe.branches(images, spacings)
        base = [recover(*p, **self.control["recovery"])[0] for p in pairs]
        strips = []
        width = max(800, max(image.shape[1] for image in images))
        for image, edges, sp in zip(images, base, spacings, strict=True):
            x = profiles(image, edges, sp)
            strips.append(np.pad(x, ((0, 0), (0, width - image.shape[1])), mode="edge"))
        pred = estimates(self.model, torch.from_numpy(np.stack(strips)))
        delta = blend(pred, self.ck["mix"])
        result = []
        for i, (old, sp) in enumerate(zip(base, spacings, strict=True)):
            w = old.shape[1]
            new = refine(old, delta[i, :, :w], sp, **self.ck["settings"])
            mean = refine(old, pred[i, 2:4, :w], sp, weight=1.0, sigma=0, scale=1.0)
            if not np.isfinite(new).all() or (new[1] <= new[0]).any():
                raise ValueError("Invalid boundaries")
            result.append((old, new, mean, pred[i, 4:, :w]))
        return result


def predict(image, spacing, models, out):
    if image.ndim == 3 and image.shape[-1] == 3:
        image = image @ [0.299, 0.587, 0.114]
    if image.ndim != 2:
        raise ValueError("Expected a grayscale or RGB scan")
    _, edges, mean, u = ConsensusPipeline(models).batch([normalize_image(image)], [spacing])[0]
    out.mkdir(parents=True, exist_ok=False)
    Image.fromarray(rasterize(edges, len(image)).astype("uint8") * 255).save(out / "mask.png")
    np.savetxt(
        out / "interfaces.csv",
        np.column_stack(
            [np.arange(image.shape[1]), edges.T, (edges[1] - edges[0]) * spacing, mean.T, u.T]
        ),
        delimiter=",",
        comments="",
        header="x_px,li_y_px,ma_y_px,thickness_mm,consensus_li_px,consensus_ma_px,li_disagreement_mm,ma_disagreement_mm",
        fmt=["%d"] + ["%.7f"] * 7,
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
