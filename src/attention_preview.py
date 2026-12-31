"""Read-only inference on the selected training scan, independent of annotations."""
import base64
import hashlib
import io
from functools import lru_cache
from threading import Lock

import numpy as np
import torch
from PIL import Image
from .engine import build_model, predict
from .io import read_array
from .preprocess import normalize_image

_lock = Lock()


@lru_cache(maxsize=1)
def _load(path, modified_ns):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    cfg = ck["cfg"]
    if ck["task"] != "cubs" or cfg.get("architecture") != "attention_resnet50_plus":
        raise ValueError("Expected a CUBS attention checkpoint")
    model = build_model(cfg, 2)
    model.load_state_dict(ck["model"])
    return model.eval(), cfg["patch"], ck["epoch"], ck["split_sha256"]


def overlay(checkpoint, manifest, row):
    with _lock:
        model, patch, epoch, split = _load(checkpoint, checkpoint.stat().st_mtime_ns)
        if split != hashlib.sha256(manifest.read_bytes()).hexdigest():
            raise ValueError("Training split changed")
        path = (manifest.parent / row["image"]).resolve()
        if manifest.parent.resolve() not in path.parents:
            raise ValueError("Expected local scan")
        x = read_array(path)
        if x.ndim == 3:
            x = x @ [.299, .587, .114]
        mask = predict(model, normalize_image(x), patch, "cpu").argmax(0) == 1
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[mask] = [195, 105, 255, 175]
    buffer = io.BytesIO()
    Image.fromarray(rgba).save(buffer, format="PNG")
    label = "Purple: predicted far wall" if mask.any() else "No foreground predicted"
    return dict(mask=base64.b64encode(buffer.getvalue()).decode(),
                modelStatus=f"ResNet50 + Attention U-Net++ | Epoch {epoch} | {label}. Training preview only.")
