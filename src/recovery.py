"""Full-width path inference and conditional native boundary replacement."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d


def global_path(probability, penalty=0.32):
    """Maximum total evidence minus vertical variation, one row per column."""
    if probability.ndim != 2 or min(probability.shape) < 2 or not np.isfinite(probability).all():
        raise ValueError("Expected finite depth-by-width map")
    evidence = gaussian_filter1d(probability.astype("f"), 1.5, axis=0)
    depth, width = evidence.shape
    prev = evidence[:, 0]
    steps = np.zeros((width, depth), dtype=np.int8)
    for x in range(1, width):
        pad = np.pad(prev, 1, constant_values=-np.inf)
        costs = np.stack([prev, pad[:-2] - penalty, pad[2:] - penalty])
        parent = costs.argmax(0)
        steps[x] = (parent == 2).astype(np.int8) - (parent == 1)
        prev = evidence[:, x] + costs.max(0)
    path = np.empty(width, dtype=int)
    path[-1] = prev.argmax()
    for x in range(width - 1, 0, -1):
        path[x - 1] = path[x] + steps[x, path[x]]
    return path


def constrained_map(original, pyramid):
    """Use both locators along the global track. Bridge weak gaps with a soft prior."""
    if original.shape != pyramid.shape:
        raise ValueError("Locator grids differ")
    evidence = 0.4 * original + 0.6 * pyramid
    path = global_path(evidence)
    distance = np.arange(len(evidence))[:, None] - path[None]
    band = np.where(np.abs(distance) <= 7, evidence, 0)
    supported = gaussian_filter1d(band.max(0), 6)
    return (
        np.maximum(band, 0.08 * np.exp(-0.5 * (distance / 2.5) ** 2)).astype("f"),
        path,
        supported,
    )


def recover(old, alternative, path, support, height, threshold, blend):
    """Gate using only predictions. Distances are measured on the locator grid."""
    if not 0 <= blend <= 1 or threshold <= 0 or old.shape != alternative.shape:
        raise ValueError("Invalid recovery parameters")
    width = old.shape[1]
    x = (np.arange(width) + 0.5) * len(path) / width - 0.5
    track = np.interp(x, np.arange(len(path)), path)
    confidence = np.interp(x, np.arange(len(path)), support)
    errors = np.abs((old.mean(0) + 0.5) * 256 / height - 0.5 - track)
    trigger = (errors > threshold) & (confidence > 0.15)
    gate = gaussian_filter1d(maximum_filter1d(trigger.astype(float), 17), 4)
    weight = blend + (1 - blend) * gate
    return old + (alternative - old) * weight, trigger
