"""Calibrated wall-volume experiments. Axis 2 follows the acquisition."""
import numpy as np
import torch
from torch.nn import functional as F

from .cain import classes
from .io import volume
from .metrics import binary_metrics

DISTANCES = ('dice', 'surface_dice', 'assd', 'hd95')
MEASURES = [f'{name}_{metric}' for name in ('lib', 'mab', 'wall')
            for metric in DISTANCES] + [
    'expert_mm3', 'predicted_mm3', 'vwv_error_mm3', 'absolute_error_mm3',
    'error_percent', 'absolute_percent', 'lib_error_mm3', 'mab_error_mm3',
    'disagreement_mm3']


def region_names(row, depth):
    """Index is the first slice of the second contiguous region."""
    index = int(row.get('split_index', ''))
    side = row.get('cca_side')
    if not 0 < index < depth or side not in ('low', 'high'):
        raise ValueError('Require interior split_index and low/high cca_side')
    cca = (np.arange(depth) < index) == (side == 'low')
    return np.where(cca, 'cca', 'bifurcation')


def load_pair(row):
    if not all(row.get(k) for k in ('image', 'lib', 'mab')):
        raise ValueError('Require image and two filled 3D regions')
    image, affine, spacing = volume(row['image'])
    masks = []
    for key in ('lib', 'mab'):
        data, transform, _ = volume(row[key])
        if data.shape != image.shape or not np.allclose(transform, affine, atol=1e-4, rtol=0):
            raise ValueError('Mismatched image and contour grids')
        masks.append(data)
    target = classes(*masks)
    region_names(row, image.shape[2])
    for label in (0, 1, 2):
        if not (target == label).any(axis=(0, 1)).all():
            raise ValueError('Crop to fully annotated slices containing background, wall and lumen')
    return image, target.astype(np.int64), spacing


def nested_loss(logits, target):
    """Cross entropy plus soft Dice on lumen, outer region and wall."""
    valid = target != -100
    if not valid.any():
        raise ValueError('No supervised voxels')
    p = logits.softmax(1)
    scores = []
    for region, truth in ((p[:, 2], target == 2), (p[:, 1:].sum(1), target > 0),
                          (p[:, 1], target == 1)):
        region = (region * valid).flatten(1)
        truth = truth.flatten(1)
        overlap = (region * truth).sum(1)
        scores.append((2 * overlap + 1) / (region.sum(1) + truth.sum(1) + 1))
    return .35 * F.cross_entropy(logits, target, ignore_index=-100) + .65 * (1 - torch.stack(scores).mean())


def measure(row, pred, truth, spacing, method, tolerance=1.):
    """Attribute signed error to each surface and retain cancellation information."""
    if pred.shape != truth.shape or pred.ndim != 3 or not all(
            np.isin(a, (0, 1, 2)).all() for a in (pred, truth)):
        raise ValueError('Invalid three-class grids')
    sp = np.asarray(spacing, dtype=float)
    if sp.shape != (3,) or not np.isfinite(sp).all() or sp.min() <= 0:
        raise ValueError('Invalid physical spacing')
    names = region_names(row, truth.shape[2])
    meta = dict(case_id=row['case_id'], subject_id=row['subject_id'].casefold(),
                expert=row['expert'], method=method, unit='mm')
    voxel = sp.prod()
    masks = dict(lib=(pred == 2, truth == 2), mab=(pred > 0, truth > 0),
                 wall=(pred == 1, truth == 1))
    counts = {key: (a.sum((0, 1)), b.sum((0, 1))) for key, (a, b) in masks.items()}
    disagreement = np.logical_xor(*masks['wall']).sum((0, 1))

    def volumes(selection):
        def delta(key):
            a, b = counts[key]
            return float((a[selection] - b[selection]).sum() * voxel)
        expert = float(counts['wall'][1][selection].sum() * voxel)
        if expert <= 0:
            raise ValueError('Empty expert wall')
        error = delta('wall')
        return dict(expert_mm3=expert, predicted_mm3=expert + error, vwv_error_mm3=error,
                    absolute_error_mm3=abs(error), error_percent=100 * error / expert,
                    absolute_percent=100 * abs(error) / expert, lib_error_mm3=delta('lib'),
                    mab_error_mm3=delta('mab'), disagreement_mm3=disagreement[selection].sum() * voxel)

    profiles = [dict(**meta, region=name, slice_index=i, offset_mm=i * sp[2],
                     **volumes(slice(i, i+1))) for i, name in enumerate(names)]
    rows = []
    for name in ('whole', 'cca', 'bifurcation'):
        selected = np.ones(len(names), bool) if name == 'whole' else names == name
        result = dict(**meta, region=name, tolerance_mm=tolerance, **volumes(selected))
        # Ignore the artificial cut surface at the regional interface.
        valid = np.broadcast_to(selected, pred.shape)
        for key, (a, b) in masks.items():
            metrics = binary_metrics(a, b, sp, tolerance, valid)
            for field in (*DISTANCES, 'empty'):
                result[f'{key}_{field}'] = metrics[field]
        rows.append(result)
    return rows, profiles
