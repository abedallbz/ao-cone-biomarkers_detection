"""Cone localisation (U-Net heatmap peaks and a classical baseline) and detection scoring."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from skimage.feature import peak_local_max

from .quality import yellott_ring


def heatmap_target(points, shape, sigma=1.5):
    """Training target: a Gaussian bump (peak 1) on every true cone centre."""
    if len(points) == 0:
        return np.zeros(shape, dtype=np.float32)
    yy, xx = np.indices(shape)
    d, _ = cKDTree(points).query(np.stack([yy.ravel(), xx.ravel()], 1))
    return np.exp(-0.5 * (d / sigma) ** 2).reshape(shape).astype(np.float32)


def find_peaks(prob, threshold=0.5, min_distance=3):
    """Local maxima of a probability map with sub-pixel (centroid) refinement.

    Returns (points (N, 2) as (row, col), peak values (N,)).
    """
    coords = peak_local_max(prob, min_distance=min_distance, threshold_abs=threshold, exclude_border=False)
    if len(coords) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    h, w = prob.shape
    pts = np.zeros((len(coords), 2))
    for i, (r, c) in enumerate(coords):
        r0, r1, c0, c1 = max(r - 1, 0), min(r + 2, h), max(c - 1, 0), min(c + 2, w)
        patch = prob[r0:r1, c0:c1]
        yy, xx = np.mgrid[r0:r1, c0:c1]
        pts[i] = (np.sum(yy * patch) / patch.sum(), np.sum(xx * patch) / patch.sum())
    return pts, prob[coords[:, 0], coords[:, 1]]


def classical_detect(img, um_per_px=0.5, threshold_pct=70.0):
    """Baseline in the spirit of Li & Roorda (2007): spacing from the Yellott ring,
    matched smoothing and local maxima above an intensity percentile."""
    s_um = yellott_ring(img, um_per_px)["spacing_um"]
    s_px = 9.0 if not np.isfinite(s_um) else s_um / um_per_px
    sm = ndi.gaussian_filter(np.asarray(img, dtype=float), 0.12 * s_px)
    coords = peak_local_max(
        sm,
        min_distance=max(2, int(round(0.25 * s_px))),
        threshold_abs=np.percentile(sm, threshold_pct),
        exclude_border=False,
    )
    return coords.astype(float)


def default_match_distance(gt):
    """Half the median nearest-neighbour distance of the ground truth, clipped to [3, 8] px."""
    if len(gt) < 2:
        return 4.0
    d, _ = cKDTree(gt).query(gt, k=2)
    return float(np.clip(0.5 * np.median(d[:, 1]), 3.0, 8.0))


def match_points(pred, gt, max_dist):
    """One-to-one matching (Hungarian) of predicted to true points within ``max_dist``.

    Returns an (K, 2) array of index pairs (pred_index, gt_index).
    """
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((0, 2), dtype=int)
    dist = cdist(pred, gt)
    cost = np.where(dist <= max_dist, dist, 1e6)
    r, c = linear_sum_assignment(cost)
    ok = cost[r, c] < 1e6
    return np.stack([r[ok], c[ok]], 1)


def _inside(p, y0, x0, y1, x1):
    if len(p) == 0:
        return np.zeros(0, dtype=bool)
    return (p[:, 0] >= y0) & (p[:, 0] < y1) & (p[:, 1] >= x0) & (p[:, 1] < x1)


def detection_scores(pred, gt, shape, max_dist=None, border=6, pairs=None, window=None):
    """Precision, recall and F1 (= Dice) of cone detection.

    Points within ``border`` px of the image edge are ignored, as is common practice.
    ``window`` = (y0, x0, y1, x1) restricts the counting to a sub-region (matching is still
    done on the whole image so that window borders do not create artificial errors).
    """
    pred = np.asarray(pred, dtype=float).reshape(-1, 2)
    gt = np.asarray(gt, dtype=float).reshape(-1, 2)
    if max_dist is None:
        max_dist = default_match_distance(gt)
    if pairs is None:
        pairs = match_points(pred, gt, max_dist)
    y0, x0, y1, x1 = window if window is not None else (border, border, shape[0] - border, shape[1] - border)
    mg = np.zeros(len(gt), dtype=bool)
    mp = np.zeros(len(pred), dtype=bool)
    mg[pairs[:, 1]] = True
    mp[pairs[:, 0]] = True
    gin, pin = _inside(gt, y0, x0, y1, x1), _inside(pred, y0, x0, y1, x1)
    tp = int(np.sum(mg & gin))
    fn = int(np.sum(~mg & gin))
    fp = int(np.sum(~mp & pin))
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)
