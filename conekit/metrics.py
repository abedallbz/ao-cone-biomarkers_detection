"""Descriptive metrics of a cone mosaic, computed from cone centre coordinates.

Conventions follow Cooper et al. (2016, IOVS): spacing as nearest-neighbour distance (NND)
and inter-cell distance (ICD) of *bound* Voronoi cells (cells completely inside the image,
to avoid edge bias), and packing regularity as the share of six-sided Voronoi cells and the
NND / Voronoi-area regularity indices.

Density is the number of cones per unit area of the sampling window. Bound-cell Voronoi
density is the usual choice for healthy mosaics, but under *patchy* cone loss (as in RP)
the cells that border a gap are often not bound and get dropped, which biases that density
upwards. Counting is unbiased in that situation.

Reflectivity metrics are relative, because AO image intensity has an arbitrary gain.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import QhullError, Voronoi, cKDTree

METRICS = ["density", "nnd_um", "icd_um", "nnri", "vdri", "psv", "refl_cv", "dim_frac"]

METRIC_LABELS = {
    "density": "Cone density (cells/mm²)",
    "nnd_um": "Nearest-neighbour distance (µm)",
    "icd_um": "Inter-cell distance (µm)",
    "nnri": "NND regularity index",
    "vdri": "Voronoi area regularity index",
    "psv": "Six-sided Voronoi cells (%)",
    "refl_cv": "Reflectivity heterogeneity (CV)",
    "dim_frac": "Fraction of dim cones",
}


def _polygon_area(v):
    c = v.mean(0)
    v = v[np.argsort(np.arctan2(v[:, 0] - c[0], v[:, 1] - c[1]))]
    y, x = v[:, 0], v[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def bound_voronoi(points, shape):
    """Bound Voronoi cells. Returns (indices, areas_px2, n_sides, neighbour_lists)."""
    empty = (np.zeros(0, int), np.zeros(0), np.zeros(0, int), [])
    if len(points) < 4:
        return empty
    try:
        vor = Voronoi(points)
    except (QhullError, ValueError):
        return empty
    h, w = shape
    idx, areas, sides = [], [], []
    for i, reg_i in enumerate(vor.point_region):
        reg = vor.regions[reg_i]
        if len(reg) == 0 or -1 in reg:
            continue
        v = vor.vertices[reg]
        if v[:, 0].min() < 0 or v[:, 1].min() < 0 or v[:, 0].max() >= h or v[:, 1].max() >= w:
            continue
        idx.append(i)
        areas.append(_polygon_area(v))
        sides.append(len(reg))
    neighbours = [[] for _ in range(len(points))]
    for a, b in vor.ridge_points:
        neighbours[a].append(b)
        neighbours[b].append(a)
    return np.array(idx, dtype=int), np.array(areas), np.array(sides, dtype=int), neighbours


def crop_points(points, y0, x0, h, w):
    """Points inside the window, in window coordinates."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    m = (points[:, 0] >= y0) & (points[:, 0] < y0 + h) & (points[:, 1] >= x0) & (points[:, 1] < x0 + w)
    return points[m] - np.array([y0, x0], dtype=float)


def reflectivity(image, points, dim_threshold=0.4):
    """Relative cone reflectivity: heterogeneity (CV) and the share of dim cones.

    Each cone's intensity is the local maximum within 1 px of its centre. A cone is 'dim'
    when it is below ``dim_threshold`` x the 90th percentile of the cones in the image.
    """
    if len(points) < 5:
        return np.nan, np.nan
    img = ndi.maximum_filter(np.asarray(image, dtype=float), size=3)
    rc = np.clip(np.rint(points).astype(int), 0, np.array(img.shape) - 1)
    vals = img[rc[:, 0], rc[:, 1]]
    ref = np.percentile(vals, 90)
    return float(vals.std() / (vals.mean() + 1e-9)), float(np.mean(vals < dim_threshold * ref))


def mosaic_metrics(points, shape, um_per_px=0.5, image=None, border_px=0):
    """All mosaic metrics for one image/ROI. ``points`` are (row, col) pixel coordinates.

    ``border_px`` excludes a margin from the density count (use it on whole images, where
    detection at the very edge is less reliable; use 0 for ROIs cropped from larger images).
    """
    out = {k: np.nan for k in METRICS}
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    out["n_cones"] = len(points)
    out["n_bound"] = 0
    h, w = shape[0] - 2 * border_px, shape[1] - 2 * border_px
    n_in = len(crop_points(points, border_px, border_px, h, w))
    out["density"] = n_in / (h * w * um_per_px**2 / 1e6)
    if image is not None:
        out["refl_cv"], out["dim_frac"] = reflectivity(image, points)
    idx, areas, sides, neighbours = bound_voronoi(points, shape)
    out["n_bound"] = len(idx)
    if len(idx) < 3:
        return out
    a_um2 = areas * um_per_px**2
    d, _ = cKDTree(points).query(points, k=2)
    nnd = d[idx, 1] * um_per_px
    out["nnd_um"] = float(nnd.mean())
    out["nnri"] = float(nnd.mean() / (nnd.std() + 1e-9))
    icd = [np.linalg.norm(points[neighbours[i]] - points[i], axis=1).mean() for i in idx]
    out["icd_um"] = float(np.mean(icd) * um_per_px)
    out["vdri"] = float(a_um2.mean() / (a_um2.std() + 1e-9))
    out["psv"] = float(100.0 * np.mean(sides == 6))
    return out
