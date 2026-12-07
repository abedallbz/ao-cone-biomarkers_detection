"""Synthetic confocal AOSLO cone-mosaic simulator with a simple retinitis pigmentosa model.

Why synthetic data?
    Annotated adaptive-optics (AO) images of retinitis pigmentosa (RP) patients are not
    publicly available. A simulator with *known ground truth* makes it possible to build and
    stress-test the whole pipeline (detection -> quantification -> statistics) before it is
    applied to clinical data, and to measure exactly how errors propagate.

The model is intentionally simple. Parameters are loosely based on published values
(cone density vs. eccentricity, cone spot size, rod intrusion, vessel shadows, photon noise)
but it is NOT a validated optical model of the eye. Everything that matters for the
downstream code is exposed as a parameter.

Design: anatomy and acquisition are separated, so the same retinal location can be
"imaged" repeatedly (test-retest) and at several visits while the disease progresses.

    loc = make_location(ecc_mm=0.6, seed=1)                 # fixed anatomy
    img, cones, info = acquire(loc, severity=0.3, quality=0.2, seed=10)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.stats import norm

UM_PER_PX = 0.5  # µm per pixel, typical sampling of a ~1 degree confocal AOSLO field

__all__ = [
    "UM_PER_PX",
    "healthy_cone_density",
    "spacing_from_density",
    "Location",
    "make_location",
    "acquire",
    "random_image",
]


# ---------------------------------------------------------------------------------------
# Anatomy priors
# ---------------------------------------------------------------------------------------
def healthy_cone_density(ecc_mm):
    """Approximate healthy cone density (cells/mm^2) at eccentricity ``ecc_mm`` (mm).

    A power law through ~50,000 cells/mm^2 at 0.3 mm and ~18,000 cells/mm^2 at 1 mm,
    i.e. the parafoveal range reported by histology (Curcio et al., 1990) and AOSLO
    (Song et al., 2011).
    """
    return 18000.0 * np.power(np.asarray(ecc_mm, dtype=float), -0.85)


def spacing_from_density(density_mm2):
    """Nearest-neighbour spacing (µm) of a perfect hexagonal mosaic of given density."""
    d_um2 = np.asarray(density_mm2, dtype=float) / 1e6
    return np.sqrt(2.0 / (np.sqrt(3.0) * d_um2))


def healthy_rod_density(ecc_mm):
    """Rods visible between cones from ~0.35 mm, rising steeply with eccentricity."""
    return 60000.0 * np.clip((np.asarray(ecc_mm, dtype=float) - 0.35) / 0.65, 0.0, 1.0)


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------
def _smooth_field(shape, corr_px, rng):
    """Zero-mean, unit-variance Gaussian random field with correlation length ``corr_px``."""
    f = ndi.gaussian_filter(rng.standard_normal(shape), corr_px, mode="wrap")
    return (f - f.mean()) / (f.std() + 1e-12)


def _sample_field(field, pts):
    return ndi.map_coordinates(field, pts.T, order=1, mode="nearest")


def _splat(points, weights, shape):
    """Bilinear 'splatting' of weighted points (row, col) onto a pixel grid."""
    img = np.zeros(shape, dtype=np.float64)
    if len(points) == 0:
        return img
    y, x = points[:, 0], points[:, 1]
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = y - y0, x - x0
    for dy, dx, w in (
        (0, 0, (1 - fy) * (1 - fx)),
        (0, 1, (1 - fy) * fx),
        (1, 0, fy * (1 - fx)),
        (1, 1, fy * fx),
    ):
        yy, xx = y0 + dy, x0 + dx
        m = (yy >= 0) & (yy < shape[0]) & (xx >= 0) & (xx < shape[1])
        np.add.at(img, (yy[m], xx[m]), (weights * w)[m])
    return img


def _render_spots(points, amps, sigma_spot, sigma_psf, shape):
    """Gaussian spots of width ``sigma_spot`` seen through a Gaussian PSF.

    Energy is conserved, so extra blur lowers the peak (as in a real, imperfect AO image).
    """
    s_eff = float(np.hypot(sigma_spot, sigma_psf))
    layer = ndi.gaussian_filter(_splat(points, amps, shape), s_eff, mode="constant", truncate=4.0)
    return layer * (2.0 * np.pi * sigma_spot**2)


def _hex_lattice(extent_px, spacing_px, rng):
    """Randomly rotated/shifted hexagonal lattice covering [0, extent)^2 (row, col)."""
    theta = rng.uniform(0.0, np.pi / 3.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    a1 = rot @ np.array([spacing_px, 0.0])
    a2 = rot @ np.array([0.5 * spacing_px, np.sqrt(3.0) / 2.0 * spacing_px])
    k = int(np.ceil(1.5 * extent_px / spacing_px)) + 2
    i, j = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
    pts = i.reshape(-1, 1) * a1 + j.reshape(-1, 1) * a2
    pts += extent_px / 2.0 + rng.uniform(0, spacing_px, size=2)
    keep = (pts >= -spacing_px).all(1) & (pts < extent_px + spacing_px).all(1)
    return pts[keep]


def _poisson_disc_fill(n_target, extent_px, avoid_pts, avoid_r, min_r, rng):
    """Greedy dart-throwing: ~n_target points at least ``min_r`` apart and ``avoid_r``
    away from ``avoid_pts`` (used to put rods in the gaps between cones)."""
    if n_target <= 0:
        return np.zeros((0, 2))
    cand = rng.uniform(0, extent_px, size=(int(n_target * 12) + 10, 2))
    if len(avoid_pts):
        d, _ = cKDTree(avoid_pts).query(cand)
        cand = cand[d > avoid_r]
    cell = min_r / np.sqrt(2.0)
    grid: dict[tuple[int, int], list[int]] = {}
    out: list[np.ndarray] = []
    for p in cand:
        gi, gj = int(p[0] // cell), int(p[1] // cell)
        ok = True
        for di in (-2, -1, 0, 1, 2):
            for dj in (-2, -1, 0, 1, 2):
                for idx in grid.get((gi + di, gj + dj), ()):
                    if (out[idx][0] - p[0]) ** 2 + (out[idx][1] - p[1]) ** 2 < min_r**2:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            grid.setdefault((gi, gj), []).append(len(out))
            out.append(p)
            if len(out) >= n_target:
                break
    return np.array(out) if out else np.zeros((0, 2))


def _vessel_shadow(extent_px, n_vessels, um_per_px, rng):
    """Multiplicative map (<=1) with dark, curvilinear capillary/vessel shadows."""
    shadow = np.ones((extent_px, extent_px))
    for _ in range(n_vessels):
        # random smooth curve that crosses the field
        side = rng.integers(4)
        t0 = rng.uniform(0.1, 0.9) * extent_px
        start = [(0, t0), (extent_px - 1, t0), (t0, 0), (t0, extent_px - 1)][side]
        heading = [np.pi / 2, -np.pi / 2, 0.0, np.pi][side] + rng.uniform(-0.6, 0.6)
        p = np.array(start, dtype=float)
        pts = []
        for _ in range(4 * extent_px):
            pts.append(p.copy())
            heading += rng.normal(0, 0.05)
            p += 1.0 * np.array([np.sin(heading), np.cos(heading)])
            if not ((-2 <= p[0] < extent_px + 2) and (-2 <= p[1] < extent_px + 2)):
                break
        pts = np.round(np.array(pts)).astype(int)
        pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] < extent_px) & (pts[:, 1] >= 0) & (pts[:, 1] < extent_px)]
        if len(pts) == 0:
            continue
        mask = np.zeros((extent_px, extent_px), bool)
        mask[pts[:, 0], pts[:, 1]] = True
        dist = ndi.distance_transform_edt(~mask)
        width_px = rng.uniform(2.5, 7.0) / um_per_px  # FWHM of the shadow
        depth = rng.uniform(0.35, 0.75)
        shadow *= 1.0 - depth * np.exp(-0.5 * (dist / (width_px / 2.355)) ** 2)
    return shadow


# ---------------------------------------------------------------------------------------
# Anatomy (fixed for one imaged retinal location)
# ---------------------------------------------------------------------------------------
@dataclass
class Location:
    """Fixed anatomy of one imaged retinal location (one eye, one eccentricity)."""

    ecc_mm: float
    size_px: int
    pad_px: int
    um_per_px: float
    spacing_px: float  # healthy nearest-neighbour spacing
    cones: np.ndarray  # (N, 2) healthy cone centres on the padded canvas (row, col)
    cone_loss_u: np.ndarray  # (N,) uniform "vulnerability" -> monotonic cone loss
    cone_patch: np.ndarray  # (N,) spatially clustered loss multiplier (mean ~1)
    cone_drift: np.ndarray  # (N, 2) direction of disease-related displacement (px)
    cone_dim_u: np.ndarray  # (N,) uniform -> which cones become dim (non-waveguiding)
    cone_dim_factor: np.ndarray  # (N,) how dim they become
    cone_refl: np.ndarray  # (N,) baseline reflectivity (log-normal)
    rods: np.ndarray  # (M, 2)
    rod_loss_u: np.ndarray  # (M,)
    rod_refl: np.ndarray  # (M,)
    shadow: np.ndarray  # (S, S) vessel shadow map on the padded canvas


def make_location(ecc_mm, size_px=128, seed=None, um_per_px=UM_PER_PX, pad_px=16, n_vessels=None):
    """Create the fixed anatomy of one retinal location at eccentricity ``ecc_mm``."""
    rng = np.random.default_rng(seed)
    extent = size_px + 2 * pad_px
    spacing_px = float(spacing_from_density(healthy_cone_density(ecc_mm))) / um_per_px

    # healthy mosaic: hexagonal packing + smooth deformation (local density/orientation
    # changes) + small independent jitter
    pts = _hex_lattice(extent, spacing_px, rng)
    corr = 4.0 * spacing_px
    fy = _smooth_field((extent + 64, extent + 64), corr, rng)
    fx = _smooth_field((extent + 64, extent + 64), corr, rng)
    q = np.clip(pts + 32, 0, extent + 63)
    pts = pts + 0.22 * spacing_px * np.stack([_sample_field(fy, q), _sample_field(fx, q)], 1)
    pts = pts + rng.normal(0, 0.06 * spacing_px, size=pts.shape)
    pts = pts[(pts >= 0).all(1) & (pts < extent).all(1)]
    n = len(pts)

    # disease-related per-cone variables (fixed per eye -> monotonic progression)
    patch = _smooth_field((extent, extent), 6.0 * spacing_px, rng)
    cone_patch = 2.0 * norm.cdf(1.3 * _sample_field(patch, pts))  # in [0, 2], mean ~1

    # rods fill the gaps between cones at larger eccentricities
    rod_area_mm2 = (extent * um_per_px / 1000.0) ** 2
    n_rods = int(rng.poisson(healthy_rod_density(ecc_mm) * rod_area_mm2))
    rods = _poisson_disc_fill(n_rods, extent, pts, 0.42 * spacing_px, 1.9 / um_per_px, rng)

    if n_vessels is None:
        n_vessels = int(min(rng.poisson(0.7), 2))
    shadow = _vessel_shadow(extent, n_vessels, um_per_px, rng)

    return Location(
        ecc_mm=float(ecc_mm),
        size_px=size_px,
        pad_px=pad_px,
        um_per_px=um_per_px,
        spacing_px=spacing_px,
        cones=pts,
        cone_loss_u=rng.uniform(size=n),
        cone_patch=cone_patch,
        cone_drift=rng.normal(0, 0.12 * spacing_px, size=(n, 2)),
        cone_dim_u=rng.uniform(size=n),
        cone_dim_factor=rng.uniform(0.15, 0.4, size=n),
        cone_refl=rng.lognormal(0.0, 0.30, size=n),
        rods=rods,
        rod_loss_u=rng.uniform(size=len(rods)),
        rod_refl=rng.lognormal(np.log(0.45), 0.30, size=len(rods)),
        shadow=shadow,
    )


# ---------------------------------------------------------------------------------------
# Acquisition (disease state + imaging conditions -> image + ground truth)
# ---------------------------------------------------------------------------------------
def acquire(loc: Location, severity=0.0, quality=0.3, seed=None, max_shift_px=3):
    """Simulate one registered/averaged confocal AOSLO image of ``loc``.

    severity : 0 (healthy) .. 1 (advanced RP at this location). Drives patchy cone loss,
               mosaic disorder, more dim (non-waveguiding) cones, larger remaining cones
               and rod loss (RP is a rod-cone dystrophy, so rods go first).
    quality  : 0 (excellent) .. 1 (very poor). Drives residual blur, haze and photon noise.
    seed     : acquisition seed (noise, fixation shift, reflectivity flicker). Use different
               seeds for repeat scans of the same location.

    Returns (image float32 in [0, 1], cones (N, 2) ground-truth centres (row, col) in pixels,
    info dict).
    """
    rng = np.random.default_rng(seed)
    severity = float(np.clip(severity, 0.0, 1.0))
    quality = float(np.clip(quality, 0.0, 1.0))
    s = loc.spacing_px
    size, pad = loc.size_px, loc.pad_px
    margin = 8  # render on a slightly larger canvas so spots at the border look right

    # --- disease state ------------------------------------------------------------------
    p_loss = np.clip(0.75 * severity * loc.cone_patch, 0.0, 0.98)
    present = loc.cone_loss_u >= p_loss
    cones = loc.cones + severity * loc.cone_drift
    dim = loc.cone_dim_u < (0.04 + 0.40 * severity)
    refl = loc.cone_refl * np.where(dim, loc.cone_dim_factor, 1.0)
    refl = refl * (1.0 - 0.30 * severity) * rng.lognormal(0.0, 0.12, size=len(refl))
    rods_present = loc.rod_loss_u >= np.clip(1.4 * severity, 0.0, 1.0)

    # --- imaging geometry: small fixation shift between acquisitions -------------------------
    shift = rng.integers(-max_shift_px, max_shift_px + 1, size=2) if max_shift_px else np.zeros(2, int)
    origin = pad + shift - margin  # top-left of render canvas on the padded anatomy canvas
    canvas = size + 2 * margin

    c_pts = cones[present] - origin
    r_pts = loc.rods[rods_present] - origin

    # --- optics + rendering ---------------------------------------------------------------
    sigma_psf = 0.5 + 1.8 * quality
    sigma_cone = 0.17 * s * (1.0 + 0.30 * severity)
    img = _render_spots(c_pts, refl[present], sigma_cone, sigma_psf, (canvas, canvas))
    if len(r_pts):
        img += _render_spots(r_pts, loc.rod_refl[rods_present], 0.7, sigma_psf, (canvas, canvas))
    img += 0.05 + 0.02 * np.abs(_smooth_field((canvas, canvas), 1.5, rng))

    # residual eye motion during frame averaging smears the image along a scan axis
    smear = [0.0, 0.0]
    smear[int(rng.integers(2))] = 1.5 * quality * rng.uniform()
    img = ndi.gaussian_filter(img, smear) if max(smear) > 0.05 else img
    y0, x0 = origin + margin
    img = img[margin:-margin, margin:-margin] * loc.shadow[y0 : y0 + size, x0 : x0 + size]
    illum = np.clip(1.0 + 0.12 * _smooth_field((size, size), size / 2.0, rng), 0.7, 1.3)
    img = img * illum
    haze = 0.35 * quality
    img = (1 - haze) * img + haze * ndi.gaussian_filter(img, 4.0)

    # --- detector noise -------------------------------------------------------------------
    photons = 150.0 * (1.0 - quality) ** 2 + 3.0
    img = rng.poisson(np.clip(img, 0, None) * photons) / photons
    img = img + rng.normal(0, 0.01 + 0.05 * quality, size=img.shape)

    lo, hi = np.percentile(img, [0.5, 99.7])
    img = np.clip((img - lo) / (hi - lo + 1e-9), 0, 1).astype(np.float32)

    # --- ground truth (cone centres inside the image) ----------------------------------------
    gt = c_pts - margin
    inside = (gt >= 0).all(1) & (gt < size).all(1)
    info = dict(
        ecc_mm=loc.ecc_mm,
        severity=severity,
        quality=quality,
        spacing_px=s,
        um_per_px=loc.um_per_px,
        cone_loss_fraction=float(1.0 - present.mean()),
        n_rods=int(rods_present.sum()),
    )
    return img, gt[inside], info


def random_image(rng, size_px=128, ecc_range=(0.25, 1.0), severity=None, quality=None):
    """Draw one random training/test image (new anatomy every call)."""
    ecc = rng.uniform(*ecc_range)
    if severity is None:
        severity = 0.0 if rng.uniform() < 0.35 else rng.uniform(0.05, 1.0)
    if quality is None:
        quality = rng.beta(1.3, 1.8)
    loc = make_location(ecc, size_px=size_px, seed=int(rng.integers(2**31)))
    return acquire(loc, severity=severity, quality=quality, seed=int(rng.integers(2**31)))
