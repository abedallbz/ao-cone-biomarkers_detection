"""Image quality, Yellott-ring spacing and selection of regions that can be analysed reliably.

Two complementary tools:

* ``yellott_ring`` - detection-free estimate of cone spacing from the ring that a
  (semi-)regular mosaic produces in the power spectrum (Yellott, 1982; Cooper et al., 2019).
  Used as a cross-check of the detector and as a quality feature.
* ``QualityModel`` - a small learned model that predicts, for every 64x64 window, how
  reliable cone detection will be there (expected local F1). It is trained on simulated
  images where the true answer is known, and is used to pick the best region of interest
  (ROI) and to flag ungradable images instead of silently reporting bad numbers.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from sklearn.ensemble import GradientBoostingRegressor

SQRT3 = np.sqrt(3.0)
FEATURES = ["mean", "contrast", "sharpness", "ring_prom", "conf_mean", "conf_hi", "prob_mean"]


# ---------------------------------------------------------------------------------------
# Spectral (Yellott ring) analysis
# ---------------------------------------------------------------------------------------
def radial_power_spectrum(img):
    """Radially averaged power spectrum. Returns (radius in frequency bins, power)."""
    a = np.asarray(img, dtype=float)
    a = a - a.mean()
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.fftshift(np.fft.fft2(a * win))) ** 2
    yy, xx = np.indices(power.shape)
    ri = np.rint(np.hypot(yy - h // 2, xx - w // 2)).astype(int)
    rmax = min(h, w) // 2
    m = ri < rmax
    prof = np.bincount(ri[m], power[m], minlength=rmax) / np.maximum(np.bincount(ri[m], minlength=rmax), 1)
    return np.arange(rmax), prof


def yellott_ring(img, um_per_px=0.5, spacing_um_range=(2.5, 12.0)):
    """Cone spacing (µm) and ring prominence (log10 power above the spectral trend).

    For a hexagonal mosaic with nearest-neighbour spacing ``s`` the first spectral ring lies
    at 2 / (sqrt(3) * s) cycles per unit length.
    """
    n = min(img.shape)
    r, prof = radial_power_spectrum(img)
    valid = (r >= 2) & (prof > 0)
    if valid.sum() < 4:
        return dict(spacing_um=np.nan, prominence=0.0)
    lr, lp = np.log10(r[valid]), np.log10(prof[valid])
    trend = np.polyfit(lr, lp, 1)
    resid = np.full(len(prof), -np.inf)
    resid[valid] = lp - np.polyval(trend, lr)

    s_px = np.asarray(spacing_um_range, dtype=float) / um_per_px
    r_lo, r_hi = 2 * n / (SQRT3 * s_px[1]), 2 * n / (SQRT3 * s_px[0])
    band = np.where((r >= max(2, np.floor(r_lo))) & (r <= min(len(prof) - 2, np.ceil(r_hi))))[0]
    if len(band) == 0:
        return dict(spacing_um=np.nan, prominence=0.0)
    k = band[np.argmax(resid[band])]
    delta = 0.0
    if np.isfinite(resid[k - 1]) and np.isfinite(resid[k + 1]):
        a, b, c = resid[k - 1], resid[k], resid[k + 1]
        denom = a - 2 * b + c
        if denom < 0:
            delta = float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))
    spacing_px = 2 * n / (SQRT3 * (k + delta))
    return dict(spacing_um=float(spacing_px * um_per_px), prominence=float(resid[k]))


# ---------------------------------------------------------------------------------------
# Window features and the learned quality model
# ---------------------------------------------------------------------------------------
def iter_windows(shape, win=64, stride=32):
    h, w = shape
    for y in range(0, h - win + 1, stride):
        for x in range(0, w - win + 1, stride):
            yield y, x


def window_features(img, prob, peaks, peak_vals, win=64, stride=32, um_per_px=0.5):
    """Quality features of every ``win`` x ``win`` window (one row per window)."""
    img = np.asarray(img, dtype=float)
    lap = ndi.gaussian_laplace(img, 1.0)
    rows = []
    for y, x in iter_windows(img.shape, win, stride):
        sl = (slice(y, y + win), slice(x, x + win))
        w_img = img[sl]
        mu, sd = w_img.mean(), w_img.std()
        inside = (peaks[:, 0] >= y) & (peaks[:, 0] < y + win) & (peaks[:, 1] >= x) & (peaks[:, 1] < x + win)
        pv = peak_vals[inside]
        rows.append(
            dict(
                y=y,
                x=x,
                mean=mu,
                contrast=sd / (mu + 1e-6),
                sharpness=float(np.mean(lap[sl] ** 2) / (sd**2 + 1e-9)),
                ring_prom=yellott_ring(w_img, um_per_px)["prominence"],
                conf_mean=float(pv.mean()) if len(pv) else 0.0,
                conf_hi=float((pv > 0.7).mean()) if len(pv) else 0.0,
                prob_mean=float(prob[sl].mean()),
            )
        )
    return pd.DataFrame(rows)


class QualityModel:
    """Predicts expected local detection F1 of a window from its quality features."""

    def __init__(self, **kw):
        params = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)
        params.update(kw)
        self.model = GradientBoostingRegressor(**params)

    def fit(self, df, target="local_f1"):
        d = df.dropna(subset=[target])
        self.model.fit(d[FEATURES].to_numpy(), d[target].to_numpy())
        return self

    def predict(self, df):
        return np.clip(self.model.predict(df[FEATURES].to_numpy()), 0.0, 1.0)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    @classmethod
    def load(cls, path):
        q = cls()
        with open(path, "rb") as f:
            q.model = pickle.load(f)
        return q


def best_roi(windows, image_shape, roi=128, stride=32, win=64):
    """Pick the ``roi`` x ``roi`` region with the highest mean predicted window quality.

    ``windows`` must have columns y, x, q_pred. Returns (y0, x0, mean_quality).
    """
    best = (0, 0, -np.inf)
    h, w = image_shape
    for y0 in range(0, h - roi + 1, stride):
        for x0 in range(0, w - roi + 1, stride):
            m = (
                (windows["y"] >= y0)
                & (windows["x"] >= x0)
                & (windows["y"] + win <= y0 + roi)
                & (windows["x"] + win <= x0 + roi)
            )
            if m.any():
                q = float(windows.loc[m, "q_pred"].mean())
                if q > best[2]:
                    best = (y0, x0, q)
    return best
