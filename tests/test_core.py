import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conekit.detect import detection_scores, find_peaks, heatmap_target, match_points  # noqa: E402
from conekit.metrics import mosaic_metrics  # noqa: E402
from conekit.quality import yellott_ring  # noqa: E402
from conekit.simulate import acquire, healthy_cone_density, make_location, spacing_from_density  # noqa: E402
from conekit.stats import repeatability  # noqa: E402


def hex_lattice(s=10.0, n=200):
    pts = [(i * s * np.sqrt(3) / 2, j * s + (i % 2) * s / 2) for i in range(-2, 40) for j in range(-2, 40)]
    pts = np.array(pts)
    return pts[(pts >= 0).all(1) & (pts < n).all(1)]


def test_hex_lattice_metrics():
    pts = hex_lattice(10.0)
    m = mosaic_metrics(pts, (200, 200), um_per_px=0.5)
    expected = 2 / (np.sqrt(3) * 5.0**2) * 1e6  # 5 µm spacing
    assert abs(m["density"] - expected) / expected < 0.05
    assert m["psv"] == pytest.approx(100.0)
    assert m["nnd_um"] == pytest.approx(5.0, rel=1e-6)


def test_spacing_density_roundtrip():
    d = healthy_cone_density(0.5)
    s = spacing_from_density(d)
    assert 2 / (np.sqrt(3) * (s / 1000) ** 2) == pytest.approx(d, rel=1e-9)


def test_yellott_ring_recovers_spacing():
    loc = make_location(0.6, 128, seed=0)
    img, _, _ = acquire(loc, severity=0.0, quality=0.1, seed=0)
    true = spacing_from_density(healthy_cone_density(0.6))
    assert abs(yellott_ring(img)["spacing_um"] - true) / true < 0.08


def test_disease_is_monotonic_for_one_eye():
    loc = make_location(0.6, 128, seed=1)
    counts = [len(acquire(loc, severity=s, quality=0.2, seed=2)[1]) for s in (0.0, 0.3, 0.6, 0.9)]
    assert counts == sorted(counts, reverse=True)


def test_perfect_detection_scores():
    gt = hex_lattice(10.0, 128)
    sc = detection_scores(gt + 0.5, gt, (128, 128))
    assert sc["f1"] == pytest.approx(1.0)
    sc = detection_scores(gt[::2], gt, (128, 128))
    assert sc["precision"] == pytest.approx(1.0) and sc["recall"] < 0.6


def test_matching_is_one_to_one():
    gt = np.array([[10.0, 10.0]])
    pred = np.array([[10.0, 11.0], [11.0, 10.0]])
    assert len(match_points(pred, gt, 3.0)) == 1


def test_peaks_on_target_heatmap():
    gt = hex_lattice(10.0, 96)
    pts, _ = find_peaks(heatmap_target(gt, (96, 96)), threshold=0.5)
    assert detection_scores(pts, gt, (96, 96))["f1"] > 0.98


def test_repeatability_perfect():
    import pandas as pd

    df = pd.DataFrame(dict(loc_id=np.repeat(np.arange(10), 2), repeat=np.tile([0, 1], 10), v=np.repeat(np.arange(10.0), 2)))
    r = repeatability(df, "v")
    assert r["sw"] == pytest.approx(0.0) and r["icc"] == pytest.approx(1.0)


def test_unet_shapes():
    torch = pytest.importorskip("torch")
    from conekit.model import ConeUNet, predict_heatmap

    model = ConeUNet(base=4).eval()
    prob = predict_heatmap(model, np.random.rand(100, 90).astype(np.float32))
    assert prob.shape == (100, 90) and 0 <= prob.min() and prob.max() <= 1
    assert torch.is_tensor(model(torch.zeros(1, 1, 64, 64)))
