"""Evaluate cone detection, density agreement and the analysable-region (quality) model.

    python scripts/02_evaluate.py

Writes results/detection_test.csv, results/quality_windows.csv, results/evaluation.json,
weights/quality_model.pkl and figures in results/figures/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Voronoi, voronoi_plot_2d
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from conekit import plotting as P  # noqa: E402
from conekit.detect import (  # noqa: E402
    classical_detect,
    default_match_distance,
    detection_scores,
    find_peaks,
    match_points,
)
from conekit.metrics import mosaic_metrics  # noqa: E402
from conekit.model import load_model, predict_heatmap  # noqa: E402
from conekit.quality import QualityModel, window_features  # noqa: E402
from conekit.simulate import UM_PER_PX, acquire, make_location, random_image  # noqa: E402

plt = P.plt
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
BORDER = 6
SEVERITIES = [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9]


def simulate_set(n, seed, size=128, severities=None):
    rng = np.random.default_rng(seed)
    return [random_image(rng, size, severity=None if severities is None else severities[i]) for i in range(n)]


def window_targets(img, gt, pred, pairs, max_dist, win=64, stride=32):
    rows = []
    h, w = img.shape
    for y in range(0, h - win + 1, stride):
        for x in range(0, w - win + 1, stride):
            # count only the window interior that is also away from the image edge
            box = (max(y, BORDER), max(x, BORDER), min(y + win, h - BORDER), min(x + win, w - BORDER))
            rows.append(detection_scores(pred, gt, img.shape, max_dist, pairs=pairs, window=box)["f1"])
    return rows


def main():
    P.set_style()
    FIG.mkdir(parents=True, exist_ok=True)
    model = load_model(ROOT / "weights" / "cone_unet.pt")

    # ---------------- 1. tune thresholds on a validation set ---------------------------
    val = simulate_set(150, seed=3001)
    val_probs = [predict_heatmap(model, img) for img, _, _ in val]
    taus = np.round(np.arange(0.2, 0.81, 0.05), 2)
    f1_tau = [
        np.nanmean([detection_scores(find_peaks(p, t)[0], gt, img.shape)["f1"] for (img, gt, _), p in zip(val, val_probs)])
        for t in taus
    ]
    tau = float(taus[int(np.argmax(f1_tau))])
    pcts = np.arange(10, 96, 5)
    f1_pct = [
        np.nanmean([detection_scores(classical_detect(img, UM_PER_PX, q), gt, img.shape)["f1"] for img, gt, _ in val])
        for q in pcts
    ]
    pct = float(pcts[int(np.argmax(f1_pct))])
    print(f"tuned U-Net threshold {tau}, classical percentile {pct}")

    # ---------------- 2. test set stratified by disease severity --------------------------
    sev = np.repeat(SEVERITIES, 60)
    test = simulate_set(len(sev), seed=4001, severities=sev)
    rows = []
    for i, (img, gt, info) in enumerate(test):
        prob = predict_heatmap(model, img)
        pred_u, _ = find_peaks(prob, tau)
        pred_c = classical_detect(img, UM_PER_PX, pct)
        md = default_match_distance(gt)
        m_gt = mosaic_metrics(gt, img.shape, UM_PER_PX, img, border_px=BORDER)
        row = dict(i=i, severity=info["severity"], quality=info["quality"], ecc_mm=info["ecc_mm"], n_gt=len(gt))
        row.update({f"gt_{k}": v for k, v in m_gt.items()})
        for name, pred in (("unet", pred_u), ("classical", pred_c)):
            sc = detection_scores(pred, gt, img.shape, md)
            m = mosaic_metrics(pred, img.shape, UM_PER_PX, img, border_px=BORDER)
            row.update({f"{name}_{k}": v for k, v in sc.items()})
            row.update({f"{name}_{k}": v for k, v in m.items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "detection_test.csv", index=False)

    by_sev = (
        df.groupby("severity")[["unet_f1", "classical_f1", "unet_precision", "unet_recall"]].mean().round(3).reset_index()
    )
    print(by_sev.to_string(index=False))

    # density agreement (log ratio -> % bias and 95% limits of agreement)
    dens = {}
    for name in ("unet", "classical"):
        ok = df[f"{name}_density"].notna() & (df["gt_density"] > 0)
        lr = np.log(df.loc[ok, f"{name}_density"] / df.loc[ok, "gt_density"])
        dens[name] = dict(
            pearson_r=float(pearsonr(df.loc[ok, "gt_density"], df.loc[ok, f"{name}_density"])[0]),
            bias_pct=float(100 * (np.exp(lr.mean()) - 1)),
            loa_pct=[float(100 * (np.exp(lr.mean() - 1.96 * lr.std()) - 1)), float(100 * (np.exp(lr.mean() + 1.96 * lr.std()) - 1))],
            mean_abs_err_pct=float(100 * np.mean(np.abs(np.exp(lr) - 1))),
        )

    # ---------------- 3. analysable-region (quality) model -----------------------------
    def windows_for(dataset):
        out = []
        for k, (img, gt, info) in enumerate(dataset):
            prob = predict_heatmap(model, img)
            pred, vals = find_peaks(prob, tau)
            md = default_match_distance(gt)
            pairs = match_points(pred, gt, md)
            wf = window_features(img, prob, pred, vals)
            wf["local_f1"] = window_targets(img, gt, pred, pairs, md)
            wf["image"], wf["severity"], wf["quality"] = k, info["severity"], info["quality"]
            out.append(wf)
        return pd.concat(out, ignore_index=True)

    q_train = windows_for(simulate_set(400, seed=5001))
    q_test = windows_for(test)
    qm = QualityModel().fit(q_train)
    qm.save(ROOT / "weights" / "quality_model.pkl")
    q_test["q_pred"] = qm.predict(q_test)
    q_test.to_csv(RES / "quality_windows.csv", index=False)
    qt = q_test.dropna(subset=["local_f1"])
    q_thr = 0.9
    keep = qt["q_pred"] >= q_thr
    quality = dict(
        spearman_rho=float(spearmanr(qt["q_pred"], qt["local_f1"])[0]),
        mae=float(np.mean(np.abs(qt["q_pred"] - qt["local_f1"]))),
        threshold=q_thr,
        share_windows_accepted=float(keep.mean()),
        f1_accepted=float(qt.loc[keep, "local_f1"].mean()),
        f1_rejected=float(qt.loc[~keep, "local_f1"].mean()),
    )

    summary = dict(
        unet_threshold=tau,
        classical_percentile=pct,
        n_test_images=len(df),
        f1_overall=dict(unet=float(df["unet_f1"].mean()), classical=float(df["classical_f1"].mean())),
        f1_by_severity=by_sev.to_dict(orient="records"),
        density_agreement=dens,
        quality_model=quality,
    )
    with open(RES / "evaluation.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(dict(f1=summary["f1_overall"], density=dens, quality=quality), indent=1))

    # ---------------- 4. figures ---------------------------------------------------------
    # 4a. pipeline overview on one moderately affected location
    loc = make_location(0.6, 128, seed=21)
    img, gt, info = acquire(loc, severity=0.5, quality=0.3, seed=7)
    prob = predict_heatmap(model, img)
    pred, vals = find_peaks(prob, tau)
    pairs = match_points(pred, gt, default_match_distance(gt))
    sc = detection_scores(pred, gt, img.shape)
    wf = window_features(img, prob, pred, vals, win=32, stride=16)
    wf["q_pred"] = qm.predict(wf)
    qmap = np.full(img.shape, np.nan)
    cnt = np.zeros(img.shape)
    acc = np.zeros(img.shape)
    for _, r in wf.iterrows():
        acc[int(r.y) : int(r.y) + 32, int(r.x) : int(r.x) + 32] += r.q_pred
        cnt[int(r.y) : int(r.y) + 32, int(r.x) : int(r.x) + 32] += 1
    qmap = acc / np.maximum(cnt, 1)

    fig, ax = plt.subplots(1, 5, figsize=(17, 3.9))
    P.show_image(ax[0], img, "1  Simulated AOSLO image (RP)")
    P.scale_bar(ax[0], UM_PER_PX)
    P.show_image(ax[1], prob, "2  U-Net cone heatmap")
    ax[1].images[-1].set_cmap("magma")
    P.show_image(ax[2], img, f"3  Detected cones (F1 = {sc['f1']:.2f}*)")
    P.overlay_matches(ax[2], pred, gt, pairs)
    ax[2].legend(loc="lower left", fontsize=7, framealpha=0.85, frameon=True, handletextpad=0.2, borderpad=0.3)
    P.show_image(ax[3], img * 0.55, "4  Voronoi mosaic (6-sided = aqua)")
    if len(pred) > 4:
        vor = Voronoi(pred[:, ::-1])
        voronoi_plot_2d(vor, ax=ax[3], show_points=False, show_vertices=False, line_colors="white", line_width=0.6)
        for j, reg_i in enumerate(vor.point_region):
            reg = vor.regions[reg_i]
            if len(reg) and -1 not in reg:
                v = vor.vertices[reg]
                if (v >= 0).all() and (v < 128).all():
                    ax[3].fill(v[:, 0], v[:, 1], color=P.AQUA if len(reg) == 6 else P.ORANGE, alpha=0.35, lw=0)
        ax[3].set_xlim(0, 127)
        ax[3].set_ylim(127, 0)
    P.show_image(ax[4], img, "5  Predicted reliability map")
    im = ax[4].imshow(qmap, cmap="RdYlGn", vmin=0.5, vmax=1.0, alpha=0.45)
    cb = fig.colorbar(im, ax=ax[4], fraction=0.046, pad=0.02)
    cb.set_label("expected local F1", fontsize=8)
    fig.suptitle("Pipeline: image → AI cone detection → mosaic metrics → quality-aware analysis", y=1.02, fontsize=12)
    fig.text(0.5, -0.02, "* scored away from the 3 µm image edge, as is standard", ha="center", fontsize=8, color=P.INK2)
    fig.savefig(FIG / "fig1_pipeline.png")
    plt.close(fig)

    # 4b. detection examples across severity
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.8))
    for a, (s, q, seed) in zip(ax, [(0.0, 0.2, 31), (0.3, 0.3, 32), (0.6, 0.35, 33), (0.9, 0.4, 34)]):
        loc = make_location(0.5, 128, seed=seed)
        img, gt, _ = acquire(loc, severity=s, quality=q, seed=seed)
        pred, _ = find_peaks(predict_heatmap(model, img), tau)
        pairs = match_points(pred, gt, default_match_distance(gt))
        f1 = detection_scores(pred, gt, img.shape)["f1"]
        P.show_image(a, img, f"severity {s:.1f}   ·   F1 = {f1:.2f}")
        P.overlay_matches(a, pred, gt, pairs)
    ax[0].legend(loc="lower left", fontsize=7, framealpha=0.85, frameon=True)
    fig.suptitle("U-Net detections on held-out simulated images (healthy → advanced RP)", y=1.02)
    fig.savefig(FIG / "fig2_detection_examples.png")
    plt.close(fig)

    # 4c. robustness to disease severity
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8), sharex=True)
    for name, label in (("unet", "U-Net (ours)"), ("classical", "Classical baseline")):
        for a, metric, title in zip(ax, ("f1", "precision", "recall"), ("F1 (Dice)", "Precision", "Recall")):
            g = df.groupby("severity")[f"{name}_{metric}"]
            m, se = g.mean(), g.std() / np.sqrt(g.count())
            a.plot(m.index, m.values, "-o", ms=6, color=P.METHOD_COLORS[label], label=label)
            a.fill_between(m.index, m - 1.96 * se, m + 1.96 * se, color=P.METHOD_COLORS[label], alpha=0.15, lw=0)
            a.set_title(title)
            a.set_xlabel("Simulated RP severity")
    ax[0].set_ylabel("Mean over 60 test images (95% CI)")
    ax[0].legend(loc="lower left")
    fig.suptitle("Detection accuracy vs. disease severity (simulated data)", y=1.03)
    fig.savefig(FIG / "fig3_detection_vs_severity.png")
    plt.close(fig)

    # 4d. density agreement
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    ok = df["unet_density"].notna()
    g, u = df.loc[ok, "gt_density"] / 1000, df.loc[ok, "unet_density"] / 1000
    sc_ = ax[0].scatter(g, u, c=df.loc[ok, "severity"], cmap="viridis", vmin=0, vmax=0.9, s=16, edgecolor="white", lw=0.4)
    lim = [0, max(g.max(), u.max()) * 1.05]
    ax[0].plot(lim, lim, color=P.INK2, lw=1, ls="--")
    ax[0].set(xlim=lim, ylim=lim, xlabel="True density (×1000 cells/mm²)", ylabel="AI density (×1000 cells/mm²)")
    ax[0].set_title(f"Agreement (r = {dens['unet']['pearson_r']:.3f})")
    fig.colorbar(sc_, ax=ax[0], label="simulated RP severity", fraction=0.05, pad=0.02)
    mean_, diff = (g + u) / 2, 100 * (u - g) / g
    ax[1].scatter(mean_, diff, s=14, color=P.BLUE, alpha=0.6, edgecolor="white", lw=0.4)
    for yv, ls in ((dens["unet"]["bias_pct"], "-"), *((v, "--") for v in dens["unet"]["loa_pct"])):
        ax[1].axhline(yv, color=P.INK2, ls=ls, lw=1)
    ax[1].set(xlabel="Mean density (×1000 cells/mm²)", ylabel="AI − true (%)")
    lo, hi = dens["unet"]["loa_pct"]
    ax[1].set_title(f"Bland–Altman: bias {dens['unet']['bias_pct']:+.1f}%, LoA [{lo:+.1f}, {hi:+.1f}]%")
    fig.suptitle("Cone density from U-Net detections vs. ground truth (simulated test set)")
    fig.savefig(FIG / "fig4_density_agreement.png")
    plt.close(fig)

    # 4e. quality model
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].scatter(qt["q_pred"], qt["local_f1"], s=6, alpha=0.35, color=P.BLUE, edgecolor="none")
    ax[0].plot([0.4, 1], [0.4, 1], color=P.INK2, lw=1, ls="--")
    ax[0].axvline(q_thr, color=P.ORANGE, lw=1.5)
    ax[0].set(xlim=(0.4, 1.01), ylim=(0.0, 1.02), xlabel="Predicted reliability (expected F1)", ylabel="Actual local F1")
    ax[0].set_title(f"Per-window reliability (Spearman ρ = {quality['spearman_rho']:.2f})")
    bins = [0, 0.8, 0.85, 0.9, 0.95, 0.98, 1.01]
    qt = qt.assign(bin=pd.cut(qt["q_pred"], bins))
    agg = qt.groupby("bin", observed=True)["local_f1"].agg(["mean", "count"])
    labels = [f"{b.left:.2f}–{min(b.right, 1):.2f}" for b in agg.index]
    ax[1].bar(range(len(agg)), agg["mean"], color=[P.ORANGE if b.left < q_thr else P.BLUE for b in agg.index], width=0.7)
    ax[1].set_xticks(range(len(agg)), labels, rotation=20)
    ax[1].set(ylim=(0, 1.15), xlabel="Predicted reliability bin", ylabel="Mean actual local F1")
    ax[1].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax[1].grid(axis="x", visible=False)
    ax[1].set_title("Rejected (orange) vs. accepted (blue) windows", pad=10)
    for k, (m, c) in enumerate(zip(agg["mean"], agg["count"])):
        ax[1].text(k, m + 0.02, f"{m:.2f}\nn={c}", ha="center", fontsize=8, color=P.INK)
    fig.suptitle("Learned selection of regions suitable for reliable analysis", y=1.02)
    fig.savefig(FIG / "fig5_quality_model.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
