"""Simulated longitudinal study: RP patients vs. healthy controls.

    python scripts/03_cohort_study.py

Design (all simulated): 24 controls and 24 RP patients, 3 retinal locations each
(0.3, 0.6, 0.9 mm eccentricity), visits at 0, 1 and 2 years, and two repeat acquisitions at
baseline for test-retest repeatability. Every image goes through the full pipeline:
U-Net detection -> learned reliability map -> metrics in a fixed (registered) 64x64 µm ROI,
or the image is flagged 'ungradable'. A fixed ROI is used on purpose: picking the "best"
region separately at every visit would compare different patches of a patchy mosaic and
inflate test-retest variability (we tried it: see README).
A simulated microperimetry value is added to demonstrate structure-function analysis.

Writes results/cohort_measurements.csv, results/cohort.json and results/figures/fig6_cohort.png.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from conekit import plotting as P  # noqa: E402
from conekit.detect import find_peaks  # noqa: E402
from conekit.metrics import METRIC_LABELS, METRICS, crop_points, mosaic_metrics  # noqa: E402
from conekit.model import load_model, predict_heatmap  # noqa: E402
from conekit.quality import QualityModel, window_features  # noqa: E402
from conekit.simulate import UM_PER_PX, acquire, healthy_cone_density, make_location  # noqa: E402
from conekit.stats import longitudinal_model, repeatability  # noqa: E402

plt = P.plt
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
SIZE, ROI = 192, 128
ECCS = (0.3, 0.6, 0.9)
VISITS = (0, 1, 2)
N_PER_GROUP = 24
REJECT_BELOW = 0.9  # predicted ROI reliability below this -> image flagged ungradable


def subject_params(rng, group):
    if group == "Control":
        return dict(base=0.0, rate=0.0)
    return dict(base=rng.uniform(0.15, 0.55), rate=max(0.01, rng.normal(0.07, 0.025)))


def severity_at(p, ecc, t):
    if p["base"] == 0:
        return 0.0
    return float(np.clip(p["base"] * (0.6 + 0.7 * ecc) + p["rate"] * t * (0.7 + 0.6 * ecc), 0, 0.98))


def main():
    P.set_style()
    tau = json.load(open(RES / "evaluation.json"))["unet_threshold"]
    model = load_model(ROOT / "weights" / "cone_unet.pt")
    qm = QualityModel.load(ROOT / "weights" / "quality_model.pkl")
    rng = np.random.default_rng(2026)

    rows = []
    for g_i, group in enumerate(("Control", "RP")):
        for s in range(N_PER_GROUP):
            sid = f"{group[0]}{s:02d}"
            p = subject_params(rng, group)
            for ecc in ECCS:
                loc = make_location(ecc, SIZE, seed=int(rng.integers(2**31)))
                for t in VISITS:
                    for rep in (0, 1) if t == 0 else (0,):
                        sev = severity_at(p, ecc, t)
                        q = rng.beta(2.0, 5.0) if group == "Control" else rng.beta(2.4, 4.0)
                        img, gt, info = acquire(loc, sev, q, seed=int(rng.integers(2**31)))
                        prob = predict_heatmap(model, img)
                        pred, vals = find_peaks(prob, tau)
                        wf = window_features(img, prob, pred, vals)
                        wf["q_pred"] = qm.predict(wf)
                        y0 = x0 = (SIZE - ROI) // 2  # same anatomical region at every visit
                        inroi = (wf.y >= y0) & (wf.x >= x0) & (wf.y + 64 <= y0 + ROI) & (wf.x + 64 <= x0 + ROI)
                        roi_q = float(wf.loc[inroi, "q_pred"].mean())
                        row = dict(
                            subject=sid, group=group, ecc_mm=ecc, loc_id=f"{sid}_{ecc}", time=t, repeat=rep,
                            severity=sev, image_quality=q, roi_quality=roi_q, gradable=roi_q >= REJECT_BELOW,
                        )
                        crop = img[y0 : y0 + ROI, x0 : x0 + ROI]
                        m_ai = mosaic_metrics(crop_points(pred, y0, x0, ROI, ROI), crop.shape, UM_PER_PX, crop)
                        m_gt = mosaic_metrics(crop_points(gt, y0, x0, ROI, ROI), crop.shape, UM_PER_PX, crop)
                        row.update({k: m_ai[k] for k in METRICS})
                        row.update({f"gt_{k}": m_gt[k] for k in METRICS})
                        # simulated microperimetry sensitivity (dB): depends on true cone survival
                        rel = max(m_gt["density"], 500.0) / healthy_cone_density(ecc)
                        row["sensitivity_db"] = float(np.clip(29 + 14 * np.log10(rel) + rng.normal(0, 1.5), 0, 36))
                        row["rel_density_ai"] = m_ai["density"] / healthy_cone_density(ecc)
                        rows.append(row)
        print(f"{group}: done", flush=True)

    df = pd.DataFrame(rows)
    df["log_density"] = np.log(df["density"])
    df.to_csv(RES / "cohort_measurements.csv", index=False)
    use = df[df["gradable"]].copy()

    # --- measurement validity inside the cohort -------------------------------------------
    err_auto = 100 * (df["density"] - df["gt_density"]) / df["gt_density"]
    g = df["gradable"]
    validity = dict(
        n_images=len(df),
        n_ungradable=int((~g).sum()),
        density_abs_err_pct_gradable=float(err_auto[g].abs().mean()),
        density_icc_ai_vs_truth=float(np.corrcoef(df.loc[g, "density"], df.loc[g, "gt_density"])[0, 1]),
        density_abs_err_pct_flagged_ungradable=float(err_auto[~g].abs().mean()) if (~g).any() else None,
    )

    # --- repeatability and longitudinal change per metric ---------------------------------------
    base = use[use["time"] == 0]
    long = use[use["repeat"] == 0]
    table = []
    for m in METRICS:
        col = "log_density" if m == "density" else m
        rep = repeatability(base, col)
        lm = longitudinal_model(long, col)
        sr = abs(lm["slope_other"]) / rep["sw"] if rep["sw"] > 0 else np.nan
        table.append(
            dict(
                metric=m,
                label=METRIC_LABELS[m],
                baseline_diff=lm["baseline_diff"],
                baseline_p=lm["baseline_diff_p"],
                rp_change_per_year=lm["slope_other"],
                rp_change_ci=lm["slope_other_ci"],
                control_change_per_year=lm["slope_ref"],
                slope_diff_p=lm["slope_diff_p"],
                within_sd=rep["sw"],
                cor=rep["cor"],
                icc=rep["icc"],
                responsiveness=sr,
                years_to_exceed_cor=rep["cor"] / abs(lm["slope_other"]) if lm["slope_other"] else np.nan,
            )
        )
    tab = pd.DataFrame(table).sort_values("responsiveness", ascending=False)
    rho_sf = spearmanr(long.loc[long.group == "RP", "rel_density_ai"], long.loc[long.group == "RP", "sensitivity_db"])[0]
    out = dict(
        design=dict(n_per_group=N_PER_GROUP, eccentricities_mm=ECCS, visits_years=VISITS, roi_um=ROI * UM_PER_PX),
        validity=validity,
        density_pct_change_per_year_rp=float(100 * (np.exp(tab.set_index("metric").loc["density", "rp_change_per_year"]) - 1)),
        density_cor_pct=float(100 * (np.exp(tab.set_index("metric").loc["density", "cor"]) - 1)),
        structure_function_spearman_rp=float(rho_sf),
        biomarkers=tab.to_dict(orient="records"),
    )
    with open(RES / "cohort.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    show = tab[["metric", "baseline_p", "rp_change_per_year", "slope_diff_p", "icc", "responsiveness", "years_to_exceed_cor"]]
    print(show.round(4).to_string(index=False))
    print(json.dumps({k: v for k, v in out.items() if k != "biomarkers"}, indent=1, default=float))

    # --- figure ---------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw=dict(width_ratios=[1, 1.1, 1]), layout="constrained")
    sub = long[long.ecc_mm == 0.6]
    for (sid, grp), d in sub.groupby(["subject", "group"]):
        d = d.sort_values("time")
        ax[0].plot(d["time"], d["density"] / 1000, color=P.GROUP_COLORS[grp], alpha=0.25, lw=1)
    for grp, d in sub.groupby("group"):
        m = d.groupby("time")["density"].mean() / 1000
        ax[0].plot(m.index, m.values, "-o", color=P.GROUP_COLORS[grp], lw=3, ms=8, label=f"{grp} (mean)")
    ax[0].set(xticks=VISITS, xlabel="Years from baseline", ylabel="AI cone density (×1000 cells/mm²)")
    ax[0].set_title("Cone density at 0.6 mm, per eye")
    ax[0].legend(loc="lower left")

    t2 = tab.sort_values("responsiveness")
    ax[1].barh(range(len(t2)), t2["responsiveness"], color=P.BLUE, height=0.6)
    ax[1].set_yticks(range(len(t2)), [METRIC_LABELS[m] for m in t2["metric"]], fontsize=9)
    for k, (r, yrs) in enumerate(zip(t2["responsiveness"], t2["years_to_exceed_cor"])):
        ax[1].text(r + 0.05, k, f"{r:.2f}  ({yrs:.1f} y)" if np.isfinite(yrs) and yrs < 50 else f"{r:.2f}", va="center", fontsize=8)
    ax[1].set_xlim(0, t2["responsiveness"].max() * 1.35)
    ax[1].set_xlabel("Annual change in RP ÷ test-retest SD  (years to exceed CoR)")
    ax[1].set_title("Which biomarker tracks progression best?")
    ax[1].grid(axis="y", visible=False)

    rp = long[long.group == "RP"]
    ax[2].scatter(100 * rp["rel_density_ai"], rp["sensitivity_db"], s=14, color=P.ORANGE, alpha=0.6, edgecolor="white", lw=0.4)
    ax[2].set(xlabel="AI cone density (% of healthy norm)", ylabel="Sensitivity (dB, simulated)")
    ax[2].set_title(f"Structure–function demo (ρ = {rho_sf:.2f})")
    ax[2].text(0.02, 0.97, "function values are SIMULATED", transform=ax[2].transAxes, va="top", fontsize=8, color=P.INK2)
    fig.suptitle("Simulated longitudinal study: 24 RP patients vs. 24 controls, 3 locations, 2 years")
    fig.savefig(FIG / "fig6_cohort.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
