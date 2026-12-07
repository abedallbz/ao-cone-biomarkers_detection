"""Statistics for imaging biomarkers: test-retest repeatability and longitudinal models."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def repeatability(df, value, unit="loc_id", rep="repeat"):
    """Test-retest repeatability from repeated acquisitions of the same location.

    Returns within-subject SD (Sw), coefficient of repeatability (CoR = 2.77 Sw, the
    difference that two measurements stay within for 95% of pairs; Bland & Altman, 1999)
    and the one-way random ICC(1,1).
    """
    wide = df.pivot_table(index=unit, columns=rep, values=value).dropna()
    if wide.shape[0] < 3 or wide.shape[1] < 2:
        return dict(sw=np.nan, cor=np.nan, icc=np.nan, n=int(wide.shape[0]))
    x = wide.to_numpy()
    n, k = x.shape
    grand = x.mean()
    msb = k * np.sum((x.mean(1) - grand) ** 2) / (n - 1)
    msw = np.sum((x - x.mean(1, keepdims=True)) ** 2) / (n * (k - 1))
    sw = float(np.sqrt(msw))
    return dict(sw=sw, cor=2.77 * sw, icc=float((msb - msw) / (msb + (k - 1) * msw)), n=int(n))


def longitudinal_model(df, value, time="time", group="group", ref="Control"):
    """Linear mixed model: value ~ time * group + eccentricity + (1 | location).

    Returns baseline group difference, annual change in the reference group and in the
    other group, the difference in annual change (interaction) with 95% CI and p-value.
    """
    d = df.dropna(subset=[value]).copy()
    formula = f"{value} ~ {time} * C({group}, Treatment('{ref}')) + C(ecc_mm)"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = smf.mixedlm(formula, d, groups=d["loc_id"]).fit(reml=True)
    other = [g for g in d[group].unique() if g != ref][0]
    g_term = f"C({group}, Treatment('{ref}'))[T.{other}]"
    i_term = f"{time}:{g_term}"
    ci = res.conf_int()
    # annual change in the patient group = time + interaction (variance from the covariance)
    cov = res.cov_params()
    slope_other = res.params[time] + res.params[i_term]
    se_other = float(np.sqrt(cov.loc[time, time] + cov.loc[i_term, i_term] + 2 * cov.loc[time, i_term]))
    return dict(
        baseline_diff=float(res.params[g_term]),
        baseline_diff_ci=[float(ci.loc[g_term, 0]), float(ci.loc[g_term, 1])],
        baseline_diff_p=float(res.pvalues[g_term]),
        slope_ref=float(res.params[time]),
        slope_other=float(slope_other),
        slope_other_ci=[float(slope_other - 1.96 * se_other), float(slope_other + 1.96 * se_other)],
        slope_diff=float(res.params[i_term]),
        slope_diff_ci=[float(ci.loc[i_term, 0]), float(ci.loc[i_term, 1])],
        slope_diff_p=float(res.pvalues[i_term]),
        n_obs=int(res.nobs),
    )


def summarize_table(rows):
    return pd.DataFrame(rows).set_index("metric")
