"""Mouse-clustered mixed-effects modeling and Benjamini-Hochberg FDR helpers."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

GENOTYPES = ("WT", "Fmr1", "Cntnap2", "Shank3B")
MUTANTS = ("Fmr1", "Cntnap2", "Shank3B")


def fit_mouse_clustered_contrast(
    df: pd.DataFrame,
    y_col: str,
    cat_covariates: list[str] | None = None,
    ref_genotype: str = "WT",
    min_units_per_group: int = 15,
    min_mice_per_group: int = 4,
    group_col: str = "subject",
    probe_col: str = "probe_uid",
) -> dict[str, dict[str, Any]]:
    """Fit nested (probe in mouse) MixedLM comparing Fmr1, Cntnap2, Shank3B vs WT."""
    sub = df.dropna(subset=[y_col, "genotype", group_col]).copy()
    sub = sub[np.isfinite(sub[y_col].to_numpy(dtype=np.float64))]
    if sub.empty:
        return {}

    wt_sub = sub[sub["genotype"] == ref_genotype]
    n_wt_u = int(len(wt_sub))
    n_wt_m = int(wt_sub[group_col].nunique())
    if n_wt_u < min_units_per_group or n_wt_m < min_mice_per_group:
        return {}

    # Retain mutants meeting minimum mouse & unit sample counts
    valid_gens = [ref_genotype]
    for g in MUTANTS:
        gs = sub[sub["genotype"] == g]
        if len(gs) >= min_units_per_group and gs[group_col].nunique() >= min_mice_per_group:
            valid_gens.append(g)
    if len(valid_gens) < 2:
        return {}
    sub = sub[sub["genotype"].isin(valid_gens)].copy().reset_index(drop=True)

    # Guard covariates with >= 2 distinct levels in this subset
    cov_terms: list[str] = []
    for cov in cat_covariates or []:
        if cov in sub.columns and sub[cov].dropna().nunique() >= 2:
            cov_terms.append(f"C({cov})")

    rhs = f"C(genotype, Treatment('{ref_genotype}'))"
    if cov_terms:
        rhs += " + " + " + ".join(cov_terms)
    formula = f"{y_col} ~ {rhs}"

    fit_method = "mixedlm_nested"
    res_obj = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            use_vc = (
                probe_col in sub.columns
                and sub[probe_col].nunique() > sub[group_col].nunique()
                and sub[probe_col].nunique() >= 4
            )
            if use_vc:
                m_vc = smf.mixedlm(
                    formula,
                    data=sub,
                    groups=sub[group_col],
                    vc_formula={"probe": f"0 + C({probe_col})"},
                )
                r_vc = m_vc.fit(reml=False, method="lbfgs", disp=False)
                if getattr(r_vc, "converged", True) and np.all(np.isfinite(r_vc.bse)):
                    res_obj = r_vc
        except Exception:
            res_obj = None

        if res_obj is None:
            fit_method = "mixedlm_mouse"
            try:
                m_re = smf.mixedlm(formula, data=sub, groups=sub[group_col])
                r_re = m_re.fit(reml=False, method="lbfgs", disp=False)
                if getattr(r_re, "converged", True) and np.all(np.isfinite(r_re.bse)):
                    res_obj = r_re
            except Exception:
                res_obj = None

        if res_obj is None:
            fit_method = "ols_mouse_cluster"
            ols = smf.ols(formula, data=sub).fit(
                cov_type="cluster", cov_kwds={"groups": sub[group_col]}
            )
            res_obj = ols

    wt_mouse_means = wt_sub.groupby(group_col)[y_col].mean().to_numpy(dtype=np.float64)
    wt_mean = float(wt_sub[y_col].mean())
    wt_mouse_mean = float(np.mean(wt_mouse_means))

    out: dict[str, dict[str, Any]] = {}
    for g in valid_gens:
        if g == ref_genotype:
            continue
        term = f"C(genotype, Treatment('{ref_genotype}'))[T.{g}]"
        gs = sub[sub["genotype"] == g]
        g_mouse_means = gs.groupby(group_col)[y_col].mean().to_numpy(dtype=np.float64)
        _, mw_p = mannwhitneyu(g_mouse_means, wt_mouse_means, alternative="two-sided")

        beta = float(res_obj.params.get(term, np.nan))
        se = float(res_obj.bse.get(term, np.nan))
        pval = float(res_obj.pvalues.get(term, np.nan))
        out[g] = {
            "beta": beta,
            "se": se,
            "p_value": pval,
            "mouse_mean_mut": float(np.mean(g_mouse_means)),
            "mouse_mean_wt": wt_mouse_mean,
            "mouse_mean_diff": float(np.mean(g_mouse_means) - wt_mouse_mean),
            "unit_mean_mut": float(gs[y_col].mean()),
            "unit_mean_wt": wt_mean,
            "mouse_mw_p": float(mw_p),
            "n_units_mut": int(len(gs)),
            "n_units_wt": n_wt_u,
            "n_mice_mut": int(gs[group_col].nunique()),
            "n_mice_wt": n_wt_m,
            "model": fit_method,
        }
    return out


def apply_bh_fdr_to_records(
    records: list[dict[str, Any]],
    p_key: str = "p_value",
    q_key: str = "q_value",
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Apply Benjamini-Hochberg FDR adjustment across finite p-values in place."""
    valid_idx = [
        i for i, r in enumerate(records) if r.get(p_key) is not None and np.isfinite(r[p_key])
    ]
    for r in records:
        r[q_key] = None
        r["fdr_sig"] = False
    if not valid_idx:
        return records
    pvals = np.array([float(records[i][p_key]) for i in valid_idx], dtype=np.float64)
    _, qvals, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")
    for pos, idx in enumerate(valid_idx):
        q = float(qvals[pos])
        records[idx][q_key] = q
        records[idx]["fdr_sig"] = bool(q < alpha)
    return records
