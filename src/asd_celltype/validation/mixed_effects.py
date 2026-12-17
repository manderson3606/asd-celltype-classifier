"""Mouse-clustered mixed-effects modeling, exact/Monte-Carlo mouse permutations, and BH-FDR helpers."""

from __future__ import annotations

import itertools
import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

GENOTYPES = ("WT", "Fmr1", "Cntnap2", "Shank3B")
MUTANTS = ("Fmr1", "Cntnap2", "Shank3B")


def _is_valid_mixedlm(
    res_obj: Any,
    terms: list[str],
    sub: pd.DataFrame,
    y_col: str,
    ols_ref: Any,
    is_nested: bool = False,
) -> tuple[bool, bool]:
    """Check MixedLM fit validity and detect singular random-effect boundaries or zeroed betas.

    Returns
    -------
    (is_valid, hit_boundary_or_collapse)
    """
    if not getattr(res_obj, "converged", False):
        return False, True

    try:
        fe = getattr(res_obj, "fe_params", res_obj.params)
        bse = res_obj.bse
        pvals = res_obj.pvalues
    except Exception:
        return False, True

    present_terms = [t for t in terms if t in fe.index and t in ols_ref.params.index]
    if not present_terms:
        return False, False

    for t in present_terms:
        if not (
            np.isfinite(float(fe[t]))
            and np.isfinite(float(bse.get(t, np.nan)))
            and float(bse.get(t, 0.0)) > 0.0
            and np.isfinite(float(pvals.get(t, np.nan)))
        ):
            return False, True

    # Detect singular random-effect variance boundary
    y_vals = sub[y_col].to_numpy(dtype=np.float64)
    y_var = float(np.var(y_vals)) if y_vals.size > 1 else 0.0
    var_floor = max(1e-8, 1e-6 * max(y_var, 1e-12))
    cov_re = getattr(res_obj, "cov_re", None)
    if cov_re is not None:
        arr_re = np.asarray(cov_re, dtype=np.float64)
        if arr_re.ndim == 2 and arr_re.shape[0] > 0:
            if float(np.min(np.diag(arr_re))) <= var_floor:
                return False, True
        elif arr_re.size > 0 and float(np.min(arr_re)) <= var_floor:
            return False, True

    if is_nested:
        vcomp = np.asarray(getattr(res_obj, "vcomp", []), dtype=np.float64)
        if vcomp.size > 0 and bool(np.any(vcomp <= 1e-8)):
            return False, True

    # Detect fixed-effect collapse near zero while OLS cluster reference is clearly non-zero
    for t in present_terms:
        fe_val = abs(float(fe[t]))
        ols_val = abs(float(ols_ref.params[t]))
        if fe_val < 1e-10 and ols_val > 1e-4:
            return False, True

    if all(abs(float(fe[t])) < 1e-10 for t in present_terms) and any(
        abs(float(ols_ref.params[t])) > 1e-6 for t in present_terms
    ):
        return False, True

    return True, False


def _fit_ols_and_mixedlm(
    sub: pd.DataFrame,
    formula: str,
    y_col: str,
    terms: list[str],
    group_col: str,
    probe_col: str,
) -> tuple[Any, str, bool]:
    """Fit cluster-robust OLS baseline, then try nested/mouse MixedLM with boundary rejection."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ols_ref = smf.ols(formula, data=sub).fit(
            cov_type="cluster", cov_kwds={"groups": sub[group_col]}
        )

        rejected_boundary = False
        use_vc = (
            probe_col in sub.columns
            and sub[probe_col].nunique() > sub[group_col].nunique()
            and sub[probe_col].nunique() >= 4
        )
        if use_vc:
            try:
                m_vc = smf.mixedlm(
                    formula,
                    data=sub,
                    groups=sub[group_col],
                    vc_formula={"probe": f"0 + C({probe_col})"},
                )
                r_vc = m_vc.fit(reml=True, method="lbfgs", disp=False)
                ok, hit_b = _is_valid_mixedlm(
                    r_vc, terms, sub, y_col, ols_ref, is_nested=True
                )
                rejected_boundary = rejected_boundary or hit_b
                if ok:
                    return r_vc, "mixedlm_nested", rejected_boundary
            except Exception:
                pass

        for opt in ("lbfgs", "powell"):
            try:
                m_re = smf.mixedlm(formula, data=sub, groups=sub[group_col])
                r_re = m_re.fit(reml=True, method=opt, disp=False)
                ok, hit_b = _is_valid_mixedlm(
                    r_re, terms, sub, y_col, ols_ref, is_nested=False
                )
                rejected_boundary = rejected_boundary or hit_b
                if ok:
                    return r_re, "mixedlm_mouse", rejected_boundary
            except Exception:
                continue

        return ols_ref, "ols_mouse_cluster", rejected_boundary


def _residualize_covariates(
    sub: pd.DataFrame,
    y_col: str,
    cat_covariates: list[str] | None,
    num_covariates: list[str] | None,
) -> np.ndarray:
    """Freedman-Lane residualization of y on nuisance covariates inside a subset."""
    y_vals = sub[y_col].to_numpy(dtype=np.float64)
    cov_terms: list[str] = []
    for cov in cat_covariates or []:
        if cov in sub.columns and sub[cov].dropna().nunique() >= 2:
            cov_terms.append(f"C({cov})")
    for cov in num_covariates or []:
        if cov in sub.columns and np.std(sub[cov].to_numpy(dtype=np.float64)) > 1e-12:
            cov_terms.append(cov)
    if not cov_terms:
        return y_vals
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ols_cov = smf.ols(f"{y_col} ~ " + " + ".join(cov_terms), data=sub).fit()
            return np.asarray(ols_cov.resid, dtype=np.float64)
        except Exception:
            return y_vals


def _welch_abs_t_from_mask(
    mask_mut: np.ndarray,
    vals: np.ndarray,
) -> np.ndarray:
    """Vectorized two-sample absolute Welch t-statistic across boolean selection rows (B, N)."""
    n1 = int(np.sum(mask_mut[0]))
    n0 = int(vals.size - n1)
    tot_sum = float(np.sum(vals))
    tot_sumsq = float(np.sum(vals * vals))

    sum1 = mask_mut @ vals
    sumsq1 = mask_mut @ (vals * vals)
    mean1 = sum1 / n1
    var1 = np.maximum((sumsq1 - (sum1 * sum1) / n1) / max(n1 - 1, 1), 0.0)

    sum0 = tot_sum - sum1
    sumsq0 = tot_sumsq - sumsq1
    mean0 = sum0 / n0
    var0 = np.maximum((sumsq0 - (sum0 * sum0) / n0) / max(n0 - 1, 1), 0.0)

    denom = np.sqrt(np.maximum(var1 / n1 + var0 / n0, 1e-24))
    t_abs = np.abs(mean1 - mean0) / denom
    # Guard zero-variance identical vectors
    t_abs = np.where(np.abs(mean1 - mean0) <= 1e-15, 0.0, t_abs)
    return t_abs


def mouse_permutation_pvalue(
    pair_df: pd.DataFrame,
    y_col: str,
    ref_genotype: str,
    mut_genotype: str,
    cat_covariates: list[str] | None = None,
    num_covariates: list[str] | None = None,
    group_col: str = "subject",
    n_perm: int = 5000,
    seed: int = 42,
) -> tuple[float, bool, int]:
    """Exact or Monte-Carlo mouse-level Welch t permutation test (Freedman-Lane covariates)."""
    if n_perm <= 0:
        return float("nan"), False, 0
    sub = pair_df[pair_df["genotype"].isin([ref_genotype, mut_genotype])].copy().reset_index(drop=True)
    if sub.empty:
        return float("nan"), False, 0

    resid = _residualize_covariates(sub, y_col, cat_covariates, num_covariates)
    sub = sub.assign(_perm_y=resid)
    m_agg = sub.groupby([group_col, "genotype"], as_index=False)["_perm_y"].mean()
    is_mut = (m_agg["genotype"] == mut_genotype).to_numpy(dtype=bool)
    vals = m_agg["_perm_y"].to_numpy(dtype=np.float64)

    n1 = int(np.sum(is_mut))
    n_tot = int(vals.size)
    n0 = n_tot - n1
    if n1 < 2 or n0 < 2:
        return float("nan"), False, 0

    t_obs = float(_welch_abs_t_from_mask(is_mut[None, :], vals)[0])
    total_combs = math.comb(n_tot, n1)

    if total_combs <= n_perm:
        masks = np.zeros((total_combs, n_tot), dtype=np.float64)
        for row_i, comb in enumerate(itertools.combinations(range(n_tot), n1)):
            masks[row_i, list(comb)] = 1.0
        t_all = _welch_abs_t_from_mask(masks, vals)
        count = int(np.sum(t_all >= t_obs - 1e-12))
        return float(count / total_combs), True, total_combs

    rng = np.random.default_rng(seed)
    idx = np.argpartition(rng.random((n_perm, n_tot)), n1, axis=1)[:, :n1]
    masks = np.zeros((n_perm, n_tot), dtype=np.float64)
    masks[np.arange(n_perm)[:, None], idx] = 1.0
    t_all = _welch_abs_t_from_mask(masks, vals)
    count = int(np.sum(t_all >= t_obs - 1e-12))
    return float((1 + count) / (n_perm + 1)), False, n_perm


def fit_mouse_clustered_contrast(
    df: pd.DataFrame,
    y_col: str,
    cat_covariates: list[str] | None = None,
    num_covariates: list[str] | None = None,
    ref_genotype: str = "WT",
    min_units_per_group: int = 15,
    min_mice_per_group: int = 4,
    group_col: str = "subject",
    probe_col: str = "probe_uid",
    n_perm: int = 5000,
    perm_seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Fit nested MixedLM with singular-boundary rejection + mouse-level permutation test."""
    drop_cols = [y_col, "genotype", group_col] + [c for c in (num_covariates or []) if c in df.columns]
    sub = df.dropna(subset=drop_cols).copy()
    sub = sub[np.isfinite(sub[y_col].to_numpy(dtype=np.float64))]
    if sub.empty:
        return {}

    wt_sub = sub[sub["genotype"] == ref_genotype]
    n_wt_u = int(len(wt_sub))
    n_wt_m = int(wt_sub[group_col].nunique())
    if n_wt_u < min_units_per_group or n_wt_m < min_mice_per_group:
        return {}

    valid_gens = [ref_genotype]
    for g in MUTANTS:
        gs = sub[sub["genotype"] == g]
        if len(gs) >= min_units_per_group and gs[group_col].nunique() >= min_mice_per_group:
            valid_gens.append(g)
    if len(valid_gens) < 2:
        return {}
    sub = sub[sub["genotype"].isin(valid_gens)].copy().reset_index(drop=True)

    cov_terms: list[str] = []
    for cov in cat_covariates or []:
        if cov in sub.columns and sub[cov].dropna().nunique() >= 2:
            cov_terms.append(f"C({cov})")
    for cov in num_covariates or []:
        if cov in sub.columns and np.std(sub[cov].to_numpy(dtype=np.float64)) > 1e-12:
            cov_terms.append(cov)

    rhs = f"C(genotype, Treatment('{ref_genotype}'))"
    if cov_terms:
        rhs += " + " + " + ".join(cov_terms)
    formula = f"{y_col} ~ {rhs}"
    terms = [f"C(genotype, Treatment('{ref_genotype}'))[T.{g}]" for g in valid_gens if g != ref_genotype]

    res_obj, fit_method, rejected_boundary = _fit_ols_and_mixedlm(
        sub, formula, y_col, terms, group_col=group_col, probe_col=probe_col
    )

    wt_mouse_means = wt_sub.groupby(group_col)[y_col].mean().to_numpy(dtype=np.float64)
    wt_mean = float(wt_sub[y_col].mean())
    wt_mouse_mean = float(np.mean(wt_mouse_means))

    out: dict[str, dict[str, Any]] = {}
    for g_idx, g in enumerate(valid_gens):
        if g == ref_genotype:
            continue
        term = f"C(genotype, Treatment('{ref_genotype}'))[T.{g}]"
        gs = sub[sub["genotype"] == g]
        g_mouse_means = gs.groupby(group_col)[y_col].mean().to_numpy(dtype=np.float64)
        _, mw_p = mannwhitneyu(g_mouse_means, wt_mouse_means, alternative="two-sided")

        beta = float(res_obj.params.get(term, np.nan))
        se = float(res_obj.bse.get(term, np.nan))
        pval = float(res_obj.pvalues.get(term, np.nan))
        perm_p, perm_exact, actual_n_perm = mouse_permutation_pvalue(
            sub,
            y_col,
            ref_genotype=ref_genotype,
            mut_genotype=g,
            cat_covariates=cat_covariates,
            num_covariates=num_covariates,
            group_col=group_col,
            n_perm=n_perm,
            seed=perm_seed + g_idx,
        )
        out[g] = {
            "beta": beta,
            "se": se,
            "p_value": pval,
            "perm_p": perm_p,
            "perm_exact": perm_exact,
            "n_perm": actual_n_perm,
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
            "mixedlm_rejected_boundary": bool(rejected_boundary),
        }
    return out


def _interaction_perm_t(
    cell_df: pd.DataFrame,
    mut_mice_set: set[str],
    ref_region: str,
    target_region: str,
    group_col: str,
    region_col: str,
) -> float:
    is_m = cell_df[group_col].isin(mut_mice_set).to_numpy()
    is_t = (cell_df[region_col] == target_region).to_numpy()
    vals = cell_df["_perm_y"].to_numpy(dtype=np.float64)

    def _ms(mask: np.ndarray) -> tuple[float, float]:
        v = vals[mask]
        if v.size < 2:
            return (float(v[0]) if v.size == 1 else np.nan), 0.0
        return float(np.mean(v)), float(np.var(v, ddof=1) / v.size)

    mt_m, mt_v = _ms(is_m & is_t)
    mr_m, mr_v = _ms(is_m & ~is_t)
    wt_m, wt_v = _ms(~is_m & is_t)
    wr_m, wr_v = _ms(~is_m & ~is_t)
    if any(not np.isfinite(x) for x in (mt_m, mr_m, wt_m, wr_m)):
        return np.nan
    diff = (mt_m - mr_m) - (wt_m - wr_m)
    se = math.sqrt(max(mt_v + mr_v + wt_v + wr_v, 1e-24))
    return abs(diff) / se


def fit_region_genotype_interaction(
    df: pd.DataFrame,
    y_col: str,
    cat_covariates: list[str] | None = None,
    ref_genotype: str = "WT",
    region_col: str = "reg_code",
    ref_region: str = "Visual",
    target_region: str = "Frontal",
    group_col: str = "subject",
    probe_col: str = "probe_uid",
    n_perm: int = 5000,
    perm_seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Hardened Genotype x Region MixedLM interaction with boundary fallback and mouse permutations."""
    s_y = df.dropna(subset=[y_col, "genotype", region_col, group_col]).copy()
    s_y = s_y[np.isfinite(s_y[y_col].to_numpy(dtype=np.float64))].reset_index(drop=True)
    if len(s_y) < 30 or s_y[group_col].nunique() < 6:
        return {}

    cov_terms: list[str] = []
    for cov in cat_covariates or []:
        if cov in s_y.columns and s_y[cov].dropna().nunique() >= 2:
            cov_terms.append(f"C({cov})")

    formula = f"{y_col} ~ C(genotype, Treatment('{ref_genotype}')) * C({region_col}, Treatment('{ref_region}'))"
    if cov_terms:
        formula += " + " + " + ".join(cov_terms)
    terms = [
        f"C(genotype, Treatment('{ref_genotype}'))[T.{g}]:C({region_col}, Treatment('{ref_region}'))[T.{target_region}]"
        for g in MUTANTS
    ]
    res_obj, fit_method, rejected_boundary = _fit_ols_and_mixedlm(
        s_y, formula, y_col, terms, group_col=group_col, probe_col=probe_col
    )

    out: dict[str, dict[str, Any]] = {}
    for g_idx, g in enumerate(MUTANTS):
        term = (
            f"C(genotype, Treatment('{ref_genotype}'))[T.{g}]:"
            f"C({region_col}, Treatment('{ref_region}'))[T.{target_region}]"
        )
        if term not in res_obj.params.index:
            continue

        pair = s_y[s_y["genotype"].isin([ref_genotype, g])].copy().reset_index(drop=True)
        resid = _residualize_covariates(pair, y_col, cat_covariates, None)
        pair = pair.assign(_perm_y=resid)
        cell_df = pair.groupby([group_col, region_col, "genotype"], as_index=False)["_perm_y"].mean()
        mut_mice = sorted(cell_df[cell_df["genotype"] == g][group_col].unique().tolist())
        all_mice = sorted(cell_df[group_col].unique().tolist())

        perm_p = float("nan")
        perm_exact = False
        actual_perm = 0
        if len(mut_mice) >= 2 and (len(all_mice) - len(mut_mice)) >= 2:
            t_obs = _interaction_perm_t(
                cell_df, set(mut_mice), ref_region, target_region, group_col, region_col
            )
            if np.isfinite(t_obs):
                total_combs = math.comb(len(all_mice), len(mut_mice))
                if total_combs <= n_perm:
                    cnt = 0
                    for comb in itertools.combinations(all_mice, len(mut_mice)):
                        tp = _interaction_perm_t(
                            cell_df, set(comb), ref_region, target_region, group_col, region_col
                        )
                        if np.isfinite(tp) and tp >= t_obs - 1e-12:
                            cnt += 1
                    perm_p = float(cnt / total_combs)
                    perm_exact = True
                    actual_perm = total_combs
                else:
                    rng = np.random.default_rng(perm_seed + g_idx)
                    cnt = 0
                    valid_draws = 0
                    all_arr = np.array(all_mice, dtype=object)
                    for _ in range(n_perm):
                        chosen = set(rng.choice(all_arr, size=len(mut_mice), replace=False).tolist())
                        tp = _interaction_perm_t(
                            cell_df, chosen, ref_region, target_region, group_col, region_col
                        )
                        if np.isfinite(tp):
                            valid_draws += 1
                            if tp >= t_obs - 1e-12:
                                cnt += 1
                    if valid_draws > 0:
                        perm_p = float((1 + cnt) / (valid_draws + 1))
                        actual_perm = valid_draws

        out[g] = {
            "interaction_beta": float(res_obj.params[term]),
            "se": float(res_obj.bse[term]),
            "p_value": float(res_obj.pvalues[term]),
            "perm_p": perm_p,
            "perm_exact": perm_exact,
            "n_perm": actual_perm,
            "model": fit_method,
            "mixedlm_rejected_boundary": bool(rejected_boundary),
            "n_units": int(len(s_y)),
            "n_mice": int(s_y[group_col].nunique()),
        }
    return out


def apply_bh_fdr_to_records(
    records: list[dict[str, Any]],
    p_key: str = "p_value",
    q_key: str = "q_value",
    sig_key: str = "fdr_sig",
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Apply Benjamini-Hochberg FDR adjustment across finite p-values in place."""
    valid_idx = [
        i for i, r in enumerate(records) if r.get(p_key) is not None and np.isfinite(r[p_key])
    ]
    for r in records:
        r[q_key] = None
        r[sig_key] = False
    if not valid_idx:
        return records
    pvals = np.array([float(records[i][p_key]) for i in valid_idx], dtype=np.float64)
    _, qvals, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")
    for pos, idx in enumerate(valid_idx):
        q = float(qvals[pos])
        records[idx][q_key] = q
        records[idx][sig_key] = bool(q < alpha)
    return records
