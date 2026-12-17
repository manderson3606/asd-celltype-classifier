"""Stage 2.5 rate-invariant monosynaptic CCG efficacy extraction, rate-covariate, & LOMO audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from asd_celltype.data.ibl_autism import _local_dataset_path, ensure_ibl_cache
from asd_celltype.labeling.ccg import (
    _compute_pair_ccg_counts,
    _hollow_gaussian_kernel,
    _jitter_baseline,
)
from asd_celltype.validation.mixed_effects import (
    apply_bh_fdr_to_records,
    fit_mouse_clustered_contrast,
)


def compute_rate_invariant_ccg_metrics(
    st_pre: np.ndarray,
    st_post: np.ndarray,
    sign: str,
    cfg_ccg: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Compute rate-invariant EXC transmission probability and INH fractional suppression for one pair."""
    p = cfg_ccg or {}
    max_lag_ms = float(p.get("max_lag_ms", 25.0))
    bin_size_ms = float(p.get("bin_size_ms", 0.5))
    jitter_sigma_ms = float(p.get("jitter_sigma_ms", 5.0))
    mono_lo, mono_hi = p.get("monosynaptic_window_ms", [1.0, 4.0])

    n_half = int(round(max_lag_ms / bin_size_ms))
    n_bins = 2 * n_half + 1
    lags_ms = np.linspace(-max_lag_ms, max_lag_ms, n_bins)
    mono_pos_mask = (lags_ms >= mono_lo) & (lags_ms <= mono_hi)
    zero_mask = np.abs(lags_ms) <= 0.5
    outer_mask = np.abs(lags_ms) >= 10.0

    kernel = _hollow_gaussian_kernel(jitter_sigma_ms / bin_size_ms)
    sp1 = np.ascontiguousarray(np.sort(st_pre.astype(np.float64)))
    sp2 = np.ascontiguousarray(np.sort(st_post.astype(np.float64)))
    counts_fwd = _compute_pair_ccg_counts(
        sp1, sp2, max_lag_ms / 1000.0, bin_size_ms / 1000.0, n_bins
    )

    counts_clean = counts_fwd.astype(np.float64)
    counts_clean[zero_mask] = np.median(counts_clean[~zero_mask])
    base_fwd = _jitter_baseline(counts_clean, kernel)

    c_pos = counts_fwd[mono_pos_mask].astype(np.float64)
    b_pos = base_fwd[mono_pos_mask].astype(np.float64)
    n_pre = float(max(sp1.size, 1))

    if sign == "EXC":
        z_exc = (c_pos - b_pos) / np.sqrt(np.maximum(b_pos, 1.0))
        idx = int(np.argmax(z_exc))
        peak_obs = float(c_pos[idx])
        peak_exp = float(b_pos[idx])
        win_obs = float(np.sum(c_pos))
        win_exp = float(np.sum(b_pos))
        excess_win = float(np.sum(np.maximum(c_pos - b_pos, 0.0)))
        trans_prob = excess_win / n_pre
        trans_prob_peak = max(peak_obs - peak_exp, 0.0) / n_pre
        return {
            "abs_z_recomputed": abs(float(z_exc[idx])),
            "peak_obs": peak_obs,
            "peak_exp": peak_exp,
            "win_obs": win_obs,
            "win_exp": win_exp,
            "excess_spikes_win": excess_win,
            "trans_prob": float(trans_prob),
            "trans_prob_peak": float(trans_prob_peak),
            "log10_trans_prob": float(np.log10(max(trans_prob, 1e-6))),
            "exc_gain_ratio": float(peak_obs / max(peak_exp, 1e-3)),
            "trough_obs": np.nan,
            "trough_exp": np.nan,
            "frac_supp_peak": np.nan,
            "frac_supp_win": np.nan,
            "inh_trans_prob": np.nan,
            "baseline_expected_bin": peak_exp,
            "sqrt_baseline_expected": float(np.sqrt(max(peak_exp, 1e-6))),
        }

    outer_med = float(np.median(counts_fwd[outer_mask]))
    b_inh = np.minimum(b_pos, max(outer_med * 1.25, 1.0))
    z_inh = (c_pos - b_inh) / np.sqrt(np.maximum(b_inh, 1.0))
    idx = int(np.argmin(z_inh))
    trough_obs = float(c_pos[idx])
    trough_exp = float(b_inh[idx])
    supp_win = float(np.sum(np.maximum(b_inh - c_pos, 0.0)))
    frac_supp_peak = float(np.clip((trough_exp - trough_obs) / max(trough_exp, 1e-3), 0.0, 1.0))
    frac_supp_win = float(np.clip(supp_win / max(float(np.sum(b_inh)), 1e-3), 0.0, 1.0))
    return {
        "abs_z_recomputed": abs(float(z_inh[idx])),
        "peak_obs": np.nan,
        "peak_exp": np.nan,
        "win_obs": float(np.sum(c_pos)),
        "win_exp": float(np.sum(b_inh)),
        "excess_spikes_win": np.nan,
        "trans_prob": np.nan,
        "trans_prob_peak": np.nan,
        "log10_trans_prob": np.nan,
        "exc_gain_ratio": np.nan,
        "trough_obs": trough_obs,
        "trough_exp": trough_exp,
        "frac_supp_peak": frac_supp_peak,
        "frac_supp_win": frac_supp_win,
        "inh_trans_prob": float(supp_win / n_pre),
        "baseline_expected_bin": trough_exp,
        "sqrt_baseline_expected": float(np.sqrt(max(trough_exp, 1e-6))),
    }


def extract_rate_invariant_ccg_edges(
    cfg: dict[str, Any],
    df_units: pd.DataFrame | None = None,
    edges_df: pd.DataFrame | None = None,
    force_recompute: bool = False,
) -> pd.DataFrame:
    """Compute rate-invariant metrics for every cached Stage 2.4b CCG edge without raw waveform reloads."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    out_path = derived_dir / cfg["paths"].get("stage2_5_edges_file", "ibl_asd_ccg_edges_stage2_5.parquet")
    if out_path.exists() and not force_recompute:
        return pd.read_parquet(out_path)

    if df_units is None:
        df_units = pd.read_parquet(derived_dir / cfg["paths"]["asd_units_file"])
    if edges_df is None:
        edges_df = pd.read_parquet(derived_dir / cfg["paths"]["asd_ccg_edges_file"])

    fr_map = dict(zip(df_units["unit_id"], df_units["firing_rate_hz"]))
    cache_dir = Path(cfg["paths"]["ibl_cache_dir"])
    sessions, _ = ensure_ibl_cache(cache_dir)
    cfg_ccg = cfg.get("ccg", {})

    ed = edges_df.copy()
    ed["abs_z"] = np.abs(ed["z_score"].to_numpy(dtype=np.float64))
    ed["pre_fr_hz"] = ed["pre_unit_id"].map(fr_map).astype(float)
    ed["post_fr_hz"] = ed["post_unit_id"].map(fr_map).astype(float)
    ed["log10_pre_fr"] = np.log10(np.maximum(ed["pre_fr_hz"], 1e-3))
    ed["log10_post_fr"] = np.log10(np.maximum(ed["post_fr_hz"], 1e-3))

    # Extract probe_prefix from probe_uid = "{eid}_{probe_prefix}"
    ed_metrics: dict[int, dict[str, float]] = {}
    for puid, grp in ed.groupby("probe_uid"):
        eid = str(grp["eid"].iloc[0])
        prefix = str(puid)[len(eid) + 1 :]
        s_row = sessions.loc[eid]
        sp_times_path = _local_dataset_path(cache_dir, s_row, f"{prefix}/spikes.times.npy")
        sp_cl_path = _local_dataset_path(cache_dir, s_row, f"{prefix}/spikes.clusters.npy")
        if not sp_times_path.exists() or not sp_cl_path.exists():
            raise FileNotFoundError(f"Missing cached spike files on disk for {puid}: {sp_times_path}")

        sp_t = np.load(sp_times_path).astype(np.float64)
        sp_c = np.load(sp_cl_path).astype(np.int64)
        needed = set(grp["pre_cluster_id"].astype(int).tolist()) | set(
            grp["post_cluster_id"].astype(int).tolist()
        )
        mask_need = np.isin(sp_c, list(needed))
        sub_t = sp_t[mask_need]
        sub_c = sp_c[mask_need]
        order = np.argsort(sub_c, kind="mergesort")
        sub_t = sub_t[order]
        sub_c = sub_c[order]
        uniq_c, idx0, cnts = np.unique(sub_c, return_index=True, return_counts=True)
        spikes_map = {int(c): np.sort(sub_t[i0 : i0 + cnt]) for c, i0, cnt in zip(uniq_c, idx0, cnts)}

        for r_idx, row in grp.iterrows():
            st_pre = spikes_map[int(row["pre_cluster_id"])]
            st_post = spikes_map[int(row["post_cluster_id"])]
            ed_metrics[int(r_idx)] = compute_rate_invariant_ccg_metrics(
                st_pre, st_post, sign=str(row["sign"]), cfg_ccg=cfg_ccg
            )

    met_df = pd.DataFrame.from_dict(ed_metrics, orient="index").sort_index()
    enriched = pd.concat([ed.reset_index(drop=True), met_df.reset_index(drop=True)], axis=1)
    enriched.to_parquet(out_path, index=False)
    print(f"Saved Stage 2.5 rate-invariant CCG edges ({len(enriched)}) -> {out_path}")
    return enriched


def _spearman_rate_diagnostics(edges_df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sign, cols in [
        ("EXC", ["abs_z", "trans_prob", "log10_trans_prob", "exc_gain_ratio"]),
        ("INH", ["abs_z", "frac_supp_peak", "frac_supp_win", "inh_trans_prob"]),
    ]:
        sub = edges_df[edges_df["sign"] == sign]
        s_dict: dict[str, Any] = {"n_edges": int(len(sub))}
        for col in cols:
            s_dict[col] = {}
            for ref in ("sqrt_baseline_expected", "log10_pre_fr", "log10_post_fr"):
                pair = sub[[col, ref]].dropna()
                if len(pair) >= 5:
                    rho, pval = spearmanr(pair[col], pair[ref])
                    s_dict[col][ref] = {"rho": float(rho), "p": float(pval)}
        out[sign] = s_dict
    return out


def _lomo_and_rate_cov_check(
    ed_sub: pd.DataFrame,
    metric: str,
    genotype: str,
    n_perm: int,
) -> dict[str, Any]:
    pair_df = ed_sub[ed_sub["genotype"].isin(["WT", genotype])].copy()
    rc_res = fit_mouse_clustered_contrast(
        pair_df,
        metric,
        num_covariates=["log10_pre_fr", "log10_post_fr"],
        min_units_per_group=8,
        min_mice_per_group=3,
        n_perm=n_perm,
    ).get(genotype, {})

    mice = sorted(pair_df["subject"].unique().tolist())
    p_vals, perm_ps, betas = [], [], []
    per_mouse_means: dict[str, list[dict[str, Any]]] = {"WT": [], genotype: []}
    for gen_tag in ("WT", genotype):
        g_df = pair_df[pair_df["genotype"] == gen_tag]
        for m_id, m_grp in g_df.groupby("subject"):
            per_mouse_means[gen_tag].append(
                {
                    "subject": str(m_id),
                    "n_edges": int(len(m_grp)),
                    "mean": float(m_grp[metric].mean()),
                }
            )

    for drop_m in mice:
        sub_m = pair_df[pair_df["subject"] != drop_m]
        res_m = fit_mouse_clustered_contrast(
            sub_m,
            metric,
            min_units_per_group=5,
            min_mice_per_group=2,
            n_perm=min(n_perm, 2000),
        ).get(genotype)
        if res_m is not None:
            betas.append(float(res_m["beta"]))
            p_vals.append(float(res_m["p_value"]))
            perm_ps.append(float(res_m["perm_p"]))

    return {
        "rate_cov_beta": rc_res.get("beta"),
        "rate_cov_p": rc_res.get("p_value"),
        "rate_cov_perm_p": rc_res.get("perm_p"),
        "lomo_n_folds": len(betas),
        "lomo_sign_consistent": bool(betas and (all(b > 0 for b in betas) or all(b < 0 for b in betas))),
        "lomo_min_beta": float(min(betas)) if betas else None,
        "lomo_max_beta": float(max(betas)) if betas else None,
        "lomo_min_p": float(min(p_vals)) if p_vals else None,
        "lomo_max_p": float(max(p_vals)) if p_vals else None,
        "lomo_min_perm_p": float(min(perm_ps)) if perm_ps else None,
        "lomo_max_perm_p": float(max(perm_ps)) if perm_ps else None,
        "per_mouse_means": per_mouse_means,
    }


def audit_synaptic_efficacy(
    edges_enriched: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run rate-invariant CCG efficacy comparisons under mm_raw & wf_raw with permutation FDR & LOMO."""
    stats_cfg = cfg.get("stats", {})
    alpha = float(stats_cfg.get("fdr_alpha", 0.05))
    n_perm = int(stats_cfg.get("n_permutations", 5000))

    pair_defs = [
        ("EXC_to_INH", "EXC", ("EXC",), ("PV", "SST", "VIP"), ("abs_z", "trans_prob", "log10_trans_prob")),
        ("EXC_to_PV", "EXC", ("EXC",), ("PV",), ("abs_z", "trans_prob", "log10_trans_prob")),
        ("INH_to_EXC", "INH", ("PV", "SST", "VIP"), ("EXC",), ("abs_z", "frac_supp_peak", "frac_supp_win")),
        ("PV_to_EXC", "INH", ("PV",), ("EXC",), ("abs_z", "frac_supp_peak", "frac_supp_win")),
    ]

    all_records: dict[str, list[dict[str, Any]]] = {"mm_raw": [], "wf_raw": []}
    sensitivity_audits: list[dict[str, Any]] = []
    focal_targets = {
        ("Visual", "INH_to_EXC", "Cntnap2"),
        ("Frontal_All", "INH_to_EXC", "Cntnap2"),
        ("Visual", "EXC_to_INH", "Fmr1"),
    }

    for label_src, pre_col, post_col in [
        ("mm_raw", "pre_mm_raw", "post_mm_raw"),
        ("wf_raw", "pre_wf_raw", "post_wf_raw"),
    ]:
        for region in ("Visual", "Frontal_All"):
            reg_key = "Visual" if region == "Visual" else "Frontal"
            ed_r = edges_enriched[edges_enriched["pre_region"] == reg_key]
            for pname, sign_req, pre_set, post_set, metrics in pair_defs:
                ed_sub = ed_r[
                    (ed_r["sign"] == sign_req)
                    & (ed_r[pre_col].isin(pre_set))
                    & (ed_r[post_col].isin(post_set))
                ].copy()
                if ed_sub.empty:
                    continue
                for met in metrics:
                    res = fit_mouse_clustered_contrast(
                        ed_sub,
                        met,
                        min_units_per_group=8,
                        min_mice_per_group=3,
                        n_perm=n_perm,
                    )
                    for g, r in res.items():
                        rec = {
                            "label_source": label_src,
                            "region": region,
                            "pathway": pname,
                            "metric": met,
                            "genotype": g,
                            **r,
                        }
                        if (
                            label_src == "mm_raw"
                            and (
                                (region, pname, g) in focal_targets
                                or r["p_value"] < 0.05
                                or (r["perm_p"] is not None and r["perm_p"] < 0.05)
                            )
                        ):
                            aud = _lomo_and_rate_cov_check(ed_sub, met, g, n_perm=n_perm)
                            rec.update(
                                {
                                    "rate_cov_beta": aud["rate_cov_beta"],
                                    "rate_cov_p": aud["rate_cov_p"],
                                    "rate_cov_perm_p": aud["rate_cov_perm_p"],
                                    "lomo_sign_consistent": aud["lomo_sign_consistent"],
                                    "lomo_max_p": aud["lomo_max_p"],
                                    "lomo_max_perm_p": aud["lomo_max_perm_p"],
                                }
                            )
                            sensitivity_audits.append(
                                {
                                    "region": region,
                                    "pathway": pname,
                                    "metric": met,
                                    "genotype": g,
                                    **aud,
                                }
                            )
                        all_records[label_src].append(rec)

        # Apply BH-FDR per metric family (abs_z vs rate-invariant primary)
        for fam_metrics in (("abs_z",), ("trans_prob", "frac_supp_peak"), ("log10_trans_prob", "frac_supp_win")):
            fam_recs = [r for r in all_records[label_src] if r["metric"] in fam_metrics]
            apply_bh_fdr_to_records(fam_recs, p_key="p_value", q_key="q_value", sig_key="fdr_sig", alpha=alpha)
            apply_bh_fdr_to_records(
                fam_recs, p_key="perm_p", q_key="perm_q_value", sig_key="perm_fdr_sig", alpha=alpha
            )

    return {
        "spearman_rate_dependence": _spearman_rate_diagnostics(edges_enriched),
        "mm_raw": all_records["mm_raw"],
        "wf_raw": all_records["wf_raw"],
        "sensitivity_audits": sensitivity_audits,
    }
