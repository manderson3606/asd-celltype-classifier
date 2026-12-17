"""Gate 2.4b-2: Subtype-resolved ASD neurobiology (Test A firing/E:I & Test B prior encoding)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from asd_celltype.validation.mixed_effects import (
    GENOTYPES,
    MUTANTS,
    apply_bh_fdr_to_records,
    fit_mouse_clustered_contrast,
)

CONFIRMATORY_CLASSES = ("EXC", "PV", "SST", "INH")
REGIONS_TO_TEST = ("Visual", "Frontal_All", "MOs", "ACA")


def _select_cell_mask(df: pd.DataFrame, pred_col: str, cls_name: str) -> pd.Series:
    if cls_name == "INH":
        return df[pred_col].isin(["PV", "SST", "VIP"])
    return df[pred_col] == cls_name


def _select_region_mask(df: pd.DataFrame, region: str) -> pd.Series:
    if region == "Visual":
        return df["is_visual_cortex"] == True
    if region == "Frontal_All":
        return df["is_frontal_cortex"] == True
    if region == "MOs":
        return df["frontal_subregion"] == "MOs"
    if region == "ACA":
        return df["frontal_subregion"] == "ACA"
    raise ValueError(f"Unknown region: {region}")


def _covs_for_region(region: str) -> list[str]:
    if region == "Frontal_All":
        return ["layer", "frontal_subregion"]
    return ["layer"]


def _attach_derived_columns(df: pd.DataFrame, high_conf_thr: float) -> pd.DataFrame:
    out = df.copy()
    out["prior_prestim_sig"] = np.where(
        np.isfinite(out["prior_prestim_p_pseudo"]),
        (out["prior_prestim_p_pseudo"] < 0.05).astype(float),
        np.nan,
    )
    out["prior_stim_lowc_sig"] = np.where(
        np.isfinite(out["prior_stim_lowc_p_pseudo"]),
        (out["prior_stim_lowc_p_pseudo"] < 0.05).astype(float),
        np.nan,
    )
    out["high_conf_mm"] = out["maxprob_mm_raw"] >= high_conf_thr
    return out


def _run_unit_metric_family(
    df_all: pd.DataFrame,
    metrics: tuple[str, ...],
    classes: tuple[str, ...],
    regions: tuple[str, ...],
    min_u: int,
    min_m: int,
    alpha: float,
    apply_fdr: bool = True,
) -> list[dict[str, Any]]:
    """Run MixedLM + replication checks across Region x CellType x Metric x Mutant."""
    records: list[dict[str, Any]] = []
    df_strict = df_all[df_all["ibl_qc_tier"] == "strict_lbl1"]
    df_hc = df_all[df_all["high_conf_mm"]]

    for region in regions:
        rm_all = _select_region_mask(df_all, region)
        rm_str = _select_region_mask(df_strict, region)
        rm_hc = _select_region_mask(df_hc, region)
        covs = _covs_for_region(region)

        for cls_name in classes:
            cm_mm = _select_cell_mask(df_all, "pred_mm_raw", cls_name)
            cm_wf_same = _select_cell_mask(df_all, "pred_wf_raw", cls_name)
            cm_wf_broad = _select_cell_mask(
                df_all, "pred_wf_raw", "EXC" if cls_name == "EXC" else "INH"
            )
            cm_str = _select_cell_mask(df_strict, "pred_mm_raw", cls_name)
            cm_hc = _select_cell_mask(df_hc, "pred_mm_raw", cls_name)

            sub_mm = df_all[rm_all & cm_mm]
            sub_wf_same = df_all[rm_all & cm_wf_same]
            sub_wf_broad = df_all[rm_all & cm_wf_broad]
            sub_str = df_strict[rm_str & cm_str]
            sub_hc = df_hc[rm_hc & cm_hc]

            for y_col in metrics:
                res_mm = fit_mouse_clustered_contrast(
                    sub_mm, y_col, cat_covariates=covs, min_units_per_group=min_u, min_mice_per_group=min_m
                )
                if not res_mm:
                    continue
                res_wf_same = fit_mouse_clustered_contrast(
                    sub_wf_same, y_col, cat_covariates=covs, min_units_per_group=min_u, min_mice_per_group=min_m
                )
                res_wf_broad = fit_mouse_clustered_contrast(
                    sub_wf_broad, y_col, cat_covariates=covs, min_units_per_group=min_u, min_mice_per_group=min_m
                )
                res_str = fit_mouse_clustered_contrast(
                    sub_str, y_col, cat_covariates=covs, min_units_per_group=min_u, min_mice_per_group=min_m
                )
                res_hc = fit_mouse_clustered_contrast(
                    sub_hc, y_col, cat_covariates=covs, min_units_per_group=min_u, min_mice_per_group=min_m
                )

                for gen, r in res_mm.items():
                    sign_mm = np.sign(r["beta"])
                    wf_r = res_wf_same.get(gen) or res_wf_broad.get(gen)
                    str_r = res_str.get(gen)
                    hc_r = res_hc.get(gen)

                    dir_wf = bool(wf_r is not None and np.sign(wf_r["beta"]) == sign_mm)
                    dir_str = bool(str_r is not None and np.sign(str_r["beta"]) == sign_mm)
                    dir_hc = bool(hc_r is None or np.sign(hc_r["beta"]) == sign_mm)
                    # For frontal SST, require high-confidence check explicitly when powered
                    if region in ("Frontal_All", "MOs", "ACA") and cls_name == "SST":
                        hc_ok = bool(hc_r is not None and np.sign(hc_r["beta"]) == sign_mm and hc_r["p_value"] < 0.05)
                    else:
                        hc_ok = dir_hc

                    records.append(
                        {
                            "region": region,
                            "cell_type": cls_name,
                            "metric": y_col,
                            "genotype": gen,
                            **r,
                            "wf_raw_beta": wf_r["beta"] if wf_r else None,
                            "wf_raw_p": wf_r["p_value"] if wf_r else None,
                            "strict_beta": str_r["beta"] if str_r else None,
                            "strict_p": str_r["p_value"] if str_r else None,
                            "highconf_beta": hc_r["beta"] if hc_r else None,
                            "highconf_p": hc_r["p_value"] if hc_r else None,
                            "dir_match_wf_raw": dir_wf,
                            "dir_match_strict": dir_str,
                            "highconf_ok": hc_ok,
                        }
                    )

    if apply_fdr:
        apply_bh_fdr_to_records(records, alpha=alpha)
    else:
        for r in records:
            r["q_value"] = None
            r["fdr_sig"] = False

    for r in records:
        r["replicated_primary"] = bool(
            r.get("fdr_sig")
            and r["dir_match_wf_raw"]
            and r["dir_match_strict"]
            and r["highconf_ok"]
        )
    return records


def _run_probe_ei_ratios(df_all: pd.DataFrame, alpha: float) -> list[dict[str, Any]]:
    """Compute probe-level log10(EXC_FR / Subtype_FR) E:I ratios per region & genotype."""
    records: list[dict[str, Any]] = []
    for region in REGIONS_TO_TEST:
        df_r = df_all[_select_region_mask(df_all, region)]
        probe_rows = []
        for puid, grp in df_r.groupby("probe_uid"):
            exc = grp[grp["pred_mm_raw"] == "EXC"]["firing_rate_hz"]
            if len(exc) < 3:
                continue
            exc_mean = max(float(exc.mean()), 1e-4)
            pv = grp[grp["pred_mm_raw"] == "PV"]["firing_rate_hz"]
            sst = grp[grp["pred_mm_raw"] == "SST"]["firing_rate_hz"]
            inh = grp[grp["pred_mm_raw"].isin(["PV", "SST", "VIP"])]["firing_rate_hz"]
            probe_rows.append(
                {
                    "probe_uid": puid,
                    "subject": str(grp["subject"].iloc[0]),
                    "genotype": str(grp["genotype"].iloc[0]),
                    "log_ei_pv": float(np.log10(exc_mean / max(float(pv.mean()), 1e-4))) if len(pv) >= 1 else np.nan,
                    "log_ei_sst": float(np.log10(exc_mean / max(float(sst.mean()), 1e-4))) if len(sst) >= 1 else np.nan,
                    "log_ei_inh": float(np.log10(exc_mean / max(float(inh.mean()), 1e-4))) if len(inh) >= 1 else np.nan,
                }
            )
        if not probe_rows:
            continue
        p_df = pd.DataFrame(probe_rows)
        for col in ("log_ei_pv", "log_ei_sst", "log_ei_inh"):
            res = fit_mouse_clustered_contrast(p_df, col, min_units_per_group=5, min_mice_per_group=4)
            for g, r in res.items():
                records.append({"region": region, "metric": col, "genotype": g, **r})
    apply_bh_fdr_to_records(records, alpha=alpha)
    return records


def _run_synaptic_efficacy(df_all: pd.DataFrame, edges_df: pd.DataFrame, alpha: float) -> dict[str, Any]:
    """Compare within-probe monosynaptic EXC->INH, EXC->PV, INH->EXC, PV->EXC connection rates & z."""
    if edges_df.empty:
        return {"probe_conn_prob": [], "edge_strength": []}

    prob_records: list[dict[str, Any]] = []
    strength_records: list[dict[str, Any]] = []

    pair_defs = [
        ("EXC_to_INH", "EXC", "EXC", ("PV", "SST", "VIP")),
        ("EXC_to_PV", "EXC", "EXC", ("PV",)),
        ("INH_to_EXC", "INH", ("PV", "SST", "VIP"), ("EXC",)),
        ("PV_to_EXC", "INH", ("PV",), ("EXC",)),
    ]

    for region in ("Visual", "Frontal_All"):
        df_r = df_all[_select_region_mask(df_all, region)]
        ed_r = edges_df[edges_df["pre_region"] == ("Visual" if region == "Visual" else "Frontal")]

        for pname, sign_req, pre_set, post_set in pair_defs:
            pre_is = (pre_set,) if isinstance(pre_set, str) else tuple(pre_set)
            post_is = tuple(post_set)
            p_rows = []
            ed_sub = ed_r[
                (ed_r["sign"] == sign_req)
                & (ed_r["pre_mm_raw"].isin(pre_is))
                & (ed_r["post_mm_raw"].isin(post_is))
            ].copy()
            if not ed_sub.empty:
                ed_sub["abs_z"] = np.abs(ed_sub["z_score"])
                st_res = fit_mouse_clustered_contrast(
                    ed_sub, "abs_z", min_units_per_group=8, min_mice_per_group=3
                )
                for g, r in st_res.items():
                    strength_records.append({"region": region, "pathway": pname, "genotype": g, **r})

            edge_counts = ed_sub.groupby("probe_uid").size().to_dict() if not ed_sub.empty else {}
            for puid, grp in df_r.groupby("probe_uid"):
                n_pre = int(grp["pred_mm_raw"].isin(pre_is).sum())
                n_post = int(grp["pred_mm_raw"].isin(post_is).sum())
                if n_pre < 2 or n_post < 1:
                    continue
                n_cand = n_pre * n_post
                p_rows.append(
                    {
                        "probe_uid": puid,
                        "subject": str(grp["subject"].iloc[0]),
                        "genotype": str(grp["genotype"].iloc[0]),
                        "conn_prob": float(edge_counts.get(puid, 0)) / float(n_cand),
                    }
                )
            if p_rows:
                c_res = fit_mouse_clustered_contrast(
                    pd.DataFrame(p_rows), "conn_prob", min_units_per_group=5, min_mice_per_group=4
                )
                for g, r in c_res.items():
                    prob_records.append({"region": region, "pathway": pname, "genotype": g, **r})

    apply_bh_fdr_to_records(prob_records, alpha=alpha)
    apply_bh_fdr_to_records(strength_records, alpha=alpha)
    return {"probe_conn_prob": prob_records, "edge_strength": strength_records}


def _run_region_genotype_interactions(
    df_all: pd.DataFrame,
    metrics: tuple[str, ...],
    classes: tuple[str, ...],
    alpha: float,
) -> list[dict[str, Any]]:
    """Test Genotype x Region (Frontal vs Visual) MixedLM interaction for prior encoding."""
    df_vf = df_all[(df_all["is_visual_cortex"] == True) | (df_all["is_frontal_cortex"] == True)].copy()
    df_vf["reg_code"] = np.where(df_vf["is_frontal_cortex"] == True, "Frontal", "Visual")
    records: list[dict[str, Any]] = []

    for cls_name in classes:
        sub = df_vf[_select_cell_mask(df_vf, "pred_mm_raw", cls_name)].copy()
        for y_col in metrics:
            s_y = sub.dropna(subset=[y_col]).copy()
            s_y = s_y[np.isfinite(s_y[y_col].to_numpy(dtype=np.float64))]
            if len(s_y) < 40 or s_y["subject"].nunique() < 8:
                continue
            formula = f"{y_col} ~ C(genotype, Treatment('WT')) * C(reg_code, Treatment('Visual')) + C(layer)"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    fit = smf.mixedlm(formula, data=s_y, groups=s_y["subject"]).fit(
                        reml=False, method="lbfgs", disp=False
                    )
                    if not getattr(fit, "converged", True) or not np.all(np.isfinite(fit.bse)):
                        raise RuntimeError("fallback")
                    method = "mixedlm_mouse"
                except Exception:
                    fit = smf.ols(formula, data=s_y).fit(
                        cov_type="cluster", cov_kwds={"groups": s_y["subject"]}
                    )
                    method = "ols_mouse_cluster"

            for g in MUTANTS:
                term = f"C(genotype, Treatment('WT'))[T.{g}]:C(reg_code, Treatment('Visual'))[T.Frontal]"
                if term in fit.params.index:
                    records.append(
                        {
                            "cell_type": cls_name,
                            "metric": y_col,
                            "genotype": g,
                            "interaction_beta": float(fit.params[term]),
                            "se": float(fit.bse[term]),
                            "p_value": float(fit.pvalues[term]),
                            "model": method,
                            "n_units": int(len(s_y)),
                            "n_mice": int(s_y["subject"].nunique()),
                        }
                    )
    apply_bh_fdr_to_records(records, alpha=alpha)
    return records


def _plot_test_a(df_all: pd.DataFrame, ei_records: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.5), dpi=150)
    gen_list = list(GENOTYPES)
    gen_colors = {"WT": "#4d4d4d", "Fmr1": "#e41a1c", "Cntnap2": "#377eb8", "Shank3B": "#4daf4a"}
    classes = ["EXC", "PV", "SST"]

    for ax, reg, title in [
        (axes[0], "is_visual_cortex", "Visual Cortex Baseline Firing Rate"),
        (axes[1], "is_frontal_cortex", "Frontal Cortex Baseline Firing Rate"),
    ]:
        df_r = df_all[df_all[reg] == True]
        x = np.arange(len(classes))
        w = 0.19
        for gi, g in enumerate(gen_list):
            means, sems = [], []
            for cls in classes:
                mm = df_r[(df_r["genotype"] == g) & (df_r["pred_mm_raw"] == cls)].groupby("subject")["log10_firing_rate"].mean()
                means.append(float(mm.mean()) if len(mm) else np.nan)
                sems.append(float(mm.std() / np.sqrt(len(mm))) if len(mm) > 1 else 0.0)
            ax.bar(x + (gi - 1.5) * w, means, yerr=sems, width=w, label=g, color=gen_colors[g], capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels(classes)
        ax.set_ylabel("Mouse Mean log10(Firing Rate Hz)")
        ax.set_title(title)
        ax.legend(fontsize=8)

    # Panel 3: Probe-level E:I ratio effects (beta +/- SE vs WT)
    sub_ei = [r for r in ei_records if r["metric"] == "log_ei_pv" and r["region"] in ("Visual", "Frontal_All")]
    if sub_ei:
        labels = [f"{r['region']}\n{r['genotype']}{'*' if r.get('fdr_sig') else ''}" for r in sub_ei]
        betas = [r["beta"] for r in sub_ei]
        ses = [r["se"] for r in sub_ei]
        cols = [gen_colors[r["genotype"]] for r in sub_ei]
        xp = np.arange(len(sub_ei))
        axes[2].bar(xp, betas, yerr=ses, color=cols, capsize=3)
        axes[2].axhline(0.0, color="black", linestyle=":")
        axes[2].set_xticks(xp)
        axes[2].set_xticklabels(labels, fontsize=8)
        axes[2].set_ylabel("Delta log10(EXC/PV Firing Ratio vs WT)")
        axes[2].set_title("Probe-Level E:I Ratio Shifts (* BH-FDR < 0.05)")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_test_b(df_all: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), dpi=150)
    gen_list = list(GENOTYPES)
    gen_colors = {"WT": "#4d4d4d", "Fmr1": "#e41a1c", "Cntnap2": "#377eb8", "Shank3B": "#4daf4a"}
    classes = ["EXC", "PV", "SST", "INH"]

    for ax, reg_col, title in [
        (axes[0], "is_visual_cortex", "Visual: Pre-Stim Prior Z (vs 200 Pseudosessions)"),
        (axes[1], "is_frontal_cortex", "Frontal: Pre-Stim Prior Z (vs 200 Pseudosessions)"),
    ]:
        df_r = df_all[(df_all[reg_col] == True) & np.isfinite(df_all["prior_prestim_z_pseudo"])]
        x = np.arange(len(classes))
        w = 0.19
        for gi, g in enumerate(gen_list):
            means, sems = [], []
            for cls in classes:
                mask = _select_cell_mask(df_r, "pred_mm_raw", cls) & (df_r["genotype"] == g)
                mm = df_r[mask].groupby("subject")["prior_prestim_z_pseudo"].mean()
                means.append(float(mm.mean()) if len(mm) else np.nan)
                sems.append(float(mm.std() / np.sqrt(len(mm))) if len(mm) > 1 else 0.0)
            ax.bar(x + (gi - 1.5) * w, means, yerr=sems, width=w, label=g, color=gen_colors[g], capsize=3)
        ax.axhline(0.0, color="black", linestyle=":")
        ax.set_xticks(x)
        ax.set_xticklabels(classes)
        ax.set_ylabel("Mouse Mean Prior-Encoding Z")
        ax.set_title(title, fontsize=9.5)
        ax.legend(fontsize=8)

    # Panel 3: Fraction of significant prior-encoding units (p_pseudo < 0.05) Frontal - Visual shift
    x = np.arange(len(classes))
    w = 0.19
    for gi, g in enumerate(gen_list):
        diffs = []
        for cls in classes:
            f_sub = df_all[(df_all["is_frontal_cortex"] == True) & (df_all["genotype"] == g) & _select_cell_mask(df_all, "pred_mm_raw", cls)]
            v_sub = df_all[(df_all["is_visual_cortex"] == True) & (df_all["genotype"] == g) & _select_cell_mask(df_all, "pred_mm_raw", cls)]
            f_val = float(f_sub.groupby("subject")["prior_prestim_sig"].mean().mean() * 100.0) if not f_sub.empty else np.nan
            v_val = float(v_sub.groupby("subject")["prior_prestim_sig"].mean().mean() * 100.0) if not v_sub.empty else np.nan
            diffs.append(f_val - v_val)
        axes[2].bar(x + (gi - 1.5) * w, diffs, width=w, label=g, color=gen_colors[g])
    axes[2].axhline(0.0, color="black", linestyle=":")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(classes)
    axes[2].set_ylabel("Frontal minus Visual % Prior Units (p < 0.05)")
    axes[2].set_title("Visual -> Frontal Shift in Prior-Encoding Fraction", fontsize=9.5)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _format_summary_md(res: dict[str, Any]) -> str:
    lines = ["# Stage 2.4b Subtype-Resolved ASD Neurobiology Summary\n"]

    def _add_sec(title: str, rows: list[dict[str, Any]], sig_only: bool = False) -> None:
        lines.append(f"\n## {title}\n")
        sub = [r for r in rows if (r.get("fdr_sig") or r.get("p_value", 1.0) < 0.05)] if sig_only else rows
        if not sub:
            lines.append("- None reaching threshold.\n")
            return
        lines.append("| Region | CellType | Metric | Genotype | Beta +/- SE | p | BH-FDR q | wf_raw p | strict p | Replicated |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in sub[:40]:
            q_str = f"{r['q_value']:.3e}" if r.get("q_value") is not None else "n/a (expl.)"
            wf_str = f"{r['wf_raw_p']:.3e}" if r.get("wf_raw_p") is not None else "n/a"
            st_str = f"{r['strict_p']:.3e}" if r.get("strict_p") is not None else "n/a"
            lines.append(
                f"| {r['region']} | {r['cell_type']} | {r['metric']} | {r['genotype']} | "
                f"{r['beta']:+.3f} +/- {r['se']:.3f} | {r['p_value']:.3e} | {q_str} | "
                f"{wf_str} | {st_str} | {r.get('replicated_primary')} |"
            )

    _add_sec("Test A: Intrinsic Firing & Irregularity (FDR-sig or nominal p < 0.05)", res["test_a_firing"], sig_only=True)
    _add_sec("Test B: Drift-Corrected Prior Encoding (FDR-sig or nominal p < 0.05)", res["test_b_prior"], sig_only=True)
    _add_sec("Exploratory VIP Readout (Unadjusted)", res["exploratory_vip"], sig_only=True)

    lines.append("\n## Probe-Level E:I Balance & Synaptic Efficacy (Nominal p < 0.05 or FDR-sig)\n")
    for label, lst in [
        ("E:I Firing Ratios", res["test_a_ei_ratios"]),
        ("CCG Connection Probability", res["test_a_synaptic_efficacy"]["probe_conn_prob"]),
        ("CCG Synaptic Strength |z|", res["test_a_synaptic_efficacy"]["edge_strength"]),
    ]:
        hits = [r for r in lst if r.get("fdr_sig") or r.get("p_value", 1.0) < 0.05]
        lines.append(f"- **{label}**: {len(hits)} hits (of {len(lst)} tests)")
        for r in hits[:15]:
            key = r.get("metric") or r.get("pathway")
            lines.append(
                f"  - `{r['region']}` `{key}` `{r['genotype']}`: beta={r['beta']:+.4f}, "
                f"p={r['p_value']:.3e}, q={r.get('q_value')}"
            )

    lines.append("\n## Visual -> Frontal x Genotype Prior Interactions\n")
    for r in res["test_b_region_interactions"]:
        lines.append(
            f"- `{r['cell_type']}` `{r['metric']}` `{r['genotype']} x Frontal`: "
            f"beta={r['interaction_beta']:+.4f} +/- {r['se']:.4f}, p={r['p_value']:.3e}, q={r.get('q_value')}"
        )
    return "\n".join(lines) + "\n"


def run_neurobiology_analysis(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run Gate 2.4b-2 confirmatory and exploratory ASD neurobiology analyses."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    stats_cfg = cfg["stats"]
    min_u = int(stats_cfg.get("min_units_per_cell_group", 15))
    min_m = int(stats_cfg.get("min_mice_per_group", 4))
    alpha = float(stats_cfg.get("fdr_alpha", 0.05))
    hc_thr = float(stats_cfg.get("high_conf_prob", 0.70))

    df_all = pd.read_parquet(derived_dir / cfg["paths"]["asd_units_file"])
    df_all = _attach_derived_columns(df_all, high_conf_thr=hc_thr)
    edges_path = derived_dir / cfg["paths"]["asd_ccg_edges_file"]
    edges_df = pd.read_parquet(edges_path) if edges_path.exists() else pd.DataFrame()

    test_a_metrics = ("log10_firing_rate", "lvr", "burst_index_6ms")
    test_b_metrics = (
        "prior_prestim_z_pseudo",
        "prior_prestim_sig",
        "prior_stim_lowc_z_pseudo",
        "prior_stim_highc_z_pseudo",
    )

    # Confirmatory FDR families (EXC, PV, SST, INH only)
    res_a = _run_unit_metric_family(
        df_all, test_a_metrics, CONFIRMATORY_CLASSES, REGIONS_TO_TEST, min_u, min_m, alpha, apply_fdr=True
    )
    res_ei = _run_probe_ei_ratios(df_all, alpha=alpha)
    res_syn = _run_synaptic_efficacy(df_all, edges_df, alpha=alpha)

    res_b = _run_unit_metric_family(
        df_all, test_b_metrics, CONFIRMATORY_CLASSES, REGIONS_TO_TEST, min_u, min_m, alpha, apply_fdr=True
    )
    res_inter = _run_region_genotype_interactions(
        df_all, ("prior_prestim_z_pseudo", "prior_prestim_sig", "prior_stim_lowc_z_pseudo"), CONFIRMATORY_CLASSES, alpha
    )

    # Exploratory VIP readout (no confirmatory FDR budget consumed)
    res_vip = _run_unit_metric_family(
        df_all, test_a_metrics + test_b_metrics, ("VIP",), ("Visual", "Frontal_All"), 5, 3, alpha, apply_fdr=False
    )

    out = {
        "test_a_firing": res_a,
        "test_a_ei_ratios": res_ei,
        "test_a_synaptic_efficacy": res_syn,
        "test_b_prior": res_b,
        "test_b_region_interactions": res_inter,
        "exploratory_vip": res_vip,
    }
    (reports_dir / "neurobiology_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (reports_dir / "summary_tables.md").write_text(_format_summary_md(out), encoding="utf-8")
    _plot_test_a(df_all, res_ei, reports_dir / "test_a_firing_ei_balance.png")
    _plot_test_b(df_all, reports_dir / "test_b_prior_encoding_by_celltype.png")

    n_a_sig = sum(1 for r in res_a if r["fdr_sig"])
    n_a_rep = sum(1 for r in res_a if r["replicated_primary"])
    n_b_sig = sum(1 for r in res_b if r["fdr_sig"])
    n_b_rep = sum(1 for r in res_b if r["replicated_primary"])
    print(
        f"Saved Gate 2.4b-2 results -> {reports_dir} | "
        f"Test A: {n_a_sig} FDR-sig ({n_a_rep} replicated) | "
        f"Test B: {n_b_sig} FDR-sig ({n_b_rep} replicated)"
    )
    return out
