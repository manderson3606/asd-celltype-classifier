"""Stage 2.5 runner: hardened MixedLM+permutations, rate-invariant CCG audit, & population prior decoding."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from asd_celltype.validation.mixed_effects import (
    GENOTYPES,
    MUTANTS,
    apply_bh_fdr_to_records,
    fit_mouse_clustered_contrast,
    fit_region_genotype_interaction,
)
from asd_celltype.validation.stage2_5_ccg import (
    audit_synaptic_efficacy,
    extract_rate_invariant_ccg_edges,
)
from asd_celltype.validation.stage2_5_prior import extract_stage2_5_prior_and_pop_decoding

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
    return ["layer", "frontal_subregion"] if region == "Frontal_All" else ["layer"]


def _run_hardened_unit_family(
    df_all: pd.DataFrame,
    metrics: tuple[str, ...],
    classes: tuple[str, ...],
    regions: tuple[str, ...],
    min_u: int,
    min_m: int,
    alpha: float,
    n_perm: int,
    apply_fdr: bool = True,
) -> list[dict[str, Any]]:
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
                    sub_mm, y_col, cat_covariates=covs, min_units_per_group=min_u, min_mice_per_group=min_m, n_perm=n_perm
                )
                if not res_mm:
                    continue
                res_wf_same = fit_mouse_clustered_contrast(
                    sub_wf_same, y_col, cat_covariates=covs, min_units_per_group=min_u, min_mice_per_group=min_m, n_perm=n_perm
                )
                res_wf_broad = fit_mouse_clustered_contrast(
                    sub_wf_broad, y_col, cat_covariates=covs, min_units_per_group=min_u, min_mice_per_group=min_m, n_perm=n_perm
                )
                res_str = fit_mouse_clustered_contrast(
                    sub_str, y_col, cat_covariates=covs, min_units_per_group=min_u, min_mice_per_group=min_m, n_perm=0
                )
                res_hc = fit_mouse_clustered_contrast(
                    sub_hc, y_col, cat_covariates=covs, min_units_per_group=min_u, min_mice_per_group=min_m, n_perm=0
                )

                for gen, r in res_mm.items():
                    sign_mm = np.sign(r["beta"])
                    wf_r = res_wf_same.get(gen) or res_wf_broad.get(gen)
                    str_r = res_str.get(gen)
                    hc_r = res_hc.get(gen)

                    dir_wf = bool(wf_r is not None and np.sign(wf_r["beta"]) == sign_mm)
                    dir_str = bool(str_r is not None and np.sign(str_r["beta"]) == sign_mm)
                    if region in ("Frontal_All", "MOs", "ACA") and cls_name == "SST":
                        hc_ok = bool(hc_r is not None and np.sign(hc_r["beta"]) == sign_mm and hc_r["p_value"] < 0.05)
                    else:
                        hc_ok = bool(hc_r is None or np.sign(hc_r["beta"]) == sign_mm)

                    records.append(
                        {
                            "region": region,
                            "cell_type": cls_name,
                            "metric": y_col,
                            "genotype": gen,
                            **r,
                            "wf_raw_beta": wf_r["beta"] if wf_r else None,
                            "wf_raw_p": wf_r["p_value"] if wf_r else None,
                            "wf_raw_perm_p": wf_r["perm_p"] if wf_r else None,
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
        apply_bh_fdr_to_records(records, p_key="p_value", q_key="q_value", sig_key="fdr_sig", alpha=alpha)
        apply_bh_fdr_to_records(
            records, p_key="perm_p", q_key="perm_q_value", sig_key="perm_fdr_sig", alpha=alpha
        )
    else:
        for r in records:
            r["q_value"] = None
            r["fdr_sig"] = False
            r["perm_q_value"] = None
            r["perm_fdr_sig"] = False

    for r in records:
        r["replicated_primary"] = bool(
            (r.get("fdr_sig") or r.get("perm_fdr_sig"))
            and r["dir_match_wf_raw"]
            and r["dir_match_strict"]
            and r["highconf_ok"]
        )
    return records


def _run_hardened_ei_ratios(df_all: pd.DataFrame, alpha: float, n_perm: int) -> list[dict[str, Any]]:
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
            res = fit_mouse_clustered_contrast(
                p_df, col, min_units_per_group=5, min_mice_per_group=4, n_perm=n_perm
            )
            for g, r in res.items():
                records.append({"region": region, "metric": col, "genotype": g, **r})
    apply_bh_fdr_to_records(records, p_key="p_value", q_key="q_value", sig_key="fdr_sig", alpha=alpha)
    apply_bh_fdr_to_records(records, p_key="perm_p", q_key="perm_q_value", sig_key="perm_fdr_sig", alpha=alpha)
    return records


def _audit_stage2_4b_boundary_victims(df_all: pd.DataFrame, cfg: dict[str, Any], n_perm: int) -> dict[str, Any]:
    """Compare previously zeroed Stage 2.4b MixedLM fits against hardened Stage 2.5 rescue."""
    s24b_path = Path(cfg["paths"].get("stage2_4b_neuro_report", "reports/step2_4b/neurobiology_results.json"))
    victims: list[dict[str, Any]] = []
    if s24b_path.exists():
        s24b = json.loads(s24b_path.read_text(encoding="utf-8"))
        for r in s24b.get("test_b_prior", []):
            if abs(float(r.get("beta", 1.0))) < 1e-10 and abs(float(r.get("mouse_mean_diff", 0.0))) > 1e-3:
                sub = df_all[_select_region_mask(df_all, r["region"]) & _select_cell_mask(df_all, "pred_mm_raw", r["cell_type"])]
                rescued = fit_mouse_clustered_contrast(
                    sub,
                    r["metric"],
                    cat_covariates=_covs_for_region(r["region"]),
                    min_units_per_group=15,
                    min_mice_per_group=4,
                    n_perm=n_perm,
                ).get(r["genotype"], {})
                victims.append(
                    {
                        "region": r["region"],
                        "cell_type": r["cell_type"],
                        "metric": r["metric"],
                        "genotype": r["genotype"],
                        "old_2_4b_beta": r["beta"],
                        "old_2_4b_p": r["p_value"],
                        "rescued_model": rescued.get("model"),
                        "rescued_beta": rescued.get("beta"),
                        "rescued_p": rescued.get("p_value"),
                        "rescued_perm_p": rescued.get("perm_p"),
                        "rejected_boundary": rescued.get("mixedlm_rejected_boundary"),
                    }
                )
    return {"n_stage2_4b_boundary_victims_rescued": len(victims), "victims": victims}


def _one_sample_mouse_signflip_p(mouse_vals: np.ndarray, n_perm: int = 5000, seed: int = 42) -> float:
    v = mouse_vals[np.isfinite(mouse_vals)]
    n = v.size
    if n < 3:
        return float("nan")
    obs = abs(float(np.mean(v)))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_means = np.abs(signs @ v / n)
    return float((1 + np.sum(perm_means >= obs - 1e-12)) / (n_perm + 1))


def _run_population_decoding_suite(pop_df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    alpha = float(cfg["stats"].get("fdr_alpha", 0.05))
    n_perm = int(cfg["stats"].get("n_permutations", 5000))

    # 1. WT Visual vs Frontal baseline across subsets & conditions
    wt_summary: list[dict[str, Any]] = []
    wt_vf = pop_df[(pop_df["genotype"] == "WT") & (pop_df["region"].isin(["Visual", "Frontal_All"]))].copy()
    for label_src in ("mm_raw", "wf_raw"):
        for sub_name in ("ALL", "EXC", "INH", "EXC_matched"):
            for cond in ("prestim", "zero_contrast", "stim_side_ctrl"):
                s = wt_vf[
                    (wt_vf["label_source"] == label_src)
                    & (wt_vf["subset"] == sub_name)
                    & (wt_vf["condition"] == cond)
                ]
                vis_s = s[s["region"] == "Visual"]
                fro_s = s[s["region"] == "Frontal_All"]
                if vis_s.empty or fro_s.empty:
                    continue
                # Compare Frontal vs Visual via mouse-level means
                vm = vis_s.groupby("subject")["delta_r"].mean()
                fm = fro_s.groupby("subject")["delta_r"].mean()
                s_bin = s.copy()
                s_bin["reg_code"] = np.where(s_bin["region"] == "Frontal_All", "Frontal", "Visual")
                # Use genotype column proxy for region contrast in WT
                s_reg = s_bin.rename(columns={"genotype": "_orig_g"}).assign(
                    genotype=np.where(s_bin["region"] == "Frontal_All", "Fmr1", "WT")
                )
                rc = fit_mouse_clustered_contrast(
                    s_reg, "delta_r", min_units_per_group=4, min_mice_per_group=3, n_perm=n_perm
                ).get("Fmr1", {})
                wt_summary.append(
                    {
                        "label_source": label_src,
                        "subset": sub_name,
                        "condition": cond,
                        "vis_n_sessions": int(len(vis_s)),
                        "vis_n_mice": int(vm.size),
                        "vis_mean_delta_r": float(vm.mean()),
                        "vis_mean_obs_r": float(vis_s.groupby("subject")["obs_r"].mean().mean()),
                        "vis_sig_frac": float(vis_s["sig_r"].mean()),
                        "fro_n_sessions": int(len(fro_s)),
                        "fro_n_mice": int(fm.size),
                        "fro_mean_delta_r": float(fm.mean()),
                        "fro_mean_obs_r": float(fro_s.groupby("subject")["obs_r"].mean().mean()),
                        "fro_sig_frac": float(fro_s["sig_r"].mean()),
                        "fro_minus_vis_beta": rc.get("beta"),
                        "fro_minus_vis_p": rc.get("p_value"),
                        "fro_minus_vis_perm_p": rc.get("perm_p"),
                    }
                )

    # 2. Genotype contrasts (mm_raw confirmatory + wf_raw replication)
    pop_mm: list[dict[str, Any]] = []
    pop_wf: list[dict[str, Any]] = []
    inh3_sens: list[dict[str, Any]] = []

    for region in REGIONS_TO_TEST:
        for sub_name in ("ALL", "EXC", "INH", "EXC_matched"):
            for cond in ("prestim", "zero_contrast", "stim_side_ctrl"):
                s_mm = pop_df[
                    (pop_df["label_source"] == "mm_raw")
                    & (pop_df["region"] == region)
                    & (pop_df["subset"] == sub_name)
                    & (pop_df["condition"] == cond)
                ]
                s_wf = pop_df[
                    (pop_df["label_source"] == "wf_raw")
                    & (pop_df["region"] == region)
                    & (pop_df["subset"] == sub_name)
                    & (pop_df["condition"] == cond)
                ]
                res_mm = fit_mouse_clustered_contrast(
                    s_mm, "delta_r", min_units_per_group=4, min_mice_per_group=3, n_perm=n_perm
                )
                res_wf = fit_mouse_clustered_contrast(
                    s_wf, "delta_r", min_units_per_group=4, min_mice_per_group=3, n_perm=n_perm
                )
                res_zr = fit_mouse_clustered_contrast(
                    s_mm, "z_r", min_units_per_group=4, min_mice_per_group=3, n_perm=n_perm
                )
                res_inh3 = (
                    fit_mouse_clustered_contrast(
                        s_mm[s_mm["n_inh_units"] >= 3],
                        "delta_r",
                        min_units_per_group=3,
                        min_mice_per_group=3,
                        n_perm=n_perm,
                    )
                    if sub_name in ("INH", "EXC_matched")
                    else {}
                )

                for g, r in res_mm.items():
                    wfr = res_wf.get(g)
                    zr = res_zr.get(g, {})
                    rec = {
                        "region": region,
                        "subset": sub_name,
                        "condition": cond,
                        "genotype": g,
                        **r,
                        "z_r_beta": zr.get("beta"),
                        "z_r_p": zr.get("p_value"),
                        "z_r_perm_p": zr.get("perm_p"),
                        "wf_raw_beta": wfr["beta"] if wfr else None,
                        "wf_raw_p": wfr["p_value"] if wfr else None,
                        "wf_raw_perm_p": wfr["perm_p"] if wfr else None,
                        "dir_match_wf_raw": bool(wfr is not None and np.sign(wfr["beta"]) == np.sign(r["beta"])),
                    }
                    pop_mm.append(rec)
                    if g in res_inh3:
                        inh3_sens.append(
                            {
                                "region": region,
                                "subset": sub_name,
                                "condition": cond,
                                "genotype": g,
                                "n_inh3_beta": res_inh3[g]["beta"],
                                "n_inh3_p": res_inh3[g]["p_value"],
                                "n_inh3_perm_p": res_inh3[g]["perm_p"],
                                "n_inh3_mice_mut": res_inh3[g]["n_mice_mut"],
                            }
                        )

                for g, r in res_wf.items():
                    pop_wf.append(
                        {"region": region, "subset": sub_name, "condition": cond, "genotype": g, **r}
                    )

    apply_bh_fdr_to_records(pop_mm, p_key="p_value", q_key="q_value", sig_key="fdr_sig", alpha=alpha)
    apply_bh_fdr_to_records(pop_mm, p_key="perm_p", q_key="perm_q_value", sig_key="perm_fdr_sig", alpha=alpha)
    apply_bh_fdr_to_records(pop_wf, p_key="p_value", q_key="q_value", sig_key="fdr_sig", alpha=alpha)
    apply_bh_fdr_to_records(pop_wf, p_key="perm_p", q_key="perm_q_value", sig_key="perm_fdr_sig", alpha=alpha)

    # 3. Paired INH minus EXC_matched difference per region x genotype x condition
    paired_inh_vs_exc: list[dict[str, Any]] = []
    inh_sub = pop_df[(pop_df["label_source"] == "mm_raw") & (pop_df["subset"] == "INH")].dropna(
        subset=["inh_minus_exc_matched_delta_r"]
    )
    for region in REGIONS_TO_TEST:
        for cond in ("prestim", "zero_contrast", "stim_side_ctrl"):
            s_rc = inh_sub[(inh_sub["region"] == region) & (inh_sub["condition"] == cond)]
            # Genotype comparisons on paired difference
            g_res = fit_mouse_clustered_contrast(
                s_rc, "inh_minus_exc_matched_delta_r", min_units_per_group=4, min_mice_per_group=3, n_perm=n_perm
            )
            for g in GENOTYPES:
                sg = s_rc[s_rc["genotype"] == g]
                if sg.empty:
                    continue
                m_means = sg.groupby("subject")["inh_minus_exc_matched_delta_r"].mean().to_numpy()
                p_sf = _one_sample_mouse_signflip_p(m_means, n_perm=n_perm)
                vs_wt = g_res.get(g, {})
                paired_inh_vs_exc.append(
                    {
                        "region": region,
                        "condition": cond,
                        "genotype": g,
                        "n_sessions": int(len(sg)),
                        "n_mice": int(m_means.size),
                        "mean_inh_minus_exc_matched_delta_r": float(np.mean(m_means)),
                        "one_sample_signflip_p": p_sf,
                        "vs_wt_beta": vs_wt.get("beta"),
                        "vs_wt_p": vs_wt.get("p_value"),
                        "vs_wt_perm_p": vs_wt.get("perm_p"),
                    }
                )

    # 4. Visual vs Frontal x Genotype interaction on population delta_r
    pop_inter: list[dict[str, Any]] = []
    vf_pop = pop_df[
        (pop_df["label_source"] == "mm_raw") & (pop_df["region"].isin(["Visual", "Frontal_All"]))
    ].copy()
    vf_pop["reg_code"] = np.where(vf_pop["region"] == "Frontal_All", "Frontal", "Visual")
    for sub_name in ("ALL", "EXC", "INH", "EXC_matched"):
        for cond in ("prestim", "zero_contrast", "stim_side_ctrl"):
            s_i = vf_pop[(vf_pop["subset"] == sub_name) & (vf_pop["condition"] == cond)]
            ri = fit_region_genotype_interaction(s_i, "delta_r", n_perm=n_perm)
            for g, r in ri.items():
                pop_inter.append({"subset": sub_name, "condition": cond, "genotype": g, **r})
    apply_bh_fdr_to_records(pop_inter, p_key="p_value", q_key="q_value", sig_key="fdr_sig", alpha=alpha)
    apply_bh_fdr_to_records(pop_inter, p_key="perm_p", q_key="perm_q_value", sig_key="perm_fdr_sig", alpha=alpha)

    return {
        "wt_visual_vs_frontal": wt_summary,
        "mm_raw_contrasts": pop_mm,
        "wf_raw_contrasts": pop_wf,
        "inh_ge3_sensitivity": inh3_sens,
        "paired_inh_vs_exc_matched": paired_inh_vs_exc,
        "region_genotype_interactions": pop_inter,
    }


def _cntnap2_waveform_boundary_audit(df_all: pd.DataFrame, n_perm: int) -> dict[str, Any]:
    """Summarize Cntnap2 INH_CCG waveform kinetics and PV/SST vs broad INH proportions."""
    wf_audit: list[dict[str, Any]] = []
    inh_ccg = df_all[df_all["ccg_label"] == "INH_CCG"]
    for met in ("wf_duration_ms", "wf_repolarization_slope", "wf_halfwidth_ms"):
        res = fit_mouse_clustered_contrast(
            inh_ccg, met, cat_covariates=["layer"], min_units_per_group=8, min_mice_per_group=3, n_perm=n_perm
        )
        for g, r in res.items():
            wf_audit.append({"metric": met, "genotype": g, **r})

    routing: dict[str, Any] = {}
    for g in GENOTYPES:
        sub_i = inh_ccg[inh_ccg["genotype"] == g]
        sub_all = df_all[df_all["genotype"] == g]
        routing[g] = {
            "n_inh_ccg": int(len(sub_i)),
            "mm_raw_inh_ccg_counts": sub_i["pred_mm_raw"].value_counts().to_dict(),
            "wf_raw_inh_ccg_counts": sub_i["pred_wf_raw"].value_counts().to_dict(),
            "visual_pct_pv_sst_inh": {
                k: round(float(v) * 100.0, 2)
                for k, v in {
                    "PV": (sub_all[sub_all["is_visual_cortex"] == True]["pred_mm_raw"] == "PV").mean(),
                    "SST": (sub_all[sub_all["is_visual_cortex"] == True]["pred_mm_raw"] == "SST").mean(),
                    "INH": sub_all[sub_all["is_visual_cortex"] == True]["pred_mm_raw"].isin(["PV", "SST", "VIP"]).mean(),
                }.items()
            },
            "frontal_pct_pv_sst_inh": {
                k: round(float(v) * 100.0, 2)
                for k, v in {
                    "PV": (sub_all[sub_all["is_frontal_cortex"] == True]["pred_mm_raw"] == "PV").mean(),
                    "SST": (sub_all[sub_all["is_frontal_cortex"] == True]["pred_mm_raw"] == "SST").mean(),
                    "INH": sub_all[sub_all["is_frontal_cortex"] == True]["pred_mm_raw"].isin(["PV", "SST", "VIP"]).mean(),
                }.items()
            },
        }
    return {"inh_ccg_waveform_contrasts": wf_audit, "subtype_routing_and_proportions": routing}


def _plot_synaptic_efficacy(syn_res: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), dpi=150)
    sp = syn_res["spearman_rate_dependence"]

    # Panel 1: Rate dependence |Spearman rho| for abs_z vs rate-invariant metrics
    metrics_p1 = [
        ("EXC: |z|", sp["EXC"]["abs_z"]),
        ("EXC: trans_prob", sp["EXC"]["trans_prob"]),
        ("INH: |z|", sp["INH"]["abs_z"]),
        ("INH: frac_supp", sp["INH"]["frac_supp_peak"]),
    ]
    x = np.arange(len(metrics_p1))
    w = 0.26
    for ri, (ref_key, lbl, col) in enumerate([
        ("sqrt_baseline_expected", "sqrt(expected)", "#377eb8"),
        ("log10_pre_fr", "log10(pre FR)", "#e41a1c"),
        ("log10_post_fr", "log10(post FR)", "#4daf4a"),
    ]):
        vals = [abs(m[1][ref_key]["rho"]) for m in metrics_p1]
        axes[0].bar(x + (ri - 1) * w, vals, width=w, label=lbl, color=col)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m[0] for m in metrics_p1], fontsize=8.5)
    axes[0].tick_params(axis="y", labelsize=8.5)
    axes[0].set_ylabel("|Spearman rho| with Baseline / FR", fontsize=9.5)
    axes[0].set_title("Rate Dependence: Raw |z| vs Rate-Invariant Metrics", fontsize=10, pad=8)
    axes[0].legend(fontsize=8)

    # Panel 2: Focal synaptic effects (mouse means) for Cntnap2 INH->EXC frac_supp & Fmr1 Visual EXC->INH log10(trans_prob)
    auds = {
        (a["region"], a["pathway"], a["metric"], a["genotype"]): a for a in syn_res["sensitivity_audits"]
    }
    focal = [
        ("Visual INH->EXC\nfrac_supp (Cntnap2)", auds.get(("Visual", "INH_to_EXC", "frac_supp_peak", "Cntnap2"))),
        ("Frontal INH->EXC\nfrac_supp (Cntnap2)", auds.get(("Frontal_All", "INH_to_EXC", "frac_supp_peak", "Cntnap2"))),
        ("Visual EXC->INH\ntrans_prob (Fmr1)", auds.get(("Visual", "EXC_to_INH", "trans_prob", "Fmr1"))),
    ]
    xp = np.arange(len(focal))
    wt_m, mut_m, wt_se, mut_se, ann = [], [], [], [], []
    for _, aud in focal:
        if aud is None:
            wt_m.append(0.0); mut_m.append(0.0); wt_se.append(0.0); mut_se.append(0.0); ann.append("n/a")
            continue
        pm = aud["per_mouse_means"]
        mut_k = [k for k in pm if k != "WT"][0]
        wv = np.array([d["mean"] for d in pm["WT"]], dtype=float)
        mv = np.array([d["mean"] for d in pm[mut_k]], dtype=float)
        # Normalize relative to WT mean for shared visual scale
        scale = max(float(np.mean(wv)), 1e-6)
        wt_m.append(1.0)
        wt_se.append(float(np.std(wv / scale, ddof=1) / np.sqrt(len(wv))) if len(wv) > 1 else 0.0)
        mut_m.append(float(np.mean(mv / scale)))
        mut_se.append(float(np.std(mv / scale, ddof=1) / np.sqrt(len(mv))) if len(mv) > 1 else 0.0)
        # Find corresponding record perm_p
        rec = next(
            (r for r in syn_res["mm_raw"] if r["region"] == aud["region"] and r["pathway"] == aud["pathway"] and r["metric"] == aud["metric"] and r["genotype"] == aud["genotype"]),
            {},
        )
        ann.append(f"p={rec.get('p_value', np.nan):.3f}\nperm={rec.get('perm_p', np.nan):.3f}")

    axes[1].bar(xp - 0.17, wt_m, yerr=wt_se, width=0.32, label="WT (norm=1.0)", color="#666666", capsize=3)
    axes[1].bar(xp + 0.17, mut_m, yerr=mut_se, width=0.32, label="Mutant", color="#377eb8", capsize=3)
    axes[1].axhline(1.0, color="black", linestyle=":")
    top_heights = [max(wt_m[i] + wt_se[i], mut_m[i] + mut_se[i]) for i in range(len(focal))]
    for i, txt in enumerate(ann):
        axes[1].text(xp[i], top_heights[i] + 0.06, txt, ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels([f[0] for f in focal], fontsize=8.5)
    axes[1].tick_params(axis="y", labelsize=8.5)
    axes[1].set_ylabel("Mouse Mean (Normalized to WT = 1.0)", fontsize=9.5)
    axes[1].set_ylim(0.0, max(top_heights) + 0.42)
    axes[1].set_title("Rate-Invariant Efficacy (Focal Audits)", fontsize=10, pad=8)
    axes[1].legend(fontsize=8)

    # Panel 3: LOMO sensitivity (beta range) for the 3 focal checks
    lomo_items = [
        ("Visual INH->EXC\nfrac_supp\nCntnap2", auds.get(("Visual", "INH_to_EXC", "frac_supp_peak", "Cntnap2"))),
        ("Frontal INH->EXC\nfrac_supp\nCntnap2", auds.get(("Frontal_All", "INH_to_EXC", "frac_supp_peak", "Cntnap2"))),
        ("Visual EXC->INH\nabs_z\nFmr1", auds.get(("Visual", "EXC_to_INH", "abs_z", "Fmr1"))),
    ]
    yp = np.arange(len(lomo_items))
    for i, (lbl, aud) in enumerate(lomo_items):
        if aud and aud.get("lomo_min_beta") is not None:
            lo, hi = aud["lomo_min_beta"], aud["lomo_max_beta"]
            rec = next(
                (r for r in syn_res["mm_raw"] if r["region"] == aud["region"] and r["pathway"] == aud["pathway"] and r["metric"] == aud["metric"] and r["genotype"] == aud["genotype"]),
                {},
            )
            full_b = rec.get("beta", 0.5 * (lo + hi))
            axes[2].hlines(yp[i], lo, hi, colors="#377eb8", lw=4)
            axes[2].plot(full_b, yp[i], "o", color="#e41a1c", ms=7)
            if hi < 5.0:
                axes[2].text(max(hi, 0.0) + 1.0, yp[i], f"max perm_p={aud['lomo_max_perm_p']:.3f}", fontsize=8, ha="left", va="center")
            else:
                axes[2].text(hi, yp[i] + 0.16, f"max perm_p={aud['lomo_max_perm_p']:.3f}", fontsize=8, ha="right", va="bottom")
    axes[2].axvline(0.0, color="black", linestyle=":")
    axes[2].set_yticks(yp)
    axes[2].set_yticklabels([x[0] for x in lomo_items], fontsize=8.5)
    axes[2].set_ylim(-0.45, len(lomo_items) - 0.25)
    axes[2].margins(x=0.14)
    axes[2].tick_params(axis="x", labelsize=8.5)
    axes[2].set_xlabel("LOMO Beta Range (Full Beta = Red Dot)", fontsize=9.5)
    axes[2].set_title("Leave-One-Mouse-Out Jackknife Stability", fontsize=10, pad=8)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_population_decoding(pop_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.7), dpi=150)
    gen_colors = {"WT": "#4d4d4d", "Fmr1": "#e41a1c", "Cntnap2": "#377eb8", "Shank3B": "#4daf4a"}
    mm = pop_df[pop_df["label_source"] == "mm_raw"]

    # Panel 1: WT Visual vs Frontal delta_r across prestim, zero_contrast, stim_side_ctrl (ALL/EXC/INH/EXC_matched)
    wt = mm[(mm["genotype"] == "WT") & (mm["region"].isin(["Visual", "Frontal_All"]))]
    combos = [("prestim", "ALL"), ("prestim", "EXC"), ("prestim", "INH"), ("stim_side_ctrl", "ALL"), ("stim_side_ctrl", "INH"), ("zero_contrast", "ALL")]
    x = np.arange(len(combos))
    w = 0.34
    for ri, (reg, lbl, col) in enumerate([("Visual", "WT Visual", "#7570b3"), ("Frontal_All", "WT Frontal", "#1b9e77")]):
        means, sems = [], []
        for cond, subn in combos:
            mv = wt[(wt["region"] == reg) & (wt["condition"] == cond) & (wt["subset"] == subn)].groupby("subject")["delta_r"].mean()
            means.append(float(mv.mean()) if len(mv) else np.nan)
            sems.append(float(mv.std(ddof=1) / np.sqrt(len(mv))) if len(mv) > 1 else 0.0)
        axes[0].bar(x + (ri - 0.5) * w, means, yerr=sems, width=w, label=lbl, color=col, capsize=3)
    axes[0].axhline(0.0, color="black", linestyle=":")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{c.replace('stim_side_ctrl','sideCtrl').replace('zero_contrast','0%c')}\n{s}" for c, s in combos], fontsize=7.5)
    axes[0].set_ylabel("Mouse Mean Delta OOF r (obs - 200 pseudo)")
    axes[0].set_title("WT Population Prior Decoding: Visual vs Frontal", fontsize=9.5)
    axes[0].legend(fontsize=8)

    # Panel 2: Side-controlled Frontal_All population delta_r across genotypes by cell subset
    fr_sc = mm[(mm["region"] == "Frontal_All") & (mm["condition"] == "stim_side_ctrl")]
    subsets = ["ALL", "EXC", "INH", "EXC_matched"]
    x2 = np.arange(len(subsets))
    w2 = 0.19
    for gi, g in enumerate(GENOTYPES):
        means, sems = [], []
        for sn in subsets:
            mv = fr_sc[(fr_sc["genotype"] == g) & (fr_sc["subset"] == sn)].groupby("subject")["delta_r"].mean()
            means.append(float(mv.mean()) if len(mv) else np.nan)
            sems.append(float(mv.std(ddof=1) / np.sqrt(len(mv))) if len(mv) > 1 else 0.0)
        axes[1].bar(x2 + (gi - 1.5) * w2, means, yerr=sems, width=w2, label=g, color=gen_colors[g], capsize=2.5)
    axes[1].axhline(0.0, color="black", linestyle=":")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(subsets, fontsize=8.5)
    axes[1].set_ylabel("Mouse Mean Delta OOF r")
    axes[1].set_title("Frontal Side-Controlled Population Decoding", fontsize=9.5)
    axes[1].legend(fontsize=8)

    # Panel 3: Within-session paired (INH - EXC_matched) delta_r in Visual & Frontal (prestim & side_ctrl)
    inh_rows = mm[(mm["subset"] == "INH") & (mm["region"].isin(["Visual", "Frontal_All"])) & (mm["condition"].isin(["prestim", "stim_side_ctrl"]))]
    groups3 = [("Visual", "prestim"), ("Visual", "stim_side_ctrl"), ("Frontal_All", "prestim"), ("Frontal_All", "stim_side_ctrl")]
    x3 = np.arange(len(groups3))
    for gi, g in enumerate(GENOTYPES):
        means, sems = [], []
        for reg, cond in groups3:
            mv = inh_rows[(inh_rows["genotype"] == g) & (inh_rows["region"] == reg) & (inh_rows["condition"] == cond)].groupby("subject")["inh_minus_exc_matched_delta_r"].mean().dropna()
            means.append(float(mv.mean()) if len(mv) else np.nan)
            sems.append(float(mv.std(ddof=1) / np.sqrt(len(mv))) if len(mv) > 1 else 0.0)
        axes[2].bar(x3 + (gi - 1.5) * w2, means, yerr=sems, width=w2, label=g, color=gen_colors[g], capsize=2.5)
    axes[2].axhline(0.0, color="black", linestyle=":")
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels([f"{r.replace('_All','')}\n{c.replace('stim_side_ctrl','sideCtrl')}" for r, c in groups3], fontsize=8)
    axes[2].set_ylabel("Paired Delta r (INH - EXC_matched)")
    axes[2].set_title("Unit-Count Matched INH vs EXC Prior Decoding", fontsize=9.5)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_unit_axis_and_cntnap2(
    df_all: pd.DataFrame,
    test_a_res: list[dict[str, Any]],
    cnt_audit: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.6), dpi=150)
    gen_colors = {"WT": "#4d4d4d", "Fmr1": "#e41a1c", "Cntnap2": "#377eb8", "Shank3B": "#4daf4a"}
    classes = ["EXC", "PV", "SST", "INH"]

    # Panel 1: Frontal side-controlled population prior axis delta_r by predicted cell type
    fr_u = df_all[(df_all["is_frontal_cortex"] == True) & np.isfinite(df_all["pop_axis_side_ctrl_delta_r"])]
    x = np.arange(len(classes))
    w = 0.19
    for gi, g in enumerate(GENOTYPES):
        means, sems = [], []
        for cls in classes:
            m = _select_cell_mask(fr_u, "pred_mm_raw", cls) & (fr_u["genotype"] == g)
            mv = fr_u[m].groupby("subject")["pop_axis_side_ctrl_delta_r"].mean()
            means.append(float(mv.mean()) if len(mv) else np.nan)
            sems.append(float(mv.std(ddof=1) / np.sqrt(len(mv))) if len(mv) > 1 else 0.0)
        axes[0].bar(x + (gi - 1.5) * w, means, yerr=sems, width=w, label=g, color=gen_colors[g], capsize=2.5)
    axes[0].axhline(0.0, color="black", linestyle=":")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(classes)
    axes[0].set_ylabel("Mouse Mean Pop-Axis Delta r (side-ctrl)")
    axes[0].set_title("Frontal Unit Projection onto Prior Axis", fontsize=9.5)
    axes[0].legend(fontsize=8)

    # Panel 2: Hardened Test A firing rate mm_raw vs wf_raw beta scatter (mm_raw vs wf_raw circularity check)
    fr_hits = [
        r for r in test_a_res if r["metric"] == "log10_firing_rate" and r["wf_raw_beta"] is not None
    ]
    for g in MUTANTS:
        sub_h = [r for r in fr_hits if r["genotype"] == g]
        axes[1].scatter(
            [r["beta"] for r in sub_h],
            [r["wf_raw_beta"] for r in sub_h],
            c=gen_colors[g],
            label=g,
            s=42,
            alpha=0.8,
        )
    lim = 0.30
    axes[1].plot([-lim, lim], [-lim, lim], "k--", lw=1, alpha=0.6)
    axes[1].axhline(0.0, color="gray", ls=":", lw=0.8)
    axes[1].axvline(0.0, color="gray", ls=":", lw=0.8)
    axes[1].set_xlim(-lim, lim)
    axes[1].set_ylim(-lim, lim)
    axes[1].set_xlabel("mm_raw log10(FR) Beta vs WT")
    axes[1].set_ylabel("wf_raw log10(FR) Beta vs WT (Zero ACG)")
    axes[1].set_title("Circularity Control: Firing Rate Betas", fontsize=9.5)
    axes[1].legend(fontsize=8)

    # Panel 3: Cntnap2 INH_CCG routing into PV vs SST vs VIP (mm_raw %)
    rt = cnt_audit["subtype_routing_and_proportions"]
    xp3 = np.arange(len(GENOTYPES))
    pv_fracs, sst_fracs, other_fracs = [], [], []
    for g in GENOTYPES:
        cnts = rt[g]["mm_raw_inh_ccg_counts"]
        tot = max(sum(cnts.values()), 1)
        pv_fracs.append(100.0 * cnts.get("PV", 0) / tot)
        sst_fracs.append(100.0 * cnts.get("SST", 0) / tot)
        other_fracs.append(100.0 * (cnts.get("EXC", 0) + cnts.get("VIP", 0)) / tot)
    axes[2].bar(xp3, pv_fracs, label="PV", color="#377eb8")
    axes[2].bar(xp3, sst_fracs, bottom=pv_fracs, label="SST", color="#ff7f00")
    axes[2].bar(
        xp3,
        other_fracs,
        bottom=np.array(pv_fracs) + np.array(sst_fracs),
        label="VIP/EXC",
        color="#999999",
    )
    axes[2].set_xticks(xp3)
    axes[2].set_xticklabels([f"{g}\n(n={rt[g]['n_inh_ccg']})" for g in GENOTYPES], fontsize=8.5)
    axes[2].set_ylabel("% of CCG-Confirmed INH_CCG Units")
    axes[2].set_title("INH_CCG Subtype Routing (Cntnap2 Shift to SST)", fontsize=9.5)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _format_stage2_5_summary(res: dict[str, Any]) -> str:
    lines = ["# Stage 2.5 Summary: Hardened Inference, Rate-Invariant CCG, & Population Prior Decoding\n"]

    bv = res["boundary_rescue_audit"]
    lines.append(f"- **Stage 2.4b MixedLM boundary victims rescued**: `{bv['n_stage2_4b_boundary_victims_rescued']}`")
    for v in bv["victims"][:10]:
        lines.append(
            f"  - `{v['region']}` `{v['cell_type']}` `{v['metric']}` `{v['genotype']}`: "
            f"old=`{v['old_2_4b_beta']:.2e} (p={v['old_2_4b_p']:.2f})` -> "
            f"rescued=`{v['rescued_beta']:+.4f}` (`{v['rescued_model']}`, `p={v['rescued_p']:.3e}`, `perm_p={v['rescued_perm_p']:.3e}`)"
        )

    lines.append("\n## 1. Rate-Invariant Synaptic CCG Audit\n")
    sp = res["synaptic_efficacy_audit"]["spearman_rate_dependence"]
    for sign, mets in [("EXC", ["abs_z", "trans_prob", "log10_trans_prob"]), ("INH", ["abs_z", "frac_supp_peak", "frac_supp_win"])]:
        for m in mets:
            d = sp[sign][m]
            lines.append(
                f"- `{sign} {m}` Spearman vs sqrt(exp): `{d['sqrt_baseline_expected']['rho']:+.3f}` | "
                f"vs log10(pre_fr): `{d['log10_pre_fr']['rho']:+.3f}` | vs log10(post_fr): `{d['log10_post_fr']['rho']:+.3f}`"
            )

    lines.append("\n| Region | Pathway | Metric | Genotype | Beta +/- SE | p | BH-FDR q | perm_p | perm_q | rate_cov p | LOMO max_perm_p |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in res["synaptic_efficacy_audit"]["mm_raw"]:
        if r.get("fdr_sig") or r.get("perm_fdr_sig") or r["p_value"] < 0.05 or (r.get("perm_p") is not None and r["perm_p"] < 0.05) or (r["region"], r["pathway"], r["genotype"]) in {("Visual","INH_to_EXC","Cntnap2"),("Frontal_All","INH_to_EXC","Cntnap2"),("Visual","EXC_to_INH","Fmr1")}:
            rc_s = f"{r['rate_cov_p']:.3e}" if r.get("rate_cov_p") is not None else "n/a"
            lo_s = f"{r['lomo_max_perm_p']:.3e}" if r.get("lomo_max_perm_p") is not None else "n/a"
            lines.append(
                f"| {r['region']} | {r['pathway']} | {r['metric']} | {r['genotype']} | "
                f"{r['beta']:+.4f} +/- {r['se']:.4f} | {r['p_value']:.3e} | {r['q_value']:.3e} | "
                f"{r['perm_p']:.3e} | {r['perm_q_value']:.3e} | {rc_s} | {lo_s} |"
            )

    lines.append("\n## 2. Population Prior Decoding (Session-Region Ridge vs 200 IBL Pseudosessions)\n")
    lines.append("### WT Visual vs Frontal Baseline (`mm_raw`)\n")
    lines.append("| Subset | Condition | WT Visual delta_r (sig%) | WT Frontal delta_r (sig%) | Fro-Vis p | Fro-Vis perm_p |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for w in res["population_prior_decoding"]["wt_visual_vs_frontal"]:
        if w["label_source"] == "mm_raw":
            fv_p = f"{w['fro_minus_vis_p']:.3e}" if w["fro_minus_vis_p"] is not None else "n/a"
            fv_pp = f"{w['fro_minus_vis_perm_p']:.3e}" if w["fro_minus_vis_perm_p"] is not None else "n/a"
            lines.append(
                f"| {w['subset']} | {w['condition']} | {w['vis_mean_delta_r']:+.4f} ({100*w['vis_sig_frac']:.1f}%) | "
                f"{w['fro_mean_delta_r']:+.4f} ({100*w['fro_sig_frac']:.1f}%) | {fv_p} | {fv_pp} |"
            )

    lines.append("\n### Population Decoding Genotype Hits (`p < 0.05` or `perm_p < 0.05`)\n")
    pop_hits = [
        r for r in res["population_prior_decoding"]["mm_raw_contrasts"]
        if r.get("fdr_sig") or r.get("perm_fdr_sig") or r["p_value"] < 0.05 or (r.get("perm_p") is not None and r["perm_p"] < 0.05)
    ]
    if not pop_hits:
        lines.append("- None reaching p < 0.05.\n")
    else:
        lines.append("| Region | Subset | Condition | Genotype | Beta +/- SE | p | BH-FDR q | perm_p | perm_q | wf_raw dir |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in pop_hits:
            lines.append(
                f"| {r['region']} | {r['subset']} | {r['condition']} | {r['genotype']} | "
                f"{r['beta']:+.4f} +/- {r['se']:.4f} | {r['p_value']:.3e} | {r['q_value']:.3e} | "
                f"{r['perm_p']:.3e} | {r['perm_q_value']:.3e} | {r['dir_match_wf_raw']} |"
            )

    lines.append("\n## 3. Hardened Unit-Level Test A, Side-Controlled Test B, & Pop-Axis Highlights (`p < 0.05`)\n")
    for sec_name, lst in [
        ("Hardened Test A (Firing/Irregularity)", res["test_a_firing_hardened"]),
        ("Hardened Test B (Side-Controlled Univariate)", res["test_b_unit_side_ctrl"]),
        ("Hardened Test B (Unit Pop-Axis Projections)", res["test_b_pop_axis"]),
    ]:
        hits = [r for r in lst if r.get("fdr_sig") or r.get("perm_fdr_sig") or r["p_value"] < 0.05 or (r.get("perm_p") is not None and r["perm_p"] < 0.05)]
        lines.append(f"\n### {sec_name}: {len(hits)} nominal/FDR hits of {len(lst)} tests\n")
        for r in hits[:25]:
            lines.append(
                f"- `{r['region']}` `{r['cell_type']}` `{r['metric']}` `{r['genotype']}` ({r['model']}): "
                f"beta={r['beta']:+.4f}, p={r['p_value']:.3e} (q={r['q_value']:.3e}), "
                f"perm_p={r['perm_p']:.3e} (perm_q={r['perm_q_value']:.3e}), "
                f"wf_match={r['dir_match_wf_raw']}, strict_match={r['dir_match_strict']}"
            )
    return "\n".join(lines) + "\n"


def run_stage2_5(cfg: dict[str, Any], force_recompute: bool = False) -> dict[str, Any]:
    """Execute complete Stage 2.5 analysis pipeline on cached .195 files."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    stats_cfg = cfg["stats"]
    alpha = float(stats_cfg.get("fdr_alpha", 0.05))
    min_u = int(stats_cfg.get("min_units_per_cell_group", 15))
    min_m = int(stats_cfg.get("min_mice_per_group", 4))
    n_perm = int(stats_cfg.get("n_permutations", 5000))
    hc_thr = float(stats_cfg.get("high_conf_prob", 0.70))

    # 1. Rate-invariant CCG extraction & audit
    df_base = pd.read_parquet(derived_dir / cfg["paths"]["asd_units_file"])
    edges_df = pd.read_parquet(derived_dir / cfg["paths"]["asd_ccg_edges_file"])
    edges_enriched = extract_rate_invariant_ccg_edges(
        cfg, df_units=df_base, edges_df=edges_df, force_recompute=force_recompute
    )
    syn_audit = audit_synaptic_efficacy(edges_enriched, cfg)

    # 2. Upgraded side-controlled univariate + population prior decoding + unit axis projections
    df_units, pop_df = extract_stage2_5_prior_and_pop_decoding(cfg, force_recompute=force_recompute)
    df_units["high_conf_mm"] = df_units["maxprob_mm_raw"] >= hc_thr

    # Attach Stage 2.4b prior columns onto df_units check if needed for victim audit
    boundary_audit = _audit_stage2_4b_boundary_victims(df_units, cfg, n_perm=n_perm)

    # 3. Hardened Test A & E:I
    res_a = _run_hardened_unit_family(
        df_units,
        ("log10_firing_rate", "lvr", "burst_index_6ms"),
        CONFIRMATORY_CLASSES,
        REGIONS_TO_TEST,
        min_u,
        min_m,
        alpha,
        n_perm,
        apply_fdr=True,
    )
    res_ei = _run_hardened_ei_ratios(df_units, alpha=alpha, n_perm=n_perm)

    # 4. Population prior decoding inference
    pop_res = _run_population_decoding_suite(pop_df, cfg)

    # 5. Upgraded unit-level side-controlled & pop-axis inference
    res_b_uni = _run_hardened_unit_family(
        df_units,
        ("s25_prestim_z_absr", "s25_zero_c_z_absr", "s25_side_ctrl_z_absr"),
        CONFIRMATORY_CLASSES,
        REGIONS_TO_TEST,
        min_u,
        min_m,
        alpha,
        n_perm,
        apply_fdr=True,
    )
    res_b_axis = _run_hardened_unit_family(
        df_units,
        (
            "pop_axis_prestim_delta_r",
            "pop_axis_prestim_z_pseudo",
            "pop_axis_zero_c_delta_r",
            "pop_axis_side_ctrl_delta_r",
            "pop_axis_side_ctrl_z_pseudo",
        ),
        CONFIRMATORY_CLASSES,
        REGIONS_TO_TEST,
        min_u,
        min_m,
        alpha,
        n_perm,
        apply_fdr=True,
    )

    df_vf = df_units[(df_units["is_visual_cortex"] == True) | (df_units["is_frontal_cortex"] == True)].copy()
    df_vf["reg_code"] = np.where(df_vf["is_frontal_cortex"] == True, "Frontal", "Visual")
    unit_inter: list[dict[str, Any]] = []
    for cls_name in CONFIRMATORY_CLASSES:
        sub_c = df_vf[_select_cell_mask(df_vf, "pred_mm_raw", cls_name)]
        for met in ("s25_prestim_z_absr", "s25_side_ctrl_z_absr", "pop_axis_prestim_delta_r", "pop_axis_side_ctrl_delta_r"):
            ri = fit_region_genotype_interaction(sub_c, met, cat_covariates=["layer"], n_perm=n_perm)
            for g, r in ri.items():
                unit_inter.append({"cell_type": cls_name, "metric": met, "genotype": g, **r})
    apply_bh_fdr_to_records(unit_inter, p_key="p_value", q_key="q_value", sig_key="fdr_sig", alpha=alpha)
    apply_bh_fdr_to_records(unit_inter, p_key="perm_p", q_key="perm_q_value", sig_key="perm_fdr_sig", alpha=alpha)

    res_vip = _run_hardened_unit_family(
        df_units,
        ("log10_firing_rate", "s25_prestim_z_absr", "s25_side_ctrl_z_absr", "pop_axis_prestim_delta_r", "pop_axis_side_ctrl_delta_r"),
        ("VIP",),
        ("Visual", "Frontal_All"),
        5,
        3,
        alpha,
        n_perm,
        apply_fdr=False,
    )

    cnt_audit = _cntnap2_waveform_boundary_audit(df_units, n_perm=n_perm)

    out = {
        "boundary_rescue_audit": boundary_audit,
        "synaptic_efficacy_audit": syn_audit,
        "test_a_firing_hardened": res_a,
        "test_a_ei_ratios_hardened": res_ei,
        "population_prior_decoding": pop_res,
        "test_b_unit_side_ctrl": res_b_uni,
        "test_b_pop_axis": res_b_axis,
        "test_b_unit_interactions": unit_inter,
        "exploratory_vip": res_vip,
        "cntnap2_waveform_boundary_audit": cnt_audit,
    }

    (reports_dir / "stage2_5_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (reports_dir / "summary_tables.md").write_text(_format_stage2_5_summary(out), encoding="utf-8")
    _plot_synaptic_efficacy(syn_audit, reports_dir / "stage2_5_synaptic_efficacy_audit.png")
    _plot_population_decoding(pop_df, reports_dir / "stage2_5_population_prior_decoding.png")
    _plot_unit_axis_and_cntnap2(
        df_units, res_a, cnt_audit, reports_dir / "stage2_5_unit_axis_and_firing_hardened.png"
    )

    print(
        f"Saved Stage 2.5 results -> {reports_dir} | "
        f"Boundary rescues={boundary_audit['n_stage2_4b_boundary_victims_rescued']} | "
        f"CCG perm_fdr={sum(1 for r in syn_audit['mm_raw'] if r.get('perm_fdr_sig'))} | "
        f"PopDec perm_fdr={sum(1 for r in pop_res['mm_raw_contrasts'] if r.get('perm_fdr_sig'))}"
    )
    return out
