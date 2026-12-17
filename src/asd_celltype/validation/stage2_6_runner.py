"""Stage 2.6 runner: behavioral subjective-prior inference, pre-registered 12-contrast panel, & plots."""

from __future__ import annotations

import json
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
from asd_celltype.validation.stage2_5_runner import (
    CONFIRMATORY_CLASSES,
    _one_sample_mouse_signflip_p,
    _run_hardened_unit_family,
)
from asd_celltype.validation.stage2_6_decoder import extract_stage2_6_subjective_prior_decoding


def _analyze_behavioral_phenotype(beh_df: pd.DataFrame, alpha: float, n_perm: int) -> dict[str, Any]:
    summary_by_gen: dict[str, dict[str, Any]] = {}
    metrics = (
        "act_alpha",
        "act_beta_prior",
        "act_delta_ll_per_trial",
        "zero_c_bias_shift",
        "stim_alpha",
        "stim_beta_prior",
        "stim_delta_ll_per_trial",
        "act_beta_stim",
        "act_lapse_mean",
    )
    for g in GENOTYPES:
        sub = beh_df[beh_df["genotype"] == g]
        summary_by_gen[g] = {
            "n_mice": int(len(sub)),
            "act_converged_frac": float(sub["act_converged"].mean()) if len(sub) else 0.0,
            "means": {m: float(sub[m].mean()) if len(sub) else np.nan for m in metrics},
            "medians": {m: float(sub[m].median()) if len(sub) else np.nan for m in metrics},
        }

    contrasts: list[dict[str, Any]] = []
    for met in ("act_alpha", "act_beta_prior", "act_delta_ll_per_trial", "zero_c_bias_shift", "stim_alpha", "stim_beta_prior", "stim_delta_ll_per_trial"):
        res = fit_mouse_clustered_contrast(
            beh_df.assign(probe_uid=beh_df["subject"]),
            met,
            min_units_per_group=4,
            min_mice_per_group=4,
            n_perm=n_perm,
        )
        for g, r in res.items():
            contrasts.append({"metric": met, "genotype": g, **r})
    apply_bh_fdr_to_records(contrasts, p_key="p_value", q_key="q_value", sig_key="fdr_sig", alpha=alpha)
    apply_bh_fdr_to_records(contrasts, p_key="perm_p", q_key="perm_q_value", sig_key="perm_fdr_sig", alpha=alpha)
    return {"by_genotype": summary_by_gen, "contrasts": contrasts}


def _wt_subjective_vs_objective_check(
    pop_df: pd.DataFrame,
    cfg: dict[str, Any],
    n_perm: int,
) -> dict[str, Any]:
    derived_dir = Path(cfg["paths"]["derived_dir"])
    s25_path = derived_dir / cfg["paths"].get("stage2_5_pop_file", "ibl_asd_stage2_5_pop_decoding.parquet")
    s25_df = pd.read_parquet(s25_path) if s25_path.exists() else pd.DataFrame()

    wt_comp: list[dict[str, Any]] = []
    wt_mm = pop_df[(pop_df["genotype"] == "WT") & (pop_df["label_source"] == "mm_raw") & (pop_df["region"].isin(["Visual", "Frontal"]))]

    for sub_name in ("ALL", "EXC", "INH", "EXC_matched"):
        for cond in ("prestim_act", "prestim_stim", "side_ctrl_act", "zero_c_act"):
            s = wt_mm[(wt_mm["subset"] == sub_name) & (wt_mm["condition"] == cond)]
            vis = s[s["region"] == "Visual"]
            fro = s[s["region"] == "Frontal"]
            if vis.empty or fro.empty:
                continue
            vm = vis.groupby("subject")["delta_r"].mean()
            fm = fro.groupby("subject")["delta_r"].mean()
            s_reg = s.assign(genotype=np.where(s["region"] == "Frontal", "Fmr1", "WT"))
            rc = fit_mouse_clustered_contrast(
                s_reg, "delta_r", min_units_per_group=4, min_mice_per_group=3, n_perm=n_perm
            ).get("Fmr1", {})

            # Compare vs Stage 2.5 WT objective probabilityLeft if available
            s25_vis_dr = s25_fro_dr = s25_vis_sig = s25_fro_sig = None
            if not s25_df.empty and cond == "prestim_act":
                s25 = s25_df[(s25_df["genotype"] == "WT") & (s25_df["label_source"] == "mm_raw") & (s25_df["subset"] == sub_name) & (s25_df["condition"] == "prestim")]
                sv = s25[s25["region"] == "Visual"]
                sf = s25[s25["region"] == "Frontal_All"]
                if not sv.empty:
                    s25_vis_dr = float(sv.groupby("subject")["delta_r"].mean().mean())
                    s25_vis_sig = float(sv["sig_r"].mean())
                if not sf.empty:
                    s25_fro_dr = float(sf.groupby("subject")["delta_r"].mean().mean())
                    s25_fro_sig = float(sf["sig_r"].mean())

            wt_comp.append(
                {
                    "subset": sub_name,
                    "condition": cond,
                    "vis_sessions": int(len(vis)),
                    "vis_mice": int(vm.size),
                    "vis_mean_delta_r": float(vm.mean()),
                    "vis_mean_obs_r": float(vis.groupby("subject")["obs_r"].mean().mean()),
                    "vis_sig_frac": float(vis["sig_r"].mean()),
                    "fro_sessions": int(len(fro)),
                    "fro_mice": int(fm.size),
                    "fro_mean_delta_r": float(fm.mean()),
                    "fro_mean_obs_r": float(fro.groupby("subject")["obs_r"].mean().mean()),
                    "fro_sig_frac": float(fro["sig_r"].mean()),
                    "fro_minus_vis_beta": rc.get("beta"),
                    "fro_minus_vis_p": rc.get("p_value"),
                    "fro_minus_vis_perm_p": rc.get("perm_p"),
                    "stage2_5_obj_vis_delta_r": s25_vis_dr,
                    "stage2_5_obj_fro_delta_r": s25_fro_dr,
                    "stage2_5_obj_vis_sig_frac": s25_vis_sig,
                    "stage2_5_obj_fro_sig_frac": s25_fro_sig,
                }
            )
    return {"wt_visual_vs_frontal_and_vs_objective": wt_comp}


def _run_confirmatory_12_panel(
    pop_df: pd.DataFrame,
    alpha: float,
    n_perm: int,
) -> dict[str, Any]:
    """Pre-registered 12-contrast panel: (Visual, Frontal) x (EXC, INH) x (Fmr1, Cntnap2, Shank3B)."""
    panel: list[dict[str, Any]] = []
    for region in ("Visual", "Frontal"):
        for subset in ("EXC", "INH"):
            s_mm = pop_df[(pop_df["label_source"] == "mm_raw") & (pop_df["region"] == region) & (pop_df["subset"] == subset) & (pop_df["condition"] == "prestim_act")]
            s_wf = pop_df[(pop_df["label_source"] == "wf_raw") & (pop_df["region"] == region) & (pop_df["subset"] == subset) & (pop_df["condition"] == "prestim_act")]
            s_st = pop_df[(pop_df["label_source"] == "mm_raw") & (pop_df["region"] == region) & (pop_df["subset"] == subset) & (pop_df["condition"] == "prestim_stim")]
            s_exm = pop_df[(pop_df["label_source"] == "mm_raw") & (pop_df["region"] == region) & (pop_df["subset"] == "EXC_matched") & (pop_df["condition"] == "prestim_act")]
            s_inh_pair = pop_df[(pop_df["label_source"] == "mm_raw") & (pop_df["region"] == region) & (pop_df["subset"] == "INH") & (pop_df["condition"] == "prestim_act")].dropna(subset=["inh_minus_exc_matched_delta_r"])

            r_mm = fit_mouse_clustered_contrast(s_mm, "delta_r", min_units_per_group=4, min_mice_per_group=3, n_perm=n_perm)
            r_wf = fit_mouse_clustered_contrast(s_wf, "delta_r", min_units_per_group=4, min_mice_per_group=3, n_perm=n_perm)
            r_st = fit_mouse_clustered_contrast(s_st, "delta_r", min_units_per_group=4, min_mice_per_group=3, n_perm=n_perm)
            r_exm = fit_mouse_clustered_contrast(s_exm, "delta_r", min_units_per_group=4, min_mice_per_group=3, n_perm=n_perm) if subset == "INH" else {}
            r_pair = fit_mouse_clustered_contrast(s_inh_pair, "inh_minus_exc_matched_delta_r", min_units_per_group=4, min_mice_per_group=3, n_perm=n_perm) if subset == "INH" else {}
            r_inh3 = fit_mouse_clustered_contrast(s_mm[s_mm["n_inh_units"] >= 3], "delta_r", min_units_per_group=3, min_mice_per_group=3, n_perm=n_perm) if subset == "INH" else {}

            for gen in MUTANTS:
                if gen not in r_mm:
                    continue
                rm = r_mm[gen]
                rw = r_wf.get(gen, {})
                rs = r_st.get(gen, {})
                rex = r_exm.get(gen, {})
                rpr = r_pair.get(gen, {})
                ri3 = r_inh3.get(gen, {})
                sign_m = np.sign(rm["beta"])
                panel.append(
                    {
                        "region": region,
                        "subset": subset,
                        "genotype": gen,
                        **rm,
                        "wf_raw_beta": rw.get("beta"),
                        "wf_raw_p": rw.get("p_value"),
                        "wf_raw_perm_p": rw.get("perm_p"),
                        "dir_match_wf_raw": bool(rw and np.sign(rw["beta"]) == sign_m),
                        "stim_kernel_beta": rs.get("beta"),
                        "stim_kernel_perm_p": rs.get("perm_p"),
                        "dir_match_stim_kernel": bool(rs and np.sign(rs["beta"]) == sign_m),
                        "exc_matched_beta": rex.get("beta"),
                        "exc_matched_perm_p": rex.get("perm_p"),
                        "paired_inh_minus_exc_beta": rpr.get("beta"),
                        "paired_inh_minus_exc_perm_p": rpr.get("perm_p"),
                        "inh_ge3_beta": ri3.get("beta"),
                        "inh_ge3_perm_p": ri3.get("perm_p"),
                    }
                )

    apply_bh_fdr_to_records(panel, p_key="perm_p", q_key="perm_q_12", sig_key="perm_fdr_sig_12", alpha=alpha)
    apply_bh_fdr_to_records(panel, p_key="p_value", q_key="q_12", sig_key="fdr_sig_12", alpha=alpha)
    return {"n_contrasts": len(panel), "contrasts": panel}


def _run_secondary_panels(pop_df: pd.DataFrame, df_units: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    alpha = float(cfg["stats"].get("fdr_alpha", 0.05))
    min_u = int(cfg["stats"].get("min_units_per_cell_group", 15))
    min_m = int(cfg["stats"].get("min_mice_per_group", 4))
    n_perm = int(cfg["stats"].get("n_permutations", 5000))
    hc_thr = float(cfg["stats"].get("high_conf_prob", 0.70))
    df_units["high_conf_mm"] = df_units["maxprob_mm_raw"] >= hc_thr

    # 1. Visual x Frontal interactions on prestim_act
    vf = pop_df[(pop_df["label_source"] == "mm_raw") & (pop_df["region"].isin(["Visual", "Frontal"])) & (pop_df["condition"] == "prestim_act")].copy()
    vf["reg_code"] = vf["region"]
    inter_6: list[dict[str, Any]] = []
    for subn in ("EXC", "INH", "ALL", "EXC_matched"):
        ri = fit_region_genotype_interaction(vf[vf["subset"] == subn], "delta_r", n_perm=n_perm)
        for g, r in ri.items():
            inter_6.append({"subset": subn, "genotype": g, **r})
    primary_6 = [x for x in inter_6 if x["subset"] in ("EXC", "INH")]
    apply_bh_fdr_to_records(primary_6, p_key="perm_p", q_key="perm_q_6", sig_key="perm_fdr_sig_6", alpha=alpha)
    apply_bh_fdr_to_records(primary_6, p_key="p_value", q_key="q_6", sig_key="fdr_sig_6", alpha=alpha)

    # 2. Secondary population contrasts (ALL, EXC_matched, MOs/ACA, side_ctrl_act, zero_c_act)
    sec_pop: list[dict[str, Any]] = []
    for region in ("Visual", "Frontal", "MOs", "ACA"):
        for subn in ("ALL", "EXC", "INH", "EXC_matched"):
            for cond in ("prestim_act", "prestim_stim", "side_ctrl_act", "zero_c_act"):
                if region in ("Visual", "Frontal") and subn in ("EXC", "INH") and cond == "prestim_act":
                    continue
                s = pop_df[(pop_df["label_source"] == "mm_raw") & (pop_df["region"] == region) & (pop_df["subset"] == subn) & (pop_df["condition"] == cond)]
                res = fit_mouse_clustered_contrast(s, "delta_r", min_units_per_group=4, min_mice_per_group=3, n_perm=n_perm)
                for g, r in res.items():
                    sec_pop.append({"region": region, "subset": subn, "condition": cond, "genotype": g, **r})
    apply_bh_fdr_to_records(sec_pop, p_key="perm_p", q_key="perm_q_value", sig_key="perm_fdr_sig", alpha=alpha)
    apply_bh_fdr_to_records(sec_pop, p_key="p_value", q_key="q_value", sig_key="fdr_sig", alpha=alpha)

    # 3. Single-unit subjective-prior axis projections across EXC, PV, SST, INH
    # Note runner reuses is_visual_cortex / is_frontal_cortex / frontal_subregion
    df_u_axis = _run_hardened_unit_family(
        df_units,
        ("subj_axis_prestim_act_delta_r", "subj_axis_prestim_stim_delta_r", "subj_axis_side_ctrl_act_delta_r"),
        CONFIRMATORY_CLASSES,
        ("Visual", "Frontal_All", "MOs", "ACA"),
        min_u,
        min_m,
        alpha,
        n_perm,
        apply_fdr=True,
    )
    vip_axis = _run_hardened_unit_family(
        df_units,
        ("subj_axis_prestim_act_delta_r", "subj_axis_side_ctrl_act_delta_r"),
        ("VIP",),
        ("Visual", "Frontal_All"),
        5,
        3,
        alpha,
        n_perm,
        apply_fdr=False,
    )
    # Paired within-session INH - EXC_matched means
    paired_summary: list[dict[str, Any]] = []
    inh_rows = pop_df[(pop_df["label_source"] == "mm_raw") & (pop_df["subset"] == "INH") & (pop_df["condition"].isin(["prestim_act", "prestim_stim"]))].dropna(subset=["inh_minus_exc_matched_delta_r"])
    for reg in ("Visual", "Frontal", "MOs", "ACA"):
        for cond in ("prestim_act", "prestim_stim"):
            sub = inh_rows[(inh_rows["region"] == reg) & (inh_rows["condition"] == cond)]
            vs_wt = fit_mouse_clustered_contrast(sub, "inh_minus_exc_matched_delta_r", min_units_per_group=4, min_mice_per_group=3, n_perm=n_perm)
            for g in GENOTYPES:
                sg = sub[sub["genotype"] == g]
                if sg.empty:
                    continue
                mm = sg.groupby("subject")["inh_minus_exc_matched_delta_r"].mean().to_numpy()
                paired_summary.append(
                    {
                        "region": reg,
                        "condition": cond,
                        "genotype": g,
                        "n_sessions": int(len(sg)),
                        "n_mice": int(mm.size),
                        "mean_inh_minus_exc_matched_delta_r": float(np.mean(mm)),
                        "one_sample_signflip_p": _one_sample_mouse_signflip_p(mm, n_perm=n_perm),
                        "vs_wt_beta": vs_wt.get(g, {}).get("beta"),
                        "vs_wt_perm_p": vs_wt.get(g, {}).get("perm_p"),
                    }
                )

    return {
        "region_genotype_interactions": inter_6,
        "secondary_pop_contrasts": sec_pop,
        "unit_subj_axis": df_u_axis,
        "exploratory_vip_axis": vip_axis,
        "paired_inh_vs_exc_matched": paired_summary,
    }


def _plot_behavior_subjective_prior(beh_df: pd.DataFrame, beh_res: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.4), dpi=150)
    gen_colors = {"WT": "#4d4d4d", "Fmr1": "#e41a1c", "Cntnap2": "#377eb8", "Shank3B": "#4daf4a"}
    panels = [
        ("act_alpha", "Learning Rate alpha (Action Kernel)", "Fitted alpha"),
        ("act_beta_prior", "Prior Weight beta_prior", "Fitted beta_prior"),
        ("act_delta_ll_per_trial", "Log-Lik Gain vs No-Prior", "Delta LL / trial (nats)"),
        ("zero_c_bias_shift", "0%-Contrast Block Bias Shift", "P(L|0.8) - P(L|0.2)"),
    ]
    c_lookup = {(c["metric"], c["genotype"]): c for c in beh_res["contrasts"]}
    rng = np.random.default_rng(7)

    for ax, (met, title, ylabel) in zip(axes, panels):
        all_v = []
        for gi, g in enumerate(GENOTYPES):
            vals = beh_df.loc[beh_df["genotype"] == g, met].dropna().to_numpy(float)
            all_v.extend(vals.tolist())
            mu = float(np.mean(vals)) if vals.size else np.nan
            se = float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0
            ax.bar(gi, mu, yerr=se, width=0.58, color=gen_colors[g], alpha=0.82, capsize=4)
            jitter = rng.uniform(-0.16, 0.16, size=vals.size)
            ax.scatter(np.full(vals.size, gi) + jitter, vals, color="black", s=16, alpha=0.65, zorder=3)
        ax.axhline(0.0, color="black", ls=":", lw=0.9)
        y_lo, y_hi = (min(all_v), max(all_v)) if all_v else (0.0, 1.0)
        span = max(y_hi - y_lo, 0.1)
        ax.set_ylim(min(y_lo - 0.12 * span, -0.08 * span if y_lo >= 0 else y_lo - 0.15 * span), y_hi + 0.30 * span)
        for gi, g in enumerate(MUTANTS, start=1):
            rec = c_lookup.get((met, g))
            if rec and rec.get("perm_p") is not None:
                star = "*" if rec["perm_p"] < 0.05 else ""
                ax.text(gi, y_hi + 0.16 * span, f"p={rec['perm_p']:.3f}{star}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(range(len(GENOTYPES)))
        ax.set_xticklabels(GENOTYPES, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=9.5)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_confirmatory_12_panel(pop_df: pd.DataFrame, conf_res: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 4.8), dpi=150)
    gen_colors = {"WT": "#4d4d4d", "Fmr1": "#e41a1c", "Cntnap2": "#377eb8", "Shank3B": "#4daf4a"}
    mm_pre = pop_df[(pop_df["label_source"] == "mm_raw") & (pop_df["condition"] == "prestim_act")]

    # Panel 1: Pre-registered 12-contrast group means (Visual/Frontal x EXC/INH)
    groups = [("Visual", "EXC"), ("Visual", "INH"), ("Frontal", "EXC"), ("Frontal", "INH")]
    x = np.arange(len(groups))
    w = 0.19
    y_vals = []
    for gi, g in enumerate(GENOTYPES):
        means, sems = [], []
        for reg, sub in groups:
            mv = mm_pre[(mm_pre["genotype"] == g) & (mm_pre["region"] == reg) & (mm_pre["subset"] == sub)].groupby("subject")["delta_r"].mean()
            means.append(float(mv.mean()) if len(mv) else np.nan)
            sems.append(float(mv.std(ddof=1) / np.sqrt(len(mv))) if len(mv) > 1 else 0.0)
            y_vals.extend([m + s for m, s in zip(means, sems) if np.isfinite(m)])
        axes[0].bar(x + (gi - 1.5) * w, means, yerr=sems, width=w, label=g, color=gen_colors[g], capsize=2.5)
    axes[0].axhline(0.0, color="black", ls=":")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{r}\n{s}" for r, s in groups], fontsize=9)
    axes[0].set_ylabel("Mouse Mean Delta r (Subjective Action Prior)")
    axes[0].set_title("Confirmatory 12-Contrast Panel (Pre-Stim [-0.4, 0s])", fontsize=9.5)
    axes[0].legend(fontsize=8)

    # Panel 2: Circularity & motor controls on the 12 contrasts (mm_raw beta vs wf_raw beta & stim_kernel beta)
    cs = conf_res["contrasts"]
    b_mm = [c["beta"] for c in cs]
    b_wf = [c["wf_raw_beta"] if c["wf_raw_beta"] is not None else np.nan for c in cs]
    b_st = [c["stim_kernel_beta"] if c["stim_kernel_beta"] is not None else np.nan for c in cs]
    axes[1].scatter(b_mm, b_wf, c="#377eb8", s=55, label="wf_raw (Zero ACG)", alpha=0.85, marker="o")
    axes[1].scatter(b_mm, b_st, c="#ff7f00", s=55, label="p_subj_stim (Stim Kernel)", alpha=0.85, marker="^")
    lim = max([abs(v) for v in b_mm + b_wf + b_st if np.isfinite(v)] + [0.10]) * 1.25
    axes[1].plot([-lim, lim], [-lim, lim], "k--", lw=1, alpha=0.6)
    axes[1].axhline(0.0, color="gray", ls=":", lw=0.8)
    axes[1].axvline(0.0, color="gray", ls=":", lw=0.8)
    axes[1].set_xlim(-lim, lim)
    axes[1].set_ylim(-lim, lim)
    axes[1].set_xlabel("Primary mm_raw p_subj_action Beta vs WT")
    axes[1].set_ylabel("Control Beta vs WT")
    axes[1].set_title("12-Contrast Beta Consistency (Waveform & Stim Kernel)", fontsize=9.5)
    axes[1].legend(fontsize=8)

    # Panel 3: Paired INH - EXC_matched difference across Visual & Frontal (prestim_act & prestim_stim)
    inh_p = pop_df[(pop_df["label_source"] == "mm_raw") & (pop_df["subset"] == "INH") & (pop_df["region"].isin(["Visual", "Frontal"])) & (pop_df["condition"].isin(["prestim_act", "prestim_stim"]))]
    p_groups = [("Visual", "prestim_act"), ("Visual", "prestim_stim"), ("Frontal", "prestim_act"), ("Frontal", "prestim_stim")]
    x3 = np.arange(len(p_groups))
    for gi, g in enumerate(GENOTYPES):
        means, sems = [], []
        for reg, cond in p_groups:
            mv = inh_p[(inh_p["genotype"] == g) & (inh_p["region"] == reg) & (inh_p["condition"] == cond)].groupby("subject")["inh_minus_exc_matched_delta_r"].mean().dropna()
            means.append(float(mv.mean()) if len(mv) else np.nan)
            sems.append(float(mv.std(ddof=1) / np.sqrt(len(mv))) if len(mv) > 1 else 0.0)
        axes[2].bar(x3 + (gi - 1.5) * w, means, yerr=sems, width=w, label=g, color=gen_colors[g], capsize=2.5)
    axes[2].axhline(0.0, color="black", ls=":")
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels([f"{r}\n{c.replace('prestim_', '')}" for r, c in p_groups], fontsize=8.5)
    axes[2].set_ylabel("Paired Delta r (INH - EXC_matched)")
    axes[2].set_title("Unit-Matched INH vs EXC Subjective-Prior Gap", fontsize=9.5)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_controls_and_unit_axes(
    pop_df: pd.DataFrame,
    df_units: pd.DataFrame,
    wt_res: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 4.7), dpi=150)
    gen_colors = {"WT": "#4d4d4d", "Fmr1": "#e41a1c", "Cntnap2": "#377eb8", "Shank3B": "#4daf4a"}

    # Panel 1: WT Stage 2.5 Objective vs Stage 2.6 Subjective Action Prior
    wt_rows = [r for r in wt_res["wt_visual_vs_frontal_and_vs_objective"] if r["condition"] == "prestim_act"]
    subsets = [r["subset"] for r in wt_rows]
    x = np.arange(len(subsets))
    w = 0.20
    axes[0].bar(x - 1.5 * w, [r["stage2_5_obj_vis_delta_r"] or 0.0 for r in wt_rows], width=w, label="WT Vis (Obj S2.5)", color="#9e9ac8")
    axes[0].bar(x - 0.5 * w, [r["vis_mean_delta_r"] for r in wt_rows], width=w, label="WT Vis (Subj S2.6)", color="#54278f")
    axes[0].bar(x + 0.5 * w, [r["stage2_5_obj_fro_delta_r"] or 0.0 for r in wt_rows], width=w, label="WT Fro (Obj S2.5)", color="#a1d99b")
    axes[0].bar(x + 1.5 * w, [r["fro_mean_delta_r"] for r in wt_rows], width=w, label="WT Fro (Subj S2.6)", color="#006d2c")
    axes[0].axhline(0.0, color="black", ls=":")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(subsets, fontsize=8.5)
    axes[0].set_ylabel("WT Mouse Mean Pre-Stim Delta r")
    axes[0].set_title("WT Gain: Objective Block vs Behavioral Prior", fontsize=9.5)
    axes[0].legend(fontsize=7.5)

    # Panel 2: Side-controlled stim & zero-contrast subjective prior across Frontal & Visual (ALL)
    mm_all = pop_df[(pop_df["label_source"] == "mm_raw") & (pop_df["subset"] == "ALL")]
    c_groups = [("Visual", "side_ctrl_act"), ("Frontal", "side_ctrl_act"), ("Visual", "zero_c_act"), ("Frontal", "zero_c_act")]
    x2 = np.arange(len(c_groups))
    w2 = 0.19
    for gi, g in enumerate(GENOTYPES):
        means, sems = [], []
        for reg, cond in c_groups:
            mv = mm_all[(mm_all["genotype"] == g) & (mm_all["region"] == reg) & (mm_all["condition"] == cond)].groupby("subject")["delta_r"].mean()
            means.append(float(mv.mean()) if len(mv) else np.nan)
            sems.append(float(mv.std(ddof=1) / np.sqrt(len(mv))) if len(mv) > 1 else 0.0)
        axes[1].bar(x2 + (gi - 1.5) * w2, means, yerr=sems, width=w2, label=g, color=gen_colors[g], capsize=2.5)
    axes[1].axhline(0.0, color="black", ls=":")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([f"{r}\n{c.replace('_act', '')}" for r, c in c_groups], fontsize=8.5)
    axes[1].set_ylabel("Mouse Mean Delta r (ALL)")
    axes[1].set_title("Side-Controlled & 0%-Contrast Subjective Prior", fontsize=9.5)
    axes[1].legend(fontsize=8)

    # Panel 3: Frontal single-unit subjective-prior axis delta_r by EXC, PV, SST, INH
    fr_u = df_units[(df_units["is_frontal_cortex"] == True) & np.isfinite(df_units["subj_axis_prestim_act_delta_r"])]
    classes = ["EXC", "PV", "SST", "INH"]
    x3 = np.arange(len(classes))
    for gi, g in enumerate(GENOTYPES):
        means, sems = [], []
        for cls in classes:
            m = (fr_u["genotype"] == g) & (fr_u["pred_mm_raw"].isin(["PV", "SST", "VIP"]) if cls == "INH" else (fr_u["pred_mm_raw"] == cls))
            mv = fr_u[m].groupby("subject")["subj_axis_prestim_act_delta_r"].mean()
            means.append(float(mv.mean()) if len(mv) else np.nan)
            sems.append(float(mv.std(ddof=1) / np.sqrt(len(mv))) if len(mv) > 1 else 0.0)
        axes[2].bar(x3 + (gi - 1.5) * w2, means, yerr=sems, width=w2, label=g, color=gen_colors[g], capsize=2.5)
    axes[2].axhline(0.0, color="black", ls=":")
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(classes, fontsize=9)
    axes[2].set_ylabel("Mouse Mean Unit Pop-Axis Delta r")
    axes[2].set_title("Frontal Unit Projection onto Subjective Prior Axis", fontsize=9.5)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _format_stage2_6_summary(res: dict[str, Any]) -> str:
    lines = ["# Stage 2.6 Summary: Behavioral Subjective-Prior Decoding & 12-Contrast Panel\n"]

    lines.append("## 1. Behavioral Subjective-Prior Fit Across Genotypes\n")
    lines.append("| Genotype | Mice | Action alpha | Action beta_prior | Delta LL/trial | 0% Bias Shift | Stim alpha | Stim Delta LL/trial |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for g in GENOTYPES:
        d = res["behavioral_phenotype"]["by_genotype"][g]
        m = d["means"]
        lines.append(
            f"| {g} | {d['n_mice']} | {m['act_alpha']:.3f} | {m['act_beta_prior']:+.3f} | "
            f"{m['act_delta_ll_per_trial']:+.4f} | {m['zero_c_bias_shift']:+.3f} | "
            f"{m['stim_alpha']:.3f} | {m['stim_delta_ll_per_trial']:+.4f} |"
        )

    beh_hits = [c for c in res["behavioral_phenotype"]["contrasts"] if c["perm_p"] < 0.05]
    lines.append(f"\n- Behavioral mutant-vs-WT contrasts (`perm_p < 0.05`): {len(beh_hits)} of {len(res['behavioral_phenotype']['contrasts'])}")
    for c in beh_hits:
        lines.append(f"  - `{c['metric']}` `{c['genotype']}`: beta={c['beta']:+.4f}, perm_p={c['perm_p']:.3e} (perm_q={c['perm_q_value']:.3e})")

    lines.append("\n## 2. WT Gain: Subjective Prior (Stage 2.6) vs Objective Block (Stage 2.5)\n")
    lines.append("| Subset | Condition | WT Vis delta_r (sig%) | WT Fro delta_r (sig%) | S2.5 Obj Vis / Fro | Fro-Vis perm_p |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for w in res["wt_baseline"]["wt_visual_vs_frontal_and_vs_objective"]:
        o_v = f"{w['stage2_5_obj_vis_delta_r']:+.4f}" if w["stage2_5_obj_vis_delta_r"] is not None else "n/a"
        o_f = f"{w['stage2_5_obj_fro_delta_r']:+.4f}" if w["stage2_5_obj_fro_delta_r"] is not None else "n/a"
        fv = f"{w['fro_minus_vis_perm_p']:.3e}" if w["fro_minus_vis_perm_p"] is not None else "n/a"
        lines.append(
            f"| {w['subset']} | {w['condition']} | {w['vis_mean_delta_r']:+.4f} ({100*w['vis_sig_frac']:.1f}%) | "
            f"{w['fro_mean_delta_r']:+.4f} ({100*w['fro_sig_frac']:.1f}%) | {o_v} / {o_f} | {fv} |"
        )

    lines.append("\n## 3. Pre-Registered 12-Contrast Confirmatory Panel (`prestim_act delta_r`, `mm_raw`)\n")
    lines.append("| Region | Subset | Genotype | Mice (Mut/WT) | Beta +/- SE | perm_p | perm_q_12 | wf_raw beta (perm_p) | stim_k perm_p |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for c in res["confirmatory_12_panel"]["contrasts"]:
        wf_s = f"{c['wf_raw_beta']:+.4f} ({c['wf_raw_perm_p']:.3e})" if c.get("wf_raw_beta") is not None else "n/a"
        st_s = f"{c['stim_kernel_perm_p']:.3e}" if c.get("stim_kernel_perm_p") is not None else "n/a"
        lines.append(
            f"| {c['region']} | {c['subset']} | {c['genotype']} | {c['n_mice_mut']}/{c['n_mice_wt']} | "
            f"{c['beta']:+.4f} +/- {c['se']:.4f} | {c['perm_p']:.3e} | {c['perm_q_12']:.3e} | {wf_s} | {st_s} |"
        )

    lines.append("\n## 4. Secondary Highlights (`perm_p < 0.05` across Region x Genotype, Secondary Pop, Unit Axis)\n")
    for title, lst in [
        ("Region x Genotype Interactions", res["secondary_panels"]["region_genotype_interactions"]),
        ("Secondary PopContrasts", res["secondary_panels"]["secondary_pop_contrasts"]),
        ("Unit Subjective-Prior Axis", res["secondary_panels"]["unit_subj_axis"]),
    ]:
        hits = [r for r in lst if r.get("perm_p") is not None and r["perm_p"] < 0.05]
        lines.append(f"- **{title}**: {len(hits)} nominal (`perm_p < 0.05`) of {len(lst)}")
        for r in hits[:15]:
            b_val = r.get("beta", r.get("interaction_beta"))
            q_val = r.get("perm_q_value", r.get("perm_q_6"))
            lines.append(
                f"  - `{r.get('region', 'VxF')}` `{r.get('subset') or r.get('cell_type')}` "
                f"`{r.get('condition') or r.get('metric', 'prestim_act')}` `{r['genotype']}`: "
                f"beta={b_val:+.4f}, perm_p={r['perm_p']:.3e}, q={q_val}"
            )
    return "\n".join(lines) + "\n"


def run_stage2_6(cfg: dict[str, Any], force_recompute: bool = False) -> dict[str, Any]:
    """Execute complete Stage 2.6 behavioral subjective-prior modeling & 12-contrast neural decoding."""
    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    alpha = float(cfg["stats"].get("fdr_alpha", 0.05))
    n_perm = int(cfg["stats"].get("n_permutations", 5000))

    beh_df, df_units, pop_df = extract_stage2_6_subjective_prior_decoding(cfg, force_recompute=force_recompute)

    beh_res = _analyze_behavioral_phenotype(beh_df, alpha=alpha, n_perm=n_perm)
    wt_res = _wt_subjective_vs_objective_check(pop_df, cfg, n_perm=n_perm)
    conf_res = _run_confirmatory_12_panel(pop_df, alpha=alpha, n_perm=n_perm)
    sec_res = _run_secondary_panels(pop_df, df_units, cfg)

    out = {
        "behavioral_phenotype": beh_res,
        "wt_baseline": wt_res,
        "confirmatory_12_panel": conf_res,
        "secondary_panels": sec_res,
    }

    (reports_dir / "stage2_6_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (reports_dir / "summary_tables.md").write_text(_format_stage2_6_summary(out), encoding="utf-8")
    _plot_behavior_subjective_prior(beh_df, beh_res, reports_dir / "stage2_6_behavior_subjective_prior.png")
    _plot_confirmatory_12_panel(pop_df, conf_res, reports_dir / "stage2_6_confirmatory_12_panel.png")
    _plot_controls_and_unit_axes(pop_df, df_units, wt_res, reports_dir / "stage2_6_controls_and_unit_axes.png")

    n_12_sig = sum(1 for c in conf_res["contrasts"] if c.get("perm_fdr_sig_12"))
    min_q12 = min((c["perm_q_12"] for c in conf_res["contrasts"] if c.get("perm_q_12") is not None), default=1.0)
    print(
        f"Saved Stage 2.6 results -> {reports_dir} | "
        f"12-contrast perm_fdr_sig={n_12_sig}/12 (min perm_q_12={min_q12:.3e})"
    )
    return out
