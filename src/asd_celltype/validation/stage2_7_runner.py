"""Stage 2.7 runner: kernel kinetics stats, EXC*INH coupling inference, & 2D colored figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from asd_celltype.validation.mixed_effects import (
    GENOTYPES,
    MUTANTS,
    apply_bh_fdr_to_records,
    fit_mouse_clustered_contrast,
)
from asd_celltype.validation.stage2_5_runner import CONFIRMATORY_CLASSES, _run_hardened_unit_family
from asd_celltype.validation.stage2_7_kernels import CONTR_GRID, extract_stage2_7_kernels


def _run_probe_interaction_family(
    probe_df: pd.DataFrame,
    metrics: tuple[str, ...],
    alpha: float,
    min_u: int,
    min_m: int,
    n_perm: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    mm_df = probe_df[probe_df["label_source"] == "mm_raw"]
    wf_df = probe_df[probe_df["label_source"] == "wf_raw"]

    for region in ("Visual", "Frontal"):
        for inh_sub in ("INH", "PV", "SST"):
            sub_mm = mm_df[(mm_df["region"] == region) & (mm_df["inh_subset"] == inh_sub)]
            sub_wf_same = wf_df[(wf_df["region"] == region) & (wf_df["inh_subset"] == inh_sub)]
            sub_wf_broad = wf_df[(wf_df["region"] == region) & (wf_df["inh_subset"] == "INH")]

            for y_col in metrics:
                res_mm = fit_mouse_clustered_contrast(
                    sub_mm, y_col, min_units_per_group=min_u, min_mice_per_group=min_m, n_perm=n_perm
                )
                if not res_mm:
                    continue
                res_wf_same = fit_mouse_clustered_contrast(
                    sub_wf_same, y_col, min_units_per_group=min_u, min_mice_per_group=min_m, n_perm=n_perm
                )
                res_wf_broad = fit_mouse_clustered_contrast(
                    sub_wf_broad, y_col, min_units_per_group=min_u, min_mice_per_group=min_m, n_perm=n_perm
                )
                for g, r in res_mm.items():
                    wfr = res_wf_same.get(g) or res_wf_broad.get(g)
                    sign_m = np.sign(r["beta"])
                    records.append(
                        {
                            "region": region,
                            "inh_subset": inh_sub,
                            "metric": y_col,
                            "genotype": g,
                            **r,
                            "wf_raw_beta": wfr["beta"] if wfr else None,
                            "wf_raw_p": wfr["p_value"] if wfr else None,
                            "wf_raw_perm_p": wfr["perm_p"] if wfr else None,
                            "dir_match_wf_raw": bool(wfr is not None and np.sign(wfr["beta"]) == sign_m),
                        }
                    )

    apply_bh_fdr_to_records(records, p_key="p_value", q_key="q_value", sig_key="fdr_sig", alpha=alpha)
    apply_bh_fdr_to_records(records, p_key="perm_p", q_key="perm_q_value", sig_key="perm_fdr_sig", alpha=alpha)
    return records


def _plot_2d_neuron_heatmaps(
    u_df: pd.DataFrame,
    unit_psth_z: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(19.5, 9.2), dpi=150, constrained_layout=True)
    norm = TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=5.0)
    t_edges = (-0.20, 0.40)

    im = None
    for ri, (reg, r_col) in enumerate([("Visual Cortex", "is_visual_cortex"), ("Frontal Cortex", "is_frontal_cortex")]):
        for ci, g in enumerate(GENOTYPES):
            ax = axes[ri, ci]
            sub = u_df[(u_df[r_col] == True) & (u_df["genotype"] == g)]
            blocks, bounds, lbls = [], [0], []
            for cls in ("EXC", "PV", "SST"):
                c_sub = sub[sub["pred_mm_raw"] == cls].copy()
                if c_sub.empty:
                    continue
                # Sort by evoked_early_z descending so peak responses form crisp ridge
                c_sub = c_sub.sort_values(by="evoked_early_z", ascending=False)
                blocks.append(unit_psth_z[c_sub.index.to_numpy()])
                bounds.append(bounds[-1] + len(c_sub))
                lbls.append((0.5 * (bounds[-2] + bounds[-1]), f"{cls}\n({len(c_sub)})"))

            if not blocks:
                ax.set_visible(False)
                continue
            mat = np.vstack(blocks)
            im = ax.imshow(
                mat,
                aspect="auto",
                cmap="RdBu_r",
                norm=norm,
                extent=[t_edges[0], t_edges[1], mat.shape[0], 0],
                interpolation="nearest",
            )
            ax.axvline(0.0, color="black", ls="--", lw=1.0)
            for b in bounds[1:-1]:
                ax.axhline(b, color="black", ls="-", lw=1.2)
            ax.set_yticks([y for y, _ in lbls])
            ax.set_yticklabels([f"{t.splitlines()[0]} ({t.splitlines()[1].strip('()')})" for _, t in lbls], fontsize=8.0)
            ax.tick_params(axis="x", labelsize=8.5)
            ax.set_title(f"{reg} — {g} (n={mat.shape[0]})", fontsize=10, pad=6)
            if ri == 1:
                ax.set_xlabel("Time from Stimulus Onset (s)", fontsize=9.5)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.72, pad=0.015)
    cbar.set_label("Baseline Z-Scored Firing Rate", fontsize=9.5)
    fig.suptitle("2D Population Stimulus-Response Heatmaps (Preferred High Contrast, Sorted by Evoked Z)", fontsize=12)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_2d_contrast_time_kernels(
    u_df: pd.DataFrame,
    unit_surf_2d: np.ndarray,
    region_col: str,
    region_title: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(18.0, 9.5), dpi=150)
    classes = ("EXC", "PV", "SST")
    norm = TwoSlopeNorm(vmin=-3.0, vcenter=0.0, vmax=8.0)
    y_lbls = [f"{v:+.2g}" if v != 0 else "0" for v in CONTR_GRID]

    im = None
    for ri, cls in enumerate(classes):
        for ci, g in enumerate(GENOTYPES):
            ax = axes[ri, ci]
            sub = u_df[(u_df[region_col] == True) & (u_df["genotype"] == g) & (u_df["pred_mm_raw"] == cls)]
            # Mouse-balanced average of 9x60 contrast-time surfaces
            m_surfs = []
            for _, mgrp in sub.groupby("subject"):
                idx = mgrp.index.to_numpy()
                ms = np.nanmean(unit_surf_2d[idx], axis=0)
                if np.any(np.isfinite(ms)):
                    m_surfs.append(ms)
            if not m_surfs:
                ax.set_title(f"{cls} — {g} (no data)")
                continue
            avg_surf = np.nanmean(np.stack(m_surfs, axis=0), axis=0)
            im = ax.imshow(
                avg_surf,
                aspect="auto",
                origin="lower",
                cmap="RdBu_r",
                norm=norm,
                extent=[-0.20, 0.40, -0.5, len(CONTR_GRID) - 0.5],
                interpolation="nearest",
            )
            ax.axvline(0.0, color="black", ls="--", lw=1.0)
            ax.axhline(4.0, color="black", ls=":", lw=0.8)
            ax.set_yticks(range(len(CONTR_GRID)))
            ax.set_yticklabels(y_lbls if ci == 0 else [], fontsize=7.5)
            if ci == 0:
                ax.set_ylabel(f"{cls}\nAligned Contrast", fontsize=9)
            if ri == 2:
                ax.set_xlabel("Time from Stim Onset (s)", fontsize=9)
            ax.set_title(f"{cls} — {g} ({len(m_surfs)} mice, {len(sub)}u)", fontsize=9)

    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75, pad=0.015)
        cbar.set_label("Mouse-Mean Evoked Z-Score", fontsize=9.5)
    fig.suptitle(f"{region_title}: 2D Contrast × Time Kernels by Cell Type & Genotype", fontsize=12, y=0.995)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_exc_inh_xcorr_jpsth(
    probe_df: pd.DataFrame,
    lag_xcorr: np.ndarray,
    jpsth_arr: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(20.0, 9.2), dpi=150, constrained_layout=True)
    gen_colors = {"WT": "#4d4d4d", "Fmr1": "#e41a1c", "Cntnap2": "#377eb8", "Shank3B": "#4daf4a"}
    mm = probe_df[probe_df["label_source"] == "mm_raw"]
    lags_ms = np.arange(-50, 51) * 2.0

    # Row 1 Cols 0-1: EXC-Kernel * PV & SST cross-correlation curves (Visual & Frontal)
    for ci, reg in enumerate(("Visual", "Frontal")):
        ax = axes[0, ci]
        for g in GENOTYPES:
            sub = mm[(mm["region"] == reg) & (mm["inh_subset"] == "INH") & (mm["genotype"] == g)]
            m_curves = []
            for _, mgrp in sub.groupby("subject"):
                mc = np.nanmean(lag_xcorr[mgrp.index.to_numpy()], axis=0)
                if np.any(np.isfinite(mc)):
                    m_curves.append(mc)
            if not m_curves:
                continue
            arr = np.stack(m_curves, axis=0)
            mu = np.nanmean(arr, axis=0)
            se = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(len(arr)) if len(arr) > 1 else np.zeros_like(mu)
            ax.plot(lags_ms, mu, color=gen_colors[g], lw=1.8, label=f"{g} ({len(arr)}m)")
            ax.fill_between(lags_ms, mu - se, mu + se, color=gen_colors[g], alpha=0.16)
        ax.axvline(0.0, color="black", ls="--", lw=0.9)
        ax.axhline(0.0, color="gray", ls=":", lw=0.8)
        ax.set_xlim(-80.0, 80.0)
        ax.tick_params(labelsize=8.5)
        ax.set_xlabel("Lag t_INH - t_EXC (ms)", fontsize=9.5)
        ax.set_ylabel("Kernel Cross-Corr R(lag)", fontsize=9.5)
        ax.set_title(f"{reg}: EXC-Kernel ★ INH-Kernel Lag Curve", fontsize=10, pad=6)
        ax.legend(fontsize=8)

    # Row 1 Cols 2-3: 2D Colored Probe x Lag Heatmap (Visual INH & Frontal INH sorted by Genotype)
    norm_lag = TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=0.9)
    im_lag = None
    for idx_c, reg in enumerate(("Visual", "Frontal"), start=2):
        ax = axes[0, idx_c]
        sub = mm[(mm["region"] == reg) & (mm["inh_subset"] == "INH")].copy()
        rows_mat, bounds, lbls = [], [0], []
        for g in GENOTYPES:
            gs = sub[sub["genotype"] == g].sort_values(by="kernel_xcorr_lag_ms", ascending=True)
            if gs.empty:
                continue
            rows_mat.append(lag_xcorr[gs.index.to_numpy()])
            bounds.append(bounds[-1] + len(gs))
            lbls.append((0.5 * (bounds[-2] + bounds[-1]), f"{g}\n(n={len(gs)})"))
        if rows_mat:
            mat = np.vstack(rows_mat)
            im_lag = ax.imshow(
                mat,
                aspect="auto",
                cmap="RdBu_r",
                norm=norm_lag,
                extent=[-100.0, 100.0, mat.shape[0], 0],
                interpolation="nearest",
            )
            ax.axvline(0.0, color="black", ls="--", lw=1.0)
            for b in bounds[1:-1]:
                ax.axhline(b, color="black", ls="-", lw=1.1)
            ax.set_yticks([y for y, _ in lbls])
            ax.set_yticklabels([t for _, t in lbls], fontsize=8.0)
            ax.tick_params(axis="x", labelsize=8.5)
            ax.set_xlim(-80.0, 80.0)
            ax.set_xlabel("Lag t_INH - t_EXC (ms)", fontsize=9.5)
            ax.set_title(f"{reg}: 2D Probe × Lag XCorr", fontsize=10, pad=6)
    if im_lag is not None:
        cb1 = fig.colorbar(im_lag, ax=axes[0, 2:].ravel().tolist(), shrink=0.85, pad=0.02)
        cb1.set_label("R(lag)", fontsize=9.0)

    # Row 2: 2D Colored 40x40 Shift-Corrected JPSTH Matrices in Visual Cortex across 4 genotypes
    norm_j = TwoSlopeNorm(vmin=-0.10, vcenter=0.0, vmax=0.30)
    im_j = None
    for ci, g in enumerate(GENOTYPES):
        ax = axes[1, ci]
        sub = mm[(mm["region"] == "Visual") & (mm["inh_subset"] == "INH") & (mm["genotype"] == g)]
        m_mats = []
        for _, mgrp in sub.groupby("subject"):
            mj = np.nanmean(jpsth_arr[mgrp.index.to_numpy()], axis=0)
            if np.any(np.isfinite(mj)):
                m_mats.append(mj)
        if m_mats:
            avg_j = np.nanmean(np.stack(m_mats, axis=0), axis=0)
            im_j = ax.imshow(
                avg_j,
                aspect="equal",
                origin="lower",
                cmap="RdBu_r",
                norm=norm_j,
                extent=[-0.10, 0.30, -0.10, 0.30],
                interpolation="nearest",
            )
            ax.axvline(0.0, color="black", ls="--", lw=0.9)
            ax.axhline(0.0, color="black", ls="--", lw=0.9)
            ax.plot([-0.10, 0.30], [-0.10, 0.30], "k:", lw=0.8)
            ax.tick_params(labelsize=8.5)
            ax.set_xlabel("t_INH from Stim Onset (s)", fontsize=9.5)
            if ci == 0:
                ax.set_ylabel("t_EXC from Stim Onset (s)", fontsize=9.5)
            ax.set_title(f"Visual JPSTH — {g} ({len(m_mats)}m)", fontsize=10, pad=6)
    if im_j is not None:
        cb2 = fig.colorbar(im_j, ax=axes[1, :].ravel().tolist(), shrink=0.85, pad=0.015)
        cb2.set_label("Shift-Corrected Residual r(EXC, INH)", fontsize=9.0)

    fig.suptitle("Stage 2.7: EXC-Kernel ★ INH Cross-Correlation & Shift-Corrected 2D JPSTH Matrices", fontsize=12)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_inh_modulated_exc_kernels(
    probe_df: pd.DataFrame,
    dk_pre: np.ndarray,
    dk_early: np.ndarray,
    surf_diff: np.ndarray,
    res_mod: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(19.0, 8.8), dpi=150)
    gen_colors = {"WT": "#4d4d4d", "Fmr1": "#e41a1c", "Cntnap2": "#377eb8", "Shank3B": "#4daf4a"}
    mm = probe_df[probe_df["label_source"] == "mm_raw"]
    y_lbls = [f"{v:+.2g}" if v != 0 else "0" for v in CONTR_GRID]

    # Row 1: 2D Colored Contrast x Time Difference Images (K_EXC | High Pre-INH minus Low Pre-INH) in Visual
    norm_d = TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=8.0)
    im_d = None
    for ci, g in enumerate(GENOTYPES):
        ax = axes[0, ci]
        sub = mm[(mm["region"] == "Visual") & (mm["inh_subset"] == "INH") & (mm["genotype"] == g)]
        m_surfs = []
        for _, mgrp in sub.groupby("subject"):
            ms = np.nanmean(surf_diff[mgrp.index.to_numpy()], axis=0)
            if np.any(np.isfinite(ms)):
                m_surfs.append(ms)
        if m_surfs:
            avg_s = np.nanmean(np.stack(m_surfs, axis=0), axis=0)
            im_d = ax.imshow(
                avg_s,
                aspect="auto",
                origin="lower",
                cmap="RdBu_r",
                norm=norm_d,
                extent=[-0.20, 0.40, -0.5, len(CONTR_GRID) - 0.5],
                interpolation="nearest",
            )
            ax.axvline(0.0, color="black", ls="--", lw=1.0)
            ax.axhline(4.0, color="black", ls=":", lw=0.8)
            ax.set_yticks(range(len(CONTR_GRID)))
            ax.set_yticklabels(y_lbls if ci == 0 else [], fontsize=7.5)
            if ci == 0:
                ax.set_ylabel("Aligned Contrast", fontsize=9)
            ax.set_xlabel("Time from Stim Onset (s)")
            ax.set_title(f"Visual ΔK_EXC (High-Low Pre-INH) — {g}", fontsize=9)
    if im_d is not None:
        cb1 = fig.colorbar(im_d, ax=axes[0, :].ravel().tolist(), shrink=0.85, pad=0.015)
        cb1.set_label("Δ EXC Response (Z-units)", fontsize=8.5)

    # Row 2 Cols 0-1: 1D temporal ΔK_EXC(t) for Pre-INH and Early-INH in Visual Cortex
    t_ax = np.linspace(-0.195, 0.395, 60)
    for col_i, (arr_src, title) in [
        (0, (dk_pre, "Visual: ΔK_EXC(t) | High-Low Pre-Stim INH")),
        (1, (dk_early, "Visual: ΔK_EXC(t) | High-Low Early-Evoked INH")),
    ]:
        ax = axes[1, col_i]
        for g in GENOTYPES:
            sub = mm[(mm["region"] == "Visual") & (mm["inh_subset"] == "INH") & (mm["genotype"] == g)]
            m_ks = []
            for _, mgrp in sub.groupby("subject"):
                mk = np.nanmean(arr_src[mgrp.index.to_numpy()], axis=0)
                if np.any(np.isfinite(mk)):
                    m_ks.append(mk)
            if not m_ks:
                continue
            arr = np.stack(m_ks, axis=0)
            mu = np.nanmean(arr, axis=0)
            se = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(len(arr)) if len(arr) > 1 else np.zeros_like(mu)
            ax.plot(t_ax, mu, color=gen_colors[g], lw=1.7, label=g)
            ax.fill_between(t_ax, mu - se, mu + se, color=gen_colors[g], alpha=0.16)
        ax.axvline(0.0, color="black", ls="--", lw=0.9)
        ax.axhline(0.0, color="gray", ls=":", lw=0.8)
        ax.set_xlabel("Time from Stim Onset (s)")
        ax.set_ylabel("Δ EXC Kernel (Z)")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7.5)

    # Row 2 Cols 2-3: Standardized trial-level modulation slopes (Pre-INH->Early EXC & Early-INH->Late EXC)
    for col_i, (met, title) in [
        (2, ("pre_inh_mod_early_exc", "Pre-INH -> Early EXC Slope")),
        (3, ("early_inh_mod_late_exc", "Early-INH -> Late EXC Slope")),
    ]:
        ax = axes[1, col_i]
        x_groups = [("Visual", "INH"), ("Visual", "PV"), ("Visual", "SST"), ("Frontal", "INH"), ("Frontal", "PV"), ("Frontal", "SST")]
        x = np.arange(len(x_groups))
        w = 0.19
        for gi, g in enumerate(GENOTYPES):
            means, sems = [], []
            for reg, isub in x_groups:
                mv = mm[(mm["region"] == reg) & (mm["inh_subset"] == isub) & (mm["genotype"] == g)].groupby("subject")[met].mean().dropna()
                means.append(float(mv.mean()) if len(mv) else np.nan)
                sems.append(float(mv.std(ddof=1) / np.sqrt(len(mv))) if len(mv) > 1 else 0.0)
            ax.bar(x + (gi - 1.5) * w, means, yerr=sems, width=w, label=g, color=gen_colors[g], capsize=2)
        ax.axhline(0.0, color="black", ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r[:3]}\n{s}" for r, s in x_groups], fontsize=8)
        ax.set_ylabel("Standardized Beta")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)

    fig.suptitle("Stage 2.7: How Local Inhibitory Spikes Modulate Excitatory Stimulus Kernels", fontsize=12, y=0.995)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _format_stage2_7_summary(res: dict[str, Any]) -> str:
    lines = ["# Stage 2.7 Summary: Stimulus Kernels, 2D Response Images, & EXC × INH Modulation\n"]

    lines.append(f"- **Units extracted**: `{res['counts']['n_units']}` (`Visual: {res['counts']['n_visual_units']}`, `Frontal: {res['counts']['n_frontal_units']}`) across `{res['counts']['n_mice']}` mice")
    lines.append(f"- **Probe EXC×INH interactions**: `{res['counts']['n_probe_rows']}` rows\n")

    for fam_title, lst in [
        ("Family 1: Unit Kernel Kinetics (`evoked_peak_z`, latency, FWHM, contrast gain, suppression, Fano)", res["family1_unit_kinetics"]),
        ("Family 2: EXC-Kernel ★ INH-Spike Lag XCorr, Shift-Corrected Coupling & JPSTH", res["family2_exc_inh_xcorr"]),
        ("Family 3: Inhibitory-Spike Conditioned EXC Kernels (`pre_inh` & `early_inh` modulation)", res["family3_inh_conditioned_exc"]),
    ]:
        fdr_p = [r for r in lst if r.get("perm_fdr_sig")]
        nom_p = [r for r in lst if r.get("perm_p") is not None and r["perm_p"] < 0.05]
        lines.append(f"## {fam_title}\n")
        lines.append(f"- Tests: `{len(lst)}` | Permutation BH-FDR (`perm_q < 0.05`): **`{len(fdr_p)}`** | Nominal (`perm_p < 0.05`): `{len(nom_p)}`\n")
        if nom_p:
            lines.append("| Region | Group | Metric | Genotype | Beta +/- SE | p | perm_p | perm_q | wf_raw dir (perm_p) |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for r in sorted(nom_p, key=lambda z: z["perm_p"])[:25]:
                grp_s = r.get("cell_type") or r.get("inh_subset")
                wf_s = f"{r['dir_match_wf_raw']} ({r['wf_raw_perm_p']:.3e})" if r.get("wf_raw_perm_p") is not None else str(r.get("dir_match_wf_raw"))
                lines.append(
                    f"| {r['region']} | {grp_s} | {r['metric']} | {r['genotype']} | "
                    f"{r['beta']:+.4f} +/- {r['se']:.4f} | {r['p_value']:.3e} | {r['perm_p']:.3e} | {r['perm_q_value']:.3e} | {wf_s} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def run_stage2_7(cfg: dict[str, Any], force_recompute: bool = False) -> dict[str, Any]:
    """Execute complete Stage 2.7 stimulus kernel, 2D heatmap, & EXC*INH interaction pipeline."""
    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    stats_cfg = cfg["stats"]
    alpha = float(stats_cfg.get("fdr_alpha", 0.05))
    min_u = int(stats_cfg.get("min_units_per_cell_group", 12))
    min_m = int(stats_cfg.get("min_mice_per_group", 4))
    min_pu = int(stats_cfg.get("min_probes_per_group", 4))
    min_pm = int(stats_cfg.get("min_mice_probe_group", 3))
    n_perm = int(stats_cfg.get("n_permutations", 5000))
    hc_thr = float(stats_cfg.get("high_conf_prob", 0.70))

    u_df, p_df, arrays = extract_stage2_7_kernels(cfg, force_recompute=force_recompute)
    u_df["high_conf_mm"] = u_df["maxprob_mm_raw"] >= hc_thr

    fam1 = _run_hardened_unit_family(
        u_df,
        (
            "evoked_peak_z",
            "evoked_early_z",
            "evoked_late_z",
            "suppression_index",
            "peak_latency_ms",
            "fwhm_ms",
            "contrast_gain",
            "side_selectivity",
            "evoked_fano",
        ),
        CONFIRMATORY_CLASSES,
        ("Visual", "Frontal_All"),
        min_u,
        min_m,
        alpha,
        n_perm,
        apply_fdr=True,
    )

    fam2 = _run_probe_interaction_family(
        p_df,
        (
            "kernel_xcorr_peak",
            "kernel_xcorr_lag_ms",
            "kernel_xcorr_asym",
            "resid_xcorr_zero_evoked",
            "resid_xcorr_fwd_evoked",
            "resid_xcorr_fb_evoked",
            "stim_recruited_coupling",
            "jpsth_diag_evoked",
            "jpsth_asym_evoked",
        ),
        alpha,
        min_pu,
        min_pm,
        n_perm,
    )

    fam3 = _run_probe_interaction_family(
        p_df,
        (
            "pre_inh_mod_early_exc",
            "early_inh_mod_late_exc",
            "high_minus_low_pre_inh_early_z",
            "high_minus_low_early_inh_late_z",
        ),
        alpha,
        min_pu,
        min_pm,
        n_perm,
    )

    out = {
        "counts": {
            "n_units": int(len(u_df)),
            "n_visual_units": int((u_df["is_visual_cortex"] == True).sum()),
            "n_frontal_units": int((u_df["is_frontal_cortex"] == True).sum()),
            "n_mice": int(u_df["subject"].nunique()),
            "n_probe_rows": int(len(p_df)),
        },
        "family1_unit_kinetics": fam1,
        "family2_exc_inh_xcorr": fam2,
        "family3_inh_conditioned_exc": fam3,
    }

    (reports_dir / "stage2_7_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (reports_dir / "summary_tables.md").write_text(_format_stage2_7_summary(out), encoding="utf-8")

    _plot_2d_neuron_heatmaps(u_df, arrays["unit_psth_z"], reports_dir / "stage2_7_2d_neuron_response_heatmaps.png")
    _plot_2d_contrast_time_kernels(
        u_df,
        arrays["unit_surf_2d"],
        "is_visual_cortex",
        "Visual Cortex",
        reports_dir / "stage2_7_2d_contrast_time_kernels.png",
    )
    _plot_2d_contrast_time_kernels(
        u_df,
        arrays["unit_surf_2d"],
        "is_frontal_cortex",
        "Frontal Cortex",
        reports_dir / "stage2_7_2d_contrast_time_kernels_frontal.png",
    )
    _plot_exc_inh_xcorr_jpsth(
        p_df,
        arrays["probe_lag_xcorr"],
        arrays["probe_jpsth"],
        reports_dir / "stage2_7_exc_inh_kernel_xcorr_jpsth.png",
    )
    _plot_inh_modulated_exc_kernels(
        p_df,
        arrays["probe_dk_pre"],
        arrays["probe_dk_early"],
        arrays["probe_surf_diff"],
        fam3,
        reports_dir / "stage2_7_inh_modulated_exc_kernels.png",
    )

    f1_s = sum(1 for r in fam1 if r.get("perm_fdr_sig"))
    f2_s = sum(1 for r in fam2 if r.get("perm_fdr_sig"))
    f3_s = sum(1 for r in fam3 if r.get("perm_fdr_sig"))
    print(f"Saved Stage 2.7 results -> {reports_dir} | Perm-FDR hits: F1={f1_s}, F2={f2_s}, F3={f3_s}")
    return out
