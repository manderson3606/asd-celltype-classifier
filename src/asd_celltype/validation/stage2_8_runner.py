"""Stage 2.8 runner: Fmr1 state de-confounding, Frontal Hz/RT controls, & Visual PV lag audit."""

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
from asd_celltype.validation.stage2_7_kernels import CONTR_GRID
from asd_celltype.validation.stage2_7_runner import _run_probe_interaction_family
from asd_celltype.validation.stage2_8_mechanistic import extract_stage2_8_mechanistic


def _lomo_jackknife_probe(
    sub_df: pd.DataFrame,
    y_col: str,
    genotype: str,
    n_perm: int,
) -> dict[str, Any]:
    pair = sub_df[sub_df["genotype"].isin(["WT", genotype])].copy()
    mice = sorted(pair["subject"].unique().tolist())
    betas, p_vals, perm_ps = [], [], []
    for drop_m in mice:
        res = fit_mouse_clustered_contrast(
            pair[pair["subject"] != drop_m],
            y_col,
            min_units_per_group=3,
            min_mice_per_group=2,
            n_perm=min(n_perm, 2000),
        ).get(genotype)
        if res is not None:
            betas.append(float(res["beta"]))
            p_vals.append(float(res["p_value"]))
            perm_ps.append(float(res["perm_p"]))
    return {
        "lomo_n_folds": len(betas),
        "lomo_sign_consistent": bool(betas and (all(b > 0 for b in betas) or all(b < 0 for b in betas))),
        "lomo_min_beta": float(min(betas)) if betas else None,
        "lomo_max_beta": float(max(betas)) if betas else None,
        "lomo_max_p": float(max(p_vals)) if p_vals else None,
        "lomo_max_perm_p": float(max(perm_ps)) if perm_ps else None,
    }


def _audit_behavioral_timing(beh_df: pd.DataFrame, alpha: float, n_perm: int) -> dict[str, Any]:
    metrics = (
        "session_median_rt_ms",
        "session_median_gocue_offset_ms",
        "session_median_move_dur_ms",
        "frac_fast_rt_100ms",
        "frac_fast_rt_50ms",
    )
    by_gen = {}
    for g in GENOTYPES:
        sg = beh_df[beh_df["genotype"] == g]
        by_gen[g] = {
            "n_sessions": int(len(sg)),
            "n_mice": int(sg["subject"].nunique()),
            "means": {m: float(sg[m].mean()) if len(sg) else np.nan for m in metrics},
            "mouse_medians": {m: float(sg.groupby("subject")[m].mean().median()) if len(sg) else np.nan for m in metrics},
        }
    contrasts = []
    b_p = beh_df.assign(probe_uid=beh_df["eid"])
    for m in metrics:
        res = fit_mouse_clustered_contrast(b_p, m, min_units_per_group=4, min_mice_per_group=4, n_perm=n_perm)
        for g, r in res.items():
            contrasts.append({"metric": m, "genotype": g, **r})
    apply_bh_fdr_to_records(contrasts, p_key="p_value", q_key="q_value", sig_key="fdr_sig", alpha=alpha)
    apply_bh_fdr_to_records(contrasts, p_key="perm_p", q_key="perm_q_value", sig_key="perm_fdr_sig", alpha=alpha)
    return {"by_genotype": by_gen, "contrasts": contrasts}


def _audit_visual_pv_lag(
    p_df: pd.DataFrame,
    alpha: float,
    n_perm: int,
) -> dict[str, Any]:
    """Audit Visual PV kernel lag: sign check, peak>=0.30/0.50 sensitivity, pooled All_ASD vs WT, & LOMO."""
    vpv_mm = p_df[(p_df["label_source"] == "mm_raw") & (p_df["region"] == "Visual") & (p_df["inh_subset"] == "PV")].copy()
    vpv_wf = p_df[(p_df["label_source"] == "wf_raw") & (p_df["region"] == "Visual") & (p_df["inh_subset"] == "PV")].copy()

    lag_metrics = ("kernel_xcorr_lag_ms", "early_xcorr_lag_ms", "inh_minus_exc_peak_ms", "inh_minus_exc_onset50_ms")
    thresh_defs = [
        ("all_probes", 0.0),
        ("peak_ge_0.30", 0.30),
        ("peak_ge_0.50", 0.50),
    ]

    per_genotype_rows: list[dict[str, Any]] = []
    pooled_asd_rows: list[dict[str, Any]] = []
    lomo_audits: list[dict[str, Any]] = []

    for thr_name, thr_val in thresh_defs:
        sub_mm = vpv_mm[vpv_mm["kernel_xcorr_peak"] >= thr_val].copy()
        sub_wf = vpv_wf[vpv_wf["kernel_xcorr_peak"] >= thr_val].copy()

        # Pooled All_ASD vs WT (map Fmr1/Cntnap2/Shank3B -> 'Fmr1' tag for Contrast helper)
        pool_mm = sub_mm.assign(genotype=np.where(sub_mm["genotype"] == "WT", "WT", "Fmr1"))
        pool_wf = sub_wf.assign(genotype=np.where(sub_wf["genotype"] == "WT", "WT", "Fmr1"))

        for met in lag_metrics:
            r_gen = fit_mouse_clustered_contrast(
                sub_mm, met, min_units_per_group=4, min_mice_per_group=3, n_perm=n_perm
            )
            r_gen_wf = fit_mouse_clustered_contrast(
                sub_wf, met, min_units_per_group=4, min_mice_per_group=3, n_perm=n_perm
            )
            for g, r in r_gen.items():
                wfr = r_gen_wf.get(g, {})
                row = {
                    "threshold": thr_name,
                    "metric": met,
                    "genotype": g,
                    **r,
                    "wf_raw_beta": wfr.get("beta"),
                    "wf_raw_perm_p": wfr.get("perm_p"),
                    "dir_match_wf_raw": bool(wfr and np.sign(wfr["beta"]) == np.sign(r["beta"])),
                }
                per_genotype_rows.append(row)
                if thr_name in ("all_probes", "peak_ge_0.30") and met in ("kernel_xcorr_lag_ms", "early_xcorr_lag_ms"):
                    lomo = _lomo_jackknife_probe(sub_mm, met, g, n_perm=n_perm)
                    lomo_audits.append({"threshold": thr_name, "metric": met, "genotype": g, **lomo})

            r_pool = fit_mouse_clustered_contrast(
                pool_mm, met, min_units_per_group=4, min_mice_per_group=4, n_perm=n_perm
            ).get("Fmr1")
            r_pool_wf = fit_mouse_clustered_contrast(
                pool_wf, met, min_units_per_group=4, min_mice_per_group=4, n_perm=n_perm
            ).get("Fmr1")
            if r_pool is not None:
                lomo_p = _lomo_jackknife_probe(pool_mm, met, "Fmr1", n_perm=n_perm) if met in ("kernel_xcorr_lag_ms", "early_xcorr_lag_ms") else {}
                pooled_asd_rows.append(
                    {
                        "threshold": thr_name,
                        "metric": met,
                        "genotype": "All_ASD",
                        **r_pool,
                        "wf_raw_beta": r_pool_wf.get("beta") if r_pool_wf else None,
                        "wf_raw_perm_p": r_pool_wf.get("perm_p") if r_pool_wf else None,
                        "dir_match_wf_raw": bool(r_pool_wf and np.sign(r_pool_wf["beta"]) == np.sign(r_pool["beta"])),
                        **lomo_p,
                    }
                )

    apply_bh_fdr_to_records(per_genotype_rows, p_key="perm_p", q_key="perm_q_value", sig_key="perm_fdr_sig", alpha=alpha)
    apply_bh_fdr_to_records(pooled_asd_rows, p_key="perm_p", q_key="perm_q_value", sig_key="perm_fdr_sig", alpha=alpha)
    return {
        "per_genotype": per_genotype_rows,
        "pooled_all_asd_vs_wt": pooled_asd_rows,
        "lomo_audits": lomo_audits,
    }


def _plot_fmr1_state_deconfounding(
    p_df: pd.DataFrame,
    deconf_res: list[dict[str, Any]],
    fmr1_lomo: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 4.8), dpi=150)
    gen_colors = {"WT": "#4d4d4d", "Fmr1": "#e41a1c", "Cntnap2": "#377eb8", "Shank3B": "#4daf4a"}
    mm_f = p_df[(p_df["label_source"] == "mm_raw") & (p_df["region"] == "Frontal")]

    # Panel 1: Fmr1 Frontal SST/INH/PV model cascade (m0_raw vs m1_ctrl vs m2_delta vs m3_sync_detrend)
    mets = [
        ("m0_beta_pre_inh", "m0: Raw\npre_inh->early"),
        ("m1_beta_pre_inh_ctrl", "m1: +pre_exc\n+drift ctrl"),
        ("m2_beta_pre_inh_on_delta_exc", "m2: Pure Jump\ndelta_exc"),
        ("m3_pre_ei_sync", "m3: Pre-Stim\nE-I Sync"),
        ("m3_pre_ei_sync_detrend", "m3dt: Fast\nDetrend Sync"),
    ]
    x = np.arange(len(mets))
    w = 0.25
    for si, (subn, col, lbl) in enumerate([("INH", "#984ea3", "Frontal INH"), ("SST", "#ff7f00", "Frontal SST"), ("PV", "#377eb8", "Frontal PV")]):
        betas, ses, ann = [], [], []
        for mkey, _ in mets:
            rec = next((r for r in deconf_res if r["region"] == "Frontal" and r["inh_subset"] == subn and r["metric"] == mkey and r["genotype"] == "Fmr1"), None)
            betas.append(rec["beta"] if rec else np.nan)
            ses.append(rec["se"] if rec else 0.0)
            ann.append(f"p={rec['perm_p']:.4f}" if (rec and subn == "SST") else "")
        axes[0].bar(x + (si - 1) * w, betas, yerr=ses, width=w, label=lbl, color=col, capsize=2.5)
        if subn == "SST":
            for xi, txt in enumerate(ann):
                if txt:
                    yv = betas[xi] + ses[xi] + 0.015 if betas[xi] >= 0 else betas[xi] - ses[xi] - 0.03
                    axes[0].text(x[xi], yv, txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[0].axhline(0.0, color="black", ls=":")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([l for _, l in mets], fontsize=8)
    axes[0].set_ylabel("Fmr1 vs WT Beta (+/- SE)")
    axes[0].set_ylim(-0.14, 0.36)
    axes[0].set_title("Fmr1 Frontal Coupling: Raw vs State-Controlled", fontsize=9.5)
    axes[0].legend(fontsize=8)

    # Panel 2: Per-mouse fast detrended Pre-Stim E-I Sync (m3_pre_ei_sync_detrend) across genotypes
    sub_types = ("INH", "SST", "PV")
    x2 = np.arange(len(sub_types))
    w2 = 0.19
    for gi, g in enumerate(GENOTYPES):
        means, sems = [], []
        for st in sub_types:
            mv = mm_f[(mm_f["inh_subset"] == st) & (mm_f["genotype"] == g)].groupby("subject")["m3_pre_ei_sync_detrend"].mean().dropna()
            means.append(float(mv.mean()) if len(mv) else np.nan)
            sems.append(float(mv.std(ddof=1) / np.sqrt(len(mv))) if len(mv) > 1 else 0.0)
        axes[1].bar(x2 + (gi - 1.5) * w2, means, yerr=sems, width=w2, label=g, color=gen_colors[g], capsize=2.5)
    axes[1].axhline(0.0, color="black", ls=":")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([f"Frontal {s}" for s in sub_types], fontsize=9)
    axes[1].set_ylabel("Detrended Pre-Stim E-I Corr (r)")
    axes[1].set_title("Pre-Stimulus Network Synchrony (21-Trial Detrended)", fontsize=9.5)
    axes[1].legend(fontsize=8)

    # Panel 3: Fmr1 Frontal SST LOMO jackknife beta ranges across m0, m1_ctrl, m2_delta_exc, m3_detrend
    yp = np.arange(len(fmr1_lomo))
    for i, item in enumerate(fmr1_lomo):
        if item["lomo_min_beta"] is not None:
            axes[2].hlines(yp[i], item["lomo_min_beta"], item["lomo_max_beta"], colors="#e41a1c", lw=4)
            axes[2].plot(item["full_beta"], yp[i], "o", color="black", ms=6)
            axes[2].text(item["lomo_max_beta"] + 0.01, yp[i], f"max perm={item['lomo_max_perm_p']:.4f}", va="center", fontsize=8)
    axes[2].axvline(0.0, color="black", ls=":")
    axes[2].set_yticks(yp)
    axes[2].set_yticklabels([f"{it['inh_subset']} {it['label']}" for it in fmr1_lomo], fontsize=8)
    axes[2].set_xlim(-0.20, 0.45)
    axes[2].set_xlabel("Fmr1 LOMO Beta Range (Full = Black Dot)")
    axes[2].set_title("Fmr1 Frontal SST/INH LOMO Jackknife", fontsize=9.5)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_frontal_hz_and_movement_control(
    u_df: pd.DataFrame,
    unit_surf_hz: np.ndarray,
    unit_move_hz: np.ndarray,
    beh_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(18.5, 11.5), dpi=150)
    gen_colors = {"WT": "#4d4d4d", "Fmr1": "#e41a1c", "Cntnap2": "#377eb8", "Shank3B": "#4daf4a"}
    norm_hz = TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=12.0)
    y_lbls = [f"{v:+.2g}" if v != 0 else "0" for v in CONTR_GRID]

    # Rows 0-1: Frontal 2D Contrast x Time in baseline-subtracted Hz (EXC & PV) — zero Z-blowup!
    im = None
    for ri, cls in enumerate(("EXC", "PV")):
        for ci, g in enumerate(GENOTYPES):
            ax = axes[ri, ci]
            sub = u_df[(u_df["is_frontal_cortex"] == True) & (u_df["genotype"] == g) & (u_df["pred_mm_raw"] == cls)]
            m_surfs = []
            for _, mgrp in sub.groupby("subject"):
                ms = np.nanmean(unit_surf_hz[mgrp.index.to_numpy()], axis=0)
                if np.any(np.isfinite(ms)):
                    m_surfs.append(ms)
            if m_surfs:
                avg_s = np.nanmean(np.stack(m_surfs, axis=0), axis=0)
                im = ax.imshow(
                    avg_s,
                    aspect="auto",
                    origin="lower",
                    cmap="RdBu_r",
                    norm=norm_hz,
                    extent=[-0.20, 0.40, -0.5, len(CONTR_GRID) - 0.5],
                    interpolation="nearest",
                )
                ax.axvline(0.0, color="black", ls="--", lw=1.0)
                ax.axhline(4.0, color="black", ls=":", lw=0.8)
                ax.set_yticks(range(len(CONTR_GRID)))
                ax.set_yticklabels(y_lbls if ci == 0 else [], fontsize=7.5)
                if ci == 0:
                    ax.set_ylabel(f"Frontal {cls}\nAligned Contrast", fontsize=9)
                ax.set_title(f"Frontal {cls} — {g} ({len(m_surfs)}m)", fontsize=9)

    # Row 2 Col 0: Behavioral Median Reaction Time across genotypes
    rng = np.random.default_rng(11)
    for gi, g in enumerate(GENOTYPES):
        mv = beh_df[beh_df["genotype"] == g].groupby("subject")["session_median_rt_ms"].mean().dropna().to_numpy()
        mu = float(np.mean(mv)) if mv.size else np.nan
        se = float(np.std(mv, ddof=1) / np.sqrt(mv.size)) if mv.size > 1 else 0.0
        axes[2, 0].bar(gi, mu, yerr=se, width=0.58, color=gen_colors[g], alpha=0.82, capsize=3)
        axes[2, 0].scatter(np.full(mv.size, gi) + rng.uniform(-0.15, 0.15, size=mv.size), mv, color="black", s=16, alpha=0.65)
    axes[2, 0].set_xticks(range(len(GENOTYPES)))
    axes[2, 0].set_xticklabels(GENOTYPES, fontsize=8.5)
    axes[2, 0].set_ylabel("Mouse Mean Median RT (ms)")
    axes[2, 0].set_title("Behavioral Reaction Time (firstMovement - stimOn)", fontsize=9)

    # Row 2 Cols 1-2: Movement-Aligned Frontal EXC & PV kernels ([-0.25, +0.35 s])
    t_mv = np.linspace(-0.245, 0.345, 60)
    for col_i, cls in [(1, "EXC"), (2, "PV")]:
        ax = axes[2, col_i]
        for g in GENOTYPES:
            sub = u_df[(u_df["is_frontal_cortex"] == True) & (u_df["genotype"] == g) & (u_df["pred_mm_raw"] == cls)]
            m_ks = []
            for _, mgrp in sub.groupby("subject"):
                mk = np.nanmean(unit_move_hz[mgrp.index.to_numpy()], axis=0)
                if np.any(np.isfinite(mk)):
                    m_ks.append(mk)
            if not m_ks:
                continue
            arr = np.stack(m_ks, axis=0)
            mu = np.nanmean(arr, axis=0)
            se = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(len(arr)) if len(arr) > 1 else np.zeros_like(mu)
            ax.plot(t_mv, mu, color=gen_colors[g], lw=1.7, label=g)
            ax.fill_between(t_mv, mu - se, mu + se, color=gen_colors[g], alpha=0.15)
        ax.axvline(0.0, color="black", ls="--", lw=0.9)
        ax.axhline(0.0, color="gray", ls=":", lw=0.8)
        ax.set_xlabel("Time from firstMovement (s)")
        ax.set_ylabel("ΔFR (Hz vs [-0.25, -0.15s])")
        ax.set_title(f"Movement-Aligned Frontal {cls}", fontsize=9)
        ax.legend(fontsize=7.5)

    # Row 2 Col 3: Go-Cue Band [15, 45 ms] on 0% Contrast vs High Contrast in Frontal EXC & PV
    groups4 = [("EXC", "gocue_0c_hz"), ("EXC", "gocue_hc_hz"), ("PV", "gocue_0c_hz"), ("PV", "gocue_hc_hz")]
    x4 = np.arange(len(groups4))
    w4 = 0.19
    fr_u = u_df[u_df["is_frontal_cortex"] == True]
    for gi, g in enumerate(GENOTYPES):
        means, sems = [], []
        for cls, met in groups4:
            mv = fr_u[(fr_u["genotype"] == g) & (fr_u["pred_mm_raw"] == cls)].groupby("subject")[met].mean().dropna()
            means.append(float(mv.mean()) if len(mv) else np.nan)
            sems.append(float(mv.std(ddof=1) / np.sqrt(len(mv))) if len(mv) > 1 else 0.0)
        axes[2, 3].bar(x4 + (gi - 1.5) * w4, means, yerr=sems, width=w4, label=g, color=gen_colors[g], capsize=2)
    axes[2, 3].axhline(0.0, color="black", ls=":")
    axes[2, 3].set_xticks(x4)
    axes[2, 3].set_xticklabels([f"{c}\n{'0%c' if '0c' in m else 'HC'}" for c, m in groups4], fontsize=8)
    axes[2, 3].set_ylabel("Go-Cue Window [15-45 ms] ΔFR (Hz)")
    axes[2, 3].set_title("Go-Cue Band (0%-Contrast vs High Contrast)", fontsize=9)
    axes[2, 3].legend(fontsize=7)

    fig.suptitle("Stage 2.8: Raw ΔFR (Hz) Frontal Kernels, Go-Cue Band, & Movement Alignment", fontsize=12, y=0.985)
    fig.subplots_adjust(left=0.055, right=0.905, top=0.93, bottom=0.07, wspace=0.26, hspace=0.30)
    if im is not None:
        cax = fig.add_axes([0.92, 0.39, 0.014, 0.52])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Mouse-Mean ΔFR (Hz vs Pre-Stim)", fontsize=9)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_visual_pv_lag_audit(
    p_df: pd.DataFrame,
    full_xcorr: np.ndarray,
    pv_audit: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(20.5, 4.8), dpi=150)
    gen_colors = {"WT": "#4d4d4d", "Fmr1": "#e41a1c", "Cntnap2": "#377eb8", "Shank3B": "#4daf4a"}
    vpv = p_df[(p_df["label_source"] == "mm_raw") & (p_df["region"] == "Visual") & (p_df["inh_subset"] == "PV")].copy()
    vpv3 = vpv[vpv["kernel_xcorr_peak"] >= 0.30]
    lags_ms = np.arange(-50, 51) * 2.0

    # Panel 1: Mean +/- SEM Visual EXC-Kernel * PV-Kernel curve (peak >= 0.30)
    for g in GENOTYPES:
        sub = vpv3[vpv3["genotype"] == g]
        m_cs = []
        for _, mgrp in sub.groupby("subject"):
            mc = np.nanmean(full_xcorr[mgrp.index.to_numpy()], axis=0)
            if np.any(np.isfinite(mc)):
                m_cs.append(mc)
        if not m_cs:
            continue
        arr = np.stack(m_cs, axis=0)
        mu = np.nanmean(arr, axis=0)
        se = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(len(arr)) if len(arr) > 1 else np.zeros_like(mu)
        axes[0].plot(lags_ms, mu, color=gen_colors[g], lw=1.8, label=f"{g} ({len(arr)}m)")
        axes[0].fill_between(lags_ms, mu - se, mu + se, color=gen_colors[g], alpha=0.15)
    axes[0].axvline(0.0, color="black", ls="--", lw=0.9)
    axes[0].axhline(0.0, color="gray", ls=":", lw=0.8)
    axes[0].set_xlim(-80.0, 80.0)
    axes[0].set_xlabel("Lag t_PV - t_EXC (ms)")
    axes[0].set_ylabel("Kernel Cross-Corr R(lag)")
    axes[0].set_title("Visual EXC ★ PV Lag Curve (peak >= 0.30)", fontsize=9.5)
    axes[0].legend(fontsize=8)

    # Panel 2: Per-mouse lag_ms across WT & ASD strains + All_ASD pooled perm_p
    rng = np.random.default_rng(19)
    for gi, g in enumerate(GENOTYPES):
        mv = vpv3[vpv3["genotype"] == g].groupby("subject")["kernel_xcorr_lag_ms"].mean().dropna().to_numpy()
        axes[1].bar(gi, float(np.mean(mv)), yerr=(float(np.std(mv, ddof=1)/np.sqrt(len(mv))) if len(mv)>1 else 0.0), width=0.58, color=gen_colors[g], alpha=0.78, capsize=3)
        axes[1].scatter(np.full(mv.size, gi) + rng.uniform(-0.14, 0.14, size=mv.size), mv, color="black", s=20, alpha=0.75)
    axes[1].axhline(0.0, color="black", ls=":")
    pool_row = next((r for r in pv_audit["pooled_all_asd_vs_wt"] if r["threshold"] == "peak_ge_0.30" and r["metric"] == "kernel_xcorr_lag_ms"), None)
    if pool_row:
        axes[1].text(1.5, 22.0, f"All_ASD vs WT\nbeta={pool_row['beta']:+.1f} ms\nperm_p={pool_row['perm_p']:.4f}\nLOMO max_p={pool_row.get('lomo_max_perm_p', np.nan):.4f}", ha="center", fontsize=8, bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    axes[1].set_xticks(range(len(GENOTYPES)))
    axes[1].set_xticklabels(GENOTYPES, fontsize=9)
    axes[1].set_ylim(-60.0, 42.0)
    axes[1].set_ylabel("Mouse Mean Peak Lag (ms)")
    axes[1].set_title("Visual PV Lag Shift (peak >= 0.30)", fontsize=9.5)

    # Panel 3: Clean non-overlapping 2D Probe x Lag Heatmap (Visual PV sorted by genotype & lag)
    norm_lag = TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=0.9)
    rows_m, bounds, lbls = [], [0], []
    for g in GENOTYPES:
        gs = vpv[vpv["genotype"] == g].sort_values("kernel_xcorr_lag_ms")
        if gs.empty:
            continue
        rows_m.append(full_xcorr[gs.index.to_numpy()])
        bounds.append(bounds[-1] + len(gs))
        lbls.append((0.5 * (bounds[-2] + bounds[-1]), f"{g} ({len(gs)})"))
    mat = np.vstack(rows_m)
    im = axes[2].imshow(mat, aspect="auto", cmap="RdBu_r", norm=norm_lag, extent=[-100, 100, mat.shape[0], 0], interpolation="nearest")
    axes[2].axvline(0.0, color="black", ls="--", lw=1.0)
    for b in bounds[1:-1]:
        axes[2].axhline(b, color="black", ls="-", lw=1.1)
    axes[2].set_yticks([y for y, _ in lbls])
    axes[2].set_yticklabels([t for _, t in lbls], fontsize=8)
    axes[2].set_xlim(-80.0, 80.0)
    axes[2].set_xlabel("Lag t_PV - t_EXC (ms)")
    axes[2].set_title("2D Visual PV Probe × Lag XCorr", fontsize=9.5)
    cb = fig.colorbar(im, ax=axes[2], shrink=0.85, pad=0.02)
    cb.set_label("R(lag)", fontsize=8.5)

    # Panel 4: Early sensory window [-0.05, +0.15s] lag vs Full window lag & onset50_diff
    comp_mets = [
        ("kernel_xcorr_lag_ms", "Full Win\nXCorr Lag"),
        ("early_xcorr_lag_ms", "Early Sensory\nXCorr Lag"),
        ("inh_minus_exc_peak_ms", "PV-EXC\nPeak Diff"),
        ("inh_minus_exc_onset50_ms", "PV-EXC\nOnset50 Diff"),
    ]
    x4 = np.arange(len(comp_mets))
    w4 = 0.19
    for gi, g in enumerate(GENOTYPES):
        means, sems = [], []
        for mk, _ in comp_mets:
            mv = vpv[vpv["genotype"] == g].groupby("subject")[mk].mean().dropna()
            means.append(float(mv.mean()) if len(mv) else np.nan)
            sems.append(float(mv.std(ddof=1) / np.sqrt(len(mv))) if len(mv) > 1 else 0.0)
        axes[3].bar(x4 + (gi - 1.5) * w4, means, yerr=sems, width=w4, label=g, color=gen_colors[g], capsize=2)
    axes[3].axhline(0.0, color="black", ls=":")
    axes[3].set_xticks(x4)
    axes[3].set_xticklabels([l for _, l in comp_mets], fontsize=8)
    axes[3].set_ylabel("Timing Difference (ms)")
    axes[3].set_title("Window & Onset Sensitivity (Visual PV)", fontsize=9.5)
    axes[3].legend(fontsize=7.5)

    fig.suptitle("Stage 2.8: Convergent Visual PV Lag Audit (Window, Peak Filter, Pooled ASD, & LOMO)", fontsize=12, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _format_stage2_8_summary(res: dict[str, Any]) -> str:
    lines = ["# Stage 2.8 Summary: Mechanistic Verification Audits\n"]

    lines.append("## 1. Audit 1 — Fmr1 Frontal State De-Confounding (`pre_inh -> early_exc`)\n")
    lines.append("| Region | Subset | Metric | Beta +/- SE | perm_p | perm_q | wf_raw perm_p |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for r in res["audit1_deconfounding"]:
        if r["genotype"] == "Fmr1" and r["region"] == "Frontal":
            wfs = f"{r['wf_raw_perm_p']:.3e}" if r.get("wf_raw_perm_p") is not None else "n/a"
            lines.append(
                f"| {r['region']} | {r['inh_subset']} | {r['metric']} | "
                f"{r['beta']:+.4f} +/- {r['se']:.4f} | {r['perm_p']:.3e} | {r['perm_q_value']:.3e} | {wfs} |"
            )

    lines.append("\n### Fmr1 Frontal SST/INH LOMO Jackknife Stability\n")
    for it in res["fmr1_lomo_audits"]:
        lines.append(
            f"- `{it['inh_subset']}` `{it['label']}`: full={it['full_beta']:+.4f}, "
            f"LOMO=[{it['lomo_min_beta']:+.4f}, {it['lomo_max_beta']:+.4f}], "
            f"max perm_p={it['lomo_max_perm_p']:.3e}, sign_consistent={it['lomo_sign_consistent']}"
        )

    lines.append("\n## 2. Audit 2 — Behavioral Timing, Frontal ΔFR (Hz), Go-Cue, & Movement Control\n")
    for g in GENOTYPES:
        m = res["audit2_behavioral_timing"]["by_genotype"][g]["means"]
        lines.append(
            f"- `{g}`: median_rt=`{m['session_median_rt_ms']:.1f} ms`, gocue_off=`{m['session_median_gocue_offset_ms']:+.2f} ms`, "
            f"move_dur=`{m['session_median_move_dur_ms']:.1f} ms`, fast<100ms=`{100*m['frac_fast_rt_100ms']:.1f}%`"
        )
    lines.append("\n- Frontal RT-covariate & raw ΔFR (Hz) / movement-aligned nominal hits (`perm_p < 0.05` or key controls):")
    for r in res["audit2_rt_sensitivity"] + [x for x in res["audit2_frontal_hz_and_move"] if x["perm_p"] < 0.05]:
        grp = r.get("cell_type") or r.get("label", "")
        lines.append(
            f"  - `{r['region']}` `{grp}` `{r['metric']}` `{r['genotype']}`: "
            f"beta={r['beta']:+.4f}, perm_p={r['perm_p']:.3e}, wf_match={r.get('dir_match_wf_raw')}"
        )

    lines.append("\n## 3. Audit 3 — Convergent Visual PV Lag Audit (`All_ASD vs. WT` & Peak Filters)\n")
    lines.append("| Threshold | Metric | Beta (All_ASD - WT) | WT Mean | ASD Mean | perm_p | wf_raw perm_p | LOMO max_perm_p |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in res["audit3_visual_pv_lag"]["pooled_all_asd_vs_wt"]:
        wfs = f"{r['wf_raw_perm_p']:.3e}" if r.get("wf_raw_perm_p") is not None else "n/a"
        lo_s = f"{r['lomo_max_perm_p']:.3e}" if r.get("lomo_max_perm_p") is not None else "n/a"
        lines.append(
            f"| {r['threshold']} | {r['metric']} | {r['beta']:+.2f} | "
            f"{r['mouse_mean_wt']:+.2f} | {r['mouse_mean_mut']:+.2f} | {r['perm_p']:.3e} | {wfs} | {lo_s} |"
        )
    return "\n".join(lines) + "\n"


def run_stage2_8(cfg: dict[str, Any], force_recompute: bool = False) -> dict[str, Any]:
    """Execute Stage 2.8 mechanistic verification pass."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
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

    beh_df, u_df, p_df, arrays = extract_stage2_8_mechanistic(cfg, force_recompute=force_recompute)
    u_df["high_conf_mm"] = u_df["maxprob_mm_raw"] >= hc_thr

    # Merge Stage 2.7 kinetics onto u_df for RT-covariate sensitivity audit
    s27_path = derived_dir / cfg["paths"].get("stage2_7_units_file", "ibl_asd_stage2_7_unit_kernels.parquet")
    if s27_path.exists():
        u27 = pd.read_parquet(s27_path)[["unit_id", "peak_latency_ms", "fwhm_ms", "evoked_peak_z", "evoked_early_z", "evoked_late_z", "suppression_index"]]
        u_df = u_df.merge(u27, on="unit_id", how="left")

    # Audit 1: Fmr1 state de-confounding
    deconf_res = _run_probe_interaction_family(
        p_df,
        (
            "m0_beta_pre_inh",
            "m1_beta_pre_inh_ctrl",
            "m1_beta_pre_exc_persist",
            "m2_beta_pre_inh_on_delta_exc",
            "m3_pre_ei_sync",
            "m3_pre_ei_sync_detrend",
            "early_inh_on_late_delta_exc",
        ),
        alpha,
        min_pu,
        min_pm,
        n_perm,
    )
    fr_mm = p_df[(p_df["label_source"] == "mm_raw") & (p_df["region"] == "Frontal")]
    fmr1_lomo = []
    for subn in ("SST", "INH"):
        sub_s = fr_mm[fr_mm["inh_subset"] == subn]
        for mk, lbl in [
            ("m0_beta_pre_inh", "m0_raw"),
            ("m1_beta_pre_inh_ctrl", "m1_state_ctrl"),
            ("m2_beta_pre_inh_on_delta_exc", "m2_delta_exc"),
            ("m3_pre_ei_sync_detrend", "m3_detrend_sync"),
        ]:
            rec = next((r for r in deconf_res if r["region"] == "Frontal" and r["inh_subset"] == subn and r["metric"] == mk and r["genotype"] == "Fmr1"), None)
            lo = _lomo_jackknife_probe(sub_s, mk, "Fmr1", n_perm=n_perm)
            fmr1_lomo.append({"inh_subset": subn, "metric": mk, "label": lbl, "full_beta": rec["beta"] if rec else np.nan, **lo})

    # Audit 2: Behavioral timing + Frontal/Visual raw Hz, floored-Z, Go-cue, & Movement-aligned kinetics
    beh_res = _audit_behavioral_timing(beh_df, alpha=alpha, n_perm=n_perm)
    hz_move_res = _run_hardened_unit_family(
        u_df,
        (
            "evoked_peak_hz",
            "evoked_early_hz",
            "evoked_late_hz",
            "suppression_hz",
            "floored_peak_z",
            "floored_early_z",
            "floored_late_z",
            "gocue_0c_hz",
            "gocue_hc_hz",
            "premove_early_hz",
            "premove_peak_latency_ms",
            "move_peak_hz",
            "move_peak_latency_ms",
            "move_fwhm_ms",
            "move_late_hz",
        ),
        CONFIRMATORY_CLASSES,
        ("Frontal_All", "Visual"),
        min_u,
        min_m,
        alpha,
        n_perm,
        apply_fdr=True,
    )

    # RT-covariate sensitivity on Stage 2.7 Frontal EXC/PV kinetic hits
    rt_sens: list[dict[str, Any]] = []
    if "peak_latency_ms" in u_df.columns:
        fr_exc = u_df[(u_df["is_frontal_cortex"] == True) & (u_df["pred_mm_raw"] == "EXC")]
        for met in ("peak_latency_ms", "fwhm_ms", "evoked_early_z", "evoked_early_hz"):
            res = fit_mouse_clustered_contrast(
                fr_exc, met, cat_covariates=["layer"], num_covariates=["session_median_rt_ms"],
                min_units_per_group=min_u, min_mice_per_group=min_m, n_perm=n_perm,
            )
            for g in ("Shank3B", "Cntnap2"):
                if g in res:
                    rt_sens.append({"region": "Frontal_All", "label": "EXC + RT cov", "metric": met, "genotype": g, **res[g]})

    # Audit 3: Visual PV lag audit
    pv_audit = _audit_visual_pv_lag(p_df, alpha=alpha, n_perm=n_perm)

    out = {
        "audit1_deconfounding": deconf_res,
        "fmr1_lomo_audits": fmr1_lomo,
        "audit2_behavioral_timing": beh_res,
        "audit2_frontal_hz_and_move": hz_move_res,
        "audit2_rt_sensitivity": rt_sens,
        "audit3_visual_pv_lag": pv_audit,
    }

    (reports_dir / "stage2_8_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (reports_dir / "summary_tables.md").write_text(_format_stage2_8_summary(out), encoding="utf-8")

    _plot_fmr1_state_deconfounding(p_df, deconf_res, fmr1_lomo, reports_dir / "stage2_8_fmr1_state_deconfounding.png")
    _plot_frontal_hz_and_movement_control(
        u_df, arrays["unit_surf_hz"], arrays["unit_move_hz"], beh_df,
        reports_dir / "stage2_8_frontal_hz_and_movement_control.png",
    )
    _plot_visual_pv_lag_audit(
        p_df, arrays["probe_full_xcorr"], pv_audit,
        reports_dir / "stage2_8_visual_pv_lag_convergent_audit.png",
    )

    print(
        f"Saved Stage 2.8 results -> {reports_dir} | "
        f"Audit1 perm_fdr={sum(1 for r in deconf_res if r.get('perm_fdr_sig'))} | "
        f"Audit2 perm_fdr={sum(1 for r in hz_move_res if r.get('perm_fdr_sig'))} | "
        f"Audit3 pooled_perm_fdr={sum(1 for r in pv_audit['pooled_all_asd_vs_wt'] if r.get('perm_fdr_sig'))}"
    )
    return out
