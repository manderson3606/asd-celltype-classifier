"""Gate 2.4b-1: Per-genotype classifier integrity, CCG validation, and spike-shape invariance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from asd_celltype.models.baseline_lgbm import CLASSES
from asd_celltype.validation.cross_lab import _ccg_enrichment_check
from asd_celltype.validation.mixed_effects import (
    GENOTYPES,
    apply_bh_fdr_to_records,
    fit_mouse_clustered_contrast,
)


def _region_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "All_Cortex": pd.Series(True, index=df.index),
        "Visual": df["is_visual_cortex"] == True,
        "Frontal_All": df["is_frontal_cortex"] == True,
        "MOs": df["frontal_subregion"] == "MOs",
        "ACA": df["frontal_subregion"] == "ACA",
    }


def run_integrity_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run Gate 2.4b-1 per-genotype CCG, circularity, and spike-shape invariance checks."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_parquet(derived_dir / cfg["paths"]["asd_units_file"])
    stats_cfg = cfg["stats"]
    min_u = int(stats_cfg.get("min_units_per_cell_group", 15))
    min_m = int(stats_cfg.get("min_mice_per_group", 4))
    alpha = float(stats_cfg.get("fdr_alpha", 0.05))

    ccg_audit: dict[str, Any] = {}
    proportion_audit: dict[str, Any] = {}

    for tier_name, df_t, ccg_col in [
        ("strict_plus_rp_amp35", df_all, "ccg_label_all_single"),
        ("strict_lbl1", df_all[df_all["ibl_qc_tier"] == "strict_lbl1"], "ccg_label"),
    ]:
        ccg_audit[tier_name] = {}
        proportion_audit[tier_name] = {}
        rmasks = _region_masks(df_t)

        for rname, rmask in rmasks.items():
            ccg_audit[tier_name][rname] = {}
            proportion_audit[tier_name][rname] = {}
            df_r = df_t[rmask]

            for gen in GENOTYPES:
                df_g = df_r[df_r["genotype"] == gen]
                if df_g.empty:
                    continue
                ccg_mm = _ccg_enrichment_check(df_g, "pred_mm_raw", ccg_col=ccg_col)
                ccg_wf = _ccg_enrichment_check(df_g, "pred_wf_raw", ccg_col=ccg_col)
                ccg_audit[tier_name][rname][gen] = {
                    "n_units": int(len(df_g)),
                    "n_mice": int(df_g["subject"].nunique()),
                    "mm_raw": ccg_mm,
                    "wf_raw": ccg_wf,
                }

                agree_4c = float(np.mean(df_g["pred_mm_raw"] == df_g["pred_wf_raw"]))
                agree_broad = float(
                    np.mean((df_g["pred_mm_raw"] == "EXC") == (df_g["pred_wf_raw"] == "EXC"))
                )
                l56 = df_g[df_g["layer"].isin(["L5", "L6"])]
                proportion_audit[tier_name][rname][gen] = {
                    "n_units": int(len(df_g)),
                    "n_mice": int(df_g["subject"].nunique()),
                    "mm_raw_props": df_g["pred_mm_raw"].value_counts(normalize=True).to_dict(),
                    "wf_raw_props": df_g["pred_wf_raw"].value_counts(normalize=True).to_dict(),
                    "l56_mm_raw_props": l56["pred_mm_raw"].value_counts(normalize=True).to_dict() if not l56.empty else {},
                    "layer_counts": df_g["layer"].value_counts().to_dict(),
                    "agreement_4class": agree_4c,
                    "agreement_broad_ei": agree_broad,
                }

    # Spike-shape invariance check on CCG-verified EXC_CCG and INH_CCG units
    wf_invariance_records: list[dict[str, Any]] = []
    for ccg_cls in ("EXC_CCG", "INH_CCG"):
        df_ccg = df_all[df_all["ccg_label_all_single"] == ccg_cls]
        for feat in ("wf_duration_ms", "wf_repolarization_slope", "wf_halfwidth_ms"):
            contrasts = fit_mouse_clustered_contrast(
                df_ccg,
                feat,
                cat_covariates=["layer"],
                min_units_per_group=min_u,
                min_mice_per_group=min_m,
            )
            for gen, res in contrasts.items():
                wf_invariance_records.append(
                    {
                        "ccg_class": ccg_cls,
                        "feature": feat,
                        "genotype": gen,
                        **res,
                    }
                )
    apply_bh_fdr_to_records(wf_invariance_records, alpha=alpha)

    # Check Gate 2.4b-1 criteria
    all_ctx_exp = ccg_audit["strict_plus_rp_amp35"]["All_Cortex"]
    ccg_pass_by_gen = {}
    for gen in GENOTYPES:
        g_mm = all_ctx_exp.get(gen, {}).get("mm_raw", {})
        or_v = g_mm.get("odds_ratio")
        p_v = g_mm.get("fisher_p_one_sided")
        ccg_pass_by_gen[gen] = bool(
            (or_v is None or or_v >= 2.0) and (p_v is not None and p_v < 0.05)
        )

    large_dur_shifts = [
        r
        for r in wf_invariance_records
        if r["feature"] == "wf_duration_ms" and r["fdr_sig"] and abs(r["beta"]) > 0.06
    ]
    gate_2_4b1 = {
        "ccg_pass_by_genotype_all_cortex": ccg_pass_by_gen,
        "all_genotypes_ccg_passed": all(ccg_pass_by_gen.values()),
        "large_ccg_verified_duration_shifts": large_dur_shifts,
        "gate_2_4b1_passed": bool(all(ccg_pass_by_gen.values()) and not large_dur_shifts),
    }

    audit = {
        "cohort_summary": {
            "n_units_expanded": int(len(df_all)),
            "n_units_strict": int((df_all["ibl_qc_tier"] == "strict_lbl1").sum()),
            "units_by_genotype": df_all["genotype"].value_counts().to_dict(),
            "mice_by_genotype": df_all.groupby("genotype")["subject"].nunique().to_dict(),
            "probes_by_genotype": df_all.groupby("genotype")["probe_uid"].nunique().to_dict(),
        },
        "ccg_audit": ccg_audit,
        "proportion_and_circularity_audit": proportion_audit,
        "ccg_verified_waveform_invariance": wf_invariance_records,
        "gate_2_4b1": gate_2_4b1,
    }
    out_json = reports_dir / "integrity_audit.json"
    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    _plot_integrity_audit(df_all, audit, reports_dir / "integrity_audit.png")
    print(f"Saved Gate 2.4b-1 integrity audit -> {out_json}")
    print("Gate 2.4b-1 summary:", json.dumps(gate_2_4b1, indent=2))
    return audit


def _plot_integrity_audit(df_all: pd.DataFrame, audit: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.5), dpi=150)
    gen_list = list(GENOTYPES)
    gen_colors = {"WT": "#4d4d4d", "Fmr1": "#e41a1c", "Cntnap2": "#377eb8", "Shank3B": "#4daf4a"}

    # Panel 1: Independent CCG Odds Ratio by genotype across Visual & Frontal
    x = np.arange(len(gen_list))
    w = 0.28
    for idx, (reg, lbl) in enumerate([("All_Cortex", "All Cortex"), ("Visual", "Visual"), ("Frontal_All", "Frontal")]):
        vals = []
        for g in gen_list:
            or_v = audit["ccg_audit"]["strict_plus_rp_amp35"][reg].get(g, {}).get("mm_raw", {}).get("odds_ratio")
            vals.append(min(float(or_v), 35.0) if or_v is not None else 35.0)
        axes[0].bar(x + (idx - 1) * w, vals, width=w, label=lbl)
    axes[0].axhline(4.0, color="black", linestyle="--", linewidth=1, label="OR=4 gate")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(gen_list)
    axes[0].set_ylabel("CCG Odds Ratio (EXC vs INH, capped at 35)")
    axes[0].set_title("Per-Genotype CCG Validation (mm_raw)")
    axes[0].legend(fontsize=8)

    # Panel 2: Circularity agreement & broad INH% per genotype
    ag_4c = [
        audit["proportion_and_circularity_audit"]["strict_plus_rp_amp35"]["All_Cortex"][g]["agreement_4class"] * 100.0
        for g in gen_list
    ]
    ag_ei = [
        audit["proportion_and_circularity_audit"]["strict_plus_rp_amp35"]["All_Cortex"][g]["agreement_broad_ei"] * 100.0
        for g in gen_list
    ]
    axes[1].bar(x - 0.18, ag_4c, width=0.35, label="4-Class Agreement (%)")
    axes[1].bar(x + 0.18, ag_ei, width=0.35, label="Broad E/I Agreement (%)")
    axes[1].axhline(88.0, color="red", linestyle=":", linewidth=1)
    axes[1].set_ylim(75, 100)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(gen_list)
    axes[1].set_ylabel("Agreement (%)")
    axes[1].set_title("Circularity Control: wf_raw vs mm_raw")
    axes[1].legend(fontsize=8)

    # Panel 3: Spike duration on CCG-verified EXC_CCG & INH_CCG units across genotypes
    for c_i, ccg_cls in enumerate(("EXC_CCG", "INH_CCG")):
        sub = df_all[df_all["ccg_label_all_single"] == ccg_cls]
        meds = [float(sub.loc[sub["genotype"] == g, "wf_duration_ms"].median()) for g in gen_list]
        q25 = [float(sub.loc[sub["genotype"] == g, "wf_duration_ms"].quantile(0.25)) for g in gen_list]
        q75 = [float(sub.loc[sub["genotype"] == g, "wf_duration_ms"].quantile(0.75)) for g in gen_list]
        xpos = x + (c_i - 0.5) * 0.25
        yerr = [np.array(meds) - np.array(q25), np.array(q75) - np.array(meds)]
        axes[2].errorbar(
            xpos,
            meds,
            yerr=yerr,
            fmt="o",
            capsize=4,
            label=f"{ccg_cls} (median ± IQR)",
            color="#377eb8" if ccg_cls == "EXC_CCG" else "#e41a1c",
        )
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(gen_list)
    axes[2].set_ylabel("Trough-to-Peak Duration (ms)")
    axes[2].set_title("CCG-Verified Spike Duration by Genotype")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
