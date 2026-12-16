"""Cross-lab WT validation: proportions, laminar depth profiles, and independent IBL CCGs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import fisher_exact

from asd_celltype.models.baseline_lgbm import (
    CLASSES,
    apply_bayes_priors,
    normalized_entropy,
)


def _plot_confusion_matrices(
    res_full: dict[str, Any],
    res_morph: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    for ax, title, res in [
        (axes[0], f"Full Multimodal (LOMO macro-F1={res_full['macro_f1']:.2f})", res_full),
        (axes[1], f"Morphology + Depth Only (macro-F1={res_morph['macro_f1']:.2f})", res_morph),
    ]:
        cm = np.asarray(res["confusion_matrix"], dtype=float)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{int(cm[i, j])}\n({cm_norm[i, j]*100:.0f}%)"
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            vmin=0.0,
            vmax=1.0,
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")
        ax.set_title(title, fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_laminar_profiles(
    df_allen_labeled: pd.DataFrame,
    df_ibl: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), dpi=150, sharex=True, sharey=True)
    palette = {"EXC": "#377eb8", "PV": "#e41a1c", "SST": "#4daf4a", "VIP": "#984ea3"}

    panels = [
        (axes[0], "Allen Ground Truth", df_allen_labeled, "ground_truth_label"),
        (axes[1], "IBL WT (Full Multimodal)", df_ibl, "pred_full_bal"),
        (axes[2], "IBL WT (Morph+Depth Only)", df_ibl, "pred_morph_bal"),
    ]
    for ax, title, df_sub, col in panels:
        for cls in CLASSES:
            vals = df_sub.loc[df_sub[col] == cls, "normalized_cortical_depth"].dropna()
            if len(vals) >= 3:
                sns.kdeplot(
                    vals,
                    ax=ax,
                    label=f"{cls} (n={len(vals)})",
                    color=palette[cls],
                    linewidth=2.0,
                    clip=(0.0, 1.0),
                )
            elif len(vals) > 0:
                ax.scatter(vals, np.zeros(len(vals)) + 0.1, color=palette[cls], label=f"{cls} (n={len(vals)})")
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Normalized Cortical Depth (0=Pia, 1=WM)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Density")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _ccg_enrichment_check(df_ibl: pd.DataFrame, pred_col: str) -> dict[str, Any]:
    """Check whether predicted EXC vs INH units enrich for EXC_CCG peaks vs INH_CCG troughs."""
    sub = df_ibl[df_ibl["ccg_label"].isin(["EXC_CCG", "INH_CCG"])].copy()
    if sub.empty:
        return {"n_ccg_verified": 0, "fisher_p": None, "odds_ratio": None}

    is_pred_exc = sub[pred_col] == "EXC"
    is_ccg_exc = sub["ccg_label"] == "EXC_CCG"

    a = int(np.sum(is_pred_exc & is_ccg_exc))       # Pred EXC & CCG EXC
    b = int(np.sum(is_pred_exc & (~is_ccg_exc)))    # Pred EXC & CCG INH
    c = int(np.sum((~is_pred_exc) & is_ccg_exc))    # Pred INH & CCG EXC
    d = int(np.sum((~is_pred_exc) & (~is_ccg_exc))) # Pred INH & CCG INH

    odds, p_val = fisher_exact([[a, b], [c, d]], alternative="greater")
    by_pred = (
        sub.groupby(pred_col)["ccg_label"]
        .value_counts()
        .unstack(fill_value=0)
        .to_dict(orient="index")
    )
    return {
        "n_ccg_verified": int(len(sub)),
        "contingency_2x2": {
            "pred_EXC_ccg_EXC": a,
            "pred_EXC_ccg_INH": b,
            "pred_INH_ccg_EXC": c,
            "pred_INH_ccg_INH": d,
        },
        "odds_ratio": float(odds) if np.isfinite(odds) else None,
        "fisher_p_one_sided": float(p_val),
        "ccg_counts_by_predicted_class": by_pred,
    }


def _plot_ibl_ccg_validation(
    ccg_full: dict[str, Any],
    ccg_morph: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150, sharey=True)
    for ax, title, res in [
        (axes[0], f"Full Multimodal (p={ccg_full.get('fisher_p_one_sided', 1.0):.2e})", ccg_full),
        (axes[1], f"Morph+Depth Only (p={ccg_morph.get('fisher_p_one_sided', 1.0):.2e})", ccg_morph),
    ]:
        counts = res.get("ccg_counts_by_predicted_class", {})
        rows = []
        for cls in CLASSES:
            d = counts.get(cls, {})
            n_e = int(d.get("EXC_CCG", 0))
            n_i = int(d.get("INH_CCG", 0))
            tot = max(n_e + n_i, 1)
            rows.append(
                {
                    "class": f"{cls}\n(n={n_e+n_i})",
                    "EXC_CCG": n_e / tot,
                    "INH_CCG": n_i / tot,
                }
            )
        df_p = pd.DataFrame(rows).set_index("class")
        df_p.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            color={"EXC_CCG": "#377eb8", "INH_CCG": "#e41a1c"},
            rot=0,
        )
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Fraction of CCG-verified units")
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_cross_lab_validation(
    cfg: dict[str, Any],
    train_artifacts: dict[str, Any],
) -> Path:
    """Apply Allen-trained models to IBL WT units and evaluate all 3 cross-lab checks."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    ibl_path = derived_dir / "ibl_wt_poc_features.parquet"
    df_ibl_all = pd.read_parquet(ibl_path)
    n_ibl_total = len(df_ibl_all)
    df_ibl = df_ibl_all[df_ibl_all["wf_is_positive_spike"] == 0.0].copy().reset_index(drop=True)
    n_ibl_pos = n_ibl_total - len(df_ibl)

    cal_weights_map = train_artifacts["calibration_weights"]
    models = train_artifacts["models"]

    for tag, model_key in [("full", "full_multimodal"), ("morph", "morphology_depth_only")]:
        m_info = models[model_key]
        clf = m_info["final_model"]
        feats = m_info["feature_cols"]
        w_cal = cal_weights_map[model_key]
        p_bal = clf.predict_proba(df_ibl[feats])
        p_cal = apply_bayes_priors(p_bal, w_cal)
        ent = normalized_entropy(p_cal)
        df_ibl[f"pred_{tag}_bal"] = [CLASSES[i] for i in np.argmax(p_bal, axis=1)]
        df_ibl[f"pred_{tag}_cal"] = [CLASSES[i] for i in np.argmax(p_cal, axis=1)]
        df_ibl[f"entropy_{tag}"] = ent
        df_ibl[f"maxprob_{tag}_cal"] = np.max(p_cal, axis=1)
        for ci, cls in enumerate(CLASSES):
            df_ibl[f"prob_{tag}_cal_{cls}"] = p_cal[:, ci]

    # Save IBL predictions table for inspection
    df_ibl.to_parquet(derived_dir / "ibl_wt_poc_predictions.parquet", index=False)

    # Check 1: Proportions (all cortex & visual cortex subset)
    df_vis = df_ibl[df_ibl["is_visual_cortex"] == True]
    agreement_cal = float(np.mean(df_ibl["pred_full_cal"] == df_ibl["pred_morph_cal"]))
    agreement_bal = float(np.mean(df_ibl["pred_full_bal"] == df_ibl["pred_morph_bal"]))

    proportions = {
        "all_cortex": {
            "n_units": int(len(df_ibl)),
            "full_prior_cal": df_ibl["pred_full_cal"].value_counts(normalize=True).to_dict(),
            "morph_prior_cal": df_ibl["pred_morph_cal"].value_counts(normalize=True).to_dict(),
            "full_balanced_raw": df_ibl["pred_full_bal"].value_counts(normalize=True).to_dict(),
            "morph_balanced_raw": df_ibl["pred_morph_bal"].value_counts(normalize=True).to_dict(),
        },
        "visual_cortex_only": {
            "n_units": int(len(df_vis)),
            "full_prior_cal": df_vis["pred_full_cal"].value_counts(normalize=True).to_dict()
            if not df_vis.empty
            else {},
            "morph_prior_cal": df_vis["pred_morph_cal"].value_counts(normalize=True).to_dict()
            if not df_vis.empty
            else {},
        },
        "full_vs_morph_agreement_cal": agreement_cal,
        "full_vs_morph_agreement_bal": agreement_bal,
    }

    # Check 2: Laminar depth summaries
    depth_summary: dict[str, Any] = {}
    for label, sub, col in [
        ("allen_ground_truth", train_artifacts["df_labeled"], "ground_truth_label"),
        ("ibl_wt_full_bal", df_ibl, "pred_full_bal"),
        ("ibl_wt_morph_bal", df_ibl, "pred_morph_bal"),
        ("ibl_wt_full_cal", df_ibl, "pred_full_cal"),
    ]:
        depth_summary[label] = {
            cls: {
                "n": int((sub[col] == cls).sum()),
                "median_depth": float(sub.loc[sub[col] == cls, "normalized_cortical_depth"].median())
                if (sub[col] == cls).sum() > 0
                else None,
                "mean_depth": float(sub.loc[sub[col] == cls, "normalized_cortical_depth"].mean())
                if (sub[col] == cls).sum() > 0
                else None,
            }
            for cls in CLASSES
        }

    # Check 3: Independent CCG confirmation inside IBL WT
    ccg_full_bal = _ccg_enrichment_check(df_ibl, "pred_full_bal")
    ccg_morph_bal = _ccg_enrichment_check(df_ibl, "pred_morph_bal")
    ccg_full_cal = _ccg_enrichment_check(df_ibl, "pred_full_cal")

    # Generate plots
    _plot_confusion_matrices(
        models["full_multimodal"],
        models["morphology_depth_only"],
        reports_dir / "confusion_matrices.png",
    )
    _plot_laminar_profiles(
        train_artifacts["df_labeled"],
        df_ibl,
        reports_dir / "laminar_profiles.png",
    )
    _plot_ibl_ccg_validation(
        ccg_full_bal,
        ccg_morph_bal,
        reports_dir / "ibl_ccg_validation.png",
    )

    # Assemble lightweight JSON metrics
    def _serialize_model_res(res: dict[str, Any]) -> dict[str, Any]:
        return {
            "n_features": len(res["feature_cols"]),
            "macro_f1": res["macro_f1"],
            "balanced_accuracy": res["balanced_accuracy"],
            "pv_vs_exc_f1": res["pv_vs_exc_f1"],
            "pv_vs_exc_f1_lgbm": res["pv_vs_exc_f1_lgbm"],
            "pv_vs_exc_f1_extratrees": res["pv_vs_exc_f1_extratrees"],
            "interneuron_3class_bal_acc": res["interneuron_3class_bal_acc"],
            "interneuron_3class_macro_f1": res["interneuron_3class_macro_f1"],
            "roc_auc": res["roc_auc"],
            "pr_auc": res["pr_auc"],
            "confusion_matrix": res["confusion_matrix"],
            "classification_report": res["classification_report"],
            "top_features": res["top_features"],
        }

    metrics = {
        "allen_summary": {
            "n_total_good_cortical": train_artifacts["n_total_allen_units"],
            "n_curated_allen_units": train_artifacts["n_curated_allen_units"],
            "n_positive_spikes_dropped": train_artifacts["n_positive_spikes_dropped"],
            "labeled_counts": train_artifacts["label_counts"],
            "n_unlabeled": int(len(train_artifacts["df_unlabeled"])),
            "unlabeled_predictions": train_artifacts["allen_unlabeled_summary"],
        },
        "allen_lomo_cv": {
            "classes": CLASSES,
            "full_multimodal": _serialize_model_res(models["full_multimodal"]),
            "morphology_depth_only": _serialize_model_res(models["morphology_depth_only"]),
            "unfiltered_multimodal": _serialize_model_res(models["unfiltered_multimodal"]),
        },
        "go_nogo": train_artifacts["go_nogo"],
        "ibl_wt_validation": {
            "n_total_good_cortical": int(n_ibl_total),
            "n_positive_spikes_dropped": int(n_ibl_pos),
            "n_negative_spike_units": int(len(df_ibl)),
            "proportions": proportions,
            "laminar_depths": depth_summary,
            "ccg_validation": {
                "full_balanced_raw": ccg_full_bal,
                "morph_balanced_raw": ccg_morph_bal,
                "full_prior_cal": ccg_full_cal,
            },
        },
    }

    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved cross-lab metrics and plots to {reports_dir}")
    print("IBL WT full_balanced_raw proportions:", proportions["all_cortex"]["full_balanced_raw"])
    print("IBL WT full_prior_cal proportions:", proportions["all_cortex"]["full_prior_cal"])
    print("IBL WT CCG validation (full_bal):", ccg_full_bal.get("contingency_2x2"), "p=", ccg_full_bal.get("fisher_p_one_sided"))
    return metrics_path
