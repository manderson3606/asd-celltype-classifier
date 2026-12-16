"""Cross-lab WT validation: proportions, CCF-anchored laminar depth, and IBL CCGs."""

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
    normalized_entropy,
)

CROSS_LAB_MODELS = [
    ("full", "full_multimodal", "Full Multimodal"),
    ("nodepth", "no_depth_multimodal", "No-Depth Multimodal"),
    ("morph", "morphology_depth_only", "Morph+Depth Only"),
    ("wfonly", "waveform_only_no_depth", "Waveform Only (No Depth)"),
]


def _plot_confusion_matrices(
    models: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    panels = [
        ("Full Multimodal", models["full_multimodal"]),
        ("No-Depth Multimodal", models["no_depth_multimodal"]),
        ("Morph+Depth Only", models["morphology_depth_only"]),
        ("Waveform Only (No Depth)", models["waveform_only_no_depth"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), dpi=150)
    for ax, (title, res) in zip(axes.ravel(), panels):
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
        ax.set_title(
            f"{title}\n(4c mF1={res['macro_f1']:.2f}, 3c IN bal={res['interneuron_3class_bal_acc']:.2f})",
            fontsize=9.5,
        )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_laminar_profiles(
    df_allen_labeled: pd.DataFrame,
    df_ibl: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3), dpi=150, sharex=True, sharey=True)
    palette = {"EXC": "#377eb8", "PV": "#e41a1c", "SST": "#4daf4a", "VIP": "#984ea3"}

    panels = [
        (axes[0], "Allen Ground Truth", df_allen_labeled, "ground_truth_label"),
        (axes[1], "IBL WT (Full Multimodal)", df_ibl, "pred_full_bal"),
        (axes[2], "IBL WT (No-Depth Multimodal)", df_ibl, "pred_nodepth_bal"),
        (axes[3], "IBL WT (Morph+Depth Only)", df_ibl, "pred_morph_bal"),
    ]
    for ax, title, df_sub, col in panels:
        for cls in CLASSES:
            vals = df_sub.loc[df_sub[col] == cls, "normalized_cortical_depth"].dropna()
            if len(vals) >= 4:
                sns.kdeplot(
                    vals,
                    ax=ax,
                    label=f"{cls} (n={len(vals)})",
                    color=palette[cls],
                    linewidth=2.0,
                    clip=(0.0, 1.0),
                )
            elif len(vals) > 0:
                ax.scatter(
                    vals,
                    np.zeros(len(vals)) + 0.15,
                    color=palette[cls],
                    label=f"{cls} (n={len(vals)})",
                    zorder=5,
                )
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("CCF-Anchored Cortical Depth (0=Pia, 1=WM)")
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
        return {"n_ccg_verified": 0, "fisher_p_one_sided": None, "odds_ratio": None}

    is_pred_exc = sub[pred_col] == "EXC"
    is_ccg_exc = sub["ccg_label"] == "EXC_CCG"

    a = int(np.sum(is_pred_exc & is_ccg_exc))
    b = int(np.sum(is_pred_exc & (~is_ccg_exc)))
    c = int(np.sum((~is_pred_exc) & is_ccg_exc))
    d = int(np.sum((~is_pred_exc) & (~is_ccg_exc)))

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
    ccg_results: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=150, sharey=True)
    panels = [
        (axes[0], "Full Multimodal", ccg_results["full"]),
        (axes[1], "No-Depth Multimodal", ccg_results["nodepth"]),
        (axes[2], "Morph+Depth Only", ccg_results["morph"]),
        (axes[3], "Waveform Only (No Depth)", ccg_results["wfonly"]),
    ]
    for ax, label, res in panels:
        p_val = res.get("fisher_p_one_sided")
        p_str = f"{p_val:.2e}" if p_val is not None else "n/a"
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
        ax.set_title(f"{label}\n(Fisher p={p_str})", fontsize=9.5)
        ax.legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("Fraction of CCG-verified units")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_cross_lab_validation(
    cfg: dict[str, Any],
    train_artifacts: dict[str, Any],
) -> Path:
    """Apply all 4 Allen-trained cross-lab models to IBL WT units (no Allen EM prior weights)."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    ibl_fname = cfg["paths"].get("ibl_features_file", "ibl_wt_poc_features.parquet")
    ibl_path = derived_dir / ibl_fname
    df_ibl_all = pd.read_parquet(ibl_path)
    n_ibl_total = len(df_ibl_all)
    df_ibl = df_ibl_all[df_ibl_all["wf_is_positive_spike"] == 0.0].copy().reset_index(drop=True)
    n_ibl_pos = n_ibl_total - len(df_ibl)

    models = train_artifacts["models"]
    for tag, model_key, _label in CROSS_LAB_MODELS:
        m_info = models[model_key]
        clf = m_info["final_model"]
        feats = m_info["feature_cols"]
        p_bal = clf.predict_proba(df_ibl[feats])
        ent = normalized_entropy(p_bal)
        df_ibl[f"pred_{tag}_bal"] = [CLASSES[i] for i in np.argmax(p_bal, axis=1)]
        df_ibl[f"entropy_{tag}"] = ent
        df_ibl[f"maxprob_{tag}_bal"] = np.max(p_bal, axis=1)
        for ci, cls in enumerate(CLASSES):
            df_ibl[f"prob_{tag}_bal_{cls}"] = p_bal[:, ci]

    pred_fname = ibl_fname.replace("_features.parquet", "_predictions.parquet")
    df_ibl.to_parquet(derived_dir / pred_fname, index=False)

    df_vis = df_ibl[df_ibl["is_visual_cortex"] == True]
    proportions: dict[str, Any] = {
        "all_cortex": {"n_units": int(len(df_ibl))},
        "visual_cortex_only": {"n_units": int(len(df_vis))},
        "agreements": {
            "full_vs_morph": float(np.mean(df_ibl["pred_full_bal"] == df_ibl["pred_morph_bal"])),
            "full_vs_nodepth": float(np.mean(df_ibl["pred_full_bal"] == df_ibl["pred_nodepth_bal"])),
            "full_vs_wfonly": float(np.mean(df_ibl["pred_full_bal"] == df_ibl["pred_wfonly_bal"])),
            "nodepth_vs_wfonly": float(np.mean(df_ibl["pred_nodepth_bal"] == df_ibl["pred_wfonly_bal"])),
        },
    }
    for tag, model_key, _label in CROSS_LAB_MODELS:
        proportions["all_cortex"][model_key] = (
            df_ibl[f"pred_{tag}_bal"].value_counts(normalize=True).to_dict()
        )
        proportions["visual_cortex_only"][model_key] = (
            df_vis[f"pred_{tag}_bal"].value_counts(normalize=True).to_dict()
            if not df_vis.empty
            else {}
        )

    # Laminar depth summaries + IBL layer distribution
    depth_summary: dict[str, Any] = {}
    for label, sub, col in [
        ("allen_ground_truth", train_artifacts["df_labeled"], "ground_truth_label"),
        ("ibl_wt_full", df_ibl, "pred_full_bal"),
        ("ibl_wt_nodepth", df_ibl, "pred_nodepth_bal"),
        ("ibl_wt_morph", df_ibl, "pred_morph_bal"),
        ("ibl_wt_wfonly", df_ibl, "pred_wfonly_bal"),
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

    ibl_layer_breakdown = (
        df_ibl.groupby("layer")["pred_full_bal"]
        .value_counts()
        .unstack(fill_value=0)
        .to_dict(orient="index")
    )

    # Independent CCG confirmation inside IBL WT
    ccg_results: dict[str, dict[str, Any]] = {}
    for tag, _model_key, _label in CROSS_LAB_MODELS:
        ccg_results[tag] = _ccg_enrichment_check(df_ibl, f"pred_{tag}_bal")

    _plot_confusion_matrices(models, reports_dir / "confusion_matrices.png")
    _plot_laminar_profiles(train_artifacts["df_labeled"], df_ibl, reports_dir / "laminar_profiles.png")
    _plot_ibl_ccg_validation(ccg_results, reports_dir / "ibl_ccg_validation.png")

    def _serialize_model_res(res: dict[str, Any]) -> dict[str, Any]:
        return {
            "n_raw_features": len(res["feature_cols"]),
            "n_transformed_features": res["n_transformed_features"],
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
            "no_depth_multimodal": _serialize_model_res(models["no_depth_multimodal"]),
            "morphology_depth_only": _serialize_model_res(models["morphology_depth_only"]),
            "waveform_only_no_depth": _serialize_model_res(models["waveform_only_no_depth"]),
            "unfiltered_multimodal": _serialize_model_res(models["unfiltered_multimodal"]),
        },
        "go_nogo": train_artifacts["go_nogo"],
        "ibl_wt_validation": {
            "n_total_good_cortical": int(n_ibl_total),
            "n_positive_spikes_dropped": int(n_ibl_pos),
            "n_negative_spike_units": int(len(df_ibl)),
            "n_insertions": int(df_ibl["eid"].nunique()) if not df_ibl.empty else 0,
            "n_subjects": int(df_ibl["subject"].nunique()) if not df_ibl.empty else 0,
            "proportions": proportions,
            "laminar_depths": depth_summary,
            "ibl_layer_breakdown": ibl_layer_breakdown,
            "ccg_validation": {
                model_key: ccg_results[tag] for tag, model_key, _label in CROSS_LAB_MODELS
            },
        },
    }

    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved cross-lab metrics and plots to {reports_dir}")
    print("IBL WT full_multimodal proportions:", proportions["all_cortex"]["full_multimodal"])
    print("IBL WT no_depth_multimodal proportions:", proportions["all_cortex"]["no_depth_multimodal"])
    for tag, model_key, _label in CROSS_LAB_MODELS:
        c = ccg_results[tag]
        print(f"IBL WT CCG ({model_key}): {c.get('contingency_2x2')} p={c.get('fisher_p_one_sided')}")
    return metrics_path
