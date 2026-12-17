"""Cross-lab Step 2.3 validation, domain-alignment diagnostics, and Go/No-Go reporting."""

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
from sklearn.decomposition import PCA

from asd_celltype.features.nemo_tensors import assert_wt_only_dataframe
from asd_celltype.models.baseline_lgbm import CLASSES, normalized_entropy
from asd_celltype.models.nemo_heads import _attach_embeddings_to_df, apply_logit_offsets
from asd_celltype.validation.cross_lab import _ccg_enrichment_check


def _plot_pretraining_curves(hist_summary: dict[str, Any], out_path: Path) -> None:
    hist = pd.DataFrame(hist_summary["history"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=150)

    axes[0].plot(hist["epoch"], hist["loss_infonce"], label="InfoNCE", linewidth=2)
    axes[0].plot(hist["epoch"], hist["loss_total"], label="Total Loss", linewidth=1.5, linestyle="--")
    axes[0].set_title("Contrastive & Total Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(hist["epoch"], hist["loss_coral"], label="3-Way CORAL", color="#e41a1c", linewidth=2)
    axes[1].plot(hist["epoch"], hist["loss_state"], label="VB Active/Passive", color="#4daf4a", linewidth=2)
    axes[1].set_title("Domain & State Alignment Penalties")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    bars_lbl = ["Raw\nAllen-IBL", "Init\nAllen-IBL", "CORAL\nAllen-IBL", "CORAL\nWF-only", "Raw\nVC-VB", "CORAL\nVC-VB"]
    bars_val = [
        hist_summary["raw_domain_probe_auc_allen_vs_ibl"],
        hist_summary["init_emb_domain_probe_auc_allen_vs_ibl"],
        hist_summary["final_emb_domain_probe_auc_allen_vs_ibl"],
        hist_summary["final_wf_emb_domain_probe_auc_allen_vs_ibl"],
        hist_summary["raw_domain_probe_auc_vc_vs_vb"],
        hist_summary["final_emb_domain_probe_auc_vc_vs_vb"],
    ]
    colors = ["#999999", "#b3b3b3", "#377eb8", "#4daf4a", "#999999", "#984ea3"]
    axes[2].bar(bars_lbl, bars_val, color=colors)
    axes[2].axhline(0.5, color="black", linestyle=":", linewidth=1)
    axes[2].set_ylim(0.4, 1.05)
    axes[2].set_ylabel("Linear Domain Probe AUC")
    axes[2].set_title(
        f"Domain Shift Reduction\n(512-way top1={hist_summary['eval_512_retrieval_top1']:.2f}, "
        f"VB act-pas cos={hist_summary['vb_active_vs_passive_emb_cosine']:.2f})",
        fontsize=9,
    )
    plt.xticks(rotation=25, fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_embedding_alignment(
    meta: pd.DataFrame,
    embs: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    rng = np.random.default_rng(42)
    pca_wf = PCA(n_components=2, random_state=42).fit_transform(embs["emb_wf"])
    pca_acg = PCA(n_components=2, random_state=42).fit_transform(embs["emb_acg"])

    # Subsample points cleanly for plotting clarity
    dom_palette = {"allen_vc": "#377eb8", "allen_vb": "#4daf4a", "ibl_wt": "#e41a1c"}
    cls_palette = {"EXC": "#377eb8", "PV": "#e41a1c", "SST": "#4daf4a", "VIP": "#984ea3"}

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=150)
    for col_i, (coords, mod_name) in enumerate([(pca_wf, "NEMO Waveform Embedding"), (pca_acg, "NEMO 3D ACG Embedding")]):
        ax_d = axes[0, col_i]
        for dom in ["allen_vc", "allen_vb", "ibl_wt"]:
            idx = np.where(meta["dataset"].to_numpy() == dom)[0]
            if len(idx) > 1200:
                idx = rng.choice(idx, size=1200, replace=False)
            ax_d.scatter(coords[idx, 0], coords[idx, 1], s=7, alpha=0.35, color=dom_palette[dom], label=f"{dom} (n={np.sum(meta['dataset']==dom)})")
        ax_d.set_title(f"{mod_name} by Domain (CORAL Aligned)", fontsize=10)
        ax_d.set_xlabel("PC1")
        ax_d.set_ylabel("PC2")
        ax_d.legend(markerscale=2, fontsize=8)

        ax_c = axes[1, col_i]
        for cls in CLASSES:
            idx = np.where(meta["ground_truth_label"].to_numpy() == cls)[0]
            if len(idx) > 1200:
                idx = rng.choice(idx, size=1200, replace=False)
            ax_c.scatter(
                coords[idx, 0],
                coords[idx, 1],
                s=10 if cls == "EXC" else 18,
                alpha=0.35 if cls == "EXC" else 0.75,
                color=cls_palette[cls],
                label=f"{cls} (n={np.sum(meta['ground_truth_label']==cls)})",
            )
        ax_c.set_title(f"{mod_name} by Ground-Truth Cell Type", fontsize=10)
        ax_c.set_xlabel("PC1")
        ax_c.set_ylabel("PC2")
        ax_c.legend(markerscale=1.8, fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_step23_confusions(models: dict[str, dict[str, Any]], out_path: Path) -> None:
    panels = [
        ("nemo_wf_only (Cal)", models["nemo_wf_only"]["calibrated"]),
        ("nemo_multimodal_plus_depth (Cal)", models["nemo_multimodal_plus_depth"]["calibrated"]),
        ("stacked_wf_only (Cal)", models["stacked_wf_only"]["calibrated"]),
        ("stacked_multimodal_plus_depth (Cal)", models["stacked_multimodal_plus_depth"]["calibrated"]),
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
            f"{title}\n(mF1={res['macro_f1']:.3f}, PV_EXC={res['pv_vs_exc_f1']:.3f}, "
            f"SST={res['classification_report']['SST']['f1-score']:.3f}, VIP={res['classification_report']['VIP']['f1-score']:.3f})",
            fontsize=9,
        )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_step23_ccg(ccg_exp: dict[str, dict[str, Any]], out_path: Path) -> None:
    keys = [
        ("nemo_wf_only_raw", "NEMO WF Only\n(Raw)"),
        ("nemo_wf_only_cal", "NEMO WF Only\n(Cal)"),
        ("nemo_multimodal_no_depth_cal", "NEMO MM NoDepth\n(Cal)"),
        ("stacked_wf_only_cal", "Stacked WF Only\n(Cal)"),
        ("stacked_multimodal_plus_depth_cal", "Stacked MM+Depth\n(Cal)"),
    ]
    fig, axes = plt.subplots(1, len(keys), figsize=(20, 4.3), dpi=150, sharey=True)
    for ax, (k, title) in zip(axes, keys):
        res = ccg_exp[k]
        p_val = res.get("fisher_p_one_sided")
        or_val = res.get("odds_ratio")
        p_str = f"{p_val:.2e}" if p_val is not None else "n/a"
        or_str = f"{or_val:.2f}" if or_val is not None else "n/a"
        counts = res.get("ccg_counts_by_predicted_class", {})
        rows = []
        for cls in CLASSES:
            d = counts.get(cls, {})
            ne = int(d.get("EXC_CCG", 0))
            ni = int(d.get("INH_CCG", 0))
            tot = max(ne + ni, 1)
            rows.append({"class": f"{cls}\n(n={ne+ni})", "EXC_CCG": ne / tot, "INH_CCG": ni / tot})
        df_p = pd.DataFrame(rows).set_index("class")
        df_p.plot(kind="bar", stacked=True, ax=ax, color={"EXC_CCG": "#377eb8", "INH_CCG": "#e41a1c"}, rot=0)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(f"{title}\nOR={or_str}, p={p_str}", fontsize=9)
        ax.legend(loc="upper right", fontsize=7.5)
    axes[0].set_ylabel("Fraction of CCG-verified units")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_step23_laminar(
    df_allen: pd.DataFrame,
    df_ibl: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3), dpi=150, sharex=True, sharey=True)
    palette = {"EXC": "#377eb8", "PV": "#e41a1c", "SST": "#4daf4a", "VIP": "#984ea3"}
    panels = [
        (axes[0], "Allen Ground Truth", df_allen, "ground_truth_label"),
        (axes[1], "IBL WT (NEMO WF-Only Raw)", df_ibl, "pred_nemo_wf_only_raw"),
        (axes[2], "IBL WT (NEMO MM+Depth Cal)", df_ibl, "pred_nemo_multimodal_plus_depth_cal"),
        (axes[3], "IBL WT (Stacked MM+Depth Cal)", df_ibl, "pred_stacked_multimodal_plus_depth_cal"),
    ]
    for ax, title, df_sub, col in panels:
        for cls in CLASSES:
            vals = df_sub.loc[df_sub[col] == cls, "normalized_cortical_depth"].dropna()
            if len(vals) >= 4:
                sns.kdeplot(vals, ax=ax, label=f"{cls} (n={len(vals)})", color=palette[cls], linewidth=2.0, clip=(0.0, 1.0))
            elif len(vals) > 0:
                ax.scatter(vals, np.zeros(len(vals)) + 0.15, color=palette[cls], label=f"{cls} (n={len(vals)})", zorder=5)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("CCF-Anchored Cortical Depth (0=Pia, 1=WM)")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Density")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_step2_3_validation(cfg: dict[str, Any], artifacts: dict[str, Any]) -> Path:
    """Evaluate all Step 2.3 models on IBL WT44 visual benchmark and check Go/No-Go gate."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    ckpt_dir = Path(cfg["paths"]["nemo_ckpt_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    df_ibl_all = pd.read_parquet(derived_dir / cfg["paths"]["ibl_features_file"])
    assert_wt_only_dataframe(df_ibl_all, context="run_step2_3_validation/ibl_wt44")
    df_ibl = df_ibl_all[df_ibl_all["wf_is_positive_spike"] == 0.0].copy().reset_index(drop=True)

    df_ibl_emb, _, _ = _attach_embeddings_to_df(
        df_ibl, artifacts["meta"], artifacts["embs"], df_ibl["unit_id"], use_vb_active_acg=False
    )

    models = artifacts["models"]
    pred_cols_raw: dict[str, str] = {}
    pred_cols_cal: dict[str, str] = {}

    for name, res in models.items():
        p_raw = res["final_model"].predict_proba(df_ibl_emb)
        offs = np.asarray(res["final_offsets"], dtype=np.float64)
        p_cal = apply_logit_offsets(p_raw, offs)

        c_raw = f"pred_{name}_raw"
        c_cal = f"pred_{name}_cal"
        df_ibl_emb[c_raw] = [CLASSES[i] for i in np.argmax(p_raw, axis=1)]
        df_ibl_emb[c_cal] = [CLASSES[i] for i in np.argmax(p_cal, axis=1)]
        df_ibl_emb[f"entropy_{name}_raw"] = normalized_entropy(p_raw)
        for ci, cls in enumerate(CLASSES):
            df_ibl_emb[f"prob_{name}_cal_{cls}"] = p_cal[:, ci]
        pred_cols_raw[name] = c_raw
        pred_cols_cal[name] = c_cal

    df_ibl_emb.to_parquet(derived_dir / "ibl_wt44_step2_3_predictions.parquet", index=False)

    df_strict = df_ibl_emb[df_ibl_emb["ibl_qc_tier"] == "strict_lbl1"].copy()
    ccg_all_col = "ccg_label_all_single" if "ccg_label_all_single" in df_ibl_emb.columns else "ccg_label"

    def _eval_subset(df_sub: pd.DataFrame, ccg_col: str) -> dict[str, Any]:
        props, ccg = {}, {}
        for name in models:
            for mode, col in [("raw", pred_cols_raw[name]), ("cal", pred_cols_cal[name])]:
                k = f"{name}_{mode}"
                props[k] = df_sub[col].value_counts(normalize=True).to_dict()
                ccg[k] = _ccg_enrichment_check(df_sub, col, ccg_col=ccg_col)

        agreements = {
            "nemo_wf_vs_mm_nodepth_raw": float(
                np.mean(df_sub["pred_nemo_wf_only_raw"] == df_sub["pred_nemo_multimodal_no_depth_raw"])
            ),
            "nemo_wf_vs_mm_nodepth_cal": float(
                np.mean(df_sub["pred_nemo_wf_only_cal"] == df_sub["pred_nemo_multimodal_no_depth_cal"])
            ),
            "nemo_wf_vs_mm_depth_cal": float(
                np.mean(df_sub["pred_nemo_wf_only_cal"] == df_sub["pred_nemo_multimodal_plus_depth_cal"])
            ),
            "stacked_wf_vs_mm_nodepth_raw": float(
                np.mean(df_sub["pred_stacked_wf_only_raw"] == df_sub["pred_stacked_multimodal_no_depth_raw"])
            ),
            "stacked_wf_vs_mm_depth_raw": float(
                np.mean(df_sub["pred_stacked_wf_only_raw"] == df_sub["pred_stacked_multimodal_plus_depth_raw"])
            ),
            "stacked_wf_vs_mm_depth_cal": float(
                np.mean(df_sub["pred_stacked_wf_only_cal"] == df_sub["pred_stacked_multimodal_plus_depth_cal"])
            ),
        }
        return {"n_units": int(len(df_sub)), "proportions": props, "agreements": agreements, "ccg_validation": ccg}

    strict_res = _eval_subset(df_strict, "ccg_label")
    exp_res = _eval_subset(df_ibl_emb, ccg_all_col)

    # Plots
    hist_summary = json.loads((ckpt_dir / "nemo_pretrain_history.json").read_text(encoding="utf-8"))
    _plot_pretraining_curves(hist_summary, reports_dir / "nemo_pretraining_curves.png")
    _plot_embedding_alignment(artifacts["meta"], artifacts["embs"], reports_dir / "embedding_alignment.png")
    _plot_step23_confusions(models, reports_dir / "confusion_matrices.png")
    _plot_step23_ccg(exp_res["ccg_validation"], reports_dir / "ibl_ccg_validation.png")
    _plot_step23_laminar(artifacts["df_labeled_emb"], df_ibl_emb, reports_dir / "laminar_profiles.png")

    # Go / No-Go Gate Evaluation
    gate = cfg["model"]["go_nogo"]
    best_lomo_candidates = ["nemo_multimodal_plus_depth", "stacked_multimodal_plus_depth", "stacked_multimodal_act_plus_depth"]
    best_pv_f1 = max(models[m]["calibrated"]["pv_vs_exc_f1"] for m in best_lomo_candidates)
    best_pv_auc = max(models[m]["calibrated"]["roc_auc"]["PV"] or 0.0 for m in best_lomo_candidates)
    best_sst_f1 = max(models[m]["calibrated"]["classification_report"]["SST"]["f1-score"] for m in best_lomo_candidates)
    best_sst_pr = max(models[m]["calibrated"]["pr_auc"]["SST"] or 0.0 for m in best_lomo_candidates)
    best_vip_auc = max(models[m]["calibrated"]["roc_auc"]["VIP"] or 0.0 for m in best_lomo_candidates)
    best_vip_f1 = max(models[m]["calibrated"]["classification_report"]["VIP"]["f1-score"] for m in best_lomo_candidates)

    wf_cand_keys = ["nemo_wf_only_raw", "nemo_wf_only_cal", "stacked_wf_only_raw", "stacked_wf_only_cal"]
    mm_cand_keys = [
        "nemo_multimodal_no_depth_raw",
        "nemo_multimodal_no_depth_cal",
        "nemo_multimodal_plus_depth_cal",
        "stacked_multimodal_no_depth_raw",
        "stacked_multimodal_plus_depth_raw",
        "stacked_multimodal_plus_depth_cal",
    ]
    best_wf_ibl = max(
        ((k, exp_res["ccg_validation"][k]) for k in wf_cand_keys),
        key=lambda kv: kv[1].get("odds_ratio") or 0.0,
    )
    best_mm_ibl = max(
        ((k, exp_res["ccg_validation"][k]) for k in mm_cand_keys),
        key=lambda kv: kv[1].get("odds_ratio") or 0.0,
    )
    best_agree = max(exp_res["agreements"].values())

    go_nogo = {
        "best_pv_vs_exc_f1": best_pv_f1,
        "pv_vs_exc_passed": bool(best_pv_f1 >= float(gate["min_pv_vs_exc_f1"])),
        "best_pv_roc_auc": best_pv_auc,
        "pv_roc_passed": bool(best_pv_auc >= float(gate["min_pv_roc_auc"])),
        "best_sst_f1": best_sst_f1,
        "sst_f1_passed": bool(best_sst_f1 >= float(gate["target_sst_f1"])),
        "best_sst_pr_auc": best_sst_pr,
        "sst_pr_passed": bool(best_sst_pr >= float(gate["target_sst_pr_auc"])),
        "best_vip_roc_auc": best_vip_auc,
        "vip_roc_passed": bool(best_vip_auc >= float(gate["target_vip_roc_auc"])),
        "best_vip_f1": best_vip_f1,
        "vip_f1_passed": bool(best_vip_f1 >= float(gate["target_vip_f1"])),
        "best_ibl_wf_model": best_wf_ibl[0],
        "best_ibl_wf_or": best_wf_ibl[1].get("odds_ratio"),
        "best_ibl_wf_p": best_wf_ibl[1].get("fisher_p_one_sided"),
        "ibl_wf_passed": bool(
            (best_wf_ibl[1].get("odds_ratio") or 0.0) >= float(gate["min_ibl_wf_or"])
            and (best_wf_ibl[1].get("fisher_p_one_sided") or 1.0) <= float(gate["max_ibl_wf_p"])
        ),
        "best_ibl_mm_model": best_mm_ibl[0],
        "best_ibl_mm_or": best_mm_ibl[1].get("odds_ratio"),
        "best_ibl_mm_p": best_mm_ibl[1].get("fisher_p_one_sided"),
        "ibl_mm_passed": bool(
            (best_mm_ibl[1].get("odds_ratio") or 0.0) >= float(gate["min_ibl_mm_or"])
            and (best_mm_ibl[1].get("fisher_p_one_sided") or 1.0) <= float(gate["max_ibl_mm_p"])
        ),
        "best_wf_mm_agreement": best_agree,
        "agreement_passed": bool(best_agree >= float(gate["min_wf_mm_agreement"])),
    }

    serialized_models = {}
    for name, res in models.items():
        serialized_models[name] = {
            "raw": res["raw"],
            "calibrated": res["calibrated"],
            "mean_fold_offsets": res["mean_fold_offsets"],
            "final_offsets": res["final_offsets"],
        }

    metrics = {
        "pretraining_summary": {k: v for k, v in hist_summary.items() if k != "history"},
        "allen_lomo_cv": serialized_models,
        "ibl_wt_validation": {
            "strict_lbl1": strict_res,
            "strict_plus_rp_amp35": exp_res,
        },
        "go_nogo": go_nogo,
    }
    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved Step 2.3 metrics & plots -> {reports_dir}")
    print("Go/No-Go summary:", json.dumps(go_nogo, indent=2))
    return metrics_path
