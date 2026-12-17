"""Stage 2.4a: Blinded IBL WT frontal cortex validation gate (no-depth models, WT-only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from asd_celltype.features.depth import strip_layer_suffix
from asd_celltype.features.nemo_tensors import assert_wt_only_dataframe
from asd_celltype.models.baseline_lgbm import (
    CLASSES,
    CLASS_TO_IDX,
    NO_DEPTH_MULTIMODAL_FEATURES,
    WAVEFORM_ONLY_FEATURES,
)
from asd_celltype.models.nemo_heads import (
    NEMOEmbeddingHead,
    StackedNEMOEnsemble,
    _attach_embeddings_to_df,
    _inner_oof_offsets,
    apply_logit_offsets,
    build_allen_unit_keys,
)
from asd_celltype.validation.cross_lab import _ccg_enrichment_check

PREFRONTAL_MOS_PREFIXES = ("ACA", "PL", "ILA", "MOs", "ORB", "FRP")


def classify_frontal_subregion(acronym: str) -> str:
    """Bucket frontal acronyms into MOs, ACA, MOp, or Prefrontal_PL_ILA_ORB_FRP."""
    base = strip_layer_suffix(str(acronym))
    if base.startswith("MOs"):
        return "MOs"
    if base.startswith("ACA"):
        return "ACA"
    if base.startswith("MOp"):
        return "MOp"
    if base.startswith(("PL", "ILA", "ORB", "FRP")):
        return "PL_ILA_ORB_FRP"
    return "Other"


def is_prefrontal_mos_acronym(acronym: str) -> bool:
    """True for Noel et al. frontal/prefrontal targets excluding primary motor MOp."""
    base = strip_layer_suffix(str(acronym))
    return any(base.startswith(p) for p in PREFRONTAL_MOS_PREFIXES)


def _fit_and_predict_variant(
    lab_pas: pd.DataFrame,
    df_ibl_wt86: pd.DataFrame,
    meta: pd.DataFrame,
    embs: dict[str, np.ndarray],
    cfg_model: dict[str, Any],
    prefix_tag: str,
) -> pd.DataFrame:
    """Fit final 51-mouse Allen no-depth models on given embeddings & predict WT86 cortex."""
    lab_emb, wf_cols, acg_cols = _attach_embeddings_to_df(
        lab_pas, meta, embs, build_allen_unit_keys(lab_pas), use_vb_active_acg=False
    )
    ibl_emb, _, _ = _attach_embeddings_to_df(
        df_ibl_wt86, meta, embs, df_ibl_wt86["unit_id"], use_vb_active_acg=False
    )

    y = lab_emb["ground_truth_label"].map(CLASS_TO_IDX).to_numpy(dtype=int)
    groups = lab_emb["mouse_group_id"].to_numpy()

    alpha = float(cfg_model.get("class_weight_alpha", 0.5))
    tau = float(cfg_model.get("logit_adjust_tau", 0.5))
    seed = int(cfg_model.get("random_state", 42))
    drop_set = set(cfg_model.get("drop_features", ["cv_isi"]))
    tab_nodepth = [f for f in NO_DEPTH_MULTIMODAL_FEATURES if f not in drop_set]
    tab_wf = list(WAVEFORM_ONLY_FEATURES)

    specs: list[tuple[str, Any]] = [
        (
            "stacked_multimodal_no_depth",
            lambda nc, fi: StackedNEMOEnsemble(
                wf_cols, acg_cols, tab_nodepth + ["wf_log_amp_z"], cfg_model, n_classes=nc, fast_inner=fi
            ),
        ),
        (
            "stacked_wf_only",
            lambda nc, fi: StackedNEMOEnsemble(
                wf_cols, [], tab_wf + ["wf_log_amp_z"], cfg_model, n_classes=nc, fast_inner=fi
            ),
        ),
        (
            "nemo_multimodal_no_depth",
            lambda nc, fi: NEMOEmbeddingHead(
                wf_cols + acg_cols + ["wf_log_amp_z"],
                n_classes=nc,
                alpha=alpha,
                tau=tau,
                epochs=40 if fi else 60,
                seed=seed,
            ),
        ),
        (
            "nemo_wf_only",
            lambda nc, fi: NEMOEmbeddingHead(
                wf_cols + ["wf_log_amp_z"],
                n_classes=nc,
                alpha=alpha,
                tau=tau,
                epochs=40 if fi else 60,
                seed=seed,
            ),
        ),
    ]

    pred_df = pd.DataFrame(index=ibl_emb.index)
    for name, fn in specs:
        m = fn(len(CLASSES), False)
        m.fit(lab_emb, y)
        p_raw = m.predict_proba(ibl_emb)
        offs = _inner_oof_offsets(fn, lab_emb, y, groups, n_splits=5)
        p_cal = apply_logit_offsets(p_raw, offs)

        pred_df[f"{prefix_tag}_{name}_raw"] = [CLASSES[i] for i in np.argmax(p_raw, axis=1)]
        pred_df[f"{prefix_tag}_{name}_cal"] = [CLASSES[i] for i in np.argmax(p_cal, axis=1)]
        pred_df[f"{prefix_tag}_{name}_maxprob_raw"] = np.max(p_raw, axis=1)
        for ci, cls in enumerate(CLASSES):
            pred_df[f"{prefix_tag}_{name}_prob_raw_{cls}"] = p_raw[:, ci]
    return pred_df


def _eval_cohort_metrics(df_sub: pd.DataFrame, prefix: str, ccg_col: str) -> dict[str, Any]:
    """Compute proportions, agreements, CCG validation, and layer/subregion breakdowns."""
    if df_sub.empty:
        return {"n_units": 0}
    models_modes = [
        ("stacked_mm_raw", f"{prefix}_stacked_multimodal_no_depth_raw"),
        ("stacked_mm_cal", f"{prefix}_stacked_multimodal_no_depth_cal"),
        ("stacked_wf_raw", f"{prefix}_stacked_wf_only_raw"),
        ("stacked_wf_cal", f"{prefix}_stacked_wf_only_cal"),
        ("nemo_mm_raw", f"{prefix}_nemo_multimodal_no_depth_raw"),
        ("nemo_wf_raw", f"{prefix}_nemo_wf_only_raw"),
    ]
    props = {}
    ccg = {}
    for k, col in models_modes:
        props[k] = df_sub[col].value_counts(normalize=True).to_dict()
        ccg[k] = _ccg_enrichment_check(df_sub, col, ccg_col=ccg_col)

    mm_raw_col = f"{prefix}_stacked_multimodal_no_depth_raw"
    wf_raw_col = f"{prefix}_stacked_wf_only_raw"
    wf_cal_col = f"{prefix}_stacked_wf_only_cal"
    agreements = {
        "stacked_wf_raw_vs_mm_raw": float(np.mean(df_sub[wf_raw_col] == df_sub[mm_raw_col])),
        "stacked_wf_cal_vs_mm_raw": float(np.mean(df_sub[wf_cal_col] == df_sub[mm_raw_col])),
        "broad_inh_wf_cal_vs_mm_raw": float(
            np.mean((df_sub[wf_cal_col] == "EXC") == (df_sub[mm_raw_col] == "EXC"))
        ),
    }

    subregion_ccg = {}
    for subreg, grp in df_sub.groupby("frontal_subregion"):
        if len(grp) >= 10:
            subregion_ccg[str(subreg)] = {
                "n_units": int(len(grp)),
                "mm_raw_props": grp[mm_raw_col].value_counts(normalize=True).to_dict(),
                "mm_raw_ccg": _ccg_enrichment_check(grp, mm_raw_col, ccg_col=ccg_col),
                "wf_cal_ccg": _ccg_enrichment_check(grp, wf_cal_col, ccg_col=ccg_col),
            }

    return {
        "n_units": int(len(df_sub)),
        "n_probes": int(df_sub[["eid", "probe_prefix"]].drop_duplicates().shape[0]),
        "n_mice": int(df_sub["subject"].nunique()),
        "layer_counts": df_sub["layer"].value_counts().to_dict(),
        "l23_fraction": float(np.mean(df_sub["layer"] == "L2/3")),
        "proportions": props,
        "agreements": agreements,
        "ccg_validation": ccg,
        "subregion_breakdown": subregion_ccg,
    }


def _plot_inlp_ablation(inlp_sweep: dict[int, dict[str, Any]], out_path: Path) -> None:
    ks = sorted(inlp_sweep.keys())
    auc_allen_ibl = [inlp_sweep[k]["domain_diagnostics"]["auc_allen_vs_ibl_mm"] for k in ks]
    auc_vc_vb = [inlp_sweep[k]["domain_diagnostics"]["auc_vc_vs_vb_mm"] for k in ks]
    fp_vc = [inlp_sweep[k]["eval"]["models"]["stacked_multimodal_no_depth"]["allen_raw"]["exc_to_pv_fp_vc"] * 100.0 for k in ks]
    fp_vb = [inlp_sweep[k]["eval"]["models"]["stacked_multimodal_no_depth"]["allen_raw"]["exc_to_pv_fp_vb"] * 100.0 for k in ks]
    pv_f1 = [inlp_sweep[k]["eval"]["models"]["stacked_multimodal_no_depth"]["allen_raw"]["pv_vs_exc_f1"] for k in ks]
    ibl_or = [inlp_sweep[k]["eval"]["models"]["stacked_multimodal_no_depth"]["ibl_exp_raw"]["ccg"].get("odds_ratio") or 0.0 for k in ks]
    ibl_pv = [(inlp_sweep[k]["eval"]["models"]["stacked_multimodal_no_depth"]["ibl_exp_raw"]["proportions"].get("PV", 0.0)) * 100.0 for k in ks]
    nemo_pv = [(inlp_sweep[k]["eval"]["models"]["nemo_multimodal_no_depth"]["ibl_exp_raw"]["proportions"].get("PV", 0.0)) * 100.0 for k in ks]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=150)
    axes[0].plot(ks, auc_allen_ibl, "o-", label="Allen vs IBL WT", linewidth=2)
    axes[0].plot(ks, auc_vc_vb, "s-", label="Allen VC vs VB", linewidth=2)
    axes[0].axhline(0.5, color="black", linestyle=":")
    axes[0].set_ylim(0.45, 1.05)
    axes[0].set_xticks(ks)
    axes[0].set_xlabel("INLP Iterations")
    axes[0].set_ylabel("Linear Domain Probe AUC")
    axes[0].set_title("Domain Subspace Removal")
    axes[0].legend()

    axes[1].plot(ks, fp_vc, "o-", label="Allen VC EXC->PV FP (%)", linewidth=2)
    axes[1].plot(ks, fp_vb, "s-", label="Allen VB EXC->PV FP (%)", linewidth=2)
    axes[1].set_xticks(ks)
    axes[1].set_xlabel("INLP Iterations")
    axes[1].set_ylabel("False-Positive Rate (%)")
    axes[1].set_title("VC vs VB Domain Shortcut Check")
    axes[1].legend()

    ax2_r = axes[2].twinx()
    l1 = axes[2].plot(ks, ibl_or, "o-", color="#377eb8", label="IBL WT Vis CCG OR (MM)", linewidth=2)
    l2 = ax2_r.plot(ks, ibl_pv, "s--", color="#e41a1c", label="Stacked MM PV% (IBL)", linewidth=1.8)
    l3 = ax2_r.plot(ks, nemo_pv, "^--", color="#984ea3", label="NEMO MM PV% (IBL)", linewidth=1.8)
    l4 = ax2_r.plot(ks, [v * 10.0 for v in pv_f1], "d:", color="#4daf4a", label="Allen PV_EXC F1 x10", linewidth=1.5)
    axes[2].set_xticks(ks)
    axes[2].set_xlabel("INLP Iterations")
    axes[2].set_ylabel("IBL CCG Odds Ratio")
    ax2_r.set_ylabel("Predicted PV% / F1x10")
    axes[2].set_title("IBL WT Visual Transfer vs INLP")
    lines = l1 + l2 + l3 + l4
    axes[2].legend(lines, [l.get_label() for l in lines], fontsize=7.5, loc="best")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_frontal_ccg_comparison(
    vis_res: dict[str, Any],
    fro_res: dict[str, Any],
    pre_res: dict[str, Any],
    out_path: Path,
) -> None:
    panels = [
        ("WT Visual (MM NoDepth Raw)", vis_res["ccg_validation"]["stacked_mm_raw"]),
        ("WT Frontal All (MM NoDepth Raw)", fro_res["ccg_validation"]["stacked_mm_raw"]),
        ("WT Prefrontal+MOs (MM NoDepth Raw)", pre_res["ccg_validation"]["stacked_mm_raw"]),
        ("WT Frontal All (WF Only Cal)", fro_res["ccg_validation"]["stacked_wf_cal"]),
        ("WT Prefrontal+MOs (WF Only Cal)", pre_res["ccg_validation"]["stacked_wf_cal"]),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(21, 4.3), dpi=150, sharey=True)
    for ax, (title, res) in zip(axes, panels):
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
        pd.DataFrame(rows).set_index("class").plot(
            kind="bar", stacked=True, ax=ax, color={"EXC_CCG": "#377eb8", "INH_CCG": "#e41a1c"}, rot=0
        )
        ax.set_ylim(0.0, 1.05)
        ax.set_title(f"{title}\nOR={or_str}, p={p_str}", fontsize=8.5)
        ax.legend(loc="upper right", fontsize=7.5)
    axes[0].set_ylabel("Fraction of CCG-verified units")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_frontal_vs_visual_proportions(
    vis_res: dict[str, Any],
    fro_res: dict[str, Any],
    pre_res: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=150)

    cohorts = [("Visual Ref", vis_res), ("Frontal All", fro_res), ("Prefrontal+MOs", pre_res)]
    prop_rows = []
    for cname, res in cohorts:
        p = res["proportions"]["stacked_mm_raw"]
        prop_rows.append({"Cohort": f"{cname}\n(n={res['n_units']})", **{c: p.get(c, 0.0) * 100.0 for c in CLASSES}})
    pd.DataFrame(prop_rows).set_index("Cohort").plot(
        kind="bar",
        stacked=True,
        ax=axes[0],
        color={"EXC": "#377eb8", "PV": "#e41a1c", "SST": "#4daf4a", "VIP": "#984ea3"},
        rot=0,
    )
    axes[0].set_ylabel("Predicted Percentage (%)")
    axes[0].set_title("Cell-Type Proportions (stacked_multimodal_no_depth_raw)")
    axes[0].set_ylim(0, 105)

    layers = ["L1", "L2/3", "L4", "L5", "L6"]
    lyr_rows = []
    for cname, res in cohorts:
        lc = res["layer_counts"]
        tot = max(res["n_units"], 1)
        lyr_rows.append({"Cohort": f"{cname}\n(L2/3={res['l23_fraction']*100:.1f}%)", **{l: lc.get(l, 0) / tot * 100.0 for l in layers}})
    pd.DataFrame(lyr_rows).set_index("Cohort").plot(kind="bar", stacked=True, ax=axes[1], rot=0, colormap="viridis")
    axes[1].set_ylabel("Layer Percentage (%)")
    axes[1].set_title("Cortical Layer Coverage (Expanded QC)")
    axes[1].set_ylim(0, 105)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_wt_frontal_gate(cfg: dict[str, Any], inlp_res: dict[str, Any]) -> Path:
    """Run Stage 2.4a blinded WT frontal cortex validation under baseline and INLP embeddings."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    ibl_fname = cfg["paths"].get("ibl_wt_all_ctx_features_file", "ibl_wt86_ctx_features.parquet")
    df_wt86_raw = pd.read_parquet(derived_dir / ibl_fname)
    assert_wt_only_dataframe(df_wt86_raw, context="run_wt_frontal_gate/ibl_wt86")
    df_wt86 = df_wt86_raw[df_wt86_raw["wf_is_positive_spike"] == 0.0].copy().reset_index(drop=True)
    df_wt86["is_prefrontal_mos"] = df_wt86["structure_acronym"].map(is_prefrontal_mos_acronym)
    df_wt86["frontal_subregion"] = df_wt86["structure_acronym"].map(classify_frontal_subregion)

    lab_pas = inlp_res["lab_pas"]
    meta = inlp_res["meta"]
    cfg_model = cfg["model"]

    pred_base = _fit_and_predict_variant(
        lab_pas, df_wt86, meta, inlp_res["base_embs"], cfg_model, prefix_tag="base"
    )
    pred_inlp = _fit_and_predict_variant(
        lab_pas, df_wt86, meta, inlp_res["inlp_embs"], cfg_model, prefix_tag="inlp"
    )
    df_all = pd.concat([df_wt86, pred_base, pred_inlp], axis=1)
    df_all.to_parquet(derived_dir / "ibl_wt86_stage2_4a_predictions.parquet", index=False)

    promoted_k = inlp_res["promoted_k"]
    primary_prefix = "inlp" if promoted_k is not None else "base"
    ccg_all_col = "ccg_label_all_single" if "ccg_label_all_single" in df_all.columns else "ccg_label"

    cohorts: dict[str, pd.DataFrame] = {
        "wt_visual_ref": df_all[df_all["is_visual_cortex"] == True],
        "wt_frontal_all": df_all[df_all["is_frontal_cortex"] == True],
        "wt_prefrontal_mos": df_all[df_all["is_prefrontal_mos"] == True],
    }

    eval_out: dict[str, Any] = {}
    for pfx in ("base", "inlp"):
        eval_out[pfx] = {"strict_lbl1": {}, "strict_plus_rp_amp35": {}}
        for cname, df_c in cohorts.items():
            eval_out[pfx]["strict_plus_rp_amp35"][cname] = _eval_cohort_metrics(df_c, pfx, ccg_all_col)
            eval_out[pfx]["strict_lbl1"][cname] = _eval_cohort_metrics(
                df_c[df_c["ibl_qc_tier"] == "strict_lbl1"], pfx, "ccg_label"
            )

    # Plots using promoted variant (or baseline Step 2.3 if INLP did not clear promotion bar)
    _plot_inlp_ablation(inlp_res["sweep"], reports_dir / "inlp_ablation.png")
    prim_exp = eval_out[primary_prefix]["strict_plus_rp_amp35"]
    _plot_frontal_ccg_comparison(
        prim_exp["wt_visual_ref"],
        prim_exp["wt_frontal_all"],
        prim_exp["wt_prefrontal_mos"],
        reports_dir / "frontal_wt_ccg_validation.png",
    )
    _plot_frontal_vs_visual_proportions(
        prim_exp["wt_visual_ref"],
        prim_exp["wt_frontal_all"],
        prim_exp["wt_prefrontal_mos"],
        reports_dir / "frontal_vs_visual_proportions.png",
    )

    # Stage 2.4a Go/No-Go Gate Check
    fg = cfg["frontal_gate"]
    fro_exp = prim_exp["wt_frontal_all"]
    pre_exp = prim_exp["wt_prefrontal_mos"]
    fro_str = eval_out[primary_prefix]["strict_lbl1"]["wt_frontal_all"]

    mm_fro_or = fro_exp["ccg_validation"]["stacked_mm_raw"].get("odds_ratio") or 0.0
    mm_fro_p = fro_exp["ccg_validation"]["stacked_mm_raw"].get("fisher_p_one_sided")
    wf_fro_or = max(
        fro_exp["ccg_validation"]["stacked_wf_raw"].get("odds_ratio") or 0.0,
        fro_exp["ccg_validation"]["stacked_wf_cal"].get("odds_ratio") or 0.0,
    )
    wf_fro_p = min(
        fro_exp["ccg_validation"]["stacked_wf_raw"].get("fisher_p_one_sided") or 1.0,
        fro_exp["ccg_validation"]["stacked_wf_cal"].get("fisher_p_one_sided") or 1.0,
    )
    mm_pre_or = pre_exp["ccg_validation"]["stacked_mm_raw"].get("odds_ratio") or 0.0
    mm_pre_p = pre_exp["ccg_validation"]["stacked_mm_raw"].get("fisher_p_one_sided")
    agree_fro = fro_exp["agreements"]["stacked_wf_cal_vs_mm_raw"]
    exc_frac_fro = float(fro_exp["proportions"]["stacked_mm_raw"].get("EXC", 0.0))

    gate_summary = {
        "primary_variant": primary_prefix,
        "inlp_promoted_k": promoted_k,
        "inlp_best_k_tested": inlp_res["best_inlp_k"],
        "frontal_all_mm_raw_or": mm_fro_or,
        "frontal_all_mm_raw_p": mm_fro_p,
        "frontal_all_wf_best_or": wf_fro_or,
        "frontal_all_wf_best_p": wf_fro_p,
        "frontal_all_strict_mm_raw_or": fro_str["ccg_validation"]["stacked_mm_raw"].get("odds_ratio"),
        "frontal_all_strict_mm_raw_p": fro_str["ccg_validation"]["stacked_mm_raw"].get("fisher_p_one_sided"),
        "prefrontal_mos_mm_raw_or": mm_pre_or,
        "prefrontal_mos_mm_raw_p": mm_pre_p,
        "frontal_ccg_passed": bool(
            mm_fro_or >= float(fg["min_ccg_or"])
            and (mm_fro_p is not None and mm_fro_p < float(fg["max_ccg_p"]))
            and mm_pre_or >= float(fg["min_ccg_or"])
            and (mm_pre_p is not None and mm_pre_p < float(fg["max_ccg_p"]))
        ),
        "frontal_wf_vs_mm_agreement": agree_fro,
        "agreement_passed": bool(agree_fro >= float(fg["min_agreement"])),
        "frontal_exc_fraction": exc_frac_fro,
        "proportions_passed": bool(
            float(fg["exc_frac_range"][0]) <= exc_frac_fro <= float(fg["exc_frac_range"][1])
        ),
    }

    metrics = {
        "inlp_ablation": inlp_res["sweep"],
        "frontal_wt_validation": eval_out,
        "stage2_4a_gate": gate_summary,
    }
    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved Stage 2.4a metrics & plots -> {reports_dir}")
    print("Stage 2.4a Gate:", json.dumps(gate_summary, indent=2))
    return metrics_path
