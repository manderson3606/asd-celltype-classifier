"""Mouse-grouped LOMO ensemble classifiers (LGBM + ExtraTrees), VC+VB merge & drift audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ["EXC", "PV", "SST", "VIP"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

WAVEFORM_ONLY_FEATURES = [
    "wf_duration_ms",
    "wf_halfwidth_ms",
    "wf_pt_ratio",
    "wf_pre_peak_ratio",
    "wf_asymmetry",
    "wf_repolarization_slope",
    "wf_recovery_slope",
    "wf_trough_2nd_deriv",
    "spatial_spread_um",
]

MORPH_DEPTH_FEATURES = WAVEFORM_ONLY_FEATURES + ["normalized_cortical_depth"]

TEMPORAL_SUMMARY_FEATURES = [
    "log10_firing_rate",
    "isi_median_ms",
    "isi_iqr_ms",
    "cv_isi",
    "lvr",
    "burst_index_6ms",
    "burst_index_10ms",
    "refractory_period_ms",
    "acg_burst_ratio",
    "acg_rebound_ms",
]

ACG1D_SUBSAMPLE_FEATURES = [f"acg1d_{k:02d}" for k in range(0, 40, 2)]

TEMPORAL_FEATURES = TEMPORAL_SUMMARY_FEATURES + ACG1D_SUBSAMPLE_FEATURES

FULL_MULTIMODAL_FEATURES = MORPH_DEPTH_FEATURES + TEMPORAL_FEATURES
NO_DEPTH_MULTIMODAL_FEATURES = WAVEFORM_ONLY_FEATURES + TEMPORAL_FEATURES

UNFILTERED_MULTIMODAL_FEATURES = [
    "wf_raw_duration_ms",
    "wf_raw_halfwidth_ms",
    "wf_raw_pt_ratio",
    "wf_raw_pre_peak_ratio",
    "wf_raw_asymmetry",
    "wf_raw_repolarization_slope",
    "wf_raw_recovery_slope",
    "wf_raw_trough_2nd_deriv",
    "spatial_spread_um",
    "normalized_cortical_depth",
] + TEMPORAL_FEATURES


class EnsembleClassifier:
    """Balanced 50/50 ensemble of LightGBM and ExtraTrees with optional in-fold ACG PCA."""

    def __init__(
        self,
        cfg_model: dict[str, Any],
        feature_cols: list[str],
        n_classes: int = len(CLASSES),
        acg_pca_components: int = 6,
    ) -> None:
        self.cfg_model = cfg_model
        self.feature_cols = list(feature_cols)
        self.n_classes = n_classes
        self.acg_pca_components = acg_pca_components
        seed = int(cfg_model.get("random_state", 42))

        self.acg_cols = [c for c in self.feature_cols if c.startswith("acg1d_")]
        self.direct_cols = [c for c in self.feature_cols if not c.startswith("acg1d_")]

        if self.acg_cols and acg_pca_components > 0:
            n_comp = min(acg_pca_components, len(self.acg_cols))
            acg_pipe = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                    ("pca", PCA(n_components=n_comp, random_state=seed)),
                ]
            )
            self.preprocessor = ColumnTransformer(
                transformers=[
                    ("direct", SimpleImputer(strategy="median"), self.direct_cols),
                    ("acg_pca", acg_pipe, self.acg_cols),
                ],
                remainder="drop",
            )
            self.transformed_names = self.direct_cols + [f"acg_pc{i}" for i in range(n_comp)]
        else:
            self.preprocessor = ColumnTransformer(
                transformers=[
                    ("direct", SimpleImputer(strategy="median"), self.feature_cols),
                ],
                remainder="drop",
            )
            self.transformed_names = list(self.feature_cols)

        self.lgbm = lgb.LGBMClassifier(
            objective="multiclass" if n_classes > 2 else "binary",
            num_class=n_classes if n_classes > 2 else 1,
            class_weight="balanced",
            n_estimators=int(cfg_model.get("n_estimators", 200)),
            learning_rate=float(cfg_model.get("learning_rate", 0.04)),
            max_depth=int(cfg_model.get("max_depth", 3)),
            num_leaves=int(cfg_model.get("num_leaves", 8)),
            min_child_samples=int(cfg_model.get("min_child_samples", 5)),
            subsample=float(cfg_model.get("subsample", 0.8)),
            subsample_freq=1,
            colsample_bytree=float(cfg_model.get("colsample_bytree", 0.7)),
            reg_alpha=float(cfg_model.get("reg_alpha", 1.0)),
            reg_lambda=float(cfg_model.get("reg_lambda", 3.0)),
            random_state=seed,
            n_jobs=2,
            verbose=-1,
        )
        self.et = ExtraTreesClassifier(
            n_estimators=int(cfg_model.get("et_n_estimators", 300)),
            max_depth=int(cfg_model.get("et_max_depth", 8)),
            min_samples_leaf=int(cfg_model.get("et_min_samples_leaf", 3)),
            class_weight="balanced",
            random_state=seed,
            n_jobs=2,
        )
        self.class_weight_alpha = float(cfg_model.get("class_weight_alpha", 1.0))

    def _transform(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        arr = (
            self.preprocessor.fit_transform(X[self.feature_cols])
            if fit
            else self.preprocessor.transform(X[self.feature_cols])
        )
        return pd.DataFrame(arr, columns=self.transformed_names, index=X.index)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "EnsembleClassifier":
        if abs(self.class_weight_alpha - 1.0) > 1e-6:
            counts = np.bincount(y, minlength=self.n_classes).astype(np.float64)
            counts = np.maximum(counts, 1.0)
            cw = {
                i: float((counts.sum() / (self.n_classes * counts[i])) ** self.class_weight_alpha)
                for i in range(self.n_classes)
            }
            self.lgbm.set_params(class_weight=cw)
            self.et.set_params(class_weight=cw)
        Xt = self._transform(X, fit=True)
        self.lgbm.fit(Xt, y)
        self.et.fit(Xt, y)
        return self

    def predict_proba_components(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Xt = self._transform(X, fit=False)
        return self.lgbm.predict_proba(Xt), self.et.predict_proba(Xt)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p1, p2 = self.predict_proba_components(X)
        return 0.5 * p1 + 0.5 * p2


def apply_bayes_priors(probs_balanced: np.ndarray, weights: np.ndarray) -> np.ndarray:
    scaled = probs_balanced * weights[None, :]
    denom = np.sum(scaled, axis=1, keepdims=True)
    return np.where(denom > 1e-12, scaled / denom, 1.0 / probs_balanced.shape[1])


def fit_prior_calibration_weights(
    probs_unlabeled: np.ndarray,
    target_priors: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> np.ndarray:
    p = np.clip(np.asarray(probs_unlabeled, dtype=np.float64), 1e-9, 1.0)
    pi = np.asarray(target_priors, dtype=np.float64)
    pi = pi / np.sum(pi)
    w = pi.copy()
    for _ in range(max_iter):
        cal = apply_bayes_priors(p, w)
        mean_post = np.maximum(np.mean(cal, axis=0), 1e-12)
        ratio = pi / mean_post
        w_next = w * ratio
        w_next /= np.sum(w_next)
        if np.max(np.abs(w_next - w)) < tol:
            w = w_next
            break
        w = w_next
    return w


def normalized_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1) / np.log(probs.shape[1])


def _pv_vs_exc_f1(y: np.ndarray, probs: np.ndarray) -> float:
    mask = np.isin(y, [CLASS_TO_IDX["EXC"], CLASS_TO_IDX["PV"]])
    if np.sum(mask) == 0:
        return 0.0
    sub_y = (y[mask] == CLASS_TO_IDX["PV"]).astype(int)
    sub_p = (probs[mask, CLASS_TO_IDX["PV"]] >= probs[mask, CLASS_TO_IDX["EXC"]]).astype(int)
    return float(f1_score(sub_y, sub_p, zero_division=0))


def _evaluate_lomo(
    df_labeled: pd.DataFrame,
    feature_cols: list[str],
    cfg_model: dict[str, Any],
    group_col: str = "mouse_group_id",
) -> dict[str, Any]:
    """Run strict mouse-grouped Leave-One-Mouse-Out cross-validation."""
    X = df_labeled[feature_cols].copy()
    y = df_labeled["ground_truth_label"].map(CLASS_TO_IDX).to_numpy(dtype=int)
    groups = df_labeled[group_col].to_numpy()
    n_acg_pca = int(cfg_model.get("acg_pca_components", 6))

    logo = LeaveOneGroupOut()
    oof_probs = np.zeros((len(df_labeled), len(CLASSES)), dtype=np.float64)
    oof_lgbm = np.zeros((len(df_labeled), len(CLASSES)), dtype=np.float64)
    oof_et = np.zeros((len(df_labeled), len(CLASSES)), dtype=np.float64)

    for train_idx, test_idx in logo.split(X, y, groups):
        y_tr = y[train_idx]
        present = np.unique(y_tr)
        if len(present) == len(CLASSES):
            ens = EnsembleClassifier(
                cfg_model, feature_cols=feature_cols, n_classes=len(CLASSES), acg_pca_components=n_acg_pca
            )
            ens.fit(X.iloc[train_idx], y_tr)
            p1, p2 = ens.predict_proba_components(X.iloc[test_idx])
            oof_lgbm[test_idx] = p1
            oof_et[test_idx] = p2
            oof_probs[test_idx] = 0.5 * p1 + 0.5 * p2
        else:
            remap = {old: new for new, old in enumerate(present)}
            y_tr_mapped = np.array([remap[v] for v in y_tr], dtype=int)
            ens_sub = EnsembleClassifier(
                cfg_model, feature_cols=feature_cols, n_classes=len(present), acg_pca_components=n_acg_pca
            )
            ens_sub.fit(X.iloc[train_idx], y_tr_mapped)
            p1, p2 = ens_sub.predict_proba_components(X.iloc[test_idx])
            for new_i, old_i in enumerate(present):
                oof_lgbm[test_idx, old_i] = p1[:, new_i]
                oof_et[test_idx, old_i] = p2[:, new_i]
                oof_probs[test_idx, old_i] = 0.5 * p1[:, new_i] + 0.5 * p2[:, new_i]

    y_pred = np.argmax(oof_probs, axis=1)
    cm = confusion_matrix(y, y_pred, labels=list(range(len(CLASSES))))
    report = classification_report(
        y,
        y_pred,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )

    pr_auc: dict[str, float | None] = {}
    roc_auc: dict[str, float | None] = {}
    for i, c in enumerate(CLASSES):
        y_bin = (y == i).astype(int)
        if 0 < np.sum(y_bin) < len(y_bin):
            pr_auc[c] = float(average_precision_score(y_bin, oof_probs[:, i]))
            roc_auc[c] = float(roc_auc_score(y_bin, oof_probs[:, i]))
        else:
            pr_auc[c] = None
            roc_auc[c] = None

    in_mask = np.isin(y, [CLASS_TO_IDX["PV"], CLASS_TO_IDX["SST"], CLASS_TO_IDX["VIP"]])
    if np.sum(in_mask) > 0:
        y_in = y[in_mask] - 1
        yp_in = np.argmax(oof_probs[in_mask, 1:], axis=1)
        in_bal_acc = float(balanced_accuracy_score(y_in, yp_in))
        in_macro_f1 = float(f1_score(y_in, yp_in, average="macro", zero_division=0))
    else:
        in_bal_acc = 0.0
        in_macro_f1 = 0.0

    final_ens = EnsembleClassifier(
        cfg_model, feature_cols=feature_cols, n_classes=len(CLASSES), acg_pca_components=n_acg_pca
    )
    final_ens.fit(X, y)
    importances = dict(
        sorted(
            zip(final_ens.transformed_names, [float(v) for v in final_ens.lgbm.feature_importances_]),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )

    return {
        "feature_cols": feature_cols,
        "n_transformed_features": len(final_ens.transformed_names),
        "oof_probs": oof_probs,
        "oof_pred_idx": y_pred,
        "y_true_idx": y,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
        "pv_vs_exc_f1": _pv_vs_exc_f1(y, oof_probs),
        "pv_vs_exc_f1_lgbm": _pv_vs_exc_f1(y, oof_lgbm),
        "pv_vs_exc_f1_extratrees": _pv_vs_exc_f1(y, oof_et),
        "interneuron_3class_bal_acc": in_bal_acc,
        "interneuron_3class_macro_f1": in_macro_f1,
        "final_model": final_ens,
        "top_features": list(importances.items())[:15],
    }


def _curate_allen_labels(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Apply strict optotagging + QC curation and resolve EXC_CCG conflicts cleanly."""
    qc_cfg = cfg["allen_qc"]
    opto_cfg = cfg["optotagging"]
    out = df[
        (df["wf_is_positive_spike"] == 0.0)
        & (df["amplitude_cutoff"].fillna(0.0) <= float(qc_cfg["max_amplitude_cutoff"]))
    ].copy()

    per_class_rates = opto_cfg.get("min_evoked_rate_by_class", {})
    default_rate = float(opto_cfg.get("min_evoked_rate_hz", 20.0))
    req_rates = out["cre_driver"].map(lambda c: float(per_class_rates.get(str(c), default_rate)))

    rel_ok = True
    if "opto_reliability" in out.columns:
        rel_ok = out["opto_reliability"].fillna(0.0) >= float(opto_cfg.get("min_reliability", 0.15))
    lat_ok = True
    if "opto_first_spike_latency_ms" in out.columns:
        lat_ok = out["opto_first_spike_latency_ms"].fillna(999.0) <= float(
            opto_cfg.get("max_first_spike_latency_ms", 5.0)
        )

    clean_opto = (
        (out["is_optotagged"] == True)
        & (out["opto_evoked_ratio"] >= float(opto_cfg["min_evoked_ratio"]))
        & (out["opto_evoked_hz"] >= req_rates)
        & rel_ok
        & lat_ok
        & (out["ccg_label"] != "EXC_CCG")
    )
    is_exc = (out["ccg_label"] == "EXC_CCG") & (out["is_optotagged"] == False)
    out["ground_truth_label"] = np.where(
        clean_opto,
        out["cre_driver"],
        np.where(is_exc, "EXC", "UNLABELED"),
    )
    return out


def _swap_vb_temporal_block(df: pd.DataFrame, block_prefix: str) -> pd.DataFrame:
    """Replace VB full-session temporal columns with 'act_' or 'pas_' block values."""
    out = df.copy()
    is_vb = out["dataset"] == "allen_vb"
    if not np.any(is_vb):
        return out
    for col in TEMPORAL_FEATURES:
        src = f"{block_prefix}{col}"
        if src in out.columns:
            out.loc[is_vb, col] = out.loc[is_vb, src]
    return out


def _compute_cross_dataset_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Compare VC vs VB v0.5.0 amplitudes/features and VB active vs passive temporal shift."""
    audit: dict[str, Any] = {}
    vc = df[df["dataset"] == "allen_vc"]
    vb = df[df["dataset"] == "allen_vb"]
    if vb.empty or vc.empty:
        return audit

    check_cols = [
        "wf_trough_uv",
        "wf_duration_ms",
        "wf_repolarization_slope",
        "normalized_cortical_depth",
        "firing_rate_hz",
        "lvr",
        "cv_isi",
    ]
    for cls in ["EXC", "SST", "VIP"]:
        vc_c = vc[vc["ground_truth_label"] == cls]
        vb_c = vb[vb["ground_truth_label"] == cls]
        if vc_c.empty or vb_c.empty:
            continue
        audit[f"vc_vs_vb_{cls}"] = {
            "n_vc": int(len(vc_c)),
            "n_vb": int(len(vb_c)),
            "features": {
                col: {
                    "vc_median": float(vc_c[col].median()),
                    "vb_median": float(vb_c[col].median()),
                }
                for col in check_cols
                if col in vc_c.columns and col in vb_c.columns
            },
        }

    # Within-neuron active vs passive temporal shift in VB
    vb_shift: dict[str, Any] = {}
    for col in ["log10_firing_rate", "cv_isi", "lvr", "burst_index_6ms", "acg_burst_ratio"]:
        a_col, p_col = f"act_{col}", f"pas_{col}"
        if a_col in vb.columns and p_col in vb.columns:
            sub = vb[[a_col, p_col]].dropna()
            if len(sub) > 10:
                r, _ = spearmanr(sub[a_col], sub[p_col])
                vb_shift[col] = {
                    "act_median": float(sub[a_col].median()),
                    "pas_median": float(sub[p_col].median()),
                    "median_delta_act_minus_pas": float((sub[a_col] - sub[p_col]).median()),
                    "spearman_r": float(r),
                }
    audit["vb_within_neuron_active_vs_passive"] = vb_shift
    return audit


def run_training_and_eval(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train mouse-grouped LOMO ensemble models on VC (+ optional VB) and evaluate Go/No-Go gate."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    vc_fname = cfg["paths"].get("allen_features_file", "allen_poc_features.parquet")
    df_vc = pd.read_parquet(derived_dir / vc_fname)
    if "dataset" not in df_vc.columns:
        df_vc["dataset"] = "allen_vc"
    if "mouse_group_id" not in df_vc.columns:
        df_vc["mouse_group_id"] = "vc_" + df_vc["specimen_id"].astype(str)

    vb_fname = cfg["paths"].get("allen_vb_features_file")
    if vb_fname and (derived_dir / vb_fname).exists():
        df_vb = pd.read_parquet(derived_dir / vb_fname)
        # Align shared columns cleanly
        shared_cols = [c for c in df_vc.columns if c in df_vb.columns]
        extra_vb = [c for c in df_vb.columns if c.startswith(("act_", "pas_"))]
        df_raw = pd.concat([df_vc[shared_cols], df_vb[shared_cols + extra_vb]], ignore_index=True)
    else:
        df_raw = df_vc

    n_total = len(df_raw)
    n_pos_dropped = int((df_raw["wf_is_positive_spike"] != 0.0).sum())
    df = _curate_allen_labels(df_raw, cfg)

    cross_dataset_audit = _compute_cross_dataset_audit(df)

    # Prepare passive-matched and active-VB temporal views
    df_pas = _swap_vb_temporal_block(df, "pas_")
    df_act = _swap_vb_temporal_block(df, "act_")

    df_labeled_pas = df_pas[df_pas["ground_truth_label"].isin(CLASSES)].copy().reset_index(drop=True)
    df_labeled_act = df_act[df_act["ground_truth_label"].isin(CLASSES)].copy().reset_index(drop=True)
    df_labeled_full = df[df["ground_truth_label"].isin(CLASSES)].copy().reset_index(drop=True)
    df_unlabeled = df_pas[df_pas["ground_truth_label"] == "UNLABELED"].copy().reset_index(drop=True)

    label_counts = df_labeled_pas["ground_truth_label"].value_counts().to_dict()
    by_dataset_counts = (
        df_labeled_pas.groupby(["dataset", "ground_truth_label"]).size().unstack(fill_value=0).to_dict(orient="index")
    )
    print(f"Curated Allen cortical units: {len(df)} (of {n_total} raw; dropped {n_pos_dropped} positive spikes)")
    print(f"Labeled training units: {label_counts} | unique mice: {df_labeled_pas['mouse_group_id'].nunique()}")
    print("By dataset:", by_dataset_counts)

    cfg_model = cfg["model"]
    res_full_pas = _evaluate_lomo(df_labeled_pas, FULL_MULTIMODAL_FEATURES, cfg_model)
    res_full_act = _evaluate_lomo(df_labeled_act, FULL_MULTIMODAL_FEATURES, cfg_model)
    res_full_sess = _evaluate_lomo(df_labeled_full, FULL_MULTIMODAL_FEATURES, cfg_model)
    res_nodepth = _evaluate_lomo(df_labeled_pas, NO_DEPTH_MULTIMODAL_FEATURES, cfg_model)
    res_morph = _evaluate_lomo(df_labeled_pas, MORPH_DEPTH_FEATURES, cfg_model)
    res_wfonly = _evaluate_lomo(df_labeled_pas, WAVEFORM_ONLY_FEATURES, cfg_model)
    res_unfilt = _evaluate_lomo(df_labeled_pas, UNFILTERED_MULTIMODAL_FEATURES, cfg_model)

    unlabeled_summary: dict[str, Any] = {}
    if not df_unlabeled.empty:
        for name, res in [
            ("full_multimodal_passive_matched", res_full_pas),
            ("full_multimodal_active_vb", res_full_act),
            ("no_depth_multimodal", res_nodepth),
            ("morphology_depth_only", res_morph),
            ("waveform_only_no_depth", res_wfonly),
        ]:
            p_bal = res["final_model"].predict_proba(df_unlabeled[res["feature_cols"]])
            ent = normalized_entropy(p_bal)
            pred_bal = [CLASSES[i] for i in np.argmax(p_bal, axis=1)]
            unlabeled_summary[name] = {
                "n_units": int(len(df_unlabeled)),
                "pred_fractions_balanced_raw": pd.Series(pred_bal).value_counts(normalize=True).to_dict(),
                "mean_norm_entropy": float(np.mean(ent)),
                "ood_flagged_fraction": float(np.mean((np.max(p_bal, axis=1) < 0.40) | (ent > 0.85))),
            }

    gate_cfg = cfg_model["go_nogo"]
    pv_exc_f1 = res_full_pas["pv_vs_exc_f1"]
    sst_f1 = float(res_full_pas["classification_report"]["SST"]["f1-score"])
    vip_roc = float(res_full_pas["roc_auc"].get("VIP") or 0.0)
    go_nogo = {
        "pv_vs_exc_f1": pv_exc_f1,
        "pv_vs_exc_passed": bool(pv_exc_f1 >= float(gate_cfg.get("min_pv_vs_exc_f1", 0.80))),
        "sst_f1": sst_f1,
        "sst_passed": bool(sst_f1 >= float(gate_cfg.get("target_sst_f1", 0.65))),
        "vip_count": int(label_counts.get("VIP", 0)),
        "vip_f1": float(res_full_pas["classification_report"]["VIP"]["f1-score"]),
        "vip_roc_auc": vip_roc,
        "vip_roc_passed": bool(vip_roc >= float(gate_cfg.get("target_vip_roc_auc", 0.85))),
        "interneuron_3class_bal_acc": res_full_pas["interneuron_3class_bal_acc"],
        "interneuron_3class_macro_f1": res_full_pas["interneuron_3class_macro_f1"],
    }

    for tag, r in [
        ("Full (Passive-Matched)", res_full_pas),
        ("Full (Active-VB)", res_full_act),
        ("No-Depth Multimodal", res_nodepth),
        ("Morph+Depth Only", res_morph),
        ("Waveform Only (NoDepth)", res_wfonly),
    ]:
        print(
            f"LOMO {tag:24s} -> 4c_bal={r['balanced_accuracy']:.3f}, 4c_mF1={r['macro_f1']:.3f}, "
            f"3c_IN_bal={r['interneuron_3class_bal_acc']:.3f}, PV_vs_EXC={r['pv_vs_exc_f1']:.3f}, "
            f"SST_F1={r['classification_report']['SST']['f1-score']:.3f}, "
            f"VIP_F1={r['classification_report']['VIP']['f1-score']:.3f} (AUC={r['roc_auc'].get('VIP'):.3f})"
        )

    return {
        "df_labeled": df_labeled_pas,
        "df_unlabeled": df_unlabeled,
        "n_total_allen_units": int(n_total),
        "n_curated_allen_units": int(len(df)),
        "n_positive_spikes_dropped": int(n_pos_dropped),
        "label_counts": label_counts,
        "by_dataset_counts": by_dataset_counts,
        "unique_mouse_groups": int(df_labeled_pas["mouse_group_id"].nunique()),
        "cross_dataset_audit": cross_dataset_audit,
        "models": {
            "full_multimodal_passive_matched": res_full_pas,
            "full_multimodal_active_vb": res_full_act,
            "full_multimodal_fullsession": res_full_sess,
            "no_depth_multimodal": res_nodepth,
            "morphology_depth_only": res_morph,
            "waveform_only_no_depth": res_wfonly,
            "unfiltered_multimodal": res_unfilt,
        },
        "allen_unlabeled_summary": unlabeled_summary,
        "go_nogo": go_nogo,
    }
