"""Leave-One-Mouse-Out ensemble classifiers (LGBM + ExtraTrees) with in-fold ACG PCA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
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
from sklearn.pipeline import Pipeline, make_pipeline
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
            self.preprocessor: ColumnTransformer | None = ColumnTransformer(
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
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=seed,
            n_jobs=2,
        )

    def _transform(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        arr = (
            self.preprocessor.fit_transform(X[self.feature_cols])
            if fit
            else self.preprocessor.transform(X[self.feature_cols])
        )
        return pd.DataFrame(arr, columns=self.transformed_names, index=X.index)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "EnsembleClassifier":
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
    """Shift balanced-classifier posteriors using multiplicative class calibration weights."""
    scaled = probs_balanced * weights[None, :]
    denom = np.sum(scaled, axis=1, keepdims=True)
    return np.where(denom > 1e-12, scaled / denom, 1.0 / probs_balanced.shape[1])


def fit_prior_calibration_weights(
    probs_unlabeled: np.ndarray,
    target_priors: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> np.ndarray:
    """Find positive class weights w (Saerens et al., 2002 EM prior matching) on unlabeled data."""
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
    """Shannon entropy normalized to [0, 1]."""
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
) -> dict[str, Any]:
    """Run Leave-One-Mouse-Out cross-validation for the LGBM+ExtraTrees ensemble."""
    X = df_labeled[feature_cols].copy()
    y = df_labeled["ground_truth_label"].map(CLASS_TO_IDX).to_numpy(dtype=int)
    groups = df_labeled["specimen_id"].to_numpy()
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

    clean_opto = (
        (out["is_optotagged"] == True)
        & (out["opto_evoked_ratio"] >= float(opto_cfg["min_evoked_ratio"]))
        & (out["opto_evoked_hz"] >= float(opto_cfg["min_evoked_rate_hz"]))
        & (out["ccg_label"] != "EXC_CCG")
    )
    is_exc = (out["ccg_label"] == "EXC_CCG") & (out["is_optotagged"] == False)
    out["ground_truth_label"] = np.where(
        clean_opto,
        out["cre_driver"],
        np.where(is_exc, "EXC", "UNLABELED"),
    )
    return out


def run_training_and_eval(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train 5 LOMO ensemble models (including depth-ablated controls) on curated Allen units."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    allen_fname = cfg["paths"].get("allen_features_file", "allen_poc_features.parquet")
    allen_path = derived_dir / allen_fname
    df_raw = pd.read_parquet(allen_path)

    n_total = len(df_raw)
    n_pos_dropped = int((df_raw["wf_is_positive_spike"] != 0.0).sum())
    df = _curate_allen_labels(df_raw, cfg)

    df_labeled = df[df["ground_truth_label"].isin(CLASSES)].copy().reset_index(drop=True)
    df_unlabeled = df[df["ground_truth_label"] == "UNLABELED"].copy().reset_index(drop=True)

    label_counts = df_labeled["ground_truth_label"].value_counts().to_dict()
    print(f"Curated Allen cortical units: {len(df)} (of {n_total} raw; dropped {n_pos_dropped} positive spikes)")
    print(f"Labeled training units: {label_counts} | Unlabeled units: {len(df_unlabeled)}")

    cfg_model = cfg["model"]
    res_full = _evaluate_lomo(df_labeled, FULL_MULTIMODAL_FEATURES, cfg_model)
    res_nodepth = _evaluate_lomo(df_labeled, NO_DEPTH_MULTIMODAL_FEATURES, cfg_model)
    res_morph = _evaluate_lomo(df_labeled, MORPH_DEPTH_FEATURES, cfg_model)
    res_wfonly = _evaluate_lomo(df_labeled, WAVEFORM_ONLY_FEATURES, cfg_model)
    res_unfilt = _evaluate_lomo(df_labeled, UNFILTERED_MULTIMODAL_FEATURES, cfg_model)

    # Evaluate balanced posteriors + Allen unlabeled diagnostics (no Allen EM weights applied to IBL)
    priors_dict = cfg_model["cortical_priors"]
    priors = np.array([float(priors_dict[c]) for c in CLASSES], dtype=np.float64)
    priors /= priors.sum()

    unlabeled_summary: dict[str, Any] = {}
    if not df_unlabeled.empty:
        for name, res in [
            ("full_multimodal", res_full),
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
    pv_exc_f1 = res_full["pv_vs_exc_f1"]
    pv_exc_et = res_full["pv_vs_exc_f1_extratrees"]
    sst_f1 = float(res_full["classification_report"]["SST"]["f1-score"])
    vip_count = int(label_counts.get("VIP", 0))
    vip_f1 = float(res_full["classification_report"]["VIP"]["f1-score"])
    vip_pr = res_full["pr_auc"].get("VIP")

    go_nogo = {
        "pv_vs_exc_f1_ensemble": pv_exc_f1,
        "pv_vs_exc_f1_extratrees": pv_exc_et,
        "pv_vs_exc_passed": bool(max(pv_exc_f1, pv_exc_et) >= float(gate_cfg["min_pv_vs_exc_f1"])),
        "sst_f1": sst_f1,
        "sst_roc_auc": res_full["roc_auc"].get("SST"),
        "interneuron_3class_bal_acc": res_full["interneuron_3class_bal_acc"],
        "interneuron_3class_macro_f1": res_full["interneuron_3class_macro_f1"],
        "vip_count": vip_count,
        "vip_f1": vip_f1,
        "vip_roc_auc": res_full["roc_auc"].get("VIP"),
        "vip_pr_auc": vip_pr,
        "no_depth_pv_vs_exc_f1": res_nodepth["pv_vs_exc_f1"],
        "no_depth_macro_f1": res_nodepth["macro_f1"],
    }

    for tag, r in [
        ("Full Multimodal", res_full),
        ("No-Depth Multimodal", res_nodepth),
        ("Morph+Depth Only", res_morph),
        ("Waveform Only (No Depth)", res_wfonly),
    ]:
        print(
            f"LOMO {tag:24s} -> 4c_bal={r['balanced_accuracy']:.3f}, "
            f"4c_mF1={r['macro_f1']:.3f}, 3c_IN_bal={r['interneuron_3class_bal_acc']:.3f}, "
            f"PV_vs_EXC_F1={r['pv_vs_exc_f1']:.3f} (ET={r['pv_vs_exc_f1_extratrees']:.3f}), "
            f"SST_F1={r['classification_report']['SST']['f1-score']:.3f}, "
            f"VIP_F1={r['classification_report']['VIP']['f1-score']:.3f}"
        )

    return {
        "df_labeled": df_labeled,
        "df_unlabeled": df_unlabeled,
        "n_total_allen_units": int(n_total),
        "n_curated_allen_units": int(len(df)),
        "n_positive_spikes_dropped": int(n_pos_dropped),
        "label_counts": label_counts,
        "priors": priors,
        "models": {
            "full_multimodal": res_full,
            "no_depth_multimodal": res_nodepth,
            "morphology_depth_only": res_morph,
            "waveform_only_no_depth": res_wfonly,
            "unfiltered_multimodal": res_unfilt,
        },
        "allen_unlabeled_summary": unlabeled_summary,
        "go_nogo": go_nogo,
    }
