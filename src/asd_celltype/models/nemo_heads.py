"""Logit-adjusted supervised NEMO heads, stacked ensembles, and nested OOF calibration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

from asd_celltype.models.baseline_lgbm import (
    CLASSES,
    CLASS_TO_IDX,
    FULL_MULTIMODAL_FEATURES,
    NO_DEPTH_MULTIMODAL_FEATURES,
    WAVEFORM_ONLY_FEATURES,
    _curate_allen_labels,
    _pv_vs_exc_f1,
    _swap_vb_temporal_block,
)


def compute_tempered_class_weights(
    y: np.ndarray,
    n_classes: int = len(CLASSES),
    alpha: float = 0.5,
) -> dict[int, float]:
    """Compute (N / (K * N_c)) ** alpha balanced weights."""
    counts = np.maximum(np.bincount(y, minlength=n_classes).astype(np.float64), 1.0)
    tot = float(np.sum(counts))
    return {i: float((tot / (n_classes * counts[i])) ** alpha) for i in range(n_classes)}


class LogitAdjustedMLP(nn.Module):
    """Regularized 2-layer MLP trained with Menon et al. logit-adjusted cross-entropy."""

    def __init__(self, in_dim: int, n_classes: int = 4, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NEMOEmbeddingHead:
    """50/50 blend of L2 LogisticRegression and logit-adjusted MLP on frozen NEMO embeddings."""

    def __init__(
        self,
        feature_cols: list[str],
        n_classes: int = len(CLASSES),
        alpha: float = 0.5,
        tau: float = 0.5,
        epochs: int = 80,
        seed: int = 42,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.n_classes = n_classes
        self.alpha = alpha
        self.tau = tau
        self.epochs = epochs
        self.seed = seed
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.lr: LogisticRegression | None = None
        self.mlp: LogitAdjustedMLP | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "NEMOEmbeddingHead":
        X_arr = self.scaler.fit_transform(self.imputer.fit_transform(X[self.feature_cols])).astype(np.float32)
        cw = compute_tempered_class_weights(y, n_classes=self.n_classes, alpha=self.alpha)
        self.lr = LogisticRegression(
            C=0.25,
            max_iter=500,
            class_weight=cw,
            random_state=self.seed,
        )
        self.lr.fit(X_arr, y)

        torch.manual_seed(self.seed)
        mlp = LogitAdjustedMLP(in_dim=X_arr.shape[1], n_classes=self.n_classes, dropout=0.3)
        counts = np.maximum(np.bincount(y, minlength=self.n_classes).astype(np.float64), 1.0)
        priors = torch.tensor(counts / np.sum(counts), dtype=torch.float32)
        log_priors = torch.log(priors)

        xt = torch.from_numpy(X_arr)
        yt = torch.from_numpy(y.astype(np.int64))
        opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=2e-2)
        mlp.train()
        for _ in range(self.epochs):
            logits = mlp(xt)
            loss = F.cross_entropy(logits + self.tau * log_priors, yt)
            opt.zero_grad()
            loss.backward()
            opt.step()
        mlp.eval()
        self.mlp = mlp
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.lr is not None and self.mlp is not None
        X_arr = self.scaler.transform(self.imputer.transform(X[self.feature_cols])).astype(np.float32)
        p_lr = self.lr.predict_proba(X_arr)
        with torch.no_grad():
            p_mlp = torch.softmax(self.mlp(torch.from_numpy(X_arr)), dim=-1).cpu().numpy()
        return 0.5 * p_lr + 0.5 * p_mlp


class StackedNEMOEnsemble:
    """In-fold PCA-compressed NEMO embeddings + cv_isi-free tabular features."""

    def __init__(
        self,
        wf_emb_cols: list[str],
        acg_emb_cols: list[str],
        tabular_cols: list[str],
        cfg_model: dict[str, Any],
        n_classes: int = len(CLASSES),
        fast_inner: bool = False,
    ) -> None:
        self.wf_emb_cols = list(wf_emb_cols)
        self.acg_emb_cols = list(acg_emb_cols)
        self.tabular_cols = list(tabular_cols)
        self.all_cols = self.wf_emb_cols + self.acg_emb_cols + self.tabular_cols
        self.n_classes = n_classes
        self.alpha = float(cfg_model.get("class_weight_alpha", 0.5))
        seed = int(cfg_model.get("random_state", 42))

        acg_tab = [c for c in self.tabular_cols if c.startswith("acg1d_")]
        dir_tab = [c for c in self.tabular_cols if not c.startswith("acg1d_")]
        n_nemo_pca = int(cfg_model.get("nemo_pca_components", 16))
        n_acg_pca = int(cfg_model.get("acg_pca_components", 6))

        transformers: list[tuple[str, Any, list[str]]] = []
        if dir_tab:
            transformers.append(("dir_tab", SimpleImputer(strategy="median"), dir_tab))
        if acg_tab:
            n_c = min(n_acg_pca, len(acg_tab))
            transformers.append(
                (
                    "acg_tab_pca",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="median")),
                            ("sc", StandardScaler()),
                            ("pca", PCA(n_components=n_c, random_state=seed)),
                        ]
                    ),
                    acg_tab,
                )
            )
        if self.wf_emb_cols:
            n_w = min(n_nemo_pca, len(self.wf_emb_cols))
            transformers.append(
                (
                    "nemo_wf_pca",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="median")),
                            ("sc", StandardScaler()),
                            ("pca", PCA(n_components=n_w, random_state=seed)),
                        ]
                    ),
                    self.wf_emb_cols,
                )
            )
        if self.acg_emb_cols:
            n_a = min(n_nemo_pca, len(self.acg_emb_cols))
            transformers.append(
                (
                    "nemo_acg_pca",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="median")),
                            ("sc", StandardScaler()),
                            ("pca", PCA(n_components=n_a, random_state=seed)),
                        ]
                    ),
                    self.acg_emb_cols,
                )
            )

        self.prep = ColumnTransformer(transformers=transformers, remainder="drop")
        self.scaler = StandardScaler()
        n_est = 120 if fast_inner else int(cfg_model.get("n_estimators", 200))
        et_est = 120 if fast_inner else 300

        self.lgbm = lgb.LGBMClassifier(
            objective="multiclass" if n_classes > 2 else "binary",
            num_class=n_classes if n_classes > 2 else 1,
            n_estimators=n_est,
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
            n_estimators=et_est,
            max_depth=8,
            min_samples_leaf=3,
            random_state=seed,
            n_jobs=2,
        )
        self.lr = LogisticRegression(C=0.25, max_iter=500, random_state=seed)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "StackedNEMOEnsemble":
        cw = compute_tempered_class_weights(y, n_classes=self.n_classes, alpha=self.alpha)
        self.lgbm.set_params(class_weight=cw)
        self.et.set_params(class_weight=cw)
        self.lr.set_params(class_weight=cw)

        Xt = self.prep.fit_transform(X[self.all_cols])
        Xt_s = self.scaler.fit_transform(Xt)
        self.lgbm.fit(Xt, y)
        self.et.fit(Xt, y)
        self.lr.fit(Xt_s, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xt = self.prep.transform(X[self.all_cols])
        Xt_s = self.scaler.transform(Xt)
        return (
            0.40 * self.lgbm.predict_proba(Xt)
            + 0.30 * self.et.predict_proba(Xt)
            + 0.30 * self.lr.predict_proba(Xt_s)
        )


def apply_logit_offsets(probs: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Shift log-probabilities by per-class calibration offsets and renormalize."""
    log_p = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-8, 1.0))
    shifted = log_p + offsets[None, :]
    shifted -= np.max(shifted, axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    return exp_s / np.sum(exp_s, axis=1, keepdims=True)


def _fast_offset_objective_scores(
    y_true: np.ndarray,
    p_cal: np.ndarray,
    n_classes: int = len(CLASSES),
) -> tuple[float, float, float]:
    """Exact NumPy bincount F1s matching sklearn macro_f1, pv_vs_exc_f1, and sst_f1."""
    yp = np.argmax(p_cal, axis=1)
    cm = np.bincount(y_true * n_classes + yp, minlength=n_classes * n_classes).reshape(
        n_classes, n_classes
    )
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
    macro_f1 = float(np.mean(f1s))
    sst_f1 = float(f1s[2])

    mask_pe = (y_true == 0) | (y_true == 1)
    sub_y = y_true[mask_pe] == 1
    sub_p = p_cal[mask_pe, 1] >= p_cal[mask_pe, 0]
    tp_pe = float(np.sum(sub_y & sub_p))
    fp_pe = float(np.sum((~sub_y) & sub_p))
    fn_pe = float(np.sum(sub_y & (~sub_p)))
    d_pe = 2.0 * tp_pe + fp_pe + fn_pe
    pv_exc = (2.0 * tp_pe / d_pe) if d_pe > 0 else 0.0
    return macro_f1, pv_exc, sst_f1


def fit_nested_logit_offsets(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    n_classes: int = len(CLASSES),
) -> np.ndarray:
    """Fit bounded per-class offsets [0, d_PV, d_SST, d_VIP] optimizing balanced F1 metrics."""
    bounds = [(-1.0, 1.5), (-1.0, 1.5), (-0.8, 1.2)]
    log_p = np.log(np.clip(np.asarray(oof_probs, dtype=np.float64), 1e-8, 1.0))

    def _objective(d_vec: np.ndarray) -> float:
        d1 = float(np.clip(d_vec[0], bounds[0][0], bounds[0][1]))
        d2 = float(np.clip(d_vec[1], bounds[1][0], bounds[1][1]))
        d3 = float(np.clip(d_vec[2], bounds[2][0], bounds[2][1]))
        offs = np.array([0.0, d1, d2, d3], dtype=np.float64)
        shifted = log_p + offs[None, :]
        shifted -= np.max(shifted, axis=1, keepdims=True)
        p_cal = np.exp(shifted)
        p_cal /= np.sum(p_cal, axis=1, keepdims=True)
        macro_f1, pv_exc, sst_f1 = _fast_offset_objective_scores(y_true, p_cal, n_classes=n_classes)
        score = 0.40 * macro_f1 + 0.30 * pv_exc + 0.30 * sst_f1
        return -score + 1e-3 * (d1 * d1 + d2 * d2 + d3 * d3)

    best_d = np.zeros(3, dtype=np.float64)
    best_val = _objective(best_d)
    # Coarse grid search to avoid flat-step local traps
    for g1 in (-0.4, 0.0, 0.4, 0.8):
        for g2 in (-0.4, 0.0, 0.4, 0.8):
            for g3 in (-0.3, 0.0, 0.4, 0.8):
                cand = np.array([g1, g2, g3], dtype=np.float64)
                val = _objective(cand)
                if val < best_val:
                    best_val = val
                    best_d = cand

    res = minimize(_objective, best_d, method="Powell", options={"maxiter": 120})
    final_d = np.array(
        [
            0.0,
            float(np.clip(res.x[0], bounds[0][0], bounds[0][1])),
            float(np.clip(res.x[1], bounds[1][0], bounds[1][1])),
            float(np.clip(res.x[2], bounds[2][0], bounds[2][1])),
        ],
        dtype=np.float64,
    )
    return final_d


def _fit_fold_predict(
    factory_fn: Any,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_te: pd.DataFrame,
    n_classes: int = len(CLASSES),
) -> np.ndarray:
    """Fit a classifier handling folds where a rare genotype may be absent."""
    present = np.unique(y_tr)
    if len(present) == n_classes:
        clf = factory_fn(n_classes, False)
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_te)

    remap = {old: new for new, old in enumerate(present)}
    y_mapped = np.array([remap[int(v)] for v in y_tr], dtype=int)
    clf = factory_fn(len(present), False)
    clf.fit(X_tr, y_mapped)
    p_sub = clf.predict_proba(X_te)
    p_full = np.full((len(X_te), n_classes), 1e-8, dtype=np.float64)
    for new_i, old_i in enumerate(present):
        p_full[:, int(old_i)] = p_sub[:, new_i]
    p_full /= np.sum(p_full, axis=1, keepdims=True)
    return p_full


def _inner_oof_offsets(
    factory_fn: Any,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    n_splits: int = 3,
    n_classes: int = len(CLASSES),
) -> np.ndarray:
    """Compute leak-free inner-CV OOF probabilities and fit bounded logit offsets."""
    n_groups = len(np.unique(g_tr))
    k = min(n_splits, n_groups)
    if k < 2:
        return np.zeros(n_classes, dtype=np.float64)

    gkf = GroupKFold(n_splits=k)
    inner_oof = np.full((len(y_tr), n_classes), 1.0 / n_classes, dtype=np.float64)
    for itr, ite in gkf.split(X_tr, y_tr, g_tr):
        yi = y_tr[itr]
        present = np.unique(yi)
        if len(present) == n_classes:
            clf = factory_fn(n_classes, True)
            clf.fit(X_tr.iloc[itr], yi)
            inner_oof[ite] = clf.predict_proba(X_tr.iloc[ite])
        else:
            remap = {old: new for new, old in enumerate(present)}
            ym = np.array([remap[int(v)] for v in yi], dtype=int)
            clf = factory_fn(len(present), True)
            clf.fit(X_tr.iloc[itr], ym)
            p_sub = clf.predict_proba(X_tr.iloc[ite])
            for new_i, old_i in enumerate(present):
                inner_oof[ite, int(old_i)] = p_sub[:, new_i]
            inner_oof[ite] /= np.sum(inner_oof[ite], axis=1, keepdims=True)
    return fit_nested_logit_offsets(inner_oof, y_tr, n_classes=n_classes)


def _summarize_oof(
    y: np.ndarray,
    oof_probs: np.ndarray,
    datasets: np.ndarray,
) -> dict[str, Any]:
    yp = np.argmax(oof_probs, axis=1)
    cm = confusion_matrix(y, yp, labels=list(range(len(CLASSES))))
    report = classification_report(
        y, yp, labels=list(range(len(CLASSES))), target_names=CLASSES, output_dict=True, zero_division=0
    )
    pr_auc, roc_auc = {}, {}
    for i, c in enumerate(CLASSES):
        yb = (y == i).astype(int)
        pr_auc[c] = float(average_precision_score(yb, oof_probs[:, i])) if 0 < yb.sum() < len(yb) else None
        roc_auc[c] = float(roc_auc_score(yb, oof_probs[:, i])) if 0 < yb.sum() < len(yb) else None

    in_mask = np.isin(y, [1, 2, 3])
    in_bal = float(balanced_accuracy_score(y[in_mask] - 1, np.argmax(oof_probs[in_mask, 1:], axis=1)))
    in_mf1 = float(f1_score(y[in_mask] - 1, np.argmax(oof_probs[in_mask, 1:], axis=1), average="macro", zero_division=0))

    vc_exc = (y == 0) & (datasets == "allen_vc")
    vb_exc = (y == 0) & (datasets == "allen_vb")
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, yp)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "pv_vs_exc_f1": _pv_vs_exc_f1(y, oof_probs),
        "interneuron_3class_bal_acc": in_bal,
        "interneuron_3class_macro_f1": in_mf1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "exc_to_pv_fp_vc": float(np.mean(yp[vc_exc] == 1)) if np.any(vc_exc) else None,
        "exc_to_pv_fp_vb": float(np.mean(yp[vb_exc] == 1)) if np.any(vb_exc) else None,
    }


def evaluate_lomo_head(
    df_labeled: pd.DataFrame,
    factory_fn: Any,
    group_col: str = "mouse_group_id",
    inner_splits: int = 3,
) -> dict[str, Any]:
    """Run strict 51-mouse LOMO CV with both uncalibrated and nested-calibrated predictions."""
    y = df_labeled["ground_truth_label"].map(CLASS_TO_IDX).to_numpy(dtype=int)
    groups = df_labeled[group_col].to_numpy()
    datasets = df_labeled["dataset"].to_numpy()
    n = len(df_labeled)

    oof_raw = np.zeros((n, len(CLASSES)), dtype=np.float64)
    oof_cal = np.zeros((n, len(CLASSES)), dtype=np.float64)
    fold_offsets: list[list[float]] = []

    for tr, te in LeaveOneGroupOut().split(df_labeled, y, groups):
        p_raw = _fit_fold_predict(factory_fn, df_labeled.iloc[tr], y[tr], df_labeled.iloc[te])
        oof_raw[te] = p_raw
        offsets = _inner_oof_offsets(factory_fn, df_labeled.iloc[tr], y[tr], groups[tr], n_splits=inner_splits)
        oof_cal[te] = apply_logit_offsets(p_raw, offsets)
        fold_offsets.append(offsets.tolist())

    final_model = factory_fn(len(CLASSES), False)
    final_model.fit(df_labeled, y)
    final_offsets = _inner_oof_offsets(factory_fn, df_labeled, y, groups, n_splits=5)

    return {
        "raw": _summarize_oof(y, oof_raw, datasets),
        "calibrated": _summarize_oof(y, oof_cal, datasets),
        "oof_probs_raw": oof_raw,
        "oof_probs_cal": oof_cal,
        "mean_fold_offsets": np.mean(np.array(fold_offsets), axis=0).tolist(),
        "final_offsets": final_offsets.tolist(),
        "final_model": final_model,
    }


def _attach_embeddings_to_df(
    df: pd.DataFrame,
    meta: pd.DataFrame,
    embs: dict[str, np.ndarray],
    unit_key_series: pd.Series,
    use_vb_active_acg: bool = False,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Attach NEMO emb_wf_*, emb_acg_*, and wf_log_amp_z columns matching unit_key order."""
    idx_map = {str(k): int(i) for k, i in zip(meta["unit_key"], meta["tensor_idx"])}
    keys = unit_key_series.astype(str).tolist()
    missing = [k for k in keys if k not in idx_map]
    if missing:
        raise KeyError(f"Missing {len(missing)} units in NEMO tensor cache (e.g., {missing[:3]})")
    t_idx = np.array([idx_map[k] for k in keys], dtype=np.int64)

    out = df.copy().reset_index(drop=True)
    ew = embs["emb_wf"][t_idx]
    if use_vb_active_acg:
        ea = embs["emb_acg_act"][t_idx]
    else:
        ea = embs["emb_acg_pas"][t_idx]

    wf_cols = [f"emb_wf_{i:03d}" for i in range(ew.shape[1])]
    acg_cols = [f"emb_acg_{i:03d}" for i in range(ea.shape[1])]
    df_wf = pd.DataFrame(ew, columns=wf_cols)
    df_acg = pd.DataFrame(ea, columns=acg_cols)
    out = pd.concat([out, df_wf, df_acg], axis=1)
    out["wf_log_amp_z"] = embs["wf_log_amp_z"][t_idx]
    return out, wf_cols, acg_cols


def build_allen_unit_keys(df_allen: pd.DataFrame) -> pd.Series:
    return df_allen["dataset"].astype(str) + "_" + df_allen["session_id"].astype(int).astype(str) + "_" + df_allen["unit_id"].astype(int).astype(str)


def run_step2_3_heads(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train & evaluate all Step 2.3 NEMO, stacked, and tuned-tabular heads on 51-mouse LOMO CV."""
    torch.set_num_threads(2)
    derived_dir = Path(cfg["paths"]["derived_dir"])
    tensor_dir = Path(cfg["paths"]["nemo_tensor_dir"])
    ckpt_dir = Path(cfg["paths"]["nemo_ckpt_dir"])

    df_vc = pd.read_parquet(derived_dir / cfg["paths"]["allen_features_file"])
    if "dataset" not in df_vc.columns:
        df_vc["dataset"] = "allen_vc"
    if "mouse_group_id" not in df_vc.columns:
        df_vc["mouse_group_id"] = "vc_" + df_vc["specimen_id"].astype(str)
    df_vb = pd.read_parquet(derived_dir / cfg["paths"]["allen_vb_features_file"])
    shared = [c for c in df_vc.columns if c in df_vb.columns]
    extra_vb = [c for c in df_vb.columns if c.startswith(("act_", "pas_"))]
    df_raw = pd.concat([df_vc[shared], df_vb[shared + extra_vb]], ignore_index=True)

    df_cur = _curate_allen_labels(df_raw, cfg)
    df_pas = _swap_vb_temporal_block(df_cur, "pas_")
    df_act = _swap_vb_temporal_block(df_cur, "act_")
    lab_pas = df_pas[df_pas["ground_truth_label"].isin(CLASSES)].copy().reset_index(drop=True)
    lab_act = df_act[df_act["ground_truth_label"].isin(CLASSES)].copy().reset_index(drop=True)

    meta = pd.read_parquet(tensor_dir / "nemo_metadata.parquet")
    emb_npz = np.load(ckpt_dir / "nemo_embeddings.npz")
    embs = {k: emb_npz[k] for k in emb_npz.files}

    lab_pas_emb, wf_emb_cols, acg_emb_cols = _attach_embeddings_to_df(
        lab_pas, meta, embs, build_allen_unit_keys(lab_pas), use_vb_active_acg=False
    )
    lab_act_emb, _, _ = _attach_embeddings_to_df(
        lab_act, meta, embs, build_allen_unit_keys(lab_act), use_vb_active_acg=True
    )

    cfg_model = cfg["model"]
    alpha = float(cfg_model.get("class_weight_alpha", 0.5))
    tau = float(cfg_model.get("logit_adjust_tau", 0.5))
    seed = int(cfg_model.get("random_state", 42))
    drop_set = set(cfg_model.get("drop_features", ["cv_isi"]))

    tab_full_nocv = [f for f in FULL_MULTIMODAL_FEATURES if f not in drop_set]
    tab_nodepth_nocv = [f for f in NO_DEPTH_MULTIMODAL_FEATURES if f not in drop_set]
    tab_wf_only = list(WAVEFORM_ONLY_FEATURES)

    model_specs: list[tuple[str, pd.DataFrame, Any]] = [
        (
            "nemo_wf_only",
            lab_pas_emb,
            lambda nc, fi: NEMOEmbeddingHead(
                wf_emb_cols + ["wf_log_amp_z"],
                n_classes=nc,
                alpha=alpha,
                tau=tau,
                epochs=40 if fi else 60,
                seed=seed,
            ),
        ),
        (
            "nemo_multimodal_no_depth",
            lab_pas_emb,
            lambda nc, fi: NEMOEmbeddingHead(
                wf_emb_cols + acg_emb_cols + ["wf_log_amp_z"],
                n_classes=nc,
                alpha=alpha,
                tau=tau,
                epochs=40 if fi else 60,
                seed=seed,
            ),
        ),
        (
            "nemo_multimodal_no_depth_act",
            lab_act_emb,
            lambda nc, fi: NEMOEmbeddingHead(
                wf_emb_cols + acg_emb_cols + ["wf_log_amp_z"],
                n_classes=nc,
                alpha=alpha,
                tau=tau,
                epochs=40 if fi else 60,
                seed=seed,
            ),
        ),
        (
            "nemo_multimodal_plus_depth",
            lab_pas_emb,
            lambda nc, fi: NEMOEmbeddingHead(
                wf_emb_cols + acg_emb_cols + ["wf_log_amp_z", "normalized_cortical_depth"],
                n_classes=nc,
                alpha=alpha,
                tau=tau,
                epochs=40 if fi else 60,
                seed=seed,
            ),
        ),
        (
            "stacked_wf_only",
            lab_pas_emb,
            lambda nc, fi: StackedNEMOEnsemble(
                wf_emb_cols, [], tab_wf_only + ["wf_log_amp_z"], cfg_model, n_classes=nc, fast_inner=fi
            ),
        ),
        (
            "stacked_multimodal_no_depth",
            lab_pas_emb,
            lambda nc, fi: StackedNEMOEnsemble(
                wf_emb_cols, acg_emb_cols, tab_nodepth_nocv + ["wf_log_amp_z"], cfg_model, n_classes=nc, fast_inner=fi
            ),
        ),
        (
            "stacked_multimodal_plus_depth",
            lab_pas_emb,
            lambda nc, fi: StackedNEMOEnsemble(
                wf_emb_cols, acg_emb_cols, tab_full_nocv + ["wf_log_amp_z"], cfg_model, n_classes=nc, fast_inner=fi
            ),
        ),
        (
            "stacked_multimodal_act_plus_depth",
            lab_act_emb,
            lambda nc, fi: StackedNEMOEnsemble(
                wf_emb_cols, acg_emb_cols, tab_full_nocv + ["wf_log_amp_z"], cfg_model, n_classes=nc, fast_inner=fi
            ),
        ),
        (
            "baseline_step2_2_tuned",
            lab_pas_emb,
            lambda nc, fi: StackedNEMOEnsemble(
                [], [], tab_full_nocv, cfg_model, n_classes=nc, fast_inner=fi
            ),
        ),
    ]

    results: dict[str, dict[str, Any]] = {}
    for name, df_src, fn in model_specs:
        print(f"Evaluating 51-mouse LOMO CV: {name}...")
        res = evaluate_lomo_head(df_src, fn, inner_splits=3)
        results[name] = res
        r_raw, r_cal = res["raw"], res["calibrated"]
        print(
            f"  [raw] PV_EXC={r_raw['pv_vs_exc_f1']:.3f} SST={r_raw['classification_report']['SST']['f1-score']:.3f} "
            f"VIP={r_raw['classification_report']['VIP']['f1-score']:.3f}(AUC={r_raw['roc_auc']['VIP']:.3f}) "
            f"mF1={r_raw['macro_f1']:.3f} | VC/VB EXC->PV={r_raw['exc_to_pv_fp_vc']*100:.2f}%/{r_raw['exc_to_pv_fp_vb']*100:.2f}%\n"
            f"  [cal] PV_EXC={r_cal['pv_vs_exc_f1']:.3f} SST={r_cal['classification_report']['SST']['f1-score']:.3f} "
            f"VIP={r_cal['classification_report']['VIP']['f1-score']:.3f} "
            f"mF1={r_cal['macro_f1']:.3f} | offs={[round(x, 2) for x in res['final_offsets']]}"
        )

    return {
        "df_labeled_emb": lab_pas_emb,
        "meta": meta,
        "embs": embs,
        "wf_emb_cols": wf_emb_cols,
        "acg_emb_cols": acg_emb_cols,
        "models": results,
    }
