"""Iterative Nullspace Projection (INLP) on frozen WT NEMO embeddings (zero retraining)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut

from asd_celltype.features.nemo_tensors import DOMAINS, assert_wt_only_dataframe
from asd_celltype.models.baseline_lgbm import (
    CLASSES,
    CLASS_TO_IDX,
    NO_DEPTH_MULTIMODAL_FEATURES,
    WAVEFORM_ONLY_FEATURES,
    _curate_allen_labels,
    _swap_vb_temporal_block,
)
from asd_celltype.models.nemo_contrastive import _linear_domain_probe_auc
from asd_celltype.models.nemo_heads import (
    NEMOEmbeddingHead,
    StackedNEMOEnsemble,
    _attach_embeddings_to_df,
    _fit_fold_predict,
    _inner_oof_offsets,
    _summarize_oof,
    apply_logit_offsets,
    build_allen_unit_keys,
)
from asd_celltype.validation.cross_lab import _ccg_enrichment_check


@dataclass
class INLPProjection:
    """Linear nullspace projection removing Allen-vs-IBL and VC-vs-VB domain directions."""

    mean: np.ndarray
    std: np.ndarray
    basis_q: np.ndarray  # (D, K) orthonormal columns
    n_iters: int

    def transform(self, Z: np.ndarray) -> np.ndarray:
        arr = np.asarray(Z, dtype=np.float64)
        z_std = (arr - self.mean[None, :]) / self.std[None, :]
        if self.basis_q.shape[1] > 0:
            z_proj = z_std - (z_std @ self.basis_q) @ self.basis_q.T
        else:
            z_proj = z_std
        # Rescale back so projection is strictly idempotent in input coordinate space
        return (self.mean[None, :] + self.std[None, :] * z_proj).astype(np.float32)


def fit_inlp_projection(
    Z: np.ndarray,
    domain_ids: np.ndarray,
    n_iters: int = 3,
    reg_c: float = 1.0,
    seed: int = 42,
) -> INLPProjection:
    """Fit orthonormal domain subspace Q on WT-only domain labels (0=VC, 1=VB, 2=IBL WT)."""
    dom = np.asarray(domain_ids, dtype=int)
    valid_doms = set(DOMAINS.values())
    found = set(np.unique(dom).tolist())
    if not found <= valid_doms:
        raise ValueError(f"INLP allows WT-only domain_ids {sorted(valid_doms)}, got {sorted(found)}")

    arr = np.asarray(Z, dtype=np.float64)
    mean = np.mean(arr, axis=0)
    std = np.maximum(np.std(arr, axis=0), 1e-6)
    z_std = (arr - mean[None, :]) / std[None, :]

    if n_iters <= 0:
        return INLPProjection(
            mean=mean,
            std=std,
            basis_q=np.zeros((arr.shape[1], 0), dtype=np.float64),
            n_iters=0,
        )

    y_allen_ibl = (dom == DOMAINS["ibl_wt"]).astype(int)
    vc_vb_mask = np.isin(dom, [DOMAINS["allen_vc"], DOMAINS["allen_vb"]])
    y_vc_vb = (dom[vc_vb_mask] == DOMAINS["allen_vb"]).astype(int)

    dirs: list[np.ndarray] = []
    q_curr = np.zeros((arr.shape[1], 0), dtype=np.float64)
    z_curr = z_std.copy()

    for it in range(n_iters):
        step_added = False
        if 0 < np.sum(y_allen_ibl) < len(y_allen_ibl):
            clf_lab = LogisticRegression(C=reg_c, max_iter=300, random_state=seed + it)
            clf_lab.fit(z_curr, y_allen_ibl)
            w_lab = clf_lab.coef_[0]
            nrm = float(np.linalg.norm(w_lab))
            if nrm > 1e-8:
                dirs.append(w_lab / nrm)
                step_added = True

        if np.any(vc_vb_mask) and 0 < np.sum(y_vc_vb) < len(y_vc_vb):
            clf_vv = LogisticRegression(C=reg_c, max_iter=300, random_state=seed + 100 + it)
            clf_vv.fit(z_curr[vc_vb_mask], y_vc_vb)
            w_vv = clf_vv.coef_[0]
            nrm = float(np.linalg.norm(w_vv))
            if nrm > 1e-8:
                dirs.append(w_vv / nrm)
                step_added = True

        if not step_added:
            break

        mat = np.column_stack(dirs)
        u_svd, s_svd, _ = np.linalg.svd(mat, full_matrices=False)
        keep = s_svd > 1e-7
        q_curr = u_svd[:, keep]
        z_curr = z_std - (z_std @ q_curr) @ q_curr.T

    return INLPProjection(mean=mean, std=std, basis_q=q_curr, n_iters=n_iters)


def apply_inlp_to_embeddings(
    embs: dict[str, np.ndarray],
    domain_ids: np.ndarray,
    has_act_pas: np.ndarray | None = None,
    n_iters: int = 3,
    reg_c: float = 1.0,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, Any], INLPProjection, INLPProjection]:
    """Fit independent INLP projections on emb_wf and emb_acg and measure domain probe AUCs."""
    proj_wf = fit_inlp_projection(embs["emb_wf"], domain_ids, n_iters=n_iters, reg_c=reg_c, seed=seed)
    proj_acg = fit_inlp_projection(embs["emb_acg"], domain_ids, n_iters=n_iters, reg_c=reg_c, seed=seed + 500)

    ew_p = proj_wf.transform(embs["emb_wf"])
    ea_p = proj_acg.transform(embs["emb_acg"])
    ea_act_p = proj_acg.transform(embs["emb_acg_act"]) if "emb_acg_act" in embs else ea_p
    ea_pas_p = proj_acg.transform(embs["emb_acg_pas"]) if "emb_acg_pas" in embs else ea_p

    dom = np.asarray(domain_ids, dtype=int)
    y_allen_ibl = (dom == DOMAINS["ibl_wt"]).astype(int)
    vc_vb_mask = np.isin(dom, [DOMAINS["allen_vc"], DOMAINS["allen_vb"]])
    y_vc_vb = (dom[vc_vb_mask] == DOMAINS["allen_vb"]).astype(int)
    mm_p = np.hstack([ew_p, ea_p])

    vb_cos = float("nan")
    if has_act_pas is not None and np.any(has_act_pas):
        ap_a = ea_act_p[has_act_pas]
        ap_p = ea_pas_p[has_act_pas]
        ap_a = ap_a / np.maximum(np.linalg.norm(ap_a, axis=1, keepdims=True), 1e-8)
        ap_p = ap_p / np.maximum(np.linalg.norm(ap_p, axis=1, keepdims=True), 1e-8)
        vb_cos = float(np.mean(np.sum(ap_a * ap_p, axis=1)))

    diag = {
        "n_iters": int(n_iters),
        "n_dirs_wf": int(proj_wf.basis_q.shape[1]),
        "n_dirs_acg": int(proj_acg.basis_q.shape[1]),
        "auc_allen_vs_ibl_mm": _linear_domain_probe_auc(mm_p, y_allen_ibl, seed=seed),
        "auc_allen_vs_ibl_wf": _linear_domain_probe_auc(ew_p, y_allen_ibl, seed=seed),
        "auc_allen_vs_ibl_acg": _linear_domain_probe_auc(ea_p, y_allen_ibl, seed=seed),
        "auc_vc_vs_vb_mm": _linear_domain_probe_auc(mm_p[vc_vb_mask], y_vc_vb, seed=seed),
        "auc_vc_vs_vb_wf": _linear_domain_probe_auc(ew_p[vc_vb_mask], y_vc_vb, seed=seed),
        "vb_act_pas_cosine": vb_cos,
    }
    out_embs = {
        "emb_wf": ew_p,
        "emb_acg": ea_p,
        "emb_acg_act": ea_act_p,
        "emb_acg_pas": ea_pas_p,
        "wf_log_amp_z": embs["wf_log_amp_z"],
    }
    return out_embs, diag, proj_wf, proj_acg


def _fast_lomo_and_ibl_eval(
    lab_pas: pd.DataFrame,
    df_ibl44: pd.DataFrame,
    meta: pd.DataFrame,
    embs: dict[str, np.ndarray],
    cfg_model: dict[str, Any],
    compute_cal: bool = False,
) -> dict[str, Any]:
    """Evaluate 4 no-depth heads via 51-mouse LOMO CV and IBL WT44 visual CCG validation."""
    lab_emb, wf_cols, acg_cols = _attach_embeddings_to_df(
        lab_pas, meta, embs, build_allen_unit_keys(lab_pas), use_vb_active_acg=False
    )
    ibl_emb, _, _ = _attach_embeddings_to_df(
        df_ibl44, meta, embs, df_ibl44["unit_id"], use_vb_active_acg=False
    )

    y = lab_emb["ground_truth_label"].map(CLASS_TO_IDX).to_numpy(dtype=int)
    groups = lab_emb["mouse_group_id"].to_numpy()
    datasets = lab_emb["dataset"].to_numpy()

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

    out_models: dict[str, Any] = {}
    ccg_col = "ccg_label_all_single" if "ccg_label_all_single" in ibl_emb.columns else "ccg_label"
    df_strict = ibl_emb[ibl_emb["ibl_qc_tier"] == "strict_lbl1"]

    for name, fn in specs:
        oof_raw = np.zeros((len(lab_emb), len(CLASSES)), dtype=np.float64)
        oof_cal = np.zeros((len(lab_emb), len(CLASSES)), dtype=np.float64)
        for tr, te in LeaveOneGroupOut().split(lab_emb, y, groups):
            p_raw = _fit_fold_predict(fn, lab_emb.iloc[tr], y[tr], lab_emb.iloc[te])
            oof_raw[te] = p_raw
            if compute_cal:
                offs = _inner_oof_offsets(fn, lab_emb.iloc[tr], y[tr], groups[tr], n_splits=3)
                oof_cal[te] = apply_logit_offsets(p_raw, offs)

        final_m = fn(len(CLASSES), False)
        final_m.fit(lab_emb, y)
        p_ibl_raw = final_m.predict_proba(ibl_emb)
        ibl_emb[f"pred_{name}_raw"] = [CLASSES[i] for i in np.argmax(p_ibl_raw, axis=1)]

        m_entry: dict[str, Any] = {
            "allen_raw": _summarize_oof(y, oof_raw, datasets),
            "ibl_exp_raw": {
                "proportions": ibl_emb[f"pred_{name}_raw"].value_counts(normalize=True).to_dict(),
                "ccg": _ccg_enrichment_check(ibl_emb, f"pred_{name}_raw", ccg_col=ccg_col),
            },
            "ibl_strict_raw": {
                "proportions": ibl_emb.loc[df_strict.index, f"pred_{name}_raw"].value_counts(normalize=True).to_dict(),
                "ccg": _ccg_enrichment_check(ibl_emb.loc[df_strict.index], f"pred_{name}_raw", ccg_col="ccg_label"),
            },
        }
        if compute_cal:
            fin_offs = _inner_oof_offsets(fn, lab_emb, y, groups, n_splits=5)
            p_ibl_cal = apply_logit_offsets(p_ibl_raw, fin_offs)
            ibl_emb[f"pred_{name}_cal"] = [CLASSES[i] for i in np.argmax(p_ibl_cal, axis=1)]
            m_entry["allen_cal"] = _summarize_oof(y, oof_cal, datasets)
            m_entry["final_offsets"] = fin_offs.tolist()
            m_entry["ibl_exp_cal"] = {
                "proportions": ibl_emb[f"pred_{name}_cal"].value_counts(normalize=True).to_dict(),
                "ccg": _ccg_enrichment_check(ibl_emb, f"pred_{name}_cal", ccg_col=ccg_col),
            }
            m_entry["ibl_strict_cal"] = {
                "proportions": ibl_emb.loc[df_strict.index, f"pred_{name}_cal"].value_counts(normalize=True).to_dict(),
                "ccg": _ccg_enrichment_check(ibl_emb.loc[df_strict.index], f"pred_{name}_cal", ccg_col="ccg_label"),
            }
        out_models[name] = m_entry

    agreements = {
        "stacked_exp_raw": float(np.mean(ibl_emb["pred_stacked_wf_only_raw"] == ibl_emb["pred_stacked_multimodal_no_depth_raw"])),
        "nemo_exp_raw": float(np.mean(ibl_emb["pred_nemo_wf_only_raw"] == ibl_emb["pred_nemo_multimodal_no_depth_raw"])),
    }
    if compute_cal:
        agreements["stacked_exp_cal_wf_vs_mm_raw"] = float(
            np.mean(ibl_emb["pred_stacked_wf_only_cal"] == ibl_emb["pred_stacked_multimodal_no_depth_raw"])
        )
        agreements["stacked_strict_cal_wf_vs_mm_raw"] = float(
            np.mean(
                ibl_emb.loc[df_strict.index, "pred_stacked_wf_only_cal"]
                == ibl_emb.loc[df_strict.index, "pred_stacked_multimodal_no_depth_raw"]
            )
        )
    return {"models": out_models, "agreements": agreements}


def run_inlp_ablation(cfg: dict[str, Any]) -> dict[str, Any]:
    """Sweep INLP iterations 0..4 on frozen WT NEMO embeddings and apply promotion rule."""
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
    lab_pas = df_pas[df_pas["ground_truth_label"].isin(CLASSES)].copy().reset_index(drop=True)

    df_ibl44 = pd.read_parquet(derived_dir / cfg["paths"]["ibl_features_file"])
    assert_wt_only_dataframe(df_ibl44, context="run_inlp_ablation/ibl44")
    df_ibl44 = df_ibl44[df_ibl44["wf_is_positive_spike"] == 0.0].copy().reset_index(drop=True)

    meta = pd.read_parquet(tensor_dir / "nemo_metadata.parquet")
    assert_wt_only_dataframe(meta, context="run_inlp_ablation/meta")
    emb_npz = np.load(ckpt_dir / "nemo_embeddings.npz")
    base_embs = {k: emb_npz[k] for k in emb_npz.files}
    tensor_npz = np.load(tensor_dir / "nemo_tensors.npz")
    has_act_pas = tensor_npz["has_act_pas"].astype(bool)
    domain_ids = meta["domain_id"].to_numpy(dtype=int)

    inlp_cfg = cfg["inlp"]
    iters_list = [int(x) for x in inlp_cfg.get("iters_to_test", [0, 1, 2, 3, 4])]
    reg_c = float(inlp_cfg.get("reg_c", 1.0))
    seed = int(inlp_cfg.get("seed", 42))

    sweep: dict[int, dict[str, Any]] = {}
    embs_by_iter: dict[int, dict[str, np.ndarray]] = {}
    for k in iters_list:
        print(f"Running INLP n_iters={k}...")
        proj_embs, dom_diag, proj_wf, proj_acg = apply_inlp_to_embeddings(
            base_embs, domain_ids, has_act_pas=has_act_pas, n_iters=k, reg_c=reg_c, seed=seed
        )
        embs_by_iter[k] = proj_embs
        ev = _fast_lomo_and_ibl_eval(
            lab_pas, df_ibl44, meta, proj_embs, cfg["model"], compute_cal=(k == 0)
        )
        sm = ev["models"]["stacked_multimodal_no_depth"]
        sw = ev["models"]["stacked_wf_only"]
        nm = ev["models"]["nemo_multimodal_no_depth"]
        ar = sm["allen_raw"]
        or_mm = sm["ibl_exp_raw"]["ccg"].get("odds_ratio") or 0.0
        p_mm = sm["ibl_exp_raw"]["ccg"].get("fisher_p_one_sided")
        pv_pct_mm = (sm["ibl_exp_raw"]["proportions"].get("PV", 0.0)) * 100.0
        pv_pct_nemo = (nm["ibl_exp_raw"]["proportions"].get("PV", 0.0)) * 100.0
        or_wf = sw["ibl_exp_raw"]["ccg"].get("odds_ratio") or 0.0
        print(
            f"  INLP k={k}: AUC_allen_ibl={dom_diag['auc_allen_vs_ibl_mm']:.3f} "
            f"AUC_vc_vb={dom_diag['auc_vc_vs_vb_mm']:.3f} | "
            f"PV_EXC_F1={ar['pv_vs_exc_f1']:.3f} mF1={ar['macro_f1']:.3f} "
            f"FP(VC/VB)={ar['exc_to_pv_fp_vc']*100:.2f}%/{ar['exc_to_pv_fp_vb']*100:.2f}% | "
            f"IBL_MM_OR={or_mm:.2f}(p={p_mm:.2e}, PV={pv_pct_mm:.1f}%) "
            f"NEMO_PV={pv_pct_nemo:.1f}% IBL_WF_OR={or_wf:.2f}"
        )
        sweep[k] = {"domain_diagnostics": dom_diag, "eval": ev, "proj_wf": proj_wf, "proj_acg": proj_acg}

    # Check promotion rule: lowest k>=1 meeting OR >= 8.60 (or >= baseline OR) & PV_EXC_F1 >= 0.80
    base_or = sweep[0]["eval"]["models"]["stacked_multimodal_no_depth"]["ibl_exp_raw"]["ccg"].get("odds_ratio") or 0.0
    min_or_req = max(float(inlp_cfg.get("min_ibl_vis_or", 8.60)), 0.0)
    min_pe_req = float(inlp_cfg.get("min_pv_vs_exc_f1", 0.80))

    promoted_k: int | None = None
    best_inlp_k = 1 if 1 in sweep else max(sweep.keys())
    best_inlp_score = -1.0
    for k in sorted(k for k in sweep if k >= 1):
        sm_k = sweep[k]["eval"]["models"]["stacked_multimodal_no_depth"]
        or_k = sm_k["ibl_exp_raw"]["ccg"].get("odds_ratio") or 0.0
        pe_k = sm_k["allen_raw"]["pv_vs_exc_f1"]
        if (or_k >= min_or_req or or_k >= base_or) and pe_k >= min_pe_req and promoted_k is None:
            promoted_k = k
        score_k = or_k + 5.0 * pe_k
        if score_k > best_inlp_score:
            best_inlp_score = score_k
            best_inlp_k = k

    # Compute calibrated LOMO + IBL for best_inlp_k too for full comparison
    if best_inlp_k != 0:
        print(f"Computing nested calibrated evaluation for best INLP n_iters={best_inlp_k}...")
        sweep[best_inlp_k]["eval"] = _fast_lomo_and_ibl_eval(
            lab_pas, df_ibl44, meta, embs_by_iter[best_inlp_k], cfg["model"], compute_cal=True
        )
        if promoted_k is None:
            sm_b = sweep[best_inlp_k]["eval"]["models"]["stacked_multimodal_no_depth"]
            or_b = sm_b["ibl_exp_raw"]["ccg"].get("odds_ratio") or 0.0
            pe_b = max(sm_b["allen_raw"]["pv_vs_exc_f1"], sm_b["allen_cal"]["pv_vs_exc_f1"])
            if (or_b >= min_or_req or or_b >= base_or) and pe_b >= min_pe_req:
                promoted_k = best_inlp_k

    save_k = promoted_k if promoted_k is not None else best_inlp_k
    np.savez_compressed(ckpt_dir / "nemo_embeddings_inlp.npz", **embs_by_iter[save_k])
    np.savez_compressed(
        ckpt_dir / "inlp_projection.npz",
        wf_mean=sweep[save_k]["proj_wf"].mean,
        wf_std=sweep[save_k]["proj_wf"].std,
        wf_q=sweep[save_k]["proj_wf"].basis_q,
        acg_mean=sweep[save_k]["proj_acg"].mean,
        acg_std=sweep[save_k]["proj_acg"].std,
        acg_q=sweep[save_k]["proj_acg"].basis_q,
        n_iters=np.array([save_k], dtype=int),
    )

    active_k = promoted_k if promoted_k is not None else 0
    print(
        f"INLP Result: promoted_k={promoted_k}, active_k={active_k} "
        f"(best_inlp_k={best_inlp_k}, base_MM_OR={base_or:.2f})"
    )
    return {
        "promoted_k": promoted_k,
        "active_k": active_k,
        "best_inlp_k": best_inlp_k,
        "sweep": {
            k: {
                "domain_diagnostics": v["domain_diagnostics"],
                "eval": v["eval"],
            }
            for k, v in sweep.items()
        },
        "base_embs": base_embs,
        "inlp_embs": embs_by_iter[save_k],
        "meta": meta,
        "lab_pas": lab_pas,
    }
