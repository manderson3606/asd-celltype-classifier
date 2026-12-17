"""Full 62-mouse IBL ASD cortical extraction, frozen NEMO+INLP inference, and pseudosession priors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from iblatlas.regions import BrainRegions

from asd_celltype.data.ibl_autism import (
    REQUIRED_PROBE_FILES,
    _build_s3_url,
    _download_file,
    _get_probe_file,
    _local_dataset_path,
    ensure_ibl_cache,
    identify_dropped_top_channels,
    list_probe_insertions,
)
from asd_celltype.features.depth import (
    compute_ccf_layer_anchored_depth,
    extract_layer_from_acronym,
    is_frontal_cortex_acronym,
    is_isocortex_acronym,
    is_visual_cortex_acronym,
)
from asd_celltype.features.nemo_tensors import (
    canonicalize_2d_waveform_patch,
    compute_full_3d_acg_tensor,
    format_acg_channels,
)
from asd_celltype.features.temporal import extract_temporal_features
from asd_celltype.features.waveform import extract_waveform_features
from asd_celltype.labeling.ccg import analyze_session_ccgs
from asd_celltype.models.baseline_lgbm import (
    CLASSES,
    CLASS_TO_IDX,
    NO_DEPTH_MULTIMODAL_FEATURES,
    WAVEFORM_ONLY_FEATURES,
    _curate_allen_labels,
    _swap_vb_temporal_block,
)
from asd_celltype.models.inlp import INLPProjection
from asd_celltype.models.nemo_contrastive import NEMOContrastiveModel
from asd_celltype.models.nemo_heads import (
    StackedNEMOEnsemble,
    _attach_embeddings_to_df,
    build_allen_unit_keys,
)
from asd_celltype.validation.frontal_wt_gate import classify_frontal_subregion, is_prefrontal_mos_acronym

TRIALS_REL_PATH = "alf/_ibl_trials.table.pqt"


def select_all_cortical_insertions(cfg: dict[str, Any]) -> pd.DataFrame:
    """Enumerate all cortical probe insertions across WT, Fmr1, Cntnap2, and Shank3B."""
    cache_dir = Path(cfg["paths"]["ibl_cache_dir"])
    sessions, datasets = ensure_ibl_cache(cache_dir)
    insertions = list_probe_insertions(sessions, datasets)
    br = BrainRegions()

    n_vis_list, n_fro_list, n_ctx_list, reg_list = [], [], [], []
    n_missing_ccf = 0
    for _, ins in insertions.iterrows():
        eid = ins["eid"]
        prefix = ins["probe_prefix"]
        s_row = sessions.loc[eid]
        p_dsets = datasets.loc[[eid]]
        p_dsets = p_dsets[p_dsets["rel_path"].str.startswith(prefix + "/")]
        try:
            ch_path = _get_probe_file(
                cache_dir, s_row, p_dsets, prefix, "channels.brainLocationIds_ccf_2017.npy"
            )
        except Exception as exc:
            print(f"[WARN] CCF download failed for {eid}/{prefix}: {exc}")
            ch_path = None
            n_missing_ccf += 1
        if ch_path is None:
            n_vis_list.append(0)
            n_fro_list.append(0)
            n_ctx_list.append(0)
            reg_list.append("")
            continue
        ccf_ids = np.load(ch_path)
        acronyms = br.id2acronym(ccf_ids)
        nv = sum(1 for a in acronyms if is_visual_cortex_acronym(str(a)))
        nf = sum(1 for a in acronyms if is_frontal_cortex_acronym(str(a)))
        nc = sum(1 for a in acronyms if is_isocortex_acronym(str(a)))
        n_vis_list.append(nv)
        n_fro_list.append(nf)
        n_ctx_list.append(nc)
        uniq = sorted({str(a) for a in acronyms if is_isocortex_acronym(str(a))})
        reg_list.append(",".join(uniq[:8]))

    insertions["n_vis_channels"] = n_vis_list
    insertions["n_fro_channels"] = n_fro_list
    insertions["n_ctx_channels"] = n_ctx_list
    insertions["ctx_regions"] = reg_list
    ctx_ins = insertions[insertions["n_ctx_channels"] > 0].copy()

    # Deduplicate (eid, probe_name) when both iblsorter and pykilosort exist: pick higher lbl==1.0 yield
    if ctx_ins.duplicated(subset=["eid", "probe_name"]).any():
        dup_mask = ctx_ins.duplicated(subset=["eid", "probe_name"], keep=False)
        lbl1_scores = np.zeros(len(ctx_ins), dtype=np.int64)
        for idx_i, (r_idx, row) in enumerate(ctx_ins.iterrows()):
            if not dup_mask.loc[r_idx]:
                continue
            s_row = sessions.loc[row["eid"]]
            m_path = _local_dataset_path(cache_dir, s_row, f"{row['probe_prefix']}/clusters.metrics.pqt")
            if m_path.exists():
                m_df = pd.read_parquet(m_path)
                lbl1_scores[idx_i] = int((m_df.get("label", pd.Series(dtype=float)) >= 1.0).sum()) * 10000 + int(
                    (m_df.get("label", pd.Series(dtype=float)) >= 0.66).sum()
                )
        ctx_ins["_dedup_score"] = lbl1_scores
        ctx_ins = (
            ctx_ins.sort_values(by=["eid", "probe_name", "_dedup_score", "probe_prefix"], ascending=[True, True, False, True])
            .drop_duplicates(subset=["eid", "probe_name"], keep="first")
            .drop(columns=["_dedup_score"])
        )

    ctx_ins = ctx_ins.sort_values(by=["genotype", "subject", "eid", "probe_prefix"])
    print(
        f"Cortical insertions across all genotypes: {len(ctx_ins)} unique (eid, probe) | "
        f"by genotype: {ctx_ins['genotype'].value_counts().to_dict()} | CCF failures: {n_missing_ccf}"
    )
    return ctx_ins.reset_index(drop=True)


def _get_trials_file(
    cache_dir: Path,
    sess_row: pd.Series,
    eid_dsets: pd.DataFrame,
) -> Path | None:
    sub = eid_dsets[eid_dsets["rel_path"] == TRIALS_REL_PATH]
    if sub.empty:
        return None
    did = str(sub.iloc[0].name[1]) if isinstance(sub.index, pd.MultiIndex) else str(sub.index[0])
    local = _local_dataset_path(cache_dir, sess_row, TRIALS_REL_PATH)
    if not local.exists() or local.stat().st_size == 0:
        url = _build_s3_url(sess_row, TRIALS_REL_PATH, did)
        _download_file(url, local, show_progress=False)
    return local


def download_asd_cortical_cohort(cfg: dict[str, Any]) -> dict[str, Any]:
    """Download required ephys & trial tables for all cortical probes across WT/Fmr1/Cntnap2/Shank3B."""
    cache_dir = Path(cfg["paths"]["ibl_cache_dir"])
    sessions, datasets = ensure_ibl_cache(cache_dir)
    ctx_ins = select_all_cortical_insertions(cfg)

    probe_errors: list[str] = []
    trial_missing: list[str] = []
    seen_eids: set[str] = set()

    for idx, ins in ctx_ins.iterrows():
        eid = str(ins["eid"])
        prefix = str(ins["probe_prefix"])
        s_row = sessions.loc[eid]
        e_dsets = datasets.loc[[eid]]
        p_dsets = e_dsets[e_dsets["rel_path"].str.startswith(prefix + "/")]
        if idx % 25 == 0 or ins["genotype"] != "WT":
            print(
                f"[{idx + 1}/{len(ctx_ins)}] {ins['genotype']:8s} {ins['subject']:8s} "
                f"{eid[:8]}/{ins['probe_name']} (ctx={ins['n_ctx_channels']})"
            )
        for fname in REQUIRED_PROBE_FILES:
            try:
                _get_probe_file(cache_dir, s_row, p_dsets, prefix, fname, show_progress=False)
            except Exception as exc:
                probe_errors.append(f"{eid}/{prefix}/{fname}: {exc}")

        if eid not in seen_eids:
            seen_eids.add(eid)
            try:
                tp = _get_trials_file(cache_dir, s_row, e_dsets)
                if tp is None:
                    trial_missing.append(eid)
            except Exception as exc:
                trial_missing.append(f"{eid}: {exc}")

    summary = {
        "n_cortical_probes": int(len(ctx_ins)),
        "n_unique_sessions": int(len(seen_eids)),
        "probe_errors": probe_errors,
        "trial_missing": trial_missing,
        "by_genotype": ctx_ins["genotype"].value_counts().to_dict(),
    }
    print("ASD cortical download summary:", {k: (len(v) if isinstance(v, list) else v) for k, v in summary.items()})
    if len(probe_errors) > 0.05 * len(ctx_ins) * len(REQUIRED_PROBE_FILES):
        raise RuntimeError(f"Persistent S3 errors on >5% of probes: {probe_errors[:5]}")
    if len(trial_missing) > 0.15 * max(len(seen_eids), 1):
        raise RuntimeError(f"Missing >15% of session trial tables: {trial_missing[:5]}")
    return summary


def generate_ibl_pseudoblocks(
    n_trials: int,
    unbiased_len: int = 90,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a synthetic IBL biasedChoiceWorld probabilityLeft schedule (truncated Exp on [20, 100])."""
    if rng is None:
        rng = np.random.default_rng()
    out = np.empty(n_trials, dtype=np.float64)
    u_len = min(max(int(unbiased_len), 0), n_trials)
    out[:u_len] = 0.5
    idx = u_len
    curr = 0.2 if rng.random() < 0.5 else 0.8
    while idx < n_trials:
        while True:
            blen = 20 + int(round(rng.exponential(60.0)))
            if 20 <= blen <= 100:
                break
        end = min(n_trials, idx + blen)
        out[idx:end] = curr
        curr = 0.8 if curr == 0.2 else 0.2
        idx = end
    return out


def _vectorized_r_and_pseudo(
    rates_ut: np.ndarray,
    obs_is_08: np.ndarray,
    pseudo_is_08: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute signed r, obs R^2, drift-corrected z_pseudo, and empirical p_pseudo."""
    n_u, _ = rates_ut.shape
    xc = rates_ut - np.mean(rates_ut, axis=1, keepdims=True)
    x_norm = np.sqrt(np.sum(xc * xc, axis=1, keepdims=True))
    xn = np.where(x_norm > 1e-12, xc / np.maximum(x_norm, 1e-12), 0.0)

    y_all = np.vstack([obs_is_08[None, :], pseudo_is_08]).astype(np.float64)  # (1+P, T)
    yc = y_all - np.mean(y_all, axis=1, keepdims=True)
    y_norm = np.sqrt(np.sum(yc * yc, axis=1, keepdims=True))
    valid_y = (y_norm[:, 0] > 1e-12)
    yn = np.where(y_norm > 1e-12, yc / np.maximum(y_norm, 1e-12), 0.0)

    corr = xn @ yn.T  # (U, 1+P)
    r2 = corr * corr
    obs_r = corr[:, 0]
    obs_r2 = r2[:, 0]

    # Guard against unit having zero spikes across all selected trials -> NaN
    zero_var_u = x_norm[:, 0] <= 1e-12
    if np.sum(valid_y[1:]) >= 10:
        p_r2 = r2[:, 1:][:, valid_y[1:]]
        mu = np.mean(p_r2, axis=1)
        sd = np.maximum(np.std(p_r2, axis=1), 1e-6)
        z_pseudo = (obs_r2 - mu) / sd
        p_pseudo = (1.0 + np.sum(p_r2 >= obs_r2[:, None], axis=1)) / (p_r2.shape[1] + 1.0)
    else:
        z_pseudo = np.full(n_u, np.nan, dtype=np.float64)
        p_pseudo = np.full(n_u, np.nan, dtype=np.float64)

    obs_r = np.where(zero_var_u, np.nan, obs_r)
    obs_r2 = np.where(zero_var_u, np.nan, obs_r2)
    z_pseudo = np.where(zero_var_u, np.nan, z_pseudo)
    p_pseudo = np.where(zero_var_u, np.nan, p_pseudo)
    return obs_r, obs_r2, z_pseudo, p_pseudo


def compute_probe_prior_encoding(
    spike_times_by_cid: dict[int, np.ndarray],
    trials_df: pd.DataFrame,
    cfg_prior: dict[str, Any] | None = None,
    seed_offset: int = 0,
) -> dict[int, dict[str, float]]:
    """Compute pre-stimulus & contrast-split block-prior encoding vs 200 IBL pseudosessions."""
    cids = list(spike_times_by_cid.keys())
    empty_row = {
        "prior_n_biased_trials": 0,
        "prior_prestim_mean_fr_hz": np.nan,
        "prior_evoked_lowc_fr_hz": np.nan,
        "prior_evoked_highc_fr_hz": np.nan,
        "prior_prestim_signed_r": np.nan,
        "prior_prestim_r2": np.nan,
        "prior_prestim_z_pseudo": np.nan,
        "prior_prestim_p_pseudo": np.nan,
        "prior_stim_lowc_signed_r": np.nan,
        "prior_stim_lowc_r2": np.nan,
        "prior_stim_lowc_z_pseudo": np.nan,
        "prior_stim_lowc_p_pseudo": np.nan,
        "prior_stim_highc_signed_r": np.nan,
        "prior_stim_highc_r2": np.nan,
        "prior_stim_highc_z_pseudo": np.nan,
        "prior_stim_highc_p_pseudo": np.nan,
    }
    if not cids or trials_df is None or trials_df.empty:
        return {cid: dict(empty_row) for cid in cids}

    p = cfg_prior or {}
    pre_w0, pre_w1 = [float(x) for x in p.get("prestim_window_s", [-0.4, 0.0])]
    st_w0, st_w1 = [float(x) for x in p.get("stim_window_s", [0.0, 0.2])]
    lowc_max = float(p.get("low_contrast_max", 0.0625))
    highc_min = float(p.get("high_contrast_min", 0.25))
    n_pseudo = int(p.get("n_pseudosessions", 200))
    min_side = int(p.get("min_trials_per_block_side", 30))
    rng = np.random.default_rng(int(p.get("seed", 42)) + seed_offset)

    p_left = trials_df["probabilityLeft"].to_numpy(dtype=np.float64)
    stim_on = trials_df["stimOn_times"].to_numpy(dtype=np.float64)
    c_l = trials_df["contrastLeft"].to_numpy(dtype=np.float64)
    c_r = trials_df["contrastRight"].to_numpy(dtype=np.float64)
    both_nan = np.isnan(c_l) & np.isnan(c_r)
    max_contrast = np.where(both_nan, np.nan, np.fmax(np.nan_to_num(c_l, nan=0.0), np.nan_to_num(c_r, nan=0.0)))

    is_02 = np.isclose(p_left, 0.2, atol=0.02)
    is_08 = np.isclose(p_left, 0.8, atol=0.02)
    valid_biased = np.isfinite(stim_on) & (is_02 | is_08)
    n_02 = int(np.sum(valid_biased & is_02))
    n_08 = int(np.sum(valid_biased & is_08))
    if n_02 < min_side or n_08 < min_side:
        return {cid: dict(empty_row) for cid in cids}

    n_total_trials = len(p_left)
    non_unb = np.where(~np.isclose(p_left, 0.5, atol=0.02))[0]
    unbiased_len = int(non_unb[0]) if non_unb.size > 0 else 90

    pseudo_full = np.stack(
        [generate_ibl_pseudoblocks(n_total_trials, unbiased_len=unbiased_len, rng=rng) for _ in range(n_pseudo)],
        axis=0,
    )

    stim_b = stim_on[valid_biased]
    obs_b_08 = is_08[valid_biased].astype(np.float64)
    pseudo_b_08 = (pseudo_full[:, valid_biased] > 0.5).astype(np.float64)
    mc_b = max_contrast[valid_biased]

    # Spike counts in prestim & stim windows across valid biased trials
    n_u = len(cids)
    n_b = len(stim_b)
    pre_fr = np.zeros((n_u, n_b), dtype=np.float64)
    stim_fr = np.zeros((n_u, n_b), dtype=np.float64)
    pre_dur = max(pre_w1 - pre_w0, 1e-6)
    st_dur = max(st_w1 - st_w0, 1e-6)

    pre_lo, pre_hi = stim_b + pre_w0, stim_b + pre_w1
    st_lo, st_hi = stim_b + st_w0, stim_b + st_w1
    for ui, cid in enumerate(cids):
        st = spike_times_by_cid[cid]
        pre_fr[ui] = (np.searchsorted(st, pre_hi, side="left") - np.searchsorted(st, pre_lo, side="left")) / pre_dur
        stim_fr[ui] = (np.searchsorted(st, st_hi, side="left") - np.searchsorted(st, st_lo, side="left")) / st_dur

    pre_r, pre_r2, pre_z, pre_p = _vectorized_r_and_pseudo(pre_fr, obs_b_08, pseudo_b_08)

    lowc_mask = np.isfinite(mc_b) & (mc_b <= lowc_max + 1e-9)
    highc_mask = np.isfinite(mc_b) & (mc_b >= highc_min - 1e-9)

    if np.sum(lowc_mask & (obs_b_08 == 1)) >= 12 and np.sum(lowc_mask & (obs_b_08 == 0)) >= 12:
        lc_r, lc_r2, lc_z, lc_p = _vectorized_r_and_pseudo(
            stim_fr[:, lowc_mask], obs_b_08[lowc_mask], pseudo_b_08[:, lowc_mask]
        )
        lc_mean = np.mean(stim_fr[:, lowc_mask], axis=1)
    else:
        lc_r = lc_r2 = lc_z = lc_p = lc_mean = np.full(n_u, np.nan)

    if np.sum(highc_mask & (obs_b_08 == 1)) >= 12 and np.sum(highc_mask & (obs_b_08 == 0)) >= 12:
        hc_r, hc_r2, hc_z, hc_p = _vectorized_r_and_pseudo(
            stim_fr[:, highc_mask], obs_b_08[highc_mask], pseudo_b_08[:, highc_mask]
        )
        hc_mean = np.mean(stim_fr[:, highc_mask], axis=1)
    else:
        hc_r = hc_r2 = hc_z = hc_p = hc_mean = np.full(n_u, np.nan)

    pre_mean = np.mean(pre_fr, axis=1)
    out: dict[int, dict[str, float]] = {}
    for ui, cid in enumerate(cids):
        out[cid] = {
            "prior_n_biased_trials": int(n_b),
            "prior_prestim_mean_fr_hz": float(pre_mean[ui]),
            "prior_evoked_lowc_fr_hz": float(lc_mean[ui]) if np.isfinite(lc_mean[ui]) else np.nan,
            "prior_evoked_highc_fr_hz": float(hc_mean[ui]) if np.isfinite(hc_mean[ui]) else np.nan,
            "prior_prestim_signed_r": float(pre_r[ui]) if np.isfinite(pre_r[ui]) else np.nan,
            "prior_prestim_r2": float(pre_r2[ui]) if np.isfinite(pre_r2[ui]) else np.nan,
            "prior_prestim_z_pseudo": float(pre_z[ui]) if np.isfinite(pre_z[ui]) else np.nan,
            "prior_prestim_p_pseudo": float(pre_p[ui]) if np.isfinite(pre_p[ui]) else np.nan,
            "prior_stim_lowc_signed_r": float(lc_r[ui]) if np.isfinite(lc_r[ui]) else np.nan,
            "prior_stim_lowc_r2": float(lc_r2[ui]) if np.isfinite(lc_r2[ui]) else np.nan,
            "prior_stim_lowc_z_pseudo": float(lc_z[ui]) if np.isfinite(lc_z[ui]) else np.nan,
            "prior_stim_lowc_p_pseudo": float(lc_p[ui]) if np.isfinite(lc_p[ui]) else np.nan,
            "prior_stim_highc_signed_r": float(hc_r[ui]) if np.isfinite(hc_r[ui]) else np.nan,
            "prior_stim_highc_r2": float(hc_r2[ui]) if np.isfinite(hc_r2[ui]) else np.nan,
            "prior_stim_highc_z_pseudo": float(hc_z[ui]) if np.isfinite(hc_z[ui]) else np.nan,
            "prior_stim_highc_p_pseudo": float(hc_p[ui]) if np.isfinite(hc_p[ui]) else np.nan,
        }
    return out


def fit_or_load_locked_wt_models(cfg: dict[str, Any], force_refit: bool = False) -> dict[str, Any]:
    """Fit or load the frozen 51-mouse WT INLP k=4 no-depth classifiers (zero ASD fitting)."""
    locked_path = Path(cfg["paths"]["locked_models_file"])
    if locked_path.exists() and not force_refit:
        return joblib.load(locked_path)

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

    meta = pd.read_parquet(tensor_dir / "nemo_metadata.parquet")
    emb_npz = np.load(ckpt_dir / "nemo_embeddings_inlp.npz")
    embs = {k: emb_npz[k] for k in emb_npz.files}
    lab_emb, wf_cols, acg_cols = _attach_embeddings_to_df(
        lab_pas, meta, embs, build_allen_unit_keys(lab_pas), use_vb_active_acg=False
    )

    cfg_model = cfg["model"]
    drop_set = set(cfg_model.get("drop_features", ["cv_isi"]))
    tab_nodepth = [f for f in NO_DEPTH_MULTIMODAL_FEATURES if f not in drop_set]
    tab_wf = list(WAVEFORM_ONLY_FEATURES)
    y = lab_emb["ground_truth_label"].map(CLASS_TO_IDX).to_numpy(dtype=int)

    mm_raw = StackedNEMOEnsemble(
        wf_cols, acg_cols, tab_nodepth + ["wf_log_amp_z"], cfg_model, n_classes=len(CLASSES), fast_inner=False
    )
    mm_raw.fit(lab_emb, y)

    wf_raw = StackedNEMOEnsemble(
        wf_cols, [], tab_wf + ["wf_log_amp_z"], cfg_model, n_classes=len(CLASSES), fast_inner=False
    )
    wf_raw.fit(lab_emb, y)

    bundle = {
        "mm_raw": mm_raw,
        "wf_raw": wf_raw,
        "wf_cols": wf_cols,
        "acg_cols": acg_cols,
        "n_allen_labeled": int(len(lab_emb)),
    }
    locked_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, locked_path)
    print(f"Saved locked Stage 2.4b WT classifiers ({len(lab_emb)} Allen units) -> {locked_path}")
    return bundle


def _load_frozen_nemo_and_inlp(cfg: dict[str, Any]) -> tuple[NEMOContrastiveModel, float, float, INLPProjection, INLPProjection]:
    ckpt_dir = Path(cfg["paths"]["nemo_ckpt_dir"])
    ckpt = torch.load(ckpt_dir / "nemo_pretrained.pt", map_location="cpu", weights_only=False)
    model = NEMOContrastiveModel(emb_dim=int(ckpt["emb_dim"]))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    amp_mean = float(ckpt["amp_mean"])
    amp_std = float(ckpt["amp_std"])

    inlp_npz = np.load(ckpt_dir / "inlp_projection.npz")
    n_it = int(inlp_npz["n_iters"][0])
    proj_wf = INLPProjection(inlp_npz["wf_mean"], inlp_npz["wf_std"], inlp_npz["wf_q"], n_it)
    proj_acg = INLPProjection(inlp_npz["acg_mean"], inlp_npz["acg_std"], inlp_npz["acg_q"], n_it)
    return model, amp_mean, amp_std, proj_wf, proj_acg


def extract_full_asd_cohort(cfg: dict[str, Any]) -> tuple[Path, Path]:
    """Extract all cortical ASD+WT units, CCGs, edges, frozen INLP+NEMO predictions & trial priors."""
    cache_dir = Path(cfg["paths"]["ibl_cache_dir"])
    derived_dir = Path(cfg["paths"]["derived_dir"])
    derived_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(int(cfg["nemo"].get("num_threads", 4)))
    nemo_model, amp_mean, amp_std, proj_wf, proj_acg = _load_frozen_nemo_and_inlp(cfg)
    locked = fit_or_load_locked_wt_models(cfg)
    mm_model: StackedNEMOEnsemble = locked["mm_raw"]
    wf_model: StackedNEMOEnsemble = locked["wf_raw"]
    wf_cols: list[str] = locked["wf_cols"]
    acg_cols: list[str] = locked["acg_cols"]

    sessions, datasets = ensure_ibl_cache(cache_dir)
    ctx_ins = select_all_cortical_insertions(cfg)

    qc_cfg = cfg["ibl_qc"]
    wf_cfg = cfg["waveform"]
    nemo_cfg = cfg["nemo"]
    prior_cfg = cfg["prior_encoding"]
    n_rows = int(nemo_cfg["n_vert_rows"])
    n_ts = int(nemo_cfg["n_time_samples"])
    n_rb = int(nemo_cfg["n_rate_bins"])
    min_amp_uv = float(qc_cfg.get("rp_tier_min_amp_uv", 35.0))
    include_rp_tier = bool(qc_cfg.get("include_rp_amp35_tier", True))

    br = BrainRegions()
    all_unit_dfs: list[pd.DataFrame] = []
    all_edge_rows: list[dict[str, Any]] = []
    trials_cache: dict[str, pd.DataFrame | None] = {}

    for p_idx, ins in ctx_ins.iterrows():
        eid = str(ins["eid"])
        prefix = str(ins["probe_prefix"])
        subject = str(ins["subject"])
        genotype = str(ins["genotype"])
        s_row = sessions.loc[eid]
        e_dsets = datasets.loc[[eid]]
        p_dsets = e_dsets[e_dsets["rel_path"].str.startswith(prefix + "/")]

        files = {
            fname: _get_probe_file(cache_dir, s_row, p_dsets, prefix, fname)
            for fname in REQUIRED_PROBE_FILES
        }
        if any(v is None for v in files.values()):
            print(f"  [WARN] Missing probe files for {subject} {eid[:8]}/{prefix}; skipping.")
            continue

        ch_ccf = np.load(files["channels.brainLocationIds_ccf_2017.npy"])
        ch_acronyms = np.array([str(a) for a in br.id2acronym(ch_ccf)], dtype=object)
        ch_xy = np.load(files["channels.localCoordinates.npy"])
        ch_raw = np.load(files["channels.rawInd.npy"])
        if len(ch_acronyms) != len(ch_xy):
            print(
                f"  [WARN] Skipping {subject} {eid[:8]}/{prefix}: CCF len ({len(ch_acronyms)}) != xy ({len(ch_xy)})"
            )
            continue

        cl_ch = np.load(files["clusters.channels.npy"])
        cl_wf = np.load(files["clusters.waveforms.npy"]) * 1e6
        cl_wf_ch = np.load(files["clusters.waveformsChannels.npy"])
        cl_metrics = pd.read_parquet(files["clusters.metrics.pqt"])
        sp_times = np.load(files["spikes.times.npy"]).astype(np.float64)
        sp_clusters = np.load(files["spikes.clusters.npy"]).astype(np.int64)

        dropped_chs = identify_dropped_top_channels(
            ch_xy,
            ch_raw,
            drop_top_n=int(qc_cfg["drop_top_n_channels"]),
            total_probe_channels=int(qc_cfg["total_probe_channels"]),
        )

        order = np.argsort(sp_clusters, kind="mergesort")
        sp_c_sorted = sp_clusters[order]
        sp_t_sorted = sp_times[order]
        uniq_cids, start_idx, counts = np.unique(sp_c_sorted, return_index=True, return_counts=True)
        spike_map = {int(c): (int(s0), int(s0 + cnt)) for c, s0, cnt in zip(uniq_cids, start_idx, counts)}
        session_dur = float(sp_times.max() - sp_times.min()) if sp_times.size else 1.0

        n_ch_tot = len(ch_acronyms)
        n_cl_tot = len(cl_ch)

        rows: list[dict[str, Any]] = []
        wf_patches, wf_masks, wf_log_amps, acg3d_list = [], [], [], []
        spike_strict: dict[int, np.ndarray] = {}
        spike_all: dict[int, np.ndarray] = {}

        for u_idx in range(len(cl_metrics)):
            m_row = cl_metrics.iloc[u_idx]
            lbl_val = float(m_row.get("label", 0.0))
            cid = int(m_row["cluster_id"]) if "cluster_id" in cl_metrics.columns else u_idx
            if cid < 0 or cid >= n_cl_tot or cid >= len(cl_wf):
                continue

            peak_ch = int(cl_ch[cid])
            if peak_ch in dropped_chs or peak_ch < 0 or peak_ch >= n_ch_tot:
                continue
            acronym = str(ch_acronyms[peak_ch])
            if not is_isocortex_acronym(acronym):
                continue

            is_strict = lbl_val >= 1.0
            sliding_rp = float(m_row.get("slidingRP_viol", 0.0))
            amp_med_uv = float(m_row.get("amp_median", 0.0)) * 1e6
            is_rp_amp35 = (not is_strict) and (lbl_val >= 0.66) and (sliding_rp >= 0.5) and (amp_med_uv >= min_amp_uv)
            if is_strict:
                qc_tier = "strict_lbl1"
            elif include_rp_tier and is_rp_amp35:
                qc_tier = "rp_pass_amp35"
            else:
                continue

            if float(m_row.get("firing_rate", 0.0)) < float(qc_cfg["min_firing_rate_hz"]):
                continue
            if cid not in spike_map:
                continue
            s0, s1 = spike_map[cid]
            st = np.sort(sp_t_sorted[s0:s1])
            if st.size < 10:
                continue

            wf_u = cl_wf[cid]
            wf_chs = cl_wf_ch[cid]
            valid_cols = [
                col
                for col, ch_i in enumerate(wf_chs)
                if 0 <= int(ch_i) < n_ch_tot and int(ch_i) not in dropped_chs
            ]
            if not valid_cols:
                continue
            wf_valid = wf_u[:, valid_cols]
            valid_ch_ids = [int(wf_chs[col]) for col in valid_cols]
            local_peak = (
                valid_ch_ids.index(peak_ch)
                if peak_ch in valid_ch_ids
                else int(np.argmax(np.ptp(wf_valid, axis=0)))
            )
            xy_valid = ch_xy[valid_ch_ids, :].astype(np.float64)

            wf_feats = extract_waveform_features(
                wf_valid,
                channel_y_um=xy_valid[:, 1],
                peak_ch_local_idx=local_peak,
                fs=float(wf_cfg["sample_rate_hz"]),
                apply_butterworth=False,
                upsample=int(wf_cfg["upsample_factor"]),
                spread_frac=float(wf_cfg["spread_amplitude_frac"]),
                include_raw_comparison=False,
            )
            # Filter axonal positive spikes strictly before NEMO encoding & CCG pair graph
            if wf_feats["wf_is_positive_spike"] != 0.0:
                continue

            patch, mask, log_amp, _ = canonicalize_2d_waveform_patch(
                wf_valid,
                xy_valid,
                local_peak,
                fs=float(wf_cfg["sample_rate_hz"]),
                apply_butterworth=False,
                n_vert_rows=n_rows,
                n_time_samples=n_ts,
                upsample=int(wf_cfg["upsample_factor"]),
            )
            acg_full = compute_full_3d_acg_tensor(st, n_rate_bins=n_rb)
            temp_feats = extract_temporal_features(st, session_duration_s=session_dur)

            spike_all[cid] = st
            if is_strict:
                spike_strict[cid] = st

            wf_patches.append(patch)
            wf_masks.append(mask)
            wf_log_amps.append(log_amp)
            acg3d_list.append(acg_full)

            row = {
                "unit_id": f"{eid}_{prefix}_{cid}",
                "probe_uid": f"{eid}_{prefix}",
                "cluster_id": cid,
                "eid": eid,
                "probe_prefix": prefix,
                "subject": subject,
                "genotype": genotype,
                "structure_acronym": acronym,
                "layer": extract_layer_from_acronym(acronym),
                "is_visual_cortex": bool(is_visual_cortex_acronym(acronym)),
                "is_frontal_cortex": bool(is_frontal_cortex_acronym(acronym)),
                "is_prefrontal_mos": bool(is_prefrontal_mos_acronym(acronym)),
                "frontal_subregion": classify_frontal_subregion(acronym),
                "peak_channel": peak_ch,
                "probe_y_um": float(ch_xy[peak_ch, 1]),
                "ibl_label": lbl_val,
                "ibl_qc_tier": qc_tier,
                "ibl_amp_median_uv": amp_med_uv,
                "ibl_sliding_rp": sliding_rp,
            }
            row.update(wf_feats)
            row.update(temp_feats)
            rows.append(row)

        if not rows:
            continue

        df_p = pd.DataFrame(rows)
        df_p["normalized_cortical_depth"] = compute_ccf_layer_anchored_depth(
            ch_acronyms,
            ch_xy[:, 1],
            df_p["structure_acronym"].to_numpy(),
            df_p["probe_y_um"].to_numpy(),
            dorsal_is_larger=True,
        )

        # Encode via frozen NEMO -> transform via frozen INLP k=4 -> predict via locked WT heads
        wfp_t = torch.from_numpy(np.stack(wf_patches, axis=0).astype(np.float32))
        wfm_t = torch.from_numpy(np.stack(wf_masks, axis=0).astype(np.float32))
        amp_z = ((np.array(wf_log_amps, dtype=np.float32) - amp_mean) / max(amp_std, 1e-6)).astype(np.float32)
        acg_2ch_t = torch.from_numpy(format_acg_channels(np.stack(acg3d_list, axis=0).astype(np.float32)))
        with torch.no_grad():
            ew = nemo_model.wf_encoder.encode(wfp_t, wfm_t, torch.from_numpy(amp_z)).cpu().numpy()
            ea = nemo_model.acg_encoder.encode(acg_2ch_t).cpu().numpy()
        ew_inlp = proj_wf.transform(ew)
        ea_inlp = proj_acg.transform(ea)

        df_emb = pd.concat(
            [
                df_p,
                pd.DataFrame(ew_inlp, columns=wf_cols),
                pd.DataFrame(ea_inlp, columns=acg_cols),
            ],
            axis=1,
        )
        df_emb["wf_log_amp_z"] = amp_z

        p_mm = mm_model.predict_proba(df_emb)
        p_wf = wf_model.predict_proba(df_emb)
        df_p["pred_mm_raw"] = [CLASSES[i] for i in np.argmax(p_mm, axis=1)]
        df_p["maxprob_mm_raw"] = np.max(p_mm, axis=1)
        df_p["pred_wf_raw"] = [CLASSES[i] for i in np.argmax(p_wf, axis=1)]
        df_p["maxprob_wf_raw"] = np.max(p_wf, axis=1)
        for ci, cls in enumerate(CLASSES):
            df_p[f"prob_mm_raw_{cls}"] = p_mm[:, ci]
            df_p[f"prob_wf_raw_{cls}"] = p_wf[:, ci]

        # Probe-level CCGs + synaptic edge graph (strict and all single)
        ccg_strict = analyze_session_ccgs(spike_strict, cfg_ccg=cfg["ccg"], return_edges=False)
        ccg_all, edges_all = analyze_session_ccgs(spike_all, cfg_ccg=cfg["ccg"], return_edges=True)

        ccg_strict_df = pd.DataFrame.from_dict(ccg_strict, orient="index")
        ccg_all_s = pd.Series({k: v["ccg_label"] for k, v in ccg_all.items()}, name="ccg_label_all_single")
        ccg_all_exc_z = pd.Series({k: v["max_exc_z"] for k, v in ccg_all.items()}, name="max_exc_z_all_single")
        ccg_all_inh_z = pd.Series({k: v["min_inh_z"] for k, v in ccg_all.items()}, name="min_inh_z_all_single")

        if not ccg_strict_df.empty:
            df_p = df_p.set_index("cluster_id").join(ccg_strict_df).join([ccg_all_s, ccg_all_exc_z, ccg_all_inh_z]).reset_index()
        else:
            df_p = df_p.set_index("cluster_id").join([ccg_all_s, ccg_all_exc_z, ccg_all_inh_z]).reset_index()
            df_p["ccg_label"] = "NONE"
            df_p["n_exc_targets"] = 0
            df_p["n_inh_targets"] = 0
            df_p["max_exc_z"] = 0.0
            df_p["min_inh_z"] = 0.0
        df_p["ccg_label"] = df_p["ccg_label"].fillna("NONE")
        df_p["ccg_label_all_single"] = df_p["ccg_label_all_single"].fillna("NONE")

        # Map unit predictions onto edges
        pred_mm_map = dict(zip(df_p["cluster_id"], df_p["pred_mm_raw"]))
        pred_wf_map = dict(zip(df_p["cluster_id"], df_p["pred_wf_raw"]))
        reg_map = dict(zip(df_p["cluster_id"], np.where(df_p["is_visual_cortex"], "Visual", np.where(df_p["is_frontal_cortex"], "Frontal", "Other"))))
        subreg_map = dict(zip(df_p["cluster_id"], df_p["frontal_subregion"]))
        tier_map = dict(zip(df_p["cluster_id"], df_p["ibl_qc_tier"]))
        for ed in edges_all:
            pre_c = int(ed["pre_unit"])
            post_c = int(ed["post_unit"])
            all_edge_rows.append(
                {
                    "eid": eid,
                    "probe_uid": f"{eid}_{prefix}",
                    "subject": subject,
                    "genotype": genotype,
                    "pre_cluster_id": pre_c,
                    "post_cluster_id": post_c,
                    "pre_unit_id": f"{eid}_{prefix}_{pre_c}",
                    "post_unit_id": f"{eid}_{prefix}_{post_c}",
                    "pre_region": reg_map.get(pre_c, "Other"),
                    "post_region": reg_map.get(post_c, "Other"),
                    "pre_frontal_subregion": subreg_map.get(pre_c, "Other"),
                    "pre_tier": tier_map.get(pre_c, "unknown"),
                    "post_tier": tier_map.get(post_c, "unknown"),
                    "pre_mm_raw": pred_mm_map.get(pre_c, "UNK"),
                    "post_mm_raw": pred_mm_map.get(post_c, "UNK"),
                    "pre_wf_raw": pred_wf_map.get(pre_c, "UNK"),
                    "post_wf_raw": pred_wf_map.get(post_c, "UNK"),
                    "sign": ed["sign"],
                    "z_score": float(ed["z_score"]),
                    "p_value": float(ed["p_value"]),
                    "ratio": float(ed["ratio"]),
                }
            )

        # Pseudosession-calibrated trial prior encoding
        if eid not in trials_cache:
            tp = _get_trials_file(cache_dir, s_row, e_dsets)
            trials_cache[eid] = pd.read_parquet(tp) if tp is not None else None
        prior_map = compute_probe_prior_encoding(
            spike_all, trials_cache[eid], cfg_prior=prior_cfg, seed_offset=p_idx
        )
        prior_df = pd.DataFrame.from_dict(prior_map, orient="index")
        df_p = df_p.set_index("cluster_id").join(prior_df).reset_index()

        if (p_idx + 1) % 25 == 0 or (p_idx + 1) == len(ctx_ins):
            print(
                f"  Processed {p_idx + 1}/{len(ctx_ins)}: {genotype:8s} {subject} {eid[:8]} "
                f"-> {len(df_p)} units, {len(edges_all)} CCG edges"
            )
        all_unit_dfs.append(df_p)

    units_df = pd.concat(all_unit_dfs, ignore_index=True)
    edges_df = pd.DataFrame(all_edge_rows)
    units_path = derived_dir / cfg["paths"]["asd_units_file"]
    edges_path = derived_dir / cfg["paths"]["asd_ccg_edges_file"]
    units_df.to_parquet(units_path, index=False)
    edges_df.to_parquet(edges_path, index=False)
    print(f"Saved {len(units_df)} cortical units -> {units_path}")
    print(f"Saved {len(edges_df)} monosynaptic CCG edges -> {edges_path}")
    print("Genotype unit counts:", units_df["genotype"].value_counts().to_dict())
    print("Genotype mouse counts:", units_df.groupby("genotype")["subject"].nunique().to_dict())
    return units_path, edges_path
