"""Stage 2.5 side-controlled univariate & session-region population prior decoding."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from asd_celltype.data.ibl_asd_cohort import (
    _get_trials_file,
    _vectorized_r_and_pseudo,
    generate_ibl_pseudoblocks,
)
from asd_celltype.data.ibl_autism import _local_dataset_path, ensure_ibl_cache


def _safe_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    if not np.any(pos) or not np.any(neg):
        return float("nan")
    tpr = float(np.mean(y_pred[pos] == 1))
    tnr = float(np.mean(y_pred[neg] == 0))
    return 0.5 * (tpr + tnr)


def _residualize_fold_by_strata(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    Y_tr: np.ndarray,
    Y_te: np.ndarray,
    st_tr: np.ndarray,
    st_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Subtract train-fold stratum means (signed_contrast) without leaking test targets."""
    Xr_tr = X_tr.copy()
    Xr_te = X_te.copy()
    Yr_tr = Y_tr.copy()
    Yr_te = Y_te.copy()
    g_mu_x = np.mean(X_tr, axis=0)
    g_mu_y = np.mean(Y_tr, axis=0)
    for s_val in np.unique(np.concatenate([st_tr, st_te])):
        mtr = st_tr == s_val
        if np.any(mtr):
            mux = np.mean(X_tr[mtr], axis=0)
            muy = np.mean(Y_tr[mtr], axis=0)
        else:
            mux = g_mu_x
            muy = g_mu_y
        if np.any(mtr):
            Xr_tr[mtr] -= mux
            Yr_tr[mtr] -= muy
        mte = st_te == s_val
        if np.any(mte):
            Xr_te[mte] -= mux
            Yr_te[mte] -= muy
    return Xr_tr, Xr_te, Yr_tr, Yr_te


def decode_population_prior_with_nulls(
    X: np.ndarray,
    y_obs: np.ndarray,
    Y_pseudo: np.ndarray,
    strata: np.ndarray | None = None,
    n_folds: int = 5,
    alpha: float | None = None,
    compute_unit_axes: bool = False,
) -> dict[str, Any]:
    """5-fold stratified Ridge population decoding of obs + pseudosessions in one vectorized solve.

    Parameters
    ----------
    X : (T, U) trial firing rates (Hz)
    y_obs : (T,) float {0.0, 1.0} real block prior
    Y_pseudo : (T, P) float {0.0, 1.0} pseudosession schedules
    strata : optional (T,) integer stratum codes (e.g., signed_contrast bins) residualized per fold
    """
    n_t, n_u = X.shape
    n_p = Y_pseudo.shape[1]
    if n_u < 1 or n_t < max(20, n_folds * 4):
        return {}
    n0 = int(np.sum(y_obs == 0))
    n1 = int(np.sum(y_obs == 1))
    if min(n0, n1) < n_folds:
        return {}

    Y_all = np.column_stack([y_obs.astype(np.float64), Y_pseudo.astype(np.float64)])  # (T, 1+P)
    Y_eval = np.empty_like(Y_all)
    Y_hat = np.empty_like(Y_all)

    reg_alpha = float(alpha) if alpha is not None else max(10.0, float(n_u))
    eye_u = reg_alpha * np.eye(n_u, dtype=np.float64)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=False)
    unit_contrib = np.zeros((n_t, n_u, 1 + n_p), dtype=np.float32) if compute_unit_axes else None

    for tr_idx, te_idx in skf.split(X, y_obs.astype(int)):
        X_tr, X_te = X[tr_idx], X[te_idx]
        Y_tr, Y_te = Y_all[tr_idx], Y_all[te_idx]

        if strata is not None:
            X_tr, X_te, Y_tr, Y_te = _residualize_fold_by_strata(
                X_tr, X_te, Y_tr, Y_te, strata[tr_idx], strata[te_idx]
            )
        else:
            mx = np.mean(X_tr, axis=0)
            my = np.mean(Y_tr, axis=0)
            X_tr = X_tr - mx
            X_te = X_te - mx
            Y_tr = Y_tr - my
            Y_te = Y_te - my

        sd = np.std(X_tr, axis=0)
        keep = sd > 1e-12
        inv_sd = np.where(keep, 1.0 / np.maximum(sd, 1e-12), 0.0)
        X_tr_z = X_tr * inv_sd
        X_te_z = X_te * inv_sd

        A = X_tr_z.T @ X_tr_z + eye_u
        B = X_tr_z.T @ Y_tr
        W = np.linalg.solve(A, B)  # (U, 1+P)
        Y_hat[te_idx] = X_te_z @ W
        Y_eval[te_idx] = Y_te

        if unit_contrib is not None:
            w_norm = W / np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-12)
            # (len_te, U, 1+P) float32 projection along unit's prior axis
            unit_contrib[te_idx] = (X_te_z[:, :, None] * w_norm[None, :, :]).astype(np.float32)

    # Vectorized Pearson r_oof across 1+P schedules
    yh_c = Y_hat - np.mean(Y_hat, axis=0, keepdims=True)
    ye_c = Y_eval - np.mean(Y_eval, axis=0, keepdims=True)
    yh_n = np.sqrt(np.sum(yh_c * yh_c, axis=0))
    ye_n = np.sqrt(np.sum(ye_c * ye_c, axis=0))
    valid_sched = (yh_n > 1e-12) & (ye_n > 1e-12)
    r_all = np.where(
        valid_sched,
        np.sum(yh_c * ye_c, axis=0) / np.maximum(yh_n * ye_n, 1e-12),
        np.nan,
    )

    # Balanced accuracy against positive target (Y_eval > 0 for side_ctrl or y > 0.5)
    y_bin = (Y_eval > 0.0).astype(int) if strata is not None else (Y_all > 0.5).astype(int)
    p_bin = (Y_hat > 0.0).astype(int)
    bacc_all = np.array(
        [_safe_balanced_accuracy(y_bin[:, j], p_bin[:, j]) for j in range(1 + n_p)],
        dtype=np.float64,
    )

    obs_r = float(r_all[0])
    pseudo_r = r_all[1:][np.isfinite(r_all[1:])]
    obs_bacc = float(bacc_all[0])
    pseudo_bacc = bacc_all[1:][np.isfinite(bacc_all[1:])]

    if not np.isfinite(obs_r) or pseudo_r.size < 10:
        return {}

    delta_r = float(obs_r - np.mean(pseudo_r))
    z_r = float(delta_r / max(float(np.std(pseudo_r)), 1e-6))
    p_r = float((1.0 + np.sum(pseudo_r >= obs_r)) / (pseudo_r.size + 1.0))

    delta_bacc = float(obs_bacc - np.mean(pseudo_bacc)) if pseudo_bacc.size >= 10 else np.nan
    z_bacc = (
        float(delta_bacc / max(float(np.std(pseudo_bacc)), 1e-6))
        if np.isfinite(delta_bacc)
        else np.nan
    )
    p_bacc = (
        float((1.0 + np.sum(pseudo_bacc >= obs_bacc)) / (pseudo_bacc.size + 1.0))
        if np.isfinite(obs_bacc) and pseudo_bacc.size >= 10
        else np.nan
    )

    out: dict[str, Any] = {
        "n_trials": int(n_t),
        "n_units": int(n_u),
        "obs_r": obs_r,
        "pseudo_mean_r": float(np.mean(pseudo_r)),
        "delta_r": delta_r,
        "z_r": z_r,
        "p_pseudo_r": p_r,
        "sig_r": float(p_r < 0.05),
        "obs_bacc": obs_bacc,
        "pseudo_mean_bacc": float(np.mean(pseudo_bacc)) if pseudo_bacc.size else np.nan,
        "delta_bacc": delta_bacc,
        "z_bacc": z_bacc,
        "p_pseudo_bacc": p_bacc,
        "pseudo_r_vec": r_all[1:].copy(),
        "pseudo_bacc_vec": bacc_all[1:].copy(),
    }

    if unit_contrib is not None:
        # Correlation of each unit's axis projection (T, U, 1+P) with Y_eval (T, 1+P)
        uc = unit_contrib.astype(np.float64)
        uc -= np.mean(uc, axis=0, keepdims=True)
        uc_n = np.sqrt(np.sum(uc * uc, axis=0))  # (U, 1+P)
        ye_f = ye_c[:, None, :]  # (T, 1, 1+P)
        num = np.sum(uc * ye_f, axis=0)  # (U, 1+P)
        den = uc_n * ye_n[None, :]
        unit_r = np.where((uc_n > 1e-12) & (ye_n[None, :] > 1e-12), num / np.maximum(den, 1e-12), np.nan)

        obs_ur = unit_r[:, 0]
        p_ur = unit_r[:, 1:]
        valid_cnt = np.sum(np.isfinite(p_ur), axis=1)
        has_valid = (valid_cnt >= 10) & np.isfinite(obs_ur)
        p_ur_safe = np.where(has_valid[:, None], p_ur, 0.0)
        p_mu = np.full(n_u, np.nan)
        p_sd = np.full(n_u, np.nan)
        for ui in range(n_u):
            if has_valid[ui]:
                vals = p_ur_safe[ui, np.isfinite(p_ur[ui])]
                p_mu[ui] = float(np.mean(vals))
                p_sd[ui] = max(float(np.std(vals)), 1e-6)
        u_delta = obs_ur - p_mu
        u_z = u_delta / p_sd
        exceed_cnt = np.sum(np.where(np.isfinite(p_ur), p_ur >= obs_ur[:, None], False), axis=1)
        u_p = np.where(has_valid, (1.0 + exceed_cnt) / (valid_cnt + 1.0), np.nan)

        out["unit_axis"] = {
            "obs_r": np.where(has_valid, obs_ur, np.nan),
            "delta_r": np.where(has_valid, u_delta, np.nan),
            "z_pseudo": np.where(has_valid, u_z, np.nan),
            "p_pseudo": np.where(has_valid, u_p, np.nan),
        }

    return out


def _univariate_prior_metrics(
    rates_ut: np.ndarray,
    obs_08: np.ndarray,
    pseudo_08: np.ndarray,
    strata: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute signed obs_r, delta_r2, z_absr, z_r2_pseudo, and empirical p_pseudo."""
    X = rates_ut.astype(np.float64)
    Y = np.vstack([obs_08[None, :], pseudo_08.T]).astype(np.float64)  # (1+P, T)
    if strata is not None:
        X = X.copy()
        Y = Y.copy()
        for s_val in np.unique(strata):
            ms = strata == s_val
            if np.sum(ms) >= 2:
                X[:, ms] -= np.mean(X[:, ms], axis=1, keepdims=True)
                Y[:, ms] -= np.mean(Y[:, ms], axis=1, keepdims=True)
            else:
                # Single-trial stratum cannot carry within-stratum contrast; zero out safely
                X[:, ms] = 0.0
                Y[:, ms] = 0.0

    obs_r, obs_r2, z_r2, p_pseudo = _vectorized_r_and_pseudo(X, Y[0], Y[1:])

    xc = X - np.mean(X, axis=1, keepdims=True)
    x_norm = np.sqrt(np.sum(xc * xc, axis=1, keepdims=True))
    xn = np.where(x_norm > 1e-12, xc / np.maximum(x_norm, 1e-12), 0.0)
    yc = Y - np.mean(Y, axis=1, keepdims=True)
    y_norm = np.sqrt(np.sum(yc * yc, axis=1, keepdims=True))
    yn = np.where(y_norm > 1e-12, yc / np.maximum(y_norm, 1e-12), 0.0)

    corr = xn @ yn.T  # (U, 1+P)
    valid_p = y_norm[1:, 0] > 1e-12
    zero_u = x_norm[:, 0] <= 1e-12
    if np.sum(valid_p) >= 10:
        p_r2 = (corr[:, 1:] ** 2)[:, valid_p]
        delta_r2 = obs_r2 - np.mean(p_r2, axis=1)

        abs_obs = np.abs(corr[:, 0])
        p_abs = np.abs(corr[:, 1:])[:, valid_p]
        z_absr = (abs_obs - np.mean(p_abs, axis=1)) / np.maximum(np.std(p_abs, axis=1), 1e-6)
    else:
        delta_r2 = np.full(X.shape[0], np.nan)
        z_absr = np.full(X.shape[0], np.nan)

    delta_r2 = np.where(zero_u, np.nan, delta_r2)
    z_absr = np.where(zero_u, np.nan, z_absr)
    return obs_r, delta_r2, z_absr, z_r2, p_pseudo


def extract_stage2_5_prior_and_pop_decoding(
    cfg: dict[str, Any],
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract side-controlled univariate, population-decoding, & unit-axis prior metrics."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    u_out_path = derived_dir / cfg["paths"].get("stage2_5_units_file", "ibl_asd_stage2_5_units.parquet")
    pop_out_path = derived_dir / cfg["paths"].get("stage2_5_pop_file", "ibl_asd_stage2_5_pop_decoding.parquet")
    if u_out_path.exists() and pop_out_path.exists() and not force_recompute:
        return pd.read_parquet(u_out_path), pd.read_parquet(pop_out_path)

    df_units = pd.read_parquet(derived_dir / cfg["paths"]["asd_units_file"]).copy()
    cache_dir = Path(cfg["paths"]["ibl_cache_dir"])
    sessions, datasets = ensure_ibl_cache(cache_dir)

    prior_cfg = cfg["prior_encoding"]
    pre_w0, pre_w1 = [float(x) for x in prior_cfg.get("prestim_window_s", [-0.4, 0.0])]
    st_w0, st_w1 = [float(x) for x in prior_cfg.get("stim_window_s", [0.0, 0.2])]
    pre_dur = max(pre_w1 - pre_w0, 1e-6)
    st_dur = max(st_w1 - st_w0, 1e-6)
    n_pseudo = int(prior_cfg.get("n_pseudosessions", 200))
    min_side = int(prior_cfg.get("min_trials_per_block_side", 30))
    min_zero_side = int(prior_cfg.get("min_zero_contrast_per_side", 10))
    base_seed = int(prior_cfg.get("seed", 42))
    n_sub = int(prior_cfg.get("n_matched_subsamples", 20))
    min_all_u = int(prior_cfg.get("min_all_pop_units", 5))
    min_inh_u = int(prior_cfg.get("min_inh_pop_units", 2))
    min_axis_u = int(prior_cfg.get("min_axis_pop_units", 8))

    # Pre-initialize new unit columns
    new_cols = [
        "s25_prestim_obs_r",
        "s25_prestim_delta_r2",
        "s25_prestim_z_absr",
        "s25_prestim_p_pseudo",
        "s25_zero_c_obs_r",
        "s25_zero_c_delta_r2",
        "s25_zero_c_z_absr",
        "s25_zero_c_p_pseudo",
        "s25_side_ctrl_obs_r",
        "s25_side_ctrl_delta_r2",
        "s25_side_ctrl_z_absr",
        "s25_side_ctrl_p_pseudo",
        "pop_axis_prestim_obs_r",
        "pop_axis_prestim_delta_r",
        "pop_axis_prestim_z_pseudo",
        "pop_axis_prestim_p_pseudo",
        "pop_axis_zero_c_obs_r",
        "pop_axis_zero_c_delta_r",
        "pop_axis_zero_c_z_pseudo",
        "pop_axis_zero_c_p_pseudo",
        "pop_axis_side_ctrl_obs_r",
        "pop_axis_side_ctrl_delta_r",
        "pop_axis_side_ctrl_z_pseudo",
        "pop_axis_side_ctrl_p_pseudo",
    ]
    for col in new_cols:
        df_units[col] = np.nan

    pop_rows: list[dict[str, Any]] = []
    all_eids = sorted(df_units["eid"].unique().tolist())

    for e_idx, eid in enumerate(all_eids):
        e_mask = df_units["eid"] == eid
        e_df = df_units[e_mask]
        s_row = sessions.loc[eid]
        e_dsets = datasets.loc[[eid]]
        tp = _get_trials_file(cache_dir, s_row, e_dsets)
        if tp is None or not Path(tp).exists():
            continue
        trials_df = pd.read_parquet(tp)
        if trials_df is None or trials_df.empty or "probabilityLeft" not in trials_df.columns:
            continue

        p_left = np.array(trials_df["probabilityLeft"], dtype=np.float64, copy=True)
        stim_on = np.array(trials_df["stimOn_times"], dtype=np.float64, copy=True)
        c_l = np.array(trials_df["contrastLeft"], dtype=np.float64, copy=True)
        c_r = np.array(trials_df["contrastRight"], dtype=np.float64, copy=True)
        both_nan = np.isnan(c_l) & np.isnan(c_r)
        signed_c = np.where(
            both_nan, np.nan, np.nan_to_num(c_r, nan=0.0) - np.nan_to_num(c_l, nan=0.0)
        )
        abs_c = np.where(both_nan, np.nan, np.fmax(np.nan_to_num(c_l, nan=0.0), np.nan_to_num(c_r, nan=0.0)))

        is_02 = np.isclose(p_left, 0.2, atol=0.02)
        is_08 = np.isclose(p_left, 0.8, atol=0.02)
        valid_b = np.isfinite(stim_on) & np.isfinite(signed_c) & (is_02 | is_08)
        n_02 = int(np.sum(valid_b & is_02))
        n_08 = int(np.sum(valid_b & is_08))
        if n_02 < min_side or n_08 < min_side:
            continue

        non_unb = np.where(~np.isclose(p_left, 0.5, atol=0.02))[0]
        unbiased_len = int(non_unb[0]) if non_unb.size > 0 else 90
        rng = np.random.default_rng(base_seed + e_idx * 37)
        pseudo_full = np.stack(
            [generate_ibl_pseudoblocks(len(p_left), unbiased_len=unbiased_len, rng=rng) for _ in range(n_pseudo)],
            axis=1,
        )  # (N_trials_total, P)

        stim_b = stim_on[valid_b]
        obs_b = is_08[valid_b].astype(np.float64)
        pseudo_b = (pseudo_full[valid_b, :] > 0.5).astype(np.float64)  # (T_b, P)
        sc_b = signed_c[valid_b]
        ac_b = abs_c[valid_b]
        # Discretize signed contrast cleanly into integer strata
        _, sc_strata = np.unique(np.round(sc_b, 6), return_inverse=True)

        zero_mask = ac_b == 0.0
        has_zero = (
            int(np.sum(zero_mask & (obs_b == 1.0))) >= min_zero_side
            and int(np.sum(zero_mask & (obs_b == 0.0))) >= min_zero_side
        )

        # Load spike counts (T_b, n_session_units) per probe in session
        n_eu = len(e_df)
        n_b = len(stim_b)
        pre_rates = np.zeros((n_eu, n_b), dtype=np.float64)
        stim_rates = np.zeros((n_eu, n_b), dtype=np.float64)
        pre_lo, pre_hi = stim_b + pre_w0, stim_b + pre_w1
        st_lo, st_hi = stim_b + st_w0, stim_b + st_w1

        row_positions = e_df.index.to_numpy()
        pos_lookup = {idx: pos for pos, idx in enumerate(row_positions)}

        for puid, p_grp in e_df.groupby("probe_uid"):
            prefix = str(puid)[len(eid) + 1 :]
            sp_t_path = _local_dataset_path(cache_dir, s_row, f"{prefix}/spikes.times.npy")
            sp_c_path = _local_dataset_path(cache_dir, s_row, f"{prefix}/spikes.clusters.npy")
            if not sp_t_path.exists() or not sp_c_path.exists():
                raise FileNotFoundError(f"Missing spike files for {puid}: {sp_t_path}")

            sp_t = np.load(sp_t_path).astype(np.float64)
            sp_c = np.load(sp_c_path).astype(np.int64)
            cids_need = p_grp["cluster_id"].astype(int).tolist()
            m_need = np.isin(sp_c, cids_need)
            sub_t, sub_c = sp_t[m_need], sp_c[m_need]
            ord_i = np.argsort(sub_c, kind="mergesort")
            sub_t, sub_c = sub_t[ord_i], sub_c[ord_i]
            uc, i0, cnts = np.unique(sub_c, return_index=True, return_counts=True)
            sp_map = {int(c): np.sort(sub_t[s0 : s0 + cn]) for c, s0, cn in zip(uc, i0, cnts)}

            for idx, r in p_grp.iterrows():
                st = sp_map[int(r["cluster_id"])]
                upos = pos_lookup[idx]
                pre_rates[upos] = (
                    np.searchsorted(st, pre_hi, side="left") - np.searchsorted(st, pre_lo, side="left")
                ) / pre_dur
                stim_rates[upos] = (
                    np.searchsorted(st, st_hi, side="left") - np.searchsorted(st, st_lo, side="left")
                ) / st_dur

        # 1. Univariate metrics for all units in session
        r_pre, dr2_pre, z_pre, _, p_pre = _univariate_prior_metrics(pre_rates, obs_b, pseudo_b, strata=None)
        df_units.loc[row_positions, "s25_prestim_obs_r"] = r_pre
        df_units.loc[row_positions, "s25_prestim_delta_r2"] = dr2_pre
        df_units.loc[row_positions, "s25_prestim_z_absr"] = z_pre
        df_units.loc[row_positions, "s25_prestim_p_pseudo"] = p_pre

        r_sc, dr2_sc, z_sc, _, p_sc = _univariate_prior_metrics(stim_rates, obs_b, pseudo_b, strata=sc_strata)
        df_units.loc[row_positions, "s25_side_ctrl_obs_r"] = r_sc
        df_units.loc[row_positions, "s25_side_ctrl_delta_r2"] = dr2_sc
        df_units.loc[row_positions, "s25_side_ctrl_z_absr"] = z_sc
        df_units.loc[row_positions, "s25_side_ctrl_p_pseudo"] = p_sc

        if has_zero:
            r_z, dr2_z, z_z, _, p_z = _univariate_prior_metrics(
                stim_rates[:, zero_mask], obs_b[zero_mask], pseudo_b[zero_mask, :], strata=None
            )
            df_units.loc[row_positions, "s25_zero_c_obs_r"] = r_z
            df_units.loc[row_positions, "s25_zero_c_delta_r2"] = dr2_z
            df_units.loc[row_positions, "s25_zero_c_z_absr"] = z_z
            df_units.loc[row_positions, "s25_zero_c_p_pseudo"] = p_z

        # 2. Session-region population decoding across ("Visual", "Frontal_All", "MOs", "ACA")
        subj = str(e_df["subject"].iloc[0])
        gen = str(e_df["genotype"].iloc[0])
        reg_masks = {
            "Visual": (e_df["is_visual_cortex"] == True).to_numpy(),
            "Frontal_All": (e_df["is_frontal_cortex"] == True).to_numpy(),
            "MOs": (e_df["frontal_subregion"] == "MOs").to_numpy(),
            "ACA": (e_df["frontal_subregion"] == "ACA").to_numpy(),
        }
        cond_defs = [("prestim", pre_rates.T, obs_b, pseudo_b, None)]
        cond_defs.append(("stim_side_ctrl", stim_rates.T, obs_b, pseudo_b, sc_strata))
        if has_zero:
            cond_defs.append(
                ("zero_contrast", stim_rates[:, zero_mask].T, obs_b[zero_mask], pseudo_b[zero_mask, :], None)
            )

        for reg_name, r_mask in reg_masks.items():
            if int(np.sum(r_mask)) < min_all_u:
                continue
            r_local_idx = np.where(r_mask)[0]
            reg_df = e_df.iloc[r_local_idx]
            n_probes_reg = int(reg_df["probe_uid"].nunique())

            for label_src, pred_col in [("mm_raw", "pred_mm_raw"), ("wf_raw", "pred_wf_raw")]:
                preds = reg_df[pred_col].to_numpy()
                exc_idx = r_local_idx[preds == "EXC"]
                inh_idx = r_local_idx[np.isin(preds, ["PV", "SST", "VIP"])]

                subsets = [("ALL", r_local_idx)]
                if len(exc_idx) >= min_all_u:
                    subsets.append(("EXC", exc_idx))
                if len(inh_idx) >= min_inh_u:
                    subsets.append(("INH", inh_idx))

                for cond_name, X_full, y_c, Yp_c, st_c in cond_defs:
                    # Run subsets and store INH result for matched EXC difference
                    inh_res_cache: dict[str, Any] | None = None
                    exc_m_res_cache: dict[str, Any] | None = None

                    for sub_name, u_idx_arr in subsets:
                        want_axis = (
                            label_src == "mm_raw"
                            and reg_name in ("Visual", "Frontal_All")
                            and sub_name == "ALL"
                            and len(u_idx_arr) >= min_axis_u
                        )
                        dec = decode_population_prior_with_nulls(
                            X_full[:, u_idx_arr],
                            y_c,
                            Yp_c,
                            strata=st_c,
                            n_folds=5,
                            compute_unit_axes=want_axis,
                        )
                        if not dec:
                            continue

                        if sub_name == "INH":
                            inh_res_cache = dec

                        if want_axis and "unit_axis" in dec:
                            ua = dec["unit_axis"]
                            axis_tag = {"prestim": "prestim", "zero_contrast": "zero_c", "stim_side_ctrl": "side_ctrl"}[cond_name]
                            g_idx = row_positions[u_idx_arr]
                            df_units.loc[g_idx, f"pop_axis_{axis_tag}_obs_r"] = ua["obs_r"]
                            df_units.loc[g_idx, f"pop_axis_{axis_tag}_delta_r"] = ua["delta_r"]
                            df_units.loc[g_idx, f"pop_axis_{axis_tag}_z_pseudo"] = ua["z_pseudo"]
                            df_units.loc[g_idx, f"pop_axis_{axis_tag}_p_pseudo"] = ua["p_pseudo"]

                        pop_rows.append(
                            {
                                "session_region_uid": f"{eid}_{reg_name}",
                                "probe_uid": f"{eid}_{reg_name}",
                                "eid": eid,
                                "subject": subj,
                                "genotype": gen,
                                "region": reg_name,
                                "label_source": label_src,
                                "subset": sub_name,
                                "condition": cond_name,
                                "n_probes_in_reg": n_probes_reg,
                                "n_all_units": int(len(r_local_idx)),
                                "n_exc_units": int(len(exc_idx)),
                                "n_inh_units": int(len(inh_idx)),
                                "n_trials": dec["n_trials"],
                                "n_units": dec["n_units"],
                                "obs_r": dec["obs_r"],
                                "pseudo_mean_r": dec["pseudo_mean_r"],
                                "delta_r": dec["delta_r"],
                                "z_r": dec["z_r"],
                                "p_pseudo_r": dec["p_pseudo_r"],
                                "sig_r": dec["sig_r"],
                                "obs_bacc": dec["obs_bacc"],
                                "pseudo_mean_bacc": dec["pseudo_mean_bacc"],
                                "delta_bacc": dec["delta_bacc"],
                                "z_bacc": dec["z_bacc"],
                                "p_pseudo_bacc": dec["p_pseudo_bacc"],
                                "inh_minus_exc_matched_delta_r": np.nan,
                                "inh_minus_exc_matched_z_r": np.nan,
                            }
                        )

                    # Matched-unit-count EXC subsampling whenever n_inh >= min_inh_u and n_exc >= n_inh
                    if len(inh_idx) >= min_inh_u and len(exc_idx) >= len(inh_idx):
                        n_k = len(inh_idx)
                        n_draws = 1 if len(exc_idx) == n_k else n_sub
                        rng_m = np.random.default_rng(base_seed + e_idx * 101 + (0 if label_src == "mm_raw" else 7))
                        obs_rs, p_r_vecs, obs_baccs, p_b_vecs = [], [], [], []
                        for _ in range(n_draws):
                            pick = exc_idx if len(exc_idx) == n_k else rng_m.choice(exc_idx, size=n_k, replace=False)
                            d_sub = decode_population_prior_with_nulls(
                                X_full[:, pick], y_c, Yp_c, strata=st_c, n_folds=5
                            )
                            if d_sub:
                                obs_rs.append(d_sub["obs_r"])
                                p_r_vecs.append(d_sub["pseudo_r_vec"])
                                obs_baccs.append(d_sub["obs_bacc"])
                                p_b_vecs.append(d_sub["pseudo_bacc_vec"])
                        if obs_rs:
                            mean_obs_r = float(np.mean(obs_rs))
                            mean_p_vec = np.nanmean(np.stack(p_r_vecs, axis=0), axis=0)
                            valid_pv = mean_p_vec[np.isfinite(mean_p_vec)]
                            if valid_pv.size >= 10:
                                m_delta_r = float(mean_obs_r - np.mean(valid_pv))
                                m_z_r = float(m_delta_r / max(float(np.std(valid_pv)), 1e-6))
                                m_p_r = float((1.0 + np.sum(valid_pv >= mean_obs_r)) / (valid_pv.size + 1.0))
                                mean_obs_b = float(np.nanmean(obs_baccs))
                                mean_pb_vec = np.nanmean(np.stack(p_b_vecs, axis=0), axis=0)
                                valid_pb = mean_pb_vec[np.isfinite(mean_pb_vec)]
                                m_delta_b = float(mean_obs_b - np.mean(valid_pb)) if valid_pb.size >= 10 else np.nan
                                m_z_b = (
                                    float(m_delta_b / max(float(np.std(valid_pb)), 1e-6))
                                    if np.isfinite(m_delta_b)
                                    else np.nan
                                )
                                m_p_b = (
                                    float((1.0 + np.sum(valid_pb >= mean_obs_b)) / (valid_pb.size + 1.0))
                                    if np.isfinite(mean_obs_b) and valid_pb.size >= 10
                                    else np.nan
                                )
                                exc_m_res_cache = {"delta_r": m_delta_r, "z_r": m_z_r}
                                pop_rows.append(
                                    {
                                        "session_region_uid": f"{eid}_{reg_name}",
                                        "probe_uid": f"{eid}_{reg_name}",
                                        "eid": eid,
                                        "subject": subj,
                                        "genotype": gen,
                                        "region": reg_name,
                                        "label_source": label_src,
                                        "subset": "EXC_matched",
                                        "condition": cond_name,
                                        "n_probes_in_reg": n_probes_reg,
                                        "n_all_units": int(len(r_local_idx)),
                                        "n_exc_units": int(len(exc_idx)),
                                        "n_inh_units": int(len(inh_idx)),
                                        "n_trials": int(len(y_c)),
                                        "n_units": int(n_k),
                                        "obs_r": mean_obs_r,
                                        "pseudo_mean_r": float(np.mean(valid_pv)),
                                        "delta_r": m_delta_r,
                                        "z_r": m_z_r,
                                        "p_pseudo_r": m_p_r,
                                        "sig_r": float(m_p_r < 0.05),
                                        "obs_bacc": mean_obs_b,
                                        "pseudo_mean_bacc": float(np.mean(valid_pb)) if valid_pb.size else np.nan,
                                        "delta_bacc": m_delta_b,
                                        "z_bacc": m_z_b,
                                        "p_pseudo_bacc": m_p_b,
                                        "inh_minus_exc_matched_delta_r": (
                                            inh_res_cache["delta_r"] - m_delta_r if inh_res_cache else np.nan
                                        ),
                                        "inh_minus_exc_matched_z_r": (
                                            inh_res_cache["z_r"] - m_z_r if inh_res_cache else np.nan
                                        ),
                                    }
                                )
                                # Also backfill paired contrast onto INH row
                                if inh_res_cache is not None:
                                    for pr in reversed(pop_rows):
                                        if (
                                            pr["eid"] == eid
                                            and pr["region"] == reg_name
                                            and pr["label_source"] == label_src
                                            and pr["condition"] == cond_name
                                            and pr["subset"] == "INH"
                                        ):
                                            pr["inh_minus_exc_matched_delta_r"] = (
                                                inh_res_cache["delta_r"] - exc_m_res_cache["delta_r"]
                                            )
                                            pr["inh_minus_exc_matched_z_r"] = (
                                                inh_res_cache["z_r"] - exc_m_res_cache["z_r"]
                                            )
                                            break

        if (e_idx + 1) % 30 == 0 or (e_idx + 1) == len(all_eids):
            print(f"  Stage 2.5 prior & pop decoding: {e_idx + 1}/{len(all_eids)} sessions")

    # Note zero_contrast condition name normalization for unit axis column names
    # Notice cond_name in loop was "zero_contrast", matching f"pop_axis_{cond_name}_*" cleanly!
    pop_df = pd.DataFrame(pop_rows)
    df_units.to_parquet(u_out_path, index=False)
    pop_df.to_parquet(pop_out_path, index=False)
    print(f"Saved Stage 2.5 unit dataset ({len(df_units)}) -> {u_out_path}")
    print(f"Saved Stage 2.5 population decoding ({len(pop_df)} rows) -> {pop_out_path}")
    return df_units, pop_df
