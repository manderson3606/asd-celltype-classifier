"""Stage 2.6 continuous subjective-prior population decoder, unit-axis projection, & extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from asd_celltype.data.ibl_asd_cohort import _get_trials_file, generate_ibl_pseudoblocks
from asd_celltype.data.ibl_autism import _local_dataset_path, ensure_ibl_cache
from asd_celltype.validation.stage2_5_prior import _residualize_fold_by_strata
from asd_celltype.validation.stage2_6_behavioral_prior import (
    compute_session_subjective_prior,
    fit_mouse_behavioral_model,
    prepare_session_trial_arrays,
    simulate_behavioral_pseudosessions,
)


def decode_continuous_prior_with_nulls(
    X: np.ndarray,
    y_obs: np.ndarray,
    Y_pseudo: np.ndarray,
    strata: np.ndarray | None = None,
    n_folds: int = 5,
    alpha: float | None = None,
    compute_unit_axes: bool = False,
) -> dict[str, Any]:
    """Deterministic 5-fold interleaved Ridge decoder on continuous subjective prior + 200 simulated nulls."""
    n_t, n_u = X.shape
    n_p = Y_pseudo.shape[1]
    if n_u < 1 or n_t < max(25, n_folds * 5):
        return {}
    if float(np.std(y_obs)) <= 1e-8:
        return {}

    Y_all = np.column_stack([y_obs.astype(np.float64), Y_pseudo.astype(np.float64)])
    Y_eval = np.empty_like(Y_all)
    Y_hat = np.empty_like(Y_all)

    reg_alpha = float(alpha) if alpha is not None else max(10.0, float(n_u))
    eye_u = reg_alpha * np.eye(n_u, dtype=np.float64)
    folds = np.arange(n_t) % n_folds
    unit_contrib = np.zeros((n_t, n_u, 1 + n_p), dtype=np.float32) if compute_unit_axes else None

    for k in range(n_folds):
        te_mask = folds == k
        tr_mask = ~te_mask
        X_tr, X_te = X[tr_mask], X[te_mask]
        Y_tr, Y_te = Y_all[tr_mask], Y_all[te_mask]

        if strata is not None:
            X_tr, X_te, Y_tr, Y_te = _residualize_fold_by_strata(
                X_tr, X_te, Y_tr, Y_te, strata[tr_mask], strata[te_mask]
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
        W = np.linalg.solve(A, B)
        Y_hat[te_mask] = X_te_z @ W
        Y_eval[te_mask] = Y_te

        if unit_contrib is not None:
            w_norm = W / np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-12)
            unit_contrib[te_mask] = (X_te_z[:, :, None] * w_norm[None, :, :]).astype(np.float32)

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

    mse = np.mean((Y_eval - Y_hat) ** 2, axis=0)
    var_y = np.var(Y_eval, axis=0)
    r2_all = np.where(var_y > 1e-12, 1.0 - mse / np.maximum(var_y, 1e-12), np.nan)

    obs_r = float(r_all[0])
    pseudo_r = r_all[1:][np.isfinite(r_all[1:])]
    if not np.isfinite(obs_r) or pseudo_r.size < 10:
        return {}

    delta_r = float(obs_r - np.mean(pseudo_r))
    z_r = float(delta_r / max(float(np.std(pseudo_r)), 1e-6))
    p_r = float((1.0 + np.sum(pseudo_r >= obs_r)) / (pseudo_r.size + 1.0))

    obs_r2 = float(r2_all[0])
    pseudo_r2 = r2_all[1:][np.isfinite(r2_all[1:])]
    delta_r2 = float(obs_r2 - np.mean(pseudo_r2)) if pseudo_r2.size >= 10 else np.nan

    out: dict[str, Any] = {
        "n_trials": int(n_t),
        "n_units": int(n_u),
        "obs_r": obs_r,
        "pseudo_mean_r": float(np.mean(pseudo_r)),
        "delta_r": delta_r,
        "z_r": z_r,
        "p_pseudo_r": p_r,
        "sig_r": float(p_r < 0.05),
        "obs_r2_cv": obs_r2,
        "delta_r2_cv": delta_r2,
        "pseudo_r_vec": r_all[1:].copy(),
    }

    if unit_contrib is not None:
        uc = unit_contrib.astype(np.float64)
        uc -= np.mean(uc, axis=0, keepdims=True)
        uc_n = np.sqrt(np.sum(uc * uc, axis=0))
        ye_f = ye_c[:, None, :]
        num = np.sum(uc * ye_f, axis=0)
        den = uc_n * ye_n[None, :]
        unit_r = np.where((uc_n > 1e-12) & (ye_n[None, :] > 1e-12), num / np.maximum(den, 1e-12), np.nan)

        obs_ur = unit_r[:, 0]
        p_ur = unit_r[:, 1:]
        valid_cnt = np.sum(np.isfinite(p_ur), axis=1)
        has_valid = (valid_cnt >= 10) & np.isfinite(obs_ur)
        p_mu = np.full(n_u, np.nan)
        p_sd = np.full(n_u, np.nan)
        for ui in range(n_u):
            if has_valid[ui]:
                vals = p_ur[ui, np.isfinite(p_ur[ui])]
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


def extract_stage2_6_subjective_prior_decoding(
    cfg: dict[str, Any],
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit per-mouse causal prior kernels & run Stage 2.6 population decoding across cached mice."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    beh_out_path = derived_dir / cfg["paths"].get("stage2_6_beh_file", "ibl_asd_stage2_6_behavior.parquet")
    u_out_path = derived_dir / cfg["paths"].get("stage2_6_units_file", "ibl_asd_stage2_6_units.parquet")
    pop_out_path = derived_dir / cfg["paths"].get("stage2_6_pop_file", "ibl_asd_stage2_6_pop_decoding.parquet")

    if beh_out_path.exists() and u_out_path.exists() and pop_out_path.exists() and not force_recompute:
        return pd.read_parquet(beh_out_path), pd.read_parquet(u_out_path), pd.read_parquet(pop_out_path)

    df_units = pd.read_parquet(derived_dir / cfg["paths"]["asd_units_file"]).copy()
    cache_dir = Path(cfg["paths"]["ibl_cache_dir"])
    sessions, datasets = ensure_ibl_cache(cache_dir)

    p_cfg = cfg["prior_encoding"]
    pre_w0, pre_w1 = [float(x) for x in p_cfg.get("prestim_window_s", [-0.4, 0.0])]
    st_w0, st_w1 = [float(x) for x in p_cfg.get("stim_window_s", [0.0, 0.2])]
    pre_dur = max(pre_w1 - pre_w0, 1e-6)
    st_dur = max(st_w1 - st_w0, 1e-6)
    n_pseudo = int(p_cfg.get("n_pseudosessions", 200))
    min_trials = int(p_cfg.get("min_trials_for_decoding", 100))
    min_zero = int(p_cfg.get("min_zero_contrast_trials", 30))
    n_sub = int(p_cfg.get("n_matched_subsamples", 20))
    min_all_u = int(p_cfg.get("min_all_pop_units", 5))
    min_inh_u = int(p_cfg.get("min_inh_pop_units", 2))
    min_axis_u = int(p_cfg.get("min_axis_pop_units", 8))
    base_seed = int(p_cfg.get("seed", 42))

    # 1. Load cached trials for every session & fit per-mouse action & stim behavioral models
    all_eids = sorted(df_units["eid"].unique().tolist())
    trials_by_eid: dict[str, pd.DataFrame] = {}
    mouse_sessions: dict[str, list[pd.DataFrame]] = {}
    mouse_genotype: dict[str, str] = {}

    for eid in all_eids:
        s_row = sessions.loc[eid]
        e_dsets = datasets.loc[[eid]]
        tp = _get_trials_file(cache_dir, s_row, e_dsets)
        if tp is None or not Path(tp).exists():
            continue
        tdf = pd.read_parquet(tp)
        if tdf is None or tdf.empty or "probabilityLeft" not in tdf.columns or "choice" not in tdf.columns:
            continue
        trials_by_eid[eid] = tdf
        subj = str(df_units.loc[df_units["eid"] == eid, "subject"].iloc[0])
        gen = str(df_units.loc[df_units["eid"] == eid, "genotype"].iloc[0])
        mouse_genotype[subj] = gen
        mouse_sessions.setdefault(subj, []).append(tdf)

    beh_rows: list[dict[str, Any]] = []
    act_params_by_mouse: dict[str, dict[str, Any]] = {}
    stim_params_by_mouse: dict[str, dict[str, Any]] = {}
    for subj in sorted(mouse_sessions.keys()):
        pa = fit_mouse_behavioral_model(mouse_sessions[subj], kernel="action")
        ps = fit_mouse_behavioral_model(mouse_sessions[subj], kernel="stim")
        act_params_by_mouse[subj] = pa
        stim_params_by_mouse[subj] = ps
        beh_rows.append(
            {
                "subject": subj,
                "genotype": mouse_genotype[subj],
                "n_sessions": len(mouse_sessions[subj]),
                "n_choice_trials": pa["n_choice_trials"],
                "act_converged": pa["converged"],
                "act_alpha": pa["alpha"],
                "act_beta_0": pa["beta_0"],
                "act_beta_stim": pa["beta_stim"],
                "act_beta_prior": pa["beta_prior"],
                "act_gamma": pa["gamma"],
                "act_lapse_mean": 0.5 * (pa["lapse_l"] + pa["lapse_r"]),
                "act_delta_ll_per_trial": pa["delta_ll_per_trial"],
                "zero_c_bias_shift": pa["zero_c_bias_shift"],
                "stim_converged": ps["converged"],
                "stim_alpha": ps["alpha"],
                "stim_beta_prior": ps["beta_prior"],
                "stim_delta_ll_per_trial": ps["delta_ll_per_trial"],
            }
        )
    beh_df = pd.DataFrame(beh_rows)
    print(
        f"Fitted behavioral subjective-prior models for {len(beh_df)} mice | "
        f"WT mean delta_ll(act)={beh_df[beh_df['genotype']=='WT']['act_delta_ll_per_trial'].mean():+.4f}"
    )

    # 2. Initialize unit-axis columns
    for cond_tag in ("prestim_act", "prestim_stim", "side_ctrl_act"):
        for suf in ("obs_r", "delta_r", "z_pseudo", "p_pseudo"):
            df_units[f"subj_axis_{cond_tag}_{suf}"] = np.nan

    # 3. Single pass over sessions for simultaneous-probe population prior decoding
    pop_rows: list[dict[str, Any]] = []
    valid_eids = [eid for eid in all_eids if eid in trials_by_eid]

    for e_idx, eid in enumerate(valid_eids):
        tdf = trials_by_eid[eid]
        e_df = df_units[df_units["eid"] == eid]
        subj = str(e_df["subject"].iloc[0])
        gen = str(e_df["genotype"].iloc[0])
        pa = act_params_by_mouse[subj]
        ps = stim_params_by_mouse[subj]

        arrs = prepare_session_trial_arrays(tdf)
        pl = arrs["probabilityLeft"]
        stim_on = arrs["stimOn_times"]
        sc = arrs["signed_contrast"]
        abs_c = arrs["abs_contrast"]

        valid_t = np.isfinite(stim_on) & np.isfinite(sc)
        if int(np.sum(valid_t)) < min_trials:
            continue

        p_act_full = compute_session_subjective_prior(tdf, alpha=pa["alpha"], kernel="action")
        p_stim_full = compute_session_subjective_prior(tdf, alpha=ps["alpha"], kernel="stim")

        non_unb = np.where(~np.isclose(pl, 0.5, atol=0.02))[0]
        unb_len = int(non_unb[0]) if non_unb.size > 0 else 90
        rng = np.random.default_rng(base_seed + e_idx * 41)
        pseudo_pl = np.stack(
            [generate_ibl_pseudoblocks(len(tdf), unbiased_len=unb_len, rng=rng) for _ in range(n_pseudo)],
            axis=1,
        )
        Y_act_full = simulate_behavioral_pseudosessions(
            tdf, pa, pseudo_prob_left=pseudo_pl, kernel="action", seed=base_seed + e_idx * 43 + 1
        )
        Y_stim_full = simulate_behavioral_pseudosessions(
            tdf, ps, pseudo_prob_left=pseudo_pl, kernel="stim", seed=base_seed + e_idx * 43 + 2
        )

        stim_v = stim_on[valid_t]
        sc_v = sc[valid_t]
        ac_v = abs_c[valid_t]
        _, sc_strata = np.unique(np.round(sc_v, 6), return_inverse=True)

        y_act_v = p_act_full[valid_t]
        Y_act_v = Y_act_full[valid_t, :]
        y_stim_v = p_stim_full[valid_t]
        Y_stim_v = Y_stim_full[valid_t, :]

        zero_m = ac_v == 0.0
        has_zero = int(np.sum(zero_m)) >= min_zero and float(np.std(y_act_v[zero_m])) > 1e-6

        # Load trial spike rates once per probe in this session
        s_row = sessions.loc[eid]
        n_eu = len(e_df)
        n_v = len(stim_v)
        pre_rates = np.zeros((n_eu, n_v), dtype=np.float64)
        stim_rates = np.zeros((n_eu, n_v), dtype=np.float64)
        pre_lo, pre_hi = stim_v + pre_w0, stim_v + pre_w1
        st_lo, st_hi = stim_v + st_w0, stim_v + st_w1

        row_positions = e_df.index.to_numpy()
        pos_lookup = {idx: pos for pos, idx in enumerate(row_positions)}

        for puid, p_grp in e_df.groupby("probe_uid"):
            prefix = str(puid)[len(eid) + 1 :]
            sp_t_path = _local_dataset_path(cache_dir, s_row, f"{prefix}/spikes.times.npy")
            sp_c_path = _local_dataset_path(cache_dir, s_row, f"{prefix}/spikes.clusters.npy")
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

        reg_masks = {
            "Visual": (e_df["is_visual_cortex"] == True).to_numpy(),
            "Frontal": (e_df["is_frontal_cortex"] == True).to_numpy(),
            "MOs": (e_df["frontal_subregion"] == "MOs").to_numpy(),
            "ACA": (e_df["frontal_subregion"] == "ACA").to_numpy(),
        }
        cond_defs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, bool]] = [
            ("prestim_act", pre_rates.T, y_act_v, Y_act_v, None, True),
            ("prestim_stim", pre_rates.T, y_stim_v, Y_stim_v, None, True),
            ("side_ctrl_act", stim_rates.T, y_act_v, Y_act_v, sc_strata, False),
        ]
        if has_zero:
            cond_defs.append(
                ("zero_c_act", stim_rates[:, zero_m].T, y_act_v[zero_m], Y_act_v[zero_m, :], None, False)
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

                for cond_name, X_full, y_c, Yp_c, st_c, do_matched in cond_defs:
                    inh_res_cache: dict[str, Any] | None = None
                    exc_m_cache: dict[str, Any] | None = None

                    for sub_name, u_idx_arr in subsets:
                        want_axis = (
                            label_src == "mm_raw"
                            and reg_name in ("Visual", "Frontal")
                            and sub_name == "ALL"
                            and cond_name in ("prestim_act", "prestim_stim", "side_ctrl_act")
                            and len(u_idx_arr) >= min_axis_u
                        )
                        dec = decode_continuous_prior_with_nulls(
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
                            g_idx = row_positions[u_idx_arr]
                            df_units.loc[g_idx, f"subj_axis_{cond_name}_obs_r"] = ua["obs_r"]
                            df_units.loc[g_idx, f"subj_axis_{cond_name}_delta_r"] = ua["delta_r"]
                            df_units.loc[g_idx, f"subj_axis_{cond_name}_z_pseudo"] = ua["z_pseudo"]
                            df_units.loc[g_idx, f"subj_axis_{cond_name}_p_pseudo"] = ua["p_pseudo"]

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
                                "obs_r2_cv": dec["obs_r2_cv"],
                                "delta_r2_cv": dec["delta_r2_cv"],
                                "inh_minus_exc_matched_delta_r": np.nan,
                                "inh_minus_exc_matched_z_r": np.nan,
                            }
                        )

                    if do_matched and len(inh_idx) >= min_inh_u and len(exc_idx) >= len(inh_idx):
                        n_k = len(inh_idx)
                        n_draws = 1 if len(exc_idx) == n_k else n_sub
                        rng_m = np.random.default_rng(base_seed + e_idx * 107 + (0 if label_src == "mm_raw" else 13))
                        obs_rs, p_r_vecs, r2_d = [], [], []
                        for _ in range(n_draws):
                            pick = exc_idx if len(exc_idx) == n_k else rng_m.choice(exc_idx, size=n_k, replace=False)
                            d_sub = decode_continuous_prior_with_nulls(
                                X_full[:, pick], y_c, Yp_c, strata=st_c, n_folds=5
                            )
                            if d_sub:
                                obs_rs.append(d_sub["obs_r"])
                                p_r_vecs.append(d_sub["pseudo_r_vec"])
                                r2_d.append(d_sub["delta_r2_cv"])
                        if obs_rs:
                            mean_obs = float(np.mean(obs_rs))
                            mean_pv = np.mean(np.stack(p_r_vecs, axis=0), axis=0)
                            valid_pv = mean_pv[np.isfinite(mean_pv)]
                            if valid_pv.size >= 10:
                                m_dr = float(mean_obs - np.mean(valid_pv))
                                m_zr = float(m_dr / max(float(np.std(valid_pv)), 1e-6))
                                m_pr = float((1.0 + np.sum(valid_pv >= mean_obs)) / (valid_pv.size + 1.0))
                                exc_m_cache = {"delta_r": m_dr, "z_r": m_zr}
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
                                        "obs_r": mean_obs,
                                        "pseudo_mean_r": float(np.mean(valid_pv)),
                                        "delta_r": m_dr,
                                        "z_r": m_zr,
                                        "p_pseudo_r": m_pr,
                                        "sig_r": float(m_pr < 0.05),
                                        "obs_r2_cv": np.nan,
                                        "delta_r2_cv": float(np.nanmean(r2_d)) if r2_d else np.nan,
                                        "inh_minus_exc_matched_delta_r": (
                                            inh_res_cache["delta_r"] - m_dr if inh_res_cache else np.nan
                                        ),
                                        "inh_minus_exc_matched_z_r": (
                                            inh_res_cache["z_r"] - m_zr if inh_res_cache else np.nan
                                        ),
                                    }
                                )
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
                                                inh_res_cache["delta_r"] - exc_m_cache["delta_r"]
                                            )
                                            pr["inh_minus_exc_matched_z_r"] = (
                                                inh_res_cache["z_r"] - exc_m_cache["z_r"]
                                            )
                                            break

        if (e_idx + 1) % 30 == 0 or (e_idx + 1) == len(valid_eids):
            print(f"  Stage 2.6 subjective-prior decoding: {e_idx + 1}/{len(valid_eids)} sessions")

    pop_df = pd.DataFrame(pop_rows)
    beh_df.to_parquet(beh_out_path, index=False)
    df_units.to_parquet(u_out_path, index=False)
    pop_df.to_parquet(pop_out_path, index=False)
    print(f"Saved Stage 2.6 behavior ({len(beh_df)} mice), units ({len(df_units)}), pop_decoding ({len(pop_df)})")
    return beh_df, df_units, pop_df
