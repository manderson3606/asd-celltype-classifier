"""Stage 2.8 mechanistic verification: Fmr1 state de-confounding, RT/movement control, & Visual PV lag."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from asd_celltype.data.ibl_asd_cohort import _get_trials_file
from asd_celltype.data.ibl_autism import _local_dataset_path, ensure_ibl_cache
from asd_celltype.validation.stage2_7_kernels import (
    CONTR_GRID,
    _bin_probe_spikes_2ms,
    compute_kernel_lag_xcorr,
)


def compute_probe_state_deconfounding(
    counts_3d: np.ndarray,
    exc_idx: np.ndarray,
    inh_idx: np.ndarray,
    aligned_c: np.ndarray,
) -> dict[str, float]:
    """De-confound pre_inh -> early_exc into causal gain vs shared pre-stimulus E-I state sync."""
    empty = {
        "m0_beta_pre_inh": np.nan,
        "m1_beta_pre_inh_ctrl": np.nan,
        "m1_beta_pre_exc_persist": np.nan,
        "m2_beta_pre_inh_on_delta_exc": np.nan,
        "m3_pre_ei_sync": np.nan,
        "m3_pre_ei_sync_detrend": np.nan,
        "early_inh_on_late_delta_exc": np.nan,
        "n_deconf_trials": 0,
    }
    n_t = counts_3d.shape[1]
    if exc_idx.size < 2 or inh_idx.size < 1 or n_t < 25:
        return empty

    # Trial-by-trial pooled firing rates (Hz) in canonical bins of [-0.30, +0.40 s] @ 2 ms
    # [-0.10, 0.00 s] -> 100:150 (0.10 s); [0.00, +0.10 s] -> 150:200 (0.10 s)
    # [+0.03, +0.12 s] -> 165:210 (0.09 s); [+0.12, +0.35 s] -> 210:325 (0.23 s)
    pre_inh_hz = counts_3d[inh_idx][:, :, 100:150].mean(axis=0).sum(axis=1).astype(np.float64) / 0.10
    early_inh_hz = counts_3d[inh_idx][:, :, 150:200].mean(axis=0).sum(axis=1).astype(np.float64) / 0.10
    pre_exc_hz = counts_3d[exc_idx][:, :, 100:150].mean(axis=0).sum(axis=1).astype(np.float64) / 0.10
    early_exc_hz = counts_3d[exc_idx][:, :, 165:210].mean(axis=0).sum(axis=1).astype(np.float64) / 0.09
    late_exc_hz = counts_3d[exc_idx][:, :, 210:325].mean(axis=0).sum(axis=1).astype(np.float64) / 0.23

    delta_exc_hz = early_exc_hz - pre_exc_hz
    late_delta_hz = late_exc_hz - early_exc_hz

    # Residualize each vector within aligned_contrast strata (only strata with >= 4 trials)
    keep = np.zeros(n_t, dtype=bool)
    vecs = {
        "pre_inh": pre_inh_hz.copy(),
        "early_inh": early_inh_hz.copy(),
        "pre_exc": pre_exc_hz.copy(),
        "early_exc": early_exc_hz.copy(),
        "delta_exc": delta_exc_hz.copy(),
        "late_delta": late_delta_hz.copy(),
    }
    for c_val in CONTR_GRID:
        mc = np.isclose(aligned_c, c_val, atol=0.01)
        if int(np.sum(mc)) < 4:
            continue
        keep[mc] = True
        for k in vecs:
            vecs[k][mc] -= float(np.mean(vecs[k][mc]))

    n_k = int(np.sum(keep))
    if n_k < 20:
        return empty

    def _z(arr: np.ndarray) -> np.ndarray | None:
        v = arr[keep]
        sd = float(np.std(v))
        return (v / sd) if sd > 1e-12 else None

    z_pi = _z(vecs["pre_inh"])
    z_ei = _z(vecs["early_inh"])
    z_pe = _z(vecs["pre_exc"])
    z_ee = _z(vecs["early_exc"])
    z_de = _z(vecs["delta_exc"])
    z_ld = _z(vecs["late_delta"])
    tr_raw = np.arange(n_t, dtype=np.float64)[keep]
    z_tr = (tr_raw - np.mean(tr_raw)) / max(float(np.std(tr_raw)), 1e-9)

    if z_pi is None or z_pe is None or z_ee is None or z_de is None:
        return empty

    m0_beta = float(np.dot(z_pi, z_ee) / n_k)
    try:
        X1 = np.column_stack([z_pi, z_pe, z_tr])
        b1 = np.linalg.lstsq(X1, z_ee, rcond=None)[0]
        m1_inh, m1_pe = float(b1[0]), float(b1[1])
    except Exception:
        m1_inh, m1_pe = np.nan, np.nan

    try:
        X2 = np.column_stack([z_pi, z_tr])
        b2 = np.linalg.lstsq(X2, z_de, rcond=None)[0]
        m2_inh = float(b2[0])
    except Exception:
        m2_inh = np.nan

    # Partial correlation between pre_inh and pre_exc controlling for linear trial drift
    r_pi_tr = z_pi - z_tr * (float(np.dot(z_pi, z_tr)) / n_k)
    r_pe_tr = z_pe - z_tr * (float(np.dot(z_pe, z_tr)) / n_k)
    dn = float(np.sqrt(np.dot(r_pi_tr, r_pi_tr) * np.dot(r_pe_tr, r_pe_tr)))
    m3_sync = float(np.dot(r_pi_tr, r_pe_tr) / dn) if dn > 1e-12 else np.nan

    # Slow-detrended partial correlation (21-trial rolling mean removed to strip arousal drift)
    pi_dt = z_pi - pd.Series(z_pi).rolling(21, center=True, min_periods=5).mean().to_numpy()
    pe_dt = z_pe - pd.Series(z_pe).rolling(21, center=True, min_periods=5).mean().to_numpy()
    dn_dt = float(np.sqrt(np.dot(pi_dt, pi_dt) * np.dot(pe_dt, pe_dt)))
    m3_detrend = float(np.dot(pi_dt, pe_dt) / dn_dt) if dn_dt > 1e-12 else np.nan

    early_on_late_delta = np.nan
    if z_ei is not None and z_ld is not None:
        try:
            X3 = np.column_stack([z_ei, z_pe, z_tr])
            b3 = np.linalg.lstsq(X3, z_ld, rcond=None)[0]
            early_on_late_delta = float(b3[0])
        except Exception:
            early_on_late_delta = np.nan

    return {
        "m0_beta_pre_inh": m0_beta,
        "m1_beta_pre_inh_ctrl": m1_inh,
        "m1_beta_pre_exc_persist": m1_pe,
        "m2_beta_pre_inh_on_delta_exc": m2_inh,
        "m3_pre_ei_sync": m3_sync,
        "m3_pre_ei_sync_detrend": m3_detrend,
        "early_inh_on_late_delta_exc": early_on_late_delta,
        "n_deconf_trials": n_k,
    }


def compute_session_behavioral_timing(trials_df: pd.DataFrame) -> dict[str, float]:
    """Compute session-level reaction time, go-cue offset, and movement duration metrics."""
    stim = np.array(trials_df["stimOn_times"], dtype=np.float64, copy=True)
    fm = np.array(trials_df["firstMovement_times"], dtype=np.float64, copy=True) if "firstMovement_times" in trials_df.columns else np.full_like(stim, np.nan)
    gc = np.array(trials_df["goCue_times"], dtype=np.float64, copy=True) if "goCue_times" in trials_df.columns else np.full_like(stim, np.nan)
    resp = np.array(trials_df["response_times"], dtype=np.float64, copy=True) if "response_times" in trials_df.columns else np.full_like(stim, np.nan)

    rt = fm - stim
    v_rt = rt[np.isfinite(rt) & (rt > 0.0) & (rt < 2.0)]
    g_off = gc - stim
    v_gc = g_off[np.isfinite(g_off) & (g_off > -0.5) & (g_off < 0.5)]
    mdur = resp - fm
    v_md = mdur[np.isfinite(mdur) & (mdur >= 0.0) & (mdur < 2.0)]

    return {
        "session_median_rt_ms": float(np.median(v_rt) * 1000.0) if v_rt.size >= 10 else np.nan,
        "session_median_gocue_offset_ms": float(np.median(v_gc) * 1000.0) if v_gc.size >= 10 else np.nan,
        "session_median_move_dur_ms": float(np.median(v_md) * 1000.0) if v_md.size >= 10 else np.nan,
        "frac_fast_rt_100ms": float(np.mean(v_rt < 0.10)) if v_rt.size >= 10 else np.nan,
        "frac_fast_rt_50ms": float(np.mean(v_rt < 0.05)) if v_rt.size >= 10 else np.nan,
        "n_valid_rt_trials": int(v_rt.size),
    }


def _onset_latency_50(curve: np.ndarray, bin_ms: float = 2.0, t0_idx: int = 50) -> float:
    """Time (ms from t=0) when smoothed curve reaches 50% of its [0, 200 ms] peak."""
    sm = gaussian_filter1d(curve.astype(np.float64), sigma=2.0)
    win = sm[t0_idx : t0_idx + 100]  # [0, +200 ms]
    base = float(np.mean(sm[max(0, t0_idx - 25) : t0_idx]))
    pk_idx = int(np.argmax(win))
    pk_val = float(win[pk_idx]) - base
    if pk_val <= 0.5:
        return np.nan
    half_lvl = base + 0.5 * pk_val
    for i in range(pk_idx + 1):
        if win[i] >= half_lvl:
            return float(i * bin_ms + 0.5 * bin_ms)
    return float(pk_idx * bin_ms + 0.5 * bin_ms)


def compute_unit_hz_and_movement_kinetics(
    counts_stim_2ms: np.ndarray,
    counts_move_10ms: np.ndarray | None,
    aligned_c: np.ndarray,
    rt_s: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Compute baseline-subtracted Hz kernels, floored Z, pre-movement & movement-aligned kinetics."""
    # Stim 10 ms bins: [-0.20, +0.40 s] -> slice [50:350] reshaped (T, 60, 5)
    rates_10ms = counts_stim_2ms[:, 50:350].reshape(counts_stim_2ms.shape[0], 60, 5).sum(axis=-1).astype(np.float64) * 100.0
    abs_c = np.abs(aligned_c)
    pref_hc = aligned_c >= 0.25
    all_hc = abs_c >= 0.25
    psth_mask = pref_hc if int(np.sum(pref_hc)) >= 8 else all_hc

    psth_raw = np.mean(rates_10ms[psth_mask], axis=0) if np.any(psth_mask) else np.mean(rates_10ms, axis=0)
    mu_pre = float(np.mean(psth_raw[:20]))
    psth_hz = psth_raw - mu_pre
    sm_hz = gaussian_filter1d(psth_hz, sigma=1.0)

    sd_floor = max(float(np.std(psth_raw[:20])), 1.5)
    floored_peak_z = float(np.max(sm_hz[23:40]) / sd_floor)
    floored_early_z = float(np.mean(psth_hz[23:32]) / sd_floor)
    floored_late_z = float(np.mean(psth_hz[35:55]) / sd_floor)

    evoked_peak_hz = float(np.max(sm_hz[23:40]))
    evoked_early_hz = float(np.mean(psth_hz[23:32]))
    evoked_late_hz = float(np.mean(psth_hz[35:55]))
    suppression_hz = float(evoked_late_hz - evoked_early_hz)

    # Go-cue band [0.015, 0.045 s] at 2 ms -> indices 157:173 (0.032 s)
    base_all_mu = float(np.mean(rates_10ms[:, :20]))
    zc_m = abs_c < 0.01
    gocue_0c_hz = (
        float(np.mean(counts_stim_2ms[zc_m, 157:173]) * 500.0 - base_all_mu)
        if int(np.sum(zc_m)) >= 5
        else np.nan
    )
    gocue_hc_hz = (
        float(np.mean(counts_stim_2ms[all_hc, 157:173]) * 500.0 - base_all_mu)
        if int(np.sum(all_hc)) >= 8
        else np.nan
    )

    # 9 x 60 Frontal/Visual contrast x time surface in baseline-subtracted Hz
    surf_2d_hz = np.full((len(CONTR_GRID), 60), np.nan, dtype=np.float32)
    for ci, c_val in enumerate(CONTR_GRID):
        mc = np.isclose(aligned_c, c_val, atol=0.01)
        if int(np.sum(mc)) >= 2:
            surf_2d_hz[ci] = (np.mean(rates_10ms[mc], axis=0) - base_all_mu).astype(np.float32)

    # Pre-movement-only stimulus kernel: mask bins with bin_end_s > rt_s[k]
    bin_ends = np.linspace(-0.19, 0.40, 60)
    pre_mat = rates_10ms.copy()
    for k in range(len(rt_s)):
        rt_k = rt_s[k]
        if np.isfinite(rt_k) and 0.0 < rt_k < 0.40:
            pre_mat[k, bin_ends > rt_k] = np.nan
    sub_pre = pre_mat[psth_mask] if np.any(psth_mask) else pre_mat
    valid_cnt = np.sum(np.isfinite(sub_pre), axis=0)
    premove_psth = np.full(60, np.nan, dtype=np.float64)
    for bi in range(60):
        if valid_cnt[bi] >= 5:
            col_v = sub_pre[:, bi]
            premove_psth[bi] = float(np.mean(col_v[np.isfinite(col_v)])) - mu_pre
        else:
            premove_psth[bi] = np.nan

    pm_early = premove_psth[23:32]
    premove_early_hz = float(np.mean(pm_early[np.isfinite(pm_early)])) if np.any(np.isfinite(pm_early)) else np.nan
    pm_ev = premove_psth[23:40]
    if np.sum(np.isfinite(pm_ev)) >= 4 and float(np.nanmax(pm_ev)) >= 2.0:
        pm_fill = np.where(np.isfinite(pm_ev), pm_ev, -1e9)
        premove_peak_latency_ms = float((23 + int(np.argmax(pm_fill)) - 20) * 10.0 + 5.0)
    else:
        premove_peak_latency_ms = np.nan

    # Movement-aligned kernel [-0.25, +0.35 s] -> 60 x 10 ms bins; baseline [-0.25, -0.15 s] = [:10]
    move_psth_hz = np.full(60, np.nan, dtype=np.float32)
    move_peak_hz = move_peak_latency_ms = move_fwhm_ms = move_late_hz = np.nan
    if counts_move_10ms is not None and counts_move_10ms.shape[0] >= 15:
        mr = counts_move_10ms.astype(np.float64) * 100.0
        mp_raw = np.mean(mr, axis=0)
        mp_hz = mp_raw - float(np.mean(mp_raw[:10]))
        move_psth_hz = mp_hz.astype(np.float32)
        sm_mp = gaussian_filter1d(mp_hz, sigma=1.0)
        ev_mp = sm_mp[20:50]  # [-0.05, +0.25 s]
        move_peak_hz = float(np.max(ev_mp))
        move_late_hz = float(np.mean(mp_hz[30:55]))  # [+0.05, +0.30 s]
        if move_peak_hz >= 2.0:
            p_i = int(np.argmax(ev_mp))
            move_peak_latency_ms = float(-250.0 + (20 + p_i) * 10.0 + 5.0)
            move_fwhm_ms = float(np.sum(sm_mp[15:55] >= 0.5 * move_peak_hz) * 10.0)

    out = {
        "evoked_peak_hz": evoked_peak_hz,
        "evoked_early_hz": evoked_early_hz,
        "evoked_late_hz": evoked_late_hz,
        "suppression_hz": suppression_hz,
        "floored_peak_z": floored_peak_z,
        "floored_early_z": floored_early_z,
        "floored_late_z": floored_late_z,
        "gocue_0c_hz": gocue_0c_hz,
        "gocue_hc_hz": gocue_hc_hz,
        "premove_early_hz": premove_early_hz,
        "premove_peak_latency_ms": premove_peak_latency_ms,
        "move_peak_hz": move_peak_hz,
        "move_peak_latency_ms": move_peak_latency_ms,
        "move_fwhm_ms": move_fwhm_ms,
        "move_late_hz": move_late_hz,
        "baseline_sd_hz": float(np.std(psth_raw[:20])),
    }
    return out, surf_2d_hz, move_psth_hz


def extract_stage2_8_mechanistic(
    cfg: dict[str, Any],
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Run single-pass Stage 2.8 extraction across all cached cortical probes."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    b_out = derived_dir / cfg["paths"].get("stage2_8_beh_file", "ibl_asd_stage2_8_session_rt.parquet")
    u_out = derived_dir / cfg["paths"].get("stage2_8_units_file", "ibl_asd_stage2_8_units.parquet")
    p_out = derived_dir / cfg["paths"].get("stage2_8_probes_file", "ibl_asd_stage2_8_probes.parquet")
    npz_out = derived_dir / cfg["paths"].get("stage2_8_arrays_file", "ibl_asd_stage2_8_arrays.npz")

    if b_out.exists() and u_out.exists() and p_out.exists() and npz_out.exists() and not force_recompute:
        nd = np.load(npz_out, allow_pickle=False)
        return (
            pd.read_parquet(b_out),
            pd.read_parquet(u_out),
            pd.read_parquet(p_out),
            {k: nd[k] for k in nd.files},
        )

    df_units = pd.read_parquet(derived_dir / cfg["paths"]["asd_units_file"]).copy()
    ctx_mask = (df_units["is_visual_cortex"] == True) | (df_units["is_frontal_cortex"] == True)
    df_units = df_units[ctx_mask].copy().reset_index(drop=True)

    cache_dir = Path(cfg["paths"]["ibl_cache_dir"])
    sessions, datasets = ensure_ibl_cache(cache_dir)

    trials_cache: dict[str, pd.DataFrame | None] = {}
    beh_rows: list[dict[str, Any]] = []
    unit_rows: list[dict[str, Any]] = []
    unit_surf_hz: list[np.ndarray] = []
    unit_move_hz: list[np.ndarray] = []
    probe_rows: list[dict[str, Any]] = []
    probe_full_xcorr: list[np.ndarray] = []
    probe_early_xcorr: list[np.ndarray] = []

    seen_eids: set[str] = set()
    unique_probes = sorted(df_units["probe_uid"].unique().tolist())

    for p_idx, puid in enumerate(unique_probes):
        p_df = df_units[df_units["probe_uid"] == puid].copy().reset_index(drop=True)
        eid = str(p_df["eid"].iloc[0])
        prefix = str(p_df["probe_prefix"].iloc[0])
        subj = str(p_df["subject"].iloc[0])
        gen = str(p_df["genotype"].iloc[0])

        if eid not in trials_cache:
            tp = _get_trials_file(cache_dir, sessions.loc[eid], datasets.loc[[eid]])
            trials_cache[eid] = pd.read_parquet(tp) if (tp is not None and Path(tp).exists()) else None
        tdf = trials_cache[eid]
        if tdf is None or tdf.empty or "stimOn_times" not in tdf.columns:
            continue

        if eid not in seen_eids:
            seen_eids.add(eid)
            bt = compute_session_behavioral_timing(tdf)
            beh_rows.append({"eid": eid, "subject": subj, "genotype": gen, **bt})
        else:
            bt = next(b for b in beh_rows if b["eid"] == eid)

        cl = np.array(tdf["contrastLeft"], dtype=np.float64, copy=True)
        cr = np.array(tdf["contrastRight"], dtype=np.float64, copy=True)
        stim_on = np.array(tdf["stimOn_times"], dtype=np.float64, copy=True)
        fm = np.array(tdf["firstMovement_times"], dtype=np.float64, copy=True) if "firstMovement_times" in tdf.columns else np.full_like(stim_on, np.nan)
        both_nan = np.isnan(cl) & np.isnan(cr)
        raw_sc = np.where(both_nan, np.nan, np.nan_to_num(cl, 0.0) - np.nan_to_num(cr, 0.0))
        valid_t = np.isfinite(stim_on) & np.isfinite(raw_sc)
        if int(np.sum(valid_t)) < 40:
            continue

        stim_v = stim_on[valid_t]
        sc_v = raw_sc[valid_t]
        rt_v = (fm - stim_on)[valid_t]
        move_times = fm[np.isfinite(fm) & np.isfinite(stim_on) & ((fm - stim_on) > 0.0) & ((fm - stim_on) < 2.0)]

        s_row = sessions.loc[eid]
        sp_t = np.load(_local_dataset_path(cache_dir, s_row, f"{prefix}/spikes.times.npy")).astype(np.float64)
        sp_c = np.load(_local_dataset_path(cache_dir, s_row, f"{prefix}/spikes.clusters.npy")).astype(np.int64)
        cids_need = p_df["cluster_id"].astype(int).tolist()
        m_need = np.isin(sp_c, cids_need)
        sub_t, sub_c = sp_t[m_need], sp_c[m_need]
        ord_i = np.argsort(sub_c, kind="mergesort")
        sub_t, sub_c = sub_t[ord_i], sub_c[ord_i]
        uc, i0, cnts = np.unique(sub_c, return_index=True, return_counts=True)
        sp_map = {int(c): np.sort(sub_t[s0 : s0 + cn]) for c, s0, cn in zip(uc, i0, cnts)}
        sp_list = [sp_map.get(cid, np.empty(0, dtype=np.float64)) for cid in cids_need]
        sp_lens = np.array([arr.size for arr in sp_list], dtype=np.int64)
        sp_ends = np.cumsum(sp_lens)
        sp_starts = sp_ends - sp_lens
        sp_concat = np.concatenate(sp_list) if int(np.sum(sp_lens)) > 0 else np.empty(0, dtype=np.float64)

        counts_stim = _bin_probe_spikes_2ms(sp_concat, sp_starts, sp_ends, stim_v, -0.30, 0.002, 350)
        counts_move = (
            _bin_probe_spikes_2ms(sp_concat, sp_starts, sp_ends, move_times, -0.25, 0.010, 60)
            if move_times.size >= 15
            else None
        )

        # Odd-trial hemisphere flip (same protocol as Stage 2.7)
        odd_m = (np.arange(len(sc_v)) % 2) == 1
        odd_l = odd_m & (sc_v >= 0.25)
        odd_r = odd_m & (sc_v <= -0.25)
        flip_side = 1.0
        if np.sum(odd_l) >= 5 and np.sum(odd_r) >= 5:
            base_probe = counts_stim[:, :, 50:150].mean(axis=(0, 2))
            ev_probe = counts_stim[:, :, 165:225].mean(axis=(0, 2)) - base_probe
            if float(np.mean(ev_probe[odd_r])) > float(np.mean(ev_probe[odd_l])):
                flip_side = -1.0
        aligned_c = flip_side * sc_v

        hc_trials = np.abs(aligned_c) >= 0.25
        fine_src = counts_stim[:, hc_trials, 100:325] if np.any(hc_trials) else counts_stim[:, :, 100:325]
        fine_hc_arr = fine_src.mean(axis=1).astype(np.float64) * 500.0  # (U, 225) covering [-0.10, +0.35 s]

        for ui in range(len(p_df)):
            r = p_df.iloc[ui]
            cm_u = counts_move[ui] if counts_move is not None else None
            u_res, s2d_hz, mp_hz = compute_unit_hz_and_movement_kinetics(
                counts_stim[ui], cm_u, aligned_c, rt_v
            )
            unit_rows.append(
                {
                    "unit_id": r["unit_id"],
                    "probe_uid": puid,
                    "eid": eid,
                    "subject": subj,
                    "genotype": gen,
                    "is_visual_cortex": bool(r["is_visual_cortex"]),
                    "is_frontal_cortex": bool(r["is_frontal_cortex"]),
                    "frontal_subregion": r["frontal_subregion"],
                    "layer": r["layer"],
                    "ibl_qc_tier": r["ibl_qc_tier"],
                    "pred_mm_raw": r["pred_mm_raw"],
                    "pred_wf_raw": r["pred_wf_raw"],
                    "maxprob_mm_raw": float(r["maxprob_mm_raw"]),
                    "session_median_rt_ms": bt["session_median_rt_ms"],
                    "session_median_move_dur_ms": bt["session_median_move_dur_ms"],
                    **u_res,
                }
            )
            unit_surf_hz.append(s2d_hz)
            unit_move_hz.append(mp_hz)

        # Probe-level state de-confounding & lag audit
        for reg_name, r_col in [("Visual", "is_visual_cortex"), ("Frontal", "is_frontal_cortex")]:
            rm = (p_df[r_col] == True).to_numpy()
            if int(np.sum(rm)) < 3:
                continue
            for label_src, pred_col in [("mm_raw", "pred_mm_raw"), ("wf_raw", "pred_wf_raw")]:
                preds = p_df[pred_col].to_numpy()
                exc_idx = np.where(rm & (preds == "EXC"))[0]
                if exc_idx.size < 2:
                    continue
                exc_fine = np.mean(fine_hc_arr[exc_idx], axis=0)

                for inh_sub, inh_set in [("INH", ["PV", "SST", "VIP"]), ("PV", ["PV"]), ("SST", ["SST"])]:
                    inh_idx = np.where(rm & np.isin(preds, inh_set))[0]
                    if inh_idx.size < 1:
                        continue
                    deconf = compute_probe_state_deconfounding(counts_stim, exc_idx, inh_idx, aligned_c)
                    inh_fine = np.mean(fine_hc_arr[inh_idx], axis=0)

                    # Full [-0.10, +0.35 s] vs early sensory [-0.05, +0.15 s] (indices 25:125)
                    k_full, r_full = compute_kernel_lag_xcorr(exc_fine, inh_fine, max_lag_bins=50, bin_ms=2.0)
                    k_ear, r_ear = compute_kernel_lag_xcorr(
                        exc_fine[25:125], inh_fine[25:125], max_lag_bins=25, bin_ms=2.0
                    )

                    # Direct PV/INH minus EXC peak & 50%-onset in [0, +200 ms] (idx 50:150 in fine)
                    sm_e = gaussian_filter1d(exc_fine, sigma=2.0)
                    sm_i = gaussian_filter1d(inh_fine, sigma=2.0)
                    e_pk = float(np.argmax(sm_e[50:150]) * 2.0 + 1.0)
                    i_pk = float(np.argmax(sm_i[50:150]) * 2.0 + 1.0)
                    e_on = _onset_latency_50(exc_fine, bin_ms=2.0, t0_idx=50)
                    i_on = _onset_latency_50(inh_fine, bin_ms=2.0, t0_idx=50)

                    probe_rows.append(
                        {
                            "probe_uid": puid,
                            "eid": eid,
                            "subject": subj,
                            "genotype": gen,
                            "region": reg_name,
                            "label_source": label_src,
                            "inh_subset": inh_sub,
                            "n_exc": int(exc_idx.size),
                            "n_inh": int(inh_idx.size),
                            "session_median_rt_ms": bt["session_median_rt_ms"],
                            **deconf,
                            **k_full,
                            "early_xcorr_peak": k_ear["kernel_xcorr_peak"],
                            "early_xcorr_lag_ms": k_ear["kernel_xcorr_lag_ms"],
                            "early_xcorr_asym": k_ear["kernel_xcorr_asym"],
                            "inh_minus_exc_peak_ms": i_pk - e_pk,
                            "inh_minus_exc_onset50_ms": i_on - e_on if (np.isfinite(i_on) and np.isfinite(e_on)) else np.nan,
                        }
                    )
                    probe_full_xcorr.append(r_full)
                    probe_early_xcorr.append(r_ear)

        if (p_idx + 1) % 30 == 0 or (p_idx + 1) == len(unique_probes):
            print(f"  Stage 2.8 mechanistic audit: {p_idx + 1}/{len(unique_probes)} probes")

    beh_df = pd.DataFrame(beh_rows)
    u_df = pd.DataFrame(unit_rows)
    p_df_out = pd.DataFrame(probe_rows)
    arrays = {
        "unit_surf_hz": np.stack(unit_surf_hz, axis=0),
        "unit_move_hz": np.stack(unit_move_hz, axis=0),
        "probe_full_xcorr": np.stack(probe_full_xcorr, axis=0),
        "probe_early_xcorr": np.stack(probe_early_xcorr, axis=0),
    }

    beh_df.to_parquet(b_out, index=False)
    u_df.to_parquet(u_out, index=False)
    p_df_out.to_parquet(p_out, index=False)
    np.savez_compressed(npz_out, **arrays)
    print(f"Saved Stage 2.8: {len(beh_df)} sessions, {len(u_df)} units, {len(p_df_out)} probe rows")
    return beh_df, u_df, p_df_out, arrays
