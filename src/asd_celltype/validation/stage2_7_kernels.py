"""Stage 2.7 stimulus-response kernels, 2D contrast-time surfaces, and EXC x INH kernel interactions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numba import njit
from scipy.ndimage import gaussian_filter1d

from asd_celltype.data.ibl_asd_cohort import _get_trials_file
from asd_celltype.data.ibl_autism import _local_dataset_path, ensure_ibl_cache

CONTR_GRID = np.array([-1.0, -0.25, -0.125, -0.0625, 0.0, 0.0625, 0.125, 0.25, 1.0], dtype=np.float64)


@njit
def _bin_probe_spikes_2ms(
    sp_concat: np.ndarray,
    sp_starts: np.ndarray,
    sp_ends: np.ndarray,
    stim_on: np.ndarray,
    t_start: float,
    bin_s: float,
    n_bins: int,
) -> np.ndarray:
    """Fast trial-aligned 2 ms binning: returns (U, T, n_bins) float32 spike counts."""
    n_u = sp_starts.shape[0]
    n_t = stim_on.shape[0]
    out = np.zeros((n_u, n_t, n_bins), dtype=np.float32)
    inv_bin = 1.0 / bin_s
    win_dur = n_bins * bin_s

    for u in range(n_u):
        u0 = sp_starts[u]
        u1 = sp_ends[u]
        if u1 <= u0:
            continue
        st = sp_concat[u0:u1]
        n_sp = st.shape[0]
        for k in range(n_t):
            lo = stim_on[k] + t_start
            hi = lo + win_dur
            idx = np.searchsorted(st, lo)
            while idx < n_sp and st[idx] < hi:
                b = int(np.floor((st[idx] - lo) * inv_bin))
                if 0 <= b < n_bins:
                    out[u, k, b] += 1.0
                idx += 1
    return out


def _safe_z_psth(psth_hz: np.ndarray, baseline_slice: slice = slice(0, 20)) -> tuple[np.ndarray, float, float]:
    base = psth_hz[baseline_slice]
    mu = float(np.mean(base))
    sd = max(float(np.std(base)), 0.5)
    return (psth_hz - mu) / sd, mu, sd


def _kernel_kinetics_from_counts(
    counts_u_2ms: np.ndarray,
    aligned_c: np.ndarray,
    flip_side: float,
    raw_sc: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute scalar kinetics, 60-bin psth_z, 9x60 contrast_time_2d, and 225-bin fine rate."""
    # Bins cover [-0.30, +0.40 s] at 2 ms -> 350 bins
    # 10 ms bins over [-0.20, +0.40 s] -> slice [50:350] reshaped (T, 60, 5)
    rates_10ms = counts_u_2ms[:, 50:350].reshape(counts_u_2ms.shape[0], 60, 5).sum(axis=-1).astype(np.float64) * 100.0
    # Fine 2 ms bins over [-0.10, +0.35 s] -> slice [100:325] (225 bins)
    fine_2ms = counts_u_2ms[:, 100:325].astype(np.float64) * 500.0

    abs_c = np.abs(aligned_c)
    pref_hc = aligned_c >= 0.25
    all_hc = abs_c >= 0.25
    psth_mask = pref_hc if int(np.sum(pref_hc)) >= 8 else all_hc
    psth_raw = np.mean(rates_10ms[psth_mask], axis=0) if np.any(psth_mask) else np.mean(rates_10ms, axis=0)
    psth_z, mu_pre, sd_pre = _safe_z_psth(psth_raw)
    psth_smooth = gaussian_filter1d(psth_z, sigma=1.0)

    # All high-contrast PSTH for 2D heatmaps/baseline comparison
    hc_raw = np.mean(rates_10ms[all_hc], axis=0) if np.any(all_hc) else np.mean(rates_10ms, axis=0)
    hc_z, _, _ = _safe_z_psth(hc_raw)

    # 9 x 60 2D contrast x time surface normalized by unit's overall baseline
    base_all_rates = np.mean(rates_10ms[:, :20], axis=0)
    mu_all = float(np.mean(base_all_rates))
    sd_all = max(float(np.std(base_all_rates)), 0.5)
    surf_2d = np.full((len(CONTR_GRID), 60), np.nan, dtype=np.float32)
    for ci, c_val in enumerate(CONTR_GRID):
        m_c = np.isclose(aligned_c, c_val, atol=0.01)
        if np.sum(m_c) >= 2:
            surf_2d[ci] = ((np.mean(rates_10ms[m_c], axis=0) - mu_all) / sd_all).astype(np.float32)

    # Evoked windows in 10 ms bins: idx=20 is t=0.00s
    # [0.03, 0.20 s] -> [23:40]; [0.03, 0.12 s] -> [23:32]; [0.15, 0.35 s] -> [35:55]
    ev_win = psth_smooth[23:40]
    evoked_peak_z = float(np.max(ev_win))
    evoked_early_z = float(np.mean(psth_z[23:32]))
    evoked_late_z = float(np.mean(psth_z[35:55]))
    suppression_idx = float(evoked_late_z - evoked_early_z)

    peak_latency_ms = np.nan
    fwhm_ms = np.nan
    if evoked_peak_z >= 1.5:
        p_idx = int(np.argmax(ev_win))
        peak_latency_ms = float((23 + p_idx - 20) * 10.0 + 5.0)
        above = psth_smooth[20:55] >= 0.5 * evoked_peak_z
        fwhm_ms = float(np.sum(above) * 10.0)

    low_c = (abs_c >= 0.05) & (abs_c <= 0.14)
    if np.any(all_hc) and np.any(low_c):
        hc_ev = float((np.mean(rates_10ms[all_hc, 23:35]) - mu_all) / sd_all)
        lc_ev = float((np.mean(rates_10ms[low_c, 23:35]) - mu_all) / sd_all)
        contrast_gain = float(hc_ev - lc_ev)
    else:
        contrast_gain = np.nan

    # Non-circular side selectivity strictly on even trials
    even_m = (np.arange(len(aligned_c)) % 2) == 0
    pref_ev = even_m & (aligned_c >= 0.25)
    nonpref_ev = even_m & (aligned_c <= -0.25)
    if np.sum(pref_ev) >= 4 and np.sum(nonpref_ev) >= 4:
        r_p = float(np.mean(rates_10ms[pref_ev, 23:35]))
        r_n = float(np.mean(rates_10ms[nonpref_ev, 23:35]))
        side_selectivity = float((r_p - r_n) / sd_all)
    else:
        side_selectivity = np.nan

    # Fano factor in [0.03, 0.18 s] -> 10 ms bins [23:38] -> sum counts
    sp_ev = counts_u_2ms[psth_mask, 165:240].sum(axis=1).astype(np.float64) if np.any(psth_mask) else counts_u_2ms[:, 165:240].sum(axis=1).astype(np.float64)
    sp_mu = float(np.mean(sp_ev))
    evoked_fano = float(np.var(sp_ev, ddof=1) / sp_mu) if (sp_ev.size >= 8 and sp_mu >= 0.2) else np.nan

    # Pooled fine kernel on all high-contrast trials for 2A
    fine_hc = np.mean(fine_2ms[all_hc], axis=0) if np.any(all_hc) else np.mean(fine_2ms, axis=0)

    kinetics = {
        "evoked_peak_z": evoked_peak_z,
        "evoked_early_z": evoked_early_z,
        "evoked_late_z": evoked_late_z,
        "suppression_index": suppression_idx,
        "peak_latency_ms": peak_latency_ms,
        "fwhm_ms": fwhm_ms,
        "contrast_gain": contrast_gain,
        "side_selectivity": side_selectivity,
        "evoked_fano": evoked_fano,
        "baseline_mu_hz": mu_all,
        "n_pref_hc_trials": int(np.sum(psth_mask)),
        "flip_side": float(flip_side),
    }
    return kinetics, psth_z.astype(np.float32), hc_z.astype(np.float32), surf_2d, fine_hc


def compute_kernel_lag_xcorr(
    exc_fine_hz: np.ndarray,
    inh_fine_hz: np.ndarray,
    max_lag_bins: int = 50,
    bin_ms: float = 2.0,
) -> tuple[dict[str, float], np.ndarray]:
    """Compute normalized lag cross-correlation R(lag = t_INH - t_EXC) on 2 ms kernels."""
    ek = gaussian_filter1d(exc_fine_hz.astype(np.float64), sigma=2.0)
    ik = gaussian_filter1d(inh_fine_hz.astype(np.float64), sigma=2.0)
    ek = ek - np.mean(ek)
    ik = ik - np.mean(ik)
    en = float(np.sqrt(np.sum(ek * ek)))
    in_ = float(np.sqrt(np.sum(ik * ik)))
    n_lags = 2 * max_lag_bins + 1
    if en < 1e-9 or in_ < 1e-9:
        return {
            "kernel_xcorr_peak": np.nan,
            "kernel_xcorr_lag_ms": np.nan,
            "kernel_xcorr_zero": np.nan,
            "kernel_xcorr_asym": np.nan,
        }, np.full(n_lags, np.nan, dtype=np.float32)

    lags = np.arange(-max_lag_bins, max_lag_bins + 1)
    r_curve = np.zeros(n_lags, dtype=np.float64)
    n_t = len(ek)
    denom = en * in_
    for li, m in enumerate(lags):
        if m >= 0:
            r_curve[li] = float(np.sum(ek[: n_t - m] * ik[m:])) / denom
        else:
            r_curve[li] = float(np.sum(ek[-m:] * ik[: n_t + m])) / denom

    peak_idx = int(np.argmax(r_curve))
    lags_ms = lags * bin_ms
    pos_m = (lags_ms >= 2.0) & (lags_ms <= 30.0)
    neg_m = (lags_ms <= -2.0) & (lags_ms >= -30.0)
    return {
        "kernel_xcorr_peak": float(r_curve[peak_idx]),
        "kernel_xcorr_lag_ms": float(lags_ms[peak_idx]),
        "kernel_xcorr_zero": float(r_curve[max_lag_bins]),
        "kernel_xcorr_asym": float(np.mean(r_curve[pos_m]) - np.mean(r_curve[neg_m])),
    }, r_curve.astype(np.float32)


def compute_shift_corrected_xcorr(
    exc_2ms: np.ndarray,
    inh_2ms: np.ndarray,
    strata: np.ndarray,
    max_lag_bins: int = 40,
) -> np.ndarray:
    """Contrast-stratum cyclic-shift-subtracted cross-correlation R(lag = t_INH - t_EXC).

    exc_2ms, inh_2ms: (T, N_bins) spike-count/rate matrices over a trial window.
    Returns normalized residual correlation curve of length (2 * max_lag_bins + 1).
    """
    n_t, n_b = exc_2ms.shape
    n_lags = 2 * max_lag_bins + 1
    if n_t < 10 or n_b <= 2 * max_lag_bins:
        return np.full(n_lags, np.nan, dtype=np.float32)

    # Subtract stratum mean first to stabilize residual std across strata
    e_res = np.empty_like(exc_2ms, dtype=np.float64)
    i_res = np.empty_like(inh_2ms, dtype=np.float64)
    num_acc = np.zeros(n_lags, dtype=np.float64)
    tot_pairs = 0

    for s_val in np.unique(strata):
        idx = np.where(strata == s_val)[0]
        if idx.size < 3:
            continue
        es = exc_2ms[idx].astype(np.float64)
        is_ = inh_2ms[idx].astype(np.float64)
        e_res[idx] = es - np.mean(es, axis=0, keepdims=True)
        i_res[idx] = is_ - np.mean(is_, axis=0, keepdims=True)
        is_shift = np.roll(is_, shift=-1, axis=0)

        # Exact lag correlation via inner sums over overlapping central region
        # lag m = t_INH - t_EXC in [-max_lag_bins, +max_lag_bins]
        e_center = es[:, max_lag_bins : n_b - max_lag_bins]  # length Lc = n_b - 2*M
        lc = e_center.shape[1]
        for li, m in enumerate(range(-max_lag_bins, max_lag_bins + 1)):
            i_slice = is_[:, max_lag_bins + m : max_lag_bins + m + lc]
            is_sh_slice = is_shift[:, max_lag_bins + m : max_lag_bins + m + lc]
            diff = np.sum(e_center * (i_slice - is_sh_slice))
            num_acc[li] += float(diff)
        tot_pairs += idx.size * lc

    if tot_pairs == 0:
        return np.full(n_lags, np.nan, dtype=np.float32)

    sd_e = float(np.sqrt(np.mean(e_res * e_res)))
    sd_i = float(np.sqrt(np.mean(i_res * i_res)))
    if sd_e < 1e-9 or sd_i < 1e-9:
        return np.full(n_lags, np.nan, dtype=np.float32)
    return (num_acc / (tot_pairs * sd_e * sd_i)).astype(np.float32)


def compute_shift_corrected_jpsth(
    exc_10ms: np.ndarray,
    inh_10ms: np.ndarray,
    strata: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Compute 40x40 shift-corrected JPSTH J[t_EXC, t_INH] across [-0.10, +0.30 s]."""
    n_t, n_b = exc_10ms.shape
    e_res = np.zeros_like(exc_10ms, dtype=np.float64)
    i_res = np.zeros_like(inh_10ms, dtype=np.float64)
    keep = np.zeros(n_t, dtype=bool)
    for s_val in np.unique(strata):
        idx = np.where(strata == s_val)[0]
        if idx.size < 3:
            continue
        es = exc_10ms[idx].astype(np.float64)
        is_ = inh_10ms[idx].astype(np.float64)
        e_res[idx] = es - np.mean(es, axis=0, keepdims=True)
        i_res[idx] = is_ - np.mean(is_, axis=0, keepdims=True)
        keep[idx] = True

    if int(np.sum(keep)) < 10:
        return np.full((n_b, n_b), np.nan, dtype=np.float32), np.nan, np.nan

    er = e_res[keep]
    ir = i_res[keep]
    esd = np.sqrt(np.sum(er * er, axis=0))
    isd = np.sqrt(np.sum(ir * ir, axis=0))
    cov = er.T @ ir
    den = np.outer(esd, isd)
    J = np.where(den > 1e-12, cov / np.maximum(den, 1e-12), np.nan)

    # Evoked bins for [-0.10, +0.30 s] at 10ms: idx=10 is t=0.00s -> [0.03, 0.20 s] is 13..30
    diag_vals = np.diag(J)[13:30]
    jpsth_diag_ev = float(np.nanmean(diag_vals)) if np.any(np.isfinite(diag_vals)) else np.nan

    # Asymmetry: causal INH(t) -> EXC(t+1..t+3 bins = +10..30 ms) minus reverse
    inh_to_exc, exc_to_inh = [], []
    for t in range(13, min(28, n_b - 3)):
        inh_to_exc.append(np.nanmean(J[t + 1 : t + 4, t]))
        exc_to_inh.append(np.nanmean(J[t, t + 1 : t + 4]))
    jpsth_asym = (
        float(np.nanmean(inh_to_exc) - np.nanmean(exc_to_inh))
        if (inh_to_exc and np.any(np.isfinite(inh_to_exc)) and np.any(np.isfinite(exc_to_inh)))
        else np.nan
    )
    return J.astype(np.float32), jpsth_diag_ev, jpsth_asym


def compute_inh_conditioned_exc_kernels(
    exc_10ms: np.ndarray,
    inh_pre_counts: np.ndarray,
    inh_early_counts: np.ndarray,
    aligned_c: np.ndarray,
) -> dict[str, Any]:
    """Condition EXC 10 ms kernels and 9x60 contrast-time surfaces on high vs low INH spike count."""
    n_t = exc_10ms.shape[0]
    exc_mean = exc_10ms.astype(np.float64)
    base_mu = float(np.mean(exc_mean[:, :20]))
    base_sd = max(float(np.std(np.mean(exc_mean[:, :20], axis=0))), 0.5)
    exc_z = (exc_mean - base_mu) / base_sd

    def _split_cond(mod_counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        high_k, low_k, weights = [], [], []
        surf_hi = np.full((len(CONTR_GRID), 60), np.nan, dtype=np.float32)
        surf_lo = np.full((len(CONTR_GRID), 60), np.nan, dtype=np.float32)
        z_mod = np.full(n_t, np.nan, dtype=np.float64)

        for ci, c_val in enumerate(CONTR_GRID):
            mc = np.isclose(aligned_c, c_val, atol=0.01)
            if np.sum(mc) < 6:
                continue
            v = mod_counts[mc].astype(np.float64)
            sd_v = float(np.std(v))
            if sd_v > 1e-12:
                z_mod[mc] = (v - np.mean(v)) / sd_v
            med = float(np.median(v))
            hi = mc & (mod_counts > med)
            lo = mc & (mod_counts <= med)
            if np.sum(hi) == 0 or np.sum(lo) == 0:
                hi = mc & (mod_counts >= med)
                lo = mc & (mod_counts < med)
            if np.sum(hi) >= 2 and np.sum(lo) >= 2:
                kh = np.mean(exc_z[hi], axis=0)
                kl = np.mean(exc_z[lo], axis=0)
                surf_hi[ci] = kh.astype(np.float32)
                surf_lo[ci] = kl.astype(np.float32)
                high_k.append(kh)
                low_k.append(kl)
                weights.append(float(np.sum(mc)))

        if not weights:
            return np.full(60, np.nan, dtype=np.float32), np.full((len(CONTR_GRID), 60), np.nan, dtype=np.float32), z_mod
        w = np.asarray(weights, dtype=np.float64)
        w /= np.sum(w)
        delta_1d = np.average(np.stack(high_k) - np.stack(low_k), axis=0, weights=w).astype(np.float32)
        return delta_1d, (surf_hi - surf_lo).astype(np.float32), z_mod

    dk_pre, surf_diff_pre, z_pre_inh = _split_cond(inh_pre_counts)
    dk_early, surf_diff_early, z_early_inh = _split_cond(inh_early_counts)

    # Contrast-residualized trial-level standardized regression slopes
    exc_early_tr = np.mean(exc_z[:, 23:32], axis=1)  # [0.03, 0.12 s]
    exc_late_tr = np.mean(exc_z[:, 32:55], axis=1)   # [0.12, 0.35 s]

    e_early_r = np.full(n_t, np.nan)
    e_late_r = np.full(n_t, np.nan)
    for c_val in CONTR_GRID:
        mc = np.isclose(aligned_c, c_val, atol=0.01)
        if np.sum(mc) >= 3:
            e_early_r[mc] = exc_early_tr[mc] - np.mean(exc_early_tr[mc])
            e_late_r[mc] = exc_late_tr[mc] - np.mean(exc_late_tr[mc])

    m1 = np.isfinite(z_pre_inh) & np.isfinite(e_early_r)
    if np.sum(m1) >= 20 and float(np.std(e_early_r[m1])) > 1e-9:
        y1 = e_early_r[m1] / float(np.std(e_early_r[m1]))
        x1 = z_pre_inh[m1]
        pre_inh_mod_early_exc = float(np.dot(x1, y1) / max(float(np.dot(x1, x1)), 1e-9))
    else:
        pre_inh_mod_early_exc = np.nan

    # Partial slope of early INH on late EXC controlling for early EXC
    m2 = np.isfinite(z_early_inh) & np.isfinite(e_early_r) & np.isfinite(e_late_r)
    if np.sum(m2) >= 25 and float(np.std(e_late_r[m2])) > 1e-9:
        y2 = e_late_r[m2] / float(np.std(e_late_r[m2]))
        X2 = np.column_stack([z_early_inh[m2], e_early_r[m2] / max(float(np.std(e_early_r[m2])), 1e-9)])
        try:
            beta2 = np.linalg.lstsq(X2, y2, rcond=None)[0]
            early_inh_mod_late_exc = float(beta2[0])
        except Exception:
            early_inh_mod_late_exc = np.nan
    else:
        early_inh_mod_late_exc = np.nan

    return {
        "delta_k_pre_inh": dk_pre,
        "delta_k_early_inh": dk_early,
        "surf_diff_pre_inh": surf_diff_pre,
        "pre_inh_mod_early_exc": pre_inh_mod_early_exc,
        "early_inh_mod_late_exc": early_inh_mod_late_exc,
        "high_minus_low_pre_inh_early_z": float(np.nanmean(dk_pre[23:32])) if np.any(np.isfinite(dk_pre[23:32])) else np.nan,
        "high_minus_low_early_inh_late_z": float(np.nanmean(dk_early[32:55])) if np.any(np.isfinite(dk_early[32:55])) else np.nan,
    }


def extract_stage2_7_kernels(
    cfg: dict[str, Any],
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Extract all unit stimulus kernels, 2D surfaces, EXC*INH xcorr, JPSTH, & INH-conditioned kernels."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    u_out = derived_dir / cfg["paths"].get("stage2_7_units_file", "ibl_asd_stage2_7_unit_kernels.parquet")
    p_out = derived_dir / cfg["paths"].get("stage2_7_probes_file", "ibl_asd_stage2_7_probe_interactions.parquet")
    npz_out = derived_dir / cfg["paths"].get("stage2_7_arrays_file", "ibl_asd_stage2_7_kernel_arrays.npz")

    if u_out.exists() and p_out.exists() and npz_out.exists() and not force_recompute:
        npz_d = np.load(npz_out, allow_pickle=False)
        return pd.read_parquet(u_out), pd.read_parquet(p_out), {k: npz_d[k] for k in npz_d.files}

    df_units = pd.read_parquet(derived_dir / cfg["paths"]["asd_units_file"]).copy()
    ctx_mask = (df_units["is_visual_cortex"] == True) | (df_units["is_frontal_cortex"] == True)
    df_units = df_units[ctx_mask].copy().reset_index(drop=True)

    cache_dir = Path(cfg["paths"]["ibl_cache_dir"])
    sessions, datasets = ensure_ibl_cache(cache_dir)

    unit_rows: list[dict[str, Any]] = []
    unit_psth_z: list[np.ndarray] = []
    unit_hc_z: list[np.ndarray] = []
    unit_surf_2d: list[np.ndarray] = []

    probe_rows: list[dict[str, Any]] = []
    probe_lag_xcorr: list[np.ndarray] = []
    probe_resid_ev: list[np.ndarray] = []
    probe_jpsth: list[np.ndarray] = []
    probe_dk_pre: list[np.ndarray] = []
    probe_dk_early: list[np.ndarray] = []
    probe_surf_diff: list[np.ndarray] = []

    trials_cache: dict[str, pd.DataFrame | None] = {}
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

        cl = np.array(tdf["contrastLeft"], dtype=np.float64, copy=True)
        cr = np.array(tdf["contrastRight"], dtype=np.float64, copy=True)
        stim_on = np.array(tdf["stimOn_times"], dtype=np.float64, copy=True)
        both_nan = np.isnan(cl) & np.isnan(cr)
        raw_sc = np.where(both_nan, np.nan, np.nan_to_num(cl, 0.0) - np.nan_to_num(cr, 0.0))
        valid_t = np.isfinite(stim_on) & np.isfinite(raw_sc)
        if int(np.sum(valid_t)) < 40:
            continue

        stim_v = stim_on[valid_t]
        sc_v = raw_sc[valid_t]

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

        # Single vectorized Numba pass: [-0.30, +0.40 s] at 2 ms -> 350 bins
        counts_3d = _bin_probe_spikes_2ms(sp_concat, sp_starts, sp_ends, stim_v, -0.30, 0.002, 350)

        # Determine 1-bit hemisphere flip strictly on odd high-contrast trials
        odd_m = (np.arange(len(sc_v)) % 2) == 1
        odd_l = odd_m & (sc_v >= 0.25)
        odd_r = odd_m & (sc_v <= -0.25)
        flip_side = 1.0
        if np.sum(odd_l) >= 5 and np.sum(odd_r) >= 5:
            # [-0.20, 0.00 s] = [50:150]; [0.03, 0.15 s] = [165:225]
            base_probe = counts_3d[:, :, 50:150].mean(axis=(0, 2))
            ev_probe = counts_3d[:, :, 165:225].mean(axis=(0, 2)) - base_probe
            if float(np.mean(ev_probe[odd_r])) > float(np.mean(ev_probe[odd_l])):
                flip_side = -1.0
        aligned_c = flip_side * sc_v

        fine_hc_list = []
        for ui in range(len(p_df)):
            r = p_df.iloc[ui]
            kin, pz, hcz, s2d, fhc = _kernel_kinetics_from_counts(
                counts_3d[ui], aligned_c, flip_side, sc_v
            )
            fine_hc_list.append(fhc)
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
                    **kin,
                }
            )
            unit_psth_z.append(pz)
            unit_hc_z.append(hcz)
            unit_surf_2d.append(s2d)

        fine_hc_arr = np.stack(fine_hc_list, axis=0)

        # Region-probe EXC x INH interactions (evaluate Visual & Frontal separately if dual)
        hc_trials = np.abs(aligned_c) >= 0.25
        _, hc_strata = np.unique(np.round(aligned_c[hc_trials], 6), return_inverse=True) if np.any(hc_trials) else (None, None)

        for reg_name, r_col in [("Visual", "is_visual_cortex"), ("Frontal", "is_frontal_cortex")]:
            rm = (p_df[r_col] == True).to_numpy()
            if int(np.sum(rm)) < 3:
                continue

            for label_src, pred_col in [("mm_raw", "pred_mm_raw"), ("wf_raw", "pred_wf_raw")]:
                preds = p_df[pred_col].to_numpy()
                exc_idx = np.where(rm & (preds == "EXC"))[0]
                if exc_idx.size < 2:
                    continue

                exc_fine_pool = np.mean(fine_hc_arr[exc_idx], axis=0)
                exc_10ms_pool = counts_3d[exc_idx][:, :, 50:350].sum(axis=0).reshape(len(stim_v), 60, 5).sum(axis=-1).astype(np.float64) * (100.0 / exc_idx.size)
                exc_2ms_base = counts_3d[exc_idx][:, :, 0:150].mean(axis=0)
                exc_2ms_ev = counts_3d[exc_idx][:, :, 150:300].mean(axis=0)
                exc_10ms_jp = counts_3d[exc_idx][:, :, 100:300].sum(axis=0).reshape(len(stim_v), 40, 5).sum(axis=-1).astype(np.float64) * (100.0 / exc_idx.size)

                for inh_sub, inh_set in [("INH", ["PV", "SST", "VIP"]), ("PV", ["PV"]), ("SST", ["SST"])]:
                    inh_idx = np.where(rm & np.isin(preds, inh_set))[0]
                    if inh_idx.size < 1:
                        continue

                    inh_fine_pool = np.mean(fine_hc_arr[inh_idx], axis=0)
                    k_res, r_lag = compute_kernel_lag_xcorr(exc_fine_pool, inh_fine_pool)

                    # Shift-corrected residual coupling & 40x40 JPSTH on high-contrast trials
                    inh_2ms_base = counts_3d[inh_idx][:, :, 0:150].mean(axis=0)
                    inh_2ms_ev = counts_3d[inh_idx][:, :, 150:300].mean(axis=0)
                    inh_10ms_jp = counts_3d[inh_idx][:, :, 100:300].sum(axis=0).reshape(len(stim_v), 40, 5).sum(axis=-1).astype(np.float64) * (100.0 / inh_idx.size)

                    if hc_strata is not None and int(np.sum(hc_trials)) >= 12:
                        rc_base = compute_shift_corrected_xcorr(exc_2ms_base[hc_trials], inh_2ms_base[hc_trials], hc_strata, max_lag_bins=40)
                        rc_ev = compute_shift_corrected_xcorr(exc_2ms_ev[hc_trials], inh_2ms_ev[hc_trials], hc_strata, max_lag_bins=40)
                        J_mat, j_diag, j_asym = compute_shift_corrected_jpsth(exc_10ms_jp[hc_trials], inh_10ms_jp[hc_trials], hc_strata)
                    else:
                        rc_base = np.full(81, np.nan, dtype=np.float32)
                        rc_ev = np.full(81, np.nan, dtype=np.float32)
                        J_mat, j_diag, j_asym = np.full((40, 40), np.nan, dtype=np.float32), np.nan, np.nan

                    lags_rc = np.arange(-40, 41) * 2.0
                    m_z = np.abs(lags_rc) <= 6.0
                    m_f = (lags_rc >= 2.0) & (lags_rc <= 16.0)
                    m_b = (lags_rc <= -2.0) & (lags_rc >= -16.0)
                    rz_ev = float(np.nanmean(rc_ev[m_z])) if np.any(np.isfinite(rc_ev[m_z])) else np.nan
                    rz_ba = float(np.nanmean(rc_base[m_z])) if np.any(np.isfinite(rc_base[m_z])) else np.nan

                    # Inhibitory-spike-conditioned EXC kernels across ALL aligned contrasts
                    inh_pre_cnt = counts_3d[inh_idx][:, :, 100:150].sum(axis=(0, 2))
                    inh_early_cnt = counts_3d[inh_idx][:, :, 150:200].sum(axis=(0, 2))
                    cond_res = compute_inh_conditioned_exc_kernels(exc_10ms_pool, inh_pre_cnt, inh_early_cnt, aligned_c)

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
                            "n_trials": int(len(stim_v)),
                            **k_res,
                            "resid_xcorr_zero_evoked": rz_ev,
                            "resid_xcorr_fwd_evoked": float(np.nanmean(rc_ev[m_f])) if np.any(np.isfinite(rc_ev[m_f])) else np.nan,
                            "resid_xcorr_fb_evoked": float(np.nanmean(rc_ev[m_b])) if np.any(np.isfinite(rc_ev[m_b])) else np.nan,
                            "resid_xcorr_zero_base": rz_ba,
                            "stim_recruited_coupling": float(rz_ev - rz_ba) if (np.isfinite(rz_ev) and np.isfinite(rz_ba)) else np.nan,
                            "jpsth_diag_evoked": j_diag,
                            "jpsth_asym_evoked": j_asym,
                            "pre_inh_mod_early_exc": cond_res["pre_inh_mod_early_exc"],
                            "early_inh_mod_late_exc": cond_res["early_inh_mod_late_exc"],
                            "high_minus_low_pre_inh_early_z": cond_res["high_minus_low_pre_inh_early_z"],
                            "high_minus_low_early_inh_late_z": cond_res["high_minus_low_early_inh_late_z"],
                        }
                    )
                    probe_lag_xcorr.append(r_lag)
                    probe_resid_ev.append(rc_ev)
                    probe_jpsth.append(J_mat)
                    probe_dk_pre.append(cond_res["delta_k_pre_inh"])
                    probe_dk_early.append(cond_res["delta_k_early_inh"])
                    probe_surf_diff.append(cond_res["surf_diff_pre_inh"])

        if (p_idx + 1) % 30 == 0 or (p_idx + 1) == len(unique_probes):
            print(f"  Stage 2.7 kernels & xcorr: {p_idx + 1}/{len(unique_probes)} probes")

    u_df = pd.DataFrame(unit_rows)
    p_df_out = pd.DataFrame(probe_rows)
    arrays = {
        "unit_psth_z": np.stack(unit_psth_z, axis=0),
        "unit_hc_z": np.stack(unit_hc_z, axis=0),
        "unit_surf_2d": np.stack(unit_surf_2d, axis=0),
        "probe_lag_xcorr": np.stack(probe_lag_xcorr, axis=0),
        "probe_resid_ev": np.stack(probe_resid_ev, axis=0),
        "probe_jpsth": np.stack(probe_jpsth, axis=0),
        "probe_dk_pre": np.stack(probe_dk_pre, axis=0),
        "probe_dk_early": np.stack(probe_dk_early, axis=0),
        "probe_surf_diff": np.stack(probe_surf_diff, axis=0),
    }

    u_df.to_parquet(u_out, index=False)
    p_df_out.to_parquet(p_out, index=False)
    np.savez_compressed(npz_out, **arrays)
    print(f"Saved Stage 2.7 kernels: {len(u_df)} units -> {u_out} | {len(p_df_out)} probe interactions -> {p_out}")
    return u_df, p_df_out, arrays
