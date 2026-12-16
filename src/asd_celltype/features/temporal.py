"""Numba-accelerated temporal spike-train features: 3D ACG, ISI stats, LV_R, bursting."""

from __future__ import annotations

import numpy as np
from numba import njit


# 40 log-spaced lag edges from 1 ms to 1000 ms (41 edges -> 40 bins)
LOG_ACG_EDGES_S = np.logspace(np.log10(0.001), np.log10(1.0), 41)


@njit
def _compute_3d_acg_numba(
    spike_times: np.ndarray,
    edges_s: np.ndarray,
    n_rate_bins: int = 5,
) -> np.ndarray:
    """Compute firing-rate-conditioned log-spaced 3D autocorrelogram (n_rate_bins x n_lags).

    Each reference spike is assigned to a firing-rate quantile bin based on its local
    5-ISI firing rate, then log-spaced autocorrelogram counts are normalized to Hz.
    """
    n_lags = edges_s.shape[0] - 1
    out = np.zeros((n_rate_bins, n_lags), dtype=np.float64)
    n = spike_times.shape[0]
    if n < 10:
        return out

    # Local instantaneous rate per spike using +/- 2 neighbors (fallback to global rate at ends)
    local_rates = np.empty(n, dtype=np.float64)
    total_dur = max(spike_times[-1] - spike_times[0], 1e-3)
    global_rate = n / total_dur
    for i in range(n):
        lo_i = max(0, i - 2)
        hi_i = min(n - 1, i + 2)
        dt = spike_times[hi_i] - spike_times[lo_i]
        if dt > 1e-6 and hi_i > lo_i:
            local_rates[i] = (hi_i - lo_i) / dt
        else:
            local_rates[i] = global_rate

    # Assign each spike to a firing-rate quantile bin
    order = np.argsort(local_rates)
    rate_bin = np.empty(n, dtype=np.int64)
    for rank in range(n):
        b = (rank * n_rate_bins) // n
        if b >= n_rate_bins:
            b = n_rate_bins - 1
        rate_bin[order[rank]] = b

    bin_counts = np.zeros(n_rate_bins, dtype=np.int64)
    max_lag = edges_s[-1]
    min_lag = edges_s[0]

    for i in range(n):
        t_i = spike_times[i]
        rb = rate_bin[i]
        bin_counts[rb] += 1
        # Forward lags only (symmetric ACG; avoids double counting and checks causal lag)
        j = i + 1
        while j < n:
            dt = spike_times[j] - t_i
            if dt > max_lag:
                break
            if dt >= min_lag:
                # Binary search in edges_s
                lo = 0
                hi = n_lags
                while lo < hi:
                    mid = (lo + hi) // 2
                    if edges_s[mid + 1] <= dt:
                        lo = mid + 1
                    else:
                        hi = mid
                if 0 <= lo < n_lags:
                    out[rb, lo] += 1.0
            j += 1

    # Normalize each cell to conditional firing rate (Hz)
    for rb in range(n_rate_bins):
        denom = max(bin_counts[rb], 1)
        for lb in range(n_lags):
            width = edges_s[lb + 1] - edges_s[lb]
            out[rb, lb] = out[rb, lb] / (denom * width)
    return out


@njit
def _compute_lvr_numba(isis: np.ndarray, refractory_s: float = 0.005) -> float:
    """Revised local variation LV_R (Shinomoto et al., 2009)."""
    m = isis.shape[0]
    if m < 2:
        return np.nan
    acc = 0.0
    valid = 0
    for i in range(m - 1):
        a = isis[i]
        b = isis[i + 1]
        s = a + b
        if s > 1e-9:
            term1 = 1.0 - (4.0 * a * b) / (s * s)
            term2 = 1.0 + (4.0 * refractory_s) / s
            acc += term1 * term2
            valid += 1
    if valid == 0:
        return np.nan
    return (3.0 / valid) * acc


def extract_temporal_features(
    spike_times: np.ndarray,
    session_duration_s: float | None = None,
) -> dict[str, float]:
    """Extract firing rate, ISI, burst, LV_R, 1D ACG, and 3D ACG summary features."""
    st = np.ascontiguousarray(np.sort(np.asarray(spike_times, dtype=np.float64)))
    n = st.size
    if n < 5:
        out = {
            "firing_rate_hz": 0.0,
            "log10_firing_rate": -3.0,
            "isi_median_ms": np.nan,
            "isi_iqr_ms": np.nan,
            "cv_isi": np.nan,
            "lvr": np.nan,
            "burst_index_6ms": np.nan,
            "burst_index_10ms": np.nan,
            "refractory_period_ms": np.nan,
            "acg_burst_ratio": np.nan,
            "acg_rebound_ms": np.nan,
        }
        for k in range(40):
            out[f"acg1d_{k:02d}"] = 0.0
        for rb in range(5):
            for c in range(8):
                out[f"acg3d_r{rb}_b{c}"] = 0.0
        return out

    dur = (
        float(session_duration_s)
        if session_duration_s is not None and session_duration_s > 0
        else max(float(st[-1] - st[0]), 1.0)
    )
    fr = n / dur
    isis = np.diff(st)
    isis_pos = isis[isis > 0]

    isi_med_ms = float(np.median(isis_pos) * 1000.0) if isis_pos.size else np.nan
    isi_iqr_ms = (
        float((np.percentile(isis_pos, 75) - np.percentile(isis_pos, 25)) * 1000.0)
        if isis_pos.size
        else np.nan
    )
    cv_isi = (
        float(np.std(isis_pos) / np.mean(isis_pos))
        if isis_pos.size > 1 and np.mean(isis_pos) > 0
        else np.nan
    )
    lvr = float(_compute_lvr_numba(isis_pos, 0.005))
    burst_6 = float(np.mean(isis_pos < 0.006)) if isis_pos.size else np.nan
    burst_10 = float(np.mean(isis_pos < 0.010)) if isis_pos.size else np.nan

    acg3d = _compute_3d_acg_numba(st, LOG_ACG_EDGES_S, 5)
    # 1D log-spaced ACG averaged across firing-rate quantiles, normalized by mean rate
    acg1d = np.mean(acg3d, axis=0)
    norm_factor = max(float(np.mean(acg1d[25:])), fr, 0.1)
    acg1d_norm = acg1d / norm_factor

    # Coarse 3D ACG block features (5 rate quantiles x 8 coarse log-lag bands = 40 features)
    # Plus normalized ratio relative to asymptotic tail so shape is separable from overall rate
    acg3d_norm = np.log1p(acg3d)
    lag_centers_ms = 1000.0 * np.sqrt(LOG_ACG_EDGES_S[:-1] * LOG_ACG_EDGES_S[1:])

    # Refractory period estimate: first lag where 1D ACG reaches 50% of tail
    above_half = np.where(acg1d_norm >= 0.5)[0]
    refractory_ms = float(lag_centers_ms[above_half[0]]) if above_half.size else 1000.0

    # Burst ratio: early (2-8 ms) vs intermediate (20-100 ms) ACG
    early_mask = (lag_centers_ms >= 2.0) & (lag_centers_ms <= 8.0)
    mid_mask = (lag_centers_ms >= 20.0) & (lag_centers_ms <= 100.0)
    acg_burst_ratio = float(
        (np.mean(acg1d[early_mask]) + 0.1) / (np.mean(acg1d[mid_mask]) + 0.1)
    )
    peak_idx = int(np.argmax(acg1d[:30]))
    acg_rebound_ms = float(lag_centers_ms[peak_idx])

    out: dict[str, float] = {
        "firing_rate_hz": float(fr),
        "log10_firing_rate": float(np.log10(max(fr, 1e-3))),
        "isi_median_ms": isi_med_ms,
        "isi_iqr_ms": isi_iqr_ms,
        "cv_isi": cv_isi,
        "lvr": lvr,
        "burst_index_6ms": burst_6,
        "burst_index_10ms": burst_10,
        "refractory_period_ms": refractory_ms,
        "acg_burst_ratio": acg_burst_ratio,
        "acg_rebound_ms": acg_rebound_ms,
    }
    for k in range(40):
        out[f"acg1d_{k:02d}"] = float(acg1d_norm[k])
    for rb in range(5):
        for c in range(8):
            block = acg3d_norm[rb, c * 5 : (c + 1) * 5]
            out[f"acg3d_r{rb}_b{c}"] = float(np.mean(block))
    return out
