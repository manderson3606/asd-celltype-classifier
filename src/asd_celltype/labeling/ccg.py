"""Numba-accelerated short-latency pairwise CCG computation and synapse classification."""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from scipy.signal import fftconvolve
from scipy.stats import poisson


@njit
def _compute_pair_ccg_counts(
    pre_times: np.ndarray,
    post_times: np.ndarray,
    max_lag_s: float,
    bin_size_s: float,
    n_bins: int,
) -> np.ndarray:
    """Two-pointer exact histogram of (post_time - pre_time) in [-max_lag_s, +max_lag_s]."""
    counts = np.zeros(n_bins, dtype=np.int32)
    n_pre = pre_times.shape[0]
    n_post = post_times.shape[0]
    if n_pre == 0 or n_post == 0:
        return counts

    start_j = 0
    inv_bin = 1.0 / bin_size_s
    half_width = max_lag_s + 0.5 * bin_size_s

    for i in range(n_pre):
        t_pre = pre_times[i]
        lo = t_pre - half_width
        hi = t_pre + half_width
        while start_j < n_post and post_times[start_j] < lo:
            start_j += 1
        j = start_j
        while j < n_post and post_times[j] <= hi:
            dt = post_times[j] - t_pre
            b = int(np.floor((dt + half_width) * inv_bin))
            if 0 <= b < n_bins:
                counts[b] += 1
            j += 1
    return counts


def _hollow_gaussian_kernel(sigma_bins: float) -> np.ndarray:
    """Build normalized 1D hollow Gaussian kernel (zero center weight)."""
    half = max(3, int(np.ceil(3.0 * sigma_bins)))
    x = np.arange(-half, half + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_bins) ** 2)
    k[half] = 0.0
    k /= k.sum()
    return k


def _jitter_baseline(counts: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve CCG counts with hollow Gaussian kernel, compensating boundary mass."""
    ones = np.ones_like(counts, dtype=np.float64)
    norm = fftconvolve(ones, kernel, mode="same")
    smooth = fftconvolve(counts.astype(np.float64), kernel, mode="same")
    baseline = np.where(norm > 1e-6, smooth / norm, np.mean(counts))
    return np.maximum(baseline, 1e-3)


def analyze_session_ccgs(
    spike_times_by_unit: dict[Any, np.ndarray],
    unit_groups: dict[Any, Any] | None = None,
    cfg_ccg: dict[str, Any] | None = None,
    return_edges: bool = False,
) -> dict[Any, dict[str, Any]] | tuple[dict[Any, dict[str, Any]], list[dict[str, Any]]]:
    """Compute short-latency monosynaptic CCG metrics for all units within each probe/group.

    Parameters
    ----------
    spike_times_by_unit : mapping unit_id -> sorted 1D spike times in seconds
    unit_groups : optional mapping unit_id -> probe_id (pairs only tested within same probe)
    cfg_ccg : config dict from cfg['ccg']
    return_edges : if True, also return list of significant monosynaptic edge dicts

    Returns
    -------
    Per-unit summary dict (and edge list when return_edges=True).
    """
    p = cfg_ccg or {}
    max_lag_ms = float(p.get("max_lag_ms", 25.0))
    bin_size_ms = float(p.get("bin_size_ms", 0.5))
    jitter_sigma_ms = float(p.get("jitter_sigma_ms", 5.0))
    mono_lo, mono_hi = p.get("monosynaptic_window_ms", [1.0, 4.0])
    exc_z_thr = float(p.get("exc_z_threshold", 4.5))
    exc_p_thr = float(p.get("exc_p_threshold", 1e-4))
    exc_min_ratio = float(p.get("exc_min_ratio", 2.0))
    inh_z_thr = float(p.get("inh_z_threshold", -4.0))
    inh_p_thr = float(p.get("inh_p_threshold", 1e-3))
    inh_min_base = float(p.get("inh_min_baseline_count", 10.0))

    n_half = int(round(max_lag_ms / bin_size_ms))
    n_bins = 2 * n_half + 1
    lags_ms = np.linspace(-max_lag_ms, max_lag_ms, n_bins)
    mono_pos_mask = (lags_ms >= mono_lo) & (lags_ms <= mono_hi)
    mono_neg_mask = (lags_ms <= -mono_lo) & (lags_ms >= -mono_hi)
    zero_mask = np.abs(lags_ms) <= 0.5

    kernel = _hollow_gaussian_kernel(jitter_sigma_ms / bin_size_ms)
    max_lag_s = max_lag_ms / 1000.0
    bin_size_s = bin_size_ms / 1000.0

    # Group units by probe so we only compute physically co-located pairs
    groups: dict[Any, list[Any]] = {}
    for uid in spike_times_by_unit:
        gid = unit_groups[uid] if unit_groups is not None else "all"
        groups.setdefault(gid, []).append(uid)

    results: dict[Any, dict[str, Any]] = {
        uid: {
            "n_exc_targets": 0,
            "n_inh_targets": 0,
            "max_exc_z": 0.0,
            "min_inh_z": 0.0,
            "ccg_label": "NONE",
        }
        for uid in spike_times_by_unit
    }

    sorted_spikes = {
        uid: np.ascontiguousarray(np.sort(st.astype(np.float64)))
        for uid, st in spike_times_by_unit.items()
    }
    edges: list[dict[str, Any]] = []

    for gid, uids in groups.items():
        n = len(uids)
        if n < 2:
            continue
        for i in range(n):
            u_pre = uids[i]
            st_pre = sorted_spikes[u_pre]
            if st_pre.size < 50:
                continue
            for j in range(i + 1, n):
                u_post = uids[j]
                st_post = sorted_spikes[u_post]
                if st_post.size < 50:
                    continue

                # Compute CCG(pre -> post) once; CCG(post -> pre) is exact reversal
                counts_fwd = _compute_pair_ccg_counts(
                    st_pre, st_post, max_lag_s, bin_size_s, n_bins
                )
                if counts_fwd.sum() < 20:
                    continue

                # Mask zero-lag bin before computing jitter baseline to avoid co-detection bias
                counts_clean = counts_fwd.astype(np.float64)
                counts_clean[zero_mask] = np.median(counts_clean[~zero_mask])
                base_fwd = _jitter_baseline(counts_clean, kernel)

                for direction, target, c_arr, b_arr in (
                    (u_pre, u_post, counts_fwd, base_fwd),
                    (u_post, u_pre, counts_fwd[::-1], base_fwd[::-1]),
                ):
                    c_pos = c_arr[mono_pos_mask]
                    b_pos = b_arr[mono_pos_mask]
                    c_neg = c_arr[mono_neg_mask]
                    b_neg = b_arr[mono_neg_mask]
                    c_zero = c_arr[zero_mask]
                    b_zero = b_arr[zero_mask]

                    z_pos = (c_pos - b_pos) / np.sqrt(np.maximum(b_pos, 1.0))
                    z_neg = (c_neg - b_neg) / np.sqrt(np.maximum(b_neg, 1.0))
                    z_zero = (c_zero - b_zero) / np.sqrt(np.maximum(b_zero, 1.0))
                    max_idx = int(np.argmax(z_pos))
                    best_exc_z = float(z_pos[max_idx])
                    best_exc_ratio = float(c_pos[max_idx] / np.maximum(b_pos[max_idx], 1e-3))

                    if best_exc_z > results[direction]["max_exc_z"]:
                        results[direction]["max_exc_z"] = best_exc_z

                    is_exc_pair = False
                    # Excitatory synapse criterion + asymmetry over anti-causal window
                    if (
                        best_exc_z >= exc_z_thr
                        and best_exc_ratio >= exc_min_ratio
                        and c_pos[max_idx] >= 1.2 * float(np.max(c_neg))
                    ):
                        p_exc = float(poisson.sf(int(c_pos[max_idx]) - 1, float(b_pos[max_idx])))
                        if p_exc <= exc_p_thr:
                            results[direction]["n_exc_targets"] += 1
                            is_exc_pair = True
                            if return_edges:
                                edges.append(
                                    {
                                        "group": gid,
                                        "pre_unit": direction,
                                        "post_unit": target,
                                        "sign": "EXC",
                                        "z_score": best_exc_z,
                                        "p_value": p_exc,
                                        "ratio": best_exc_ratio,
                                    }
                                )

                    # Inhibitory trough criterion (requires sufficient baseline rate;
                    # suppress when pair shows symmetric network-burst synchrony)
                    no_sync_burst = (
                        best_exc_z < 3.5
                        and float(np.max(z_neg)) < 3.5
                        and float(np.max(z_zero)) < 5.0
                    )
                    if not is_exc_pair and no_sync_burst:
                        outer_mask = np.abs(lags_ms) >= 10.0
                        outer_med = float(np.median(c_arr[outer_mask]))
                        b_inh = np.minimum(b_pos, max(outer_med * 1.25, 1.0))
                        valid_inh = b_inh >= inh_min_base
                        if np.any(valid_inh):
                            z_inh = np.where(
                                valid_inh,
                                (c_pos - b_inh) / np.sqrt(np.maximum(b_inh, 1.0)),
                                0.0,
                            )
                            min_idx = int(np.argmin(z_inh))
                            best_inh_z = float(z_inh[min_idx])
                            if best_inh_z < results[direction]["min_inh_z"]:
                                results[direction]["min_inh_z"] = best_inh_z
                            if best_inh_z <= inh_z_thr and c_pos[min_idx] <= 0.75 * b_inh[min_idx]:
                                p_inh = float(poisson.cdf(int(c_pos[min_idx]), float(b_inh[min_idx])))
                                if p_inh <= inh_p_thr:
                                    results[direction]["n_inh_targets"] += 1
                                    if return_edges:
                                        edges.append(
                                            {
                                                "group": gid,
                                                "pre_unit": direction,
                                                "post_unit": target,
                                                "sign": "INH",
                                                "z_score": best_inh_z,
                                                "p_value": p_inh,
                                                "ratio": float(c_pos[min_idx] / np.maximum(b_inh[min_idx], 1e-3)),
                                            }
                                        )

    for uid, res in results.items():
        if res["n_exc_targets"] >= 1 and res["n_inh_targets"] == 0:
            res["ccg_label"] = "EXC_CCG"
        elif res["n_inh_targets"] >= 1 and res["n_exc_targets"] == 0:
            res["ccg_label"] = "INH_CCG"
        elif res["n_exc_targets"] >= 2 and res["n_inh_targets"] == 1:
            res["ccg_label"] = "EXC_CCG"
        elif res["n_inh_targets"] >= 2 and res["n_exc_targets"] == 1:
            res["ccg_label"] = "INH_CCG"

    if return_edges:
        return results, edges
    return results
