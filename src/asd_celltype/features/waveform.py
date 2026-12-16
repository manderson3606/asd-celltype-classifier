"""Cross-lab waveform alignment (300 Hz causal Butterworth) and 1D/2D feature extraction."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, lfilter


def simulate_ibl_butterworth(
    waveform: np.ndarray,
    fs: float = 30000.0,
    cutoff_hz: float = 300.0,
    order: int = 1,
) -> np.ndarray:
    """Apply IBL's causal high-pass Butterworth filter to a 1D or 2D (samples x channels) waveform.

    Left-pads with 100 samples of the initial baseline to avoid edge step transients.
    """
    arr = np.asarray(waveform, dtype=np.float64)
    nyq = 0.5 * fs
    b, a = butter(order, cutoff_hz / nyq, btype="high")
    pad_len = 100
    if arr.ndim == 1:
        baseline = float(np.mean(arr[: min(5, arr.size)]))
        padded = np.concatenate([np.full(pad_len, baseline, dtype=np.float64), arr])
        filtered = lfilter(b, a, padded)
        return filtered[pad_len:]
    if arr.ndim == 2:
        baseline = np.mean(arr[: min(5, arr.shape[0]), :], axis=0, keepdims=True)
        pad_block = np.repeat(baseline, pad_len, axis=0)
        padded = np.vstack([pad_block, arr])
        filtered = lfilter(b, a, padded, axis=0)
        return filtered[pad_len:, :]
    raise ValueError(f"Expected 1D or 2D waveform, got shape {arr.shape}")


def _extract_1d_metrics(
    wf_1d: np.ndarray,
    fs: float = 30000.0,
    upsample: int = 4,
    prefix: str = "wf_",
) -> tuple[dict[str, float], np.ndarray]:
    """Extract peak-normalized 1D biophysical metrics and a 60-sample aligned snippet."""
    w = np.asarray(wf_1d, dtype=np.float64)
    # Subtract initial baseline (first 5 samples)
    w = w - np.mean(w[: min(5, w.size)])

    min_val = float(np.min(w))
    max_val = float(np.max(w))
    is_positive_spike = float(max_val > abs(min_val))
    trough_abs = max(abs(min_val), 1e-12)

    # Upsample with cubic spline for sub-sample precision
    n_orig = w.size
    t_orig = np.arange(n_orig, dtype=np.float64) / fs * 1000.0  # ms
    dt_up_ms = 1000.0 / (fs * upsample)
    t_up = np.arange(0.0, t_orig[-1] + 1e-9, dt_up_ms)
    cs = CubicSpline(t_orig, w)
    w_up = cs(t_up)

    # Normalize so trough = -1.0
    trough_idx = int(np.argmin(w_up))
    scale = abs(float(w_up[trough_idx]))
    if scale < 1e-12:
        scale = trough_abs
    w_norm = w_up / scale

    t_trough = t_up[trough_idx]

    # Post-trough peak (repolarization peak)
    post = w_norm[trough_idx:]
    if post.size > 1:
        post_rel_idx = int(np.argmax(post))
        post_peak_idx = trough_idx + post_rel_idx
        post_peak_val = float(w_norm[post_peak_idx])
        duration_ms = float(t_up[post_peak_idx] - t_trough)
    else:
        post_peak_idx = trough_idx
        post_peak_val = 0.0
        duration_ms = 0.0

    # Pre-trough peak
    pre = w_norm[: max(trough_idx, 1)]
    pre_peak_val = float(np.max(pre)) if pre.size else 0.0
    asymmetry = (post_peak_val - pre_peak_val) / (abs(post_peak_val) + abs(pre_peak_val) + 1e-6)

    # Half-width at -0.5 amplitude around trough
    below_half = np.where(w_norm <= -0.5)[0]
    # Keep contiguous segment containing trough_idx
    if below_half.size > 0:
        left = trough_idx
        while left > 0 and w_norm[left - 1] <= -0.5:
            left -= 1
        right = trough_idx
        while right < w_norm.size - 1 and w_norm[right + 1] <= -0.5:
            right += 1
        halfwidth_ms = float(t_up[right] - t_up[left])
    else:
        halfwidth_ms = 0.0

    # Repolarization slope: linear fit from trough to post-peak (or 0.25 ms post-trough)
    end_rep = post_peak_idx if post_peak_idx > trough_idx + 2 else min(w_norm.size - 1, trough_idx + upsample * 8)
    if end_rep > trough_idx + 1:
        t_seg = t_up[trough_idx : end_rep + 1] - t_trough
        y_seg = w_norm[trough_idx : end_rep + 1]
        repol_slope = float(np.polyfit(t_seg, y_seg, 1)[0])
    else:
        repol_slope = 0.0

    # Recovery slope: linear fit over 0.5 ms after post-trough peak
    rec_span = int(round(0.5 / dt_up_ms))
    rec_end = min(w_norm.size - 1, post_peak_idx + rec_span)
    if rec_end > post_peak_idx + 2:
        t_seg = t_up[post_peak_idx : rec_end + 1] - t_up[post_peak_idx]
        y_seg = w_norm[post_peak_idx : rec_end + 1]
        recovery_slope = float(np.polyfit(t_seg, y_seg, 1)[0])
    else:
        recovery_slope = 0.0

    # Trough sharpness (2nd derivative around trough)
    if 2 <= trough_idx < w_norm.size - 2:
        d2 = float((w_norm[trough_idx + 2] - 2.0 * w_norm[trough_idx] + w_norm[trough_idx - 2]) / ((2.0 * dt_up_ms) ** 2))
    else:
        d2 = 0.0

    # Fixed-length 60-sample (2.0 ms at 30 kHz) snippet centered on trough (-0.7 ms to +1.3 ms)
    target_t = t_trough + np.linspace(-0.7, 1.3, 60)
    snippet = np.interp(target_t, t_up, w_norm, left=w_norm[0], right=w_norm[-1])

    metrics = {
        f"{prefix}is_positive_spike": is_positive_spike,
        f"{prefix}trough_uv": float(abs(min_val)),
        f"{prefix}duration_ms": duration_ms,
        f"{prefix}halfwidth_ms": halfwidth_ms,
        f"{prefix}pt_ratio": post_peak_val,
        f"{prefix}pre_peak_ratio": pre_peak_val,
        f"{prefix}asymmetry": float(asymmetry),
        f"{prefix}repolarization_slope": repol_slope,
        f"{prefix}recovery_slope": recovery_slope,
        f"{prefix}trough_2nd_deriv": d2,
    }
    return metrics, snippet


def extract_2d_spatial_features(
    wf_2d: np.ndarray,
    channel_y_um: np.ndarray,
    peak_ch_local_idx: int = 0,
    fs: float = 30000.0,
    spread_frac: float = 0.12,
) -> dict[str, float]:
    """Extract 2D multi-channel spatial spread and upward/downward propagation velocities.

    Parameters
    ----------
    wf_2d : (n_samples, n_channels) mean waveform array
    channel_y_um : (n_channels,) vertical position along shank in micrometers (larger = more dorsal)
    """
    w = np.asarray(wf_2d, dtype=np.float64)
    y = np.asarray(channel_y_um, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] < 2:
        return {
            "spatial_spread_um": 0.0,
            "velocity_above_um_ms": np.nan,
            "velocity_below_um_ms": np.nan,
        }

    # Baseline-subtract each channel
    w = w - np.mean(w[: min(5, w.shape[0]), :], axis=0, keepdims=True)
    ptp = np.max(w, axis=0) - np.min(w, axis=0)
    max_ptp = float(np.max(ptp))
    if max_ptp < 1e-12:
        return {
            "spatial_spread_um": 0.0,
            "velocity_above_um_ms": np.nan,
            "velocity_below_um_ms": np.nan,
        }

    # Spread: vertical span across channels exceeding spread_frac * max_ptp
    active = ptp >= (spread_frac * max_ptp)
    if np.sum(active) >= 2:
        spread_um = float(np.max(y[active]) - np.min(y[active]))
    else:
        spread_um = 0.0

    # Propagation velocity above & below peak channel
    y_peak = float(y[peak_ch_local_idx])
    trough_times_ms = np.argmin(w, axis=0) / fs * 1000.0
    t_peak = float(trough_times_ms[peak_ch_local_idx])

    above_mask = active & (y > y_peak + 5.0)
    below_mask = active & (y < y_peak - 5.0)

    def _fit_vel(mask: np.ndarray) -> float:
        if np.sum(mask) < 3:
            return np.nan
        dy = y[mask] - y_peak
        dt = trough_times_ms[mask] - t_peak
        if np.std(dy) < 1e-6:
            return np.nan
        # Slope dt / dy (ms / um), invert if non-zero -> um / ms
        slope = float(np.polyfit(dy, dt, 1)[0])
        if abs(slope) < 1e-6:
            return np.nan
        return float(1.0 / slope)

    return {
        "spatial_spread_um": spread_um,
        "velocity_above_um_ms": _fit_vel(above_mask),
        "velocity_below_um_ms": _fit_vel(below_mask),
    }


def extract_waveform_features(
    wf_2d: np.ndarray,
    channel_y_um: np.ndarray | None = None,
    peak_ch_local_idx: int = 0,
    fs: float = 30000.0,
    apply_butterworth: bool = False,
    cutoff_hz: float = 300.0,
    butter_order: int = 1,
    upsample: int = 4,
    spread_frac: float = 0.12,
    include_raw_comparison: bool = False,
) -> dict[str, float]:
    """Full 1D + 2D waveform feature extractor with optional causal Butterworth alignment."""
    arr = np.asarray(wf_2d, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]

    # Raw 1D peak waveform
    wf_1d_raw = arr[:, peak_ch_local_idx]
    if apply_butterworth:
        arr_aligned = simulate_ibl_butterworth(arr, fs=fs, cutoff_hz=cutoff_hz, order=butter_order)
    else:
        arr_aligned = arr

    wf_1d_aligned = arr_aligned[:, peak_ch_local_idx]
    metrics, snippet = _extract_1d_metrics(wf_1d_aligned, fs=fs, upsample=upsample, prefix="wf_")

    if include_raw_comparison and apply_butterworth:
        raw_metrics, _ = _extract_1d_metrics(wf_1d_raw, fs=fs, upsample=upsample, prefix="wf_raw_")
        metrics.update(raw_metrics)

    if channel_y_um is not None:
        spatial = extract_2d_spatial_features(
            arr_aligned,
            channel_y_um=channel_y_um,
            peak_ch_local_idx=peak_ch_local_idx,
            fs=fs,
            spread_frac=spread_frac,
        )
    else:
        spatial = {
            "spatial_spread_um": np.nan,
            "velocity_above_um_ms": np.nan,
            "velocity_below_um_ms": np.nan,
        }
    metrics.update(spatial)

    # Store 60-sample aligned snippet for downstream embeddings / diagnostics
    for i, val in enumerate(snippet):
        metrics[f"wf_sample_{i:02d}"] = float(val)
    return metrics
