"""Unit tests for Stage 2.7 stimulus kernels, lag xcorr, shift-corrected JPSTH, & INH modulation."""

from __future__ import annotations

import numpy as np

from asd_celltype.validation.stage2_7_kernels import (
    CONTR_GRID,
    _bin_probe_spikes_2ms,
    _kernel_kinetics_from_counts,
    compute_inh_conditioned_exc_kernels,
    compute_kernel_lag_xcorr,
    compute_shift_corrected_jpsth,
    compute_shift_corrected_xcorr,
)


def test_stimulus_kernel_kinetics_and_2d_contrast_surface() -> None:
    rng = np.random.default_rng(14)
    aligned_c = np.repeat(CONTR_GRID, 20)
    n_t = len(aligned_c)
    stim_on = np.arange(n_t, dtype=np.float64) * 2.5 + 5.0

    # Unit 0: Gaussian evoked peak at +75 ms scaling with preferred contrast (+aligned_c)
    # Unit 1: Early peak at +60 ms followed by sustained late suppression [0.15, 0.35 s]
    sp0_list, sp1_list = [], []
    bin_t = np.linspace(-0.299, 0.399, 350)
    for k in range(n_t):
        c_val = aligned_c[k]
        gain0 = max(0.0, c_val) * 35.0 + (2.0 if abs(c_val) < 0.01 else 0.0)
        r0 = 4.0 + gain0 * np.exp(-0.5 * ((bin_t - 0.075) / 0.020) ** 2)
        sp0_b = rng.poisson(r0 * 0.002)
        sp0_list.append(stim_on[k] + np.repeat(bin_t, sp0_b))

        r1 = 12.0 + 30.0 * np.exp(-0.5 * ((bin_t - 0.060) / 0.018) ** 2) - 8.5 * ((bin_t >= 0.15) & (bin_t <= 0.35))
        sp1_b = rng.poisson(np.maximum(r1, 0.0) * 0.002)
        sp1_list.append(stim_on[k] + np.repeat(bin_t, sp1_b))

    sp0 = np.sort(np.concatenate(sp0_list))
    sp1 = np.sort(np.concatenate(sp1_list))
    sp_concat = np.concatenate([sp0, sp1])
    sp_starts = np.array([0, sp0.size], dtype=np.int64)
    sp_ends = np.array([sp0.size, sp_concat.size], dtype=np.int64)
    counts = _bin_probe_spikes_2ms(sp_concat, sp_starts, sp_ends, stim_on, -0.30, 0.002, 350)

    k0, psth0, _, surf0, _ = _kernel_kinetics_from_counts(counts[0], aligned_c, 1.0, aligned_c)
    assert k0["evoked_peak_z"] > 3.0
    assert 50.0 <= k0["peak_latency_ms"] <= 105.0
    assert 20.0 <= k0["fwhm_ms"] <= 90.0
    assert k0["contrast_gain"] > 0.5
    assert surf0.shape == (9, 60)
    assert float(np.nanmean(surf0[8, 25:32])) > float(np.nanmean(surf0[4, 25:32])) + 2.0

    k1, _, _, _, _ = _kernel_kinetics_from_counts(counts[1], aligned_c, 1.0, aligned_c)
    assert k1["suppression_index"] < -2.0


def test_exc_kernel_inh_lag_xcorr_recovers_feedforward_lag() -> None:
    t_ms = np.linspace(-99.0, 349.0, 225)
    exc = 5.0 + 30.0 * np.exp(-0.5 * ((t_ms - 50.0) / 10.0) ** 2)
    inh = 10.0 + 40.0 * np.exp(-0.5 * ((t_ms - 60.0) / 10.0) ** 2)  # +10 ms after EXC
    res, curve = compute_kernel_lag_xcorr(exc, inh, max_lag_bins=50, bin_ms=2.0)
    assert curve.shape == (101,)
    assert abs(res["kernel_xcorr_lag_ms"] - 10.0) <= 2.0
    assert res["kernel_xcorr_asym"] > 0.05
    assert res["kernel_xcorr_peak"] > 0.90


def test_shift_predictor_removes_comodulation_and_detects_inh_suppression() -> None:
    rng = np.random.default_rng(202)
    aligned_c = np.repeat(np.array([-1.0, -0.25, 0.25, 1.0]), 40)
    n_t = len(aligned_c)
    _, strata = np.unique(aligned_c, return_inverse=True)

    # 1. Pure stimulus-driven co-modulation (zero shared noise) -> shift-corrected residual ~ 0
    t_2ms = np.linspace(0.001, 0.299, 150)
    stim_shape = np.exp(-0.5 * ((t_2ms - 0.07) / 0.025) ** 2)
    gain = (1.0 + 1.5 * np.abs(aligned_c))[:, None]
    e_null = rng.poisson((5.0 + 25.0 * gain * stim_shape[None, :]) * 0.002)
    i_null = rng.poisson((8.0 + 35.0 * gain * stim_shape[None, :]) * 0.002)
    rc_null = compute_shift_corrected_xcorr(e_null, i_null, strata, max_lag_bins=40)
    assert float(np.nanmean(np.abs(rc_null))) < 0.05

    # JPSTH & conditioned kernels on 10 ms bins [-0.20, +0.40 s]
    t_10ms = np.linspace(-0.195, 0.395, 60)
    stim_10 = np.exp(-0.5 * ((t_10ms - 0.07) / 0.025) ** 2)
    # 2. Inject true trial-by-trial INH burst in early [0.00, 0.10s] that suppresses late EXC [0.12, 0.35s]
    inh_burst = rng.normal(0.0, 1.0, size=n_t)
    early_mask = (t_10ms >= 0.0) & (t_10ms < 0.10)
    late_mask = (t_10ms >= 0.12) & (t_10ms < 0.35)
    pre_zeros = np.zeros(n_t, dtype=np.float64)

    inh_10 = 10.0 + 25.0 * gain * stim_10[None, :] + rng.normal(0.0, 1.5, size=(n_t, 60))
    inh_10[:, early_mask] += 6.0 * inh_burst[:, None]
    exc_10 = 12.0 + 20.0 * gain * stim_10[None, :] + rng.normal(0.0, 1.5, size=(n_t, 60))
    exc_10[:, late_mask] -= 4.5 * inh_burst[:, None]

    # Slice [-0.10, +0.30 s] -> indices [10:50] for 40x40 JPSTH
    J, _, _ = compute_shift_corrected_jpsth(exc_10[:, 10:50], inh_10[:, 10:50], strata)
    inh_early_cnt = inh_10[:, (t_10ms >= 0.0) & (t_10ms < 0.10)].sum(axis=1)
    cond = compute_inh_conditioned_exc_kernels(exc_10, pre_zeros, inh_early_cnt, aligned_c)

    assert cond["early_inh_mod_late_exc"] < -0.25
    # J[t_EXC in late (25:35 -> 0.15-0.25s), t_INH in early (11:19 -> 0.01-0.09s)] must be negative
    assert float(np.nanmean(J[25:35, 11:19])) < -0.15
