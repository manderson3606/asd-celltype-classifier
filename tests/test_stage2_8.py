"""Unit tests for Stage 2.8 Fmr1 state de-confounding, movement alignment, & Visual PV lag pooling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from asd_celltype.validation.mixed_effects import fit_mouse_clustered_contrast
from asd_celltype.validation.stage2_7_kernels import _bin_probe_spikes_2ms
from asd_celltype.validation.stage2_8_mechanistic import (
    compute_probe_state_deconfounding,
    compute_unit_hz_and_movement_kinetics,
)
from asd_celltype.validation.stage2_8_runner import _lomo_jackknife_probe


def test_state_deconfounding_separates_pre_ei_sync_from_causal_inhibition() -> None:
    rng = np.random.default_rng(17)
    n_t = 180
    aligned_c = np.repeat(np.array([-1.0, -0.25, 0.25, 1.0]), 45)
    exc_idx = np.array([0, 1, 2, 3])
    inh_idx = np.array([4, 5])

    # Case A: Shared slow/arousal pre-stim cortical state fluctuating across E & I, zero causal INH gating
    counts_a = np.zeros((6, n_t, 350), dtype=np.float32)
    state = rng.normal(0.0, 1.0, size=n_t)
    pre_s = np.arange(100, 150)
    ear_s = np.arange(165, 210)
    for k in range(n_t):
        r_base = max(0.5, 12.0 + 8.0 * state[k])
        for u in range(6):
            counts_a[u, k, pre_s] = rng.poisson(r_base * 0.002, size=50)
        # Early EXC inherits pre_exc state + stim contrast (zero direct effect from pre_inh beyond pre_exc)
        r_early = max(0.5, 14.0 + 7.0 * state[k] + 5.0 * max(0.0, aligned_c[k]))
        for u in exc_idx:
            counts_a[u, k, ear_s] = rng.poisson(r_early * 0.002, size=45)

    res_a = compute_probe_state_deconfounding(counts_a, exc_idx, inh_idx, aligned_c)
    assert res_a["m0_beta_pre_inh"] > 0.25
    assert res_a["m3_pre_ei_sync_detrend"] > 0.30
    assert res_a["m1_beta_pre_inh_ctrl"] < 0.7 * res_a["m0_beta_pre_inh"]
    assert abs(res_a["m2_beta_pre_inh_on_delta_exc"]) < 0.20

    # Case B: True causal INH -> EXC inhibition (independent of pre_exc)
    counts_b = np.zeros((6, n_t, 350), dtype=np.float32)
    inh_fluc = rng.normal(0.0, 1.0, size=n_t)
    exc_pre = rng.normal(0.0, 1.0, size=n_t)
    for k in range(n_t):
        for u in inh_idx:
            counts_b[u, k, pre_s] = rng.poisson(max(0.5, 10.0 + 6.0 * inh_fluc[k]) * 0.002, size=50)
        for u in exc_idx:
            counts_b[u, k, pre_s] = rng.poisson(max(0.5, 8.0 + 3.0 * exc_pre[k]) * 0.002, size=50)
            r_eb = max(0.5, 14.0 - 6.0 * inh_fluc[k] + 2.0 * exc_pre[k])
            counts_b[u, k, ear_s] = rng.poisson(r_eb * 0.002, size=45)

    res_b = compute_probe_state_deconfounding(counts_b, exc_idx, inh_idx, aligned_c)
    assert res_b["m1_beta_pre_inh_ctrl"] < -0.25
    assert res_b["m2_beta_pre_inh_on_delta_exc"] < -0.25


def test_movement_aligned_and_premove_kernels_isolate_rt_shift() -> None:
    rng = np.random.default_rng(52)
    n_t = 120
    aligned_c = np.repeat(np.array([-1.0, -0.25, 0.25, 1.0]), 30)
    stim_on = np.arange(n_t, dtype=np.float64) * 3.0 + 5.0

    # Simulate pure movement-locked motor burst at firstMovement + 30ms under fast RT (80ms) vs slow RT (180ms)
    outputs = {}
    for tag, rt_val in [("fast", 0.08), ("slow", 0.18)]:
        fm = stim_on + rt_val
        sp_list = []
        for k in range(n_t):
            # Baseline 4 Hz across [-0.30, +0.40 s] + burst at fm[k] + 0.03 s
            n_bg = rng.poisson(4.0 * 0.70)
            st_k = stim_on[k] - 0.30 + rng.uniform(0.0, 0.70, size=n_bg)
            st_mv = fm[k] + 0.03 + rng.normal(0.0, 0.012, size=rng.poisson(4.0))
            sp_list.append(np.concatenate([st_k, st_mv]))
        st = np.sort(np.concatenate(sp_list))
        sc_2ms = _bin_probe_spikes_2ms(
            st, np.array([0], dtype=np.int64), np.array([st.size], dtype=np.int64), stim_on, -0.30, 0.002, 350
        )[0]
        cm_10ms = _bin_probe_spikes_2ms(
            st, np.array([0], dtype=np.int64), np.array([st.size], dtype=np.int64), fm, -0.25, 0.010, 60
        )[0]
        outputs[tag], _, _ = compute_unit_hz_and_movement_kinetics(sc_2ms, cm_10ms, aligned_c, np.full(n_t, rt_val))

    # Stim-aligned moves by ~100 ms, while movement-aligned peak sits cleanly around +30 ms in BOTH!
    assert abs(outputs["fast"]["move_peak_latency_ms"] - outputs["slow"]["move_peak_latency_ms"]) <= 20.0
    assert outputs["slow"]["premove_early_hz"] < 3.0  # pre-movement strips the 180+30ms movement burst


def test_pooled_all_asd_permutation_and_lomo_jackknife() -> None:
    rng = np.random.default_rng(77)
    rows = []
    for m in range(8):
        rows.append({"subject": f"WT_{m}", "probe_uid": f"WT_{m}_p0", "genotype": "WT", "kernel_xcorr_lag_ms": -30.0 + rng.normal(0, 6)})
    for g in ["Fmr1", "Cntnap2", "Shank3B"]:
        for m in range(4):
            rows.append({"subject": f"{g}_{m}", "probe_uid": f"{g}_{m}_p0", "genotype": g, "kernel_xcorr_lag_ms": 5.0 + rng.normal(0, 6)})
    df = pd.DataFrame(rows)
    pool_df = df.assign(genotype=np.where(df["genotype"] == "WT", "WT", "Fmr1"))
    res = fit_mouse_clustered_contrast(pool_df, "kernel_xcorr_lag_ms", min_units_per_group=4, min_mice_per_group=4, n_perm=1000)["Fmr1"]
    lomo = _lomo_jackknife_probe(pool_df, "kernel_xcorr_lag_ms", "Fmr1", n_perm=500)
    assert res["beta"] > 25.0 and res["perm_p"] < 0.01
    assert lomo["lomo_sign_consistent"] is True and lomo["lomo_max_perm_p"] < 0.02
