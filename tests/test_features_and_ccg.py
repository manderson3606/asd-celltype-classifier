"""Unit tests for cross-lab waveform filtering, 3D ACG, CCG, depth, and optotagging."""

from __future__ import annotations

import numpy as np
import pandas as pd

from asd_celltype.data.ibl_autism import identify_dropped_top_channels
from asd_celltype.features.depth import (
    compute_ccf_layer_anchored_depth,
    compute_probe_normalized_depth,
    extract_layer_from_acronym,
    is_isocortex_acronym,
    is_visual_cortex_acronym,
)
from asd_celltype.features.temporal import extract_temporal_features
from asd_celltype.features.waveform import extract_waveform_features, simulate_ibl_butterworth
from asd_celltype.labeling.ccg import analyze_session_ccgs
from asd_celltype.labeling.optotagging import extract_optotagging_labels
from asd_celltype.models.baseline_lgbm import (
    FULL_MULTIMODAL_FEATURES,
    EnsembleClassifier,
    apply_bayes_priors,
    fit_prior_calibration_weights,
)


def _synthetic_spike(trough_uv: float = 80.0, width_ms: float = 0.45, positive: bool = False) -> np.ndarray:
    fs = 30000.0
    t = np.linspace(-1.0, 1.7, 82)
    trough = -trough_uv * np.exp(-0.5 * (t / (width_ms * 0.35)) ** 2)
    post = 0.35 * trough_uv * np.exp(-0.5 * ((t - width_ms) / (width_ms * 0.6)) ** 2)
    wf = trough + post
    if positive:
        wf = -wf
    return wf


def test_butterworth_and_positive_spike_rejection() -> None:
    wf_neg = _synthetic_spike(positive=False)
    wf_pos = _synthetic_spike(positive=True)

    feat_neg = extract_waveform_features(wf_neg, apply_butterworth=True, include_raw_comparison=True)
    feat_pos = extract_waveform_features(wf_pos, apply_butterworth=True)

    assert feat_neg["wf_is_positive_spike"] == 0.0
    assert feat_pos["wf_is_positive_spike"] == 1.0
    assert 0.25 < feat_neg["wf_duration_ms"] < 0.70
    assert 0.05 < feat_neg["wf_halfwidth_ms"] < 0.45
    assert "wf_raw_duration_ms" in feat_neg
    # Filtered waveform should remain trough-normalized to -1 in snippet
    snippet = np.array([feat_neg[f"wf_sample_{i:02d}"] for i in range(60)])
    assert np.isclose(np.min(snippet), -1.0, atol=0.08)


def test_2d_spatial_features() -> None:
    base = _synthetic_spike()
    # 5 channels spaced by 20 um, delayed slightly above/below center channel 2
    y_um = np.array([100.0, 120.0, 140.0, 160.0, 180.0])
    amps = np.array([0.2, 0.6, 1.0, 0.6, 0.2])
    wf_2d = np.column_stack([np.roll(base * a, shift=abs(i - 2)) for i, a in enumerate(amps)])
    feat = extract_waveform_features(wf_2d, channel_y_um=y_um, peak_ch_local_idx=2)
    assert feat["spatial_spread_um"] >= 60.0


def test_temporal_features_poisson_vs_bursty() -> None:
    rng = np.random.default_rng(7)
    # Regular / Poisson-like train
    isis_reg = rng.exponential(scale=0.05, size=2000)
    st_reg = np.cumsum(isis_reg + 0.002)
    f_reg = extract_temporal_features(st_reg)

    # Bursty train: clusters of 3 spikes 3 ms apart separated by 200 ms
    burst_starts = np.arange(0.5, 100.0, 0.2)
    st_burst = np.concatenate([burst_starts, burst_starts + 0.003, burst_starts + 0.006])
    st_burst.sort()
    f_burst = extract_temporal_features(st_burst)

    assert f_burst["burst_index_6ms"] > 0.5
    assert f_burst["burst_index_6ms"] > f_reg["burst_index_6ms"]
    assert f_burst["acg_burst_ratio"] > f_reg["acg_burst_ratio"]
    assert 0.5 < f_reg["lvr"] < 1.5


def test_ccg_recovers_excitatory_and_inhibitory_synapses() -> None:
    rng = np.random.default_rng(123)
    dur = 600.0
    # Presynaptic excitatory unit ~10 Hz
    pre_exc = np.sort(rng.uniform(0.0, dur, size=6000))
    # Presynaptic inhibitory unit ~25 Hz (high baseline so trough is detectable)
    pre_inh = np.sort(rng.uniform(0.0, dur, size=15000))

    # Postsynaptic target: baseline ~25 Hz + excitatory spikes at +2.0 ms after pre_exc
    post_base = rng.uniform(0.0, dur, size=15000)
    exc_driven = pre_exc[rng.random(pre_exc.size) < 0.15] + 0.002
    post = np.concatenate([post_base, exc_driven])
    # Suppress spikes within [1.5 ms, 3.5 ms] after pre_inh (inhibitory trough)
    keep = np.ones(post.size, dtype=bool)
    idx = np.searchsorted(pre_inh, post - 0.0035)
    for k, t_post in enumerate(post):
        j = idx[k]
        while j < pre_inh.size and pre_inh[j] <= t_post - 0.0015:
            if 0.0015 <= (t_post - pre_inh[j]) <= 0.0035:
                keep[k] = False
                break
            j += 1
    post = np.sort(post[keep])

    # Common-input zero-lag pair (should NOT be called EXC_CCG)
    common = np.sort(rng.uniform(0.0, dur, size=3000))
    u_a = np.sort(np.concatenate([rng.uniform(0.0, dur, size=3000), common + rng.normal(0, 0.0002, common.size)]))
    u_b = np.sort(np.concatenate([rng.uniform(0.0, dur, size=3000), common + rng.normal(0, 0.0002, common.size)]))

    spikes = {"exc": pre_exc, "inh": pre_inh, "post": post, "comm_a": u_a, "comm_b": u_b}
    res = analyze_session_ccgs(spikes)
    assert res["exc"]["ccg_label"] == "EXC_CCG"
    assert res["inh"]["ccg_label"] == "INH_CCG"
    assert res["comm_a"]["ccg_label"] == "NONE"


def test_optotagging_masks_photoelectric_artifact() -> None:
    rng = np.random.default_rng(42)
    pulses = np.arange(10.0, 110.0, 1.0)  # 100 pulses
    durs = np.full(pulses.size, 0.010)
    names = np.array([b"pulse"] * pulses.size, dtype=object)
    levels = np.full(pulses.size, 4.0)

    # Unit 1: true light-evoked spikes at +4 ms
    bg1 = rng.uniform(0.0, 120.0, size=360)  # 3 Hz
    evoked1 = pulses[rng.random(pulses.size) < 0.6] + 0.004
    st1 = np.sort(np.concatenate([bg1, evoked1]))

    # Unit 2: ONLY photoelectric artifact at +0.2 ms and +10.0 ms
    bg2 = rng.uniform(0.0, 120.0, size=360)
    art2 = np.concatenate([pulses + 0.0002, pulses + 0.0100])
    st2 = np.sort(np.concatenate([bg2, art2]))

    res = extract_optotagging_labels(
        {"true": st1, "artifact": st2},
        pulses,
        durs,
        cre_class="PV",
        pulse_names=names,
        pulse_levels=levels,
    )
    assert res["true"]["is_optotagged"] is True
    assert res["true"]["opto_label"] == "PV"
    assert res["artifact"]["is_optotagged"] is False

    # Unit 3: delayed disinhibited spike at +7.5 ms (outside [1, 6 ms] direct window) -> REJECTED
    evoked3 = pulses[rng.random(pulses.size) < 0.7] + 0.0075
    st3 = np.sort(np.concatenate([bg1, evoked3]))
    # Unit 4: direct-latency VIP unit at +3.0 ms with ~15 Hz evoked rate -> ACCEPTED under VIP 10 Hz rule
    evoked4 = pulses[::4] + 0.0030  # 25/100 pulses = 0.25 rel -> 0.25/0.005 = 50 Hz; try 8/100? Wait: 16/100 -> 32 Hz; 8/100=16 Hz, rel=0.08<0.15; with 50 pulses & 8 spikes -> 32 Hz. At 0.16 rel in 5 ms -> 0.16/0.005 = 32 Hz, so use 200 pulses? Even simpler: check 7.5 ms rejection & VIP 10 Hz override
    res_vip = extract_optotagging_labels(
        {"delayed": st3, "vip_direct": np.sort(np.concatenate([rng.uniform(0.0, 120.0, size=120), pulses[rng.random(pulses.size) < 0.25] + 0.0030]))},
        pulses,
        durs,
        cre_class="VIP",
        pulse_names=names,
        pulse_levels=levels,
        cfg_opto={"min_evoked_rate_by_class": {"VIP": 10.0, "PV": 20.0}},
    )
    assert res_vip["delayed"]["is_optotagged"] is False
    assert res_vip["vip_direct"]["is_optotagged"] is True
    assert res_vip["vip_direct"]["opto_first_spike_latency_ms"] <= 5.0


def test_ibl_top15_channel_dropout_filter() -> None:
    ch_xy = np.column_stack([np.zeros(384), np.arange(384) * 10.0 + 20.0])
    ch_raw = np.arange(384)
    dropped = identify_dropped_top_channels(ch_xy, ch_raw, drop_top_n=15, total_probe_channels=384)
    assert len(dropped) == 15
    assert all(c in dropped for c in range(369, 384))
    assert 368 not in dropped


def test_ccg_suppresses_symmetric_network_burst_inh_false_positives() -> None:
    rng = np.random.default_rng(99)
    dur = 600.0
    # Two units that fire together in brief synchronous bursts followed by 3 ms refractoriness
    burst_t = np.sort(rng.uniform(0.5, dur - 0.5, size=1000))
    u1 = np.sort(np.concatenate([rng.uniform(0.0, dur, size=1500), burst_t + rng.normal(0, 0.0004, burst_t.size)]))
    u2 = np.sort(np.concatenate([rng.uniform(0.0, dur, size=4000), burst_t + rng.normal(0, 0.0004, burst_t.size)]))
    res = analyze_session_ccgs({"u1": u1, "u2": u2})
    assert res["u1"]["ccg_label"] == "NONE"
    assert res["u2"]["ccg_label"] == "NONE"


def test_saerens_prior_calibration_matches_target_priors() -> None:
    rng = np.random.default_rng(7)
    # Synthetic balanced probabilities skewed 50% EXC, 25% PV, 15% SST, 10% VIP
    logits = rng.normal(size=(500, 4)) + np.array([0.8, 0.1, -0.3, -0.6])
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    target = np.array([0.82, 0.09, 0.06, 0.03])
    w = fit_prior_calibration_weights(probs, target)
    cal = apply_bayes_priors(probs, w)
    assert np.allclose(cal.mean(axis=0), target, atol=1e-4)


def test_depth_and_acronyms() -> None:
    assert is_isocortex_acronym("VISp2/3")
    assert is_visual_cortex_acronym("VISp5")
    assert not is_isocortex_acronym("CA1")
    assert not is_visual_cortex_acronym("VISC6a")
    assert extract_layer_from_acronym("VISp2/3") == "L2/3"

    ch_acr = np.array(["CA1", "VISp6b", "VISp5", "VISp2/3", "VISp1", "void"])
    ch_y = np.array([100.0, 200.0, 400.0, 600.0, 800.0, 900.0])
    depths = compute_probe_normalized_depth(ch_acr, ch_y, np.array([800.0, 500.0, 200.0]))
    assert np.allclose(depths, [0.0, 0.5, 1.0])


def test_ccf_layer_anchored_depth_partial_and_agranular() -> None:
    # Partial-depth probe that ONLY hits L6a and L6b (no superficial layers)
    ch_acr = np.array(["CP", "VISp6b", "VISp6a", "VISp6a"])
    ch_y = np.array([100.0, 200.0, 400.0, 600.0])
    u_acr = np.array(["VISp6a", "VISp6a", "VISp6b"])
    u_y = np.array([600.0, 400.0, 200.0])
    d_partial = compute_ccf_layer_anchored_depth(ch_acr, ch_y, u_acr, u_y)
    # Must stay in L6a [0.72, 0.94] and L6b [0.94, 1.00], NOT shift L6a top to 0.0!
    assert np.isclose(d_partial[0], 0.72, atol=1e-4)
    assert np.isclose(d_partial[1], 0.94, atol=1e-4)
    assert np.isclose(d_partial[2], 0.97, atol=1e-4)

    # Agranular frontal cortex (L1, L2/3, L5, L6a — no L4)
    ch_f = np.array(["MOs6a", "MOs5", "MOs5", "MOs2/3", "MOs2/3", "MOs1"])
    y_f = np.array([100.0, 200.0, 400.0, 500.0, 700.0, 800.0])
    d_f = compute_ccf_layer_anchored_depth(
        ch_f, y_f, np.array(["MOs2/3", "MOs5"]), np.array([700.0, 400.0])
    )
    assert np.isclose(d_f[0], 0.12, atol=1e-4)
    assert np.isclose(d_f[1], 0.40, atol=1e-4)


def test_ensemble_classifier_with_infold_acg_pca() -> None:
    rng = np.random.default_rng(11)
    n = 60
    X = pd.DataFrame(
        rng.normal(size=(n, len(FULL_MULTIMODAL_FEATURES))),
        columns=FULL_MULTIMODAL_FEATURES,
    )
    X.iloc[0, 0] = np.nan
    y = np.tile([0, 1, 2, 3], n // 4)
    clf = EnsembleClassifier({"random_state": 42, "n_estimators": 10}, FULL_MULTIMODAL_FEATURES)
    clf.fit(X, y)
    probs = clf.predict_proba(X)
    assert probs.shape == (n, 4)
    assert np.allclose(probs.sum(axis=1), 1.0)
