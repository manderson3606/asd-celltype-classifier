"""Unit tests for Stage 2.5 MixedLM boundary rescue, permutations, CCG invariance, and prior decoding."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from asd_celltype.data.ibl_asd_cohort import generate_ibl_pseudoblocks
from asd_celltype.validation.mixed_effects import (
    _is_valid_mixedlm,
    fit_mouse_clustered_contrast,
)
from asd_celltype.validation.stage2_5_ccg import compute_rate_invariant_ccg_metrics
from asd_celltype.validation.stage2_5_prior import decode_population_prior_with_nulls


def test_mixedlm_singular_boundary_rescue_and_exact_mouse_perm() -> None:
    # 1. Directly test boundary/collapse rejection helper
    sub_dummy = pd.DataFrame({"y": [0.0, 1.0, 0.2, 1.2]})
    ols_dummy = SimpleNamespace(params=pd.Series({"C(genotype, Treatment('WT'))[T.Fmr1]": 0.45}))
    singular_fit = SimpleNamespace(
        converged=True,
        fe_params=pd.Series({"C(genotype, Treatment('WT'))[T.Fmr1]": -8e-16}),
        params=pd.Series({"C(genotype, Treatment('WT'))[T.Fmr1]": -8e-16}),
        bse=pd.Series({"C(genotype, Treatment('WT'))[T.Fmr1]": 0.1}),
        pvalues=pd.Series({"C(genotype, Treatment('WT'))[T.Fmr1]": 1.0}),
        cov_re=np.array([[0.0]]),
        vcomp=np.array([]),
    )
    ok, hit_b = _is_valid_mixedlm(
        singular_fit, ["C(genotype, Treatment('WT'))[T.Fmr1]"], sub_dummy, "y", ols_dummy
    )
    assert not ok and hit_b

    # 2. Zero between-mouse variance triggers boundary rescue & exact C(9,3)=84 permutation test
    rng = np.random.default_rng(11)
    rows = []
    for gen, n_mice, shift in [("WT", 6, 0.0), ("Fmr1", 3, 0.8)]:
        for m in range(n_mice):
            for u in range(12):
                rows.append(
                    {
                        "subject": f"{gen}_{m}",
                        "probe_uid": f"{gen}_{m}_p0",
                        "genotype": gen,
                        "layer": "L5" if u % 2 == 0 else "L6",
                        "y": shift + rng.normal(0.0, 0.25),
                    }
                )
    df = pd.DataFrame(rows)
    res = fit_mouse_clustered_contrast(
        df, "y", cat_covariates=["layer"], min_units_per_group=8, min_mice_per_group=3, n_perm=5000
    )
    f = res["Fmr1"]
    assert f["beta"] > 0.6 and f["p_value"] < 0.01
    assert f["perm_exact"] is True and f["n_perm"] == 84
    assert f["perm_p"] < 0.05


def test_truncated_exponential_pseudoblocks_no_pileup() -> None:
    rng = np.random.default_rng(123)
    interior_lens = []
    for _ in range(150):
        seq = generate_ibl_pseudoblocks(1000, unbiased_len=90, rng=rng)
        assert np.all(seq[:90] == 0.5)
        b = seq[90:]
        assert set(np.unique(b).tolist()) <= {0.2, 0.8}
        sw = np.where(np.diff(b) != 0)[0] + 1
        bounds = np.concatenate([[0], sw, [len(b)]])
        interior_lens.extend(np.diff(bounds)[:-1].tolist())
    arr = np.asarray(interior_lens, dtype=np.float64)
    assert np.all((arr >= 20) & (arr <= 100))
    assert np.mean(arr == 100) < 0.015
    assert 45.0 <= float(np.mean(arr)) <= 58.0


def test_rate_invariant_ccg_metrics_vs_raw_z() -> None:
    rng = np.random.default_rng(55)
    dur = 800.0

    # EXC: fixed trans_prob=0.18 while tripling postsynaptic background rate
    pre_exc = np.sort(rng.uniform(0.0, dur, size=4000))
    mask_ev = rng.random(pre_exc.size) < 0.18
    evoked = pre_exc[mask_ev] + rng.uniform(0.0015, 0.0025, size=int(np.sum(mask_ev)))
    bg_low = rng.uniform(0.0, dur, size=8000)
    bg_high = rng.uniform(0.0, dur, size=24000)

    m_low = compute_rate_invariant_ccg_metrics(pre_exc, np.sort(np.concatenate([bg_low, evoked])), "EXC")
    m_high = compute_rate_invariant_ccg_metrics(pre_exc, np.sort(np.concatenate([bg_high, evoked])), "EXC")
    assert abs(m_low["trans_prob"] - m_high["trans_prob"]) < 0.03
    assert m_low["abs_z_recomputed"] > 1.3 * m_high["abs_z_recomputed"]

    # INH: double background post firing rate at fixed 60% window suppression -> frac_supp stays constant while |z| grows
    pre_inh = np.sort(rng.uniform(0.0, dur, size=6000))

    def _make_suppressed_post(n_bg: int) -> np.ndarray:
        bg = np.sort(rng.uniform(0.0, dur, size=n_bg))
        idx = np.searchsorted(pre_inh, bg) - 1
        dt = np.where(idx >= 0, bg - pre_inh[np.maximum(idx, 0)], 1.0)
        in_win = (idx >= 0) & (dt >= 0.001) & (dt <= 0.0035)
        keep = (~in_win) | (rng.random(bg.size) > 0.65)
        return bg[keep]

    i_low = compute_rate_invariant_ccg_metrics(pre_inh, _make_suppressed_post(25000), "INH")
    i_high = compute_rate_invariant_ccg_metrics(pre_inh, _make_suppressed_post(60000), "INH")
    assert abs(i_low["frac_supp_peak"] - i_high["frac_supp_peak"]) < 0.10
    assert abs(i_low["frac_supp_win"] - i_high["frac_supp_win"]) < 0.10
    assert i_high["abs_z_recomputed"] > 1.3 * i_low["abs_z_recomputed"]


def test_side_controlled_pop_decoder_null_and_inh_signal() -> None:
    rng = np.random.default_rng(77)
    n_t = 480
    p_left = generate_ibl_pseudoblocks(n_t, unbiased_len=90, rng=rng)
    b_mask = p_left != 0.5
    p_b = p_left[b_mask]
    y_obs = (p_b > 0.5).astype(np.float64)
    t_b = len(y_obs)

    # Strong IBL visual-side imbalance: 80% left (-0.25) in 0.8 blocks, 80% right (+0.25) in 0.2 blocks
    side = np.where(rng.random(t_b) < p_b, -0.25, 0.25)
    _, strata = np.unique(side, return_inverse=True)

    pseudo_full = np.stack(
        [generate_ibl_pseudoblocks(n_t, unbiased_len=90, rng=rng) for _ in range(120)], axis=1
    )
    Y_pseudo = (pseudo_full[b_mask, :] > 0.5).astype(np.float64)

    # Generate AR(1) slow drift + strong side selectivity across 20 units (ZERO prior effect)
    n_u = 20
    drift = np.zeros((t_b, n_u))
    for t in range(1, t_b):
        drift[t] = 0.96 * drift[t - 1] + rng.normal(0.0, 0.35, size=n_u)
    side_weights = rng.normal(0.0, 4.0, size=n_u)
    X_null = 10.0 + drift + side[:, None] * side_weights[None, :] + rng.normal(0.0, 1.0, size=(t_b, n_u))

    dec_null = decode_population_prior_with_nulls(X_null, y_obs, Y_pseudo, strata=strata, n_folds=5)
    assert abs(dec_null["obs_r"]) < 0.25  # side selectivity completely removed
    assert abs(dec_null["delta_r"]) < 0.15
    assert dec_null["p_pseudo_r"] > 0.05

    # Now inject true prior signal strictly into the first 5 (INH) units
    X_sig = X_null.copy()
    X_sig[:, :5] += (y_obs[:, None] - 0.5) * 2.5
    dec_all = decode_population_prior_with_nulls(
        X_sig, y_obs, Y_pseudo, strata=strata, n_folds=5, compute_unit_axes=True
    )
    dec_inh = decode_population_prior_with_nulls(X_sig[:, :5], y_obs, Y_pseudo, strata=strata, n_folds=5)
    dec_exc_m = decode_population_prior_with_nulls(X_sig[:, 5:10], y_obs, Y_pseudo, strata=strata, n_folds=5)

    assert dec_inh["delta_r"] > dec_exc_m["delta_r"] + 0.15
    assert dec_inh["p_pseudo_r"] < 0.03
    ua = dec_all["unit_axis"]
    assert float(np.mean(ua["delta_r"][:5])) > float(np.mean(ua["delta_r"][5:])) + 0.03
