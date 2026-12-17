"""Unit tests for Stage 2.4b CCG edge output, IBL pseudosession prior null, and MixedLM."""

from __future__ import annotations

import numpy as np
import pandas as pd

from asd_celltype.data.ibl_asd_cohort import compute_probe_prior_encoding, generate_ibl_pseudoblocks
from asd_celltype.labeling.ccg import analyze_session_ccgs
from asd_celltype.validation.mixed_effects import fit_mouse_clustered_contrast


def test_ccg_return_edges_backward_compatible() -> None:
    rng = np.random.default_rng(12)
    dur = 500.0
    pre_exc = np.sort(rng.uniform(0.0, dur, size=5000))
    post = np.sort(
        np.concatenate([rng.uniform(0.0, dur, size=10000), pre_exc[rng.random(pre_exc.size) < 0.2] + 0.002])
    )
    res_only = analyze_session_ccgs({"pre": pre_exc, "post": post})
    res_pair, edges = analyze_session_ccgs({"pre": pre_exc, "post": post}, return_edges=True)

    assert res_only == res_pair
    assert len(edges) >= 1
    assert any(e["pre_unit"] == "pre" and e["post_unit"] == "post" and e["sign"] == "EXC" for e in edges)


def test_generate_ibl_pseudoblocks_exact_bounds() -> None:
    rng = np.random.default_rng(42)
    seq = generate_ibl_pseudoblocks(500, unbiased_len=90, rng=rng)
    assert seq.shape == (500,)
    assert np.all(seq[:90] == 0.5)
    biased = seq[90:]
    assert set(np.unique(biased).tolist()) <= {0.2, 0.8}
    # Check interior block run lengths fall strictly in [20, 100]
    sw = np.where(np.diff(biased) != 0)[0] + 1
    bounds = np.concatenate([[0], sw, [len(biased)]])
    interior_lens = np.diff(bounds)[:-1]
    assert np.all((interior_lens >= 20) & (interior_lens <= 100))


def test_pseudosession_null_separates_block_encoding_from_linear_drift() -> None:
    rng = np.random.default_rng(99)
    n_trials = 450
    p_left = generate_ibl_pseudoblocks(n_trials, unbiased_len=90, rng=rng)
    stim_on = np.arange(n_trials, dtype=np.float64) * 4.0 + 10.0

    trials_df = pd.DataFrame(
        {
            "probabilityLeft": p_left,
            "stimOn_times": stim_on,
            "contrastLeft": np.where(rng.random(n_trials) < 0.5, 0.0625, np.nan),
            "contrastRight": np.where(rng.random(n_trials) < 0.5, 0.25, np.nan),
        }
    )

    # Neuron 1: true block-prior firing modulation (+12 Hz when p_left==0.8 vs +3 Hz when p_left==0.2)
    st_block = []
    # Neuron 2: pure slow monotonic firing drift across the session (0 Hz -> 25 Hz linear ramp)
    st_drift = []
    for k in range(n_trials):
        t0, t1 = stim_on[k] - 0.4, stim_on[k]
        r_blk = 16.0 if p_left[k] > 0.5 else 4.0
        n_b = rng.poisson(r_blk * 0.4)
        st_block.append(rng.uniform(t0, t1, size=n_b))

        r_dr = 1.0 + 24.0 * (k / n_trials)
        n_d = rng.poisson(r_dr * 0.4)
        st_drift.append(rng.uniform(t0, t1, size=n_d))

    spikes = {
        1: np.sort(np.concatenate(st_block)),
        2: np.sort(np.concatenate(st_drift)),
    }
    res = compute_probe_prior_encoding(
        spikes,
        trials_df,
        cfg_prior={"n_pseudosessions": 200, "min_trials_per_block_side": 30, "seed": 42},
    )
    assert res[1]["prior_prestim_z_pseudo"] > 3.0
    assert res[1]["prior_prestim_p_pseudo"] < 0.02
    # Linear drift must NOT pass the pseudosession block-null!
    assert res[2]["prior_prestim_p_pseudo"] > 0.10


def test_mouse_clustered_contrast_recovers_true_effect_without_pseudoreplication() -> None:
    rng = np.random.default_rng(7)
    rows = []
    for g_idx, gen in enumerate(["WT", "Fmr1", "Cntnap2", "Shank3B"]):
        for m in range(6):
            subj = f"{gen}_{m}"
            # Mouse-level random intercept
            m_eff = rng.normal(0.0, 0.4)
            true_shift = 1.2 if gen == "Fmr1" else 0.0
            for p in range(2):
                puid = f"{subj}_p{p}"
                for u in range(15):
                    rows.append(
                        {
                            "subject": subj,
                            "probe_uid": puid,
                            "genotype": gen,
                            "layer": "L5" if u % 2 == 0 else "L6",
                            "y": m_eff + true_shift + rng.normal(0.0, 0.3),
                        }
                    )
    df = pd.DataFrame(rows)
    res = fit_mouse_clustered_contrast(df, "y", cat_covariates=["layer"], min_units_per_group=10, min_mice_per_group=4)
    assert res["Fmr1"]["beta"] > 0.7 and res["Fmr1"]["p_value"] < 0.01
    assert abs(res["Cntnap2"]["beta"]) < 0.5 and res["Cntnap2"]["p_value"] > 0.05
