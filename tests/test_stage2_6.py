"""Unit tests for Stage 2.6 mixed_effects fixes, causal behavioral prior kernels, and decoder."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from asd_celltype.data.ibl_asd_cohort import generate_ibl_pseudoblocks
from asd_celltype.validation.mixed_effects import (
    _is_valid_mixedlm,
    fit_mouse_clustered_contrast,
    fit_region_genotype_interaction,
)
from asd_celltype.validation.stage2_6_behavioral_prior import (
    compute_session_subjective_prior,
    fit_mouse_behavioral_model,
    simulate_behavioral_pseudosessions,
)
from asd_celltype.validation.stage2_6_decoder import decode_continuous_prior_with_nulls


def test_one_row_per_probe_skips_nested_vc_and_rejects_se_explosion() -> None:
    # 1. Direct check of SE ratio guard
    sub_dummy = pd.DataFrame({"y": [0.0, 0.2, 0.5, 0.7]})
    ols_dummy = SimpleNamespace(
        params=pd.Series({"C(genotype, Treatment('WT'))[T.Fmr1]": 0.25}),
        bse=pd.Series({"C(genotype, Treatment('WT'))[T.Fmr1]": 0.08}),
    )
    bad_se = SimpleNamespace(
        converged=True,
        fe_params=pd.Series({"C(genotype, Treatment('WT'))[T.Fmr1]": 0.25}),
        params=pd.Series({"C(genotype, Treatment('WT'))[T.Fmr1]": 0.25}),
        bse=pd.Series({"C(genotype, Treatment('WT'))[T.Fmr1]": 0.001}),  # 80x too small
        pvalues=pd.Series({"C(genotype, Treatment('WT'))[T.Fmr1]": 1e-40}),
        cov_re=np.array([[0.05]]),
        vcomp=np.array([]),
    )
    ok, hit = _is_valid_mixedlm(
        bad_se, ["C(genotype, Treatment('WT'))[T.Fmr1]"], sub_dummy, "y", ols_dummy
    )
    assert not ok and hit

    # 2. 1-row-per-probe data must NOT fit mixedlm_nested
    rng = np.random.default_rng(19)
    rows = []
    for gen, sh in [("WT", 0.0), ("Fmr1", 0.35)]:
        for m in range(6):
            me = rng.normal(0.0, 0.12)
            for p in range(2):
                rows.append(
                    {
                        "subject": f"{gen}_{m}",
                        "probe_uid": f"{gen}_{m}_p{p}",
                        "genotype": gen,
                        "y": sh + me + rng.normal(0.0, 0.08),
                    }
                )
    res = fit_mouse_clustered_contrast(
        pd.DataFrame(rows), "y", min_units_per_group=5, min_mice_per_group=4, n_perm=500
    )
    assert res["Fmr1"]["model"] != "mixedlm_nested"
    assert res["Fmr1"]["perm_p"] < 0.05


def test_causal_behavioral_prior_kernel_recovery_and_strict_causality() -> None:
    rng = np.random.default_rng(31)
    true_alpha = 0.25
    true_b_prior = 2.8
    true_b_stim = 8.0
    contrasts = np.array([0.0, 0.0625, 0.125, 0.25, 1.0])

    sessions = []
    for _ in range(3):
        n_t = 450
        pl = generate_ibl_pseudoblocks(n_t, unbiased_len=90, rng=rng)
        is_l = rng.random(n_t) < pl
        cmag = rng.choice(contrasts, size=n_t)
        cl = np.where(is_l, cmag, np.nan)
        cr = np.where(~is_l, cmag, np.nan)

        p = 0.5
        choices = np.zeros(n_t)
        fb = np.zeros(n_t)
        for t in range(n_t):
            sc = (cmag[t] if is_l[t] else -cmag[t])
            x_s = np.sign(sc) * (abs(sc) ** 0.5)
            eta = true_b_stim * x_s + true_b_prior * (p - 0.5)
            prob_l = 0.02 + 0.96 / (1.0 + np.exp(-eta))
            ch = 1.0 if rng.random() < prob_l else -1.0
            choices[t] = ch
            fb[t] = 1.0 if ((ch == 1.0 and is_l[t]) or (ch == -1.0 and not is_l[t])) else -1.0
            p = (1.0 - true_alpha) * p + true_alpha * (1.0 if ch == 1.0 else 0.0)

        sessions.append(
            pd.DataFrame(
                {
                    "contrastLeft": cl,
                    "contrastRight": cr,
                    "choice": choices,
                    "feedbackType": fb,
                    "probabilityLeft": pl,
                    "stimOn_times": np.arange(n_t, dtype=float) * 3.0 + 5.0,
                }
            )
        )

    fit = fit_mouse_behavioral_model(sessions, kernel="action")
    assert fit["converged"]
    assert fit["delta_ll_per_trial"] > 0.01
    assert abs(fit["alpha"] - true_alpha) < 0.12
    assert fit["beta_prior"] > 1.5

    # Strict causality: flipping trial t=200 choice must NOT change prior at <=200, MUST change t=201
    df0 = sessions[0].copy()
    p0 = compute_session_subjective_prior(df0, alpha=fit["alpha"], kernel="action")
    df1 = df0.copy()
    df1.loc[200, "choice"] = -df1.loc[200, "choice"]
    p1 = compute_session_subjective_prior(df1, alpha=fit["alpha"], kernel="action")
    assert np.allclose(p0[:201], p1[:201])
    assert abs(p0[201] - p1[201]) > 0.05


def test_behavioral_pseudosession_null_and_continuous_decoder_inh_signal() -> None:
    rng = np.random.default_rng(108)
    n_t = 450
    pl = generate_ibl_pseudoblocks(n_t, unbiased_len=90, rng=rng)
    is_l = rng.random(n_t) < pl
    cmag = rng.choice([0.0, 0.0625, 0.25, 1.0], size=n_t)
    mouse_params = {
        "alpha": 0.28,
        "beta_0": 0.0,
        "beta_stim": 7.0,
        "beta_prior": 2.4,
        "gamma": 0.5,
        "lapse_l": 0.02,
        "lapse_r": 0.02,
    }
    p = 0.5
    choices = np.zeros(n_t)
    fb = np.zeros(n_t)
    for t in range(n_t):
        sc = cmag[t] if is_l[t] else -cmag[t]
        prob_l = 0.02 + 0.96 / (1.0 + np.exp(-(7.0 * np.sign(sc) * (abs(sc) ** 0.5) + 2.4 * (p - 0.5))))
        ch = 1.0 if rng.random() < prob_l else -1.0
        choices[t] = ch
        fb[t] = 1.0 if ((ch == 1.0 and is_l[t]) or (ch == -1.0 and not is_l[t])) else -1.0
        p = (1.0 - 0.28) * p + 0.28 * (1.0 if ch == 1.0 else 0.0)

    tdf = pd.DataFrame(
        {
            "contrastLeft": np.where(is_l, cmag, np.nan),
            "contrastRight": np.where(~is_l, cmag, np.nan),
            "choice": choices,
            "feedbackType": fb,
            "probabilityLeft": pl,
            "stimOn_times": np.arange(n_t, dtype=float) * 3.0 + 5.0,
        }
    )
    y_obs = compute_session_subjective_prior(tdf, alpha=0.28, kernel="action")
    Y_pseudo = simulate_behavioral_pseudosessions(tdf, mouse_params, n_pseudo=100, kernel="action", seed=17)
    assert Y_pseudo.shape == (n_t, 100)
    assert np.all(Y_pseudo[0] == 0.5)

    # AR(1) slow drift null -> no inflation
    n_u = 18
    X_null = np.zeros((n_t, n_u))
    for t in range(1, n_t):
        X_null[t] = 0.96 * X_null[t - 1] + rng.normal(0.0, 0.3, size=n_u)
    X_null += rng.normal(0.0, 0.8, size=(n_t, n_u))
    dec_null = decode_continuous_prior_with_nulls(X_null, y_obs, Y_pseudo, n_folds=5)
    assert abs(dec_null["delta_r"]) < 0.15
    assert dec_null["p_pseudo_r"] > 0.05

    # Inject true subjective-prior signal strictly into 4 INH units
    X_sig = X_null.copy()
    X_sig[:, :4] += (y_obs[:, None] - 0.5) * 6.0
    dec_all = decode_continuous_prior_with_nulls(X_sig, y_obs, Y_pseudo, n_folds=5, compute_unit_axes=True)
    dec_inh = decode_continuous_prior_with_nulls(X_sig[:, :4], y_obs, Y_pseudo, n_folds=5)
    dec_exc_m = decode_continuous_prior_with_nulls(X_sig[:, 4:8], y_obs, Y_pseudo, n_folds=5)
    assert dec_inh["delta_r"] > dec_exc_m["delta_r"] + 0.15
    assert dec_inh["p_pseudo_r"] < 0.03
    assert float(np.mean(dec_all["unit_axis"]["delta_r"][:4])) > float(np.mean(dec_all["unit_axis"]["delta_r"][4:])) + 0.05


def test_vectorized_interaction_permutation_recovers_true_interaction() -> None:
    rng = np.random.default_rng(88)
    rows = []
    for gen in ["WT", "Fmr1", "Cntnap2"]:
        for m in range(6):
            subj = f"{gen}_{m}"
            m_int = rng.normal(0.0, 0.1)
            for reg in ["Visual", "Frontal"]:
                eff = 0.7 if (gen == "Fmr1" and reg == "Frontal") else 0.0
                for u in range(10):
                    rows.append(
                        {
                            "subject": subj,
                            "probe_uid": f"{subj}_{reg}",
                            "genotype": gen,
                            "reg_code": reg,
                            "layer": "L5" if u % 2 == 0 else "L6",
                            "y": eff + m_int + rng.normal(0.0, 0.2),
                        }
                    )
    df = pd.DataFrame(rows)
    res = fit_region_genotype_interaction(df, "y", cat_covariates=["layer"], n_perm=5000)
    assert res["Fmr1"]["interaction_beta"] > 0.4 and res["Fmr1"]["perm_p"] < 0.02
    assert res["Fmr1"]["perm_exact"] is True and res["Fmr1"]["n_perm"] == 924
    assert abs(res["Cntnap2"]["interaction_beta"]) < 0.3 and res["Cntnap2"]["perm_p"] > 0.10
