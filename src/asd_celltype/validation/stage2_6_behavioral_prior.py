"""Stage 2.6 causal behavioral subjective-prior models (action & stimulus kernels) + pseudosession simulation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize


@njit
def _compute_kernel_prior_numba(values: np.ndarray, valid_update: np.ndarray, alpha: float) -> np.ndarray:
    """Strictly causal exponential kernel: p[t] depends ONLY on trials 0..t-1."""
    n = values.shape[0]
    out = np.empty(n, dtype=np.float64)
    p = 0.5
    one_m_a = 1.0 - alpha
    for t in range(n):
        out[t] = p
        if valid_update[t] != 0:
            p = one_m_a * p + alpha * values[t]
    return out


def prepare_session_trial_arrays(trials_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Extract aligned behavioral history arrays with verified IBL Left-positive sign convention."""
    cl = np.array(trials_df["contrastLeft"], dtype=np.float64, copy=True)
    cr = np.array(trials_df["contrastRight"], dtype=np.float64, copy=True)
    ch = np.array(trials_df["choice"], dtype=np.float64, copy=True)
    fb = np.array(trials_df["feedbackType"], dtype=np.float64, copy=True)
    pl = np.array(trials_df["probabilityLeft"], dtype=np.float64, copy=True)
    stim_on = np.array(trials_df["stimOn_times"], dtype=np.float64, copy=True)

    cl_nz = np.nan_to_num(cl, nan=0.0)
    cr_nz = np.nan_to_num(cr, nan=0.0)
    both_nan = np.isnan(cl) & np.isnan(cr)
    # Positive signed contrast = Left stimulus (aligns with choice == +1 = Left)
    sc = np.where(both_nan, np.nan, cl_nz - cr_nz)
    abs_c = np.where(both_nan, np.nan, np.fmax(cl_nz, cr_nz))
    sign_sc = np.where(np.isfinite(sc), np.sign(sc), 0.0)
    signed_mag_base = np.where(np.isfinite(abs_c), abs_c, 0.0)

    # Action kernel history: 1.0 if Left (+1), 0.0 if Right (-1), skip no-go (0)
    act_valid = np.isin(ch, [-1.0, 1.0]).astype(np.int8)
    act_val = np.where(ch == 1.0, 1.0, np.where(ch == -1.0, 0.0, 0.5))

    # Stimulus-side kernel history: 1.0 Left stim, 0.0 Right stim; 0% contrast via rewarded side
    stim_val = np.full(len(trials_df), 0.5, dtype=np.float64)
    stim_valid = np.zeros(len(trials_df), dtype=np.int8)
    is_l = cl_nz > 0.0
    is_r = cr_nz > 0.0
    stim_val[is_l] = 1.0
    stim_val[is_r] = 0.0
    stim_valid[is_l | is_r] = 1
    zero_c = (~both_nan) & (~is_l) & (~is_r)
    valid_fb = np.isin(ch, [-1.0, 1.0]) & np.isin(fb, [-1.0, 1.0])
    rew_left = (ch * fb) > 0.0
    stim_val[zero_c & valid_fb] = np.where(rew_left[zero_c & valid_fb], 1.0, 0.0)
    # On 0% contrast no-go trials, update gently toward 0.5 per neutral rule
    stim_valid[zero_c] = 1

    is_choice = np.isin(ch, [-1.0, 1.0]) & np.isfinite(sc)
    y_left = (ch == 1.0).astype(np.float64)

    return {
        "probabilityLeft": pl,
        "stimOn_times": stim_on,
        "choice": ch,
        "y_left": y_left,
        "is_choice": is_choice,
        "signed_contrast": sc,
        "abs_contrast": abs_c,
        "sign_sc": sign_sc,
        "abs_sc_safe": signed_mag_base,
        "act_val": act_val,
        "act_valid": act_valid,
        "stim_val": stim_val,
        "stim_valid": stim_valid,
    }


def compute_session_subjective_prior(
    trials_df: pd.DataFrame,
    alpha: float,
    kernel: str = "action",
) -> np.ndarray:
    """Compute causal trial-by-trial subjective prior P(Left) on trials_df."""
    arrs = prepare_session_trial_arrays(trials_df)
    if kernel == "action":
        return _compute_kernel_prior_numba(arrs["act_val"], arrs["act_valid"], float(alpha))
    if kernel == "stim":
        return _compute_kernel_prior_numba(arrs["stim_val"], arrs["stim_valid"], float(alpha))
    raise ValueError(f"Unknown behavioral kernel: {kernel}")


def _eval_sessions_nll_noprior(
    params: np.ndarray,
    sess_arrays: list[dict[str, np.ndarray]],
) -> float:
    b0, b_stim, gamma, lapse_l, lapse_r = [float(x) for x in params]
    if lapse_l + lapse_r >= 0.90:
        return 1e9
    nll = 0.0
    scale = 1.0 - lapse_l - lapse_r
    for s in sess_arrays:
        m = s["is_choice"]
        if not np.any(m):
            continue
        x_stim = s["sign_sc"][m] * np.power(np.maximum(s["abs_sc_safe"][m], 0.0), gamma)
        eta = np.clip(b0 + b_stim * x_stim, -30.0, 30.0)
        p_l = np.clip(lapse_l + scale / (1.0 + np.exp(-eta)), 1e-7, 1.0 - 1e-7)
        y = s["y_left"][m]
        nll -= float(np.sum(y * np.log(p_l) + (1.0 - y) * np.log(1.0 - p_l)))
    return nll


def _eval_sessions_nll_kernel(
    params: np.ndarray,
    sess_arrays: list[dict[str, np.ndarray]],
    kernel: str,
) -> float:
    alpha, b0, b_stim, b_prior, gamma, lapse_l, lapse_r = [float(x) for x in params]
    if lapse_l + lapse_r >= 0.90:
        return 1e9
    nll = 0.0
    scale = 1.0 - lapse_l - lapse_r
    val_k = "act_val" if kernel == "action" else "stim_val"
    m_k = "act_valid" if kernel == "action" else "stim_valid"
    for s in sess_arrays:
        m = s["is_choice"]
        if not np.any(m):
            continue
        p_subj = _compute_kernel_prior_numba(s[val_k], s[m_k], alpha)
        x_stim = s["sign_sc"][m] * np.power(np.maximum(s["abs_sc_safe"][m], 0.0), gamma)
        eta = np.clip(b0 + b_stim * x_stim + b_prior * (p_subj[m] - 0.5), -30.0, 30.0)
        p_l = np.clip(lapse_l + scale / (1.0 + np.exp(-eta)), 1e-7, 1.0 - 1e-7)
        y = s["y_left"][m]
        nll -= float(np.sum(y * np.log(p_l) + (1.0 - y) * np.log(1.0 - p_l)))
    return nll


def fit_mouse_behavioral_model(
    sessions_trials: list[pd.DataFrame],
    kernel: str = "action",
) -> dict[str, Any]:
    """Fit causal behavioral prior model across all cached sessions of one mouse via multi-start L-BFGS-B."""
    sess_arrays = [prepare_session_trial_arrays(df) for df in sessions_trials if df is not None and not df.empty]
    n_choice = int(sum(int(np.sum(s["is_choice"])) for s in sess_arrays))
    if n_choice < 50:
        return {
            "kernel": kernel,
            "converged": False,
            "n_choice_trials": n_choice,
            "alpha": 0.30,
            "beta_0": 0.0,
            "beta_stim": 5.0,
            "beta_prior": 0.0,
            "gamma": 0.5,
            "lapse_l": 0.02,
            "lapse_r": 0.02,
            "ll_no_prior": np.nan,
            "ll_model": np.nan,
            "delta_ll_per_trial": np.nan,
            "zero_c_bias_shift": np.nan,
        }

    # Empirical 0%-contrast bias shift P(Left | pLeft=0.8) - P(Left | pLeft=0.2)
    z08, z02 = [], []
    for s in sess_arrays:
        zc = s["is_choice"] & (s["abs_sc_safe"] == 0.0)
        m08 = zc & np.isclose(s["probabilityLeft"], 0.8, atol=0.02)
        m02 = zc & np.isclose(s["probabilityLeft"], 0.2, atol=0.02)
        if np.any(m08):
            z08.extend(s["y_left"][m08].tolist())
        if np.any(m02):
            z02.extend(s["y_left"][m02].tolist())
    zero_shift = float(np.mean(z08) - np.mean(z02)) if (len(z08) >= 5 and len(z02) >= 5) else np.nan

    # 1. Fit no-prior baseline
    bounds_np = [(-5.0, 5.0), (0.0, 30.0), (0.1, 2.0), (0.0, 0.30), (0.0, 0.30)]
    best_np = None
    for b_st0 in (4.0, 8.0):
        res_np = minimize(
            _eval_sessions_nll_noprior,
            x0=np.array([0.0, b_st0, 0.5, 0.02, 0.02]),
            args=(sess_arrays,),
            method="L-BFGS-B",
            bounds=bounds_np,
        )
        if best_np is None or res_np.fun < best_np.fun:
            best_np = res_np

    # 2. Multi-start kernel fit
    bounds_k = [(0.02, 0.95), (-5.0, 5.0), (0.0, 30.0), (-10.0, 15.0), (0.1, 2.0), (0.0, 0.30), (0.0, 0.30)]
    starts = [
        [0.15, float(best_np.x[0]), max(float(best_np.x[1]), 1.0), 1.5, float(best_np.x[2]), 0.02, 0.02],
        [0.35, float(best_np.x[0]), max(float(best_np.x[1]), 1.0), 2.5, float(best_np.x[2]), 0.02, 0.02],
        [0.65, float(best_np.x[0]), max(float(best_np.x[1]), 1.0), 1.0, float(best_np.x[2]), 0.02, 0.02],
    ]
    best_k = None
    for x0 in starts:
        res_k = minimize(
            _eval_sessions_nll_kernel,
            x0=np.array(x0, dtype=np.float64),
            args=(sess_arrays, kernel),
            method="L-BFGS-B",
            bounds=bounds_k,
        )
        if best_k is None or res_k.fun < best_k.fun:
            best_k = res_k

    ll_np = -float(best_np.fun)
    ll_k = -float(best_k.fun)
    alpha, b0, b_stim, b_prior, gamma, lapse_l, lapse_r = [float(v) for v in best_k.x]
    return {
        "kernel": kernel,
        "converged": bool(best_k.success or (ll_k >= ll_np - 1e-6)),
        "n_choice_trials": n_choice,
        "alpha": alpha,
        "beta_0": b0,
        "beta_stim": b_stim,
        "beta_prior": b_prior,
        "gamma": gamma,
        "lapse_l": lapse_l,
        "lapse_r": lapse_r,
        "ll_no_prior": ll_np,
        "ll_model": ll_k,
        "delta_ll_per_trial": float((ll_k - ll_np) / max(n_choice, 1)),
        "zero_c_bias_shift": zero_shift,
    }


def simulate_behavioral_pseudosessions(
    trials_df: pd.DataFrame,
    mouse_params: dict[str, Any],
    pseudo_prob_left: np.ndarray | None = None,
    n_pseudo: int = 200,
    kernel: str = "action",
    seed: int = 42,
) -> np.ndarray:
    """Vectorized causal simulation of subjective prior across P pseudosessions (T, P)."""
    from asd_celltype.data.ibl_asd_cohort import generate_ibl_pseudoblocks

    rng = np.random.default_rng(seed)
    if pseudo_prob_left is None:
        pl_real = np.array(trials_df["probabilityLeft"], dtype=np.float64, copy=True)
        non_unb = np.where(~np.isclose(pl_real, 0.5, atol=0.02))[0]
        unb_len = int(non_unb[0]) if non_unb.size > 0 else 90
        pseudo_prob_left = np.stack(
            [generate_ibl_pseudoblocks(len(trials_df), unbiased_len=unb_len, rng=rng) for _ in range(n_pseudo)],
            axis=1,
        )
    n_t, n_p = pseudo_prob_left.shape
    arrs = prepare_session_trial_arrays(trials_df)
    abs_c = arrs["abs_sc_safe"]
    stim_ok = np.isfinite(arrs["stimOn_times"]) & np.isfinite(arrs["signed_contrast"])

    alpha = float(mouse_params["alpha"])
    b0 = float(mouse_params["beta_0"])
    b_stim = float(mouse_params["beta_stim"])
    b_prior = float(mouse_params["beta_prior"])
    gamma = float(mouse_params["gamma"])
    lapse_l = float(mouse_params["lapse_l"])
    lapse_r = float(mouse_params["lapse_r"])
    scale = max(1.0 - lapse_l - lapse_r, 0.05)

    u_stim = rng.random((n_t, n_p))
    u_ch = rng.random((n_t, n_p))

    out = np.empty((n_t, n_p), dtype=np.float64)
    p_curr = np.full(n_p, 0.5, dtype=np.float64)
    one_m_a = 1.0 - alpha

    for t in range(n_t):
        out[t] = p_curr
        if not stim_ok[t]:
            continue
        c_mag = abs_c[t]
        is_left_stim = u_stim[t] < pseudo_prob_left[t]
        if kernel == "stim":
            # In stim kernel: Left stim -> 1.0, Right stim -> 0.0 (even 0%-contrast hidden side)
            p_curr = one_m_a * p_curr + alpha * is_left_stim.astype(np.float64)
        else:
            if c_mag > 0.0:
                sign_s = np.where(is_left_stim, 1.0, -1.0)
                x_s = sign_s * (c_mag ** gamma)
            else:
                x_s = 0.0
            eta = np.clip(b0 + b_stim * x_s + b_prior * (p_curr - 0.5), -30.0, 30.0)
            p_choice_left = lapse_l + scale / (1.0 + np.exp(-eta))
            ch_left = (u_ch[t] < p_choice_left).astype(np.float64)
            p_curr = one_m_a * p_curr + alpha * ch_left

    return out
