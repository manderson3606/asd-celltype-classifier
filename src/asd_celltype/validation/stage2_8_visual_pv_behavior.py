"""Behavioral task, stimulus, response, and performance dissection of the Stage 2.8 Visual PV lag shift."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter1d

from asd_celltype.data.ibl_asd_cohort import _get_trials_file
from asd_celltype.data.ibl_autism import _local_dataset_path, ensure_ibl_cache
from asd_celltype.validation.mixed_effects import (
    GENOTYPES,
    apply_bh_fdr_to_records,
    fit_mouse_clustered_contrast,
)
from asd_celltype.validation.stage2_7_kernels import (
    _bin_probe_spikes_2ms,
    compute_kernel_lag_xcorr,
)

GEN_COLORS = {"WT": "#4d4d4d", "Fmr1": "#e41a1c", "Cntnap2": "#377eb8", "Shank3B": "#4daf4a"}


def _signflip_perm_pvalue(diffs: np.ndarray, n_perm: int = 5000, seed: int = 42) -> tuple[float, float, int]:
    """One-sample two-sided sign-flip permutation p-value and Wilcoxon signed-rank p-value."""
    v = diffs[np.isfinite(diffs)]
    n = int(v.size)
    if n < 3:
        return float("nan"), float("nan"), n
    obs = abs(float(np.mean(v)))
    if n <= 12:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
        means = np.abs(signs @ v) / n
        perm_p = float(np.mean(means >= obs - 1e-12))
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        means = np.abs(signs @ v) / n
        perm_p = float((1 + np.sum(means >= obs - 1e-12)) / (n_perm + 1))

    non_zero = v[np.abs(v) > 1e-12]
    if non_zero.size >= 3:
        try:
            wx_p = float(stats.wilcoxon(non_zero).pvalue)
        except Exception:
            wx_p = float("nan")
    else:
        wx_p = float("nan")
    return perm_p, wx_p, n


def _flatten_figure_rgb(path: Path) -> None:
    """Save figure strictly as opaque 24-bit RGB PNG at 300 DPI if Pillow is available."""
    try:
        from PIL import Image

        with Image.open(path) as img:
            rgb = img.convert("RGB")
            rgb.save(path, format="PNG", dpi=(300, 300))
    except Exception:
        pass


def _compute_com_ms(trace_2ms: np.ndarray) -> float:
    """Positive evoked center-of-mass (ms in [0, +350 ms]) above [-100, 0 ms] baseline."""
    sm = gaussian_filter1d(trace_2ms.astype(np.float64), sigma=2.0)
    base = float(np.mean(sm[:50]))
    t_post = np.arange(0, 350, 2, dtype=np.float64) + 1.0
    pos = np.maximum(sm[50:] - base, 0.0)
    s = float(np.sum(pos))
    return float(np.sum(t_post * pos) / s) if s > 1e-6 else float("nan")


def _partial_spearman(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute rank-based partial Spearman correlation between x and y controlling for z."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    za = np.asarray(z, dtype=np.float64)
    m = np.isfinite(xa) & np.isfinite(ya) & np.isfinite(za)
    n = int(np.sum(m))
    if n < 5:
        return {"n": n, "partial_rho": float("nan"), "t_p": float("nan"), "perm_p": float("nan")}

    rx = stats.rankdata(xa[m])
    ry = stats.rankdata(ya[m])
    rz = stats.rankdata(za[m])
    Xz = np.column_stack([np.ones(n, dtype=np.float64), rz])
    bx = np.linalg.lstsq(Xz, rx, rcond=None)[0]
    by = np.linalg.lstsq(Xz, ry, rcond=None)[0]
    ex = rx - Xz @ bx
    ey = ry - Xz @ by

    ex_n = float(np.linalg.norm(ex))
    ey_n = float(np.linalg.norm(ey))
    if ex_n <= 1e-12 or ey_n <= 1e-12:
        return {"n": n, "partial_rho": float("nan"), "t_p": float("nan"), "perm_p": float("nan")}

    r = float(np.clip(np.dot(ex, ey) / (ex_n * ey_n), -0.999999999, 0.999999999))
    df = n - 3
    t_stat = r * np.sqrt(df / max(1.0 - r * r, 1e-12))
    t_p = float(2.0 * stats.t.sf(abs(t_stat), df=df))

    rng = np.random.default_rng(seed)
    ex_u = ex / ex_n
    ey_u = ey / ey_n
    obs = abs(r)
    cnt = 0
    for _ in range(n_perm):
        perm_ey = rng.permutation(ey_u)
        if abs(float(np.dot(ex_u, perm_ey))) >= obs - 1e-12:
            cnt += 1
    perm_p = float((1 + cnt) / (n_perm + 1))
    return {"n": n, "partial_rho": r, "t_p": t_p, "perm_p": perm_p}


def _extract_probe_behavior_and_lags(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Extract behavioral task, trial-condition lags, and traces for all 35 Visual PV probes."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    cache_dir = Path(cfg["paths"]["ibl_cache_dir"])

    p8 = pd.read_parquet(derived_dir / cfg["paths"].get("stage2_8_probes_file", "ibl_asd_stage2_8_probes.parquet"))
    b8 = pd.read_parquet(derived_dir / cfg["paths"].get("stage2_8_beh_file", "ibl_asd_stage2_8_session_rt.parquet"))
    b6 = pd.read_parquet(derived_dir / "ibl_asd_stage2_6_behavior.parquet")
    u_all = pd.read_parquet(derived_dir / cfg["paths"]["asd_units_file"])
    sessions, datasets = ensure_ibl_cache(cache_dir)

    vpv = p8[(p8["region"] == "Visual") & (p8["inh_subset"] == "PV") & (p8["label_source"] == "mm_raw")].copy()
    vpv_wf = (
        p8[(p8["region"] == "Visual") & (p8["inh_subset"] == "PV") & (p8["label_source"] == "wf_raw")][
            ["probe_uid", "n_inh", "kernel_xcorr_lag_ms", "kernel_xcorr_peak", "early_xcorr_lag_ms"]
        ]
        .rename(
            columns={
                "n_inh": "wf_n_pv",
                "kernel_xcorr_lag_ms": "wf_lag_ms",
                "kernel_xcorr_peak": "wf_peak",
                "early_xcorr_lag_ms": "wf_early_lag_ms",
            }
        )
    )
    vpv = vpv.merge(vpv_wf, on="probe_uid", how="left")
    vpv = vpv.merge(
        b8[
            [
                "eid",
                "session_median_gocue_offset_ms",
                "session_median_move_dur_ms",
                "frac_fast_rt_100ms",
                "frac_fast_rt_50ms",
                "n_valid_rt_trials",
            ]
        ],
        on="eid",
        how="left",
    )

    vu = u_all[u_all["is_visual_cortex"] == True].copy()
    probe_meta = (
        vu.groupby("probe_uid")
        .agg(
            vis_areas=("structure_acronym", lambda s: ",".join(sorted(set(s.astype(str))))),
            pv_areas=(
                "structure_acronym",
                lambda s: ",".join(sorted(set(s[vu.loc[s.index, "pred_mm_raw"] == "PV"].astype(str)))),
            ),
            pv_layers=(
                "layer",
                lambda s: ",".join(sorted(set(s[vu.loc[s.index, "pred_mm_raw"] == "PV"].astype(str)))),
            ),
            pv_mean_fr_hz=(
                "firing_rate_hz",
                lambda s: float(s[vu.loc[s.index, "pred_mm_raw"] == "PV"].mean())
                if (vu.loc[s.index, "pred_mm_raw"] == "PV").any()
                else np.nan,
            ),
            exc_mean_fr_hz=(
                "firing_rate_hz",
                lambda s: float(s[vu.loc[s.index, "pred_mm_raw"] == "EXC"].mean())
                if (vu.loc[s.index, "pred_mm_raw"] == "EXC").any()
                else np.nan,
            ),
            pv_mean_depth=(
                "normalized_cortical_depth",
                lambda s: float(s[vu.loc[s.index, "pred_mm_raw"] == "PV"].mean())
                if (vu.loc[s.index, "pred_mm_raw"] == "PV").any()
                else np.nan,
            ),
        )
        .reset_index()
    )
    vpv = vpv.merge(probe_meta, on="probe_uid", how="left")
    vpv = vpv.merge(
        b6[
            [
                "subject",
                "act_alpha",
                "act_beta_stim",
                "act_beta_prior",
                "act_lapse_mean",
                "act_delta_ll_per_trial",
                "zero_c_bias_shift",
                "stim_alpha",
                "stim_beta_prior",
                "stim_delta_ll_per_trial",
            ]
        ],
        on="subject",
        how="left",
    )

    trials_cache: dict[str, pd.DataFrame] = {}
    probe_extra: list[dict[str, Any]] = []
    exc_traces: list[np.ndarray] = []
    pv_traces: list[np.ndarray] = []
    wf_rows: list[dict[str, Any]] = []

    for p_idx, (_, pr) in enumerate(vpv.sort_values(["genotype", "subject", "probe_uid"]).iterrows()):
        puid = str(pr["probe_uid"])
        eid = str(pr["eid"])
        srow = sessions.loc[eid]
        p_df = vu[vu["probe_uid"] == puid].copy().reset_index(drop=True)
        prefix = str(p_df["probe_prefix"].iloc[0])
        lab_str = str(srow["lab"]) if "lab" in srow.index else ""
        date_str = str(srow["date"])[:10] if "date" in srow.index else ""
        date_ord = int(pd.Timestamp(date_str).toordinal()) if date_str else -1
        date_days = float(date_ord - 737800) if date_ord > 0 else np.nan

        if eid not in trials_cache:
            tp = _get_trials_file(cache_dir, srow, datasets.loc[[eid]])
            trials_cache[eid] = pd.read_parquet(tp)
        tdf = trials_cache[eid]

        cl = np.array(tdf["contrastLeft"], dtype=np.float64, copy=True)
        cr = np.array(tdf["contrastRight"], dtype=np.float64, copy=True)
        stim_on = np.array(tdf["stimOn_times"], dtype=np.float64, copy=True)
        fm = np.array(tdf["firstMovement_times"], dtype=np.float64, copy=True)
        fb = np.array(tdf["feedbackType"], dtype=np.float64, copy=True)
        ch = np.array(tdf["choice"], dtype=np.float64, copy=True)
        pl = np.array(tdf["probabilityLeft"], dtype=np.float64, copy=True)

        both_nan = np.isnan(cl) & np.isnan(cr)
        raw_sc = np.where(both_nan, np.nan, np.nan_to_num(cl, 0.0) - np.nan_to_num(cr, 0.0))
        valid_t = np.isfinite(stim_on) & np.isfinite(raw_sc)

        stim_v = stim_on[valid_t]
        sc_v = raw_sc[valid_t]
        fm_v = fm[valid_t]
        rt_v = (fm - stim_on)[valid_t]
        fb_v = fb[valid_t]
        ch_v = ch[valid_t]
        pl_v = pl[valid_t]

        sp_t = np.load(_local_dataset_path(cache_dir, srow, f"{prefix}/spikes.times.npy")).astype(np.float64)
        sp_c = np.load(_local_dataset_path(cache_dir, srow, f"{prefix}/spikes.clusters.npy")).astype(np.int64)
        cids = p_df["cluster_id"].astype(int).tolist()
        m_need = np.isin(sp_c, cids)
        sub_t, sub_c = sp_t[m_need], sp_c[m_need]
        ord_i = np.argsort(sub_c, kind="mergesort")
        sub_t, sub_c = sub_t[ord_i], sub_c[ord_i]
        uc, i0, cnts = np.unique(sub_c, return_index=True, return_counts=True)
        sp_map = {int(c): np.sort(sub_t[s0 : s0 + cn]) for c, s0, cn in zip(uc, i0, cnts)}
        sp_list = [sp_map.get(cid, np.empty(0, dtype=np.float64)) for cid in cids]
        sp_lens = np.array([a.size for a in sp_list], dtype=np.int64)
        sp_ends = np.cumsum(sp_lens)
        sp_starts = sp_ends - sp_lens
        sp_concat = np.concatenate(sp_list) if int(sp_lens.sum()) > 0 else np.empty(0, dtype=np.float64)

        counts = _bin_probe_spikes_2ms(sp_concat, sp_starts, sp_ends, stim_v, -0.30, 0.002, 350)

        # Odd-trial hemisphere alignment matching Stage 2.7/2.8
        odd_m = (np.arange(len(sc_v)) % 2) == 1
        odd_l = odd_m & (sc_v >= 0.25)
        odd_r = odd_m & (sc_v <= -0.25)
        flip_side = 1.0
        if np.sum(odd_l) >= 5 and np.sum(odd_r) >= 5:
            bp = counts[:, :, 50:150].mean(axis=(0, 2))
            ep = counts[:, :, 165:225].mean(axis=(0, 2)) - bp
            if float(np.mean(ep[odd_r])) > float(np.mean(ep[odd_l])):
                flip_side = -1.0
        ac = flip_side * sc_v

        hc = np.abs(ac) >= 0.25
        contra_hc = ac >= 0.25
        ipsi_hc = ac <= -0.25
        lc = (np.abs(ac) > 0.01) & (np.abs(ac) < 0.25)
        zc = np.abs(ac) < 0.01
        corr_hc = hc & (fb_v == 1)
        err_hc = hc & (fb_v == -1)
        cong_hc = hc & (((pl_v == 0.8) & (sc_v > 0)) | ((pl_v == 0.2) & (sc_v < 0)))
        incong_hc = hc & (((pl_v == 0.8) & (sc_v < 0)) | ((pl_v == 0.2) & (sc_v > 0)))

        valid_rt_hc = hc & np.isfinite(rt_v) & (rt_v > 0.0) & (rt_v < 2.0)
        med_rt_hc = float(np.median(rt_v[valid_rt_hc])) if np.sum(valid_rt_hc) >= 10 else np.nan
        fast_hc = valid_rt_hc & (rt_v <= med_rt_hc) if np.isfinite(med_rt_hc) else np.zeros_like(hc)
        slow_hc = valid_rt_hc & (rt_v > med_rt_hc) if np.isfinite(med_rt_hc) else np.zeros_like(hc)

        resp_m = ch_v != 0
        rt_corr = rt_v[(fb_v == 1) & np.isfinite(rt_v) & (rt_v > 0.0) & (rt_v < 2.0)]
        rt_err = rt_v[(fb_v == -1) & np.isfinite(rt_v) & (rt_v > 0.0) & (rt_v < 2.0)]

        # Movement-aligned HC window [-0.20, +0.25 s]
        hc_mv = valid_rt_hc & np.isfinite(fm_v)
        cm = (
            _bin_probe_spikes_2ms(sp_concat, sp_starts, sp_ends, fm_v[hc_mv], -0.20, 0.002, 225)
            if int(np.sum(hc_mv)) >= 15
            else None
        )

        # Evaluate both mm_raw (primary) and wf_raw (circularity control)
        for lbl_src, pred_col in [("mm_raw", "pred_mm_raw"), ("wf_raw", "pred_wf_raw")]:
            preds = p_df[pred_col].to_numpy()
            exc_idx = np.where(preds == "EXC")[0]
            pv_idx = np.where(preds == "PV")[0]
            if exc_idx.size < 2 or pv_idx.size < 1:
                continue

            def _lag_mask(mask: np.ndarray, sl: slice = slice(100, 325), max_bins: int = 50) -> tuple[float, float, int]:
                n_m = int(np.sum(mask))
                if n_m < 10:
                    return np.nan, np.nan, n_m
                ef = counts[exc_idx][:, mask, sl].mean(axis=(0, 1)) * 500.0
                pf = counts[pv_idx][:, mask, sl].mean(axis=(0, 1)) * 500.0
                k, _ = compute_kernel_lag_xcorr(ef, pf, max_lag_bins=max_bins, bin_ms=2.0)
                return float(k["kernel_xcorr_lag_ms"]), float(k["kernel_xcorr_peak"]), n_m

            lag_hc, pk_hc, n_hc_m = _lag_mask(hc)
            lag_contra, pk_contra, _ = _lag_mask(contra_hc)
            lag_ipsi, pk_ipsi, _ = _lag_mask(ipsi_hc)
            lag_lc, pk_lc, _ = _lag_mask(lc)
            lag_zc, pk_zc, _ = _lag_mask(zc)
            lag_corr, pk_corr, n_corr_m = _lag_mask(corr_hc)
            lag_err, pk_err, n_err_m = _lag_mask(err_hc)
            lag_cong, pk_cong, _ = _lag_mask(cong_hc)
            lag_incong, pk_incong, _ = _lag_mask(incong_hc)
            lag_fast, pk_fast, _ = _lag_mask(fast_hc)
            lag_slow, pk_slow, _ = _lag_mask(slow_hc)
            lag_late, pk_late, _ = _lag_mask(hc, sl=slice(200, 325), max_bins=40)  # [+0.10, +0.35 s]

            if cm is not None:
                ef_mv = cm[exc_idx].mean(axis=(0, 1)) * 500.0
                pf_mv = cm[pv_idx].mean(axis=(0, 1)) * 500.0
                km_res, _ = compute_kernel_lag_xcorr(ef_mv, pf_mv, max_lag_bins=50, bin_ms=2.0)
                lag_move, pk_move = float(km_res["kernel_xcorr_lag_ms"]), float(km_res["kernel_xcorr_peak"])
            else:
                lag_move, pk_move = np.nan, np.nan

            ef_full = counts[exc_idx][:, hc, 100:325].mean(axis=(0, 1)) * 500.0
            pf_full = counts[pv_idx][:, hc, 100:325].mean(axis=(0, 1)) * 500.0
            e_com = _compute_com_ms(ef_full)
            p_com = _compute_com_ms(pf_full)

            # Trial-count-matched subsampling of Correct HC trials to match Error HC trial count
            corr_idx = np.where(corr_hc)[0]
            if n_err_m >= 10 and corr_idx.size >= n_err_m:
                n_boot = 200
                boot_rng = np.random.default_rng(1000 + p_idx * 17 + (0 if lbl_src == "mm_raw" else 1))
                b_lags, b_pks = [], []
                e_corr_trials = counts[exc_idx][:, corr_idx, 100:325].mean(axis=0) * 500.0
                p_corr_trials = counts[pv_idx][:, corr_idx, 100:325].mean(axis=0) * 500.0
                for _ in range(n_boot):
                    sel = boot_rng.choice(corr_idx.size, size=n_err_m, replace=False)
                    k_b, _ = compute_kernel_lag_xcorr(
                        e_corr_trials[sel].mean(axis=0),
                        p_corr_trials[sel].mean(axis=0),
                        max_lag_bins=50,
                        bin_ms=2.0,
                    )
                    if np.isfinite(k_b["kernel_xcorr_lag_ms"]):
                        b_lags.append(float(k_b["kernel_xcorr_lag_ms"]))
                        b_pks.append(float(k_b["kernel_xcorr_peak"]))
                lag_corr_matched_mean = float(np.mean(b_lags)) if b_lags else np.nan
                lag_corr_matched_median = float(np.median(b_lags)) if b_lags else np.nan
                lag_corr_matched_sd = float(np.std(b_lags, ddof=1)) if len(b_lags) > 1 else np.nan
                pk_corr_matched_mean = float(np.mean(b_pks)) if b_pks else np.nan
            else:
                lag_corr_matched_mean = np.nan
                lag_corr_matched_median = np.nan
                lag_corr_matched_sd = np.nan
                pk_corr_matched_mean = np.nan

            if lbl_src == "wf_raw":
                wf_rows.append(
                    {
                        "probe_uid": puid,
                        "eid": eid,
                        "subject": str(pr["subject"]),
                        "genotype": str(pr["genotype"]),
                        "lag_hc": lag_hc,
                        "pk_hc": pk_hc,
                        "lag_contra": lag_contra,
                        "lag_ipsi": lag_ipsi,
                        "lag_lc": lag_lc,
                        "lag_zc": lag_zc,
                        "lag_corr": lag_corr,
                        "lag_corr_matched_mean": lag_corr_matched_mean,
                        "lag_corr_matched_median": lag_corr_matched_median,
                        "lag_err": lag_err,
                        "lag_cong": lag_cong,
                        "lag_incong": lag_incong,
                        "lag_fast": lag_fast,
                        "lag_slow": lag_slow,
                        "lag_late": lag_late,
                        "lag_move": lag_move,
                        "com_diff_ms": p_com - e_com,
                    }
                )
                continue

            exc_traces.append(gaussian_filter1d(ef_full, sigma=2.0).astype(np.float32))
            pv_traces.append(gaussian_filter1d(pf_full, sigma=2.0).astype(np.float32))

            pv_areas_str = str(pr["pv_areas"])
            probe_extra.append(
                {
                    "probe_uid": puid,
                    "lab": lab_str,
                    "task_protocol": str(srow["task_protocol"]),
                    "date": date_str,
                    "date_ordinal": date_ord,
                    "date_days": date_days,
                    "is_visp": "VISp" in pv_areas_str,
                    "n_trials_total": int(len(tdf)),
                    "n_trials_valid": int(len(stim_v)),
                    "n_biased_trials": int(np.sum((pl_v == 0.2) | (pl_v == 0.8))),
                    "n_unbiased_trials": int(np.sum(pl_v == 0.5)),
                    "n_hc_trials": n_hc_m,
                    "n_lc_trials": int(np.sum(lc)),
                    "n_zc_trials": int(np.sum(zc)),
                    "n_corr_hc": n_corr_m,
                    "n_err_hc": n_err_m,
                    "acc_all": float(np.nanmean(fb_v[resp_m] == 1)) if np.any(resp_m) else np.nan,
                    "acc_hc": float(np.nanmean(fb_v[hc & resp_m] == 1)) if np.any(hc & resp_m) else np.nan,
                    "acc_lc": float(np.nanmean(fb_v[lc & resp_m] == 1)) if np.any(lc & resp_m) else np.nan,
                    "frac_no_go": float(np.nanmean(ch_v == 0)),
                    "frac_left_choice": float(np.nanmean(ch_v[resp_m] == -1)) if np.any(resp_m) else np.nan,
                    "rt_hc_ms": float(med_rt_hc * 1000.0) if np.isfinite(med_rt_hc) else np.nan,
                    "rt_corr_ms": float(np.median(rt_corr) * 1000.0) if rt_corr.size >= 5 else np.nan,
                    "rt_err_ms": float(np.median(rt_err) * 1000.0) if rt_err.size >= 5 else np.nan,
                    "lag_hc_check": lag_hc,
                    "lag_contra": lag_contra,
                    "pk_contra": pk_contra,
                    "lag_ipsi": lag_ipsi,
                    "pk_ipsi": pk_ipsi,
                    "lag_lc": lag_lc,
                    "pk_lc": pk_lc,
                    "lag_zc": lag_zc,
                    "pk_zc": pk_zc,
                    "lag_corr": lag_corr,
                    "pk_corr": pk_corr,
                    "lag_corr_matched_mean": lag_corr_matched_mean,
                    "lag_corr_matched_median": lag_corr_matched_median,
                    "lag_corr_matched_sd": lag_corr_matched_sd,
                    "pk_corr_matched_mean": pk_corr_matched_mean,
                    "lag_err": lag_err,
                    "pk_err": pk_err,
                    "lag_cong": lag_cong,
                    "pk_cong": pk_cong,
                    "lag_incong": lag_incong,
                    "pk_incong": pk_incong,
                    "lag_fast": lag_fast,
                    "pk_fast": pk_fast,
                    "lag_slow": lag_slow,
                    "pk_slow": pk_slow,
                    "lag_late": lag_late,
                    "pk_late": pk_late,
                    "lag_move": lag_move,
                    "pk_move": pk_move,
                    "e_com_ms": e_com,
                    "p_com_ms": p_com,
                    "com_diff_ms": p_com - e_com,
                }
            )

    extra_df = pd.DataFrame(probe_extra)
    merged = vpv.merge(extra_df, on="probe_uid", how="inner")
    merged = merged.sort_values(["genotype", "subject", "probe_uid"]).reset_index(drop=True)
    wf_df = pd.DataFrame(wf_rows)
    traces = {
        "exc_fine_hz": np.stack(exc_traces, axis=0),
        "pv_fine_hz": np.stack(pv_traces, axis=0),
        "probe_uids": merged["probe_uid"].to_numpy(),
    }
    return merged, wf_df, traces


def _aggregate_mouse_table(probes_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate peak >= 0.30 Visual PV probes to the exact 25 mouse points in Panel 2."""
    sub30 = probes_df[probes_df["kernel_xcorr_peak"] >= 0.30].copy()
    num_cols = [
        "kernel_xcorr_lag_ms",
        "kernel_xcorr_peak",
        "early_xcorr_lag_ms",
        "lag_late",
        "lag_move",
        "e_com_ms",
        "p_com_ms",
        "com_diff_ms",
        "lag_contra",
        "lag_ipsi",
        "lag_lc",
        "lag_zc",
        "lag_corr",
        "lag_corr_matched_mean",
        "lag_corr_matched_median",
        "lag_corr_matched_sd",
        "pk_corr_matched_mean",
        "lag_err",
        "lag_cong",
        "lag_incong",
        "lag_fast",
        "lag_slow",
        "date_ordinal",
        "date_days",
        "n_trials_total",
        "n_hc_trials",
        "acc_all",
        "acc_hc",
        "acc_lc",
        "frac_no_go",
        "rt_hc_ms",
        "session_median_rt_ms",
        "session_median_move_dur_ms",
        "frac_fast_rt_100ms",
        "pv_mean_fr_hz",
        "exc_mean_fr_hz",
        "pv_mean_depth",
        "act_alpha",
        "act_beta_stim",
        "act_beta_prior",
        "act_lapse_mean",
        "act_delta_ll_per_trial",
        "zero_c_bias_shift",
    ]
    agg_dict: dict[str, Any] = {
        "n_probes": ("probe_uid", "count"),
        "n_pv_tot": ("n_inh", "sum"),
        "n_exc_tot": ("n_exc", "sum"),
        "labs": ("lab", lambda s: " | ".join(sorted(set(s.astype(str))))),
        "dates": ("date", lambda s: " | ".join(sorted(set(s.astype(str))))),
        "pv_areas": ("pv_areas", lambda s: " | ".join(sorted(set(s.astype(str))))),
        "pv_layers": ("pv_layers", lambda s: " | ".join(sorted(set(s.astype(str))))),
        "task_protocols": ("task_protocol", lambda s: " | ".join(sorted(set(s.astype(str))))),
        "is_visp": ("is_visp", "any"),
    }
    for c in num_cols:
        agg_dict[c] = (c, "mean")
    m_df = sub30.groupby(["genotype", "subject"], as_index=False).agg(**agg_dict)
    return m_df.sort_values(["genotype", "kernel_xcorr_lag_ms"]).reset_index(drop=True)


def _run_behavioral_audit_stats(
    probes_df: pd.DataFrame,
    wf_df: pd.DataFrame,
    mouse_df: pd.DataFrame,
    n_perm: int = 5000,
) -> dict[str, Any]:
    """Run All_ASD vs WT permutation contrasts, paired condition checks, subgroup audits, and correlations."""
    sub30 = probes_df[probes_df["kernel_xcorr_peak"] >= 0.30].copy()
    wf30 = wf_df[wf_df["pk_hc"] >= 0.30].copy() if not wf_df.empty else wf_df

    cond_metrics = [
        ("kernel_xcorr_lag_ms", "HC >=25% (Full Win)"),
        ("lag_contra", "Contra/Pref HC"),
        ("lag_ipsi", "Ipsi/Non-Pref HC"),
        ("lag_lc", "Low Contrast (6.25-12.5%)"),
        ("lag_zc", "Zero Contrast (0% + GoCue)"),
        ("lag_corr", "Correct HC Trials"),
        ("lag_err", "Error HC Trials"),
        ("lag_cong", "Prior-Congruent HC"),
        ("lag_incong", "Prior-Incongruent HC"),
        ("lag_fast", "Fast-RT Half HC"),
        ("lag_slow", "Slow-RT Half HC"),
        ("early_xcorr_lag_ms", "Early Sensory [-50,+150ms]"),
        ("lag_late", "Late Window [+100,+350ms]"),
        ("lag_move", "Movement-Aligned HC"),
        ("e_com_ms", "EXC Evoked COM (ms)"),
        ("p_com_ms", "PV Evoked COM (ms)"),
        ("com_diff_ms", "PV - EXC COM Diff (ms)"),
    ]
    wf_col_map = {
        "kernel_xcorr_lag_ms": "lag_hc",
        "lag_contra": "lag_contra",
        "lag_ipsi": "lag_ipsi",
        "lag_lc": "lag_lc",
        "lag_zc": "lag_zc",
        "lag_corr": "lag_corr",
        "lag_err": "lag_err",
        "lag_cong": "lag_cong",
        "lag_incong": "lag_incong",
        "lag_fast": "lag_fast",
        "lag_slow": "lag_slow",
        "early_xcorr_lag_ms": "early_xcorr_lag_ms",
        "lag_late": "lag_late",
        "lag_move": "lag_move",
        "com_diff_ms": "com_diff_ms",
    }

    pool_mm = sub30.assign(genotype=np.where(sub30["genotype"] == "WT", "WT", "Fmr1"))
    pool_wf = wf30.assign(genotype=np.where(wf30["genotype"] == "WT", "WT", "Fmr1")) if not wf30.empty else wf30

    cond_contrasts: list[dict[str, Any]] = []
    for col, label in cond_metrics:
        r_mm = fit_mouse_clustered_contrast(
            pool_mm, col, min_units_per_group=4, min_mice_per_group=4, n_perm=n_perm
        ).get("Fmr1")
        if r_mm is None:
            continue
        wf_c = wf_col_map.get(col)
        r_wf = (
            fit_mouse_clustered_contrast(
                pool_wf, wf_c, min_units_per_group=3, min_mice_per_group=3, n_perm=n_perm
            ).get("Fmr1")
            if (wf_c and not pool_wf.empty and wf_c in pool_wf.columns)
            else None
        )
        cond_contrasts.append(
            {
                "metric": col,
                "label": label,
                **r_mm,
                "wf_raw_beta": r_wf["beta"] if r_wf else None,
                "wf_raw_perm_p": r_wf["perm_p"] if r_wf else None,
                "dir_match_wf_raw": (
                    bool(np.sign(r_wf["beta"]) == np.sign(r_mm["beta"])) if r_wf is not None else None
                ),
            }
        )
    apply_bh_fdr_to_records(cond_contrasts, p_key="perm_p", q_key="perm_q_value", sig_key="perm_fdr_sig")

    # Behavioral & anatomical matched subgroup robustness checks on kernel_xcorr_lag_ms
    med_rt = float(sub30["rt_hc_ms"].median())
    med_acc = float(sub30["acc_hc"].median())
    med_prior = float(sub30["act_beta_prior"].median())
    subgroup_defs = [
        ("all_25m_peak30", "All Mice (peak>=0.30)", sub30),
        ("all_probes_unfiltered", "All 35 Visual PV Probes", probes_df),
        ("high_acc_matched", "High-Acc Matched (acc_hc>=0.80, n>=400)", sub30[(sub30["acc_hc"] >= 0.80) & (sub30["n_trials_total"] >= 400)]),
        ("visp_only", "Primary Visual Cortex (VISp)", sub30[sub30["is_visp"] == True]),
        ("higher_order_vis_only", "Higher-Order Visual (VISa/am/pm/l/rl)", sub30[sub30["is_visp"] == False]),
        ("fast_rt_mice", f"Fast-RT Sessions (<= {med_rt:.0f} ms)", sub30[sub30["rt_hc_ms"] <= med_rt]),
        ("slow_rt_mice", f"Slow-RT Sessions (> {med_rt:.0f} ms)", sub30[sub30["rt_hc_ms"] > med_rt]),
        ("high_acc_split", f"Higher Accuracy (>= {med_acc:.2f})", sub30[sub30["acc_hc"] >= med_acc]),
        ("low_prior_wt", f"Low Subjective Prior (<= {med_prior:.2f})", sub30[sub30["act_beta_prior"] <= med_prior]),
        ("high_prior_wt", f"High Subjective Prior (> {med_prior:.2f})", sub30[sub30["act_beta_prior"] > med_prior]),
        ("layer_5_6_only", "Deep L5/L6 Only (excl L2/3/4)", sub30[~sub30["pv_layers"].str.contains("L2/3|L4|L1", na=False)]),
        ("no_single_pv_gt1", "Multi-PV Probes (>= 2 PV units)", sub30[sub30["n_inh"] >= 2]),
    ]
    subgroup_rows: list[dict[str, Any]] = []
    for key, label, sdf in subgroup_defs:
        sp = sdf.assign(genotype=np.where(sdf["genotype"] == "WT", "WT", "Fmr1"))
        r_s = fit_mouse_clustered_contrast(
            sp, "kernel_xcorr_lag_ms", min_units_per_group=2, min_mice_per_group=2, n_perm=n_perm
        ).get("Fmr1")
        if r_s is None:
            continue
        subgroup_rows.append({"subset_key": key, "label": label, **r_s})
    apply_bh_fdr_to_records(subgroup_rows, p_key="perm_p", q_key="perm_q_value", sig_key="perm_fdr_sig")

    # Within-WT & within-ASD paired condition differences (mouse level)
    paired_defs = [
        ("correct_vs_error_hc", "lag_corr", "lag_err", "Correct - Error (HC)"),
        ("contra_vs_ipsi_hc", "lag_contra", "lag_ipsi", "Contra - Ipsi (HC)"),
        ("congruent_vs_incong_hc", "lag_cong", "lag_incong", "Prior Congruent - Incongruent (HC)"),
        ("fast_vs_slow_rt_hc", "lag_fast", "lag_slow", "Fast RT - Slow RT (HC)"),
        ("hc_vs_low_c", "kernel_xcorr_lag_ms", "lag_lc", "HC >=25% - Low Contrast"),
        ("early_vs_late_win", "early_xcorr_lag_ms", "lag_late", "Early [-50,150] - Late [100,350]"),
    ]
    paired_rows: list[dict[str, Any]] = []
    for grp_name, gm in [("WT", mouse_df[mouse_df["genotype"] == "WT"]), ("All_ASD", mouse_df[mouse_df["genotype"] != "WT"]), ("All_25", mouse_df)]:
        for pkey, ca, cb, plbl in paired_defs:
            sub = gm[[ca, cb]].dropna()
            diffs = (sub[ca] - sub[cb]).to_numpy(dtype=np.float64)
            sf_p, wx_p, n_m = _signflip_perm_pvalue(diffs, n_perm=n_perm)
            paired_rows.append(
                {
                    "group": grp_name,
                    "comparison": pkey,
                    "label": plbl,
                    "n_mice": n_m,
                    "mean_a": float(sub[ca].mean()) if n_m else np.nan,
                    "mean_b": float(sub[cb].mean()) if n_m else np.nan,
                    "mean_diff": float(np.mean(diffs)) if n_m else np.nan,
                    "sem_diff": float(np.std(diffs, ddof=1) / np.sqrt(n_m)) if n_m > 1 else np.nan,
                    "signflip_p": sf_p,
                    "wilcoxon_p": wx_p,
                }
            )

    # Behavioral parameter correlations & ASD vs WT comparisons across the 25 mice
    corr_cols = [
        "acc_all",
        "acc_hc",
        "acc_lc",
        "frac_no_go",
        "rt_hc_ms",
        "session_median_move_dur_ms",
        "n_trials_total",
        "act_alpha",
        "act_beta_stim",
        "act_beta_prior",
        "act_lapse_mean",
        "zero_c_bias_shift",
        "n_pv_tot",
        "n_exc_tot",
        "pv_mean_fr_hz",
        "exc_mean_fr_hz",
        "pv_mean_depth",
        "kernel_xcorr_peak",
    ]
    corr_rows: list[dict[str, Any]] = []
    for scope, sdf in [("WT", mouse_df[mouse_df["genotype"] == "WT"]), ("All_ASD", mouse_df[mouse_df["genotype"] != "WT"]), ("All_25", mouse_df)]:
        for c in corr_cols:
            sub = sdf[["kernel_xcorr_lag_ms", c]].dropna()
            if len(sub) < 5:
                continue
            rho, pval = stats.spearmanr(sub["kernel_xcorr_lag_ms"], sub[c])
            corr_rows.append(
                {
                    "scope": scope,
                    "covariate": c,
                    "n_mice": int(len(sub)),
                    "spearman_rho": float(rho),
                    "spearman_p": float(pval),
                }
            )

    # Behavioral performance differences across genotypes within the 25 Visual PV mice
    beh_group_rows: list[dict[str, Any]] = []
    beh_cols = [
        "acc_all",
        "acc_hc",
        "acc_lc",
        "frac_no_go",
        "rt_hc_ms",
        "session_median_move_dur_ms",
        "n_trials_total",
        "act_alpha",
        "act_beta_stim",
        "act_beta_prior",
        "zero_c_bias_shift",
    ]
    wt_m = mouse_df[mouse_df["genotype"] == "WT"]
    asd_m = mouse_df[mouse_df["genotype"] != "WT"]
    for c in beh_cols:
        wv = wt_m[c].dropna().to_numpy(dtype=np.float64)
        av = asd_m[c].dropna().to_numpy(dtype=np.float64)
        if wv.size >= 3 and av.size >= 3:
            mw_p = float(stats.mannwhitneyu(av, wv).pvalue)
            beh_group_rows.append(
                {
                    "metric": c,
                    "wt_mean": float(np.mean(wv)),
                    "wt_sd": float(np.std(wv, ddof=1)),
                    "asd_mean": float(np.mean(av)),
                    "asd_sd": float(np.std(av, ddof=1)),
                    "mw_p": mw_p,
                }
            )

    # --- Audit 1: WT pv_mean_depth-controlled partial Spearman & nonparametric outlier/Fisher checks ---
    wt_no41 = wt_m[wt_m["subject"] != "NYU-41"]
    wt_partial_rows: list[dict[str, Any]] = []
    for scope_lbl, sdf in [("WT_all_11m", wt_m), ("WT_excl_NYU41_10m", wt_no41)]:
        for cov in ("act_alpha", "act_beta_prior"):
            sub_p = sdf[["kernel_xcorr_lag_ms", cov, "pv_mean_depth"]].dropna()
            raw_rho, raw_p = stats.spearmanr(sub_p["kernel_xcorr_lag_ms"], sub_p[cov])
            part = _partial_spearman(
                sub_p["kernel_xcorr_lag_ms"].to_numpy(dtype=np.float64),
                sub_p[cov].to_numpy(dtype=np.float64),
                sub_p["pv_mean_depth"].to_numpy(dtype=np.float64),
                n_perm=10000,
            )
            wt_partial_rows.append(
                {
                    "scope": scope_lbl,
                    "covariate": cov,
                    "control": "pv_mean_depth",
                    "n_mice": int(len(sub_p)),
                    "raw_spearman_rho": float(raw_rho),
                    "raw_spearman_p": float(raw_p),
                    "partial_spearman_rho": part["partial_rho"],
                    "partial_param_p": part["t_p"],
                    "partial_perm_p": part["perm_p"],
                }
            )
    ab_rho, ab_p = stats.spearmanr(wt_m["act_alpha"], wt_m["act_beta_prior"])

    m_no41_38 = mouse_df[~mouse_df["subject"].isin(["NYU-41", "NYU-38"])]
    wt_no41_38 = m_no41_38[m_no41_38["genotype"] == "WT"]["kernel_xcorr_lag_ms"].to_numpy(dtype=np.float64)
    asd_no41_38 = m_no41_38[m_no41_38["genotype"] != "WT"]["kernel_xcorr_lag_ms"].to_numpy(dtype=np.float64)
    p_no41_38 = fit_mouse_clustered_contrast(
        pool_mm[~pool_mm["subject"].isin(["NYU-41", "NYU-38"])],
        "kernel_xcorr_lag_ms",
        min_units_per_group=4,
        min_mice_per_group=4,
        n_perm=n_perm,
    ).get("Fmr1")

    fisher_tables: dict[str, Any] = {}
    for fkey, col in [("hc_lt_0ms", "kernel_xcorr_lag_ms"), ("corr_hc_lt_0ms", "lag_corr")]:
        wt_neg = int((wt_m[col] < 0.0).sum())
        wt_pos = int((wt_m[col] >= 0.0).sum())
        asd_neg = int((asd_m[col] < 0.0).sum())
        asd_pos = int((asd_m[col] >= 0.0).sum())
        or_val, f_p = stats.fisher_exact([[wt_neg, wt_pos], [asd_neg, asd_pos]])
        fisher_tables[fkey] = {
            "wt_neg": wt_neg,
            "wt_nonneg": wt_pos,
            "asd_neg": asd_neg,
            "asd_nonneg": asd_pos,
            "odds_ratio": float(or_val),
            "fisher_p": float(f_p),
        }

    # Mouse-level PV Mean Depth x Genotype interaction (y ~ 1 + is_asd + depth_c + is_asd*depth_c)
    m_inter = mouse_df[["kernel_xcorr_lag_ms", "pv_mean_depth", "genotype"]].dropna()
    y_i = m_inter["kernel_xcorr_lag_ms"].to_numpy(dtype=np.float64)
    g_asd = (m_inter["genotype"] != "WT").to_numpy(dtype=np.float64)
    d_i = m_inter["pv_mean_depth"].to_numpy(dtype=np.float64)
    dc_i = d_i - float(np.mean(d_i))
    X_i = np.column_stack([np.ones(len(y_i), dtype=np.float64), g_asd, dc_i, g_asd * dc_i])
    coef_i = np.linalg.lstsq(X_i, y_i, rcond=None)[0]
    resid_i = y_i - X_i @ coef_i
    df_i = max(len(y_i) - 4, 1)
    s2_i = float(np.sum(resid_i * resid_i) / df_i)
    cov_i = s2_i * np.linalg.inv(X_i.T @ X_i)
    b_inter = float(coef_i[3])
    se_inter = float(np.sqrt(max(cov_i[3, 3], 1e-18)))
    t_p_inter = float(2.0 * stats.t.sf(abs(b_inter / se_inter), df=df_i))
    n_perm_inter = 10000
    rng_i = np.random.default_rng(42)
    b_perms = np.empty(n_perm_inter, dtype=np.float64)
    for pi_perm in range(n_perm_inter):
        g_p = rng_i.permutation(g_asd)
        X_p = np.column_stack([np.ones(len(y_i), dtype=np.float64), g_p, dc_i, g_p * dc_i])
        b_perms[pi_perm] = float(np.linalg.lstsq(X_p, y_i, rcond=None)[0][3])
    perm_p_inter = float((np.sum(np.abs(b_perms) >= abs(b_inter)) + 1) / (n_perm_inter + 1))
    wt_d_rho, wt_d_p = stats.spearmanr(wt_m["pv_mean_depth"], wt_m["kernel_xcorr_lag_ms"])
    asd_d_rho, asd_d_p = stats.spearmanr(asd_m["pv_mean_depth"], asd_m["kernel_xcorr_lag_ms"])

    wt_depth_partial_audit = {
        "partial_spearman_rows": wt_partial_rows,
        "wt_alpha_vs_beta_prior": {"n_mice": int(len(wt_m)), "spearman_rho": float(ab_rho), "spearman_p": float(ab_p)},
        "depth_x_genotype_interaction": {
            "n_mice": int(len(y_i)),
            "wt_slope_ms_per_unit": float(coef_i[2]),
            "asd_slope_ms_per_unit": float(coef_i[2] + coef_i[3]),
            "slope_diff_asd_minus_wt": b_inter,
            "se_inter": se_inter,
            "t_p": t_p_inter,
            "perm_p": perm_p_inter,
            "n_perm": n_perm_inter,
            "wt_depth_spearman_rho": float(wt_d_rho),
            "wt_depth_spearman_p": float(wt_d_p),
            "asd_depth_spearman_rho": float(asd_d_rho),
            "asd_depth_spearman_p": float(asd_d_p),
        },
        "drop_nyu41_nyu38": {
            "n_wt": int(wt_no41_38.size),
            "n_asd": int(asd_no41_38.size),
            "wt_mean": float(np.mean(wt_no41_38)),
            "wt_median": float(np.median(wt_no41_38)),
            "asd_mean": float(np.mean(asd_no41_38)),
            "asd_median": float(np.median(asd_no41_38)),
            "mw_p": float(stats.mannwhitneyu(asd_no41_38, wt_no41_38).pvalue),
            "cluster_beta": float(p_no41_38["beta"]) if p_no41_38 else None,
            "cluster_perm_p": float(p_no41_38["perm_p"]) if p_no41_38 else None,
        },
        "fisher_negative_lag": fisher_tables,
    }

    # --- Audit 2: Trial-count-matched Correct HC vs Error HC subsampling ---
    matched_mm = fit_mouse_clustered_contrast(
        pool_mm, "lag_corr_matched_mean", min_units_per_group=4, min_mice_per_group=4, n_perm=n_perm
    ).get("Fmr1")
    matched_wf = (
        fit_mouse_clustered_contrast(
            pool_wf, "lag_corr_matched_mean", min_units_per_group=3, min_mice_per_group=3, n_perm=n_perm
        ).get("Fmr1")
        if (not pool_wf.empty and "lag_corr_matched_mean" in pool_wf.columns)
        else None
    )
    matched_paired: list[dict[str, Any]] = []
    for grp_name, gm in [("WT", wt_m), ("All_ASD", asd_m), ("All_25", mouse_df)]:
        for pkey, ca, cb, plbl in [
            ("matched_corr_vs_err_hc", "lag_corr_matched_mean", "lag_err", "Matched-N Correct - Error (HC)"),
            ("full_corr_vs_matched_corr_hc", "lag_corr", "lag_corr_matched_mean", "Full Correct - Matched-N Correct (HC)"),
        ]:
            sub_pair = gm[[ca, cb]].dropna()
            diffs = (sub_pair[ca] - sub_pair[cb]).to_numpy(dtype=np.float64)
            sf_p, wx_p, n_m = _signflip_perm_pvalue(diffs, n_perm=n_perm)
            matched_paired.append(
                {
                    "group": grp_name,
                    "comparison": pkey,
                    "label": plbl,
                    "n_mice": n_m,
                    "mean_a": float(sub_pair[ca].mean()) if n_m else np.nan,
                    "mean_b": float(sub_pair[cb].mean()) if n_m else np.nan,
                    "mean_diff": float(np.mean(diffs)) if n_m else np.nan,
                    "signflip_p": sf_p,
                    "wilcoxon_p": wx_p,
                }
            )
    trial_matched_audit = {
        "n_boot_per_probe": 200,
        "all_asd_vs_wt_matched_corr_mm": matched_mm,
        "all_asd_vs_wt_matched_corr_wf": matched_wf,
        "dir_match_wf_raw": (
            bool(np.sign(matched_wf["beta"]) == np.sign(matched_mm["beta"]))
            if (matched_mm is not None and matched_wf is not None)
            else None
        ),
        "boot_sd_wt_mean": float(wt_m["lag_corr_matched_sd"].dropna().mean()),
        "boot_sd_asd_mean": float(asd_m["lag_corr_matched_sd"].dropna().mean()),
        "paired_tests": matched_paired,
    }

    # --- Audit 3: Cohort recording metadata balance & covariate-adjusted models ---
    sub30_meta = sub30.copy()
    sub30_meta["year"] = pd.to_numeric(sub30_meta["date"].astype(str).str.slice(0, 4), errors="coerce")
    sub30_meta["is_visp_num"] = sub30_meta["is_visp"].astype(float)
    pool_mm_meta = pool_mm.copy()
    pool_mm_meta["year"] = pd.to_numeric(pool_mm_meta["date"].astype(str).str.slice(0, 4), errors="coerce")
    pool_mm_meta["is_visp_num"] = pool_mm_meta["is_visp"].astype(float)
    pool_wf_meta = (
        pool_wf.merge(
            sub30_meta[["probe_uid", "pv_mean_depth", "date_days", "task_protocol", "year", "is_visp_num"]].drop_duplicates("probe_uid"),
            on="probe_uid",
            how="left",
        )
        if not pool_wf.empty
        else pool_wf
    )

    def _counts_by_group(df_in: pd.DataFrame, col: str) -> dict[str, dict[str, int]]:
        out_c: dict[str, dict[str, int]] = {}
        for g_lbl, g_sub in [("WT", df_in[df_in["genotype"] == "WT"]), ("All_ASD", df_in[df_in["genotype"] != "WT"])]:
            vc = g_sub[col].astype(str).value_counts()
            out_c[g_lbl] = {str(k): int(v) for k, v in vc.items()}
        return out_c

    meta_balance_rows: list[dict[str, Any]] = []
    for lvl_name, df_lvl, cols_check in [
        ("probe_peak30", sub30_meta, ["pv_mean_depth", "date_days", "is_visp_num", "n_inh", "n_exc", "kernel_xcorr_peak"]),
        ("mouse_peak30", mouse_df, ["pv_mean_depth", "date_days", "n_pv_tot", "n_exc_tot", "kernel_xcorr_peak"]),
    ]:
        w_df = df_lvl[df_lvl["genotype"] == "WT"]
        a_df = df_lvl[df_lvl["genotype"] != "WT"]
        for mc in cols_check:
            wv = w_df[mc].dropna().to_numpy(dtype=np.float64)
            av = a_df[mc].dropna().to_numpy(dtype=np.float64)
            if wv.size >= 3 and av.size >= 3:
                meta_balance_rows.append(
                    {
                        "level": lvl_name,
                        "metric": mc,
                        "wt_mean": float(np.mean(wv)),
                        "wt_sd": float(np.std(wv, ddof=1)),
                        "asd_mean": float(np.mean(av)),
                        "asd_sd": float(np.std(av, ddof=1)),
                        "mw_p": float(stats.mannwhitneyu(av, wv).pvalue),
                    }
                )

    restricted_meta_rows: list[dict[str, Any]] = []
    meta_model_specs = [
        ("protocol_6_4_2_only", "Task Protocol 6.4.2 Only", pool_mm_meta[pool_mm_meta["task_protocol"] == "_iblrig_tasks_ephysChoiceWorld6.4.2"], pool_wf_meta[pool_wf_meta["task_protocol"] == "_iblrig_tasks_ephysChoiceWorld6.4.2"] if not pool_wf_meta.empty else pool_wf_meta, None),
        ("year_ge_2021_only", "Recorded Year >= 2021 Only", pool_mm_meta[pool_mm_meta["year"] >= 2021], pool_wf_meta[pool_wf_meta["year"] >= 2021] if not pool_wf_meta.empty else pool_wf_meta, None),
        ("adj_pv_mean_depth", "Covariate-Adjusted: pv_mean_depth", pool_mm_meta, pool_wf_meta, ["pv_mean_depth"]),
        ("adj_date_days", "Covariate-Adjusted: date_days", pool_mm_meta, pool_wf_meta, ["date_days"]),
        ("adj_depth_and_date", "Covariate-Adjusted: pv_mean_depth + date_days", pool_mm_meta, pool_wf_meta, ["pv_mean_depth", "date_days"]),
        ("adj_depth_date_visp", "Covariate-Adjusted: depth + date + is_visp", pool_mm_meta, pool_wf_meta, ["pv_mean_depth", "date_days", "is_visp_num"]),
    ]
    for mkey, mlbl, df_mm_s, df_wf_s, num_covs in meta_model_specs:
        r_m = fit_mouse_clustered_contrast(
            df_mm_s,
            "kernel_xcorr_lag_ms",
            num_covariates=num_covs,
            min_units_per_group=2,
            min_mice_per_group=2,
            n_perm=n_perm,
        ).get("Fmr1")
        if r_m is None:
            continue
        r_w = (
            fit_mouse_clustered_contrast(
                df_wf_s,
                "lag_hc",
                num_covariates=num_covs,
                min_units_per_group=2,
                min_mice_per_group=2,
                n_perm=n_perm,
            ).get("Fmr1")
            if not df_wf_s.empty
            else None
        )
        restricted_meta_rows.append(
            {
                "model_key": mkey,
                "label": mlbl,
                **r_m,
                "wf_raw_beta": r_w["beta"] if r_w else None,
                "wf_raw_perm_p": r_w["perm_p"] if r_w else None,
                "dir_match_wf_raw": (
                    bool(np.sign(r_w["beta"]) == np.sign(r_m["beta"])) if r_w is not None else None
                ),
            }
        )

    cohort_metadata_audit = {
        "probe_counts_by_lab": _counts_by_group(sub30_meta, "lab"),
        "probe_counts_by_protocol": _counts_by_group(sub30_meta, "task_protocol"),
        "probe_counts_by_year": _counts_by_group(sub30_meta, "year"),
        "probe_counts_by_visp": _counts_by_group(sub30_meta, "is_visp"),
        "balance_tests": meta_balance_rows,
        "restricted_and_adjusted_models": restricted_meta_rows,
    }

    return {
        "n_probes_total": int(len(probes_df)),
        "n_probes_peak30": int(len(sub30)),
        "n_mice_peak30": int(len(mouse_df)),
        "condition_contrasts_all_asd_vs_wt": cond_contrasts,
        "subgroup_audits_all_asd_vs_wt": subgroup_rows,
        "paired_condition_tests": paired_rows,
        "covariate_correlations": corr_rows,
        "behavior_wt_vs_asd_25mice": beh_group_rows,
        "wt_depth_partial_corr_and_nonparam": wt_depth_partial_audit,
        "trial_matched_correct_vs_error": trial_matched_audit,
        "cohort_metadata_balance": cohort_metadata_audit,
    }


def _plot_fig1_unclipped_and_waveforms(
    probes_df: pd.DataFrame,
    mouse_df: pd.DataFrame,
    traces: dict[str, np.ndarray],
    audit: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 1: Unclipped 25-mouse Panel 2 + group normalized PSTHs + individual WT/ASD probe traces."""
    fig = plt.figure(figsize=(19.5, 11.2), dpi=300, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.05, 1.25], hspace=0.33, wspace=0.22)

    # Panel A (top-left): Unclipped Panel 2 colored by HC accuracy, sized by PV count, with mouse IDs
    ax_a = fig.add_subplot(gs[0, 0])
    cmap = plt.cm.viridis
    norm_acc = Normalize(vmin=0.55, vmax=0.98)
    rng = np.random.default_rng(19)

    for gi, g in enumerate(GENOTYPES):
        gm = mouse_df[mouse_df["genotype"] == g].sort_values("kernel_xcorr_lag_ms").reset_index(drop=True)
        vals = gm["kernel_xcorr_lag_ms"].to_numpy()
        mu = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
        ax_a.bar(gi, mu, yerr=se, width=0.54, color=GEN_COLORS[g], alpha=0.28, edgecolor=GEN_COLORS[g], lw=1.4, capsize=4, zorder=1)

        # Deterministic neat horizontal spread by sorted rank
        n_g = len(gm)
        offsets = np.linspace(-0.18, 0.18, n_g) if n_g > 1 else np.array([0.0])
        xs = gi + offsets
        sizes = 42.0 + 18.0 * gm["n_pv_tot"].to_numpy()
        sc = ax_a.scatter(
            xs,
            vals,
            c=gm["acc_hc"].to_numpy(),
            cmap=cmap,
            norm=norm_acc,
            s=sizes,
            edgecolors="black",
            linewidths=0.9,
            zorder=4,
        )
        # Annotate all mice cleanly without overlap
        for idx_r, row in gm.iterrows():
            y_v = float(row["kernel_xcorr_lag_ms"])
            x_v = float(xs[idx_r])
            subj = str(row["subject"])
            if g == "WT":
                if y_v <= -30:
                    dx = 0.24 if idx_r % 2 == 0 else -0.24
                    ha = "left" if dx > 0 else "right"
                    dy = 2.0 if idx_r != 0 else -1.5
                    ax_a.annotate(
                        f"{subj} ({y_v:+.0f})",
                        xy=(x_v, y_v),
                        xytext=(x_v + dx * 0.7, y_v + dy),
                        fontsize=7.2,
                        fontweight="bold" if y_v < -60 else "normal",
                        color="#990000" if y_v < -60 else "#222222",
                        ha=ha,
                        va="center",
                        arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6),
                        zorder=5,
                    )
                elif idx_r == 5:
                    ax_a.annotate(
                        f"{subj}",
                        xy=(x_v, y_v),
                        xytext=(x_v - 0.22, y_v - 14.0),
                        fontsize=6.8,
                        ha="right",
                        va="center",
                        arrowprops=dict(arrowstyle="-", color="#777777", lw=0.5),
                    )
                elif idx_r == 7:
                    ax_a.annotate(
                        f"{subj}",
                        xy=(x_v, y_v),
                        xytext=(x_v - 0.24, y_v - 7.0),
                        fontsize=6.8,
                        ha="right",
                        va="center",
                        arrowprops=dict(arrowstyle="-", color="#777777", lw=0.5),
                    )
                elif idx_r == 10:
                    ax_a.annotate(
                        f"{subj}",
                        xy=(x_v, y_v),
                        xytext=(x_v + 0.22, y_v + 13.0),
                        fontsize=6.8,
                        ha="left",
                        va="center",
                        arrowprops=dict(arrowstyle="-", color="#777777", lw=0.5),
                    )
            elif g == "Cntnap2" and idx_r == 0:
                ax_a.annotate(
                    f"{subj} ({y_v:+.0f})",
                    xy=(x_v, y_v),
                    xytext=(x_v - 0.16, y_v - 15.0),
                    fontsize=7.0,
                    ha="right",
                    va="center",
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.5),
                )
            elif g == "Cntnap2" and idx_r == 1:
                ax_a.annotate(
                    f"{subj} ({y_v:+.0f})",
                    xy=(x_v, y_v),
                    xytext=(x_v + 0.16, y_v - 17.0),
                    fontsize=7.0,
                    ha="left",
                    va="center",
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.5),
                )
            elif g == "Cntnap2" and idx_r == 4:
                ax_a.annotate(
                    f"{subj} ({y_v:+.0f})",
                    xy=(x_v, y_v),
                    xytext=(x_v - 0.18, y_v + 8.0),
                    fontsize=7.0,
                    ha="right",
                    va="center",
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.5),
                )
            elif g == "Cntnap2" and idx_r == 5:
                ax_a.annotate(
                    f"{subj} ({y_v:+.0f})",
                    xy=(x_v, y_v),
                    xytext=(x_v + 0.18, y_v - 2.0),
                    fontsize=7.0,
                    ha="left",
                    va="center",
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.5),
                )
            else:
                if y_v >= 10.0 or y_v <= -5.0:
                    ax_a.annotate(
                        f"{subj} ({y_v:+.0f})",
                        xy=(x_v, y_v),
                        xytext=(x_v, y_v + (9.0 if y_v >= 0 else -11.0)),
                        fontsize=7.0,
                        ha="center",
                        va="center",
                        arrowprops=dict(arrowstyle="-", color="#666666", lw=0.5),
                    )

    ax_a.axhline(0.0, color="black", ls=":", lw=1.0)
    ax_a.axhline(-60.0, color="#990000", ls="--", lw=1.0, alpha=0.75)
    ax_a.text(3.45, -62.5, "Original Panel 2 cutoff (-60 ms)\nclipped NYU-41 & NYU-38", color="#990000", fontsize=7.5, ha="right", va="top", fontweight="bold")
    pool_r = next(r for r in audit["condition_contrasts_all_asd_vs_wt"] if r["metric"] == "kernel_xcorr_lag_ms")
    ax_a.text(
        1.75,
        40.5,
        f"Unclipped All_ASD (14m) vs WT (11m): beta={pool_r['beta']:+.1f} ms, perm_p={pool_r['perm_p']:.4f}",
        ha="center",
        va="center",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax_a.set_xticks(range(len(GENOTYPES)))
    ax_a.set_xticklabels([f"{g}\n(n={int((mouse_df['genotype']==g).sum())}m)" for g in GENOTYPES], fontsize=9)
    ax_a.set_ylim(-112.0, 48.0)
    ax_a.set_xlim(-0.55, 3.55)
    ax_a.set_ylabel("Mouse Mean Peak Lag t_PV - t_EXC (ms)", fontsize=9.5)
    ax_a.set_title("A. Unclipped Visual PV-EXC Decoupling (Colored by HC Acc, Sized by n_PV)", fontsize=10.2, fontweight="bold")
    cb_a = fig.colorbar(sc, ax=ax_a, shrink=0.88, pad=0.02)
    cb_a.set_label("High-Contrast Task Accuracy", fontsize=8.5)

    # Panel B (top-right): Group mean normalized EXC vs PV HC waveforms for WT-Neg5 vs WT-Near0 vs All-ASD
    ax_b = fig.add_subplot(gs[0, 1])
    t_ax = np.arange(-100, 350, 2, dtype=np.float64) + 1.0
    sub30 = probes_df[probes_df["kernel_xcorr_peak"] >= 0.30].copy()
    puid_to_idx = {str(p): i for i, p in enumerate(traces["probe_uids"])}

    wt_neg_mice = set(mouse_df[(mouse_df["genotype"] == "WT") & (mouse_df["kernel_xcorr_lag_ms"] <= -20.0)]["subject"])
    wt_zero_mice = set(mouse_df[(mouse_df["genotype"] == "WT") & (mouse_df["kernel_xcorr_lag_ms"] > -20.0)]["subject"])
    asd_mice = set(mouse_df[mouse_df["genotype"] != "WT"]["subject"])

    def _norm_trace(tr: np.ndarray) -> np.ndarray:
        b = float(np.mean(tr[:50]))
        d = tr - b
        mx = float(np.max(np.abs(d[50:])))
        return d / mx if mx > 1e-6 else d

    grp_specs = [
        ("WT Neg-Lag Mice (lag <= -20 ms, 5m)", sub30[sub30["subject"].isin(wt_neg_mice)], "#1f78b4", 0.0),
        ("WT Near-Zero Mice (lag > -20 ms, 6m)", sub30[sub30["subject"].isin(wt_zero_mice)], "#555555", 1.15),
        ("Pooled ASD Mice (Fmr1/Cntnap2/Shank3B, 14m)", sub30[sub30["subject"].isin(asd_mice)], "#e41a1c", 2.30),
    ]
    for glabel, gdf, gcol, y_off in grp_specs:
        e_ms, p_ms, rts = [], [], []
        for subj, sgrp in gdf.groupby("subject"):
            es = np.mean([_norm_trace(traces["exc_fine_hz"][puid_to_idx[str(p)]]) for p in sgrp["probe_uid"]], axis=0)
            ps = np.mean([_norm_trace(traces["pv_fine_hz"][puid_to_idx[str(p)]]) for p in sgrp["probe_uid"]], axis=0)
            e_ms.append(es)
            p_ms.append(ps)
            rts.append(float(sgrp["rt_hc_ms"].mean()))
        e_arr = np.stack(e_ms, axis=0)
        p_arr = np.stack(p_ms, axis=0)
        e_mu, p_mu = np.mean(e_arr, axis=0), np.mean(p_arr, axis=0)
        e_se = np.std(e_arr, axis=0, ddof=1) / np.sqrt(len(e_arr))
        p_se = np.std(p_arr, axis=0, ddof=1) / np.sqrt(len(p_arr))
        ax_b.plot(t_ax, e_mu + y_off, color="#2166ac", lw=2.0, label="EXC (solid)" if y_off == 0 else None)
        ax_b.fill_between(t_ax, e_mu - e_se + y_off, e_mu + e_se + y_off, color="#2166ac", alpha=0.16)
        ax_b.plot(t_ax, p_mu + y_off, color="#b2182b", lw=2.0, ls="--", label="PV (dashed)" if y_off == 0 else None)
        ax_b.fill_between(t_ax, p_mu - p_se + y_off, p_mu + p_se + y_off, color="#b2182b", alpha=0.16)
        med_rt = float(np.nanmedian(rts))
        e_c = float(gdf["e_com_ms"].mean())
        p_c = float(gdf["p_com_ms"].mean())
        ax_b.plot([med_rt, med_rt], [y_off - 0.1, y_off + 0.85], color="#2ca02c", ls="-.", lw=1.2)
        ax_b.scatter([e_c], [y_off + 0.92], color="#2166ac", marker="v", s=38, zorder=5)
        ax_b.scatter([p_c], [y_off + 0.92], color="#b2182b", marker="v", s=38, zorder=5)
        ax_b.text(
            -96.0,
            y_off + 0.72,
            f"{glabel} | COM_PV={p_c:.0f}ms, COM_EXC={e_c:.0f}ms (diff={p_c-e_c:+.0f}ms) | med RT={med_rt:.0f}ms",
            fontsize=7.8,
            fontweight="bold",
            color=gcol,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72),
            zorder=6,
        )
    ax_b.axvline(0.0, color="black", ls="--", lw=1.0)
    ax_b.text(4.0, 3.60, "stimOn + goCue", fontsize=7.6, va="top")
    ax_b.text(342.0, 3.60, "green dot-dash = med RT | triangles = COM", fontsize=7.6, ha="right", va="top", color="#225522")
    ax_b.set_xlim(-100.0, 350.0)
    ax_b.set_ylim(-0.25, 3.70)
    ax_b.set_yticks([0.0, 1.15, 2.30])
    ax_b.set_yticklabels(["WT\nLag<=-20", "WT\nNear 0", "All\nASD"], fontsize=8.5)
    ax_b.set_xlabel("Time from stimOn (ms)", fontsize=9.5)
    ax_b.set_title("B. Why WT Negative Lag Happens: Sustained/Ramping EXC After Transient/Earlier PV", fontsize=10.5, fontweight="bold")
    ax_b.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel C (bottom spanning 2 cols): Individual probe EXC vs PV trace strips (5 Neg-Lag WT vs 5 ASD)
    gs_c = gs[1, :].subgridspec(2, 5, wspace=0.22, hspace=0.45)
    wt_probes_neg = sub30[sub30["genotype"] == "WT"].sort_values("kernel_xcorr_lag_ms").head(5)
    asd_rep_subjs = ["FMR012", "FMR020", "CSP029", "CSP028", "SH008"]
    asd_picks = []
    for s in asd_rep_subjs:
        cand = sub30[sub30["subject"] == s].sort_values("kernel_xcorr_peak", ascending=False)
        if not cand.empty:
            asd_picks.append(cand.iloc[0])
    asd_probes_rep = pd.DataFrame(asd_picks)

    for row_i, (grp_tag, p_table) in enumerate([("WT Neg-Lag", wt_probes_neg), ("ASD Rep", asd_probes_rep)]):
        for col_i in range(5):
            ax_s = fig.add_subplot(gs_c[row_i, col_i])
            if col_i >= len(p_table):
                ax_s.axis("off")
                continue
            pr = p_table.iloc[col_i]
            idx = puid_to_idx[str(pr["probe_uid"])]
            et = _norm_trace(traces["exc_fine_hz"][idx])
            pt = _norm_trace(traces["pv_fine_hz"][idx])
            ax_s.plot(t_ax, et, color="#2166ac", lw=1.4, label="EXC")
            ax_s.plot(t_ax, pt, color="#b2182b", lw=1.4, ls="--", label="PV")
            ax_s.axvline(0.0, color="black", ls=":", lw=0.8)
            if np.isfinite(pr["rt_hc_ms"]) and pr["rt_hc_ms"] <= 345.0:
                ax_s.axvline(float(pr["rt_hc_ms"]), color="#2ca02c", ls="-.", lw=0.9)
            ax_s.axhline(0.0, color="gray", ls=":", lw=0.6)
            ax_s.set_xlim(-100.0, 350.0)
            ax_s.set_ylim(-0.45, 1.15)
            area_lbl = str(pr["pv_areas"]).split(",")[0]
            ax_s.set_title(
                f"{pr['subject']} ({area_lbl}) | lag={pr['kernel_xcorr_lag_ms']:+.0f}ms\n"
                f"R={pr['kernel_xcorr_peak']:.2f}, acc={pr['acc_hc']:.0%}, RT={pr['rt_hc_ms']:.0f}ms",
                fontsize=7.6,
            )
            if row_i == 1:
                ax_s.set_xlabel("Time (ms)", fontsize=7.5)
            if col_i == 0:
                ax_s.set_ylabel(f"{grp_tag}\nNorm ΔFR", fontsize=8.0)
            else:
                ax_s.set_yticklabels([])
            if row_i == 0 and col_i == 0:
                ax_s.legend(fontsize=7.0, loc="upper left", frameon=False)

    fig.suptitle(
        "Stage 2.8b: Unclipped Visual PV Lag Shift & Underlying Cell-Type Response Profiles During IBL ephysChoiceWorld",
        fontsize=12.5,
        fontweight="bold",
        y=0.975,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    _flatten_figure_rgb(out_path)


def _plot_fig2_by_trial_behavior(
    probes_df: pd.DataFrame,
    mouse_df: pd.DataFrame,
    audit: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 2: 2x3 trial-parameter groupings of Visual PV lag (stimulus, choice, performance, prior, RT, windows)."""
    fig, axes = plt.subplots(2, 3, figsize=(19.2, 10.6), dpi=300, facecolor="white")
    axes = axes.ravel()
    cond_lookup = {r["metric"]: r for r in audit["condition_contrasts_all_asd_vs_wt"]}
    paired_lookup = {(r["group"], r["comparison"]): r for r in audit["paired_condition_tests"]}
    rng = np.random.default_rng(7)

    panel_specs = [
        (
            "A. Visual Stimulus Contrast",
            [("kernel_xcorr_lag_ms", "HC (>=25%)"), ("lag_lc", "LC (6.25-12.5%)"), ("lag_zc", "0% + GoCue")],
            None,
        ),
        (
            "B. Stimulus Hemifield (Odd-Trial Aligned)",
            [("lag_contra", "Contra/Pref HC"), ("lag_ipsi", "Ipsi/Non-Pref HC")],
            "contra_vs_ipsi_hc",
        ),
        (
            "C. Trial Performance (Rewarded vs Error HC)",
            [("lag_corr", "Correct (+Reward)"), ("lag_err", "Error (Timeout)")],
            "correct_vs_error_hc",
        ),
        (
            "D. Block Prior Expectation (80/20 Blocks)",
            [("lag_cong", "Prior Congruent"), ("lag_incong", "Prior Incongruent")],
            "congruent_vs_incong_hc",
        ),
        (
            "E. Within-Session Reaction Time Split",
            [("lag_fast", "Fast-RT Half"), ("lag_slow", "Slow-RT Half")],
            "fast_vs_slow_rt_hc",
        ),
        (
            "F. Time Window & Movement Alignment",
            [
                ("kernel_xcorr_lag_ms", "Full\n[-100,350]"),
                ("early_xcorr_lag_ms", "Early\n[-50,150]"),
                ("lag_late", "Late\n[100,350]"),
                ("lag_move", "Move-\nAligned"),
                ("com_diff_ms", "COM\nPV-EXC"),
            ],
            None,
        ),
    ]

    for pi, (title, cols_spec, paired_key) in enumerate(panel_specs):
        ax = axes[pi]
        n_c = len(cols_spec)
        x = np.arange(n_c)
        w = 0.19
        wt_m = mouse_df[mouse_df["genotype"] == "WT"]

        for gi, g in enumerate(GENOTYPES):
            gm = mouse_df[mouse_df["genotype"] == g]
            means, sems = [], []
            for ck, _ in cols_spec:
                mv = gm[ck].dropna().to_numpy(dtype=np.float64)
                means.append(float(np.mean(mv)) if mv.size else np.nan)
                sems.append(float(np.std(mv, ddof=1) / np.sqrt(mv.size)) if mv.size > 1 else 0.0)
            bar_x = x + (gi - 1.5) * w
            ax.bar(bar_x, means, yerr=sems, width=w, color=GEN_COLORS[g], alpha=0.72, capsize=2.5, label=g if pi == 0 else None)
            for ci_k, (ck, _) in enumerate(cols_spec):
                mv = gm[ck].dropna().to_numpy(dtype=np.float64)
                if mv.size:
                    ax.scatter(
                        np.full(mv.size, bar_x[ci_k]) + rng.uniform(-0.03, 0.03, size=mv.size),
                        mv,
                        color="black",
                        s=14,
                        alpha=0.65,
                        zorder=4,
                    )

        # Connect paired WT mice across 2-condition comparisons
        if paired_key and n_c == 2:
            c0, c1 = cols_spec[0][0], cols_spec[1][0]
            sub_wt = wt_m[[c0, c1]].dropna()
            x0, x1 = x[0] - 1.5 * w, x[1] - 1.5 * w
            for _, wr in sub_wt.iterrows():
                ax.plot([x0, x1], [wr[c0], wr[c1]], color="#4d4d4d", alpha=0.35, lw=0.9, zorder=2)

        # Annotate All_ASD vs WT perm_p above each condition
        for ci_k, (ck, _) in enumerate(cols_spec):
            rc = cond_lookup.get(ck)
            if rc:
                p_str = f"{rc['perm_p']:.4f}" if (n_c <= 3 or rc["perm_p"] < 0.001) else f"{rc['perm_p']:.3f}"
                p_txt = f"ASD vs WT\np={p_str}" if n_c <= 3 else f"p={p_str}"
                if rc.get("dir_match_wf_raw") is False:
                    p_txt += "\n(wf flip)"
                ax.text(
                    x[ci_k],
                    116.0 if n_c <= 3 else 106.0,
                    p_txt,
                    ha="center",
                    va="top",
                    fontsize=7.2 if n_c <= 3 else 6.8,
                    fontweight="bold" if rc["perm_p"] < 0.01 else "normal",
                    color="#990000" if rc["perm_p"] < 0.01 else "#333333",
                    bbox=dict(boxstyle="round,pad=0.18", fc="#f8f8f8", ec="#dddddd", alpha=0.90),
                    zorder=6,
                )

        if paired_key:
            pr_wt = paired_lookup.get(("WT", paired_key))
            if pr_wt:
                note_txt = f"WT paired Δ = {pr_wt['mean_diff']:+.1f} ms (signflip p={pr_wt['signflip_p']:.3f}, n={pr_wt['n_mice']})"
                if paired_key == "correct_vs_error_hc":
                    m_res = audit["trial_matched_correct_vs_error"]["all_asd_vs_wt_matched_corr_mm"]
                    m_pair = next(
                        (
                            r
                            for r in audit["trial_matched_correct_vs_error"]["paired_tests"]
                            if r["group"] == "WT" and r["comparison"] == "matched_corr_vs_err_hc"
                        ),
                        None,
                    )
                    if m_res and m_pair:
                        note_txt += f"\nMatched-N Corr ASD vs WT: {m_res['beta']:+.1f} ms (p={m_res['perm_p']:.4f}); WT M-Err p={m_pair['signflip_p']:.3f}"
                ax.text(
                    0.5,
                    -121.0,
                    note_txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.0 if paired_key == "correct_vs_error_hc" else 7.6,
                    color="#222222",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.94),
                    zorder=6,
                )

        ax.axhline(0.0, color="black", ls=":", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in cols_spec], fontsize=8.3)
        ax.set_ylim(-126.0, 122.0 if n_c <= 3 else 112.0)
        ax.set_ylabel("Mouse Mean Lag t_PV - t_EXC (ms)", fontsize=8.8)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        if pi == 0:
            ax.legend(loc="lower right", fontsize=8.0, ncol=2, frameon=True)

    fig.suptitle(
        "Stage 2.8b: Grouping the 25 Visual PV Mice by IBL Trial Stimulus, Choice, Reward Performance, Prior, RT & Epoch",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    _flatten_figure_rgb(out_path)


def _plot_fig3_mouse_performance_and_subgroups(
    mouse_df: pd.DataFrame,
    audit: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 3: Mouse-level task performance & subjective-prior covariates vs lag + subgroup robustness."""
    fig, axes = plt.subplots(2, 3, figsize=(19.2, 10.6), dpi=300, facecolor="white")
    axes = axes.ravel()
    corr_lookup = {(r["scope"], r["covariate"]): r for r in audit["covariate_correlations"]}

    scatter_specs = [
        ("acc_hc", "High-Contrast Accuracy (|c| >= 25%)", "A. Task Accuracy vs Visual PV Lag", (0.45, 1.03), "left"),
        ("rt_hc_ms", "Median HC Reaction Time (ms)", "B. Reaction Time vs Visual PV Lag", (85.0, 405.0), "right"),
        ("session_median_move_dur_ms", "Median Movement Duration (ms)", "C. Wheel Movement Duration vs Visual PV Lag", (165.0, 600.0), "right"),
        ("act_alpha", "Subjective Prior Learning Rate (alpha)", "D. Prior Learning Rate (Depth-Confounded)", (-0.04, 0.98), "right"),
        ("pv_mean_depth", "PV Mean Normalized Cortical Depth (0=pia, 1=WM)", "E. PV Cortical Depth × Genotype Interaction", (0.33, 1.02), "left"),
    ]

    for pi, (xcol, xlabel, title, xlim, box_side) in enumerate(scatter_specs):
        ax = axes[pi]
        for g in GENOTYPES:
            gm = mouse_df[mouse_df["genotype"] == g].dropna(subset=[xcol, "kernel_xcorr_lag_ms"])
            ax.scatter(
                gm[xcol],
                gm["kernel_xcorr_lag_ms"],
                color=GEN_COLORS[g],
                s=52,
                edgecolors="black",
                linewidths=0.8,
                label=g if pi == 0 else None,
                zorder=4,
            )
            # Label WT extreme lag & notable behavioral/laminar points without collisions
            for _, r in gm.iterrows():
                subj = str(r["subject"])
                is_wt_lbl = g == "WT" and (
                    r["kernel_xcorr_lag_ms"] <= -30
                    or subj in ("NYU-42", "NYU-32")
                    or (xcol == "pv_mean_depth" and subj == "NYU-58")
                )
                is_asd_lbl = subj in ("SH014", "SH013", "FMR012", "CSP028") or (
                    xcol == "pv_mean_depth" and subj == "SH023"
                )
                if not (is_wt_lbl or is_asd_lbl):
                    continue
                xy_off = (4, 3)
                ha_lbl = "left"
                if xcol == "pv_mean_depth":
                    if subj in ("CSP028", "FMR012"):
                        xy_off, ha_lbl = (-5, 3), "right"
                    elif subj == "NYU-32":
                        xy_off, ha_lbl = (-2, 6), "center"
                    elif subj == "SH014":
                        xy_off, ha_lbl = (-4, 4), "right"
                ax.annotate(
                    subj,
                    xy=(r[xcol], r["kernel_xcorr_lag_ms"]),
                    xytext=xy_off,
                    textcoords="offset points",
                    fontsize=7.0,
                    ha=ha_lbl,
                    color="#222222",
                )

        # Trendlines
        wt_s = mouse_df[mouse_df["genotype"] == "WT"][[xcol, "kernel_xcorr_lag_ms"]].dropna()
        if len(wt_s) >= 5:
            slope, intercept = np.polyfit(wt_s[xcol], wt_s["kernel_xcorr_lag_ms"], 1)
            xs_line = np.linspace(float(wt_s[xcol].min()), float(wt_s[xcol].max()), 50)
            if xcol == "act_alpha":
                ax.plot(xs_line, slope * xs_line + intercept, color="#666666", ls=":", lw=1.2, alpha=0.60)
            elif xcol == "pv_mean_depth":
                ax.plot(xs_line, slope * xs_line + intercept, color="#4d4d4d", ls="--", lw=1.8, alpha=0.88, label="WT fit")
            else:
                ax.plot(xs_line, slope * xs_line + intercept, color="#4d4d4d", ls="--", lw=1.3, alpha=0.75)
        if xcol == "pv_mean_depth":
            asd_s = mouse_df[mouse_df["genotype"] != "WT"][[xcol, "kernel_xcorr_lag_ms"]].dropna()
            if len(asd_s) >= 5:
                s_a, i_a = np.polyfit(asd_s[xcol], asd_s["kernel_xcorr_lag_ms"], 1)
                xs_a = np.linspace(float(asd_s[xcol].min()), float(asd_s[xcol].max()), 50)
                ax.plot(xs_a, s_a * xs_a + i_a, color="#d95f02", ls="-.", lw=1.8, alpha=0.88, label="All_ASD fit")
            ax.legend(loc="upper left", fontsize=7.6, frameon=True)

        c_wt = corr_lookup.get(("WT", xcol))
        c_asd = corr_lookup.get(("All_ASD", xcol))
        c_all = corr_lookup.get(("All_25", xcol))
        if xcol == "act_alpha":
            p_all = next(
                r
                for r in audit["wt_depth_partial_corr_and_nonparam"]["partial_spearman_rows"]
                if r["scope"] == "WT_all_11m" and r["covariate"] == "act_alpha"
            )
            p_no41 = next(
                r
                for r in audit["wt_depth_partial_corr_and_nonparam"]["partial_spearman_rows"]
                if r["scope"] == "WT_excl_NYU41_10m" and r["covariate"] == "act_alpha"
            )
            lines = [
                f"WT raw (n={c_wt['n_mice']}): rho={c_wt['spearman_rho']:+.2f}, p={c_wt['spearman_p']:.3f}",
                f"WT partial | depth: rho={p_all['partial_spearman_rho']:+.2f}, perm p={p_all['partial_perm_p']:.3f}",
                f"WT excl NYU-41 | depth: rho={p_no41['partial_spearman_rho']:+.2f}, p={p_no41['partial_perm_p']:.3f}",
                f"ASD (n={c_asd['n_mice']}): rho={c_asd['spearman_rho']:+.2f}, p={c_asd['spearman_p']:.3f}",
            ]
        elif xcol == "pv_mean_depth":
            inter = audit["wt_depth_partial_corr_and_nonparam"]["depth_x_genotype_interaction"]
            adj_d = next(
                r
                for r in audit["cohort_metadata_balance"]["restricted_and_adjusted_models"]
                if r["model_key"] == "adj_pv_mean_depth"
            )
            lines = [
                f"WT (n={c_wt['n_mice']}): rho={c_wt['spearman_rho']:+.2f}, p={c_wt['spearman_p']:.3f}",
                f"ASD (n={c_asd['n_mice']}): rho={c_asd['spearman_rho']:+.2f}, p={c_asd['spearman_p']:.3f}",
                f"Depth x ASD Δslope: {inter['slope_diff_asd_minus_wt']:+.0f} ms (perm p={inter['perm_p']:.4f})",
                f"Depth-adj ASD vs WT: {adj_d['beta']:+.1f} ms (p={adj_d['perm_p']:.4f})",
            ]
        else:
            lines = []
            if c_wt:
                lines.append(f"WT (n={c_wt['n_mice']}): rho={c_wt['spearman_rho']:+.2f}, p={c_wt['spearman_p']:.3f}")
            if c_asd:
                lines.append(f"ASD (n={c_asd['n_mice']}): rho={c_asd['spearman_rho']:+.2f}, p={c_asd['spearman_p']:.3f}")
            if c_all:
                lines.append(f"All (n={c_all['n_mice']}): rho={c_all['spearman_rho']:+.2f}, p={c_all['spearman_p']:.3f}")

        box_x = 0.03 if box_side == "left" else 0.97
        ax.text(
            box_x,
            0.04,
            "\n".join(lines),
            transform=ax.transAxes,
            fontsize=7.3 if xcol in ("act_alpha", "pv_mean_depth") else 7.5,
            va="bottom",
            ha=box_side,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92),
        )
        ax.axhline(0.0, color="black", ls=":", lw=0.9)
        ax.set_xlim(*xlim)
        ax.set_ylim(-112.0, 40.0)
        ax.set_xlabel(xlabel, fontsize=9.0)
        ax.set_ylabel("Mouse Mean Peak Lag (ms)", fontsize=8.8)
        ax.set_title(title, fontsize=10.2, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.953), ncol=4, fontsize=9.0, frameon=True)

    # Panel F: Behavioral, Anatomical & Metadata Subgroup Robustness Bars (WT vs All_ASD)
    ax_f = axes[5]
    sub_map = {r["subset_key"]: r for r in audit["subgroup_audits_all_asd_vs_wt"]}
    meta_map = {r["model_key"]: r for r in audit["cohort_metadata_balance"]["restricted_and_adjusted_models"]}
    panel_f_specs = [
        ("subgroup", "all_25m_peak30", "All Mice"),
        ("subgroup", "high_acc_matched", "High-Acc (acc>=80%, n>=400)"),
        ("subgroup", "visp_only", "Primary Visual (VISp)"),
        ("subgroup", "slow_rt_mice", "Slow-RT (> 151 ms)"),
        ("subgroup", "no_single_pv_gt1", "Multi-PV (>= 2 PV units)"),
        ("subgroup", "layer_5_6_only", "Deep L5/L6 Only"),
        ("meta", "protocol_6_4_2_only", "Protocol 6.4.2 Only"),
        ("meta", "year_ge_2021_only", "Recorded Year >= 2021"),
        ("meta", "adj_depth_date_visp", "Adj: Depth + Date + VISp"),
    ]
    sub_rows = []
    y_labels = []
    for kind, key, ylbl in panel_f_specs:
        rec = sub_map.get(key) if kind == "subgroup" else meta_map.get(key)
        if rec is not None:
            sub_rows.append(rec)
            y_labels.append(ylbl)

    yf = np.arange(len(sub_rows))
    h = 0.35
    wt_means = [r["mouse_mean_wt"] for r in sub_rows]
    asd_means = [r["mouse_mean_mut"] for r in sub_rows]
    ax_f.barh(yf - h / 2, wt_means, height=h, color="#4d4d4d", alpha=0.82, label="WT Mean")
    ax_f.barh(yf + h / 2, asd_means, height=h, color="#d95f02", alpha=0.82, label="All_ASD Mean")
    for idx_f, r in enumerate(sub_rows):
        x_pos = max(float(r["mouse_mean_mut"]), 0.0) + 2.5
        ax_f.text(
            x_pos,
            yf[idx_f],
            f"Δ={r['beta']:+.1f}ms, p={r['perm_p']:.4f} ({r['n_mice_wt']}w/{r['n_mice_mut']}a)",
            va="center",
            ha="left",
            fontsize=7.1,
            fontweight="bold" if r["perm_p"] < 0.01 else "normal",
        )
    ax_f.axvline(0.0, color="black", ls=":", lw=1.0)
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels(y_labels, fontsize=7.6)
    ax_f.set_xlim(-62.0, 58.0)
    ax_f.set_ylim(len(sub_rows) + 0.95, -0.65)
    ax_f.set_xlabel("Mouse Mean Visual PV Lag (ms)", fontsize=9.0)
    ax_f.set_title("F. Robustness Across Task, Anatomical, & Metadata Controls", fontsize=10.2, fontweight="bold")
    ax_f.legend(loc="lower left", ncol=2, fontsize=7.8, frameon=True)

    fig.suptitle(
        "Stage 2.8b: Relating Visual PV-EXC Decoupling to Task Performance, Prior Strategy, Laminar Depth, & Matched Controls",
        fontsize=12.5,
        fontweight="bold",
        y=0.988,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.922])
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    _flatten_figure_rgb(out_path)


def _format_summary_md(
    probes_df: pd.DataFrame,
    mouse_df: pd.DataFrame,
    audit: dict[str, Any],
) -> str:
    lines = ["# Stage 2.8b: Visual PV Lag Shift — Behavioral Task, Stimulus, Response & Performance Audit\n"]
    lines.append("## 1. Behavioral Task Recorded Across All 35 Visual PV Probes\n")
    lines.append(
        "- **Task:** 100% (35/35 probes across 25 `peak >= 0.30` mice) are active **IBL `ephysChoiceWorld`** (`v6.1.3`–`v6.4.2`), with **zero passive replay sessions**.\n"
        "- **Stimuli:** Vertical Gabor patches flashed at `stimOn_times` on the left (`contrastLeft`) or right (`contrastRight`) at contrasts `{0, 6.25, 12.5, 25, 100}%`, paired synchronously with a `~+0.97 ms` auditory go-cue.\n"
        "- **Prior & Response:** After ~90 unbiased (`probabilityLeft = 0.5`) trials, `80/20` block priors alternate across `[20, 100]` trial lengths. Mice turn a steering wheel (`firstMovement_times` -> `response_times`, `choice` in `{-1, +1, 0}`) within 60 s for water reward (`feedbackType = +1`) or timeout (`-1`).\n"
        "- **Panel 2 Clipping Catch:** Original Panel 2 (`stage2_8_runner.py` `ylim(-60, 42)`) clipped two WT mice off the bottom: **`NYU-41` (`-100.0 ms`, `acc_hc = 87.9%`)** and **`NYU-38` (`-70.0 ms`, `acc_hc = 94.5%`)**.\n"
    )

    lines.append("## 2. Trial-Condition Groupings (`All_ASD` vs `WT`, `peak >= 0.30`)\n")
    lines.append("| Condition / Metric | WT Mean | ASD Mean | Beta (ASD - WT) | perm_p | perm_q | wf_raw dir_match (perm_p) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for r in audit["condition_contrasts_all_asd_vs_wt"]:
        wf_s = f"{r['dir_match_wf_raw']} ({r['wf_raw_perm_p']:.3e})" if r.get("wf_raw_perm_p") is not None else "n/a"
        lines.append(
            f"| {r['label']} | {r['mouse_mean_wt']:+.2f} | {r['mouse_mean_mut']:+.2f} | "
            f"{r['beta']:+.2f} | {r['perm_p']:.3e} | {r['perm_q_value']:.3e} | {wf_s} |"
        )

    lines.append("\n## 3. Within-Group Paired Trial Condition Comparisons (Mouse Level)\n")
    lines.append("| Group | Comparison | n_mice | Mean A | Mean B | Mean Diff (A-B) | signflip_p | wilcoxon_p |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in audit["paired_condition_tests"]:
        lines.append(
            f"| {r['group']} | {r['label']} | {r['n_mice']} | {r['mean_a']:+.2f} | {r['mean_b']:+.2f} | "
            f"{r['mean_diff']:+.2f} | {r['signflip_p']:.3e} | {r['wilcoxon_p']:.3e} |"
        )

    lines.append("\n## 4. Behavioral & Anatomical Subgroup Robustness (`kernel_xcorr_lag_ms`)\n")
    lines.append("| Subgroup | WT Mean (n) | ASD Mean (n) | Beta | perm_p | perm_q |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for r in audit["subgroup_audits_all_asd_vs_wt"]:
        lines.append(
            f"| {r['label']} | {r['mouse_mean_wt']:+.2f} ({r['n_mice_wt']}m) | "
            f"{r['mouse_mean_mut']:+.2f} ({r['n_mice_mut']}m) | {r['beta']:+.2f} | "
            f"{r['perm_p']:.3e} | {r['perm_q_value']:.3e} |"
        )

    lines.append("\n## 5. Behavioral Covariate Correlations with Mouse Mean Lag\n")
    lines.append("| Scope | Covariate | n_mice | Spearman rho | Spearman p |")
    lines.append("| --- | --- | --- | --- | --- |")
    for r in audit["covariate_correlations"]:
        if abs(r["spearman_rho"]) >= 0.30 or r["spearman_p"] < 0.15:
            lines.append(
                f"| {r['scope']} | {r['covariate']} | {r['n_mice']} | {r['spearman_rho']:+.3f} | {r['spearman_p']:.4f} |"
            )

    lines.append("\n## 6. Per-Mouse Summary Table (Exact 25 Points in Panel 2)\n")
    lines.append("| Genotype | Subject | Probes | n_PV | Lag_HC | Lag_Corr | Lag_Err | Acc_HC | RT_HC (ms) | MoveDur (ms) | act_alpha | beta_prior | PV Areas |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for _, r in mouse_df.iterrows():
        le = f"{r['lag_err']:+.1f}" if np.isfinite(r["lag_err"]) else "nan"
        lc = f"{r['lag_corr']:+.1f}" if np.isfinite(r["lag_corr"]) else "nan"
        lines.append(
            f"| {r['genotype']} | {r['subject']} | {int(r['n_probes'])} | {int(r['n_pv_tot'])} | "
            f"{r['kernel_xcorr_lag_ms']:+.1f} | {lc} | {le} | {r['acc_hc']:.3f} | "
            f"{r['rt_hc_ms']:.1f} | {r['session_median_move_dur_ms']:.1f} | "
            f"{r['act_alpha']:.3f} | {r['act_beta_prior']:.2f} | {r['pv_areas']} |"
        )

    # --- Section 7: WT depth-controlled partial Spearman & nonparametric checks ---
    wt_p = audit["wt_depth_partial_corr_and_nonparam"]
    lines.append("\n## 7. Confounder Audit 1: WT Depth-Controlled Partial Spearman & Nonparametric Checks\n")
    ab = wt_p["wt_alpha_vs_beta_prior"]
    lines.append(f"- WT `act_alpha` vs `act_beta_prior` collinearity (`n={ab['n_mice']}`): `rho={ab['spearman_rho']:+.3f}`, `p={ab['spearman_p']:.3e}`")
    dxi = wt_p["depth_x_genotype_interaction"]
    lines.append(
        f"- PV Mean Depth × Genotype interaction (`n={dxi['n_mice']}` mice): "
        f"WT slope `{dxi['wt_slope_ms_per_unit']:+.1f}` ms/unit (`rho={dxi['wt_depth_spearman_rho']:+.3f}`, `p={dxi['wt_depth_spearman_p']:.4f}`), "
        f"ASD slope `{dxi['asd_slope_ms_per_unit']:+.1f}` ms/unit (`rho={dxi['asd_depth_spearman_rho']:+.3f}`, `p={dxi['asd_depth_spearman_p']:.4f}`), "
        f"Δslope `{dxi['slope_diff_asd_minus_wt']:+.1f}` ms/unit (`t_p={dxi['t_p']:.4f}`, `perm_p={dxi['perm_p']:.4f}`)"
    )
    dn = wt_p["drop_nyu41_nyu38"]
    lines.append(
        f"- Drop `NYU-41` & `NYU-38`: WT (`n={dn['n_wt']}`, mean `{dn['wt_mean']:+.1f}` / med `{dn['wt_median']:+.1f}` ms) vs ASD (`n={dn['n_asd']}`, mean `{dn['asd_mean']:+.1f}` / med `{dn['asd_median']:+.1f}` ms) | MW `p={dn['mw_p']:.4f}` | cluster `beta={dn['cluster_beta']:+.2f}` ms, `perm_p={dn['cluster_perm_p']:.4f}`"
    )
    for fk, ft in wt_p["fisher_negative_lag"].items():
        lines.append(
            f"- Fisher exact `{fk} (< 0 ms)`: WT `{ft['wt_neg']}/{ft['wt_neg']+ft['wt_nonneg']}` vs ASD `{ft['asd_neg']}/{ft['asd_neg']+ft['asd_nonneg']}` | `OR={ft['odds_ratio']:.2f}`, `p={ft['fisher_p']:.4f}`"
        )
    lines.append("\n| Scope | Covariate | Control | n_mice | Raw rho (p) | Partial rho | Param p | Perm p |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in wt_p["partial_spearman_rows"]:
        lines.append(
            f"| {r['scope']} | {r['covariate']} | {r['control']} | {r['n_mice']} | "
            f"{r['raw_spearman_rho']:+.3f} ({r['raw_spearman_p']:.4f}) | {r['partial_spearman_rho']:+.3f} | "
            f"{r['partial_param_p']:.4f} | {r['partial_perm_p']:.4f} |"
        )

    # --- Section 8: Trial-count-matched Correct HC vs Error HC ---
    tm = audit["trial_matched_correct_vs_error"]
    lines.append("\n## 8. Confounder Audit 2: Trial-Count-Matched Correct HC vs. Error HC (200 Boots/Probe)\n")
    m_mm = tm["all_asd_vs_wt_matched_corr_mm"]
    m_wf = tm["all_asd_vs_wt_matched_corr_wf"]
    if m_mm:
        wf_txt = f", `wf_raw beta={m_wf['beta']:+.2f}, perm_p={m_wf['perm_p']:.4f}`" if m_wf else ""
        lines.append(
            f"- Matched-N Correct HC (`All_ASD vs WT`): WT `{m_mm['mouse_mean_wt']:+.2f}` vs ASD `{m_mm['mouse_mean_mut']:+.2f}` ms | "
            f"`beta={m_mm['beta']:+.2f}`, `perm_p={m_mm['perm_p']:.4f}`{wf_txt} | boot SD WT `{tm['boot_sd_wt_mean']:.1f}` ms vs ASD `{tm['boot_sd_asd_mean']:.1f}` ms"
        )
    lines.append("\n| Group | Comparison | n_mice | Mean A | Mean B | Mean Diff | signflip_p | wilcoxon_p |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in tm["paired_tests"]:
        lines.append(
            f"| {r['group']} | {r['label']} | {r['n_mice']} | {r['mean_a']:+.2f} | {r['mean_b']:+.2f} | "
            f"{r['mean_diff']:+.2f} | {r['signflip_p']:.3e} | {r['wilcoxon_p']:.3e} |"
        )

    # --- Section 9: Cohort metadata balance & covariate adjustment ---
    cm = audit["cohort_metadata_balance"]
    lines.append("\n## 9. Confounder Audit 3: Cohort Recording Metadata Balance & Covariate-Adjusted Models\n")
    lines.append(f"- Probe counts by lab (`peak>=0.30`): WT `{cm['probe_counts_by_lab'].get('WT')}`, ASD `{cm['probe_counts_by_lab'].get('All_ASD')}`")
    lines.append(f"- Probe counts by protocol (`peak>=0.30`): WT `{cm['probe_counts_by_protocol'].get('WT')}`, ASD `{cm['probe_counts_by_protocol'].get('All_ASD')}`")
    lines.append(f"- Probe counts by year (`peak>=0.30`): WT `{cm['probe_counts_by_year'].get('WT')}`, ASD `{cm['probe_counts_by_year'].get('All_ASD')}`")
    lines.append(f"- Probe counts by VISp vs Higher-Order (`peak>=0.30`): WT `{cm['probe_counts_by_visp'].get('WT')}`, ASD `{cm['probe_counts_by_visp'].get('All_ASD')}`")
    lines.append("\n| Level | Metric | WT Mean +/- SD | ASD Mean +/- SD | MW p |")
    lines.append("| --- | --- | --- | --- | --- |")
    for r in cm["balance_tests"]:
        lines.append(
            f"| {r['level']} | {r['metric']} | {r['wt_mean']:.3f} +/- {r['wt_sd']:.3f} | "
            f"{r['asd_mean']:.3f} +/- {r['asd_sd']:.3f} | {r['mw_p']:.4f} |"
        )
    lines.append("\n| Model / Restriction | WT Mean (n) | ASD Mean (n) | Beta | perm_p | wf_raw Beta (perm_p) |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for r in cm["restricted_and_adjusted_models"]:
        wf_s = f"{r['wf_raw_beta']:+.2f} ({r['wf_raw_perm_p']:.4f})" if r["wf_raw_beta"] is not None else "n/a"
        lines.append(
            f"| {r['label']} | {r['mouse_mean_wt']:+.2f} ({r['n_mice_wt']}m) | "
            f"{r['mouse_mean_mut']:+.2f} ({r['n_mice_mut']}m) | {r['beta']:+.2f} | "
            f"{r['perm_p']:.4f} | {wf_s} |"
        )
    return "\n".join(lines) + "\n"


def run_stage2_8_visual_pv_behavior(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run full behavioral task, stimulus, response, and performance dissection of Visual PV lag."""
    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    n_perm = int(cfg["stats"].get("n_permutations", 5000))

    probes_df, wf_df, traces = _extract_probe_behavior_and_lags(cfg)
    mouse_df = _aggregate_mouse_table(probes_df)
    audit = _run_behavioral_audit_stats(probes_df, wf_df, mouse_df, n_perm=n_perm)

    probes_df.to_csv(reports_dir / "visual_pv_probe_table.csv", index=False)
    mouse_df.to_csv(reports_dir / "visual_pv_mouse_table.csv", index=False)
    (reports_dir / "visual_pv_behavior_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (reports_dir / "visual_pv_behavior_summary.md").write_text(
        _format_summary_md(probes_df, mouse_df, audit), encoding="utf-8"
    )

    _plot_fig1_unclipped_and_waveforms(
        probes_df, mouse_df, traces, audit, reports_dir / "stage2_8b_visual_pv_lag_unclipped_and_waveforms.png"
    )
    _plot_fig2_by_trial_behavior(
        probes_df, mouse_df, audit, reports_dir / "stage2_8b_visual_pv_lag_by_trial_behavior.png"
    )
    _plot_fig3_mouse_performance_and_subgroups(
        mouse_df, audit, reports_dir / "stage2_8b_visual_pv_lag_vs_mouse_performance.png"
    )

    print(
        f"Saved Stage 2.8b Visual PV behavior audit -> {reports_dir} | "
        f"probes={len(probes_df)} | peak>=0.30 mice={len(mouse_df)}"
    )
    return audit
