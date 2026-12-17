"""Canonical cross-lab 2D waveform patch and 3D ACG tensor extraction for NEMO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from asd_celltype.data.allen_vb import _extract_active_passive_windows, load_vb_metadata_tables
from asd_celltype.data.allen_vc import load_metadata_tables
from asd_celltype.data.ibl_autism import (
    _get_probe_file,
    ensure_ibl_cache,
    identify_dropped_top_channels,
)
from asd_celltype.features.temporal import LOG_ACG_EDGES_S, _compute_3d_acg_numba
from asd_celltype.features.waveform import simulate_ibl_butterworth
from asd_celltype.models.baseline_lgbm import _curate_allen_labels

DOMAINS = {"allen_vc": 0, "allen_vb": 1, "ibl_wt": 2}
FORBIDDEN_ASD_PREFIXES = ("FMR", "CSP", "SH")


def assert_wt_only_dataframe(df: pd.DataFrame, context: str = "nemo") -> None:
    """Strictly guard against ASD genotype leakage into NEMO unlabeled pretraining."""
    if "genotype" in df.columns:
        non_wt = set(df["genotype"].dropna().astype(str)) - {"WT", "Allen_WT", "C57BL/6J"}
        if non_wt:
            raise ValueError(f"[{context}] Non-WT genotypes detected in pretraining pool: {sorted(non_wt)}")
    if "subject" in df.columns:
        bad = [
            s
            for s in df["subject"].dropna().astype(str).unique()
            if s.upper().startswith(FORBIDDEN_ASD_PREFIXES)
        ]
        if bad:
            raise ValueError(f"[{context}] ASD subjects detected in pretraining pool: {bad[:5]}")


def canonicalize_2d_waveform_patch(
    wf_2d: np.ndarray,
    ch_xy_um: np.ndarray,
    peak_local_idx: int,
    fs: float = 30000.0,
    apply_butterworth: bool = False,
    cutoff_hz: float = 300.0,
    butter_order: int = 1,
    n_vert_rows: int = 11,
    n_time_samples: int = 61,
    upsample: int = 4,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Map an arbitrary 2D probe neighborhood into a canonical (2, H, T) patch.

    Channel ordering differs across datasets (sequential in Allen vs distance-sorted
    in IBL), while all probes use Neuropixels 1.0 staggered 4-column geometry
    (x in {11, 27, 43, 59} um, vertical step 20 um). Placing channels by relative
    (dy, |dx|) guarantees (col=0, row=H//2) is always the peak channel and aligns
    spatial neighborhoods identically across labs.
    """
    arr = np.asarray(wf_2d, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    xy = np.asarray(ch_xy_um, dtype=np.float64)
    if xy.shape[0] != arr.shape[1]:
        raise ValueError(f"Channel count mismatch: wf has {arr.shape[1]}, xy has {xy.shape[0]}")

    if apply_butterworth:
        arr = simulate_ibl_butterworth(arr, fs=fs, cutoff_hz=cutoff_hz, order=butter_order)

    # Subtract per-channel initial baseline (first 5 samples)
    arr = arr - np.mean(arr[: min(5, arr.shape[0]), :], axis=0, keepdims=True)

    w_peak = arr[:, peak_local_idx]
    min_val = float(np.min(w_peak))
    max_val = float(np.max(w_peak))
    trough_raw = max(abs(min_val), 1e-12)
    is_positive_spike = float(max_val > trough_raw)

    # Sub-sample peak alignment via cubic spline
    n_orig = arr.shape[0]
    t_orig = np.arange(n_orig, dtype=np.float64) / fs * 1000.0
    dt_up_ms = 1000.0 / (fs * upsample)
    t_up = np.arange(0.0, t_orig[-1] + 1e-9, dt_up_ms)
    cs_peak = CubicSpline(t_orig, w_peak)
    w_peak_up = cs_peak(t_up)
    trough_idx = int(np.argmin(w_peak_up))
    t_trough = float(t_up[trough_idx])
    scale = max(abs(float(w_peak_up[trough_idx])), trough_raw, 1e-6)
    log10_trough_uv = float(np.log10(max(scale, 1e-6)))

    # Resample all channels onto fixed [-0.7, +1.3] ms trough-centered grid
    t_target = np.clip(t_trough + np.linspace(-0.7, 1.3, n_time_samples), t_orig[0], t_orig[-1])
    cs_all = CubicSpline(t_orig, arr, axis=0)
    arr_resamp = cs_all(t_target)  # (T, n_ch)

    x_peak = float(xy[peak_local_idx, 0])
    y_peak = float(xy[peak_local_idx, 1])
    half_rows = n_vert_rows // 2

    # Group channels by relative vertical row (20 um steps)
    row_buckets: dict[int, list[int]] = {}
    for c in range(arr.shape[1]):
        r = int(round((float(xy[c, 1]) - y_peak) / 20.0)) + half_rows
        if 0 <= r < n_vert_rows:
            row_buckets.setdefault(r, []).append(c)

    patch = np.zeros((2, n_vert_rows, n_time_samples), dtype=np.float32)
    mask = np.zeros((2, n_vert_rows), dtype=np.float32)

    for r, ch_indices in row_buckets.items():
        ch_sorted = sorted(
            ch_indices,
            key=lambda c: (
                round(abs(float(xy[c, 0]) - x_peak), 3),
                0 if c == peak_local_idx else 1,
                c,
            ),
        )
        for col_idx, c in enumerate(ch_sorted[:2]):
            norm_trace = np.clip(arr_resamp[:, c] / scale, -2.5, 2.5)
            patch[col_idx, r, :] = norm_trace.astype(np.float32)
            mask[col_idx, r] = 1.0

    return patch, mask, log10_trough_uv, is_positive_spike


def compute_full_3d_acg_tensor(
    spike_times: np.ndarray,
    n_rate_bins: int = 10,
) -> np.ndarray:
    """Compute high-resolution (n_rate_bins, 40) 3D autocorrelogram in Hz."""
    st = np.ascontiguousarray(np.sort(np.asarray(spike_times, dtype=np.float64)))
    acg = _compute_3d_acg_numba(st, LOG_ACG_EDGES_S, n_rate_bins=n_rate_bins)
    return acg.astype(np.float32)


def format_acg_channels(acg_hz: np.ndarray) -> np.ndarray:
    """Format (R, L) Hz ACG into 2-channel input: [log1p(Hz), tail-normalized shape]."""
    arr = np.maximum(np.asarray(acg_hz, dtype=np.float32), 0.0)
    ch0 = np.log1p(arr)
    tail = np.maximum(np.mean(arr[..., 25:], axis=-1, keepdims=True), 0.5)
    ch1 = np.log1p(np.clip(arr / tail, 0.0, 10.0))
    if arr.ndim == 2:
        return np.stack([ch0, ch1], axis=0).astype(np.float32)
    if arr.ndim == 3:
        return np.stack([ch0, ch1], axis=1).astype(np.float32)
    raise ValueError(f"Expected 2D or 3D ACG array, got shape {arr.shape}")


def _extract_allen_nwb_tensors(
    nwb_path: Path,
    unit_rows: pd.DataFrame,
    channels_df: pd.DataFrame,
    probes_df: pd.DataFrame,
    probe_sr_map: dict[int, float],
    is_vb: bool,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract canonical waveform and 3D ACG tensors for kept units in one Allen NWB."""
    wf_cfg = cfg["waveform"]
    nemo_cfg = cfg["nemo"]
    n_rows = int(nemo_cfg["n_vert_rows"])
    n_ts = int(nemo_cfg["n_time_samples"])
    n_rb = int(nemo_cfg["n_rate_bins"])

    ch_idx_col = "probe_channel_number" if is_vb else "local_index"
    probe_geom: dict[int, dict[int, tuple[float, float]]] = {}
    for pid, grp in channels_df.groupby("ecephys_probe_id"):
        probe_geom[int(pid)] = {
            int(r[ch_idx_col]): (
                float(r["probe_horizontal_position"]),
                float(r["probe_vertical_position"]),
            )
            for _, r in grp.iterrows()
        }

    meta_by_uid = {int(r["unit_id"]): r for _, r in unit_rows.iterrows()}
    target_uids = set(meta_by_uid.keys())
    out: list[dict[str, Any]] = []

    with h5py.File(nwb_path, "r") as f:
        u_ids = f["units/id"][:]
        st_idx = f["units/spike_times_index"][:]
        wf_idx = f["units/waveform_mean_index"][:]
        act_win, pas_win = _extract_active_passive_windows(f) if is_vb else (None, None)

        for i, uid_raw in enumerate(u_ids):
            uid = int(uid_raw)
            if uid not in target_uids:
                continue
            r = meta_by_uid[uid]
            s0 = 0 if i == 0 else int(st_idx[i - 1])
            st = np.sort(f["units/spike_times"][s0 : int(st_idx[i])].astype(np.float64))

            w0 = 0 if i == 0 else int(wf_idx[i - 1])
            wf_all_ch = f["units/waveform_mean"][w0 : int(wf_idx[i])]
            n_ch_total = wf_all_ch.shape[0]
            peak_idx = int(r["peak_channel_local_idx"])
            probe_id = int(r["probe_id"])
            fs = float(probe_sr_map.get(probe_id, wf_cfg["sample_rate_hz"]))
            if not np.isfinite(fs) or fs <= 1000.0:
                fs = float(wf_cfg["sample_rate_hz"])

            ch_lo = max(0, min(max(0, n_ch_total - 32), peak_idx - 16))
            ch_hi = min(n_ch_total, ch_lo + 32)
            wf_32 = wf_all_ch[ch_lo:ch_hi, :].T
            local_peak = peak_idx - ch_lo
            gmap = probe_geom[probe_id]
            xy_32 = np.array(
                [gmap.get(c, (0.0, c * 10.0)) for c in range(ch_lo, ch_hi)],
                dtype=np.float64,
            )

            patch, mask, log_amp, _ = canonicalize_2d_waveform_patch(
                wf_32,
                xy_32,
                local_peak,
                fs=fs,
                apply_butterworth=True,
                cutoff_hz=float(wf_cfg["butterworth_cutoff_hz"]),
                butter_order=int(wf_cfg["butterworth_order"]),
                n_vert_rows=n_rows,
                n_time_samples=n_ts,
                upsample=int(wf_cfg["upsample_factor"]),
            )
            acg_full = compute_full_3d_acg_tensor(st, n_rate_bins=n_rb)
            if is_vb and act_win is not None and pas_win is not None:
                a0 = np.searchsorted(st, act_win[0], side="left")
                a1 = np.searchsorted(st, act_win[1], side="right")
                p0 = np.searchsorted(st, pas_win[0], side="left")
                p1 = np.searchsorted(st, pas_win[1], side="right")
                acg_act = compute_full_3d_acg_tensor(st[a0:a1], n_rate_bins=n_rb)
                acg_pas = compute_full_3d_acg_tensor(st[p0:p1], n_rate_bins=n_rb)
                has_ap = True
            else:
                acg_act = acg_full
                acg_pas = acg_full
                has_ap = False

            dataset_name = "allen_vb" if is_vb else "allen_vc"
            out.append(
                {
                    "unit_key": f"{dataset_name}_{int(r['session_id'])}_{uid}",
                    "unit_id": str(uid),
                    "session_id": str(int(r["session_id"])),
                    "dataset": dataset_name,
                    "domain_id": DOMAINS[dataset_name],
                    "mouse_group_id": str(r["mouse_group_id"]),
                    "ground_truth_label": str(r["ground_truth_label"]),
                    "normalized_cortical_depth": float(r["normalized_cortical_depth"]),
                    "is_visual_cortex": bool(r["is_visual_cortex"]),
                    "is_frontal_cortex": False,
                    "ibl_qc_tier": "allen",
                    "ccg_label": str(r.get("ccg_label", "NONE")),
                    "ccg_label_all_single": str(r.get("ccg_label", "NONE")),
                    "in_ibl_wt44_eval": False,
                    "wf_patch": patch,
                    "wf_mask": mask,
                    "wf_log_amp": np.float32(log_amp),
                    "acg3d_hz": acg_full,
                    "acg3d_act_hz": acg_act,
                    "acg3d_pas_hz": acg_pas,
                    "has_act_pas": has_ap,
                }
            )
    return out


def _extract_ibl_probe_tensors(
    cache_dir: Path,
    sess_row: pd.Series,
    probe_dsets: pd.DataFrame,
    unit_rows: pd.DataFrame,
    wt44_unit_ids: set[str],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract canonical waveform patches and 3D ACGs from one cached IBL WT probe."""
    qc_cfg = cfg["ibl_qc"]
    wf_cfg = cfg["waveform"]
    nemo_cfg = cfg["nemo"]
    n_rows = int(nemo_cfg["n_vert_rows"])
    n_ts = int(nemo_cfg["n_time_samples"])
    n_rb = int(nemo_cfg["n_rate_bins"])

    prefix = str(unit_rows["probe_prefix"].iloc[0])
    eid = str(unit_rows["eid"].iloc[0])

    ch_xy = np.load(_get_probe_file(cache_dir, sess_row, probe_dsets, prefix, "channels.localCoordinates.npy"))
    ch_raw = np.load(_get_probe_file(cache_dir, sess_row, probe_dsets, prefix, "channels.rawInd.npy"))
    cl_ch = np.load(_get_probe_file(cache_dir, sess_row, probe_dsets, prefix, "clusters.channels.npy"))
    cl_wf = np.load(_get_probe_file(cache_dir, sess_row, probe_dsets, prefix, "clusters.waveforms.npy")) * 1e6
    cl_wf_ch = np.load(_get_probe_file(cache_dir, sess_row, probe_dsets, prefix, "clusters.waveformsChannels.npy"))
    sp_times = np.load(_get_probe_file(cache_dir, sess_row, probe_dsets, prefix, "spikes.times.npy")).astype(np.float64)
    sp_clusters = np.load(_get_probe_file(cache_dir, sess_row, probe_dsets, prefix, "spikes.clusters.npy")).astype(np.int64)

    dropped_chs = identify_dropped_top_channels(
        ch_xy,
        ch_raw,
        drop_top_n=int(qc_cfg["drop_top_n_channels"]),
        total_probe_channels=int(qc_cfg["total_probe_channels"]),
    )

    order = np.argsort(sp_clusters, kind="mergesort")
    sp_c_sorted = sp_clusters[order]
    sp_t_sorted = sp_times[order]
    uniq_cids, start_idx, counts = np.unique(sp_c_sorted, return_index=True, return_counts=True)
    spike_map = {int(c): (int(s0), int(s0 + cnt)) for c, s0, cnt in zip(uniq_cids, start_idx, counts)}

    n_channels_total = len(ch_xy)
    out: list[dict[str, Any]] = []
    for _, r in unit_rows.iterrows():
        cid = int(r["cluster_id"])
        if cid not in spike_map:
            continue
        s0, s1 = spike_map[cid]
        st = np.sort(sp_t_sorted[s0:s1])
        wf_u = cl_wf[cid]
        wf_chs = cl_wf_ch[cid]
        valid_cols = [
            col
            for col, ch_i in enumerate(wf_chs)
            if 0 <= int(ch_i) < n_channels_total and int(ch_i) not in dropped_chs
        ]
        if not valid_cols:
            continue
        wf_valid = wf_u[:, valid_cols]
        valid_ch_ids = [int(wf_chs[col]) for col in valid_cols]
        peak_ch = int(cl_ch[cid])
        if peak_ch in valid_ch_ids:
            local_peak = valid_ch_ids.index(peak_ch)
        else:
            local_peak = int(np.argmax(np.ptp(wf_valid, axis=0)))
        xy_valid = ch_xy[valid_ch_ids, :].astype(np.float64)

        patch, mask, log_amp, _ = canonicalize_2d_waveform_patch(
            wf_valid,
            xy_valid,
            local_peak,
            fs=float(wf_cfg["sample_rate_hz"]),
            apply_butterworth=False,
            n_vert_rows=n_rows,
            n_time_samples=n_ts,
            upsample=int(wf_cfg["upsample_factor"]),
        )
        acg_full = compute_full_3d_acg_tensor(st, n_rate_bins=n_rb)
        uid_str = str(r["unit_id"])
        out.append(
            {
                "unit_key": uid_str,
                "unit_id": uid_str,
                "session_id": eid,
                "dataset": "ibl_wt",
                "domain_id": DOMAINS["ibl_wt"],
                "mouse_group_id": f"ibl_{r['subject']}",
                "ground_truth_label": "UNLABELED",
                "normalized_cortical_depth": float(r["normalized_cortical_depth"]),
                "is_visual_cortex": bool(r["is_visual_cortex"]),
                "is_frontal_cortex": bool(r["is_frontal_cortex"]),
                "ibl_qc_tier": str(r["ibl_qc_tier"]),
                "ccg_label": str(r.get("ccg_label", "NONE")),
                "ccg_label_all_single": str(r.get("ccg_label_all_single", "NONE")),
                "in_ibl_wt44_eval": bool(uid_str in wt44_unit_ids),
                "wf_patch": patch,
                "wf_mask": mask,
                "wf_log_amp": np.float32(log_amp),
                "acg3d_hz": acg_full,
                "acg3d_act_hz": acg_full,
                "acg3d_pas_hz": acg_full,
                "has_act_pas": False,
            }
        )
    return out


def build_nemo_tensor_dataset(cfg: dict[str, Any]) -> tuple[Path, Path]:
    """Build canonical waveform + 3D ACG tensors for all curated WT Allen + IBL cortical units."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    tensor_dir = Path(cfg["paths"]["nemo_tensor_dir"])
    tensor_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & curate Allen VC + VB tables identically to Step 2.2
    df_vc = pd.read_parquet(derived_dir / cfg["paths"]["allen_features_file"])
    if "dataset" not in df_vc.columns:
        df_vc["dataset"] = "allen_vc"
    if "mouse_group_id" not in df_vc.columns:
        df_vc["mouse_group_id"] = "vc_" + df_vc["specimen_id"].astype(str)

    df_vb = pd.read_parquet(derived_dir / cfg["paths"]["allen_vb_features_file"])
    shared = [c for c in df_vc.columns if c in df_vb.columns]
    df_allen_cur = _curate_allen_labels(
        pd.concat([df_vc[shared], df_vb[shared]], ignore_index=True),
        cfg,
    )

    # 2. Load IBL WT86 cortical & WT44 visual evaluation units (WT-ONLY assertion)
    ibl_ctx_fname = cfg["paths"].get("ibl_wt_all_ctx_features_file", "ibl_wt86_ctx_features.parquet")
    df_ibl_ctx = pd.read_parquet(derived_dir / ibl_ctx_fname)
    assert_wt_only_dataframe(df_ibl_ctx, context="build_nemo_tensor_dataset/ibl_wt86")
    df_ibl_ctx = df_ibl_ctx[df_ibl_ctx["wf_is_positive_spike"] == 0.0].copy().reset_index(drop=True)

    df_ibl44 = pd.read_parquet(derived_dir / cfg["paths"]["ibl_features_file"])
    assert_wt_only_dataframe(df_ibl44, context="build_nemo_tensor_dataset/ibl_wt44")
    df_ibl44 = df_ibl44[df_ibl44["wf_is_positive_spike"] == 0.0].copy()
    wt44_ids = set(df_ibl44["unit_id"].astype(str).tolist())

    # If any wt44 unit were missing from wt86, append cleanly
    missing_44 = df_ibl44[~df_ibl44["unit_id"].astype(str).isin(set(df_ibl_ctx["unit_id"].astype(str)))]
    if not missing_44.empty:
        df_ibl_ctx = pd.concat([df_ibl_ctx, missing_44], ignore_index=True)

    records: list[dict[str, Any]] = []

    # Allen VC
    vc_sessions_dir = Path(cfg["paths"]["allen_vc_sessions_dir"])
    _, vc_probes, vc_channels, _ = load_metadata_tables(cfg["paths"]["allen_vc_meta_dir"])
    vc_probe_sr = vc_probes.set_index("id")["sampling_rate"].to_dict()
    vc_cur = df_allen_cur[df_allen_cur["dataset"] == "allen_vc"]
    for sid, grp in vc_cur.groupby("session_id"):
        nwb_path = vc_sessions_dir / f"session_{int(sid)}" / f"session_{int(sid)}.nwb"
        print(f"Extracting NEMO tensors: Allen VC {int(sid)} ({len(grp)} units)...")
        records.extend(
            _extract_allen_nwb_tensors(nwb_path, grp, vc_channels, vc_probes, vc_probe_sr, False, cfg)
        )

    # Allen VB
    vb_dir = Path(cfg["paths"]["allen_vb_dir"])
    _, vb_probes, vb_channels, _ = load_vb_metadata_tables(vb_dir / "metadata")
    vb_probe_sr = vb_probes.set_index("ecephys_probe_id")["sampling_rate"].to_dict()
    vb_cur = df_allen_cur[df_allen_cur["dataset"] == "allen_vb"]
    for sid, grp in vb_cur.groupby("session_id"):
        nwb_path = vb_dir / "sessions" / f"ecephys_session_{int(sid)}.nwb"
        print(f"Extracting NEMO tensors: Allen VB {int(sid)} ({len(grp)} units)...")
        records.extend(
            _extract_allen_nwb_tensors(nwb_path, grp, vb_channels, vb_probes, vb_probe_sr, True, cfg)
        )

    # IBL WT Isocortex
    cache_dir = Path(cfg["paths"]["ibl_cache_dir"])
    ibl_sessions, ibl_datasets = ensure_ibl_cache(cache_dir)
    for (eid, prefix), grp in df_ibl_ctx.groupby(["eid", "probe_prefix"]):
        s_row = ibl_sessions.loc[eid]
        p_dsets = ibl_datasets.loc[eid]
        p_dsets = p_dsets[p_dsets["rel_path"].str.startswith(prefix + "/")]
        print(f"Extracting NEMO tensors: IBL WT {grp['subject'].iloc[0]} {eid[:8]} ({prefix}, {len(grp)} units)...")
        records.extend(_extract_ibl_probe_tensors(cache_dir, s_row, p_dsets, grp, wt44_ids, cfg))

    wf_patch = np.stack([r.pop("wf_patch") for r in records], axis=0).astype(np.float32)
    wf_mask = np.stack([r.pop("wf_mask") for r in records], axis=0).astype(np.float32)
    wf_log_amp = np.array([r.pop("wf_log_amp") for r in records], dtype=np.float32)
    acg3d_hz = np.stack([r.pop("acg3d_hz") for r in records], axis=0).astype(np.float32)
    acg3d_act_hz = np.stack([r.pop("acg3d_act_hz") for r in records], axis=0).astype(np.float32)
    acg3d_pas_hz = np.stack([r.pop("acg3d_pas_hz") for r in records], axis=0).astype(np.float32)
    has_act_pas = np.array([r.pop("has_act_pas") for r in records], dtype=bool)

    meta_df = pd.DataFrame(records)
    meta_df["tensor_idx"] = np.arange(len(meta_df), dtype=np.int64)
    assert meta_df["unit_key"].is_unique, "Duplicate unit_key found in NEMO tensor metadata!"

    npz_path = tensor_dir / "nemo_tensors.npz"
    meta_path = tensor_dir / "nemo_metadata.parquet"
    np.savez_compressed(
        npz_path,
        wf_patch=wf_patch,
        wf_mask=wf_mask,
        wf_log_amp=wf_log_amp,
        acg3d_hz=acg3d_hz,
        acg3d_act_hz=acg3d_act_hz,
        acg3d_pas_hz=acg3d_pas_hz,
        has_act_pas=has_act_pas,
    )
    meta_df.to_parquet(meta_path, index=False)
    print(f"Saved {len(meta_df)} NEMO tensors -> {npz_path} ({wf_patch.shape}, {acg3d_hz.shape})")
    print("Domain counts:", meta_df["dataset"].value_counts().to_dict())
    print("Labeled counts:", meta_df["ground_truth_label"].value_counts().to_dict())
    return npz_path, meta_path
