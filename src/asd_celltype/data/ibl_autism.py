"""IBL 2025 Autism Release (Noel et al., angelaki_mouseASD) public S3 loader & extractor."""

from __future__ import annotations

import os
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from iblatlas.regions import BrainRegions
from tqdm import tqdm

from asd_celltype.features.depth import (
    compute_ccf_layer_anchored_depth,
    extract_layer_from_acronym,
    is_frontal_cortex_acronym,
    is_isocortex_acronym,
    is_visual_cortex_acronym,
)
from asd_celltype.features.temporal import extract_temporal_features
from asd_celltype.features.waveform import extract_waveform_features
from asd_celltype.labeling.ccg import analyze_session_ccgs

IBL_S3_BUCKET = "https://ibl-brain-wide-map-public.s3.us-east-1.amazonaws.com"
IBL_AUTISM_CACHE_URL = (
    f"{IBL_S3_BUCKET}/caches/openalyx/2025_Q3_Noel_et_al_Autism/cache.zip"
)

REQUIRED_PROBE_FILES = (
    "channels.brainLocationIds_ccf_2017.npy",
    "channels.localCoordinates.npy",
    "channels.rawInd.npy",
    "clusters.channels.npy",
    "clusters.depths.npy",
    "clusters.metrics.pqt",
    "clusters.waveforms.npy",
    "clusters.waveformsChannels.npy",
    "spikes.times.npy",
    "spikes.clusters.npy",
)


def map_ibl_subject_to_genotype(subject: str) -> str:
    """Map IBL angelaki_mouseASD subject ID to official cohort genotype."""
    s = str(subject).upper()
    if s.startswith("NYU-"):
        return "WT"
    if s.startswith("FMR"):
        return "Fmr1"
    if s.startswith("CSP"):
        return "Cntnap2"
    if s.startswith("SH"):
        return "Shank3B"
    return "unknown"


def _download_file(url: str, dest: Path, show_progress: bool = False, max_retries: int = 5) -> Path:
    """Download URL to local cache path if missing, with retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(max_retries):
        try:
            with requests.get(url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("Content-Length", 0))
                pbar = (
                    tqdm(total=total or None, unit="B", unit_scale=True, unit_divisor=1024, desc=dest.name)
                    if show_progress
                    else None
                )
                with open(part, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=512 * 1024):
                        if chunk:
                            f.write(chunk)
                            if pbar is not None:
                                pbar.update(len(chunk))
                if pbar is not None:
                    pbar.close()
            os.replace(part, dest)
            return dest
        except (requests.RequestException, OSError) as exc:
            if attempt == max_retries - 1:
                raise
            time.sleep(2 ** attempt)
    return dest


def ensure_ibl_cache(cache_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download and extract 2025_Q3_Noel_et_al_Autism cache.zip if not present."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    sess_pqt = cache / "sessions.pqt"
    dsets_pqt = cache / "datasets.pqt"
    if not (sess_pqt.exists() and dsets_pqt.exists()):
        zip_path = cache / "cache.zip"
        _download_file(IBL_AUTISM_CACHE_URL, zip_path, show_progress=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(cache)

    sessions = pd.read_parquet(sess_pqt)
    datasets = pd.read_parquet(dsets_pqt)
    if "default_revision" in datasets.columns:
        datasets = datasets[datasets["default_revision"] == True]
    return sessions, datasets


def _build_s3_url(sess_row: pd.Series, rel_path: str, did: str) -> str:
    fname = rel_path.split("/")[-1]
    stem, ext = fname.rsplit(".", 1)
    rel_did = rel_path.replace(fname, f"{stem}.{did}.{ext}")
    return (
        f"{IBL_S3_BUCKET}/data/{sess_row['lab']}/Subjects/{sess_row['subject']}/"
        f"{sess_row['date']}/{str(sess_row['number']).zfill(3)}/{rel_did}"
    )


def _local_dataset_path(cache_dir: Path, sess_row: pd.Series, rel_path: str) -> Path:
    return (
        cache_dir
        / str(sess_row["lab"])
        / "Subjects"
        / str(sess_row["subject"])
        / str(sess_row["date"])
        / str(sess_row["number"]).zfill(3)
        / rel_path
    )


def _get_probe_file(
    cache_dir: Path,
    sess_row: pd.Series,
    probe_dsets: pd.DataFrame,
    probe_prefix: str,
    filename: str,
    show_progress: bool = False,
) -> Path | None:
    target_rel = f"{probe_prefix}/{filename}"
    sub = probe_dsets[probe_dsets["rel_path"] == target_rel]
    if sub.empty:
        return None
    did = str(sub.index[0][1]) if isinstance(sub.index, pd.MultiIndex) else str(sub.index[0])
    rel_path = str(sub.iloc[0]["rel_path"])
    local = _local_dataset_path(cache_dir, sess_row, rel_path)
    if not local.exists() or local.stat().st_size == 0:
        url = _build_s3_url(sess_row, rel_path, did)
        _download_file(url, local, show_progress=show_progress)
    return local


def list_probe_insertions(
    sessions: pd.DataFrame,
    datasets: pd.DataFrame,
) -> pd.DataFrame:
    """Enumerate all probe sortings with waveforms and spike times in the cache."""
    wf_rows = datasets[datasets["rel_path"].str.endswith("clusters.waveforms.npy", na=False)]
    records = []
    for (eid, _did), row in wf_rows.iterrows():
        if eid not in sessions.index:
            continue
        s = sessions.loc[eid]
        rel = str(row["rel_path"])
        probe_prefix = rel.rsplit("/", 1)[0]  # e.g. alf/probe00/pykilosort
        parts = probe_prefix.split("/")
        probe_name = parts[1] if len(parts) > 1 else probe_prefix
        records.append(
            {
                "eid": str(eid),
                "probe_prefix": probe_prefix,
                "probe_name": probe_name,
                "subject": str(s["subject"]),
                "genotype": map_ibl_subject_to_genotype(str(s["subject"])),
                "lab": str(s["lab"]),
                "date": str(s["date"]),
                "number": int(s["number"]),
            }
        )
    return pd.DataFrame(records)


def _annotate_wt_insertions(cfg: dict[str, Any]) -> pd.DataFrame:
    """Scan tiny 3 KB channel CCF files across WT insertions only."""
    cache_dir = Path(cfg["paths"]["ibl_cache_dir"])
    sessions, datasets = ensure_ibl_cache(cache_dir)
    insertions = list_probe_insertions(sessions, datasets)
    wt = insertions[insertions["genotype"] == "WT"].copy()
    assert bool((wt["genotype"] == "WT").all()), "Non-WT genotype leaked into WT selection!"

    br = BrainRegions()
    vis_counts: list[int] = []
    fro_counts: list[int] = []
    ctx_counts: list[int] = []
    regions_list: list[str] = []

    for _, ins in wt.iterrows():
        eid = ins["eid"]
        prefix = ins["probe_prefix"]
        s_row = sessions.loc[eid]
        p_dsets = datasets.loc[eid]
        p_dsets = p_dsets[p_dsets["rel_path"].str.startswith(prefix + "/")]
        ch_path = _get_probe_file(
            cache_dir, s_row, p_dsets, prefix, "channels.brainLocationIds_ccf_2017.npy"
        )
        if ch_path is None:
            vis_counts.append(0)
            fro_counts.append(0)
            ctx_counts.append(0)
            regions_list.append("")
            continue
        ccf_ids = np.load(ch_path)
        acronyms = br.id2acronym(ccf_ids)
        n_vis = sum(1 for a in acronyms if is_visual_cortex_acronym(str(a)))
        n_fro = sum(1 for a in acronyms if is_frontal_cortex_acronym(str(a)))
        n_ctx = sum(1 for a in acronyms if is_isocortex_acronym(str(a)))
        vis_counts.append(n_vis)
        fro_counts.append(n_fro)
        ctx_counts.append(n_ctx)
        uniq = sorted({str(a) for a in acronyms if is_isocortex_acronym(str(a))})
        regions_list.append(",".join(uniq[:8]))

    wt["n_vis_channels"] = vis_counts
    wt["n_fro_channels"] = fro_counts
    wt["n_ctx_channels"] = ctx_counts
    wt["ctx_regions"] = regions_list
    return wt


def select_wt_visual_insertions(
    cfg: dict[str, Any],
    max_insertions: int | None = None,
) -> pd.DataFrame:
    """Select WT visual-cortex probe insertions."""
    wt = _annotate_wt_insertions(cfg)
    wt_vis = wt[wt["n_vis_channels"] > 0].sort_values(
        by=["n_vis_channels", "subject", "eid"], ascending=[False, True, True]
    )

    if max_insertions is not None:
        distinct_mouse = wt_vis.groupby("subject", group_keys=False).head(1)
        if len(distinct_mouse) >= max_insertions:
            wt_vis = distinct_mouse.head(max_insertions)
        else:
            extra = wt_vis.drop(distinct_mouse.index).head(max_insertions - len(distinct_mouse))
            wt_vis = pd.concat([distinct_mouse, extra])

    return wt_vis.reset_index(drop=True)


def select_wt_isocortex_insertions(cfg: dict[str, Any]) -> pd.DataFrame:
    """Select all WT isocortical probe insertions (strictly WT-only)."""
    wt = _annotate_wt_insertions(cfg)
    wt_ctx = wt[wt["n_ctx_channels"] > 0].sort_values(
        by=["n_ctx_channels", "subject", "eid"], ascending=[False, True, True]
    )
    assert bool((wt_ctx["genotype"] == "WT").all()), "Non-WT genotype leaked into WT isocortex selection!"
    return wt_ctx.reset_index(drop=True)


def inventory_autism_insertions(cfg: dict[str, Any]) -> dict[str, Any]:
    """Inventory all 2025 Autism insertions and scan WT visual-cortex probe counts."""
    cache_dir = Path(cfg["paths"]["ibl_cache_dir"])
    sessions, datasets = ensure_ibl_cache(cache_dir)
    insertions = list_probe_insertions(sessions, datasets)
    max_ins = cfg["poc"].get("ibl_wt_insertions")
    wt_vis = select_wt_visual_insertions(cfg, max_insertions=max_ins)
    all_wt_vis = select_wt_visual_insertions(cfg, max_insertions=None)

    summary = {
        "total_sessions_in_cache": int(len(sessions)),
        "total_probe_insertions_with_waveforms": int(len(insertions)),
        "insertions_by_genotype": insertions["genotype"].value_counts().to_dict(),
        "subjects_by_genotype": (
            insertions.groupby("genotype")["subject"].nunique().to_dict()
        ),
        "wt_visual_insertions_available": int(len(all_wt_vis)),
        "poc_selected_wt_insertions": wt_vis[
            ["eid", "probe_prefix", "subject", "n_vis_channels", "n_ctx_channels", "ctx_regions"]
        ].to_dict(orient="records"),
    }
    print("IBL Autism insertions by genotype:", summary["insertions_by_genotype"])
    print(f"WT visual-cortex insertions available: {len(all_wt_vis)}; selected {len(wt_vis)} for PoC.")
    return summary


def _download_insertions_table(cfg: dict[str, Any], insertions_df: pd.DataFrame) -> list[str]:
    """Download required ephys files for a selected WT insertions table."""
    assert bool((insertions_df["genotype"] == "WT").all()), "Refusing to download non-WT insertions here."
    cache_dir = Path(cfg["paths"]["ibl_cache_dir"])
    sessions, datasets = ensure_ibl_cache(cache_dir)
    downloaded_ids: list[str] = []
    for _, ins in insertions_df.iterrows():
        eid = ins["eid"]
        prefix = ins["probe_prefix"]
        s_row = sessions.loc[eid]
        p_dsets = datasets.loc[eid]
        p_dsets = p_dsets[p_dsets["rel_path"].str.startswith(prefix + "/")]
        tag = f"{ins['subject']}_{eid[:8]}_{ins['probe_name']}"
        print(
            f"Downloading IBL WT {tag} ({ins['n_ctx_channels']} ctx / "
            f"{ins['n_vis_channels']} VIS / {ins.get('n_fro_channels', 0)} FRO ch)..."
        )
        for fname in REQUIRED_PROBE_FILES:
            _get_probe_file(cache_dir, s_row, p_dsets, prefix, fname, show_progress=False)
        downloaded_ids.append(f"{eid}/{prefix}")
    return downloaded_ids


def download_poc_insertions(cfg: dict[str, Any]) -> list[str]:
    """Download required ephys files for the selected PoC WT visual-cortex insertions."""
    wt_vis = select_wt_visual_insertions(
        cfg, max_insertions=cfg["poc"].get("ibl_wt_insertions")
    )
    return _download_insertions_table(cfg, wt_vis)


def download_wt_isocortex_insertions(cfg: dict[str, Any]) -> list[str]:
    """Download required ephys files for all WT isocortical insertions (including frontal)."""
    wt_ctx = select_wt_isocortex_insertions(cfg)
    print(f"Downloading/verifying {len(wt_ctx)} WT isocortical insertions (WT-only)...")
    return _download_insertions_table(cfg, wt_ctx)


def identify_dropped_top_channels(
    ch_xy_um: np.ndarray,
    ch_raw_ind: np.ndarray | None = None,
    drop_top_n: int = 15,
    total_probe_channels: int = 384,
) -> set[int]:
    """Identify the uppermost N channels affected by IBL headstage dropout."""
    if drop_top_n <= 0:
        return set()
    y = np.asarray(ch_xy_um[:, 1], dtype=np.float64)
    # Topmost N by axial dorsal coordinate
    top_by_y = set(np.argsort(y)[-drop_top_n:].astype(int).tolist())
    if ch_raw_ind is not None:
        raw = np.asarray(ch_raw_ind, dtype=int)
        top_by_raw = set(np.where(raw >= (total_probe_channels - drop_top_n))[0].tolist())
        return top_by_y | top_by_raw
    return top_by_y


def extract_insertion_cortical_units(
    cache_dir: Path,
    sess_row: pd.Series,
    probe_dsets: pd.DataFrame,
    insertion_row: pd.Series,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Extract QC-passing cortical units, features, and CCGs for one IBL probe insertion."""
    eid = str(insertion_row["eid"])
    probe_prefix = str(insertion_row["probe_prefix"])
    subject = str(insertion_row["subject"])
    genotype = str(insertion_row["genotype"])

    qc_cfg = cfg["ibl_qc"]
    wf_cfg = cfg["waveform"]

    files = {
        fname: _get_probe_file(cache_dir, sess_row, probe_dsets, probe_prefix, fname)
        for fname in REQUIRED_PROBE_FILES
    }
    if any(v is None for v in files.values()):
        missing = [k for k, v in files.items() if v is None]
        raise FileNotFoundError(f"Missing files for {eid}/{probe_prefix}: {missing}")

    br = BrainRegions()
    ch_ccf = np.load(files["channels.brainLocationIds_ccf_2017.npy"])
    ch_acronyms = np.array([str(a) for a in br.id2acronym(ch_ccf)], dtype=object)
    ch_xy = np.load(files["channels.localCoordinates.npy"])
    ch_raw = np.load(files["channels.rawInd.npy"])
    if len(ch_acronyms) != len(ch_xy):
        print(
            f"  [WARN] Skipping {eid}/{probe_prefix}: channel CCF length "
            f"({len(ch_acronyms)}) != localCoordinates ({len(ch_xy)})"
        )
        return pd.DataFrame()

    cl_ch = np.load(files["clusters.channels.npy"])
    cl_wf = np.load(files["clusters.waveforms.npy"]) * 1e6  # Volts -> uV
    cl_wf_ch = np.load(files["clusters.waveformsChannels.npy"])
    cl_metrics = pd.read_parquet(files["clusters.metrics.pqt"])

    sp_times = np.load(files["spikes.times.npy"]).astype(np.float64)
    sp_clusters = np.load(files["spikes.clusters.npy"]).astype(np.int64)

    dropped_chs = identify_dropped_top_channels(
        ch_xy,
        ch_raw,
        drop_top_n=int(qc_cfg["drop_top_n_channels"]),
        total_probe_channels=int(qc_cfg["total_probe_channels"]),
    )

    # Sort spikes once by cluster ID for O(log N) slicing
    order = np.argsort(sp_clusters, kind="mergesort")
    sp_clusters_sorted = sp_clusters[order]
    sp_times_sorted = sp_times[order]
    uniq_cids, start_idx, counts = np.unique(
        sp_clusters_sorted, return_index=True, return_counts=True
    )
    spike_slice_map = {
        int(cid): (int(s0), int(s0 + cnt))
        for cid, s0, cnt in zip(uniq_cids, start_idx, counts)
    }
    session_dur = float(sp_times.max() - sp_times.min()) if sp_times.size else 1.0

    n_channels_total = len(ch_acronyms)
    n_clusters_total = len(cl_ch)
    include_rp_tier = bool(qc_cfg.get("include_rp_amp35_tier", False))
    min_amp_uv = float(qc_cfg.get("rp_tier_min_amp_uv", 35.0))
    rows: list[dict[str, Any]] = []
    spike_times_strict: dict[int, np.ndarray] = {}
    spike_times_all_single: dict[int, np.ndarray] = {}

    n_lbl_1 = 0
    n_lbl_066 = 0
    n_rp_amp35 = 0

    for u_idx in range(len(cl_metrics)):
        m_row = cl_metrics.iloc[u_idx]
        lbl_val = float(m_row.get("label", 0.0))
        cid = int(m_row["cluster_id"]) if "cluster_id" in cl_metrics.columns else u_idx
        if cid < 0 or cid >= n_clusters_total or cid >= len(cl_wf):
            continue

        peak_ch = int(cl_ch[cid])
        if peak_ch in dropped_chs or peak_ch < 0 or peak_ch >= n_channels_total:
            continue
        acronym = str(ch_acronyms[peak_ch])
        if not is_isocortex_acronym(acronym):
            continue

        if lbl_val >= 0.66:
            n_lbl_066 += 1

        is_strict = lbl_val >= 1.0
        sliding_rp = float(m_row.get("slidingRP_viol", 0.0))
        amp_med_uv = float(m_row.get("amp_median", 0.0)) * 1e6
        is_rp_amp35 = (not is_strict) and (lbl_val >= 0.66) and (sliding_rp >= 0.5) and (amp_med_uv >= min_amp_uv)

        if is_strict:
            n_lbl_1 += 1
            qc_tier = "strict_lbl1"
        elif include_rp_tier and is_rp_amp35:
            n_rp_amp35 += 1
            qc_tier = "rp_pass_amp35"
        else:
            continue

        if float(m_row.get("firing_rate", 0.0)) < float(qc_cfg["min_firing_rate_hz"]):
            continue

        if cid not in spike_slice_map:
            continue
        s0, s1 = spike_slice_map[cid]
        st = np.sort(sp_times_sorted[s0:s1])
        if st.size < 10:
            continue
        spike_times_all_single[cid] = st
        if is_strict:
            spike_times_strict[cid] = st

        # Index cl_wf / cl_wf_ch by cid (NOT u_idx) so omitted clusters cannot misalign waveforms
        wf_u = cl_wf[cid]  # (82, 32) in uV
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
        if peak_ch in valid_ch_ids:
            local_peak = valid_ch_ids.index(peak_ch)
        else:
            local_peak = int(np.argmax(np.ptp(wf_valid, axis=0)))
        y_valid = ch_xy[valid_ch_ids, 1].astype(np.float64)

        # IBL is already 300 Hz causal Butterworth filtered!
        wf_feats = extract_waveform_features(
            wf_valid,
            channel_y_um=y_valid,
            peak_ch_local_idx=local_peak,
            fs=float(wf_cfg["sample_rate_hz"]),
            apply_butterworth=False,
            upsample=int(wf_cfg["upsample_factor"]),
            spread_frac=float(wf_cfg["spread_amplitude_frac"]),
            include_raw_comparison=False,
        )
        temp_feats = extract_temporal_features(st, session_duration_s=session_dur)

        row = {
            "unit_id": f"{eid}_{probe_prefix}_{cid}",
            "cluster_id": cid,
            "eid": eid,
            "probe_prefix": probe_prefix,
            "subject": subject,
            "genotype": genotype,
            "structure_acronym": acronym,
            "layer": extract_layer_from_acronym(acronym),
            "is_visual_cortex": bool(is_visual_cortex_acronym(acronym)),
            "is_frontal_cortex": bool(is_frontal_cortex_acronym(acronym)),
            "peak_channel": peak_ch,
            "probe_y_um": float(ch_xy[peak_ch, 1]),
            "ibl_label": lbl_val,
            "ibl_qc_tier": qc_tier,
            "ibl_amp_median_uv": amp_med_uv,
            "ibl_presence_ratio": float(m_row.get("presence_ratio", np.nan)),
            "ibl_sliding_rp": sliding_rp,
            "probe_ctx_lbl_1_count": n_lbl_1,
            "probe_ctx_lbl_066_count": n_lbl_066,
        }
        row.update(wf_feats)
        row.update(temp_feats)
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["probe_ctx_lbl_1_count"] = n_lbl_1
    df["probe_ctx_lbl_066_count"] = n_lbl_066

    # Anchor cortical depth to full-probe CCF layer intervals (using ALL channels, not stripped!)
    df["normalized_cortical_depth"] = compute_ccf_layer_anchored_depth(
        ch_acronyms,
        ch_xy[:, 1],
        df["structure_acronym"].to_numpy(),
        df["probe_y_um"].to_numpy(),
        dorsal_is_larger=True,
    )

    # Independent short-latency CCGs strictly within strict_lbl1 AND across all retained single units
    ccg_strict = analyze_session_ccgs(spike_times_strict, cfg_ccg=cfg["ccg"])
    ccg_all = analyze_session_ccgs(spike_times_all_single, cfg_ccg=cfg["ccg"])
    ccg_df = pd.DataFrame.from_dict(ccg_strict, orient="index")
    ccg_all_s = pd.Series({k: v["ccg_label"] for k, v in ccg_all.items()}, name="ccg_label_all_single")
    if not ccg_df.empty:
        df = df.set_index("cluster_id").join(ccg_df).join(ccg_all_s).reset_index()
    else:
        df = df.set_index("cluster_id").join(ccg_all_s).reset_index()
        df["ccg_label"] = "NONE"
    df["ccg_label"] = df["ccg_label"].fillna("NONE")
    df["ccg_label_all_single"] = df["ccg_label_all_single"].fillna("NONE")
    return df


def _extract_insertions_table(
    cfg: dict[str, Any],
    insertions_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Extract features and CCGs from a WT insertions table and write Parquet."""
    assert bool((insertions_df["genotype"] == "WT").all()), "Expected WT-only insertions."
    cache_dir = Path(cfg["paths"]["ibl_cache_dir"])
    sessions, datasets = ensure_ibl_cache(cache_dir)

    dfs: list[pd.DataFrame] = []
    tot_lbl_1 = 0
    tot_lbl_066 = 0
    for _, ins in insertions_df.iterrows():
        eid = ins["eid"]
        prefix = ins["probe_prefix"]
        s_row = sessions.loc[eid]
        p_dsets = datasets.loc[eid]
        p_dsets = p_dsets[p_dsets["rel_path"].str.startswith(prefix + "/")]
        print(f"Extracting IBL WT {ins['subject']} {eid[:8]} ({prefix})...")
        df_i = extract_insertion_cortical_units(cache_dir, s_row, p_dsets, ins, cfg)
        n_vis = int(df_i["is_visual_cortex"].sum()) if not df_i.empty else 0
        n_fro = int(df_i["is_frontal_cortex"].sum()) if not df_i.empty else 0
        if not df_i.empty:
            tot_lbl_1 += int(df_i["probe_ctx_lbl_1_count"].iloc[0])
            tot_lbl_066 += int(df_i["probe_ctx_lbl_066_count"].iloc[0])
        print(f"  -> {len(df_i)} good cortical units ({n_vis} VIS, {n_fro} FRO)")
        dfs.append(df_i)

    full_df = pd.concat(dfs, ignore_index=True)
    full_df.to_parquet(out_path, index=False)
    print(f"Saved {len(full_df)} IBL WT units to {out_path} (ctx lbl==1.0: {tot_lbl_1}, lbl>=0.66: {tot_lbl_066})")
    return out_path


def run_ibl_extraction(cfg: dict[str, Any]) -> Path:
    """Extract features and CCGs from the selected PoC/visual IBL WT insertions."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    derived_dir.mkdir(parents=True, exist_ok=True)
    wt_vis = select_wt_visual_insertions(
        cfg, max_insertions=cfg["poc"].get("ibl_wt_insertions")
    )
    fname = cfg["paths"].get("ibl_features_file", "ibl_wt_poc_features.parquet")
    return _extract_insertions_table(cfg, wt_vis, derived_dir / fname)


def run_ibl_wt_isocortex_extraction(cfg: dict[str, Any]) -> Path:
    """Extract features and CCGs from all WT isocortical insertions (visual + frontal)."""
    derived_dir = Path(cfg["paths"]["derived_dir"])
    derived_dir.mkdir(parents=True, exist_ok=True)
    wt_ctx = select_wt_isocortex_insertions(cfg)
    fname = cfg["paths"].get("ibl_wt_all_ctx_features_file", "ibl_wt86_ctx_features.parquet")
    return _extract_insertions_table(cfg, wt_ctx, derived_dir / fname)
