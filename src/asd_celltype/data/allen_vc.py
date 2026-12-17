"""Direct S3/HTTPS + h5py access and feature extraction for Allen Visual Coding – Neuropixels."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from asd_celltype.features.depth import (
    compute_probe_normalized_depth,
    extract_layer_from_acronym,
    is_isocortex_acronym,
    is_visual_cortex_acronym,
)
from asd_celltype.features.temporal import extract_temporal_features
from asd_celltype.features.waveform import extract_waveform_features
from asd_celltype.labeling.ccg import analyze_session_ccgs
from asd_celltype.labeling.optotagging import extract_optotagging_labels

ALLEN_VC_BASE_URL = (
    "https://allen-brain-observatory.s3.us-west-2.amazonaws.com"
    "/visual-coding-neuropixels/ecephys-cache"
)

METADATA_FILES = (
    "manifest.json",
    "sessions.csv",
    "probes.csv",
    "channels.csv",
    "units.csv",
)

GENOTYPE_MAP = {
    "Pvalb-IRES-Cre": "PV",
    "Sst-IRES-Cre": "SST",
    "Vip-IRES-Cre": "VIP",
}


def map_genotype_to_class(genotype: str) -> str | None:
    """Map Allen genotype string to clean Cre driver class ('PV', 'SST', 'VIP') or None."""
    if not isinstance(genotype, str):
        return None
    for prefix, label in GENOTYPE_MAP.items():
        if prefix in genotype:
            return label
    return None


def stream_download(url: str, dest: Path, desc: str | None = None, max_retries: int = 5) -> Path:
    """Stream-download a file with HTTP Range resume support, retries, and atomic .part rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(max_retries):
        try:
            if dest.exists() and dest.stat().st_size > 0:
                head = requests.head(url, timeout=30)
                remote_size = int(head.headers.get("Content-Length", 0))
                if remote_size == 0 or dest.stat().st_size == remote_size:
                    return dest

            part = dest.with_suffix(dest.suffix + ".part")
            existing = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}

            with requests.get(url, stream=True, headers=headers, timeout=60) as resp:
                if resp.status_code == 416:
                    os.replace(part, dest)
                    return dest
                resp.raise_for_status()
                if existing > 0 and resp.status_code == 200:
                    existing = 0
                    mode = "wb"
                elif existing > 0 and resp.status_code == 206:
                    mode = "ab"
                else:
                    mode = "wb"

                total = int(resp.headers.get("Content-Length", 0)) + existing
                with open(part, mode) as f, tqdm(
                    total=total if total > 0 else None,
                    initial=existing,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=desc or dest.name,
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

            os.replace(part, dest)
            return dest
        except (requests.RequestException, OSError) as exc:
            if attempt == max_retries - 1:
                raise
            wait_s = 2 ** attempt
            print(f"Download retry {attempt + 1}/{max_retries} for {dest.name} after {exc}; waiting {wait_s}s...")
            time.sleep(wait_s)
    return dest


def download_metadata(meta_dir: str | Path) -> dict[str, Path]:
    """Download Allen Visual Coding metadata CSVs and manifest."""
    meta_path = Path(meta_dir)
    paths: dict[str, Path] = {}
    for fname in METADATA_FILES:
        url = f"{ALLEN_VC_BASE_URL}/{fname}"
        paths[fname] = stream_download(url, meta_path / fname, desc=f"allen/{fname}")
    return paths


def load_metadata_tables(
    meta_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load sessions, probes, channels, units CSV tables from meta_dir."""
    meta_path = Path(meta_dir)
    sessions = pd.read_csv(meta_path / "sessions.csv")
    probes = pd.read_csv(meta_path / "probes.csv")
    channels = pd.read_csv(meta_path / "channels.csv")
    units = pd.read_csv(meta_path / "units.csv")
    return sessions, probes, channels, units


def select_cre_sessions(
    sessions: pd.DataFrame,
    probes: pd.DataFrame,
    channels: pd.DataFrame,
    units: pd.DataFrame,
    max_per_genotype: int | None = 3,
    prefer_session_type: str = "brain_observatory_1.1",
) -> pd.DataFrame:
    """Select Cre;Ai32 sessions ranked by preferred session_type and cortical good unit count."""
    s = sessions.copy()
    s["cre_class"] = s["genotype"].map(map_genotype_to_class)
    s = s[s["cre_class"].notna() & (s["has_nwb"] == True)].copy()

    ch_probe = channels[["id", "ecephys_probe_id", "ecephys_structure_acronym"]].merge(
        probes[["id", "ecephys_session_id"]],
        left_on="ecephys_probe_id",
        right_on="id",
        suffixes=("_ch", "_probe"),
    )
    ch_probe["is_ctx"] = ch_probe["ecephys_structure_acronym"].map(
        lambda x: is_isocortex_acronym(str(x))
    )
    u_meta = units[["id", "ecephys_channel_id", "quality"]].merge(
        ch_probe[["id_ch", "ecephys_session_id", "is_ctx"]],
        left_on="ecephys_channel_id",
        right_on="id_ch",
        how="left",
    )
    ctx_counts = (
        u_meta[(u_meta["quality"] == "good") & (u_meta["is_ctx"] == True)]
        .groupby("ecephys_session_id")
        .size()
        .rename("good_cortical_units")
    )
    s = s.merge(ctx_counts, left_on="id", right_index=True, how="left")
    s["good_cortical_units"] = s["good_cortical_units"].fillna(0).astype(int)
    s["is_preferred_type"] = (s["session_type"] == prefer_session_type).astype(int)

    s = s.sort_values(
        by=["cre_class", "is_preferred_type", "good_cortical_units", "id"],
        ascending=[True, False, False, True],
    )
    if max_per_genotype is not None:
        s = s.groupby("cre_class", group_keys=False).head(max_per_genotype)
    return s.reset_index(drop=True)


def inventory_allen_vc(cfg: dict[str, Any]) -> dict[str, Any]:
    """Download Allen VC metadata and summarize available + PoC-selected Cre sessions."""
    meta_dir = cfg["paths"]["allen_vc_meta_dir"]
    download_metadata(meta_dir)
    sessions, probes, channels, units = load_metadata_tables(meta_dir)
    all_cre = select_cre_sessions(
        sessions,
        probes,
        channels,
        units,
        max_per_genotype=None,
        prefer_session_type=cfg["poc"]["prefer_session_type"],
    )
    poc_cre = select_cre_sessions(
        sessions,
        probes,
        channels,
        units,
        max_per_genotype=cfg["poc"]["max_sessions_per_genotype"],
        prefer_session_type=cfg["poc"]["prefer_session_type"],
    )
    summary = {
        "total_sessions": int(len(sessions)),
        "cre_sessions_total": int(len(all_cre)),
        "cre_counts_by_class": all_cre["cre_class"].value_counts().to_dict(),
        "unique_cre_specimens": int(all_cre["specimen_id"].nunique()),
        "poc_selected_sessions": poc_cre[
            ["id", "specimen_id", "cre_class", "session_type", "good_cortical_units", "genotype"]
        ].to_dict(orient="records"),
    }
    print("Allen VC Cre summary:", summary["cre_counts_by_class"])
    print(f"PoC selected {len(poc_cre)} sessions.")
    return summary


def download_poc_sessions(cfg: dict[str, Any]) -> list[Path]:
    """Download the selected PoC Allen VC session NWBs (no LFP NWBs)."""
    meta_dir = cfg["paths"]["allen_vc_meta_dir"]
    sessions_dir = Path(cfg["paths"]["allen_vc_sessions_dir"])
    download_metadata(meta_dir)
    sessions, probes, channels, units = load_metadata_tables(meta_dir)
    poc_cre = select_cre_sessions(
        sessions,
        probes,
        channels,
        units,
        max_per_genotype=cfg["poc"]["max_sessions_per_genotype"],
        prefer_session_type=cfg["poc"]["prefer_session_type"],
    )
    downloaded: list[Path] = []
    for _, row in poc_cre.iterrows():
        sid = int(row["id"])
        url = f"{ALLEN_VC_BASE_URL}/session_{sid}/session_{sid}.nwb"
        dest = sessions_dir / f"session_{sid}" / f"session_{sid}.nwb"
        print(
            f"Downloading session {sid} ({row['cre_class']}, {row['good_cortical_units']} ctx units)..."
        )
        stream_download(url, dest, desc=f"session_{sid}.nwb")
        downloaded.append(dest)
    return downloaded


def inspect_nwb_schema(nwb_path: str | Path) -> dict[str, Any]:
    """Inspect /units and /processing/optotagging HDF5 paths, shapes, and attributes."""
    info: dict[str, Any] = {"path": str(nwb_path), "units_keys": {}, "processing_keys": []}
    with h5py.File(nwb_path, "r") as f:
        if "units" in f:
            for k in sorted(f["units"].keys()):
                ds = f["units"][k]
                if isinstance(ds, h5py.Dataset):
                    info["units_keys"][k] = {"shape": ds.shape, "dtype": str(ds.dtype)}
        if "processing" in f:
            def _visit(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    info["processing_keys"].append((name, obj.shape, str(obj.dtype)))
            f["processing"].visititems(_visit)
    return info


def extract_session_cortical_units(
    nwb_path: str | Path,
    session_row: pd.Series,
    channels_df: pd.DataFrame,
    probes_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Extract QC-passing cortical units, optotagging/CCG labels, and features from one NWB."""
    sid = int(session_row["id"])
    specimen_id = int(session_row["specimen_id"])
    cre_class = str(session_row["cre_class"])

    qc_cfg = cfg["allen_qc"]
    wf_cfg = cfg["waveform"]

    ch_lookup = channels_df.set_index("id")
    probe_sr = probes_df.set_index("id")["sampling_rate"].to_dict()

    # Precompute probe-level cortical channel geometry for normalized cortical depth
    probe_depth_maps: dict[int, tuple[np.ndarray, np.ndarray, dict[int, float]]] = {}
    for pid, grp in channels_df.groupby("ecephys_probe_id"):
        g = grp.sort_values("local_index")
        probe_depth_maps[int(pid)] = (
            g["ecephys_structure_acronym"].astype(str).to_numpy(),
            g["probe_vertical_position"].to_numpy(dtype=np.float64),
            dict(zip(g["local_index"].astype(int), g["probe_vertical_position"].astype(np.float64))),
        )

    rows: list[dict[str, Any]] = []
    spike_times_by_unit: dict[int, np.ndarray] = {}
    unit_probes: dict[int, int] = {}

    with h5py.File(nwb_path, "r") as f:
        u_ids = f["units/id"][:]
        u_ch_ids = f["units/peak_channel_id"][:]
        u_qual = np.array(
            [x.decode() if isinstance(x, bytes) else str(x) for x in f["units/quality"][:]]
        )
        u_isi = f["units/isi_violations"][:]
        u_amp_cut = f["units/amplitude_cutoff"][:]
        u_pres = f["units/presence_ratio"][:]
        u_fr = f["units/firing_rate"][:]
        u_snr = f["units/snr"][:] if "snr" in f["units"] else np.full(len(u_ids), np.nan)
        st_idx = f["units/spike_times_index"][:]
        wf_idx = f["units/waveform_mean_index"][:]

        # Optotagging stimulus table
        og = f["processing/optotagging/optogenetic_stimulation"]
        pulse_starts = og["start_time"][:]
        pulse_durs = og["duration"][:]
        pulse_names = og["stimulus_name"][:]
        pulse_levels = og["level"][:]

        # Filter to QC-passing isocortical units
        keep_indices: list[int] = []
        unit_meta_cache: dict[int, dict[str, Any]] = {}

        for i in range(len(u_ids)):
            if u_qual[i] != qc_cfg["quality"]:
                continue
            if u_isi[i] > qc_cfg["max_isi_violations"]:
                continue
            if u_amp_cut[i] > qc_cfg["max_amplitude_cutoff"]:
                continue
            if u_pres[i] < qc_cfg["min_presence_ratio"]:
                continue
            if u_fr[i] < qc_cfg["min_firing_rate_hz"]:
                continue

            ch_id = int(u_ch_ids[i])
            if ch_id not in ch_lookup.index:
                continue
            ch_row = ch_lookup.loc[ch_id]
            acronym = str(ch_row["ecephys_structure_acronym"])
            if not is_isocortex_acronym(acronym):
                continue

            uid = int(u_ids[i])
            probe_id = int(ch_row["ecephys_probe_id"])
            peak_local_idx = int(ch_row["local_index"])
            y_um = float(ch_row["probe_vertical_position"])

            keep_indices.append(i)
            unit_meta_cache[uid] = {
                "unit_id": uid,
                "session_id": sid,
                "specimen_id": specimen_id,
                "probe_id": probe_id,
                "cre_driver": cre_class,
                "structure_acronym": acronym,
                "layer": extract_layer_from_acronym(acronym),
                "is_visual_cortex": bool(is_visual_cortex_acronym(acronym)),
                "peak_channel_local_idx": peak_local_idx,
                "probe_y_um": y_um,
                "snr": float(u_snr[i]),
                "isi_violations": float(u_isi[i]),
                "amplitude_cutoff": float(u_amp_cut[i]),
                "presence_ratio": float(u_pres[i]),
            }

        if not keep_indices:
            return pd.DataFrame()

        # Load spike times & waveforms for kept units
        for i in keep_indices:
            uid = int(u_ids[i])
            s0 = 0 if i == 0 else int(st_idx[i - 1])
            s1 = int(st_idx[i])
            st = f["units/spike_times"][s0:s1].astype(np.float64)
            spike_times_by_unit[uid] = st
            unit_probes[uid] = unit_meta_cache[uid]["probe_id"]

            w0 = 0 if i == 0 else int(wf_idx[i - 1])
            w1 = int(wf_idx[i])
            wf_all_ch = f["units/waveform_mean"][w0:w1]  # (384, 82) in uV
            n_ch_total = wf_all_ch.shape[0]
            peak_idx = unit_meta_cache[uid]["peak_channel_local_idx"]
            probe_id = unit_meta_cache[uid]["probe_id"]
            fs = float(probe_sr.get(probe_id, wf_cfg["sample_rate_hz"]))
            if not np.isfinite(fs) or fs <= 1000.0:
                fs = float(wf_cfg["sample_rate_hz"])

            # Slice 32-channel local neighborhood around peak_idx to match IBL 32-ch window
            ch_lo = max(0, min(max(0, n_ch_total - 32), peak_idx - 16))
            ch_hi = min(n_ch_total, ch_lo + 32)
            wf_32 = wf_all_ch[ch_lo:ch_hi, :].T  # (82, 32)
            local_peak_in_32 = peak_idx - ch_lo

            _, _, y_map = probe_depth_maps[probe_id]
            y_32 = np.array([y_map.get(c, c * 10.0) for c in range(ch_lo, ch_hi)], dtype=np.float64)

            wf_feats = extract_waveform_features(
                wf_32,
                channel_y_um=y_32,
                peak_ch_local_idx=local_peak_in_32,
                fs=fs,
                apply_butterworth=True,
                cutoff_hz=wf_cfg["butterworth_cutoff_hz"],
                butter_order=wf_cfg["butterworth_order"],
                upsample=wf_cfg["upsample_factor"],
                spread_frac=wf_cfg["spread_amplitude_frac"],
                include_raw_comparison=True,
            )
            temp_feats = extract_temporal_features(st)

            row = dict(unit_meta_cache[uid])
            row.update(wf_feats)
            row.update(temp_feats)
            rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Normalized cortical depth per probe
    df["normalized_cortical_depth"] = np.nan
    for probe_id, idx_list in df.groupby("probe_id").groups.items():
        ch_acr, ch_y, _ = probe_depth_maps[int(probe_id)]
        depths = compute_probe_normalized_depth(
            ch_acr,
            ch_y,
            df.loc[idx_list, "probe_y_um"].to_numpy(),
            dorsal_is_larger=True,
        )
        df.loc[idx_list, "normalized_cortical_depth"] = depths

    # Optotagging labels
    opto_res = extract_optotagging_labels(
        spike_times_by_unit,
        pulse_starts,
        pulse_durs,
        cre_class=cre_class,
        pulse_names=pulse_names,
        pulse_levels=pulse_levels,
        cfg_opto=cfg["optotagging"],
    )

    # Short-latency pairwise CCGs within each probe
    ccg_res = analyze_session_ccgs(
        spike_times_by_unit,
        unit_groups=unit_probes,
        cfg_ccg=cfg["ccg"],
    )

    opto_df = pd.DataFrame.from_dict(opto_res, orient="index")
    ccg_df = pd.DataFrame.from_dict(ccg_res, orient="index")
    df = df.set_index("unit_id").join(opto_df).join(ccg_df).reset_index()

    # Assign unified ground-truth label:
    # Optotagged interneurons take priority ONLY when not contradicted by EXC_CCG;
    # CCG putative excitatory units fill EXC when not optotagged;
    # remaining units (and opto+EXC_CCG Cre-leakage conflicts) stay UNLABELED.
    def _resolve_gt(r: pd.Series) -> str:
        if r["is_optotagged"] and r["ccg_label"] != "EXC_CCG":
            return str(r["opto_label"])
        if r["ccg_label"] == "EXC_CCG" and not r["is_optotagged"]:
            return "EXC"
        return "UNLABELED"

    df["ground_truth_label"] = df.apply(_resolve_gt, axis=1)
    return df


def run_allen_extraction(cfg: dict[str, Any]) -> Path:
    """Run feature + label extraction across all downloaded PoC Allen VC sessions."""
    meta_dir = cfg["paths"]["allen_vc_meta_dir"]
    sessions_dir = Path(cfg["paths"]["allen_vc_sessions_dir"])
    derived_dir = Path(cfg["paths"]["derived_dir"])
    derived_dir.mkdir(parents=True, exist_ok=True)

    sessions, probes, channels, units = load_metadata_tables(meta_dir)
    poc_cre = select_cre_sessions(
        sessions,
        probes,
        channels,
        units,
        max_per_genotype=cfg["poc"]["max_sessions_per_genotype"],
        prefer_session_type=cfg["poc"]["prefer_session_type"],
    )

    dfs: list[pd.DataFrame] = []
    for _, s_row in poc_cre.iterrows():
        sid = int(s_row["id"])
        nwb_path = sessions_dir / f"session_{sid}" / f"session_{sid}.nwb"
        if not nwb_path.exists():
            raise FileNotFoundError(f"Missing NWB {nwb_path}; run download-poc first.")
        print(f"Extracting Allen session {sid} ({s_row['cre_class']})...")
        df_s = extract_session_cortical_units(nwb_path, s_row, channels, probes, cfg)
        print(
            f"  -> {len(df_s)} good cortical units | labels: "
            f"{df_s['ground_truth_label'].value_counts().to_dict() if not df_s.empty else {}}"
        )
        dfs.append(df_s)

    full_df = pd.concat(dfs, ignore_index=True)
    fname = cfg["paths"].get("allen_features_file", "allen_poc_features.parquet")
    out_path = derived_dir / fname
    full_df.to_parquet(out_path, index=False)
    print(f"Saved {len(full_df)} Allen units to {out_path}")
    print("Overall label counts:", full_df["ground_truth_label"].value_counts().to_dict())
    return out_path


def refresh_allen_vc_optotagging(cfg: dict[str, Any]) -> Path:
    """Fast-refresh optotagging columns in VC parquet using updated latency/reliability gates."""
    meta_dir = cfg["paths"]["allen_vc_meta_dir"]
    sessions_dir = Path(cfg["paths"]["allen_vc_sessions_dir"])
    derived_dir = Path(cfg["paths"]["derived_dir"])
    in_fname = cfg["paths"].get("allen_vc_raw_features_file", "allen_vc28_features.parquet")
    out_fname = cfg["paths"].get("allen_features_file", "allen_vc28_shortlat_features.parquet")

    df = pd.read_parquet(derived_dir / in_fname)
    sessions, _, _, _ = load_metadata_tables(meta_dir)
    sess_meta = sessions.set_index("id")[["session_type", "specimen_id"]].to_dict(orient="index")

    updated_opto: dict[int, dict[str, Any]] = {}
    for sid, grp in df.groupby("session_id"):
        sid_int = int(sid)
        nwb_path = sessions_dir / f"session_{sid_int}" / f"session_{sid_int}.nwb"
        cre_class = str(grp["cre_driver"].iloc[0])
        target_uids = set(grp["unit_id"].astype(int).tolist())
        spike_times_by_unit: dict[int, np.ndarray] = {}

        with h5py.File(nwb_path, "r") as f:
            u_ids = f["units/id"][:]
            st_idx = f["units/spike_times_index"][:]
            og = f["processing/optotagging/optogenetic_stimulation"]
            pulse_starts = og["start_time"][:]
            pulse_durs = og["duration"][:]
            pulse_names = og["stimulus_name"][:]
            pulse_levels = og["level"][:]

            for i, uid_raw in enumerate(u_ids):
                uid = int(uid_raw)
                if uid in target_uids:
                    s0 = 0 if i == 0 else int(st_idx[i - 1])
                    spike_times_by_unit[uid] = f["units/spike_times"][s0 : int(st_idx[i])].astype(
                        np.float64
                    )

        res = extract_optotagging_labels(
            spike_times_by_unit,
            pulse_starts,
            pulse_durs,
            cre_class=cre_class,
            pulse_names=pulse_names,
            pulse_levels=pulse_levels,
            cfg_opto=cfg["optotagging"],
        )
        updated_opto.update(res)

    opto_df = pd.DataFrame.from_dict(updated_opto, orient="index")
    for col in opto_df.columns:
        df[col] = df["unit_id"].map(opto_df[col])

    df["session_type"] = df["session_id"].map(lambda s: sess_meta.get(int(s), {}).get("session_type", "unknown"))
    df["dataset"] = "allen_vc"
    df["mouse_group_id"] = "vc_" + df["specimen_id"].astype(str)

    # Re-resolve ground_truth_label with EXC_CCG conflict rejection
    df["ground_truth_label"] = np.where(
        (df["is_optotagged"] == True) & (df["ccg_label"] != "EXC_CCG"),
        df["opto_label"],
        np.where(
            (df["ccg_label"] == "EXC_CCG") & (df["is_optotagged"] == False),
            "EXC",
            "UNLABELED",
        ),
    )

    out_path = derived_dir / out_fname
    df.to_parquet(out_path, index=False)
    print(f"Refreshed {len(df)} VC units -> {out_path}")
    print("VC short-latency label counts:", df["ground_truth_label"].value_counts().to_dict())

    # Audit brain_observatory_1.1 vs functional_connectivity cleanliness
    cur = df[(df["wf_is_positive_spike"] == 0.0) & (df["amplitude_cutoff"].fillna(0.0) <= float(cfg["allen_qc"]["max_amplitude_cutoff"]))]
    for drv in ["PV", "SST", "VIP"]:
        sub = cur[cur["ground_truth_label"] == drv]
        print(f"Audit VC {drv} (n={len(sub)}):")
        for stype, g in sub.groupby("session_type"):
            print(
                f"  {stype:24s}: n={len(g):3d} ({g['session_id'].nunique()} sess) | "
                f"dur_med={g['wf_duration_ms'].median():.3f} | dur>0.40={(g['wf_duration_ms']>0.40).sum()} | "
                f"lat_med={g['opto_first_spike_latency_ms'].median():.2f}ms"
            )
    return out_path
