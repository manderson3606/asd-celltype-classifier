"""Allen Visual Behavior – Neuropixels (v0.5.0+) loader & feature extractor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from asd_celltype.data.allen_vc import stream_download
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

VB_MANIFEST_URL = (
    "https://visual-behavior-neuropixels-data.s3.us-west-2.amazonaws.com"
    "/visual-behavior-neuropixels/manifests/visual-behavior-neuropixels_project_manifest_v0.5.0.json"
)

VB_GENOTYPE_MAP = {
    "Sst-IRES-Cre": "SST",
    "Vip-IRES-Cre": "VIP",
}


def map_vb_genotype(genotype: str) -> str | None:
    if not isinstance(genotype, str):
        return None
    for prefix, label in VB_GENOTYPE_MAP.items():
        if prefix in genotype:
            return label
    return None


def _versioned_url(entry: dict[str, Any]) -> str:
    url = str(entry["url"])
    vid = entry.get("version_id")
    if vid:
        return f"{url}?versionId={vid}"
    return url


def ensure_vb_manifest_and_metadata(vb_dir: str | Path) -> tuple[dict[str, Any], Path]:
    """Download v0.5.0 manifest and versioned metadata CSVs into vb_dir/metadata."""
    vb_path = Path(vb_dir)
    meta_dir = vb_path / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = meta_dir / "visual-behavior-neuropixels_project_manifest_v0.5.0.json"
    stream_download(VB_MANIFEST_URL, manifest_path, desc="vb/manifest_v0.5.0.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for key in ("ecephys_sessions", "probes", "channels", "units"):
        entry = manifest["metadata_files"][key]
        url = _versioned_url(entry)
        stream_download(url, meta_dir / f"{key}.csv", desc=f"vb/{key}.csv")
    return manifest, meta_dir


def load_vb_metadata_tables(
    meta_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    m = Path(meta_dir)
    sessions = pd.read_csv(m / "ecephys_sessions.csv")
    probes = pd.read_csv(m / "probes.csv")
    channels = pd.read_csv(m / "channels.csv")
    units = pd.read_csv(m / "units.csv")
    return sessions, probes, channels, units


def select_vb_sessions(
    sessions: pd.DataFrame,
    probes: pd.DataFrame,
    channels: pd.DataFrame,
    units: pd.DataFrame,
    max_mice_per_genotype: int | None = None,
) -> pd.DataFrame:
    """Select 1 clean session per unique SST/VIP mouse (prioritizing Familiar + high ctx unit count)."""
    s = sessions.copy()
    s["cre_class"] = s["genotype"].map(map_vb_genotype)
    clean_hist = s["abnormal_histology"].isna() | (s["abnormal_histology"].astype(str).isin(["", "nan", "None"]))
    clean_act = s["abnormal_activity"].isna() | (s["abnormal_activity"].astype(str).isin(["", "nan", "None"]))
    s = s[s["cre_class"].notna() & clean_hist & clean_act].copy()

    ch_probe = channels[["ecephys_channel_id", "ecephys_probe_id", "structure_acronym"]].merge(
        probes[["ecephys_probe_id", "ecephys_session_id"]],
        on="ecephys_probe_id",
        how="left",
    )
    ch_probe["is_ctx"] = ch_probe["structure_acronym"].map(lambda x: is_isocortex_acronym(str(x)))
    u_meta = units[["unit_id", "ecephys_channel_id", "quality"]].merge(
        ch_probe[["ecephys_channel_id", "ecephys_session_id", "is_ctx"]],
        on="ecephys_channel_id",
        how="left",
    )
    ctx_counts = (
        u_meta[(u_meta["quality"] == "good") & (u_meta["is_ctx"] == True)]
        .groupby("ecephys_session_id")
        .size()
        .rename("good_cortical_units")
    )
    s = s.merge(ctx_counts, left_on="ecephys_session_id", right_index=True, how="left")
    s["good_cortical_units"] = s["good_cortical_units"].fillna(0).astype(int)
    s["is_familiar"] = (s["experience_level"].astype(str) == "Familiar").astype(int)

    # Pick best 1 session per unique mouse_id
    s = s.sort_values(
        by=["cre_class", "is_familiar", "good_cortical_units", "ecephys_session_id"],
        ascending=[True, False, False, True],
    )
    s = s.groupby(["cre_class", "mouse_id"], group_keys=False).head(1)
    s = s.sort_values(
        by=["cre_class", "good_cortical_units", "ecephys_session_id"],
        ascending=[True, False, True],
    )
    if max_mice_per_genotype is not None:
        s = s.groupby("cre_class", group_keys=False).head(max_mice_per_genotype)
    return s.reset_index(drop=True)


def build_vb_nwb_url_map(manifest: dict[str, Any]) -> dict[int, str]:
    """Map ecephys_session_id -> v0.5.0 versioned session NWB URL."""
    url_map: dict[int, str] = {}
    for entry in manifest["data_files"].values():
        u = str(entry["url"])
        fname = u.split("/")[-1]
        if fname.startswith("ecephys_session_") and fname.endswith(".nwb"):
            sid = int(fname.replace("ecephys_session_", "").replace(".nwb", ""))
            url_map[sid] = _versioned_url(entry)
    return url_map


def inspect_vb_nwb_schema(nwb_path: str | Path) -> dict[str, Any]:
    """Inspect units, processing/optotagging, and intervals in a Visual Behavior NWB."""
    info: dict[str, Any] = {
        "path": str(nwb_path),
        "units_keys": {},
        "processing_keys": [],
        "intervals_keys": [],
    }
    with h5py.File(nwb_path, "r") as f:
        if "units" in f:
            for k in sorted(f["units"].keys()):
                ds = f["units"][k]
                if isinstance(ds, h5py.Dataset):
                    info["units_keys"][k] = {"shape": ds.shape, "dtype": str(ds.dtype)}
        if "processing" in f:
            def _vproc(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    info["processing_keys"].append((name, obj.shape, str(obj.dtype)))
            f["processing"].visititems(_vproc)
        if "intervals" in f:
            def _vint(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    info["intervals_keys"].append((name, obj.shape, str(obj.dtype)))
            f["intervals"].visititems(_vint)
    return info


def download_vb_sessions(cfg: dict[str, Any]) -> list[Path]:
    """Download selected Visual Behavior v0.5.0 session NWBs (no LFP NWBs)."""
    vb_dir = Path(cfg["paths"]["allen_vb_dir"])
    manifest, meta_dir = ensure_vb_manifest_and_metadata(vb_dir)
    sessions, probes, channels, units = load_vb_metadata_tables(meta_dir)
    max_mice = cfg["poc"].get("max_vb_mice_per_genotype")
    selected = select_vb_sessions(
        sessions, probes, channels, units, max_mice_per_genotype=max_mice
    )
    url_map = build_vb_nwb_url_map(manifest)

    downloaded: list[Path] = []
    for _, row in selected.iterrows():
        sid = int(row["ecephys_session_id"])
        if sid not in url_map:
            print(f"[WARN] VB session {sid} missing from v0.5.0 manifest; skipping.")
            continue
        dest = vb_dir / "sessions" / f"ecephys_session_{sid}.nwb"
        print(
            f"Downloading VB {sid} (mouse {row['mouse_id']}, {row['cre_class']}, "
            f"{row['good_cortical_units']} ctx units)..."
        )
        stream_download(url_map[sid], dest, desc=f"vb_{sid}.nwb")
        downloaded.append(dest)
    return downloaded


def _extract_active_passive_windows(
    f: h5py.File,
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Find active behavioral block and passive replay block timestamps from NWB intervals."""
    if "intervals" not in f:
        return None, None
    for key in sorted(f["intervals"].keys()):
        if "Natural_Images" in key:
            grp = f["intervals"][key]
            if "active" in grp and "start_time" in grp and "stop_time" in grp:
                act = grp["active"][:].astype(bool)
                st = grp["start_time"][:]
                en = grp["stop_time"][:]
                act_win = (float(st[act].min()), float(en[act].max())) if np.any(act) else None
                pas_win = (float(st[~act].min()), float(en[~act].max())) if np.any(~act) else None
                return act_win, pas_win
    return None, None


def extract_vb_session_cortical_units(
    nwb_path: str | Path,
    session_row: pd.Series,
    channels_df: pd.DataFrame,
    probes_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Extract cortical units, waveforms, full/active/passive temporal features, opto & CCGs."""
    sid = int(session_row["ecephys_session_id"])
    mouse_id = str(session_row["mouse_id"])
    cre_class = str(session_row["cre_class"])

    qc_cfg = cfg["allen_qc"]
    wf_cfg = cfg["waveform"]

    ch_lookup = channels_df.set_index("ecephys_channel_id")
    probe_sr = probes_df.set_index("ecephys_probe_id")["sampling_rate"].to_dict()

    probe_depth_maps: dict[int, tuple[np.ndarray, np.ndarray, dict[int, float]]] = {}
    for pid, grp in channels_df.groupby("ecephys_probe_id"):
        g = grp.sort_values("probe_channel_number")
        probe_depth_maps[int(pid)] = (
            g["structure_acronym"].astype(str).to_numpy(),
            g["probe_vertical_position"].to_numpy(dtype=np.float64),
            dict(
                zip(
                    g["probe_channel_number"].astype(int),
                    g["probe_vertical_position"].astype(np.float64),
                )
            ),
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

        act_win, pas_win = _extract_active_passive_windows(f)

        og = f["processing/optotagging/optogenetic_stimulation"]
        pulse_starts = og["start_time"][:]
        pulse_durs = og["duration"][:]
        pulse_names = og["stimulus_name"][:]
        pulse_levels = og["level"][:]

        keep_indices: list[int] = []
        unit_meta_cache: dict[int, dict[str, Any]] = {}

        for i in range(len(u_ids)):
            if u_qual[i] != qc_cfg["quality"]:
                continue
            if u_isi[i] > qc_cfg["max_isi_violations"]:
                continue
            if np.isfinite(u_amp_cut[i]) and u_amp_cut[i] > qc_cfg["max_amplitude_cutoff"]:
                continue
            if u_pres[i] < qc_cfg["min_presence_ratio"]:
                continue
            if u_fr[i] < qc_cfg["min_firing_rate_hz"]:
                continue

            ch_id = int(u_ch_ids[i])
            if ch_id not in ch_lookup.index:
                continue
            ch_row = ch_lookup.loc[ch_id]
            acronym = str(ch_row["structure_acronym"])
            if not is_isocortex_acronym(acronym):
                continue

            uid = int(u_ids[i])
            probe_id = int(ch_row["ecephys_probe_id"])
            peak_local_idx = int(ch_row["probe_channel_number"])
            y_um = float(ch_row["probe_vertical_position"])

            keep_indices.append(i)
            unit_meta_cache[uid] = {
                "unit_id": uid,
                "session_id": sid,
                "specimen_id": mouse_id,
                "mouse_group_id": f"vb_{mouse_id}",
                "dataset": "allen_vb",
                "session_type": str(session_row.get("experience_level", "unknown")),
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

        for i in keep_indices:
            uid = int(u_ids[i])
            s0 = 0 if i == 0 else int(st_idx[i - 1])
            s1 = int(st_idx[i])
            st = np.sort(f["units/spike_times"][s0:s1].astype(np.float64))
            spike_times_by_unit[uid] = st
            unit_probes[uid] = unit_meta_cache[uid]["probe_id"]

            w0 = 0 if i == 0 else int(wf_idx[i - 1])
            w1 = int(wf_idx[i])
            wf_all_ch = f["units/waveform_mean"][w0:w1]
            n_ch_total = wf_all_ch.shape[0]
            peak_idx = unit_meta_cache[uid]["peak_channel_local_idx"]
            probe_id = unit_meta_cache[uid]["probe_id"]
            fs = float(probe_sr.get(probe_id, wf_cfg["sample_rate_hz"]))
            if not np.isfinite(fs) or fs <= 1000.0:
                fs = float(wf_cfg["sample_rate_hz"])

            ch_lo = max(0, min(max(0, n_ch_total - 32), peak_idx - 16))
            ch_hi = min(n_ch_total, ch_lo + 32)
            wf_32 = wf_all_ch[ch_lo:ch_hi, :].T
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

            temp_full = extract_temporal_features(st)

            # Paired active-task and passive-replay temporal features (Guardrail #1)
            if act_win is not None:
                a0 = np.searchsorted(st, act_win[0], side="left")
                a1 = np.searchsorted(st, act_win[1], side="right")
                t_act = extract_temporal_features(st[a0:a1], session_duration_s=act_win[1] - act_win[0])
            else:
                t_act = dict(temp_full)
            if pas_win is not None:
                p0 = np.searchsorted(st, pas_win[0], side="left")
                p1 = np.searchsorted(st, pas_win[1], side="right")
                t_pas = extract_temporal_features(st[p0:p1], session_duration_s=pas_win[1] - pas_win[0])
            else:
                t_pas = dict(temp_full)

            row = dict(unit_meta_cache[uid])
            row.update(wf_feats)
            row.update(temp_full)
            for k, v in t_act.items():
                row[f"act_{k}"] = v
            for k, v in t_pas.items():
                row[f"pas_{k}"] = v
            rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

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

    opto_res = extract_optotagging_labels(
        spike_times_by_unit,
        pulse_starts,
        pulse_durs,
        cre_class=cre_class,
        pulse_names=pulse_names,
        pulse_levels=pulse_levels,
        cfg_opto=cfg["optotagging"],
    )
    ccg_res = analyze_session_ccgs(
        spike_times_by_unit,
        unit_groups=unit_probes,
        cfg_ccg=cfg["ccg"],
    )

    opto_df = pd.DataFrame.from_dict(opto_res, orient="index")
    ccg_df = pd.DataFrame.from_dict(ccg_res, orient="index")
    df = df.set_index("unit_id").join(opto_df).join(ccg_df).reset_index()

    df["ground_truth_label"] = np.where(
        (df["is_optotagged"] == True) & (df["ccg_label"] != "EXC_CCG"),
        df["opto_label"],
        np.where(
            (df["ccg_label"] == "EXC_CCG") & (df["is_optotagged"] == False),
            "EXC",
            "UNLABELED",
        ),
    )
    return df


def run_vb_extraction(cfg: dict[str, Any]) -> Path:
    """Extract all selected Visual Behavior v0.5.0 sessions to allen_vb_features.parquet."""
    vb_dir = Path(cfg["paths"]["allen_vb_dir"])
    derived_dir = Path(cfg["paths"]["derived_dir"])
    derived_dir.mkdir(parents=True, exist_ok=True)

    _, meta_dir = ensure_vb_manifest_and_metadata(vb_dir)
    sessions, probes, channels, units = load_vb_metadata_tables(meta_dir)
    selected = select_vb_sessions(
        sessions,
        probes,
        channels,
        units,
        max_mice_per_genotype=cfg["poc"].get("max_vb_mice_per_genotype"),
    )

    dfs: list[pd.DataFrame] = []
    for _, s_row in selected.iterrows():
        sid = int(s_row["ecephys_session_id"])
        nwb_path = vb_dir / "sessions" / f"ecephys_session_{sid}.nwb"
        if not nwb_path.exists():
            print(f"[WARN] Missing VB NWB {nwb_path}; skipping.")
            continue
        print(f"Extracting Allen VB session {sid} (mouse {s_row['mouse_id']}, {s_row['cre_class']})...")
        df_s = extract_vb_session_cortical_units(nwb_path, s_row, channels, probes, cfg)
        print(
            f"  -> {len(df_s)} good cortical units | labels: "
            f"{df_s['ground_truth_label'].value_counts().to_dict() if not df_s.empty else {}}"
        )
        dfs.append(df_s)

    full_df = pd.concat(dfs, ignore_index=True)
    fname = cfg["paths"].get("allen_vb_features_file", "allen_vb_features.parquet")
    out_path = derived_dir / fname
    full_df.to_parquet(out_path, index=False)
    print(f"Saved {len(full_df)} Allen VB units to {out_path}")
    print("VB overall label counts:", full_df["ground_truth_label"].value_counts().to_dict())
    return out_path
