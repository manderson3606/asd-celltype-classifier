"""Export, verification, and cross-lab inference for the frozen Allen->IBL classifier.

Bundles the three validated WT-trained components from Stage 2.4a/2.4b into a
self-contained directory (and optional `.tar.gz` archive) with SHA-256 manifest:
  1. `nemo_pretrained.pt`   : WT-only NEMO contrastive waveform + 3D ACG encoders
  2. `inlp_projection.npz`  : Linear INLP k=4 domain-debiasing matrices
  3. `stacked_heads.joblib` : Frozen `mm_raw` (multimodal) & `wf_raw` (morphology-only) heads
  4. `manifest.json`        : Schema metadata, feature specs, checksums, and scope notes
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch

from asd_celltype.features.nemo_tensors import (
    canonicalize_2d_waveform_patch,
    compute_full_3d_acg_tensor,
    format_acg_channels,
)
from asd_celltype.features.temporal import extract_temporal_features
from asd_celltype.features.waveform import extract_waveform_features
from asd_celltype.models.baseline_lgbm import CLASSES
from asd_celltype.models.inlp import INLPProjection
from asd_celltype.models.nemo_contrastive import NEMOContrastiveModel
from asd_celltype.models.nemo_heads import StackedNEMOEnsemble

ARTIFACT_SCHEMA_VERSION = "1.0.0"
ARTIFACT_SUBPROCESS_ENV = "ASD_CELLTYPE_ARTIFACT"

ARTIFACT_COMPONENT_FILES = (
    "nemo_pretrained.pt",
    "inlp_projection.npz",
    "stacked_heads.joblib",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_scale_factor(wf: np.ndarray, wf_units: str) -> float:
    mode = wf_units.lower().strip()
    if mode == "uv":
        return 1.0
    if mode == "v":
        return 1e6
    if mode == "auto":
        arr = np.asarray(wf, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return 1.0
        q999 = float(np.percentile(np.abs(finite), 99.9))
        # Extracellular spikes in Volts are << 0.05 V (50,000 uV); in uV they are > 1 uV
        return 1e6 if q999 < 0.05 else 1.0
    raise ValueError(f"Unsupported wf_units={wf_units!r}; expected 'auto', 'uv', or 'v'")


def _identify_dropped_top_channels_local(
    ch_xy: np.ndarray,
    ch_raw_ind: np.ndarray | None,
    drop_top_n: int = 15,
    total_probe_channels: int = 384,
) -> set[int]:
    if drop_top_n <= 0:
        return set()
    y = np.asarray(ch_xy[:, 1], dtype=np.float64)
    top_by_y = set(np.argsort(y)[-drop_top_n:].astype(int).tolist())
    if ch_raw_ind is not None and len(ch_raw_ind) == len(ch_xy):
        raw = np.asarray(ch_raw_ind, dtype=int)
        top_by_raw = set(np.where(raw >= (total_probe_channels - drop_top_n))[0].tolist())
        return top_by_y | top_by_raw
    return top_by_y


def export_frozen_artifact(
    output_dir: str | Path,
    nemo_ckpt_path: str | Path,
    inlp_path: str | Path,
    locked_models_path: str | Path,
    *,
    create_tarball: bool = True,
    tarball_path: str | Path | None = None,
    overwrite: bool = True,
) -> dict[str, Path]:
    """Export the frozen Allen->IBL inference bundle and optional `.tar.gz` archive."""
    out_dir = Path(output_dir).expanduser().resolve()
    nemo_src = Path(nemo_ckpt_path).expanduser().resolve()
    inlp_src = Path(inlp_path).expanduser().resolve()
    heads_src = Path(locked_models_path).expanduser().resolve()

    for p in (nemo_src, inlp_src, heads_src):
        if not p.exists():
            raise FileNotFoundError(f"Required source artifact component missing: {p}")

    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"Output directory already exists (set overwrite=True): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validate loadability & inspect component metadata before bundling
    ckpt = torch.load(nemo_src, map_location="cpu", weights_only=False)
    for req_k in ("model_state_dict", "emb_dim", "amp_mean", "amp_std"):
        if req_k not in ckpt:
            raise KeyError(f"{nemo_src} missing expected key {req_k!r}")
    inlp_npz = np.load(inlp_src)
    for req_k in ("n_iters", "wf_mean", "wf_std", "wf_q", "acg_mean", "acg_std", "acg_q"):
        if req_k not in inlp_npz.files:
            raise KeyError(f"{inlp_src} missing expected key {req_k!r}")
    bundle = joblib.load(heads_src)
    for req_k in ("mm_raw", "wf_raw", "wf_cols", "acg_cols"):
        if req_k not in bundle:
            raise KeyError(f"{heads_src} missing expected key {req_k!r}")

    nemo_dst = out_dir / "nemo_pretrained.pt"
    inlp_dst = out_dir / "inlp_projection.npz"
    heads_dst = out_dir / "stacked_heads.joblib"

    shutil.copy2(nemo_src, nemo_dst)
    shutil.copy2(inlp_src, inlp_dst)
    # Re-dump stacked_heads cleanly so the frozen bundle stores only the inference heads
    heads_payload = {
        "mm_raw": bundle["mm_raw"],
        "wf_raw": bundle["wf_raw"],
        "wf_cols": list(bundle["wf_cols"]),
        "acg_cols": list(bundle["acg_cols"]),
        "n_allen_labeled": int(bundle.get("n_allen_labeled", 0)),
    }
    joblib.dump(heads_payload, heads_dst, compress=3)

    mm_raw: StackedNEMOEnsemble = heads_payload["mm_raw"]
    wf_raw: StackedNEMOEnsemble = heads_payload["wf_raw"]
    nemo_cfg = dict(ckpt.get("nemo_cfg", {}))

    try:
        import lightgbm as lgb

        lgb_ver = str(lgb.__version__)
    except Exception:
        lgb_ver = "unknown"

    files_meta = {}
    for fname in ARTIFACT_COMPONENT_FILES:
        fpath = out_dir / fname
        files_meta[fname] = {
            "sha256": _sha256_file(fpath),
            "bytes": int(fpath.stat().st_size),
        }

    manifest = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "artifact_name": out_dir.name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "classes": list(CLASSES),
        "models": {
            "primary": "mm_raw",
            "waveform_only_control": "wf_raw",
            "mm_raw_tabular_cols": list(mm_raw.tabular_cols),
            "wf_raw_tabular_cols": list(wf_raw.tabular_cols),
            "wf_emb_cols": list(heads_payload["wf_cols"]),
            "acg_emb_cols": list(heads_payload["acg_cols"]),
            "n_allen_labeled_units": heads_payload["n_allen_labeled"],
        },
        "nemo": {
            "emb_dim": int(ckpt["emb_dim"]),
            "amp_mean": float(ckpt["amp_mean"]),
            "amp_std": float(ckpt["amp_std"]),
            "n_vert_rows": int(nemo_cfg.get("n_vert_rows", 11)),
            "n_time_samples": int(nemo_cfg.get("n_time_samples", 61)),
            "n_rate_bins": int(nemo_cfg.get("n_rate_bins", 10)),
            "n_lag_bins": int(nemo_cfg.get("n_lag_bins", 40)),
        },
        "inlp": {
            "n_iters": int(inlp_npz["n_iters"][0]),
            "wf_n_dirs": int(inlp_npz["wf_q"].shape[1]),
            "acg_n_dirs": int(inlp_npz["acg_q"].shape[1]),
        },
        "preprocessing": {
            "default_sample_rate_hz": 30000.0,
            "reference_highpass": "300 Hz causal 1st-order Butterworth (IBL standard)",
            "cutoff_hz": 300.0,
            "butter_order": 1,
            "upsample_factor": 4,
            "spread_amplitude_frac": 0.12,
            "negative_spike_only": True,
            "min_spikes": 10,
            "min_firing_rate_hz": 0.1,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "scipy": str(scipy.__version__),
            "scikit_learn": str(sklearn.__version__),
            "lightgbm": lgb_ver,
            "joblib": str(joblib.__version__),
        },
        "files": files_meta,
        "scientific_scope": (
            "Trained on WT Allen Visual Coding + Visual Behavior v0.5.0 optotagged & CCG-verified "
            "cortical units (EXC/PV/SST/VIP), pretraining-aligned across Allen & IBL WT cortex with "
            "INLP k=4 debiasing, and validated by independent monosynaptic CCGs across WT visual "
            "(OR=9.8-11.6), WT frontal (OR=15.45), and Fmr1/Cntnap2/Shank3B mice (OR=10.5-20.5). "
            "No-depth models generalize across granular visual and agranular frontal cortex; "
            "use wf_raw alongside mm_raw to verify immunity to firing-rate circularity."
        ),
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    outputs: dict[str, Path] = {
        "artifact_dir": out_dir,
        "manifest": manifest_path,
        "nemo_pretrained": nemo_dst,
        "inlp_projection": inlp_dst,
        "stacked_heads": heads_dst,
    }

    if create_tarball:
        tar_dst = (
            Path(tarball_path).expanduser().resolve()
            if tarball_path is not None
            else out_dir.with_suffix(".tar.gz")
        )
        tar_dst.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_dst, "w:gz") as tf:
            for fname in ("manifest.json",) + ARTIFACT_COMPONENT_FILES:
                tf.add(out_dir / fname, arcname=f"{out_dir.name}/{fname}")
        outputs["tarball"] = tar_dst

    return outputs


def _extract_tarball_artifact(tar_path: Path) -> Path:
    stat = tar_path.stat()
    cache_key = hashlib.sha256(f"{tar_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:16]
    extract_root = Path(tempfile.gettempdir()) / f"asd_celltype_artifact_{cache_key}"
    manifest_direct = extract_root / "manifest.json"

    if not extract_root.exists():
        tmp_dir = Path(tempfile.mkdtemp(prefix="asd_celltype_unpack_"))
        try:
            with tarfile.open(tar_path, "r:gz") as tf:
                # Reject path traversal entries
                for member in tf.getmembers():
                    member_path = (tmp_dir / member.name).resolve()
                    if not str(member_path).startswith(str(tmp_dir.resolve())):
                        raise ValueError(f"Unsafe archive member path: {member.name}")
                tf.extractall(tmp_dir)
            if extract_root.exists():
                shutil.rmtree(extract_root, ignore_errors=True)
            shutil.move(str(tmp_dir), str(extract_root))
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    if manifest_direct.exists():
        return extract_root
    nested = [p.parent for p in extract_root.glob("*/manifest.json")]
    if nested:
        return nested[0]
    raise FileNotFoundError(f"No manifest.json found inside artifact archive: {tar_path}")


def verify_artifact_manifest(artifact_dir: Path, manifest: dict[str, Any]) -> None:
    """Verify SHA-256 checksums of all bundled model files against manifest.json."""
    files_meta = manifest.get("files", {})
    for fname in ARTIFACT_COMPONENT_FILES:
        fpath = artifact_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Artifact component missing: {fpath}")
        expected = files_meta.get(fname, {}).get("sha256")
        if expected:
            actual = _sha256_file(fpath)
            if actual != expected:
                raise ValueError(
                    f"Checksum mismatch for {fpath}: expected {expected[:12]}..., got {actual[:12]}..."
                )


class FrozenCellTypeClassifier:
    """Self-contained frozen Allen->IBL NEMO+INLP cell-type inference engine."""

    def __init__(
        self,
        artifact_dir: Path,
        manifest: dict[str, Any],
        nemo_model: NEMOContrastiveModel,
        proj_wf: INLPProjection,
        proj_acg: INLPProjection,
        mm_raw: StackedNEMOEnsemble,
        wf_raw: StackedNEMOEnsemble,
        wf_cols: list[str],
        acg_cols: list[str],
    ) -> None:
        self.artifact_dir = artifact_dir
        self.manifest = manifest
        self.nemo_model = nemo_model
        self.proj_wf = proj_wf
        self.proj_acg = proj_acg
        self.mm_raw = mm_raw
        self.wf_raw = wf_raw
        self.wf_cols = list(wf_cols)
        self.acg_cols = list(acg_cols)

        nemo_meta = manifest["nemo"]
        self.amp_mean = float(nemo_meta["amp_mean"])
        self.amp_std = max(float(nemo_meta["amp_std"]), 1e-6)
        self.n_vert_rows = int(nemo_meta.get("n_vert_rows", 11))
        self.n_time_samples = int(nemo_meta.get("n_time_samples", 61))
        self.n_rate_bins = int(nemo_meta.get("n_rate_bins", 10))
        self.classes = list(manifest.get("classes", CLASSES))

    @classmethod
    def from_artifact(
        cls,
        artifact_path: str | Path,
        *,
        verify_checksums: bool = True,
        num_threads: int = 4,
    ) -> "FrozenCellTypeClassifier":
        """Load frozen WT weights, INLP matrices, and stacked heads from a dir or `.tar.gz`."""
        p = Path(artifact_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Frozen artifact not found: {p}")

        if p.is_file():
            artifact_dir = _extract_tarball_artifact(p)
        else:
            artifact_dir = p

        manifest_path = artifact_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"manifest.json not found in {artifact_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if verify_checksums:
            verify_artifact_manifest(artifact_dir, manifest)

        torch.set_num_threads(max(1, int(num_threads)))
        ckpt = torch.load(artifact_dir / "nemo_pretrained.pt", map_location="cpu", weights_only=False)
        nemo_model = NEMOContrastiveModel(emb_dim=int(ckpt["emb_dim"]))
        nemo_model.load_state_dict(ckpt["model_state_dict"])
        nemo_model.eval()

        inlp_npz = np.load(artifact_dir / "inlp_projection.npz")
        n_it = int(inlp_npz["n_iters"][0])
        proj_wf = INLPProjection(inlp_npz["wf_mean"], inlp_npz["wf_std"], inlp_npz["wf_q"], n_it)
        proj_acg = INLPProjection(inlp_npz["acg_mean"], inlp_npz["acg_std"], inlp_npz["acg_q"], n_it)

        heads = joblib.load(artifact_dir / "stacked_heads.joblib")
        return cls(
            artifact_dir=artifact_dir,
            manifest=manifest,
            nemo_model=nemo_model,
            proj_wf=proj_wf,
            proj_acg=proj_acg,
            mm_raw=heads["mm_raw"],
            wf_raw=heads["wf_raw"],
            wf_cols=heads["wf_cols"],
            acg_cols=heads["acg_cols"],
        )

    def predict_unit_records(
        self,
        unit_records: list[dict[str, Any]],
        *,
        sample_rate_hz: float = 30000.0,
        apply_butterworth: bool = False,
        session_duration_s: float | None = None,
        min_spikes: int = 10,
        min_firing_rate_hz: float = 0.1,
        exclude_positive_spikes: bool = True,
        high_conf_threshold: float = 0.70,
        include_full_features: bool = False,
        batch_size: int = 512,
    ) -> pd.DataFrame:
        """Run frozen NEMO + INLP k=4 + stacked_mm_raw/wf_raw inference on prepared unit dicts.

        Each dict in `unit_records` must provide:
          - `unit_id`: identifier (str or int)
          - `cluster_id`: cluster identifier (int or str)
          - `wf_uv`: `(n_samples, n_ch)` mean spike waveform in microvolts (uV)
          - `xy_um`: `(n_ch, 2)` local channel `[x_um, y_um]` coordinates in micrometers
          - `peak_local_idx`: optional int index into `wf_uv` channels (inferred by max PTP if omitted)
          - `spike_times_s`: 1D float array of spike timestamps in seconds
        """
        prep_cfg = self.manifest.get("preprocessing", {})
        cutoff_hz = float(prep_cfg.get("cutoff_hz", 300.0))
        butter_order = int(prep_cfg.get("butter_order", 1))
        upsample = int(prep_cfg.get("upsample_factor", 4))
        spread_frac = float(prep_cfg.get("spread_amplitude_frac", 0.12))

        if session_duration_s is None:
            t_mins, t_maxs = [], []
            for rec in unit_records:
                st = np.asarray(rec["spike_times_s"], dtype=np.float64)
                if st.size > 0:
                    t_mins.append(float(np.min(st)))
                    t_maxs.append(float(np.max(st)))
            dur_s = max(float(max(t_maxs) - min(t_mins)), 1e-3) if t_mins else 1.0
        else:
            dur_s = max(float(session_duration_s), 1e-3)

        rows: list[dict[str, Any]] = []
        valid_indices: list[int] = []
        wf_patches: list[np.ndarray] = []
        wf_masks: list[np.ndarray] = []
        wf_log_amps: list[float] = []
        acg3d_list: list[np.ndarray] = []

        for idx, rec in enumerate(unit_records):
            wf_uv = np.asarray(rec["wf_uv"], dtype=np.float64)
            if wf_uv.ndim == 1:
                wf_uv = wf_uv[:, None]
            xy_um = np.asarray(rec["xy_um"], dtype=np.float64)
            if xy_um.shape != (wf_uv.shape[1], 2):
                raise ValueError(
                    f"Unit {rec.get('unit_id', idx)}: xy_um shape {xy_um.shape} != ({wf_uv.shape[1]}, 2)"
                )

            st = np.sort(np.asarray(rec["spike_times_s"], dtype=np.float64))
            n_spikes = int(st.size)
            fr_hz = float(n_spikes / dur_s)

            peak_idx = rec.get("peak_local_idx")
            if peak_idx is None:
                peak_idx = int(np.argmax(np.ptp(wf_uv, axis=0)))
            else:
                peak_idx = int(peak_idx)

            row: dict[str, Any] = {
                "unit_id": rec.get("unit_id", str(idx)),
                "cluster_id": rec.get("cluster_id", idx),
                "n_spikes": n_spikes,
                "firing_rate_hz": fr_hz,
                "status": "ok",
            }
            if "metadata" in rec and isinstance(rec["metadata"], dict):
                row.update(rec["metadata"])

            if n_spikes < min_spikes or fr_hz < min_firing_rate_hz:
                row["status"] = "excluded_low_spike_count"
                row["is_positive_spike"] = np.nan
                rows.append(row)
                continue

            wf_feats = extract_waveform_features(
                wf_uv,
                channel_y_um=xy_um[:, 1],
                peak_ch_local_idx=peak_idx,
                fs=float(sample_rate_hz),
                apply_butterworth=bool(apply_butterworth),
                cutoff_hz=cutoff_hz,
                butter_order=butter_order,
                upsample=upsample,
                spread_frac=spread_frac,
                include_raw_comparison=False,
            )
            is_pos = wf_feats["wf_is_positive_spike"] != 0.0
            row["is_positive_spike"] = bool(is_pos)
            row.update(wf_feats)

            if exclude_positive_spikes and is_pos:
                row["status"] = "excluded_positive_spike"
                rows.append(row)
                continue

            patch, mask, log_amp, _ = canonicalize_2d_waveform_patch(
                wf_uv,
                xy_um,
                peak_idx,
                fs=float(sample_rate_hz),
                apply_butterworth=bool(apply_butterworth),
                cutoff_hz=cutoff_hz,
                butter_order=butter_order,
                n_vert_rows=self.n_vert_rows,
                n_time_samples=self.n_time_samples,
                upsample=upsample,
            )
            acg_full = compute_full_3d_acg_tensor(st, n_rate_bins=self.n_rate_bins)
            temp_feats = extract_temporal_features(st, session_duration_s=dur_s)
            row.update(temp_feats)
            amp_z_i = float((log_amp - self.amp_mean) / self.amp_std)
            row["wf_log_amp_z"] = amp_z_i

            valid_indices.append(len(rows))
            rows.append(row)
            wf_patches.append(patch)
            wf_masks.append(mask)
            wf_log_amps.append(amp_z_i)
            acg3d_list.append(acg_full)

        out_df = pd.DataFrame(rows)
        # Initialize prediction columns so excluded rows preserve tabular schema cleanly
        for col in ("pred_mm_raw", "pred_wf_raw"):
            out_df[col] = pd.Series([None] * len(out_df), dtype=object)
        for col in ("maxprob_mm_raw", "maxprob_wf_raw"):
            out_df[col] = np.nan
        for cls_name in self.classes:
            out_df[f"prob_mm_raw_{cls_name}"] = np.nan
            out_df[f"prob_wf_raw_{cls_name}"] = np.nan
        out_df["broad_ei_agree"] = pd.Series([pd.NA] * len(out_df), dtype="boolean")
        out_df["subtype_agree"] = pd.Series([pd.NA] * len(out_df), dtype="boolean")
        out_df["high_conf_mm"] = pd.Series([pd.NA] * len(out_df), dtype="boolean")

        if not valid_indices:
            return out_df

        wfp_arr = np.stack(wf_patches, axis=0).astype(np.float32)
        wfm_arr = np.stack(wf_masks, axis=0).astype(np.float32)
        amp_arr = np.asarray(wf_log_amps, dtype=np.float32)
        acg_2ch_arr = format_acg_channels(np.stack(acg3d_list, axis=0).astype(np.float32))

        ew_parts, ea_parts = [], []
        n_valid = len(valid_indices)
        with torch.no_grad():
            for s0 in range(0, n_valid, max(1, int(batch_size))):
                s1 = min(n_valid, s0 + max(1, int(batch_size)))
                ew_b = self.nemo_model.wf_encoder.encode(
                    torch.from_numpy(wfp_arr[s0:s1]),
                    torch.from_numpy(wfm_arr[s0:s1]),
                    torch.from_numpy(amp_arr[s0:s1]),
                )
                ea_b = self.nemo_model.acg_encoder.encode(torch.from_numpy(acg_2ch_arr[s0:s1]))
                ew_parts.append(ew_b.cpu().numpy())
                ea_parts.append(ea_b.cpu().numpy())

        ew = np.vstack(ew_parts)
        ea = np.vstack(ea_parts)
        ew_inlp = self.proj_wf.transform(ew)
        ea_inlp = self.proj_acg.transform(ea)

        df_valid = out_df.iloc[valid_indices].reset_index(drop=True)
        df_emb = pd.concat(
            [
                df_valid,
                pd.DataFrame(ew_inlp, columns=self.wf_cols),
                pd.DataFrame(ea_inlp, columns=self.acg_cols),
            ],
            axis=1,
        )

        p_mm = self.mm_raw.predict_proba(df_emb)
        p_wf = self.wf_raw.predict_proba(df_emb)
        pred_mm = [self.classes[i] for i in np.argmax(p_mm, axis=1)]
        pred_wf = [self.classes[i] for i in np.argmax(p_wf, axis=1)]
        maxp_mm = np.max(p_mm, axis=1)
        maxp_wf = np.max(p_wf, axis=1)

        out_df.loc[valid_indices, "pred_mm_raw"] = pred_mm
        out_df.loc[valid_indices, "maxprob_mm_raw"] = maxp_mm
        out_df.loc[valid_indices, "pred_wf_raw"] = pred_wf
        out_df.loc[valid_indices, "maxprob_wf_raw"] = maxp_wf
        for ci, cls_name in enumerate(self.classes):
            out_df.loc[valid_indices, f"prob_mm_raw_{cls_name}"] = p_mm[:, ci]
            out_df.loc[valid_indices, f"prob_wf_raw_{cls_name}"] = p_wf[:, ci]

        ei_mm = np.array(["EXC" if p == "EXC" else "INH" for p in pred_mm])
        ei_wf = np.array(["EXC" if p == "EXC" else "INH" for p in pred_wf])
        out_df.loc[valid_indices, "broad_ei_agree"] = ei_mm == ei_wf
        out_df.loc[valid_indices, "subtype_agree"] = np.array(pred_mm) == np.array(pred_wf)
        out_df.loc[valid_indices, "high_conf_mm"] = maxp_mm >= float(high_conf_threshold)

        # Drop raw 60-sample snippet columns (and high-dim ACG bins unless requested)
        drop_cols = [c for c in out_df.columns if c.startswith("wf_sample_")]
        if not include_full_features:
            drop_cols.extend(c for c in out_df.columns if c.startswith(("acg1d_", "acg3d_")))
        if drop_cols:
            out_df = out_df.drop(columns=drop_cols)
        return out_df

    def predict_arrays(
        self,
        waveforms: np.ndarray,
        channel_xy_um: np.ndarray,
        spike_times_s: np.ndarray,
        spike_clusters: np.ndarray,
        *,
        waveform_channel_ids: np.ndarray | None = None,
        unit_ids: np.ndarray | list[Any] | None = None,
        peak_local_idx: np.ndarray | None = None,
        wf_units: str = "uv",
        sample_rate_hz: float = 30000.0,
        apply_butterworth: bool = False,
        session_duration_s: float | None = None,
        min_spikes: int = 10,
        min_firing_rate_hz: float = 0.1,
        exclude_positive_spikes: bool = True,
        high_conf_threshold: float = 0.70,
        include_full_features: bool = False,
        batch_size: int = 512,
    ) -> pd.DataFrame:
        """Predict cell types directly from standard NumPy waveform + spike arrays.

        Supports two coordinate conventions:
          1. Per-unit coordinates: `channel_xy_um` has shape `(N_units, n_local_ch, 2)`.
          2. Probe-level coordinates: `channel_xy_um` has shape `(n_probe_ch, 2)` paired
             with `waveform_channel_ids` `(N_units, n_local_ch)` (or `N_probe_ch == n_local_ch`).
        """
        wfs = np.asarray(waveforms, dtype=np.float64)
        if wfs.ndim != 3:
            raise ValueError(f"waveforms must be 3D (N_units, N_samples, N_ch), got {wfs.shape}")
        n_units, _, n_local_ch = wfs.shape

        scale = _resolve_scale_factor(wfs, wf_units)
        wfs = wfs * scale

        xy = np.asarray(channel_xy_um, dtype=np.float64)
        ch_ids_arr = None if waveform_channel_ids is None else np.asarray(waveform_channel_ids, dtype=np.int64)
        if xy.ndim == 3:
            if xy.shape != (n_units, n_local_ch, 2):
                raise ValueError(f"Expected 3D channel_xy_um shape {(n_units, n_local_ch, 2)}, got {xy.shape}")
        elif xy.ndim == 2 and xy.shape[1] == 2:
            if ch_ids_arr is None and xy.shape[0] != n_local_ch:
                raise ValueError(
                    "2D probe-level channel_xy_um requires waveform_channel_ids when n_probe_ch != n_local_ch"
                )
        else:
            raise ValueError(f"Invalid channel_xy_um shape {xy.shape}")

        sp_t = np.asarray(spike_times_s, dtype=np.float64)
        sp_c = np.asarray(spike_clusters, dtype=np.int64)
        if sp_t.shape != sp_c.shape or sp_t.ndim != 1:
            raise ValueError("spike_times_s and spike_clusters must be 1D arrays of equal length")

        if unit_ids is None:
            uid_list = list(range(n_units))
            cluster_lookup = [int(i) for i in range(n_units)]
        else:
            uid_list = [u.item() if isinstance(u, np.generic) else u for u in unit_ids]
            if len(uid_list) != n_units:
                raise ValueError(f"unit_ids length ({len(uid_list)}) != N_units ({n_units})")
            # If unit_ids are integers matching spike_clusters values, map by them; else positional 0..N-1
            if all(isinstance(u, (int, np.integer)) for u in uid_list):
                cluster_lookup = [int(u) for u in uid_list]
            else:
                cluster_lookup = list(range(n_units))

        order = np.argsort(sp_c, kind="mergesort")
        sp_c_sorted = sp_c[order]
        sp_t_sorted = sp_t[order]
        uniq_cids, start_idx, counts = np.unique(sp_c_sorted, return_index=True, return_counts=True)
        spike_map = {int(c): (int(s0), int(s0 + cnt)) for c, s0, cnt in zip(uniq_cids, start_idx, counts)}

        if session_duration_s is None and sp_t.size > 0:
            session_duration_s = max(float(np.max(sp_t) - np.min(sp_t)), 1e-3)

        records: list[dict[str, Any]] = []
        for i in range(n_units):
            wf_i = wfs[i]
            p_idx = None if peak_local_idx is None else int(peak_local_idx[i])
            if xy.ndim == 3:
                xy_i = xy[i]
            elif ch_ids_arr is not None:
                cids = ch_ids_arr[i]
                valid_cols = (cids >= 0) & (cids < xy.shape[0])
                kept_cols = np.where(valid_cols)[0]
                wf_i = wf_i[:, kept_cols]
                xy_i = xy[cids[kept_cols]]
                if p_idx is not None:
                    matches = np.where(kept_cols == p_idx)[0]
                    p_idx = int(matches[0]) if len(matches) > 0 else None
            else:
                xy_i = xy

            cid = cluster_lookup[i]
            if cid in spike_map:
                s0, s1 = spike_map[cid]
                st_i = sp_t_sorted[s0:s1]
            else:
                st_i = np.empty(0, dtype=np.float64)

            records.append(
                {
                    "unit_id": str(uid_list[i]),
                    "cluster_id": cid,
                    "wf_uv": wf_i,
                    "xy_um": xy_i,
                    "peak_local_idx": p_idx,
                    "spike_times_s": st_i,
                }
            )

        return self.predict_unit_records(
            records,
            sample_rate_hz=sample_rate_hz,
            apply_butterworth=apply_butterworth,
            session_duration_s=session_duration_s,
            min_spikes=min_spikes,
            min_firing_rate_hz=min_firing_rate_hz,
            exclude_positive_spikes=exclude_positive_spikes,
            high_conf_threshold=high_conf_threshold,
            include_full_features=include_full_features,
            batch_size=batch_size,
        )

    def predict_npz(
        self,
        npz_path: str | Path,
        *,
        wf_units: str = "auto",
        sample_rate_hz: float | None = None,
        apply_butterworth: bool = False,
        min_spikes: int = 10,
        min_firing_rate_hz: float = 0.1,
        exclude_positive_spikes: bool = True,
        high_conf_threshold: float = 0.70,
        include_full_features: bool = False,
        batch_size: int = 512,
    ) -> pd.DataFrame:
        """Load a portable `.npz` Neuropixels unit bundle and classify all units."""
        npz = np.load(Path(npz_path).expanduser().resolve(), allow_pickle=False)
        required = ("waveforms", "channel_xy_um", "spike_times_s", "spike_clusters")
        for key in required:
            if key not in npz.files:
                raise KeyError(f"{npz_path} missing required array {key!r}; found {npz.files}")

        fs = (
            float(sample_rate_hz)
            if sample_rate_hz is not None
            else float(np.asarray(npz["sampling_rate_hz"]).reshape(-1)[0])
            if "sampling_rate_hz" in npz.files
            else float(self.manifest["preprocessing"]["default_sample_rate_hz"])
        )
        sess_dur = (
            float(np.asarray(npz["session_duration_s"]).reshape(-1)[0])
            if "session_duration_s" in npz.files
            else None
        )
        return self.predict_arrays(
            waveforms=npz["waveforms"],
            channel_xy_um=npz["channel_xy_um"],
            spike_times_s=npz["spike_times_s"],
            spike_clusters=npz["spike_clusters"],
            waveform_channel_ids=npz["waveform_channel_ids"] if "waveform_channel_ids" in npz.files else None,
            unit_ids=npz["unit_ids"] if "unit_ids" in npz.files else None,
            peak_local_idx=npz["peak_local_idx"] if "peak_local_idx" in npz.files else None,
            wf_units=wf_units,
            sample_rate_hz=fs,
            apply_butterworth=apply_butterworth,
            session_duration_s=sess_dur,
            min_spikes=min_spikes,
            min_firing_rate_hz=min_firing_rate_hz,
            exclude_positive_spikes=exclude_positive_spikes,
            high_conf_threshold=high_conf_threshold,
            include_full_features=include_full_features,
            batch_size=batch_size,
        )

    def predict_probe_dir(
        self,
        probe_dir: str | Path,
        *,
        wf_units: str = "auto",
        sample_rate_hz: float = 30000.0,
        apply_butterworth: bool = False,
        drop_top_channels: int = 0,
        total_probe_channels: int = 384,
        good_only: bool = False,
        cluster_ids: list[int] | None = None,
        min_spikes: int = 10,
        min_firing_rate_hz: float = 0.1,
        exclude_positive_spikes: bool = True,
        high_conf_threshold: float = 0.70,
        include_full_features: bool = False,
        batch_size: int = 512,
    ) -> pd.DataFrame:
        """Classify units directly from an IBL ALF / Kilosort probe directory on disk."""
        pdir = Path(probe_dir).expanduser().resolve()
        req = (
            "clusters.waveforms.npy",
            "clusters.waveformsChannels.npy",
            "channels.localCoordinates.npy",
            "spikes.times.npy",
            "spikes.clusters.npy",
        )
        for fname in req:
            if not (pdir / fname).exists():
                raise FileNotFoundError(f"Required probe file missing in {pdir}: {fname}")

        cl_wf = np.load(pdir / "clusters.waveforms.npy")
        scale = _resolve_scale_factor(cl_wf, wf_units)
        cl_wf = cl_wf.astype(np.float64) * scale
        cl_wf_ch = np.load(pdir / "clusters.waveformsChannels.npy").astype(np.int64)
        ch_xy = np.load(pdir / "channels.localCoordinates.npy").astype(np.float64)
        sp_times = np.load(pdir / "spikes.times.npy").astype(np.float64)
        sp_clusters = np.load(pdir / "spikes.clusters.npy").astype(np.int64)

        cl_ch = np.load(pdir / "clusters.channels.npy").astype(np.int64) if (pdir / "clusters.channels.npy").exists() else None
        ch_raw = np.load(pdir / "channels.rawInd.npy").astype(np.int64) if (pdir / "channels.rawInd.npy").exists() else None

        cl_metrics = None
        if (pdir / "clusters.metrics.pqt").exists():
            cl_metrics = pd.read_parquet(pdir / "clusters.metrics.pqt")
        elif (pdir / "clusters.metrics.csv").exists():
            cl_metrics = pd.read_csv(pdir / "clusters.metrics.csv")

        label_map: dict[int, float] = {}
        if cl_metrics is not None and "label" in cl_metrics.columns:
            if "cluster_id" in cl_metrics.columns:
                label_map = {int(r["cluster_id"]): float(r["label"]) for _, r in cl_metrics.iterrows()}
            elif "cluster_id_ks" in cl_metrics.columns:
                label_map = {int(r["cluster_id_ks"]): float(r["label"]) for _, r in cl_metrics.iterrows()}
            else:
                label_map = {int(i): float(r["label"]) for i, r in cl_metrics.iterrows()}

        dropped = _identify_dropped_top_channels_local(
            ch_xy,
            ch_raw,
            drop_top_n=int(drop_top_channels),
            total_probe_channels=int(total_probe_channels),
        )

        order = np.argsort(sp_clusters, kind="mergesort")
        sp_c_sorted = sp_clusters[order]
        sp_t_sorted = sp_times[order]
        uniq_cids, start_idx, counts = np.unique(sp_c_sorted, return_index=True, return_counts=True)
        spike_map = {int(c): (int(s0), int(s0 + cnt)) for c, s0, cnt in zip(uniq_cids, start_idx, counts)}
        sess_dur = max(float(sp_times.max() - sp_times.min()), 1e-3) if sp_times.size else 1.0
        n_ch_tot = len(ch_xy)

        selected_cids = list(range(cl_wf.shape[0])) if cluster_ids is None else [int(c) for c in cluster_ids]
        records: list[dict[str, Any]] = []
        for cid in selected_cids:
            if good_only and label_map and float(label_map.get(cid, 0.0)) < 1.0:
                continue
            wf_u = cl_wf[cid]
            wf_chs = cl_wf_ch[cid]
            valid_cols = [
                col
                for col, ch_i in enumerate(wf_chs)
                if 0 <= int(ch_i) < n_ch_tot and int(ch_i) not in dropped
            ]
            if not valid_cols:
                continue
            wf_valid = wf_u[:, valid_cols]
            valid_ch_ids = [int(wf_chs[col]) for col in valid_cols]
            peak_ch = int(cl_ch[cid]) if cl_ch is not None else valid_ch_ids[0]
            local_peak = (
                valid_ch_ids.index(peak_ch)
                if peak_ch in valid_ch_ids
                else int(np.argmax(np.ptp(wf_valid, axis=0)))
            )
            xy_valid = ch_xy[valid_ch_ids, :]
            if cid in spike_map:
                s0, s1 = spike_map[cid]
                st_i = sp_t_sorted[s0:s1]
            else:
                st_i = np.empty(0, dtype=np.float64)

            meta = {"peak_channel": peak_ch, "probe_y_um": float(ch_xy[peak_ch, 1])}
            if cid in label_map:
                meta["ibl_label"] = float(label_map[cid])

            records.append(
                {
                    "unit_id": f"{pdir.name}_{cid}",
                    "cluster_id": int(cid),
                    "wf_uv": wf_valid,
                    "xy_um": xy_valid,
                    "peak_local_idx": local_peak,
                    "spike_times_s": st_i,
                    "metadata": meta,
                }
            )

        return self.predict_unit_records(
            records,
            sample_rate_hz=sample_rate_hz,
            apply_butterworth=apply_butterworth,
            session_duration_s=sess_dur,
            min_spikes=min_spikes,
            min_firing_rate_hz=min_firing_rate_hz,
            exclude_positive_spikes=exclude_positive_spikes,
            high_conf_threshold=high_conf_threshold,
            include_full_features=include_full_features,
            batch_size=batch_size,
        )


def load_frozen_artifact(
    artifact_path: str | Path,
    *,
    verify_checksums: bool = True,
    num_threads: int = 4,
) -> FrozenCellTypeClassifier:
    """Convenience helper wrapping :meth:`FrozenCellTypeClassifier.from_artifact`."""
    return FrozenCellTypeClassifier.from_artifact(
        artifact_path,
        verify_checksums=verify_checksums,
        num_threads=num_threads,
    )
