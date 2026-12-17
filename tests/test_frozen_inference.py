"""Unit tests for frozen artifact export, verification, and predict-neuropixels inference."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from asd_celltype.inference import (
    FrozenCellTypeClassifier,
    export_frozen_artifact,
    load_frozen_artifact,
)
from asd_celltype.inference.cli import main as predict_cli_main
from asd_celltype.models.baseline_lgbm import CLASSES, NO_DEPTH_MULTIMODAL_FEATURES, WAVEFORM_ONLY_FEATURES
from asd_celltype.models.inlp import INLPProjection
from asd_celltype.models.nemo_contrastive import NEMOContrastiveModel
from asd_celltype.models.nemo_heads import StackedNEMOEnsemble


def _build_synthetic_frozen_bundle(tmp_path: Path) -> tuple[Path, Path]:
    """Create tiny deterministic trained components and export a frozen artifact + tarball."""
    rng = np.random.default_rng(123)
    emb_dim = 16
    nemo = NEMOContrastiveModel(emb_dim=emb_dim)
    ckpt_path = tmp_path / "nemo_pretrained.pt"
    torch.save(
        {
            "model_state_dict": nemo.state_dict(),
            "emb_dim": emb_dim,
            "amp_mean": 1.85,
            "amp_std": 0.25,
            "nemo_cfg": {"n_vert_rows": 11, "n_time_samples": 61, "n_rate_bins": 10, "n_lag_bins": 40},
        },
        ckpt_path,
    )

    q_wf, _ = np.linalg.qr(rng.normal(size=(emb_dim, 4)))
    q_acg, _ = np.linalg.qr(rng.normal(size=(emb_dim, 4)))
    inlp_path = tmp_path / "inlp_projection.npz"
    np.savez(
        inlp_path,
        n_iters=np.array([4], dtype=np.int64),
        wf_mean=np.zeros(emb_dim, dtype=np.float64),
        wf_std=np.ones(emb_dim, dtype=np.float64),
        wf_q=q_wf,
        acg_mean=np.zeros(emb_dim, dtype=np.float64),
        acg_std=np.ones(emb_dim, dtype=np.float64),
        acg_q=q_acg,
    )

    wf_cols = [f"emb_wf_{i:03d}" for i in range(emb_dim)]
    acg_cols = [f"emb_acg_{i:03d}" for i in range(emb_dim)]
    tab_nodepth = [f for f in NO_DEPTH_MULTIMODAL_FEATURES if f != "cv_isi"] + ["wf_log_amp_z"]
    tab_wf = list(WAVEFORM_ONLY_FEATURES) + ["wf_log_amp_z"]
    all_cols = sorted(set(tab_nodepth) | set(tab_wf) | set(wf_cols) | set(acg_cols))

    n_train = 80
    X_train = pd.DataFrame(rng.normal(size=(n_train, len(all_cols))), columns=all_cols)
    y_train = np.tile(np.arange(len(CLASSES)), n_train // len(CLASSES))
    # Inject modest separable signal so trees & LR fit deterministically
    X_train.loc[y_train == 1, "wf_duration_ms"] -= 2.0
    X_train.loc[y_train == 2, "lvr"] += 2.0
    X_train.loc[y_train == 3, "wf_log_amp_z"] -= 2.0

    cfg_model = {
        "random_state": 42,
        "acg_pca_components": 4,
        "nemo_pca_components": 4,
        "class_weight_alpha": 0.5,
        "n_estimators": 10,
        "max_depth": 3,
        "num_leaves": 6,
        "min_child_samples": 3,
    }
    mm_raw = StackedNEMOEnsemble(wf_cols, acg_cols, tab_nodepth, cfg_model, n_classes=4, fast_inner=True).fit(
        X_train, y_train
    )
    wf_raw = StackedNEMOEnsemble(wf_cols, [], tab_wf, cfg_model, n_classes=4, fast_inner=True).fit(X_train, y_train)

    locked_path = tmp_path / "locked_stage2_4b_models.joblib"
    joblib.dump(
        {
            "mm_raw": mm_raw,
            "wf_raw": wf_raw,
            "wf_cols": wf_cols,
            "acg_cols": acg_cols,
            "n_allen_labeled": n_train,
        },
        locked_path,
    )

    out_dir = tmp_path / "exports" / "test_bundle"
    outs = export_frozen_artifact(out_dir, ckpt_path, inlp_path, locked_path, create_tarball=True)
    return outs["artifact_dir"], outs["tarball"]


def _make_np1_coords(n_ch: int = 20) -> np.ndarray:
    x_cols = [43.0, 11.0, 59.0, 27.0]
    return np.array([[x_cols[i % 4], float((i // 2) * 20.0)] for i in range(n_ch)], dtype=np.float64)


def _make_synthetic_waveforms_and_spikes(
    n_ch: int = 16, n_samples: int = 82
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fs = 30000.0
    t_ms = np.arange(n_samples, dtype=np.float64) / fs * 1000.0 - 0.85
    xy = _make_np1_coords(n_ch)
    center = xy[n_ch // 2]
    atten = np.exp(-np.linalg.norm(xy - center[None, :], axis=1) / 40.0)

    def _mk(amp: float, w: float, sign: float = 1.0) -> np.ndarray:
        s = sign * amp * (-np.exp(-0.5 * (t_ms / w) ** 2) + 0.4 * np.exp(-0.5 * ((t_ms - 2.6 * w) / (1.4 * w)) ** 2))
        return (s[:, None] * atten[None, :]).astype(np.float32)

    wfs = np.stack([_mk(100.0, 0.20, 1.0), _mk(85.0, 0.11, 1.0), _mk(70.0, 0.14, -1.0)], axis=0)
    rng = np.random.default_rng(11)
    t0 = np.cumsum(rng.exponential(0.15, size=120))
    t1 = np.cumsum(rng.exponential(0.08, size=160))
    t2 = np.cumsum(rng.exponential(0.10, size=140))
    sp_t = np.concatenate([t0, t1, t2])
    sp_c = np.concatenate([np.zeros(120, dtype=np.int64), np.ones(160, dtype=np.int64), np.full(140, 2, dtype=np.int64)])
    return wfs, xy, sp_t, sp_c


def test_export_checksum_verification_and_tamper_detection(tmp_path: Path) -> None:
    art_dir, tar_path = _build_synthetic_frozen_bundle(tmp_path)
    assert (art_dir / "manifest.json").exists()
    assert tar_path.exists()

    clf_dir = FrozenCellTypeClassifier.from_artifact(art_dir, verify_checksums=True)
    clf_tar = load_frozen_artifact(tar_path, verify_checksums=True)
    assert clf_dir.manifest["inlp"]["n_iters"] == 4
    assert clf_tar.manifest["classes"] == CLASSES

    # Corrupting a bundled file must fail SHA-256 verification
    with open(art_dir / "inlp_projection.npz", "ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        FrozenCellTypeClassifier.from_artifact(art_dir, verify_checksums=True)


def test_predict_arrays_and_cli_npz_roundtrip(tmp_path: Path) -> None:
    _, tar_path = _build_synthetic_frozen_bundle(tmp_path)
    clf = FrozenCellTypeClassifier.from_artifact(tar_path)

    wfs_uv, xy_2d, sp_t, sp_c = _make_synthetic_waveforms_and_spikes(n_ch=16)
    # Test 2D probe coords + waveform_channel_ids with -1 padding and peak_local_idx remapping
    padded_wfs = np.concatenate([np.zeros((3, 82, 1), dtype=np.float32), wfs_uv], axis=2)
    ch_ids = np.tile(np.concatenate([[-1], np.arange(16, dtype=np.int64)]), (3, 1))
    peak_idx = np.full(3, 1 + 8, dtype=np.int64)

    df_arr = clf.predict_arrays(
        padded_wfs,
        xy_2d,
        sp_t,
        sp_c,
        waveform_channel_ids=ch_ids,
        unit_ids=["u_exc", "u_pv", "u_pos"],
        peak_local_idx=peak_idx,
        wf_units="auto",
        apply_butterworth=True,
    )
    assert len(df_arr) == 3
    assert list(df_arr["status"]) == ["ok", "ok", "excluded_positive_spike"]
    assert df_arr.loc[0, "pred_mm_raw"] in CLASSES
    assert np.isclose(df_arr.loc[0, [f"prob_mm_raw_{c}" for c in CLASSES]].sum(), 1.0, atol=1e-5)
    assert np.isnan(df_arr.loc[2, "maxprob_mm_raw"])

    # Auto Volts scaling: divide by 1e6 -> must match uV predictions exactly
    df_v = clf.predict_arrays(
        padded_wfs / 1e6,
        xy_2d,
        sp_t,
        sp_c,
        waveform_channel_ids=ch_ids,
        unit_ids=["u_exc", "u_pv", "u_pos"],
        peak_local_idx=peak_idx,
        wf_units="auto",
        apply_butterworth=True,
    )
    assert np.allclose(
        df_arr.loc[:1, "maxprob_mm_raw"].to_numpy(dtype=float),
        df_v.loc[:1, "maxprob_mm_raw"].to_numpy(dtype=float),
        atol=1e-5,
    )

    # CLI .npz roundtrip + summary JSON
    npz_path = tmp_path / "demo.npz"
    np.savez(
        npz_path,
        waveforms=wfs_uv,
        channel_xy_um=np.repeat(xy_2d[None, :, :], 3, axis=0),
        spike_times_s=sp_t,
        spike_clusters=sp_c,
        unit_ids=np.array(["u_exc", "u_pv", "u_pos"]),
    )
    out_csv = tmp_path / "preds.csv"
    out_json = tmp_path / "summary.json"
    rc = predict_cli_main(
        [
            "--artifact",
            str(tar_path),
            "--npz",
            str(npz_path),
            "--highpass-align",
            "butter_300hz_causal",
            "--output",
            str(out_csv),
            "--summary-json",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_csv.exists() and out_json.exists()
    summ = json.loads(out_json.read_text(encoding="utf-8"))
    assert summ["n_total_units"] == 3
    assert summ["n_classified_units"] == 2
    assert summ["status_counts"]["excluded_positive_spike"] == 1


def test_predict_probe_dir_drop_top_and_good_only(tmp_path: Path) -> None:
    art_dir, _ = _build_synthetic_frozen_bundle(tmp_path)
    wfs_uv, xy_2d, sp_t, sp_c = _make_synthetic_waveforms_and_spikes(n_ch=16)

    probe_dir = tmp_path / "alf_probe00"
    probe_dir.mkdir(parents=True)
    # Save waveforms in Volts (IBL ALF convention) + raw channel indices
    np.save(probe_dir / "clusters.waveforms.npy", (wfs_uv / 1e6).astype(np.float32))
    np.save(probe_dir / "clusters.waveformsChannels.npy", np.tile(np.arange(16, dtype=np.int64), (3, 1)))
    np.save(probe_dir / "clusters.channels.npy", np.array([8, 8, 8], dtype=np.int64))
    np.save(probe_dir / "channels.localCoordinates.npy", xy_2d)
    np.save(probe_dir / "channels.rawInd.npy", np.arange(368, 384, dtype=np.int64))
    np.save(probe_dir / "spikes.times.npy", sp_t)
    np.save(probe_dir / "spikes.clusters.npy", sp_c)
    pd.DataFrame({"cluster_id": [0, 1, 2], "label": [1.0, 0.33, 1.0]}).to_parquet(
        probe_dir / "clusters.metrics.pqt", index=False
    )

    clf = FrozenCellTypeClassifier.from_artifact(art_dir)
    df_all = clf.predict_probe_dir(probe_dir, drop_top_channels=2, good_only=False)
    assert len(df_all) == 3
    df_good = clf.predict_probe_dir(probe_dir, drop_top_channels=2, good_only=True)
    assert list(df_good["cluster_id"]) == [0, 2]
