"""Minimal end-to-end example for classifying mouse Neuropixels units with the frozen Allen->IBL artifact.

Usage
-----
1. Export or download the frozen WT artifact bundle (`allen_to_ibl_nemo_inlp_v1` dir or `.tar.gz`):
     asd-celltype --config configs/step2_4b.yaml export-artifact \\
       --output-dir exports/allen_to_ibl_nemo_inlp_v1

2. Run this minimal Python example (generates a small synthetic NP 1.0 `.npz` recording
   if `--npz` is omitted and predicts EXC / PV / SST / VIP with both `mm_raw` and `wf_raw`):
     python examples/predict_minimal_example.py \\
       --artifact exports/allen_to_ibl_nemo_inlp_v1.tar.gz

3. Or invoke the standalone CLI directly on any `.npz` or IBL/Kilosort probe directory:
     predict-neuropixels --artifact exports/allen_to_ibl_nemo_inlp_v1.tar.gz \\
       --npz /tmp/example_np1_units.npz --output /tmp/predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from asd_celltype.inference import FrozenCellTypeClassifier


def make_synthetic_np1_npz(out_path: str | Path, seed: int = 7) -> Path:
    """Create a small realistic Neuropixels 1.0 `.npz` input (4 negative-spike + 1 positive axonal unit)."""
    rng = np.random.default_rng(seed)
    fs = 30000.0
    n_samples = 82
    n_ch = 24
    t_ms = np.arange(n_samples, dtype=np.float64) / fs * 1000.0 - 0.85

    # Staggered 4-column NP 1.0 local coordinates (x in {11, 27, 43, 59} um, dy=20 um)
    x_cols = [43.0, 11.0, 59.0, 27.0]
    probe_xy = np.array([[x_cols[i % 4], float((i // 2) * 20.0)] for i in range(n_ch)], dtype=np.float64)
    center_xy = probe_xy[n_ch // 2]

    def _wf_2d(amp_uv: float, width_ms: float, repol_ms: float, post_ratio: float, sign: float = 1.0) -> np.ndarray:
        trough = -np.exp(-0.5 * (t_ms / width_ms) ** 2)
        repol = post_ratio * np.exp(-0.5 * ((t_ms - repol_ms) / (1.4 * width_ms)) ** 2)
        wf_1d = sign * amp_uv * (trough + repol)
        dist = np.linalg.norm(probe_xy - center_xy[None, :], axis=1)
        atten = np.exp(-dist / 42.0)
        return (wf_1d[:, None] * atten[None, :]).astype(np.float32)

    specs = [
        # (unit_id, amp_uv, width_ms, repol_ms, post_ratio, sign, rate_hz, bursty)
        ("sim_exc_rs", 110.0, 0.22, 0.72, 0.30, 1.0, 4.5, False),
        ("sim_pv_fs", 95.0, 0.11, 0.30, 0.55, 1.0, 24.0, False),
        ("sim_sst_mid", 70.0, 0.15, 0.45, 0.42, 1.0, 11.0, True),
        ("sim_vip_small", 45.0, 0.17, 0.52, 0.36, 1.0, 7.0, True),
        ("sim_axonal_pos", 80.0, 0.14, 0.38, 0.40, -1.0, 10.0, False),
    ]

    waveforms = np.stack([_wf_2d(s[1], s[2], s[3], s[4], s[5]) for s in specs], axis=0)
    channel_xy_um = np.repeat(probe_xy[None, :, :], len(specs), axis=0)

    duration_s = 180.0
    sp_t_all, sp_c_all = [], []
    for cid, (_, _, _, _, _, _, rate, bursty) in enumerate(specs):
        n_sp = int(rate * duration_s)
        isis = rng.gamma(shape=0.55 if bursty else 1.4, scale=(1.0 / rate) / (0.55 if bursty else 1.4), size=n_sp)
        isis = np.maximum(isis, 0.002)
        st = np.cumsum(isis)
        st = st[st < duration_s]
        sp_t_all.append(st)
        sp_c_all.append(np.full(len(st), cid, dtype=np.int64))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        waveforms=waveforms,
        channel_xy_um=channel_xy_um,
        spike_times_s=np.concatenate(sp_t_all),
        spike_clusters=np.concatenate(sp_c_all),
        unit_ids=np.array([s[0] for s in specs]),
        sampling_rate_hz=np.array([fs], dtype=np.float64),
        session_duration_s=np.array([duration_s], dtype=np.float64),
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal frozen inference example")
    parser.add_argument(
        "--artifact",
        default="exports/allen_to_ibl_nemo_inlp_v1",
        help="Path to frozen artifact directory or .tar.gz bundle",
    )
    parser.add_argument(
        "--npz",
        default=None,
        help="Optional existing .npz input path (generates a synthetic demo if omitted)",
    )
    parser.add_argument(
        "--highpass-align",
        choices=("none", "butter_300hz_causal"),
        default="butter_300hz_causal",
        help="Use butter_300hz_causal for synthetic/unfiltered waveforms or none for IBL-filtered waveforms",
    )
    args = parser.parse_args()

    npz_path = Path(args.npz) if args.npz else make_synthetic_np1_npz("/tmp/asd_celltype_minimal_example.npz")
    clf = FrozenCellTypeClassifier.from_artifact(args.artifact)
    preds = clf.predict_npz(
        npz_path,
        wf_units="uv",
        apply_butterworth=(args.highpass_align == "butter_300hz_causal"),
    )

    cols = [
        "unit_id",
        "status",
        "pred_mm_raw",
        "maxprob_mm_raw",
        "pred_wf_raw",
        "broad_ei_agree",
        "wf_duration_ms",
        "firing_rate_hz",
    ]
    print(f"Loaded artifact: {clf.artifact_dir} (schema {clf.manifest['schema_version']})")
    print(preds[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
