"""Standalone `predict-neuropixels` CLI entry point for frozen cell-type inference."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from asd_celltype.inference.artifact import ARTIFACT_SUBPROCESS_ENV, FrozenCellTypeClassifier


def _resolve_artifact_path(cli_path: str | None) -> Path:
    if cli_path:
        return Path(cli_path).expanduser().resolve()
    env_path = os.environ.get(ARTIFACT_SUBPROCESS_ENV)
    if env_path:
        return Path(env_path).expanduser().resolve()
    for candidate in (
        Path("exports/allen_to_ibl_nemo_inlp_v1"),
        Path("exports/allen_to_ibl_nemo_inlp_v1.tar.gz"),
    ):
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "No frozen artifact specified or found in default locations. "
        f"Pass `--artifact PATH`, set `${ARTIFACT_SUBPROCESS_ENV}`, or run "
        "`asd-celltype --config configs/step2_4b.yaml export-artifact` first."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="predict-neuropixels",
        description=(
            "Classify mouse cortical Neuropixels units (EXC / PV / SST / VIP) using the "
            "frozen WT Allen->IBL NEMO + INLP k=4 + stacked_mm_raw/stacked_wf_raw artifact."
        ),
    )
    parser.add_argument(
        "--artifact",
        default=None,
        help=(
            "Path to exported frozen artifact directory or .tar.gz bundle "
            f"(defaults to ${ARTIFACT_SUBPROCESS_ENV} or exports/allen_to_ibl_nemo_inlp_v1)."
        ),
    )

    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--npz",
        help=(
            "Path to portable .npz file with `waveforms`, `channel_xy_um`, "
            "`spike_times_s`, and `spike_clusters` (plus optional `waveform_channel_ids`, "
            "`unit_ids`, `peak_local_idx`, `sampling_rate_hz`, `session_duration_s`)."
        ),
    )
    src_group.add_argument(
        "--probe-dir",
        help=(
            "Path to IBL ALF / Kilosort probe directory containing `clusters.waveforms.npy`, "
            "`clusters.waveformsChannels.npy`, `channels.localCoordinates.npy`, "
            "`spikes.times.npy`, and `spikes.clusters.npy`."
        ),
    )

    parser.add_argument(
        "-o",
        "--output",
        default="predictions.csv",
        help="Output predictions path (.csv or .parquet; default: predictions.csv).",
    )
    parser.add_argument(
        "--summary-json",
        default=None,
        help="Optional JSON summary path reporting predicted class counts and circularity agreement.",
    )
    parser.add_argument(
        "--highpass-align",
        choices=("none", "butter_300hz_causal"),
        default="none",
        help=(
            "Waveform high-pass harmonization: `none` (use if raw data already used 300 Hz "
            "causal 1st-order Butterworth like IBL), or `butter_300hz_causal` (apply IBL filter "
            "simulation to Allen-like >150 Hz / zero-phase Kilosort waveforms)."
        ),
    )
    parser.add_argument(
        "--wf-units",
        choices=("auto", "uv", "v"),
        default="auto",
        help="Input waveform voltage units (`auto` scales by 1e6 if 99.9th pct |wf| < 0.05).",
    )
    parser.add_argument(
        "--sample-rate-hz",
        type=float,
        default=None,
        help="Recording sampling rate in Hz (defaults to .npz metadata or 30000.0).",
    )
    parser.add_argument(
        "--drop-top-channels",
        type=int,
        default=0,
        help="Drop N uppermost probe channels (--probe-dir only; set 15 for IBL Autism probes).",
    )
    parser.add_argument(
        "--good-only",
        action="store_true",
        help="When using --probe-dir with clusters.metrics, classify only `label == 1.0` units.",
    )
    parser.add_argument(
        "--min-spikes",
        type=int,
        default=10,
        help="Minimum spike count per unit (default: 10).",
    )
    parser.add_argument(
        "--min-firing-rate",
        type=float,
        default=0.1,
        help="Minimum session firing rate in Hz (default: 0.1).",
    )
    parser.add_argument(
        "--include-positive-spikes",
        action="store_true",
        help="Include axonal/positive-going waveforms instead of marking them excluded.",
    )
    parser.add_argument(
        "--high-conf-threshold",
        type=float,
        default=0.70,
        help="Probability threshold for `high_conf_mm` flag (default: 0.70).",
    )
    parser.add_argument(
        "--full-features",
        action="store_true",
        help="Retain all 1D/3D ACG feature columns in the output table.",
    )
    parser.add_argument(
        "--no-verify-checksums",
        action="store_true",
        help="Skip SHA-256 verification against manifest.json.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="CPU threads for PyTorch NEMO inference (default: 4).",
    )
    return parser


def _summarize_predictions(df: pd.DataFrame) -> dict[str, Any]:
    ok = df[df["status"] == "ok"] if not df.empty else df
    counts_mm = ok["pred_mm_raw"].value_counts().to_dict() if not ok.empty else {}
    counts_wf = ok["pred_wf_raw"].value_counts().to_dict() if not ok.empty else {}
    status_counts = df["status"].value_counts().to_dict() if not df.empty else {}
    return {
        "n_total_units": int(len(df)),
        "n_classified_units": int(len(ok)),
        "status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "pred_mm_raw_counts": {str(k): int(v) for k, v in counts_mm.items()},
        "pred_wf_raw_counts": {str(k): int(v) for k, v in counts_wf.items()},
        "broad_ei_agreement": float(ok["broad_ei_agree"].mean()) if not ok.empty else float("nan"),
        "subtype_agreement": float(ok["subtype_agree"].mean()) if not ok.empty else float("nan"),
        "high_conf_fraction": float(ok["high_conf_mm"].mean()) if not ok.empty else float("nan"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    artifact_path = _resolve_artifact_path(args.artifact)
    clf = FrozenCellTypeClassifier.from_artifact(
        artifact_path,
        verify_checksums=not args.no_verify_checksums,
        num_threads=args.threads,
    )
    apply_bw = args.highpass_align == "butter_300hz_causal"

    if args.npz:
        df = clf.predict_npz(
            args.npz,
            wf_units=args.wf_units,
            sample_rate_hz=args.sample_rate_hz,
            apply_butterworth=apply_bw,
            min_spikes=args.min_spikes,
            min_firing_rate_hz=args.min_firing_rate,
            exclude_positive_spikes=not args.include_positive_spikes,
            high_conf_threshold=args.high_conf_threshold,
            include_full_features=args.full_features,
        )
    else:
        df = clf.predict_probe_dir(
            args.probe_dir,
            wf_units=args.wf_units,
            sample_rate_hz=30000.0 if args.sample_rate_hz is None else float(args.sample_rate_hz),
            apply_butterworth=apply_bw,
            drop_top_channels=args.drop_top_channels,
            good_only=args.good_only,
            min_spikes=args.min_spikes,
            min_firing_rate_hz=args.min_firing_rate,
            exclude_positive_spikes=not args.include_positive_spikes,
            high_conf_threshold=args.high_conf_threshold,
            include_full_features=args.full_features,
        )

    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() in {".parquet", ".pqt"}:
        df.to_parquet(out_path, index=False)
    else:
        df.to_csv(out_path, index=False)

    summary = _summarize_predictions(df)
    if args.summary_json:
        s_path = Path(args.summary_json).expanduser().resolve()
        s_path.parent.mkdir(parents=True, exist_ok=True)
        s_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Classified {summary['n_classified_units']}/{summary['n_total_units']} units -> {out_path} | "
        f"mm_raw={summary['pred_mm_raw_counts']} | "
        f"broad_ei_agree={summary['broad_ei_agreement']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
