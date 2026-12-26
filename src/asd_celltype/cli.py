"""Command-line entrypoint for the Allen -> IBL cell-type classification pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from asd_celltype.config import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="asd-celltype",
        description="Allen optotagged -> IBL 2025 Autism Neuropixels cell-type classifier",
    )
    parser.add_argument(
        "--config",
        default="configs/poc.yaml",
        help="Path to YAML configuration file",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inventory", help="Inventory Allen Cre sessions and IBL Autism insertions")
    sub.add_parser("download-poc", help="Download PoC Allen NWBs and IBL WT visual insertions")
    sub.add_parser("extract-allen", help="Extract Allen optotagged/CCG labels and features")
    sub.add_parser("refresh-vc-opto", help="Refresh VC optotagging labels using updated latency/reliability gates")
    sub.add_parser("download-vb", help="Download Allen Visual Behavior v0.5.0 SST/VIP NWBs")
    sub.add_parser("extract-vb", help="Extract Allen Visual Behavior features (full, active, passive)")
    sub.add_parser("extract-ibl", help="Extract IBL WT cortical features and CCGs")
    sub.add_parser("train-eval", help="Train LOMO ensemble models and run IBL cross-lab validation")
    sub.add_parser("download-ibl-wt-ctx", help="Download all WT isocortical IBL insertions (WT-only)")
    sub.add_parser("extract-ibl-wt-ctx", help="Extract features/CCGs across all WT isocortical IBL probes")
    sub.add_parser("extract-nemo-tensors", help="Extract canonical 2D waveform & 3D ACG tensors for NEMO")
    sub.add_parser("pretrain-nemo", help="Run NEMO contrastive + 3-way CORAL pretraining on WT units")
    sub.add_parser("eval-nemo", help="Evaluate NEMO/stacked heads on 51-mouse LOMO CV & IBL WT CCG")
    sub.add_parser("stage2-4a", help="Run INLP nullspace test & blinded WT frontal cortex gate (WT-only)")
    sub.add_parser("download-asd-cohort", help="Download all cortical probes & trial tables across WT/Fmr1/Cntnap2/Shank3B")
    sub.add_parser("extract-asd-cohort", help="Extract ASD+WT cortical units, CCGs, edges, frozen predictions & priors")
    sub.add_parser("run-stage2-4b", help="Run Gate 2.4b-1 integrity audit and Gate 2.4b-2 neurobiology analyses")
    sub.add_parser("run-stage2-5", help="Run Stage 2.5 hardened inference, rate-invariant CCG audit, & population prior decoding")
    sub.add_parser("run-stage2-6", help="Run Stage 2.6 behavioral subjective-prior modeling & 12-contrast panel")
    sub.add_parser("run-stage2-7", help="Run Stage 2.7 stimulus kernels, 2D heatmaps, & EXC*INH interactions")
    sub.add_parser("run-stage2-8", help="Run Stage 2.8 mechanistic verification (Fmr1 state sync, RT/Hz, Visual PV lag)")
    sub.add_parser(
        "run-stage2-8-pv-behavior",
        help="Run Stage 2.8b behavioral task/performance dissection of Visual PV lag shift",
    )
    p_exp = sub.add_parser(
        "export-artifact",
        help="Package frozen WT NEMO weights, INLP k=4 projection, and stacked_mm_raw/wf_raw heads",
    )
    p_exp.add_argument(
        "--output-dir",
        default="exports/allen_to_ibl_nemo_inlp_v1",
        help="Output artifact directory (also writes <output-dir>.tar.gz unless --no-tarball)",
    )
    p_exp.add_argument(
        "--no-tarball",
        action="store_true",
        help="Skip creating a portable .tar.gz archive alongside the exported directory",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "inventory":
        from asd_celltype.data.allen_vc import inventory_allen_vc
        from asd_celltype.data.ibl_autism import inventory_autism_insertions

        allen_inv = inventory_allen_vc(cfg)
        ibl_inv = inventory_autism_insertions(cfg)
        reports_dir = Path(cfg["paths"]["reports_dir"])
        reports_dir.mkdir(parents=True, exist_ok=True)
        out = {"allen_vc": allen_inv, "ibl_autism": ibl_inv}
        out_path = reports_dir / "inventory.json"
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved inventory to {out_path}")
        return 0

    if args.command == "download-poc":
        from asd_celltype.data.allen_vc import download_poc_sessions
        from asd_celltype.data.ibl_autism import download_poc_insertions

        download_poc_sessions(cfg)
        download_poc_insertions(cfg)
        return 0

    if args.command == "extract-allen":
        from asd_celltype.data.allen_vc import run_allen_extraction

        run_allen_extraction(cfg)
        return 0

    if args.command == "refresh-vc-opto":
        from asd_celltype.data.allen_vc import refresh_allen_vc_optotagging

        refresh_allen_vc_optotagging(cfg)
        return 0

    if args.command == "download-vb":
        from asd_celltype.data.allen_vb import download_vb_sessions

        download_vb_sessions(cfg)
        return 0

    if args.command == "extract-vb":
        from asd_celltype.data.allen_vb import run_vb_extraction

        run_vb_extraction(cfg)
        return 0

    if args.command == "extract-ibl":
        from asd_celltype.data.ibl_autism import run_ibl_extraction

        run_ibl_extraction(cfg)
        return 0

    if args.command == "train-eval":
        from asd_celltype.models.baseline_lgbm import run_training_and_eval
        from asd_celltype.validation.cross_lab import run_cross_lab_validation

        train_artifacts = run_training_and_eval(cfg)
        run_cross_lab_validation(cfg, train_artifacts)
        return 0

    if args.command == "download-ibl-wt-ctx":
        from asd_celltype.data.ibl_autism import download_wt_isocortex_insertions

        download_wt_isocortex_insertions(cfg)
        return 0

    if args.command == "extract-ibl-wt-ctx":
        from asd_celltype.data.ibl_autism import run_ibl_wt_isocortex_extraction

        run_ibl_wt_isocortex_extraction(cfg)
        return 0

    if args.command == "extract-nemo-tensors":
        from asd_celltype.features.nemo_tensors import build_nemo_tensor_dataset

        build_nemo_tensor_dataset(cfg)
        return 0

    if args.command == "pretrain-nemo":
        from asd_celltype.models.nemo_contrastive import pretrain_nemo

        pretrain_nemo(cfg)
        return 0

    if args.command == "eval-nemo":
        from asd_celltype.models.nemo_heads import run_step2_3_heads
        from asd_celltype.validation.nemo_validation import run_step2_3_validation

        artifacts = run_step2_3_heads(cfg)
        run_step2_3_validation(cfg, artifacts)
        return 0

    if args.command == "stage2-4a":
        from asd_celltype.models.inlp import run_inlp_ablation
        from asd_celltype.validation.frontal_wt_gate import run_wt_frontal_gate

        inlp_res = run_inlp_ablation(cfg)
        run_wt_frontal_gate(cfg, inlp_res)
        return 0

    if args.command == "download-asd-cohort":
        from asd_celltype.data.ibl_asd_cohort import download_asd_cortical_cohort

        download_asd_cortical_cohort(cfg)
        return 0

    if args.command == "extract-asd-cohort":
        from asd_celltype.data.ibl_asd_cohort import extract_full_asd_cohort

        extract_full_asd_cohort(cfg)
        return 0

    if args.command == "run-stage2-4b":
        from asd_celltype.validation.asd_integrity import run_integrity_audit
        from asd_celltype.validation.asd_neurobiology import run_neurobiology_analysis

        audit = run_integrity_audit(cfg)
        if not audit["gate_2_4b1"]["gate_2_4b1_passed"]:
            print("[GATE 2.4b-1 FAILED] Halting before Gate 2.4b-2; inspect reports/step2_4b/integrity_audit.json.")
            return 3
        run_neurobiology_analysis(cfg)
        return 0

    if args.command == "run-stage2-5":
        from asd_celltype.validation.stage2_5_runner import run_stage2_5

        run_stage2_5(cfg)
        return 0

    if args.command == "run-stage2-6":
        from asd_celltype.validation.stage2_6_runner import run_stage2_6

        run_stage2_6(cfg)
        return 0

    if args.command == "run-stage2-7":
        from asd_celltype.validation.stage2_7_runner import run_stage2_7

        run_stage2_7(cfg)
        return 0

    if args.command == "run-stage2-8":
        from asd_celltype.validation.stage2_8_runner import run_stage2_8

        run_stage2_8(cfg)
        return 0

    if args.command == "run-stage2-8-pv-behavior":
        from asd_celltype.validation.stage2_8_visual_pv_behavior import run_stage2_8_visual_pv_behavior

        run_stage2_8_visual_pv_behavior(cfg)
        return 0

    if args.command == "export-artifact":
        from asd_celltype.inference.artifact import export_frozen_artifact

        ckpt_dir = Path(cfg["paths"]["nemo_ckpt_dir"])
        locked_file = Path(
            cfg["paths"].get("locked_models_file", ckpt_dir / "locked_stage2_4b_models.joblib")
        )
        outs = export_frozen_artifact(
            output_dir=args.output_dir,
            nemo_ckpt_path=ckpt_dir / "nemo_pretrained.pt",
            inlp_path=ckpt_dir / "inlp_projection.npz",
            locked_models_path=locked_file,
            create_tarball=not args.no_tarball,
        )
        print("Exported frozen Allen->IBL inference artifact:")
        for k, v in outs.items():
            print(f"  {k}: {v}")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
