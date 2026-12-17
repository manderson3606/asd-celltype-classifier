# ASD Cell-Type Classifier

Cross-lab Neuropixels cell-type classifiers trained on Allen Brain Observatory optotagged interneurons (`Pvalb`, `Sst`, `Vip`) and CCG-verified excitatory units, harmonized to decode cell-type-specific firing and prior-encoding anomalies in the **IBL 2025 Autism Release** (Noel et al., *Fmr1*, *Cntnap2*, *Shank3B*, and WT C57BL/6J).

## Scientific Motivation & Technical Bottlenecks

1. **Missing Excitatory Class**: Allen optotags `Pvalb`, `Sst`, and `Vip` interneurons, not pyramidal cells (~80% of cortex). We recover high-confidence putative excitatory (`EXC_CCG`) and inhibitory (`INH_CCG`) ground truth via short-latency (1–4 ms) pairwise cross-correlograms (CCGs) with hollow-Gaussian jitter baselines, and keep untagged, non-CCG-verified units as `UNLABELED` rather than assuming all non-responding units are excitatory.
2. **Cross-Lab Preprocessing Shift**: Allen Visual Coding uses >150 Hz high-pass filtering (Kilosort2), while IBL uses a 300 Hz first-order causal Butterworth filter (`pykilosort`/`iblsorter`). We simulate IBL's causal 300 Hz Butterworth filter on Allen mean waveforms, peak-normalize negative-trough waveforms (filtering positive-going axonal spikes), and compute `normalized_cortical_depth` per probe.
3. **The Autism Circularity Trap**: Mutations like *Fmr1* and *Cntnap2* alter ion channels and firing rates. We train parallel **`full_multimodal`** (waveform + depth + 3D ACG/ISI/bursting) and **`morphology_depth_only`** (waveform + depth only) classifiers to confirm downstream ASD findings hold without circular firing-rate leakage, and validate transfer on IBL WT visual cortex via laminar profiles and independent IBL CCGs.

## Datasets Paired

| Role | Dataset & Access | Scale | Notes |
| --- | --- | --- | --- |
| Primary Training (NP 1.0) | Allen Visual Coding – Neuropixels (public S3 NWBs) | 28 Cre;Ai32 sessions (8 Pvalb, 12 Sst, 8 Vip) | Direct `h5py` NWB reading; no `allensdk` pin conflicts |
| Supplemental Training (NP 1.0) | Allen Visual Behavior – Neuropixels (v0.5.0+) | Sst (434 units) & Vip (27 units) | Planned Phase-2 expansion |
| Target ASD Dataset (NP 1.0) | IBL 2025 Autism Release (`angelaki_mouseASD` via `ONE-api`) | 364 insertions, 62 mice (WT, Fmr1, Cntnap2, Shank3B) | Strips top 15 headstage-dropout channels |

## Compute & Storage Layout

- **Local repository**: `/Users/matthewanderson/asd-celltype-classifier` (code, configs, tests, lightweight reports only)
- **Remote compute & bulk storage (`192.168.1.195`)**:
  - Execution checkout: `/home/matta/projects/asd-celltype-classifier`
  - Datasets & derived caches: `/mnt/dilithion/datasets/asd-celltype-classifier/`

## CLI Usage (on `.195`)

```bash
cd /home/matta/projects/asd-celltype-classifier
.venv/bin/asd-celltype --config configs/step2_2.yaml refresh-vc-opto
.venv/bin/asd-celltype --config configs/step2_2.yaml download-vb
.venv/bin/asd-celltype --config configs/step2_2.yaml extract-vb
.venv/bin/asd-celltype --config configs/step2_2.yaml extract-ibl
.venv/bin/asd-celltype --config configs/step2_2.yaml train-eval
```

## Step 2.2 Results: VC28 + Visual Behavior `v0.5.0` & Tiered IBL WT Validation (`reports/step2_2/`)

- **Combined Allen Training Cohort (`51` unique mice)**:
  - **Allen VC (`28` mice, `[1, 6 ms]` latency-gated optotagging)**: `2,178 EXC`, `125 PV`, `63 SST`, `16 VIP`.
  - **Allen VB `v0.5.0` (`23` mice: `12 SST`, `11 VIP`)**: `1,821 EXC`, `257 SST`, `29 VIP` (`9,448` total cortical units).
  - **Total Curated Labeled Pool**: `3,999 EXC`, `320 SST`, `125 PV`, `45 VIP` (`+14,863 UNLABELED`).
- **Cross-Dataset & `v0.5.0` Calibration Audit**:
  - `VC` vs. `VB` median amplitudes match (`EXC: 74.1 vs. 84.8 µV`, `SST: 56.7 vs. 63.8 µV`, `VIP: 43.3 vs. 43.5 µV`), confirming `v0.5.0` scaling.
  - `VC` vs. `VB` `SST` medians align across waveform duration (`0.358 vs. 0.358 ms`), repolarization slope (`5.54 vs. 5.57`), and cortical depth (`0.540 vs. 0.548`).
  - Within-neuron VB active-vs-passive comparison shows `log10_firing_rate` (`r = 0.845`) and `lvr` (`r = 0.863`) remain rank-stable while `cv_isi` shifts strongly with task state (`r = 0.553`, `Δ = +0.178`).

### Mouse-Grouped LOMO Cross-Validation (`51` Mice)

| Model | 4c Bal. Acc | 4c Macro-F1 | 3c IN Bal. Acc | SST F1 | VIP ROC-AUC | OvR ROC-AUC (EXC / PV / SST / VIP) |
| --- | --- | --- | --- | --- | --- | --- |
| Full (Passive-Matched) | 0.747 | 0.651 | 0.763 | 0.627 | **0.864** | 0.947 / 0.949 / 0.928 / 0.864 |
| Full (Active-VB) | 0.685 | 0.610 | 0.735 | 0.609 | 0.810 | 0.938 / 0.953 / 0.923 / 0.810 |
| No-Depth Multimodal | 0.716 | 0.626 | 0.729 | 0.613 | 0.849 | 0.942 / 0.946 / 0.920 / 0.849 |
| Morphology + Depth Only | 0.614 | 0.518 | 0.657 | 0.532 | 0.734 | 0.916 / 0.936 / 0.867 / 0.734 |
| Waveform Only (No Depth) | 0.593 | 0.501 | 0.618 | 0.502 | 0.662 | 0.916 / 0.932 / 0.844 / 0.662 |

### IBL WT Cross-Lab CCG Validation (`44` Visual Insertions: Strict vs. Expanded `rp_pass_amp35`)

- **`strict_lbl1` (`n = 288` units, `15 L2/3`)**:
  - `morphology_depth_only`: `[[20, 5], [3, 9]]`, OR = `12.0`, Fisher's **`p = 0.00206`** (`4/5 PV`, `4/5 SST` confirmed `INH_CCG`).
  - `waveform_only_no_depth`: `[[21, 6], [2, 8]]`, OR = `14.0`, Fisher's **`p = 0.00232`**.
  - `full_multimodal_passive_matched`: `p = 0.0424`; `full_multimodal_active_vb`: `p = 0.0503`.
- **`strict_plus_rp_amp35` (`n = 518` units, `50 L2/3`)**:
  - `full_multimodal_active_vb`: `[[65, 20], [11, 14]]`, OR = `4.14`, Fisher's **`p = 0.00278`** (`9/10 PV` confirmed `INH_CCG`, outperforming `passive_matched` `p = 0.00648`).
  - `morphology_depth_only`: `[[62, 16], [14, 18]]`, OR = `4.98`, Fisher's **`p = 0.000347`** (`8/12 PV`, `8/11 SST` confirmed `INH_CCG`).
  - `waveform_only_no_depth`: `[[67, 18], [9, 16]]`, OR = `6.62`, Fisher's **`p = 9.99e-5`**.

- See [reports/step2_2/metrics.json](reports/step2_2/metrics.json), [confusion_matrices.png](reports/step2_2/confusion_matrices.png), [laminar_profiles.png](reports/step2_2/laminar_profiles.png), and [ibl_ccg_validation.png](reports/step2_2/ibl_ccg_validation.png). (Earlier baselines preserved in `reports/poc/` and `reports/step2_1/`.)

## Next Steps (Step 2.3 → 2.4)

1. **Step 2.3 — Multimodal Self-Supervised Pretraining (NEMO)**: Jointly pretrain waveform + 3D ACG encoders on unlabeled cortical units across Allen VC+VB (`14,863` units) and IBL WT while preserving a waveform-only control head to eliminate residual `EXC` spillover into `VIP`/`PV`.
2. **Step 2.4 — Frontal WT Validation & ASD Cohort Decoding**: Validate visual → frontal transfer (`ACA`, `PL`, `ILA`, `MOs`) via frontal IBL WT CCGs before decoding *Fmr1*, *Cntnap2*, and *Shank3B* prior-encoding defects.

