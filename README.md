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
.venv/bin/asd-celltype --config configs/poc.yaml inventory
.venv/bin/asd-celltype --config configs/poc.yaml download-poc
.venv/bin/asd-celltype --config configs/poc.yaml extract-allen
.venv/bin/asd-celltype --config configs/poc.yaml extract-ibl
.venv/bin/asd-celltype --config configs/poc.yaml train-eval
```

## Phase-1 Proof-of-Concept Results (`reports/poc/`)

- **Allen Visual Coding (18 Cre;Ai32 sessions: 6 PV, 6 SST, 6 VIP)**: `8,596` good cortical units → `6,522` curated units (`1,594 EXC`, `68 PV`, `17 SST`, `15 VIP`, `4,828 UNLABELED`).
- **Cross-Lab Butterworth Alignment**: Simulating IBL's 300 Hz first-order causal Butterworth filter shifted Allen `EXC` median trough-to-peak duration from `0.658 ms` to `0.521 ms`, matching IBL WT (`0.525 ms`) to within `0.004 ms`.

### Allen Leave-One-Mouse-Out (LOMO) Cross-Validation

| Model | 4-Class Bal. Acc | 4-Class Macro-F1 | 3-Class IN Bal. Acc | PV vs EXC F1 | OvR ROC-AUC (EXC / PV / SST / VIP) |
| --- | --- | --- | --- | --- | --- |
| Full Multimodal (LGBM+ET) | 0.663 | 0.645 | 0.749 | 0.800 (ET: 0.853) | 0.978 / 0.977 / 0.934 / 0.903 |
| Morphology + Depth Only | 0.619 | 0.554 | 0.614 | 0.792 (ET: 0.824) | 0.953 / 0.969 / 0.888 / 0.663 |

### IBL 2025 Autism WT Visual Cortex Transfer (15 WT mice, 155 negative-spike units)

- **Predicted WT Proportions** (`full_balanced_raw`): `83.2% EXC`, `12.3% PV`, `2.6% VIP`, `1.9% SST` (`94.8%` agreement between `full_multimodal` and `morphology_depth_only`).
- **Independent IBL WT CCG Validation**: `14/14` `EXC_CCG` predicted `EXC` and `4/4` predicted `PV` confirmed `INH_CCG` (Fisher's exact `p = 0.00957` for both `full_multimodal` and `morphology_depth_only`).
- See [reports/poc/metrics.json](reports/poc/metrics.json), [confusion_matrices.png](reports/poc/confusion_matrices.png), [laminar_profiles.png](reports/poc/laminar_profiles.png), and [ibl_ccg_validation.png](reports/poc/ibl_ccg_validation.png).

## Next Steps (Phase 2)

1. Add **Allen Visual Behavior – Neuropixels (v0.5.0+)** (`+434 SST`, `+27 VIP` optotagged units) to overcome PoC SST/VIP sample scarcity.
2. Pretrain a multimodal self-supervised encoder (NEMO / C4 VAE) jointly on unlabeled cortical units across Allen and IBL WT mice.
3. Run subtype-resolved prior-encoding and E/I balance analyses across all 62 mice (`WT`, *Fmr1*, *Cntnap2*, *Shank3B*) in visual and frontal cortices, verifying consistency between `full_multimodal` and `morphology_depth_only` assignments.

