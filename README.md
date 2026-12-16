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
.venv/bin/asd-celltype --config configs/step2_1.yaml inventory
.venv/bin/asd-celltype --config configs/step2_1.yaml download-poc
.venv/bin/asd-celltype --config configs/step2_1.yaml extract-allen
.venv/bin/asd-celltype --config configs/step2_1.yaml extract-ibl
.venv/bin/asd-celltype --config configs/step2_1.yaml train-eval
```

## Step 2.1 Results: Full Allen VC (28 Sessions) & All 44 IBL WT Visual Insertions (`reports/step2_1/`)

- **Allen Visual Coding (28/28 Cre;Ai32 sessions: 8 PV, 12 SST, 8 VIP)**: `10,809` good cortical units → `10,331` curated units (`2,171 EXC`, `142 PV`, `98 SST`, `21 VIP`, `7,899 UNLABELED`).
- **IBL 2025 Autism WT Visual Cortex (44 insertions, 13 subjects)**: `325` `label == 1.0` cortical units → `288` negative-spike units (`1 L1, 15 L2/3, 25 L4, 88 L5, 159 L6`), `100%` `cluster_id`-aligned and CCF-layer depth anchored.
- **Depth Shift Diagnosis Resolved**: Stripping the top-15 headstage-dropout channels plus deep midbrain/thalamic probe trajectories leaves `55.2%` of surviving IBL WT visual units in `L6` (`85.8%` in `L5–L6`), explaining the deeper median depth (`~0.75` vs. Allen `~0.45`) even after CCF layer-anchoring.
- **In-Fold ACG PCA & Depth Ablation**: Compressing 20 `acg1d` bins to 6 in-fold PCs dropped `PV → VIP` misclassification from `10.3%` (`7/68`) to `1.4%` (`2/142`). `full_multimodal` and `no_depth_multimodal` agree on **`99.3%`** (`286/288`) of IBL WT units.

### Allen Leave-One-Mouse-Out (LOMO) Cross-Validation (`28` Mice)

| Model | 4-Class Bal. Acc | 4-Class Macro-F1 | 3-Class IN Bal. Acc | PV vs EXC F1 | OvR ROC-AUC (EXC / PV / SST / VIP) |
| --- | --- | --- | --- | --- | --- |
| Full Multimodal (LGBM+ET, ACG-PCA) | 0.645 | 0.625 | 0.622 | 0.813 (ET: 0.841) | 0.952 / 0.949 / 0.892 / 0.733 |
| No-Depth Multimodal | 0.622 | 0.592 | 0.596 | 0.818 (ET: 0.838) | 0.951 / 0.950 / 0.882 / 0.721 |
| Morphology + Depth Only | 0.581 | 0.545 | 0.545 | 0.816 (ET: 0.829) | 0.933 / 0.931 / 0.858 / 0.538 |
| Waveform Only (No Depth) | 0.562 | 0.527 | 0.504 | 0.818 (ET: 0.824) | 0.935 / 0.927 / 0.855 / 0.486 |

### IBL WT Cross-Lab Validation (`288` Units Across `44` Visual Insertions)

| Model | Predicted WT Proportions (EXC / PV / SST / VIP) | Agreement vs Full | IBL CCG 2x2 (`[[E->E, E->I], [I->E, I->I]]`) | Fisher's $p$ |
| --- | --- | --- | --- | --- |
| Full Multimodal | 82.6% / 11.5% / 5.2% / 0.7% | — | `[[21, 9], [2, 5]]` | `0.0562` |
| No-Depth Multimodal | 82.6% / 11.8% / 4.5% / 1.0% | 99.3% | `[[21, 9], [2, 5]]` | `0.0562` |
| Morphology + Depth Only | 78.8% / 11.5% / 9.0% / 0.7% | 93.1% | `[[21, 6], [2, 8]]` (OR = 14.0) | **`0.00232`** |
| Waveform Only (No Depth) | 79.5% / 12.2% / 7.3% / 1.0% | 94.1% | `[[20, 7], [3, 7]]` (OR = 6.67) | **`0.0198`** |

- See [reports/step2_1/metrics.json](reports/step2_1/metrics.json), [confusion_matrices.png](reports/step2_1/confusion_matrices.png), [laminar_profiles.png](reports/step2_1/laminar_profiles.png), and [ibl_ccg_validation.png](reports/step2_1/ibl_ccg_validation.png). (Phase-1 baseline preserved in `reports/poc/`.)

## Next Steps (Step 2.2 → 2.4)

1. **Step 2.2 — Allen Visual Behavior – Neuropixels (`v0.5.0+`)**: Ingest active-task `Sst` (`434` units) and `Vip` (`27` units) sessions to bridge the passive-vs-task firing-rate gap and expand SST/VIP labels.
2. **Step 2.3 — Multimodal Self-Supervised Pretraining (NEMO)**: Jointly pretrain waveform + 3D ACG encoders on unlabeled Allen + IBL WT units while preserving a waveform-only control head.
3. **Step 2.4 — Frontal WT Validation & ASD Cohort Decoding**: Validate visual → frontal transfer (`ACA`, `PL`, `ILA`, `MOs`) via frontal IBL WT CCGs before decoding *Fmr1*, *Cntnap2*, and *Shank3B* prior-encoding defects.

