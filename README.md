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
