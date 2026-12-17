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
| Supplemental Training (NP 1.0) | Allen Visual Behavior – Neuropixels (v0.5.0+) | 23 mice (12 Sst, 11 Vip) | Paired active-task & passive-replay blocks |
| Target ASD Dataset (NP 1.0) | IBL 2025 Autism Release (`angelaki_mouseASD` via `ONE-api`) | 364 insertions, 62 mice (WT, Fmr1, Cntnap2, Shank3B); `309` deduplicated isocortex probes cached (`222` valid probes / `52` mice / `7,152` negative-spike units extracted) | Strips top 15 headstage-dropout channels |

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

# Step 2.3: Multi-view NEMO + 3-way CORAL pretraining & evaluation
.venv/bin/asd-celltype --config configs/step2_3.yaml download-ibl-wt-ctx
.venv/bin/asd-celltype --config configs/step2_3.yaml extract-ibl-wt-ctx
.venv/bin/asd-celltype --config configs/step2_3.yaml extract-nemo-tensors
.venv/bin/asd-celltype --config configs/step2_3.yaml pretrain-nemo
.venv/bin/asd-celltype --config configs/step2_3.yaml eval-nemo

# Stage 2.4a: INLP domain-debiasing ablation & blinded WT frontal gate (WT-only)
.venv/bin/asd-celltype --config configs/step2_4a.yaml stage2-4a

# Stage 2.4b: ASD cohort unblinding (WT, Fmr1, Cntnap2, Shank3B)
.venv/bin/asd-celltype --config configs/step2_4b.yaml download-asd-cohort
.venv/bin/asd-celltype --config configs/step2_4b.yaml extract-asd-cohort
.venv/bin/asd-celltype --config configs/step2_4b.yaml run-stage2-4b

# Stage 2.5: Hardened MixedLM + 5,000 mouse permutations, rate-invariant CCG audit, & population prior decoding
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/asd-celltype --config configs/step2_5.yaml run-stage2-5

# Stage 2.6: Behavioral subjective-prior modeling & pre-registered 12-contrast panel
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/asd-celltype --config configs/step2_6.yaml run-stage2-6

# Stage 2.7: Stimulus kernels, 2D neuronal heatmaps, & EXC*INH cross-correlation / modulation
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/asd-celltype --config configs/step2_7.yaml run-stage2-7

# Stage 2.8: Mechanistic audits (Fmr1 state sync, Frontal raw Hz/RT controls, & Visual PV lag)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/asd-celltype --config configs/step2_8.yaml run-stage2-8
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

## Step 2.3 Results: Multi-View NEMO + 3-Way CORAL Pretraining (`reports/step2_3/`)

- **WT-Only Unlabeled Tensor Pool (`21,184` cortical units; zero ASD genotypes)**:
  - `10,331` Allen VC + `9,021` Allen VB (`v0.5.0`) + `1,832` IBL WT across **86 WT isocortical insertions** (visual + frontal).
  - Canonical `(2, 11, 61)` 2D waveform patches (`[-100, +100] µm` peak-centered NP 1.0 neighborhood, 300 Hz causal Butterworth aligned) + `(10, 40)` 3D ACG tensors.
- **Multi-View Contrastive + 3-Way CORAL Pretraining (`35` epochs, CPU PyTorch)**:
  - Within-modality SimCLR (`wf_top1 = 1.00`, `acg_top1 = 0.99` using paired active/passive VB blocks) + cross-modal CLIP (`512`-way retrieval `top1 = 0.191`, `top5 = 0.449`) + VICReg variance floor (`std = 0.87 / 0.86`).
  - Within-neuron Allen VB active-vs-passive ACG embedding cosine similarity = **`0.887`**.

### 51-Mouse LOMO Cross-Validation (`4,489` Curated Units, `cv_isi` Dropped, Logit-Adjusted + Nested OOF Calibration)

| Model | 4c Macro-F1 | PV vs EXC F1 | SST F1 (PR-AUC) | VIP F1 (ROC-AUC) | OvR ROC-AUC (EXC / PV / SST / VIP) |
| --- | --- | --- | --- | --- | --- |
| `baseline_step2_2_tuned` (Cal) | 0.677 | 0.754 | 0.649 (0.672) | 0.408 (0.893) | 0.944 / 0.957 / 0.933 / 0.893 |
| `nemo_wf_only` (Raw, Zero ACG/Depth) | 0.682 | 0.671 | 0.722 (0.765) | 0.460 (0.881) | 0.946 / 0.944 / 0.941 / 0.881 |
| `nemo_multimodal_no_depth` (Cal) | 0.732 | 0.802 | 0.754 (0.787) | 0.454 (0.865) | 0.954 / 0.965 / 0.953 / 0.865 |
| `nemo_multimodal_plus_depth` (Cal) | 0.732 | 0.817 | 0.770 (0.800) | 0.431 (0.854) | 0.957 / 0.973 / 0.955 / 0.854 |
| `stacked_wf_only` (Cal, Zero ACG/Depth) | 0.678 | 0.689 | 0.726 (0.754) | 0.430 (0.876) | 0.942 / 0.940 / 0.936 / 0.876 |
| `stacked_multimodal_no_depth` (Cal) | **0.759** | **0.822** | 0.748 (0.778) | 0.550 (0.892) | 0.959 / **0.977** / 0.955 / 0.892 |
| `stacked_multimodal_plus_depth` (Raw / Cal) | **0.763** / 0.754 | 0.774 / 0.816 | 0.762 / 0.759 (**0.805**) | **0.579** / 0.545 (**0.905**) | **0.962** / 0.970 / **0.959** / **0.905** |
| `stacked_multimodal_act_plus_depth` (Cal) | **0.759** | 0.808 | **0.781** (0.792) | 0.527 (0.888) | 0.958 / 0.974 / 0.955 / 0.888 |

### IBL WT Cross-Lab CCG Validation (`44` Visual Insertions: `strict_plus_rp_amp35`, `n = 518`)

- `stacked_wf_only` (Cal, firing-rate & depth free): `[[72, 23], [4, 11]]`, OR = **`8.61`**, Fisher's **`p = 3.47e-4`** (`strict_lbl1`: OR = `12.22`, `p = 0.0211`).
- `stacked_multimodal_no_depth` (Raw): `[[72, 23], [4, 11]]`, OR = **`8.61`**, Fisher's **`p = 3.47e-4`** (`8/9 PV` confirmed `INH_CCG`; calibrated OR = **`8.76`**, `p = 1.16e-3`).
- `stacked_multimodal_plus_depth` (Raw / Cal): OR = `7.50` (`p = 1.03e-3`) / `6.48` (`p = 2.92e-3`).
- **Circularity Control Agreement (`stacked_wf_only` vs `stacked_multimodal`)**: **`90.0%`** (`0.8996`) on `strict_plus_rp_amp35` (`n = 518`) and **`92.0%`** (`0.9201`) on `strict_lbl1` (`n = 288`).
- See [reports/step2_3/metrics.json](reports/step2_3/metrics.json), [nemo_pretraining_curves.png](reports/step2_3/nemo_pretraining_curves.png), [embedding_alignment.png](reports/step2_3/embedding_alignment.png), [confusion_matrices.png](reports/step2_3/confusion_matrices.png), [ibl_ccg_validation.png](reports/step2_3/ibl_ccg_validation.png), and [laminar_profiles.png](reports/step2_3/laminar_profiles.png).

## Stage 2.4a Results: INLP Nullspace Debiasing & Blinded WT Frontal Validation (`reports/step2_4a/`)

- **INLP Domain Subspace Sweep (`n_iters = 0..4` on frozen WT embeddings; zero retraining)**:
  - **Promoted `n_iters = 4`** (`8` linear domain directions removed independently from `emb_wf` and `emb_acg`):
    - Linear domain probe AUC edged down (`0.999 -> 0.978` Allen vs IBL, `0.972 -> 0.951` VC vs VB), while IBL WT visual transfer improved cleanly: `nemo_multimodal_no_depth` `PV` fraction recovered (`4.4% -> 6.6%`), `stacked_multimodal_no_depth` (`Cal`) rose from `OR = 8.76 (p = 1.16e-3, PV = 3.5%)` to **`OR = 9.82 (p = 1.11e-4, PV = 5.4%)`**, and `stacked_wf_only_raw` jumped from `OR = 7.50` to **`OR = 11.64 (p = 1.18e-4)`**.
- **Blinded WT Frontal Cortex Gate (`25` WT Frontal Probes / `12` WT Mice; No-Depth Models Only — **ALL GATES PASSED**)**:
  - **`wt_frontal_all` (`n = 991` expanded / `n = 684` strict)**:
    - `stacked_multimodal_no_depth_raw`: `[[170, 33], [7, 21]]`, **OR = `15.45`**, Fisher's **`p = 5.87e-10`** (`12/14` `PV` = `85.7%`, `8/13` `SST` = `61.5%`, `1/1` `VIP` confirmed `INH_CCG`); **`strict_lbl1`: OR = `16.79`, `p = 6.47e-4`**.
    - `stacked_wf_only` (`raw` / `cal`): **OR = `10.98` (`p = 2.12e-8`)** / **OR = `9.82` (`p = 5.35e-8`)** (`strict_lbl1`: `OR = 13.29`, `p = 1.22e-3`).
    - Proportions (`MM_raw`): `EXC = 86.8%`, `PV = 4.8%`, `SST = 7.4%`, `VIP = 1.0%` (`L2/3` is `1.7%` in frontal vs `9.7%` in visual cortex due to deep L5–L6 probe targeting).
    - Circularity agreement (`stacked_wf_only_cal` vs `stacked_mm_no_depth_raw`): **`92.2%`** (`broad EXC-vs-INH`: **`96.6%`**); `strict_lbl1`: **`92.7%`**.
  - **`wt_prefrontal_mos` (`ACA`, `PL`, `ILA`, `MOs`, `ORB`, `FRP`, `n = 827`)**:
    - `stacked_multimodal_no_depth_raw`: **OR = `14.80`**, Fisher's **`p = 2.94e-9`** (`MOs` `n = 432`: OR = `58.67, p = 1.75e-7`; `ACA` `n = 395`: OR = `7.35, p = 1.66e-3`); circularity agreement **`92.1%`**.
- See [reports/step2_4a/metrics.json](reports/step2_4a/metrics.json), [inlp_ablation.png](reports/step2_4a/inlp_ablation.png), [frontal_wt_ccg_validation.png](reports/step2_4a/frontal_wt_ccg_validation.png), and [frontal_vs_visual_proportions.png](reports/step2_4a/frontal_vs_visual_proportions.png).

## Stage 2.4b Results: ASD Cohort Unblinding & Mouse-Clustered Neurobiology (`reports/step2_4b/`)

- **Full Isocortical ASD Cohort (`ibl_asd_all_ctx_units.parquet`)**:
  - `320` cortical probe entries across `170` unique sessions downloaded (`0` probe errors, `4` missing trial tables); deduplicated across dual `iblsorter`/`pykilosort` sortings to `309` unique `(eid, probe)` insertions (`Fmr1: 91`, `WT: 86`, `Cntnap2: 66`, `Shank3B: 66`).
  - Extracted **`7,152`** negative-spike cortical units (`strict_lbl1 = 4,295`) across **`52` mice** / **`222` valid probes** (`WT: 1,832 / 14m`, `Fmr1: 1,837 / 13m`, `Cntnap2: 1,722 / 11m`, `Shank3B: 1,761 / 14m`) + **`2,307` monosynaptic CCG edges**, scored strictly with **frozen** WT-trained NEMO + `INLP k=4` + locked `stacked_multimodal_no_depth_raw` (`mm_raw`) and `stacked_wf_only_raw` (`wf_raw`) heads.

### Gate 2.4b-1 — Per-Genotype Classifier Integrity & Circularity Audit (**PASSED**)

- **Independent Per-Genotype CCG Validation (`All_Cortex`, `mm_raw` / `wf_raw`)**:
  - `WT` (`n = 1,832, 14m`): `MM OR = 10.49` (`p = 5.67e-12`, `[[258, 76], [11, 34]]`), `WF OR = 8.81` (`p = 4.78e-11`); 4-class agreement `91.2%` (`broad = 94.9%`); `EXC = 85.9%`, `PV = 5.2%`, `SST = 7.8%`, `VIP = 1.2%`.
  - `Fmr1` (`n = 1,837, 13m`): `MM OR = 11.13` (`p = 1.28e-10`, `[[271, 35], [16, 23]]`), `WF OR = 11.92` (`p = 5.90e-11`); 4-class agreement `92.2%` (`broad = 94.4%`); `EXC = 87.6%`, `PV = 3.3%`, `SST = 8.5%`, `VIP = 0.7%`.
  - `Cntnap2` (`n = 1,722, 11m`): `MM OR = 13.24` (`p = 6.23e-14`, `[[254, 81], [9, 38]]`), `WF OR = 6.03` (`p = 7.32e-9`); 4-class agreement `90.7%` (`broad = 93.2%`); `EXC = 85.6%`, `PV = 3.9%`, `SST = 9.2%`, `VIP = 1.3%`.
  - `Shank3B` (`n = 1,761, 14m`): `MM OR = 20.47` (`p = 2.71e-20`, `[[319, 67], [10, 43]]`), `WF OR = 11.50` (`p = 4.44e-15`); 4-class agreement `91.4%` (`broad = 94.7%`); `EXC = 87.7%`, `PV = 4.9%`, `SST = 6.2%`, `VIP = 1.2%`.
- **Region Split (`mm_raw`)**: `Frontal_All` passes strongly in every strain (`WT OR = 14.37, p = 2.66e-9`; `Fmr1 OR = 14.71, p = 5.81e-10`; `Cntnap2 OR = 10.21, p = 2.36e-5`; `Shank3B OR = 18.43, p = 9.75e-12`); `Visual` passes in `WT` (`OR = 9.33, p = 3.55e-4`), `Cntnap2` (`OR = 14.06, p = 8.70e-5`), and `Shank3B` (`OR = 24.00, p = 3.05e-6`), with small sample size in `Fmr1 Visual` (`n = 245`, `37` CCG units: `OR = 3.13, p = 0.291`).
- **CCG-Verified Spike-Shape Invariance**: Across all 18 MixedLM tests (`wf_duration_ms`, `wf_repolarization_slope`, `wf_halfwidth_ms` on `EXC_CCG` and `INH_CCG` units), **`0/18` reached BH-FDR significance** (`min q = 0.814`, e.g., `INH_CCG wf_duration_ms Cntnap2`: `beta = +0.0560, p = 0.0917, q = 0.814`).

### Gate 2.4b-2 — Mouse-Clustered MixedLM Neurobiology (`1 | subject`, `probe_uid` nested; 200 IBL Pseudosessions)

- **BH-FDR Significant Findings (`q < 0.05`) — Local Visual Synaptic CCG Strength (`Test A3`, `edge_strength |z|`)**:
  - `Visual INH->EXC` in `Cntnap2`: **`beta = +1.865 ± 0.525, p = 3.80e-4, q = 6.46e-3`** (`mut_mean = 7.44` vs `wt_mean = 5.29`, Mann–Whitney `p = 9.52e-3`, `18` edges / `4` mice vs `12` / `6m`).
  - `Visual EXC->INH` in `Fmr1`: **`beta = +34.526 ± 11.137, p = 1.94e-3, q = 1.65e-2`** (`mut_mean = 63.49` vs `wt_mean = 34.16`, `mw_p = 0.0849`, `17` edges / `3` mice vs `23` / `8m`; interpret cautiously given `n = 3` mutant mice).
- **Unit-Level Test A (Firing Rate, `LV_R`, `burst_index_6ms`) & Probe E:I Ratios (`0` BH-FDR `q < 0.05` hits; `min q = 0.301` / `0.646`)**:
  - Nominal trends replicating across `mm_raw`, `wf_raw`, and `strict_lbl1` (`p < 0.05` in all three):
    - `Fmr1 Frontal_All EXC log10_firing_rate`: `beta = -0.140 ± 0.056, p = 1.29e-2, wf_p = 1.78e-2, strict_p = 5.94e-3, q = 0.301` (`ACA EXC`: `beta = -0.152, p = 1.51e-2`).
    - `Cntnap2 MOs EXC log10_firing_rate`: `beta = +0.145 ± 0.050, p = 3.66e-3, wf_p = 1.05e-2, strict_p = 1.46e-2, q = 0.301`.
  - Nominal probe E:I ratio trend: `Cntnap2 ACA log_ei_pv` (`beta = +0.355, p = 0.0257, q = 0.646`).
- **Unit-Level Test B (200-Pseudosession Drift-Corrected Block-Prior Encoding) & `Visual × Frontal` Interactions (`0` BH-FDR `q < 0.05` hits; `min q = 0.147` / `0.295`)**:
  - Nominal `mm_raw` + `wf_raw` replicated trends:
    - `Shank3B Frontal_All INH` low-contrast prior `z`: `beta = -0.355 ± 0.120, p = 3.11e-3, wf_p = 6.95e-3, q = 0.161` (`MOs INH`: `beta = -0.293, p = 7.68e-3, wf_p = 1.96e-4`; `Frontal PV`: `beta = -0.357, p = 2.27e-2, wf_p = 8.88e-4`; `Frontal SST`: `beta = -0.353, p = 1.13e-2, wf_p = 2.24e-2, strict_p = 0.379`).
    - `Cntnap2 MOs EXC` pre-stimulus prior `sig` fraction: `beta = -0.037 ± 0.012, p = 1.90e-3, wf_p = 4.48e-3, strict_p = 0.0815, q = 0.147`.
    - `Shank3B MOs EXC` high-contrast prior `z`: `beta = -0.514 ± 0.187, p = 5.98e-3, wf_p = 4.90e-3, strict_p = 0.0204, q = 0.170`.
    - `Fmr1 ACA EXC` low-contrast prior `z`: `beta = +0.197 ± 0.075, p = 8.79e-3, wf_p = 1.78e-2, strict_p = 0.0112, q = 0.170`.
  - Nominal `Visual × Frontal` interactions (`p < 0.05`): `Cntnap2 PV` low-contrast (`beta = -0.766, p = 0.0154`), `Shank3B SST` low-contrast (`beta = -0.710, p = 0.0164`), `Cntnap2 INH` pre-stim `sig` (`beta = +0.0617, p = 0.0364`).
  - Exploratory `VIP`: `Shank3B Visual VIP` pre-stimulus prior `z` (`beta = -1.097, p = 0.0436, wf_p = 0.0359`).
- See [reports/step2_4b/integrity_audit.json](reports/step2_4b/integrity_audit.json), [neurobiology_results.json](reports/step2_4b/neurobiology_results.json), [summary_tables.md](reports/step2_4b/summary_tables.md), [integrity_audit.png](reports/step2_4b/integrity_audit.png), [test_a_firing_ei_balance.png](reports/step2_4b/test_a_firing_ei_balance.png), and [test_b_prior_encoding_by_celltype.png](reports/step2_4b/test_b_prior_encoding_by_celltype.png).

## Stage 2.5 Results: Hardened MixedLM+Permutations, Rate-Invariant CCG Audit, & Population Prior Decoding (`reports/step2_5/`)

Stage 2.5 re-analyzed all cached Stage 2.4b spike trains, trial tables, `2,307` CCG edges, and `7,152` unit predictions with four statistical and methodological upgrades (zero new downloads):

1. **Degenerate `MixedLM` Singular-Boundary Guard + 5,000-Shuffle Mouse Permutations**:
   - Rescued all **`9` Stage 2.4b zeroed boundary victims** (e.g., `ACA SST highc Shank3B`: `-0.00 -> +0.7814, perm_p = 0.152`; `Visual EXC lowc Fmr1`: `-8.77e-16 -> +0.0200, perm_p = 0.474`), plus boundary rejections inside Test A (`7`), unit side-controlled Test B (`1`), and unit pop-axis projections (`19`).
   - Mouse-level permutations (`perm_p` / `perm_q`) caught anti-conservative small-cluster `mixedlm_nested` Wald artifacts (such as `MOs log_ei_sst Fmr1`: MixedLM `q = 3.68e-64` vs `perm_p = 0.100`, `perm_q = 0.857`; `ACA ALL zero_contrast Fmr1`: `q = 4.48e-5` vs `perm_p = 0.427`, `perm_q = 0.987`). Across all **10 confirmatory families**, **`0` contrasts passed permutation BH-FDR (`perm_q < 0.05`)**, establishing exact statistical calibration at `n = 11–14` mice/strain.
2. **Rate-Invariant Monosynaptic CCG Efficacy Audit (Zero Perm-FDR Hits)**:
   - Confirmed strong firing-rate scaling of raw `EXC abs_z` (`Spearman vs sqrt(expected) = +0.673`, `vs log10(pre_fr) = +0.329`, `vs log10(post_fr) = +0.370`), whereas `INH frac_supp_win` reduced `log10(pre_fr)` correlation to `-0.079`.
   - Under mouse permutations and rate-invariant efficacy, Stage 2.4b's two BH-FDR `abs_z` hits attenuated cleanly:
     - **`Fmr1 Visual EXC->INH`** (`n = 3` mutant mice): `abs_z` `perm_p = 0.1455` (`LOMO max_perm_p = 0.311`); rate-invariant `trans_prob` (`beta = -0.0047, perm_p = 0.970`) and `log10_trans_prob` (`beta = -0.0235, perm_p = 0.982`) showed no synaptic gain shift.
     - **`Cntnap2 INH->EXC`**: `abs_z` stayed nominally elevated under mouse permutations (`Visual`: `perm_p = 9.52e-3`, `LOMO max_perm_p = 0.0476`; `Frontal_All`: `perm_p = 1.59e-2`, `LOMO max_perm_p = 0.0571`), but attenuated with firing-rate covariates (`rate_cov_p = 0.323` / `0.261`) and on rate-invariant `frac_supp_peak` (`Visual`: `beta = +0.122, perm_p = 0.295`; `Frontal_All`: `beta = +0.029, perm_p = 0.683`).
3. **Side-Controlled Population Prior Decoding (`5`-Fold Ridge vs `200` Truncated-Exp Pseudosessions, `[20, 100]` Rejection-Sampled)**:
   - **WT Visual vs Frontal Baseline (`mm_raw`)**: Stripping the stimulus-side confound reduced baseline inflation while preserving higher WT Frontal decoding across `ALL` (`prestim`: `+0.0801 (15.0% sig)` vs `+0.0583 (4.8%)`; `stim_side_ctrl`: `+0.0655 (10.0%)` vs `+0.0249 (0.0%)`; `zero_contrast`: `+0.0539 (11.1%)` vs `+0.0240 (0.0%)`; `perm_p = 0.385–0.736`).
   - **Nominal Genotype Trends (`perm_p < 0.05`, `perm_q >= 0.168`) & Unit-Matched `INH` vs `EXC`**:
     - `Cntnap2` (`mm_raw`): nominal divergence on `stim_side_ctrl INH` between `Visual` (`beta = -0.0653, perm_p = 0.0427`) and `ACA` (`beta = +0.0806, perm_p = 0.0476`); within-session paired `INH - EXC_matched` in `ACA stim_side_ctrl` was `+0.0926` (`one_sample_signflip_p = 0.032`, `vs_wt_perm_p = 0.0649`, `7` sessions / `6` mice); `wf_raw Visual INH zero_contrast`: `beta = +0.2438, perm_p = 1.20e-3`.
     - `Fmr1`: replicated lower `ACA EXC` firing (`beta = -0.1851, perm_p = 1.62e-2`, `wf_raw` & `strict_lbl1` matched), higher `Frontal_All` / `ACA EXC zero_contrast` univariate `z_absr` (`perm_p = 9.40e-3` / `2.46e-2`, `wf_raw` & `strict` matched), lower `Frontal PV` & `ACA SST` pre-stim pop-axis projection (`perm_p = 2.02e-2` / `1.80e-3`), and higher `ACA EXC_matched` pre-stim decoding (`wf_raw`: `beta = +0.0629, perm_p = 0.049`).
     - `Shank3B`: nominal `Frontal_All PV` `lvr` elevation (`beta = +0.0774, perm_p = 4.60e-2`, `strict` matched) and `wf_raw` nominal `MOs INH zero_contrast` shift (`perm_p = 0.076`).
   - **`Cntnap2 INH_CCG` Boundary Audit**: On strict `INH_CCG` waveforms (`n = 23` `Cntnap2`), hardened contrasts showed no significant kinetic drift (`wf_duration_ms beta = +0.1237, perm_p = 0.705`; `wf_repolarization_slope beta = -0.591, perm_p = 0.888`), supporting broad `INH` + subtype reporting (`Visual PV = 2.18%` vs `7.34%` WT, `Visual INH = 10.65%` vs `16.99%` WT).
- See [reports/step2_5/stage2_5_results.json](reports/step2_5/stage2_5_results.json), [summary_tables.md](reports/step2_5/summary_tables.md), [stage2_5_synaptic_efficacy_audit.png](reports/step2_5/stage2_5_synaptic_efficacy_audit.png), [stage2_5_population_prior_decoding.png](reports/step2_5/stage2_5_population_prior_decoding.png), and [stage2_5_unit_axis_and_firing_hardened.png](reports/step2_5/stage2_5_unit_axis_and_firing_hardened.png).

## Stage 2.6 Results: Behavioral Subjective-Prior Decoding & Pre-Registered 12-Contrast Panel (`reports/step2_6/`)

Stage 2.6 fitted per-mouse causal trial-history subjective-prior models (`action` and motor-free `stimulus-side` exponential kernels) across `51` mice / `140` cortical sessions (`4,746` decoding rows), eliminated the 1-row-per-probe `mixedlm_nested` collinearity bug (adding a `0.20×–5.0×` Hessian SE sanity guard in `mixed_effects.py`), and tested a pre-registered 12-contrast confirmatory panel (`Visual`, `Frontal` × `EXC`, `INH` × 3 genotypes) against `200` forward-simulated behavioral pseudosessions:

1. **Behavioral Subjective-Prior Fits (`51` Mice)**:
   - Every strain showed strong positive action-kernel log-likelihood gain over no-prior psychometric fits (`act_delta_ll_per_trial`: `WT = +0.0487`, `Fmr1 = +0.0452`, `Cntnap2 = +0.0758`, `Shank3B = +0.0584` nats/trial; `act_alpha = 0.200–0.303`, `act_beta_prior = +3.22 to +6.04`, empirical `0%`-contrast bias shift = `+0.193 to +0.255`), consistently outperforming the stimulus-only kernel (`+0.0132 to +0.0248` nats/trial).
   - Across `21` mutant-vs-WT behavioral contrasts, `0/21` reached `perm_p < 0.05` (`min perm_p = 0.0868`, `min perm_q = 0.774`).
2. **Pre-Registered 12-Contrast Confirmatory Panel (`prestim_act delta_r`, `mm_raw` & `wf_raw`)**:
   - **Confirmatory Outcome**: **`0/12`** reached BH-FDR (`min perm_q_12 = 0.8326`, `min q_12 = 0.9705`), with clean agreement between asymptotic Wald `p` and mouse permutation `perm_p` (`Visual EXC Fmr1`: `p = 0.964, perm_p = 0.772`).
   - Closest trend: `Frontal EXC` in **`Shank3B`** (`mm_raw beta = -0.0526 ± 0.0320, perm_p = 0.0694, perm_q_12 = 0.8326`, replicated under `wf_raw`: `beta = -0.0550, perm_p = 0.0334`, `7 mut / 11 WT` mice).
   - In WT mice (`0%`-contrast `INH`), `Frontal` exceeded `Visual` subjective-prior decoding (`+0.1133 (23.1% sig)` vs `-0.1132 (0.0% sig)`, `perm_p = 4.20e-3`), though overall `prestim_act` subjective-prior decoding had lower SNR in Visual (`+0.0356`) than Stage 2.5 objective blocks (`+0.0583`).
3. **Secondary Panels (`0` Perm-FDR Hits; `min perm_q = 0.615–0.824`)**:
   - **`Region × Genotype` Interactions**: `0/12` nominal (`perm_p < 0.05`) hits.
   - **Nominal Secondary Exploratory Leads (`perm_p < 0.05`, unadjusted)**: `Visual INH side_ctrl_act Shank3B` (`beta = +0.1021, perm_p = 0.0174`), `Visual INH zero_c_act Cntnap2` (`+0.1943, perm_p = 0.0117`), `MOs EXC zero_c_act Cntnap2` (`+0.1214, perm_p = 0.0140`), `ACA ALL / INH zero_c_act Fmr1` (`-0.1084 / -0.1599, perm_p = 0.0340 / 0.0495`), and `Frontal_All EXC subj_axis_prestim_stim_delta_r Cntnap2` (`-0.0149, perm_p = 0.0054`); paired `ACA prestim_stim` `INH - EXC_matched = +0.0994` in `Cntnap2` (`signflip_p = 0.0320`), `ACA prestim_act` `vs_wt = -0.1157` in `Shank3B` (`perm_p = 0.0397`); exploratory `VIP`: `Frontal_All Cntnap2` (`beta = +0.0515, perm_p = 0.0433`).
- See [reports/step2_6/stage2_6_results.json](reports/step2_6/stage2_6_results.json), [summary_tables.md](reports/step2_6/summary_tables.md), [stage2_6_behavior_subjective_prior.png](reports/step2_6/stage2_6_behavior_subjective_prior.png), [stage2_6_confirmatory_12_panel.png](reports/step2_6/stage2_6_confirmatory_12_panel.png), and [stage2_6_controls_and_unit_axes.png](reports/step2_6/stage2_6_controls_and_unit_axes.png).

## Stage 2.7 Results: Stimulus-Response Kernels, 2D Colored Neuronal Images, & `EXC × INH` Kernel Interactions (`reports/step2_7/`)

Stage 2.7 computed trial-aligned stimulus-response kernels (`[-0.20, +0.40 s]`, `10 ms` & `2 ms` resolution), `9 × 60` hemisphere-aligned contrast × time surfaces, `EXC`-kernel ★ `INH`-spike lag cross-correlations (`[-100, +100 ms]`), contrast-matched shift-corrected `40 × 40` JPSTHs, and inhibitory-conditioned `EXC` response kernels across **`5,675` units** (`1,684` Visual, `3,991` Frontal across `49` mice; `552` probe interaction rows):

1. **Permutation BH-FDR Significant Finding (`perm_q < 0.05`) — Elevated Pre-Stimulus `SST`/`INH → Early EXC` Gain Coupling in `Fmr1` Frontal Cortex (Family 3, `72` tests)**:
   - **`Frontal SST pre_inh_mod_early_exc` (`Fmr1` vs. `WT`)**: **`beta = +0.2034 ± 0.0479`, `p = 2.21e-5`, `perm_p = 2.00e-4`, `perm_q = 0.0144`** (`WT mean = +0.1215` across `9` mice vs. `Fmr1 = +0.3245` across `11` mice; replicated under firing-rate-free `wf_raw`, `perm_p = 0.0178`).
   - Converges across frontal inhibitory classes in `Fmr1`: `Frontal INH` (`WT = +0.1875` vs. `Fmr1 = +0.3408`, `beta = +0.1545, perm_p = 2.20e-3`, `wf_raw perm_p = 2.40e-3`) and `Frontal PV` (`WT = +0.1933` vs. `Fmr1 = +0.3757`, `beta = +0.1828, perm_p = 0.0138`, `wf_raw perm_p = 1.00e-3`), indicating nearly 2× stronger coupling between pre-stimulus inhibitory tone and early `[0.03, 0.12 s]` excitatory surge in `Fmr1` frontal cortex.
2. **Unadjusted Nominal Trends (`perm_p < 0.05`, `perm_q >= 0.11` across Families 1–3)**:
   - **Visual `EXC-Kernel ★ PV-Kernel` Lag Shift (`kernel_xcorr_lag_ms`, Family 2 `162` tests, `0` perm-FDR hits)**: `WT` Visual `PV` peaks ahead of `EXC` (`-34.5 ms`, `11` mice), whereas all three ASD strains shift later relative to `EXC`: `Shank3B` (`+4.4 ms, perm_p = 1.83e-3, perm_q = 0.243`), `Cntnap2` (`+4.5 ms, perm_p = 3.00e-3, perm_q = 0.243`), and `Fmr1` (`+19.0 ms, perm_p = 8.06e-3`, `wf_raw perm_p = 1.40e-3`).
   - **`Shank3B` Frontal Kinetics & Late Inhibitory Suppression**: Faster `Frontal EXC peak_latency_ms` (`149.5 -> 122.8 ms, perm_p = 1.40e-3`, `wf_raw perm_p = 4.00e-3`), narrower `fwhm_ms` (`132.5 -> 111.4 ms, perm_p = 0.0110`), and stronger late-response suppression following early `INH`/`SST` spiking (`Frontal INH high_minus_low_early_inh_late_z`: `WT = +1.866` vs. `Shank3B = +0.330, perm_p = 4.60e-3`, `wf_raw perm_p = 0.0168`).
   - **`Cntnap2` Frontal Early Hyper-Response & Residual Coupling**: Higher `Frontal EXC evoked_early_z` (`+0.633 -> +2.099, perm_p = 0.0142`, `wf_raw perm_p = 9.00e-3`), higher shift-corrected `Frontal INH jpsth_diag_evoked` (`+0.184 -> +0.278, perm_p = 0.0360`, `wf_raw perm_p = 0.0172`), and elevated `resid_xcorr_fb_evoked` (`perm_p = 0.0380`, `wf_raw perm_p = 0.0230`).
- See [reports/step2_7/stage2_7_results.json](reports/step2_7/stage2_7_results.json), [summary_tables.md](reports/step2_7/summary_tables.md), and 2D colored figures: [stage2_7_2d_neuron_response_heatmaps.png](reports/step2_7/stage2_7_2d_neuron_response_heatmaps.png), [stage2_7_2d_contrast_time_kernels.png](reports/step2_7/stage2_7_2d_contrast_time_kernels.png), [stage2_7_2d_contrast_time_kernels_frontal.png](reports/step2_7/stage2_7_2d_contrast_time_kernels_frontal.png), [stage2_7_exc_inh_kernel_xcorr_jpsth.png](reports/step2_7/stage2_7_exc_inh_kernel_xcorr_jpsth.png), and [stage2_7_inh_modulated_exc_kernels.png](reports/step2_7/stage2_7_inh_modulated_exc_kernels.png).

## Stage 2.8 Results: Mechanistic Verification Audits (`reports/step2_8/`)

Stage 2.8 ran three targeted mechanistic controls across `129` sessions, `5,675` units, and `552` probe interaction rows to resolve the Stage 2.7 leads:

1. **Audit 1 — `Fmr1` `Frontal SST pre_inh_mod_early_exc` Reflects Shared Pre-Stimulus State Synchronization (Not Causal Pre-Stimulus Inhibitory Gating)**:
   - Reproducing `m0_beta_pre_inh` confirms the `Fmr1 Frontal SST` effect (`+0.2074 ± 0.0497`, `perm_p = 2.00e-4`, `perm_q = 0.0252`, `LOMO max_perm_p = 1.00e-3`, `wf_raw perm_p = 0.0164`).
   - Controlling for baseline `pre_exc` and trial drift (`m1_beta_pre_inh_ctrl`) **collapses the partial inhibitory slope to null** across `SST` (`+0.0428, perm_p = 0.265`, LOMO `max perm_p = 0.495`), `INH` (`+0.0208, perm_p = 0.658`), and `PV` (`+0.0200, perm_p = 0.620`), as does regressing pure evoked jump `early_exc - pre_exc` (`m2_beta_pre_inh_on_delta_exc`: `SST = -0.0252, perm_p = 0.615`). Pre-stimulus E–I synchrony (`m3_pre_ei_sync`) trends higher in `Fmr1` (`SST = +0.357` vs `WT +0.219`, `perm_p = 0.0594`), while `early_inh_on_late_delta_exc` also trends more negative (`SST = -0.229` vs `-0.123`, `beta = -0.1023, perm_p = 0.0278`, `wf_raw perm_p = 0.0466`).
2. **Audit 2 — `Shank3B` and `Cntnap2` Frontal Kinetics Survive Raw `ΔFR (Hz)`, Pre-Movement Masking, & Behavioral RT Controls**:
   - **Behavioral RT & Go-Cue**: `0/15` timing contrasts reached `perm_p < 0.05` (`median_rt`: `WT = 197.9 ms`, `Fmr1 = 181.2 ms`, `Cntnap2 = 193.1 ms`, `Shank3B = 201.3 ms`, `perm_p = 0.54–0.92`; `gocue_offset = +0.96 to +0.97 ms`).
   - **`Cntnap2` Early Frontal Hyper-Excitability (Real in Raw `ΔHz` & Pre-Movement Bins)**: `Frontal EXC evoked_early_hz` (`+0.99 -> +2.88 Hz, perm_p = 0.0238`, `wf_raw perm_p = 0.0142`), `premove_early_hz` (`+0.95 -> +2.68 Hz, perm_p = 0.0242`, `wf_raw perm_p = 0.0160`), `floored_early_z` (`+0.48 -> +1.61 Z, perm_p = 0.0208`), RT-controlled `evoked_early_z` (`beta = +1.147, perm_p = 7.40e-3`), and `Frontal PV premove_early_hz` (`+5.29 -> +13.36 Hz, perm_p = 0.0190`).
   - **`Shank3B` Faster Frontal Peak & Collapsed Late `PV` Sustainment**: `Frontal EXC peak_latency_ms` holds with RT covariate (`beta = -20.37 ms, perm_p = 9.80e-3`) and strictly pre-movement (`premove_peak_latency_ms beta = -12.24 ms, perm_p = 0.0412`); in raw `ΔHz`, `Frontal PV` drops from sustained WT firing (`+11.97 Hz` late-minus-early `suppression_hz`) to transient collapse in `Shank3B` (`-1.66 Hz, beta = -8.88 Hz, perm_p = 0.0260`; `floored_late_z`: `10.24 -> 0.84, perm_p = 0.0233`; `premove_peak_latency_ms beta = -25.99 ms, perm_p = 0.0413`).
3. **Audit 3 — Convergent `Visual PV` Lag Shift Is Sustained-Window Specific (`All_ASD vs. WT` Perm-FDR `q = 0.0012`)**:
   - Across `[-0.10, +0.35 s]`, pooled `All_ASD` vs. `WT` `Visual PV kernel_xcorr_lag_ms` clears BH-FDR at all thresholds (`all_probes`: `WT = -34.55 ms` vs `ASD = +8.33 ms`, `beta = +37.50 ms, perm_p = 2.00e-4, perm_q = 1.20e-3, wf_raw perm_p = 0.0212, LOMO max_perm_p = 5.00e-4`; `peak >= 0.30`: `beta = +29.53 ms, perm_p = 2.00e-4, perm_q = 1.20e-3, LOMO max_perm_p = 1.00e-3`; `peak >= 0.50`: `beta = +28.78 ms, perm_p = 9.40e-3, perm_q = 0.0376`).
   - Crucially, inside the **early sensory window `[-0.05, +0.15 s]`** (`early_xcorr_lag_ms`), **`WT` sits near zero (`+0.36 ms` vs `ASD = +4.20 ms`, `perm_p = 0.501`, `onset50_diff perm_p = 0.620`)**, demonstrating that the full-window lag shift reflects altered post-stimulus envelope timing (`WT PV` peaking before sustained `EXC` activity) rather than an early sensory delay.
- See [reports/step2_8/stage2_8_results.json](reports/step2_8/stage2_8_results.json), [summary_tables.md](reports/step2_8/summary_tables.md), [stage2_8_fmr1_state_deconfounding.png](reports/step2_8/stage2_8_fmr1_state_deconfounding.png), [stage2_8_frontal_hz_and_movement_control.png](reports/step2_8/stage2_8_frontal_hz_and_movement_control.png), and [stage2_8_visual_pv_lag_convergent_audit.png](reports/step2_8/stage2_8_visual_pv_lag_convergent_audit.png).

