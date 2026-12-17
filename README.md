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
| Target ASD Dataset (NP 1.0) | IBL 2025 Autism Release (`angelaki_mouseASD` via `ONE-api`) | 364 insertions, 62 mice (WT, Fmr1, Cntnap2, Shank3B); 86 WT isocortex probes cached | Strips top 15 headstage-dropout channels |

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

## Next Steps (Stage 2.4b)

1. **Stage 2.4b — ASD Cohort Unblinding (*Fmr1*, *Cntnap2*, *Shank3B* vs *WT*)**: Download & extract cortical insertions across all 62 mice, run per-genotype CCG & circularity integrity checks, and test subtype-specific baseline/evoked firing, E:I balance, and visual → frontal subjective-prior (`trials.probabilityLeft`) shifts using mouse-level mixed-effects models.

