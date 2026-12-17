# Stage 2.5 Summary: Hardened Inference, Rate-Invariant CCG, & Population Prior Decoding

- **Stage 2.4b MixedLM boundary victims rescued**: `9`
  - `Visual` `EXC` `prior_stim_lowc_z_pseudo` `Fmr1`: old=`-8.77e-16 (p=1.00)` -> rescued=`+0.0200` (`mixedlm_nested`, `p=9.826e-01`, `perm_p=4.737e-01`)
  - `Visual` `EXC` `prior_stim_lowc_z_pseudo` `Cntnap2`: old=`-2.86e-15 (p=1.00)` -> rescued=`+0.0401` (`mixedlm_nested`, `p=9.711e-01`, `perm_p=2.150e-01`)
  - `Visual` `EXC` `prior_stim_lowc_z_pseudo` `Shank3B`: old=`-4.23e-15 (p=1.00)` -> rescued=`+0.0287` (`mixedlm_nested`, `p=9.780e-01`, `perm_p=9.636e-01`)
  - `ACA` `SST` `prior_stim_highc_z_pseudo` `Fmr1`: old=`1.35e-17 (p=1.00)` -> rescued=`+0.2341` (`mixedlm_nested`, `p=6.426e-01`, `perm_p=4.127e-01`)
  - `ACA` `SST` `prior_stim_highc_z_pseudo` `Cntnap2`: old=`-6.53e-17 (p=1.00)` -> rescued=`-0.0653` (`mixedlm_nested`, `p=9.159e-01`, `perm_p=7.922e-01`)
  - `ACA` `SST` `prior_stim_highc_z_pseudo` `Shank3B`: old=`0.00e+00 (p=1.00)` -> rescued=`+0.7814` (`mixedlm_nested`, `p=2.145e-01`, `perm_p=1.524e-01`)
  - `ACA` `INH` `prior_stim_highc_z_pseudo` `Fmr1`: old=`2.03e-18 (p=1.00)` -> rescued=`+0.2560` (`mixedlm_nested`, `p=9.136e-01`, `perm_p=6.489e-01`)
  - `ACA` `INH` `prior_stim_highc_z_pseudo` `Cntnap2`: old=`1.36e-16 (p=1.00)` -> rescued=`-0.1523` (`mixedlm_nested`, `p=9.555e-01`, `perm_p=5.333e-01`)
  - `ACA` `INH` `prior_stim_highc_z_pseudo` `Shank3B`: old=`5.64e-17 (p=1.00)` -> rescued=`+0.5076` (`mixedlm_nested`, `p=8.705e-01`, `perm_p=2.462e-01`)

## 1. Rate-Invariant Synaptic CCG Audit

- `EXC abs_z` Spearman vs sqrt(exp): `+0.673` | vs log10(pre_fr): `+0.329` | vs log10(post_fr): `+0.370`
- `EXC trans_prob` Spearman vs sqrt(exp): `+0.533` | vs log10(pre_fr): `-0.183` | vs log10(post_fr): `+0.554`
- `EXC log10_trans_prob` Spearman vs sqrt(exp): `+0.533` | vs log10(pre_fr): `-0.183` | vs log10(post_fr): `+0.554`
- `INH abs_z` Spearman vs sqrt(exp): `+0.356` | vs log10(pre_fr): `+0.193` | vs log10(post_fr): `+0.236`
- `INH frac_supp_peak` Spearman vs sqrt(exp): `-0.736` | vs log10(pre_fr): `-0.240` | vs log10(post_fr): `-0.329`
- `INH frac_supp_win` Spearman vs sqrt(exp): `-0.518` | vs log10(pre_fr): `-0.079` | vs log10(post_fr): `-0.237`

| Region | Pathway | Metric | Genotype | Beta +/- SE | p | BH-FDR q | perm_p | perm_q | rate_cov p | LOMO max_perm_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Visual | EXC_to_INH | abs_z | Fmr1 | +21.4349 +/- 206.1941 | 9.172e-01 | 9.993e-01 | 1.455e-01 | 5.132e-01 | 7.983e-01 | 3.111e-01 |
| Visual | EXC_to_INH | trans_prob | Fmr1 | -0.0047 +/- 0.1538 | 9.756e-01 | 9.992e-01 | 9.697e-01 | 9.762e-01 | 9.936e-01 | 9.778e-01 |
| Visual | EXC_to_INH | log10_trans_prob | Fmr1 | -0.0235 +/- 0.8402 | 9.776e-01 | 9.988e-01 | 9.818e-01 | 9.818e-01 | 8.839e-01 | 9.778e-01 |
| Visual | INH_to_EXC | abs_z | Cntnap2 | +1.7444 +/- 4.7370 | 7.127e-01 | 9.993e-01 | 9.524e-03 | 1.349e-01 | 3.232e-01 | 4.762e-02 |
| Visual | INH_to_EXC | frac_supp_peak | Cntnap2 | +0.1223 +/- 0.3602 | 7.343e-01 | 9.992e-01 | 2.952e-01 | 9.356e-01 | 6.442e-01 | 5.595e-01 |
| Visual | INH_to_EXC | frac_supp_win | Cntnap2 | +0.1268 +/- 0.2087 | 5.436e-01 | 9.988e-01 | 3.095e-01 | 8.926e-01 | 5.688e-01 | 5.238e-01 |
| Frontal_All | INH_to_EXC | abs_z | Cntnap2 | +2.8672 +/- 1.5652 | 6.698e-02 | 9.993e-01 | 1.587e-02 | 1.349e-01 | 2.613e-01 | 5.714e-02 |
| Frontal_All | INH_to_EXC | frac_supp_peak | Cntnap2 | +0.0286 +/- 0.2858 | 9.202e-01 | 9.992e-01 | 6.825e-01 | 9.762e-01 | 7.750e-01 | 9.643e-01 |
| Frontal_All | INH_to_EXC | frac_supp_win | Cntnap2 | +0.0307 +/- 0.1694 | 8.560e-01 | 9.988e-01 | 6.825e-01 | 8.926e-01 | 6.014e-01 | 9.107e-01 |

## 2. Population Prior Decoding (Session-Region Ridge vs 200 IBL Pseudosessions)

### WT Visual vs Frontal Baseline (`mm_raw`)

| Subset | Condition | WT Visual delta_r (sig%) | WT Frontal delta_r (sig%) | Fro-Vis p | Fro-Vis perm_p |
| --- | --- | --- | --- | --- | --- |
| ALL | prestim | +0.0583 (4.8%) | +0.0801 (15.0%) | 8.807e-01 | 7.359e-01 |
| ALL | zero_contrast | +0.0240 (0.0%) | +0.0539 (11.1%) | 3.778e-01 | 6.585e-01 |
| ALL | stim_side_ctrl | +0.0249 (0.0%) | +0.0655 (10.0%) | 3.952e-01 | 3.851e-01 |
| EXC | prestim | +0.0633 (4.8%) | +0.0735 (10.0%) | 3.718e-01 | 8.752e-01 |
| EXC | zero_contrast | +0.0352 (0.0%) | +0.0533 (5.6%) | 3.424e-01 | 7.616e-01 |
| EXC | stim_side_ctrl | +0.0260 (0.0%) | +0.0707 (10.0%) | 1.081e-24 | 3.279e-01 |
| INH | prestim | +0.0403 (8.3%) | +0.0708 (0.0%) | 1.371e-08 | 4.069e-01 |
| INH | zero_contrast | +0.0279 (9.1%) | +0.0329 (8.3%) | 4.166e-01 | 9.468e-01 |
| INH | stim_side_ctrl | +0.0644 (0.0%) | +0.0512 (7.7%) | 4.551e-01 | 6.669e-01 |
| EXC_matched | prestim | +0.0461 (0.0%) | +0.0606 (15.4%) | 1.471e-14 | 7.153e-01 |
| EXC_matched | zero_contrast | +0.0510 (9.1%) | +0.0281 (0.0%) | 5.133e-01 | 6.067e-01 |
| EXC_matched | stim_side_ctrl | +0.0363 (0.0%) | +0.0472 (7.7%) | 6.637e-01 | 7.171e-01 |

### Population Decoding Genotype Hits (`p < 0.05` or `perm_p < 0.05`)

| Region | Subset | Condition | Genotype | Beta +/- SE | p | BH-FDR q | perm_p | perm_q | wf_raw dir |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Visual | EXC | zero_contrast | Shank3B | +0.0917 +/- 0.0241 | 1.451e-04 | 6.966e-03 | 5.275e-01 | 9.870e-01 | True |
| Visual | INH | stim_side_ctrl | Cntnap2 | -0.0653 +/- 0.0403 | 1.052e-01 | 7.092e-01 | 4.274e-02 | 9.870e-01 | True |
| Visual | EXC_matched | zero_contrast | Fmr1 | -0.1043 +/- 0.0284 | 2.417e-04 | 8.700e-03 | 1.583e-01 | 9.870e-01 | True |
| Frontal_All | ALL | zero_contrast | Fmr1 | +0.0411 +/- 0.0155 | 7.922e-03 | 1.630e-01 | 3.523e-01 | 9.870e-01 | True |
| MOs | ALL | prestim | Fmr1 | -0.0574 +/- 0.0212 | 6.641e-03 | 1.594e-01 | 1.738e-01 | 9.870e-01 | True |
| MOs | EXC | zero_contrast | Cntnap2 | -0.0924 +/- 0.0424 | 2.916e-02 | 4.200e-01 | 2.131e-01 | 9.870e-01 | True |
| MOs | INH | stim_side_ctrl | Fmr1 | -0.0764 +/- 0.0258 | 3.033e-03 | 8.735e-02 | 9.307e-02 | 9.870e-01 | True |
| MOs | EXC_matched | zero_contrast | Shank3B | +0.0253 +/- 0.0053 | 1.567e-06 | 1.128e-04 | 9.683e-01 | 9.889e-01 | True |
| ACA | ALL | prestim | Fmr1 | +0.0488 +/- 0.0213 | 2.217e-02 | 3.547e-01 | 7.582e-01 | 9.870e-01 | True |
| ACA | ALL | zero_contrast | Fmr1 | +0.0837 +/- 0.0164 | 3.109e-07 | 4.477e-05 | 4.271e-01 | 9.870e-01 | True |
| ACA | EXC | prestim | Fmr1 | +0.0861 +/- 0.0345 | 1.267e-02 | 2.281e-01 | 2.366e-01 | 9.870e-01 | True |
| ACA | INH | stim_side_ctrl | Cntnap2 | +0.0806 +/- 0.0490 | 1.001e-01 | 7.092e-01 | 4.762e-02 | 9.870e-01 | True |

## 3. Hardened Unit-Level Test A, Side-Controlled Test B, & Pop-Axis Highlights (`p < 0.05`)


### Hardened Test A (Firing/Irregularity): 5 nominal/FDR hits of 120 tests

- `Frontal_All` `PV` `lvr` `Fmr1` (mixedlm_nested): beta=+0.0637, p=2.393e-01 (q=9.987e-01), perm_p=2.739e-02 (perm_q=9.876e-01), wf_match=False, strict_match=True
- `Frontal_All` `PV` `lvr` `Cntnap2` (mixedlm_nested): beta=+0.0422, p=4.383e-01 (q=9.987e-01), perm_p=3.796e-02 (perm_q=9.876e-01), wf_match=False, strict_match=False
- `Frontal_All` `PV` `lvr` `Shank3B` (mixedlm_nested): beta=+0.0774, p=1.854e-01 (q=9.987e-01), perm_p=4.595e-02 (perm_q=9.876e-01), wf_match=False, strict_match=True
- `ACA` `EXC` `log10_firing_rate` `Fmr1` (mixedlm_nested): beta=-0.1851, p=8.024e-01 (q=9.987e-01), perm_p=1.620e-02 (perm_q=9.876e-01), wf_match=True, strict_match=True
- `ACA` `INH` `lvr` `Fmr1` (mixedlm_nested): beta=-0.0758, p=7.973e-01 (q=9.987e-01), perm_p=4.719e-02 (perm_q=9.876e-01), wf_match=True, strict_match=True

### Hardened Test B (Side-Controlled Univariate): 4 nominal/FDR hits of 116 tests

- `Visual` `INH` `s25_zero_c_z_absr` `Cntnap2` (mixedlm_nested): beta=+0.8153, p=5.448e-01 (q=9.991e-01), perm_p=4.139e-02 (perm_q=9.864e-01), wf_match=True, strict_match=False
- `Frontal_All` `EXC` `s25_zero_c_z_absr` `Fmr1` (mixedlm_nested): beta=+0.1620, p=8.889e-01 (q=9.991e-01), perm_p=9.398e-03 (perm_q=9.864e-01), wf_match=True, strict_match=True
- `Frontal_All` `PV` `s25_side_ctrl_z_absr` `Cntnap2` (mixedlm_nested): beta=-0.6155, p=6.172e-01 (q=9.991e-01), perm_p=2.930e-02 (perm_q=9.864e-01), wf_match=True, strict_match=False
- `ACA` `EXC` `s25_zero_c_z_absr` `Fmr1` (mixedlm_nested): beta=+0.3479, p=8.270e-01 (q=9.991e-01), perm_p=2.460e-02 (perm_q=9.864e-01), wf_match=True, strict_match=True

### Hardened Test B (Unit Pop-Axis Projections): 11 nominal/FDR hits of 188 tests

- `Visual` `INH` `pop_axis_zero_c_delta_r` `Cntnap2` (mixedlm_nested): beta=+0.1202, p=6.365e-01 (q=9.993e-01), perm_p=2.298e-02 (perm_q=6.963e-01), wf_match=True, strict_match=False
- `Frontal_All` `PV` `pop_axis_prestim_delta_r` `Fmr1` (ols_mouse_cluster): beta=-0.0209, p=1.536e-01 (q=9.993e-01), perm_p=2.020e-02 (perm_q=6.963e-01), wf_match=True, strict_match=True
- `Frontal_All` `PV` `pop_axis_prestim_z_pseudo` `Fmr1` (mixedlm_nested): beta=-0.2613, p=8.174e-01 (q=9.993e-01), perm_p=2.020e-02 (perm_q=6.963e-01), wf_match=True, strict_match=True
- `Frontal_All` `SST` `pop_axis_side_ctrl_delta_r` `Cntnap2` (mixedlm_nested): beta=+0.0075, p=9.343e-01 (q=9.993e-01), perm_p=4.199e-02 (perm_q=6.963e-01), wf_match=False, strict_match=True
- `MOs` `SST` `pop_axis_zero_c_delta_r` `Fmr1` (mixedlm_nested): beta=+0.1206, p=5.122e-01 (q=9.993e-01), perm_p=3.819e-02 (perm_q=6.963e-01), wf_match=True, strict_match=True
- `MOs` `SST` `pop_axis_zero_c_delta_r` `Cntnap2` (mixedlm_nested): beta=+0.0852, p=7.192e-01 (q=9.993e-01), perm_p=2.564e-02 (perm_q=6.963e-01), wf_match=True, strict_match=False
- `MOs` `INH` `pop_axis_zero_c_delta_r` `Fmr1` (ols_mouse_cluster): beta=+0.0496, p=2.868e-03 (q=5.391e-01), perm_p=5.499e-02 (perm_q=6.963e-01), wf_match=True, strict_match=True
- `ACA` `SST` `pop_axis_prestim_delta_r` `Fmr1` (mixedlm_nested): beta=-0.0483, p=7.778e-01 (q=9.993e-01), perm_p=1.800e-03 (perm_q=3.007e-01), wf_match=True, strict_match=True
- `ACA` `SST` `pop_axis_prestim_z_pseudo` `Fmr1` (mixedlm_nested): beta=-0.5178, p=7.486e-01 (q=9.993e-01), perm_p=3.199e-03 (perm_q=3.007e-01), wf_match=True, strict_match=True
- `ACA` `SST` `pop_axis_prestim_z_pseudo` `Cntnap2` (mixedlm_nested): beta=-0.4845, p=7.991e-01 (q=9.993e-01), perm_p=4.762e-02 (perm_q=6.963e-01), wf_match=True, strict_match=False
- `ACA` `INH` `pop_axis_prestim_delta_r` `Fmr1` (mixedlm_nested): beta=-0.0369, p=3.061e-02 (q=9.993e-01), perm_p=4.939e-02 (perm_q=6.963e-01), wf_match=True, strict_match=True
