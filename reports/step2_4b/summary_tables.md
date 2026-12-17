# Stage 2.4b Subtype-Resolved ASD Neurobiology Summary


## Test A: Intrinsic Firing & Irregularity (FDR-sig or nominal p < 0.05)

| Region | CellType | Metric | Genotype | Beta +/- SE | p | BH-FDR q | wf_raw p | strict p | Replicated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Visual | INH | log10_firing_rate | Fmr1 | +0.141 +/- 0.061 | 2.041e-02 | 3.061e-01 | 6.079e-01 | 2.567e-02 | False |
| Visual | INH | lvr | Cntnap2 | -0.109 +/- 0.043 | 1.123e-02 | 3.008e-01 | 8.384e-01 | n/a | False |
| Frontal_All | EXC | log10_firing_rate | Fmr1 | -0.140 +/- 0.056 | 1.285e-02 | 3.008e-01 | 1.782e-02 | 5.940e-03 | False |
| Frontal_All | EXC | log10_firing_rate | Cntnap2 | +0.119 +/- 0.048 | 1.383e-02 | 3.008e-01 | 1.183e-02 | 3.173e-01 | False |
| Frontal_All | PV | log10_firing_rate | Shank3B | -0.150 +/- 0.069 | 2.946e-02 | 3.928e-01 | 2.514e-01 | 1.055e-04 | False |
| MOs | EXC | log10_firing_rate | Cntnap2 | +0.145 +/- 0.050 | 3.660e-03 | 3.008e-01 | 1.047e-02 | 1.462e-02 | False |
| MOs | SST | lvr | Fmr1 | +0.090 +/- 0.038 | 1.755e-02 | 3.008e-01 | 4.055e-01 | 8.563e-02 | False |
| MOs | INH | lvr | Fmr1 | +0.095 +/- 0.036 | 7.367e-03 | 3.008e-01 | 8.417e-02 | 5.489e-03 | False |
| ACA | EXC | log10_firing_rate | Fmr1 | -0.152 +/- 0.063 | 1.507e-02 | 3.008e-01 | 2.870e-02 | 7.771e-03 | False |
| ACA | EXC | burst_index_6ms | Fmr1 | -0.009 +/- 0.004 | 3.316e-02 | 3.979e-01 | 3.416e-02 | 3.859e-01 | False |

## Test B: Drift-Corrected Prior Encoding (FDR-sig or nominal p < 0.05)

| Region | CellType | Metric | Genotype | Beta +/- SE | p | BH-FDR q | wf_raw p | strict p | Replicated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Visual | INH | prior_prestim_z_pseudo | Cntnap2 | -0.434 +/- 0.181 | 1.670e-02 | 2.075e-01 | 1.256e-01 | n/a | False |
| Visual | INH | prior_prestim_sig | Cntnap2 | -0.046 +/- 0.021 | 2.735e-02 | 2.479e-01 | 2.289e-02 | n/a | False |
| Frontal_All | EXC | prior_stim_highc_z_pseudo | Cntnap2 | -0.362 +/- 0.184 | 4.872e-02 | 3.776e-01 | 1.277e-01 | 1.232e-01 | False |
| Frontal_All | PV | prior_prestim_z_pseudo | Shank3B | -0.264 +/- 0.118 | 2.490e-02 | 2.479e-01 | 1.584e-02 | n/a | False |
| Frontal_All | PV | prior_stim_lowc_z_pseudo | Cntnap2 | -0.512 +/- 0.163 | 1.646e-03 | 1.472e-01 | 5.821e-01 | n/a | False |
| Frontal_All | PV | prior_stim_lowc_z_pseudo | Shank3B | -0.357 +/- 0.157 | 2.267e-02 | 2.479e-01 | 8.879e-04 | n/a | False |
| Frontal_All | PV | prior_stim_highc_z_pseudo | Shank3B | -0.320 +/- 0.148 | 3.017e-02 | 2.479e-01 | 9.565e-04 | n/a | False |
| Frontal_All | SST | prior_prestim_z_pseudo | Cntnap2 | -0.330 +/- 0.132 | 1.239e-02 | 1.805e-01 | 1.232e-01 | 7.472e-03 | False |
| Frontal_All | SST | prior_stim_lowc_z_pseudo | Shank3B | -0.353 +/- 0.139 | 1.127e-02 | 1.805e-01 | 2.241e-02 | 3.787e-01 | False |
| Frontal_All | INH | prior_stim_lowc_z_pseudo | Cntnap2 | -0.401 +/- 0.161 | 1.281e-02 | 1.805e-01 | 1.513e-02 | 1.286e-01 | False |
| Frontal_All | INH | prior_stim_lowc_z_pseudo | Shank3B | -0.355 +/- 0.120 | 3.112e-03 | 1.608e-01 | 6.947e-03 | 3.902e-01 | False |
| MOs | EXC | prior_prestim_z_pseudo | Cntnap2 | -0.284 +/- 0.104 | 6.457e-03 | 1.702e-01 | 6.275e-02 | 3.873e-02 | False |
| MOs | EXC | prior_prestim_sig | Cntnap2 | -0.037 +/- 0.012 | 1.899e-03 | 1.472e-01 | 4.478e-03 | 8.148e-02 | False |
| MOs | EXC | prior_stim_highc_z_pseudo | Cntnap2 | -0.469 +/- 0.197 | 1.740e-02 | 2.075e-01 | 2.482e-02 | 9.490e-02 | False |
| MOs | EXC | prior_stim_highc_z_pseudo | Shank3B | -0.514 +/- 0.187 | 5.979e-03 | 1.702e-01 | 4.895e-03 | 2.035e-02 | False |
| MOs | INH | prior_stim_lowc_z_pseudo | Shank3B | -0.293 +/- 0.110 | 7.677e-03 | 1.702e-01 | 1.964e-04 | n/a | False |
| MOs | INH | prior_stim_highc_z_pseudo | Fmr1 | -0.497 +/- 0.229 | 3.039e-02 | 2.479e-01 | 1.000e+00 | 1.150e-01 | False |
| ACA | EXC | prior_prestim_z_pseudo | Fmr1 | +0.210 +/- 0.096 | 2.879e-02 | 2.479e-01 | 4.005e-02 | 1.824e-02 | False |
| ACA | EXC | prior_stim_lowc_z_pseudo | Fmr1 | +0.197 +/- 0.075 | 8.785e-03 | 1.702e-01 | 1.784e-02 | 1.124e-02 | False |
| ACA | EXC | prior_stim_highc_z_pseudo | Cntnap2 | -0.392 +/- 0.148 | 8.063e-03 | 1.702e-01 | 2.237e-01 | 1.673e-01 | False |

## Exploratory VIP Readout (Unadjusted)

| Region | CellType | Metric | Genotype | Beta +/- SE | p | BH-FDR q | wf_raw p | strict p | Replicated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Visual | VIP | prior_prestim_z_pseudo | Shank3B | -1.097 +/- 0.544 | 4.363e-02 | n/a (expl.) | 3.589e-02 | n/a | False |
| Frontal_All | VIP | lvr | Cntnap2 | -0.195 +/- 0.090 | 2.945e-02 | n/a (expl.) | 3.799e-02 | n/a | False |
| Frontal_All | VIP | prior_stim_highc_z_pseudo | Cntnap2 | +1.309 +/- 0.631 | 3.813e-02 | n/a (expl.) | 4.287e-02 | n/a | False |

## Probe-Level E:I Balance & Synaptic Efficacy (Nominal p < 0.05 or FDR-sig)

- **E:I Firing Ratios**: 1 hits (of 31 tests)
  - `ACA` `log_ei_pv` `Cntnap2`: beta=+0.3546, p=2.570e-02, q=0.6455024050003721
- **CCG Connection Probability**: 1 hits (of 21 tests)
  - `Frontal_All` `PV_to_EXC` `Shank3B`: beta=+0.0058, p=4.469e-02, q=0.6633449922411158
- **CCG Synaptic Strength |z|**: 5 hits (of 17 tests)
  - `Visual` `EXC_to_INH` `Fmr1`: beta=+34.5258, p=1.935e-03, q=0.01644500999822758
  - `Visual` `INH_to_EXC` `Cntnap2`: beta=+1.8647, p=3.799e-04, q=0.006457995550681876
  - `Frontal_All` `EXC_to_INH` `Shank3B`: beta=+20.8063, p=3.635e-02, q=0.15450612939889996
  - `Frontal_All` `EXC_to_PV` `Cntnap2`: beta=+27.4458, p=3.549e-02, q=0.15450612939889996
  - `Frontal_All` `INH_to_EXC` `Cntnap2`: beta=+2.8305, p=4.958e-02, q=0.16857914507330712

## Visual -> Frontal x Genotype Prior Interactions

- `EXC` `prior_prestim_z_pseudo` `Fmr1 x Frontal`: beta=-0.1902 +/- 0.1704, p=2.643e-01, q=0.6343637679938011
- `EXC` `prior_prestim_z_pseudo` `Cntnap2 x Frontal`: beta=-0.1224 +/- 0.1367, p=3.707e-01, q=0.6460467157298658
- `EXC` `prior_prestim_z_pseudo` `Shank3B x Frontal`: beta=-0.0539 +/- 0.1569, p=7.311e-01, q=0.7741490097199145
- `EXC` `prior_prestim_sig` `Fmr1 x Frontal`: beta=-0.0102 +/- 0.0177, p=5.653e-01, q=0.6823462080224222
- `EXC` `prior_prestim_sig` `Cntnap2 x Frontal`: beta=-0.0087 +/- 0.0125, p=4.858e-01, q=0.6460467157298658
- `EXC` `prior_prestim_sig` `Shank3B x Frontal`: beta=-0.0174 +/- 0.0186, p=3.483e-01, q=0.6460467157298658
- `EXC` `prior_stim_lowc_z_pseudo` `Fmr1 x Frontal`: beta=-0.2026 +/- 0.1355, p=1.348e-01, q=0.5392500838182213
- `EXC` `prior_stim_lowc_z_pseudo` `Cntnap2 x Frontal`: beta=-0.2518 +/- 0.1462, p=8.514e-02, q=0.5139951733038932
- `EXC` `prior_stim_lowc_z_pseudo` `Shank3B x Frontal`: beta=-0.1718 +/- 0.1246, p=1.681e-01, q=0.5500261158578575
- `PV` `prior_prestim_z_pseudo` `Fmr1 x Frontal`: beta=+0.5388 +/- 0.3135, p=8.567e-02, q=0.5139951733038932
- `PV` `prior_prestim_z_pseudo` `Cntnap2 x Frontal`: beta=+0.3202 +/- 0.4176, p=4.433e-01, q=0.6460467157298658
- `PV` `prior_prestim_z_pseudo` `Shank3B x Frontal`: beta=+0.0922 +/- 0.3634, p=7.997e-01, q=0.8225354517800383
- `PV` `prior_prestim_sig` `Fmr1 x Frontal`: beta=+0.0395 +/- 0.0227, p=8.246e-02, q=0.5139951733038932
- `PV` `prior_prestim_sig` `Cntnap2 x Frontal`: beta=+0.0475 +/- 0.0386, p=2.188e-01, q=0.5626423556994036
- `PV` `prior_prestim_sig` `Shank3B x Frontal`: beta=+0.0518 +/- 0.0420, p=2.174e-01, q=0.5626423556994036
- `PV` `prior_stim_lowc_z_pseudo` `Fmr1 x Frontal`: beta=+0.5288 +/- 0.3430, p=1.232e-01, q=0.5392500838182213
- `PV` `prior_stim_lowc_z_pseudo` `Cntnap2 x Frontal`: beta=-0.7655 +/- 0.3160, p=1.542e-02, q=0.29501370995577725
- `PV` `prior_stim_lowc_z_pseudo` `Shank3B x Frontal`: beta=-0.2419 +/- 0.3177, p=4.463e-01, q=0.6460467157298658
- `SST` `prior_prestim_z_pseudo` `Fmr1 x Frontal`: beta=-0.0667 +/- 0.4374, p=8.788e-01, q=0.8787524630296903
- `SST` `prior_prestim_z_pseudo` `Cntnap2 x Frontal`: beta=+0.1017 +/- 0.2415, p=6.736e-01, q=0.7577824228429753
- `SST` `prior_prestim_z_pseudo` `Shank3B x Frontal`: beta=+0.1809 +/- 0.4873, p=7.104e-01, q=0.7741490097199145
- `SST` `prior_prestim_sig` `Fmr1 x Frontal`: beta=+0.0571 +/- 0.0851, p=5.025e-01, q=0.6460467157298658
- `SST` `prior_prestim_sig` `Cntnap2 x Frontal`: beta=+0.0970 +/- 0.0603, p=1.078e-01, q=0.5392500838182213
- `SST` `prior_prestim_sig` `Shank3B x Frontal`: beta=+0.0628 +/- 0.0848, p=4.589e-01, q=0.6460467157298658
- `SST` `prior_stim_lowc_z_pseudo` `Fmr1 x Frontal`: beta=-0.1380 +/- 0.2699, p=6.092e-01, q=0.7074162012420303
- `SST` `prior_stim_lowc_z_pseudo` `Cntnap2 x Frontal`: beta=-0.1862 +/- 0.2710, p=4.922e-01, q=0.6460467157298658
- `SST` `prior_stim_lowc_z_pseudo` `Shank3B x Frontal`: beta=-0.7102 +/- 0.2959, p=1.639e-02, q=0.29501370995577725
- `INH` `prior_prestim_z_pseudo` `Fmr1 x Frontal`: beta=+0.2538 +/- 0.2994, p=3.967e-01, q=0.6460467157298658
- `INH` `prior_prestim_z_pseudo` `Cntnap2 x Frontal`: beta=+0.2344 +/- 0.2234, p=2.940e-01, q=0.6460467157298658
- `INH` `prior_prestim_z_pseudo` `Shank3B x Frontal`: beta=+0.1926 +/- 0.3379, p=5.686e-01, q=0.6823462080224222
- `INH` `prior_prestim_sig` `Fmr1 x Frontal`: beta=+0.0419 +/- 0.0462, p=3.653e-01, q=0.6460467157298658
- `INH` `prior_prestim_sig` `Cntnap2 x Frontal`: beta=+0.0617 +/- 0.0295, p=3.643e-02, q=0.437163281441397
- `INH` `prior_prestim_sig` `Shank3B x Frontal`: beta=+0.0354 +/- 0.0439, p=4.205e-01, q=0.6460467157298658
- `INH` `prior_stim_lowc_z_pseudo` `Fmr1 x Frontal`: beta=+0.2035 +/- 0.2499, p=4.155e-01, q=0.6460467157298658
- `INH` `prior_stim_lowc_z_pseudo` `Cntnap2 x Frontal`: beta=-0.2995 +/- 0.2329, p=1.984e-01, q=0.5626423556994036
- `INH` `prior_stim_lowc_z_pseudo` `Shank3B x Frontal`: beta=-0.4146 +/- 0.2883, p=1.504e-01, q=0.5413103398234697
