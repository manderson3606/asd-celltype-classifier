# Stage 2.7 Summary: Stimulus Kernels, 2D Response Images, & EXC × INH Modulation

- **Units extracted**: `5675` (`Visual: 1684`, `Frontal: 3991`) across `49` mice
- **Probe EXC×INH interactions**: `552` rows

## Family 1: Unit Kernel Kinetics (`evoked_peak_z`, latency, FWHM, contrast gain, suppression, Fano)

- Tests: `187` | Permutation BH-FDR (`perm_q < 0.05`): **`0`** | Nominal (`perm_p < 0.05`): `6`

| Region | Group | Metric | Genotype | Beta +/- SE | p | perm_p | perm_q | wf_raw dir (perm_p) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Frontal_All | EXC | peak_latency_ms | Shank3B | -23.0942 +/- 8.6117 | 7.325e-03 | 1.400e-03 | 2.179e-01 | True (3.999e-03) |
| Frontal_All | PV | peak_latency_ms | Cntnap2 | -44.2820 +/- 36.1778 | 2.209e-01 | 2.331e-03 | 2.179e-01 | True (1.100e-01) |
| Frontal_All | EXC | fwhm_ms | Shank3B | -26.4645 +/- 11.8189 | 2.515e-02 | 1.100e-02 | 6.227e-01 | True (1.220e-02) |
| Frontal_All | EXC | evoked_early_z | Cntnap2 | +1.3977 +/- 0.4889 | 4.252e-03 | 1.420e-02 | 6.227e-01 | True (8.998e-03) |
| Frontal_All | PV | suppression_index | Shank3B | -4.8802 +/- 8.7460 | 5.769e-01 | 1.665e-02 | 6.227e-01 | True (5.145e-02) |
| Frontal_All | PV | evoked_late_z | Shank3B | -4.4281 +/- 2.9141 | 1.286e-01 | 2.797e-02 | 8.143e-01 | True (1.139e-01) |

## Family 2: EXC-Kernel ★ INH-Spike Lag XCorr, Shift-Corrected Coupling & JPSTH

- Tests: `162` | Permutation BH-FDR (`perm_q < 0.05`): **`0`** | Nominal (`perm_p < 0.05`): `11`

| Region | Group | Metric | Genotype | Beta +/- SE | p | perm_p | perm_q | wf_raw dir (perm_p) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Visual | PV | kernel_xcorr_lag_ms | Shank3B | +35.2571 +/- 9.4848 | 2.014e-04 | 1.832e-03 | 2.430e-01 | True (1.878e-01) |
| Visual | PV | kernel_xcorr_lag_ms | Cntnap2 | +33.5429 +/- 10.1915 | 9.974e-04 | 2.999e-03 | 2.430e-01 | True (2.587e-01) |
| Visual | PV | kernel_xcorr_lag_ms | Fmr1 | +44.7333 +/- 13.7292 | 1.121e-03 | 8.059e-03 | 3.709e-01 | True (1.399e-03) |
| Visual | PV | kernel_xcorr_asym | Shank3B | +0.1519 +/- 0.0436 | 4.944e-04 | 9.158e-03 | 3.709e-01 | True (6.164e-01) |
| Visual | PV | kernel_xcorr_asym | Fmr1 | +0.1118 +/- 0.0401 | 5.301e-03 | 2.711e-02 | 5.525e-01 | True (3.497e-02) |
| Frontal | SST | kernel_xcorr_asym | Fmr1 | -0.0821 +/- 0.0576 | 1.545e-01 | 3.019e-02 | 5.525e-01 | True (1.994e-01) |
| Frontal | SST | resid_xcorr_fb_evoked | Cntnap2 | +0.0228 +/- 0.0121 | 5.989e-02 | 3.099e-02 | 5.525e-01 | True (2.280e-02) |
| Frontal | INH | jpsth_diag_evoked | Cntnap2 | +0.0819 +/- 0.0392 | 3.672e-02 | 3.599e-02 | 5.525e-01 | True (1.720e-02) |
| Frontal | INH | resid_xcorr_fb_evoked | Cntnap2 | +0.0234 +/- 0.0117 | 4.613e-02 | 3.799e-02 | 5.525e-01 | True (2.300e-02) |
| Frontal | SST | jpsth_diag_evoked | Fmr1 | +0.0692 +/- 0.0316 | 2.863e-02 | 4.179e-02 | 5.525e-01 | True (9.178e-02) |
| Visual | PV | resid_xcorr_fwd_evoked | Shank3B | +0.0452 +/- 0.0176 | 1.006e-02 | 4.487e-02 | 5.525e-01 | True (4.985e-01) |

## Family 3: Inhibitory-Spike Conditioned EXC Kernels (`pre_inh` & `early_inh` modulation)

- Tests: `72` | Permutation BH-FDR (`perm_q < 0.05`): **`1`** | Nominal (`perm_p < 0.05`): `6`

| Region | Group | Metric | Genotype | Beta +/- SE | p | perm_p | perm_q | wf_raw dir (perm_p) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Frontal | SST | pre_inh_mod_early_exc | Fmr1 | +0.2034 +/- 0.0479 | 2.213e-05 | 2.000e-04 | 1.440e-02 | True (1.780e-02) |
| Frontal | INH | pre_inh_mod_early_exc | Fmr1 | +0.1545 +/- 0.0652 | 1.791e-02 | 2.200e-03 | 7.918e-02 | True (2.400e-03) |
| Frontal | INH | high_minus_low_early_inh_late_z | Shank3B | -1.1883 +/- 0.4507 | 8.379e-03 | 4.599e-03 | 1.104e-01 | True (1.680e-02) |
| Frontal | PV | pre_inh_mod_early_exc | Fmr1 | +0.1828 +/- 0.0733 | 1.265e-02 | 1.380e-02 | 2.484e-01 | True (9.998e-04) |
| Frontal | SST | high_minus_low_early_inh_late_z | Shank3B | -1.4379 +/- 0.6758 | 3.335e-02 | 3.039e-02 | 4.377e-01 | True (4.199e-03) |
| Frontal | SST | early_inh_mod_late_exc | Shank3B | -0.1105 +/- 0.0477 | 2.060e-02 | 4.739e-02 | 5.549e-01 | True (4.411e-01) |

