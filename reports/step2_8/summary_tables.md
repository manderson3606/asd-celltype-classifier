# Stage 2.8 Summary: Mechanistic Verification Audits

## 1. Audit 1 — Fmr1 Frontal State De-Confounding (`pre_inh -> early_exc`)

| Region | Subset | Metric | Beta +/- SE | perm_p | perm_q | wf_raw perm_p |
| --- | --- | --- | --- | --- | --- | --- |
| Frontal | INH | m0_beta_pre_inh | +0.1567 +/- 0.0440 | 2.200e-03 | 1.386e-01 | 1.800e-03 |
| Frontal | INH | m1_beta_pre_inh_ctrl | +0.0208 +/- 0.0473 | 6.581e-01 | 9.215e-01 | 2.629e-01 |
| Frontal | INH | m1_beta_pre_exc_persist | +0.0750 +/- 0.0638 | 1.792e-01 | 7.525e-01 | 2.939e-02 |
| Frontal | INH | m2_beta_pre_inh_on_delta_exc | -0.0319 +/- 0.0572 | 5.387e-01 | 9.215e-01 | 7.900e-01 |
| Frontal | INH | m3_pre_ei_sync | +0.1063 +/- 0.0731 | 1.632e-01 | 7.525e-01 | 2.569e-01 |
| Frontal | INH | m3_pre_ei_sync_detrend | +0.0803 +/- 0.0709 | 2.911e-01 | 9.146e-01 | 3.607e-01 |
| Frontal | INH | early_inh_on_late_delta_exc | -0.0562 +/- 0.0456 | 1.572e-01 | 7.525e-01 | 7.219e-02 |
| Frontal | PV | m0_beta_pre_inh | +0.1827 +/- 0.0721 | 1.080e-02 | 4.535e-01 | 7.998e-04 |
| Frontal | PV | m1_beta_pre_inh_ctrl | +0.0200 +/- 0.0490 | 6.199e-01 | 9.215e-01 | 2.292e-01 |
| Frontal | PV | m1_beta_pre_exc_persist | +0.1153 +/- 0.0666 | 9.698e-02 | 6.034e-01 | 2.400e-02 |
| Frontal | PV | m2_beta_pre_inh_on_delta_exc | -0.0048 +/- 0.0644 | 9.328e-01 | 9.717e-01 | 2.649e-01 |
| Frontal | PV | m3_pre_ei_sync | +0.1197 +/- 0.0638 | 2.296e-01 | 8.343e-01 | 5.821e-01 |
| Frontal | PV | m3_pre_ei_sync_detrend | +0.1249 +/- 0.0666 | 2.809e-01 | 9.146e-01 | 5.603e-01 |
| Frontal | PV | early_inh_on_late_delta_exc | -0.0251 +/- 0.0494 | 8.264e-01 | 9.215e-01 | 5.267e-01 |
| Frontal | SST | m0_beta_pre_inh | +0.2074 +/- 0.0497 | 2.000e-04 | 2.519e-02 | 1.640e-02 |
| Frontal | SST | m1_beta_pre_inh_ctrl | +0.0428 +/- 0.0394 | 2.653e-01 | 9.036e-01 | 5.001e-01 |
| Frontal | SST | m1_beta_pre_exc_persist | +0.0392 +/- 0.0608 | 4.025e-01 | 9.215e-01 | 1.124e-01 |
| Frontal | SST | m2_beta_pre_inh_on_delta_exc | -0.0252 +/- 0.0685 | 6.153e-01 | 9.215e-01 | 4.667e-01 |
| Frontal | SST | m3_pre_ei_sync | +0.1328 +/- 0.0737 | 5.939e-02 | 4.906e-01 | 6.739e-02 |
| Frontal | SST | m3_pre_ei_sync_detrend | +0.0916 +/- 0.0756 | 1.728e-01 | 7.525e-01 | 1.046e-01 |
| Frontal | SST | early_inh_on_late_delta_exc | -0.1023 +/- 0.0444 | 2.779e-02 | 4.868e-01 | 4.659e-02 |

### Fmr1 Frontal SST/INH LOMO Jackknife Stability

- `SST` `m0_raw`: full=+0.2074, LOMO=[+0.1816, +0.2248], max perm_p=9.995e-04, sign_consistent=True
- `SST` `m1_state_ctrl`: full=+0.0428, LOMO=[+0.0285, +0.0577], max perm_p=4.948e-01, sign_consistent=True
- `SST` `m2_delta_exc`: full=-0.0252, LOMO=[-0.0441, -0.0029], max perm_p=9.810e-01, sign_consistent=True
- `SST` `m3_detrend_sync`: full=+0.0916, LOMO=[+0.0644, +0.1239], max perm_p=2.894e-01, sign_consistent=True
- `INH` `m0_raw`: full=+0.1567, LOMO=[+0.1315, +0.1710], max perm_p=5.497e-03, sign_consistent=True
- `INH` `m1_state_ctrl`: full=+0.0208, LOMO=[+0.0030, +0.0388], max perm_p=9.745e-01, sign_consistent=True
- `INH` `m2_delta_exc`: full=-0.0319, LOMO=[-0.0551, -0.0063], max perm_p=8.961e-01, sign_consistent=True
- `INH` `m3_detrend_sync`: full=+0.0803, LOMO=[+0.0478, +0.1249], max perm_p=4.833e-01, sign_consistent=True

## 2. Audit 2 — Behavioral Timing, Frontal ΔFR (Hz), Go-Cue, & Movement Control

- `WT`: median_rt=`194.2 ms`, gocue_off=`+0.97 ms`, move_dur=`234.5 ms`, fast<100ms=`13.5%`
- `Fmr1`: median_rt=`184.4 ms`, gocue_off=`+0.97 ms`, move_dur=`217.5 ms`, fast<100ms=`20.0%`
- `Cntnap2`: median_rt=`191.2 ms`, gocue_off=`+0.97 ms`, move_dur=`236.8 ms`, fast<100ms=`21.5%`
- `Shank3B`: median_rt=`205.2 ms`, gocue_off=`+0.96 ms`, move_dur=`282.9 ms`, fast<100ms=`17.6%`

- Frontal RT-covariate & raw ΔFR (Hz) / movement-aligned nominal hits (`perm_p < 0.05` or key controls):
  - `Frontal_All` `EXC + RT cov` `peak_latency_ms` `Shank3B`: beta=-20.3712, perm_p=9.798e-03, wf_match=None
  - `Frontal_All` `EXC + RT cov` `peak_latency_ms` `Cntnap2`: beta=-14.2190, perm_p=1.028e-01, wf_match=None
  - `Frontal_All` `EXC + RT cov` `fwhm_ms` `Shank3B`: beta=-22.4748, perm_p=5.599e-02, wf_match=None
  - `Frontal_All` `EXC + RT cov` `fwhm_ms` `Cntnap2`: beta=+3.9242, perm_p=5.093e-01, wf_match=None
  - `Frontal_All` `EXC + RT cov` `evoked_early_z` `Shank3B`: beta=+0.0977, perm_p=6.397e-01, wf_match=None
  - `Frontal_All` `EXC + RT cov` `evoked_early_z` `Cntnap2`: beta=+1.1466, perm_p=7.399e-03, wf_match=None
  - `Frontal_All` `EXC + RT cov` `evoked_early_hz` `Shank3B`: beta=+0.6509, perm_p=1.618e-01, wf_match=None
  - `Frontal_All` `EXC + RT cov` `evoked_early_hz` `Cntnap2`: beta=+1.9729, perm_p=1.520e-02, wf_match=None
  - `Frontal_All` `EXC` `evoked_peak_hz` `Cntnap2`: beta=+2.6781, perm_p=4.579e-02, wf_match=True
  - `Frontal_All` `EXC` `evoked_early_hz` `Cntnap2`: beta=+1.8516, perm_p=2.380e-02, wf_match=True
  - `Frontal_All` `EXC` `suppression_hz` `Shank3B`: beta=-1.6514, perm_p=3.939e-02, wf_match=True
  - `Frontal_All` `EXC` `floored_early_z` `Cntnap2`: beta=+1.1306, perm_p=2.080e-02, wf_match=True
  - `Frontal_All` `EXC` `premove_early_hz` `Cntnap2`: beta=+1.6714, perm_p=2.420e-02, wf_match=True
  - `Frontal_All` `EXC` `premove_peak_latency_ms` `Shank3B`: beta=-12.2370, perm_p=4.119e-02, wf_match=True
  - `Frontal_All` `PV` `evoked_early_hz` `Cntnap2`: beta=+10.0684, perm_p=2.964e-02, wf_match=True
  - `Frontal_All` `PV` `suppression_hz` `Shank3B`: beta=-8.8843, perm_p=2.597e-02, wf_match=True
  - `Frontal_All` `PV` `floored_late_z` `Shank3B`: beta=-3.6687, perm_p=2.331e-02, wf_match=True
  - `Frontal_All` `PV` `premove_early_hz` `Cntnap2`: beta=+9.0445, perm_p=1.898e-02, wf_match=True
  - `Frontal_All` `PV` `premove_peak_latency_ms` `Shank3B`: beta=-25.9949, perm_p=4.129e-02, wf_match=True
  - `Frontal_All` `INH` `gocue_hc_hz` `Shank3B`: beta=-2.1638, perm_p=4.979e-02, wf_match=True
  - `Frontal_All` `INH` `move_peak_latency_ms` `Fmr1`: beta=+21.7653, perm_p=4.539e-02, wf_match=True

## 3. Audit 3 — Convergent Visual PV Lag Audit (`All_ASD vs. WT` & Peak Filters)

| Threshold | Metric | Beta (All_ASD - WT) | WT Mean | ASD Mean | perm_p | wf_raw perm_p | LOMO max_perm_p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all_probes | kernel_xcorr_lag_ms | +37.50 | -34.55 | +8.33 | 2.000e-04 | 2.120e-02 | 4.998e-04 |
| all_probes | early_xcorr_lag_ms | +5.17 | +0.36 | +4.20 | 5.009e-01 | 6.849e-01 | 8.006e-01 |
| all_probes | inh_minus_exc_peak_ms | +22.50 | +4.18 | +22.00 | 4.561e-01 | 7.572e-01 | n/a |
| all_probes | inh_minus_exc_onset50_ms | -3.40 | +9.45 | +1.14 | 6.197e-01 | 8.506e-01 | n/a |
| peak_ge_0.30 | kernel_xcorr_lag_ms | +29.53 | -30.00 | +4.36 | 2.000e-04 | 1.404e-01 | 9.995e-04 |
| peak_ge_0.30 | early_xcorr_lag_ms | +3.56 | +0.36 | +1.93 | 7.836e-01 | 3.653e-01 | 9.980e-01 |
| peak_ge_0.30 | inh_minus_exc_peak_ms | +22.17 | +4.00 | +21.71 | 4.835e-01 | 5.519e-01 | n/a |
| peak_ge_0.30 | inh_minus_exc_onset50_ms | -3.47 | +9.36 | +1.14 | 6.229e-01 | 8.664e-01 | n/a |
| peak_ge_0.50 | kernel_xcorr_lag_ms | +28.78 | -24.90 | +5.42 | 9.398e-03 | 1.304e-01 | 2.199e-02 |
| peak_ge_0.50 | early_xcorr_lag_ms | -2.92 | +3.60 | +0.75 | 7.447e-01 | 4.155e-01 | 9.075e-01 |
| peak_ge_0.50 | inh_minus_exc_peak_ms | +9.20 | +10.70 | +18.83 | 7.592e-01 | 8.886e-01 | n/a |
| peak_ge_0.50 | inh_minus_exc_onset50_ms | -19.32 | +16.70 | -3.25 | 2.384e-01 | 7.832e-01 | n/a |
