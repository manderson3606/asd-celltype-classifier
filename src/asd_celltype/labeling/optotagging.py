"""Allen optotagging spike extraction with photoelectric artifact masking."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import poisson


def extract_optotagging_labels(
    spike_times_by_unit: dict[Any, np.ndarray],
    pulse_starts_s: np.ndarray,
    pulse_durations_s: np.ndarray,
    cre_class: str,
    pulse_names: np.ndarray | None = None,
    pulse_levels: np.ndarray | None = None,
    cfg_opto: dict[str, Any] | None = None,
) -> dict[Any, dict[str, Any]]:
    """Compute optogenetic light-evoked response stats for every unit in a Cre session.

    Follows the Allen protocol for 10 ms high-power light pulses:
      - Filters to stimulus_name == 'pulse' (if provided), duration ~ 10 ms, and high power
        level >= 0.6 * max(level) (if provided).
      - Excludes [t_on, t_on + 1 ms] onset artifact and [t_off - 1 ms, t_off + 1 ms] offset artifact.
      - Evaluates clean evoked window [t_on + 1 ms, t_on + 9 ms] against [-100 ms, -10 ms] baseline.
    """
    p = cfg_opto or {}
    target_dur = float(p.get("pulse_duration_s", 0.010))
    dur_tol = float(p.get("pulse_duration_tol_s", 0.002))
    onset_art = float(p.get("onset_artifact_s", 0.001))
    offset_art = float(p.get("offset_artifact_s", 0.001))
    base_lo, base_hi = p.get("baseline_window_s", [-0.100, -0.010])
    evoked_lo, evoked_hi = p.get("evoked_window_s", [0.001, 0.009])
    min_ratio = float(p.get("min_evoked_ratio", 2.0))
    min_evoked_hz = float(p.get("min_evoked_rate_hz", 5.0))
    max_p = float(p.get("max_p_value", 0.001))

    starts = np.asarray(pulse_starts_s, dtype=np.float64)
    durs = np.asarray(pulse_durations_s, dtype=np.float64)
    mask = np.abs(durs - target_dur) <= dur_tol

    if pulse_names is not None:
        names = np.array(
            [x.decode() if isinstance(x, bytes) else str(x) for x in pulse_names],
            dtype=object,
        )
        mask &= names == "pulse"

    if pulse_levels is not None and np.any(mask):
        levels = np.asarray(pulse_levels, dtype=np.float64)
        max_lvl = float(np.max(levels[mask]))
        if max_lvl > 0:
            mask &= levels >= 0.6 * max_lvl

    starts = np.sort(starts[mask])

    n_pulses = int(starts.size)
    base_dur = float(base_hi - base_lo)
    eff_lo = max(float(evoked_lo), onset_art)
    eff_hi = min(float(evoked_hi), target_dur - offset_art)
    eff_evoked_dur = max(eff_hi - eff_lo, 1e-4)

    results: dict[Any, dict[str, Any]] = {}
    for uid, st in spike_times_by_unit.items():
        if n_pulses == 0:
            results[uid] = {
                "n_opto_pulses": 0,
                "opto_baseline_hz": 0.0,
                "opto_evoked_hz": 0.0,
                "opto_evoked_ratio": 1.0,
                "opto_p_value": 1.0,
                "is_optotagged": False,
                "opto_label": "NONE",
            }
            continue

        st_sorted = np.sort(np.asarray(st, dtype=np.float64))
        b0 = np.searchsorted(st_sorted, starts + base_lo, side="left")
        b1 = np.searchsorted(st_sorted, starts + base_hi, side="right")
        base_counts = b1 - b0

        e0 = np.searchsorted(st_sorted, starts + eff_lo, side="left")
        e1 = np.searchsorted(st_sorted, starts + eff_hi, side="right")
        evoked_counts = e1 - e0

        base_rates = base_counts / base_dur
        evoked_rates = evoked_counts / eff_evoked_dur

        mean_base_hz = float(np.mean(base_rates))
        mean_evoked_hz = float(np.mean(evoked_rates))
        ratio = float((mean_evoked_hz + 0.5) / (mean_base_hz + 0.5))

        total_evoked = int(np.sum(evoked_counts))
        if total_evoked < 5:
            p_val = 1.0
        else:
            expected_total = max(mean_base_hz * eff_evoked_dur * n_pulses, 1e-3)
            p_val = float(poisson.sf(total_evoked - 1, expected_total))

        is_tagged = bool(
            total_evoked >= 5
            and ratio >= min_ratio
            and mean_evoked_hz >= min_evoked_hz
            and p_val <= max_p
        )
        results[uid] = {
            "n_opto_pulses": n_pulses,
            "opto_baseline_hz": mean_base_hz,
            "opto_evoked_hz": mean_evoked_hz,
            "opto_evoked_ratio": ratio,
            "opto_p_value": p_val,
            "is_optotagged": is_tagged,
            "opto_label": cre_class if is_tagged else "NONE",
        }
    return results
