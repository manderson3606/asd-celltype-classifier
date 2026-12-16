"""Anatomical CCF cortical region filtering and normalized cortical depth."""

from __future__ import annotations

import re
import numpy as np
import pandas as pd

# Allen CCFv3 isocortex area prefixes (excludes hippocampal, subcortical, fiber tracts, void/root)
ISOCORTEX_PREFIXES = (
    "FRP",
    "MOp",
    "MOs",
    "SSp",
    "SSs",
    "GU",
    "VISC",
    "AUD",
    "VIS",
    "ACA",
    "PL",
    "ILA",
    "ORB",
    "AI",
    "RSP",
    "PTLp",
    "TEa",
    "PERI",
    "ECT",
)

VISUAL_PREFIXES = ("VIS",)
FRONTAL_PREFIXES = ("ACA", "PL", "ILA", "MOs", "MOp", "ORB", "FRP")

_LAYER_RE = re.compile(r"(1|2/3|2|3|4|5|6a|6b|6)$")

CCF_GRANULAR_BOUNDS: dict[str, tuple[float, float]] = {
    "L1": (0.00, 0.12),
    "L2/3": (0.12, 0.35),
    "L4": (0.35, 0.47),
    "L5": (0.47, 0.72),
    "L6a": (0.72, 0.94),
    "L6b": (0.94, 1.00),
    "L6": (0.72, 1.00),
}

CCF_AGRANULAR_BOUNDS: dict[str, tuple[float, float]] = {
    "L1": (0.00, 0.12),
    "L2/3": (0.12, 0.40),
    "L5": (0.40, 0.72),
    "L6a": (0.72, 0.94),
    "L6b": (0.94, 1.00),
    "L6": (0.72, 1.00),
}


def strip_layer_suffix(acronym: str) -> str:
    """Return base cortical area acronym without layer suffix (e.g. 'VISp2/3' -> 'VISp')."""
    if not isinstance(acronym, str):
        return ""
    s = acronym.strip()
    if not s:
        return ""
    return _LAYER_RE.sub("", s)


def extract_layer_from_acronym(acronym: str) -> str:
    """Extract coarse cortical layer label ('L1', 'L2/3', 'L4', 'L5', 'L6', or 'unknown')."""
    if not isinstance(acronym, str):
        return "unknown"
    m = _LAYER_RE.search(acronym.strip())
    if not m:
        return "unknown"
    lyr = m.group(1)
    if lyr in ("2", "3", "2/3"):
        return "L2/3"
    if lyr in ("6a", "6b", "6"):
        return "L6"
    return f"L{lyr}"


def extract_fine_layer_from_acronym(acronym: str) -> str:
    """Extract fine cortical layer label ('L1', 'L2/3', 'L4', 'L5', 'L6a', 'L6b', 'L6', or 'unknown')."""
    if not isinstance(acronym, str):
        return "unknown"
    m = _LAYER_RE.search(acronym.strip())
    if not m:
        return "unknown"
    lyr = m.group(1)
    if lyr in ("2", "3", "2/3"):
        return "L2/3"
    return f"L{lyr}"


def is_isocortex_acronym(acronym: str) -> bool:
    """True if CCF acronym belongs to mouse isocortex."""
    if not isinstance(acronym, str):
        return False
    s = acronym.strip()
    if not s or s in ("void", "root", "grey", "fiber tracts"):
        return False
    base = strip_layer_suffix(s)
    return any(base.startswith(p) for p in ISOCORTEX_PREFIXES)


def is_visual_cortex_acronym(acronym: str) -> bool:
    """True if CCF acronym is in visual cortex (VISp, VISl, VISal, etc., excluding VISC)."""
    if not isinstance(acronym, str):
        return False
    base = strip_layer_suffix(acronym.strip())
    if base.startswith("VISC"):
        return False
    return base.startswith("VIS")


def is_frontal_cortex_acronym(acronym: str) -> bool:
    """True if CCF acronym is in frontal/prefrontal cortex (ACA, PL, ILA, MOs, MOp, ORB, FRP)."""
    if not isinstance(acronym, str):
        return False
    base = strip_layer_suffix(acronym.strip())
    return any(base.startswith(p) for p in FRONTAL_PREFIXES)


def compute_probe_normalized_depth(
    channel_acronyms: pd.Series | np.ndarray,
    channel_axial_um: pd.Series | np.ndarray,
    unit_axial_um: pd.Series | np.ndarray,
    dorsal_is_larger: bool = True,
) -> np.ndarray:
    """Map unit axial positions linearly to normalized cortical depth in [0, 1].

    0.0 corresponds to the dorsal-most cortical channel (pia surface) and
    1.0 corresponds to the ventral-most cortical channel (white matter boundary).
    """
    acronyms = np.asarray(channel_acronyms, dtype=object)
    ch_pos = np.asarray(channel_axial_um, dtype=np.float64)
    u_pos = np.asarray(unit_axial_um, dtype=np.float64)

    ctx_mask = np.array([is_isocortex_acronym(str(a)) for a in acronyms], dtype=bool)
    ctx_pos = ch_pos[ctx_mask & np.isfinite(ch_pos)]
    if ctx_pos.size < 2:
        return np.full(u_pos.shape, np.nan, dtype=np.float64)

    if dorsal_is_larger:
        pia_pos = float(np.max(ctx_pos))
        wm_pos = float(np.min(ctx_pos))
        span = pia_pos - wm_pos
        if span <= 1e-6:
            return np.full(u_pos.shape, np.nan, dtype=np.float64)
        depth = (pia_pos - u_pos) / span
    else:
        pia_pos = float(np.min(ctx_pos))
        wm_pos = float(np.max(ctx_pos))
        span = wm_pos - pia_pos
        if span <= 1e-6:
            return np.full(u_pos.shape, np.nan, dtype=np.float64)
        depth = (u_pos - pia_pos) / span

    return np.clip(depth, 0.0, 1.0)


def compute_ccf_layer_anchored_depth(
    channel_acronyms: pd.Series | np.ndarray,
    channel_axial_um: pd.Series | np.ndarray,
    unit_acronyms: pd.Series | np.ndarray,
    unit_axial_um: pd.Series | np.ndarray,
    dorsal_is_larger: bool = True,
) -> np.ndarray:
    """Anchor cortical depth to canonical CCFv3 layer intervals (pia=0.0, WM=1.0).

    Prevents partial-depth probes or top-channel dropouts from shifting superficial
    layers deeper. Falls back to probe-span normalization if acronyms lack layer suffixes.
    """
    ch_acr = np.asarray(channel_acronyms, dtype=object)
    ch_pos = np.asarray(channel_axial_um, dtype=np.float64)
    u_acr = np.asarray(unit_acronyms, dtype=object)
    u_pos = np.asarray(unit_axial_um, dtype=np.float64)

    ch_layers = np.array([extract_fine_layer_from_acronym(str(a)) for a in ch_acr], dtype=object)
    u_layers = np.array([extract_fine_layer_from_acronym(str(a)) for a in u_acr], dtype=object)

    ctx_ch_mask = np.array([is_isocortex_acronym(str(a)) for a in ch_acr], dtype=bool)
    present_layers = set(ch_layers[ctx_ch_mask]) - {"unknown"}
    if not present_layers:
        return compute_probe_normalized_depth(ch_acr, ch_pos, u_pos, dorsal_is_larger=dorsal_is_larger)

    is_agranular = ("L4" not in present_layers) and ("L2/3" in present_layers and "L5" in present_layers)
    bounds = CCF_AGRANULAR_BOUNDS if is_agranular else CCF_GRANULAR_BOUNDS

    # Precompute dorsal/ventral axial bounds per layer on this probe
    layer_spans: dict[str, tuple[float, float]] = {}
    for lyr in present_layers:
        mask = ctx_ch_mask & (ch_layers == lyr) & np.isfinite(ch_pos)
        vals = ch_pos[mask]
        if vals.size > 0:
            if dorsal_is_larger:
                layer_spans[lyr] = (float(np.max(vals)), float(np.min(vals)))
            else:
                layer_spans[lyr] = (float(np.min(vals)), float(np.max(vals)))

    fallback = compute_probe_normalized_depth(ch_acr, ch_pos, u_pos, dorsal_is_larger=dorsal_is_larger)
    out = np.empty(u_pos.shape, dtype=np.float64)

    for i in range(u_pos.size):
        lyr = str(u_layers[i])
        if lyr in bounds and lyr in layer_spans and np.isfinite(u_pos[i]):
            d_top, d_bot = bounds[lyr]
            y_dorsal, y_ventral = layer_spans[lyr]
            span = (y_dorsal - y_ventral) if dorsal_is_larger else (y_ventral - y_dorsal)
            if span > 1e-6:
                frac = ((y_dorsal - u_pos[i]) if dorsal_is_larger else (u_pos[i] - y_dorsal)) / span
                frac = float(np.clip(frac, 0.0, 1.0))
            else:
                frac = 0.5
            out[i] = d_top + frac * (d_bot - d_top)
        else:
            out[i] = fallback[i]

    return np.clip(out, 0.0, 1.0)
