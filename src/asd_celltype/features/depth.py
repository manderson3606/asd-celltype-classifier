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


def strip_layer_suffix(acronym: str) -> str:
    """Return base cortical area acronym without layer suffix (e.g. 'VISp2/3' -> 'VISp')."""
    if not isinstance(acronym, str):
        return ""
    s = acronym.strip()
    if not s:
        return ""
    return _LAYER_RE.sub("", s)


def extract_layer_from_acronym(acronym: str) -> str:
    """Extract cortical layer label ('L1', 'L2/3', 'L4', 'L5', 'L6', or 'unknown')."""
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


def is_isocortex_acronym(acronym: str) -> bool:
    """True if CCF acronym belongs to mouse isocortex (excluding VISC=visceral? No, VISC is visceral cortex in isocortex!)."""
    if not isinstance(acronym, str):
        return False
    s = acronym.strip()
    if not s or s in ("void", "root", "grey", "fiber tracts"):
        return False
    base = strip_layer_suffix(s)
    return any(base.startswith(p) for p in ISOCORTEX_PREFIXES)


def is_visual_cortex_acronym(acronym: str) -> bool:
    """True if CCF acronym is in visual cortex (VISp, VISl, VISal, VISam, VISpm, VISrl, etc., excluding VISC)."""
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
