"""Unit tests for NEMO canonical tensorization, CORAL/InfoNCE losses, WT guard, and calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from asd_celltype.features.nemo_tensors import (
    assert_wt_only_dataframe,
    canonicalize_2d_waveform_patch,
    compute_full_3d_acg_tensor,
    format_acg_channels,
)
from asd_celltype.models.nemo_contrastive import (
    NEMOContrastiveModel,
    augment_acg,
    augment_waveform,
    coral_loss,
    symmetric_infonce_loss,
    variance_floor_loss,
)
from asd_celltype.models.nemo_heads import (
    NEMOEmbeddingHead,
    apply_logit_offsets,
    fit_nested_logit_offsets,
)


def _make_np1_geometry(n_rows: int = 16) -> np.ndarray:
    """Create staggered 4-column Neuropixels 1.0 channel coordinates (x in {11,27,43,59}, dy=20um)."""
    x_pattern = [43.0, 11.0, 59.0, 27.0]
    coords = []
    for i in range(n_rows * 2):
        y = 20.0 + (i // 2) * 20.0
        x = x_pattern[i % 4]
        coords.append([x, y])
    return np.array(coords, dtype=np.float64)


def _make_2d_spike_patch(xy: np.ndarray, peak_idx: int) -> np.ndarray:
    t = np.linspace(-1.0, 1.7, 82)
    base = -90.0 * np.exp(-0.5 * (t / 0.18) ** 2) + 32.0 * np.exp(-0.5 * ((t - 0.52) / 0.28) ** 2)
    xp, yp = xy[peak_idx]
    wf = np.zeros((82, len(xy)), dtype=np.float64)
    for c, (xc, yc) in enumerate(xy):
        dist = np.hypot(xc - xp, yc - yp)
        wf[:, c] = base * np.exp(-dist / 45.0)
    return wf


def test_canonicalize_2d_patch_column_and_ordering_invariance() -> None:
    xy = _make_np1_geometry(n_rows=14)
    # Test all 4 staggered x-columns (indices 10..13 have x in {59, 27, 43, 11})
    for peak_idx in (10, 11, 12, 13):
        wf_seq = _make_2d_spike_patch(xy, peak_idx)
        p_seq, m_seq, log_amp, is_pos = canonicalize_2d_waveform_patch(
            wf_seq, xy, peak_local_idx=peak_idx, apply_butterworth=False
        )
        assert p_seq.shape == (2, 11, 61)
        assert m_seq.shape == (2, 11)
        assert is_pos == 0.0
        assert log_amp > 1.5
        # Peak channel must always sit at (col=0, row=5) with normalized trough == -1.0
        assert m_seq[0, 5] == 1.0
        assert np.isclose(np.min(p_seq[0, 5]), -1.0, atol=0.02)

        # Permute channels (simulating IBL distance-sorted vs Allen sequential order)
        perm = np.random.default_rng(peak_idx + 100).permutation(len(xy))
        new_peak = int(np.where(perm == peak_idx)[0][0])
        p_perm, m_perm, _, _ = canonicalize_2d_waveform_patch(
            wf_seq[:, perm], xy[perm], peak_local_idx=new_peak, apply_butterworth=False
        )
        assert np.allclose(p_seq, p_perm, atol=1e-5)
        assert np.array_equal(m_seq, m_perm)

    # Dropped channels should remain masked cleanly as 0.0
    keep = np.arange(len(xy)) != 10
    p_drop, m_drop, _, _ = canonicalize_2d_waveform_patch(
        wf_seq[:, keep], xy[keep], peak_local_idx=int(np.where(keep)[0].tolist().index(11))
    )
    assert m_drop.sum() < m_seq.sum()
    assert np.allclose(p_drop * (1.0 - m_drop[..., None]), 0.0)


def test_full_3d_acg_tensor_and_formatting() -> None:
    rng = np.random.default_rng(42)
    st = np.cumsum(rng.exponential(0.04, size=1000) + 0.002)
    acg = compute_full_3d_acg_tensor(st, n_rate_bins=10)
    assert acg.shape == (10, 40)
    assert np.all(np.isfinite(acg))
    assert np.all(acg >= 0.0)

    fmt = format_acg_channels(acg)
    assert fmt.shape == (2, 10, 40)
    assert np.all(np.isfinite(fmt))


def test_nemo_encoders_augmentations_and_losses() -> None:
    torch.manual_seed(0)
    bsz = 16
    wf = torch.randn(bsz, 2, 11, 61, requires_grad=False)
    mask = torch.ones(bsz, 2, 11)
    amp = torch.randn(bsz)
    acg_hz = torch.rand(bsz, 10, 40) * 20.0

    wf_a, m_a, amp_a = augment_waveform(wf, mask, amp)
    assert wf_a.shape == (bsz, 2, 11, 61)
    assert torch.all(m_a[:, 0, 4:7].sum(dim=-1) >= 1.0)  # peak channel preserved across +/-1 shift
    acg_a = augment_acg(acg_hz)
    assert acg_a.shape == (bsz, 2, 10, 40)

    model = NEMOContrastiveModel(emb_dim=64)
    out = model(wf_a, m_a, amp_a, acg_a)
    assert out["emb_wf"].shape == (bsz, 64)
    assert out["proj_wf_self"].shape == (bsz, 64)
    assert out["proj_wf_cross"].shape == (bsz, 64)
    assert out["emb_acg"].shape == (bsz, 64)
    assert float(out["emb_wf"].std(dim=0).mean().item()) > 0.05

    l_nce, top1 = symmetric_infonce_loss(out["proj_wf_cross"], out["proj_acg_cross"], temperature=0.15)
    assert torch.isfinite(l_nce)
    assert 0.0 <= top1 <= 1.0

    # CORAL invariance & shift sensitivity + VICReg variance floor + differentiability
    x_same = torch.randn(20, 32, requires_grad=True)
    assert torch.isclose(coral_loss(x_same, x_same.detach()), torch.tensor(0.0), atol=1e-6)
    x_shift = x_same * 2.0 + 1.5
    c_loss = coral_loss(x_same, x_shift.detach() + 0.0 * x_shift)
    assert c_loss.item() > 0.1
    l_var = variance_floor_loss(out["emb_wf"]) + variance_floor_loss(out["emb_acg"])
    assert torch.isfinite(l_var)
    total = l_nce + c_loss + l_var
    total.backward()


def test_wt_only_guard_blocks_asd_genotypes() -> None:
    df_ok = pd.DataFrame({"genotype": ["WT", "WT"], "subject": ["NYU-1", "NYU-2"]})
    assert_wt_only_dataframe(df_ok, context="test")

    for bad_gen in ["Fmr1", "Cntnap2", "Shank3B"]:
        with pytest.raises(ValueError, match="Non-WT"):
            assert_wt_only_dataframe(pd.DataFrame({"genotype": ["WT", bad_gen]}), context="test")

    for bad_subj in ["FMR12", "CSP03", "SH99"]:
        with pytest.raises(ValueError, match="ASD subjects"):
            assert_wt_only_dataframe(pd.DataFrame({"subject": ["NYU-1", bad_subj]}), context="test")


def test_nested_logit_offset_calibration_and_head() -> None:
    rng = np.random.default_rng(7)
    n = 160
    X = pd.DataFrame(rng.normal(size=(n, 16)), columns=[f"f{i}" for i in range(16)])
    y = np.array([0] * 100 + [1] * 25 + [2] * 25 + [3] * 10)
    # Inject class signal
    for k in range(1, 4):
        X.loc[y == k, f"f{k}"] += 2.2

    head = NEMOEmbeddingHead([f"f{i}" for i in range(16)], epochs=20, seed=42)
    head.fit(X, y)
    probs = head.predict_proba(X)
    assert probs.shape == (n, 4)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    offs = fit_nested_logit_offsets(probs, y)
    assert offs.shape == (4,)
    assert offs[0] == 0.0
    p_cal = apply_logit_offsets(probs, offs)
    assert np.allclose(p_cal.sum(axis=1), 1.0, atol=1e-5)
