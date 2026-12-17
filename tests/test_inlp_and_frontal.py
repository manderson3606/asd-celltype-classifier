"""Unit tests for INLP nullspace projection and Stage 2.4a WT frontal cohort filtering."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from asd_celltype.models.inlp import fit_inlp_projection
from asd_celltype.validation.frontal_wt_gate import classify_frontal_subregion, is_prefrontal_mos_acronym


def test_inlp_projection_removes_domain_preserves_signal_and_is_idempotent() -> None:
    rng = np.random.default_rng(17)
    n = 600
    d = 32
    domain_ids = np.repeat([0, 1, 2], n // 3)
    y_class = (rng.random(n) < 0.3).astype(int)

    # Construct orthogonal latent directions: dim 0 = Allen vs IBL, dim 1 = VC vs VB, dim 2 = biological class
    Z = rng.normal(scale=0.5, size=(n, d)).astype(np.float32)
    Z[domain_ids == 2, 0] += 3.0
    Z[domain_ids == 1, 1] += 3.0
    Z[y_class == 1, 2] += 2.8

    proj = fit_inlp_projection(Z, domain_ids, n_iters=3, reg_c=2.0, seed=42)
    Q = proj.basis_q
    assert Q.shape[1] >= 2
    assert np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-6)

    Z_p = proj.transform(Z)
    Z_pp = proj.transform(Z_p)
    assert np.allclose(Z_p, Z_pp, atol=1e-4)

    # Domain separability must collapse toward 0.5 while biological class signal stays > 0.90
    y_lab = (domain_ids == 2).astype(int)
    auc_lab_before = roc_auc_score(y_lab, LogisticRegression().fit(Z, y_lab).predict_proba(Z)[:, 1])
    auc_lab_after = roc_auc_score(y_lab, LogisticRegression().fit(Z_p, y_lab).predict_proba(Z_p)[:, 1])
    auc_bio_after = roc_auc_score(y_class, LogisticRegression().fit(Z_p, y_class).predict_proba(Z_p)[:, 1])
    assert auc_lab_before > 0.98
    assert auc_lab_after < 0.62
    assert auc_bio_after > 0.90


def test_inlp_rejects_non_wt_domain_id() -> None:
    Z = np.zeros((10, 8), dtype=np.float32)
    bad_dom = np.array([0, 1, 2, 3, 0, 1, 2, 0, 1, 2])
    with pytest.raises(ValueError, match="WT-only"):
        fit_inlp_projection(Z, bad_dom, n_iters=1)


def test_frontal_subregion_and_prefrontal_filters() -> None:
    assert is_prefrontal_mos_acronym("MOs6a")
    assert is_prefrontal_mos_acronym("ACAv5")
    assert is_prefrontal_mos_acronym("PL2/3")
    assert is_prefrontal_mos_acronym("ILA5")
    assert is_prefrontal_mos_acronym("ORBl6a")
    assert not is_prefrontal_mos_acronym("MOp6a")
    assert not is_prefrontal_mos_acronym("VISp5")

    assert classify_frontal_subregion("MOs6a") == "MOs"
    assert classify_frontal_subregion("ACAd5") == "ACA"
    assert classify_frontal_subregion("MOp5") == "MOp"
    assert classify_frontal_subregion("PL5") == "PL_ILA_ORB_FRP"
