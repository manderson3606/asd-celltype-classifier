"""Multi-view NEMO contrastive pretraining with 3-way CORAL and variance regularization."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from asd_celltype.features.nemo_tensors import DOMAINS, assert_wt_only_dataframe, format_acg_channels


class ConvGNBlock2D(nn.Module):
    """Fast 2D conv block using GroupNorm + SiLU (no BatchNorm cross-lab leakage)."""

    def __init__(self, in_ch: int, out_ch: int, stride: tuple[int, int] = (1, 1)) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn = nn.GroupNorm(min(8, out_ch), out_ch)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.gn(self.conv(x)))


class WaveformEncoder(nn.Module):
    """2D multi-channel waveform patch + log-amplitude encoder with self/cross projections."""

    def __init__(self, emb_dim: int = 96) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            ConvGNBlock2D(4, 24, stride=(1, 2)),
            ConvGNBlock2D(24, 48, stride=(2, 2)),
            ConvGNBlock2D(48, 96, stride=(2, 2)),
            ConvGNBlock2D(96, 96, stride=(1, 2)),
        )
        self.amp_branch = nn.Sequential(nn.Linear(1, 16), nn.SiLU())
        self.emb_mlp = nn.Sequential(
            nn.Linear(96 * 2 + 16, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.proj_self = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.proj_cross = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def encode(self, wf_patch: torch.Tensor, wf_mask: torch.Tensor, log_amp_z: torch.Tensor) -> torch.Tensor:
        mask_bc = wf_mask.unsqueeze(-1).expand_as(wf_patch)
        x = torch.cat([wf_patch * mask_bc, mask_bc], dim=1)  # (B, 4, H, T)
        h = self.backbone(x)
        h_avg = h.mean(dim=(-2, -1))
        h_max = h.amax(dim=(-2, -1))
        a = self.amp_branch(log_amp_z.view(-1, 1))
        return self.emb_mlp(torch.cat([h_avg, h_max, a], dim=-1))

    def forward(
        self, wf_patch: torch.Tensor, wf_mask: torch.Tensor, log_amp_z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.encode(wf_patch, wf_mask, log_amp_z)
        proj_self = F.normalize(self.proj_self(emb), dim=-1)
        proj_cross = F.normalize(self.proj_cross(emb), dim=-1)
        return emb, proj_self, proj_cross


class ACGEncoder(nn.Module):
    """Full-resolution 3D autocorrelogram (rate quantiles x log lags) encoder."""

    def __init__(self, emb_dim: int = 96) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            ConvGNBlock2D(2, 24, stride=(1, 2)),
            ConvGNBlock2D(24, 48, stride=(2, 2)),
            ConvGNBlock2D(48, 96, stride=(2, 2)),
            ConvGNBlock2D(96, 96, stride=(1, 2)),
        )
        self.emb_mlp = nn.Sequential(
            nn.Linear(96 * 2, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.proj_self = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.proj_cross = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def encode(self, acg_2ch: torch.Tensor) -> torch.Tensor:
        h = self.backbone(acg_2ch)
        h_avg = h.mean(dim=(-2, -1))
        h_max = h.amax(dim=(-2, -1))
        return self.emb_mlp(torch.cat([h_avg, h_max], dim=-1))

    def forward(self, acg_2ch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.encode(acg_2ch)
        proj_self = F.normalize(self.proj_self(emb), dim=-1)
        proj_cross = F.normalize(self.proj_cross(emb), dim=-1)
        return emb, proj_self, proj_cross


class NEMOContrastiveModel(nn.Module):
    """Joint multi-view Waveform + 3D ACG representation model."""

    def __init__(self, emb_dim: int = 96) -> None:
        super().__init__()
        self.wf_encoder = WaveformEncoder(emb_dim=emb_dim)
        self.acg_encoder = ACGEncoder(emb_dim=emb_dim)

    def forward(
        self,
        wf_patch: torch.Tensor,
        wf_mask: torch.Tensor,
        log_amp_z: torch.Tensor,
        acg_2ch: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        emb_wf, self_wf, cross_wf = self.wf_encoder(wf_patch, wf_mask, log_amp_z)
        emb_acg, self_acg, cross_acg = self.acg_encoder(acg_2ch)
        return {
            "emb_wf": emb_wf,
            "proj_wf_self": self_wf,
            "proj_wf_cross": cross_wf,
            "emb_acg": emb_acg,
            "proj_acg_self": self_acg,
            "proj_acg_cross": cross_acg,
        }


def format_acg_channels_torch(acg_hz: torch.Tensor) -> torch.Tensor:
    """Vectorized torch equivalent of format_acg_channels for (B, R, L) -> (B, 2, R, L)."""
    arr = torch.clamp(acg_hz, min=0.0)
    ch0 = torch.log1p(arr)
    tail = torch.clamp(arr[..., 25:].mean(dim=-1, keepdim=True), min=0.5)
    ch1 = torch.log1p(torch.clamp(arr / tail, min=0.0, max=10.0))
    return torch.stack([ch0, ch1], dim=1)


def augment_waveform(
    wf_patch: torch.Tensor,
    wf_mask: torch.Tensor,
    log_amp_z: torch.Tensor,
    drop_prob: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized probe-drift, sample-jitter, channel-dropout, and noise augmentations."""
    bsz, _, n_rows, n_ts = wf_patch.shape
    device = wf_patch.device
    wf_out = wf_patch.clone()
    mask_out = wf_mask.clone()

    dy = torch.randint(-1, 2, (bsz,), device=device)
    for shift in (-1, 1):
        sel = dy == shift
        if torch.any(sel):
            wf_out[sel] = torch.roll(wf_out[sel], shifts=shift, dims=2)
            mask_out[sel] = torch.roll(mask_out[sel], shifts=shift, dims=2)
            edge_r = 0 if shift == 1 else n_rows - 1
            wf_out[sel, :, edge_r, :] = 0.0
            mask_out[sel, :, edge_r] = 0.0

    dt = torch.randint(-1, 2, (bsz,), device=device)
    for shift in (-1, 1):
        sel = dt == shift
        if torch.any(sel):
            wf_out[sel] = torch.roll(wf_out[sel], shifts=shift, dims=3)
            edge_t = 0 if shift == 1 else n_ts - 1
            wf_out[sel, :, :, edge_t] = 0.0

    keep = (torch.rand_like(mask_out) >= drop_prob).to(mask_out.dtype)
    half_row = n_rows // 2
    keep[:, 0, max(0, half_row - 1) : min(n_rows, half_row + 2)] = 1.0
    mask_out = mask_out * keep

    noise = 0.03 * torch.randn_like(wf_out) * mask_out.unsqueeze(-1)
    wf_out = torch.clamp(wf_out * mask_out.unsqueeze(-1) + noise, -2.5, 2.5)
    amp_out = log_amp_z + 0.04 * torch.randn_like(log_amp_z)
    return wf_out, mask_out, amp_out


def augment_acg(acg_hz: torch.Tensor, patch_drop_prob: float = 0.25) -> torch.Tensor:
    """Apply rate-jitter and random block-masking to raw (B, R, L) Hz ACGs -> (B, 2, R, L)."""
    bsz, n_rows, n_lags = acg_hz.shape
    device = acg_hz.device
    rate_scale = torch.exp(0.12 * torch.randn((bsz, 1, 1), device=device))
    acg_2ch = format_acg_channels_torch(acg_hz * rate_scale)

    do_drop = torch.rand((bsz,), device=device) < patch_drop_prob
    if torch.any(do_drop):
        r0s = torch.randint(0, max(1, n_rows - 1), (bsz,), device=device)
        c0s = torch.randint(0, max(1, n_lags - 3), (bsz,), device=device)
        for b in torch.where(do_drop)[0].tolist():
            r0 = int(r0s[b].item())
            c0 = int(c0s[b].item())
            acg_2ch[b, :, r0 : min(n_rows, r0 + 2), c0 : min(n_lags, c0 + 4)] = 0.0

    return torch.clamp(acg_2ch + 0.03 * torch.randn_like(acg_2ch), min=0.0)


def symmetric_infonce_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.10,
) -> tuple[torch.Tensor, float]:
    """Symmetric InfoNCE / SimCLR loss over L2-normalized paired embeddings."""
    logits = (z1 @ z2.T) / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    with torch.no_grad():
        top1 = float((torch.argmax(logits, dim=1) == labels).float().mean().item())
    return loss, top1


def variance_floor_loss(h: torch.Tensor, target_std: float = 0.8) -> torch.Tensor:
    """VICReg variance hinge preventing representation collapse across embedding dims."""
    std = torch.sqrt(h.var(dim=0, unbiased=False) + 1e-4)
    return F.relu(target_std - std).mean()


def coral_loss(h_src: torch.Tensor, h_tgt: torch.Tensor) -> torch.Tensor:
    """Deep CORAL loss matching feature means and covariances across domains."""
    n_s, n_t = h_src.shape[0], h_tgt.shape[0]
    if n_s < 4 or n_t < 4:
        return torch.tensor(0.0, device=h_src.device, dtype=h_src.dtype)
    d = h_src.shape[1]

    mean_s = h_src.mean(dim=0, keepdim=True)
    mean_t = h_tgt.mean(dim=0, keepdim=True)
    mean_pen = ((mean_s - mean_t) ** 2).mean()

    hs_c = h_src - mean_s
    ht_c = h_tgt - mean_t
    cov_s = (hs_c.T @ hs_c) / float(n_s - 1)
    cov_t = (ht_c.T @ ht_c) / float(n_t - 1)
    cov_pen = ((cov_s - cov_t) ** 2).sum() / float(4 * d * d)
    return mean_pen + cov_pen


def _linear_domain_probe_auc(features: np.ndarray, y_binary: np.ndarray, seed: int = 42) -> float:
    """5-fold stratified linear AUC measuring separability between two recording domains."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y_binary), dtype=np.float64)
    for tr, te in skf.split(features, y_binary):
        sc = StandardScaler()
        Xt = sc.fit_transform(features[tr])
        Xe = sc.transform(features[te])
        clf = LogisticRegression(max_iter=300, C=0.5, random_state=seed)
        clf.fit(Xt, y_binary[tr])
        oof[te] = clf.predict_proba(Xe)[:, 1]
    return float(roc_auc_score(y_binary, oof))


def _encode_all(
    model: NEMOContrastiveModel,
    wf_patch: np.ndarray,
    wf_mask: np.ndarray,
    log_amp_z: np.ndarray,
    acg_hz: np.ndarray,
    acg_act_hz: np.ndarray,
    acg_pas_hz: np.ndarray,
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    """Run deterministic inference across all WT units (including VB active & passive)."""
    model.eval()
    n = wf_patch.shape[0]
    emb_wf_list, emb_acg_list, emb_act_list, emb_pas_list = [], [], [], []
    with torch.no_grad():
        for i0 in range(0, n, batch_size):
            i1 = min(n, i0 + batch_size)
            wfp = torch.from_numpy(wf_patch[i0:i1])
            wfm = torch.from_numpy(wf_mask[i0:i1])
            amp = torch.from_numpy(log_amp_z[i0:i1])
            acg = torch.from_numpy(format_acg_channels(acg_hz[i0:i1]))
            act = torch.from_numpy(format_acg_channels(acg_act_hz[i0:i1]))
            pas = torch.from_numpy(format_acg_channels(acg_pas_hz[i0:i1]))

            emb_wf_list.append(model.wf_encoder.encode(wfp, wfm, amp).cpu().numpy())
            emb_acg_list.append(model.acg_encoder.encode(acg).cpu().numpy())
            emb_act_list.append(model.acg_encoder.encode(act).cpu().numpy())
            emb_pas_list.append(model.acg_encoder.encode(pas).cpu().numpy())
    return {
        "emb_wf": np.vstack(emb_wf_list).astype(np.float32),
        "emb_acg": np.vstack(emb_acg_list).astype(np.float32),
        "emb_acg_act": np.vstack(emb_act_list).astype(np.float32),
        "emb_acg_pas": np.vstack(emb_pas_list).astype(np.float32),
    }


def pretrain_nemo(cfg: dict[str, Any]) -> tuple[Path, Path]:
    """Pretrain multi-view NEMO Waveform + 3D ACG encoders on WT-only Allen + IBL units."""
    nemo_cfg = cfg["nemo"]
    tensor_dir = Path(cfg["paths"]["nemo_tensor_dir"])
    ckpt_dir = Path(cfg["paths"]["nemo_ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(int(nemo_cfg.get("num_threads", 4)))
    seed = int(nemo_cfg.get("seed", 42))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    meta = pd.read_parquet(tensor_dir / "nemo_metadata.parquet")
    assert_wt_only_dataframe(meta, context="pretrain_nemo")
    allowed_domains = set(DOMAINS.keys())
    found_domains = set(meta["dataset"].unique())
    if not found_domains <= allowed_domains:
        raise ValueError(f"Unexpected datasets in NEMO pretraining pool: {found_domains}")

    npz = np.load(tensor_dir / "nemo_tensors.npz")
    wf_patch = npz["wf_patch"].astype(np.float32)
    wf_mask = npz["wf_mask"].astype(np.float32)
    wf_log_amp = npz["wf_log_amp"].astype(np.float32)
    acg3d_hz = npz["acg3d_hz"].astype(np.float32)
    acg3d_act_hz = npz["acg3d_act_hz"].astype(np.float32)
    acg3d_pas_hz = npz["acg3d_pas_hz"].astype(np.float32)
    has_act_pas = npz["has_act_pas"].astype(bool)

    amp_mean = float(np.mean(wf_log_amp))
    amp_std = max(float(np.std(wf_log_amp)), 1e-6)
    log_amp_z = ((wf_log_amp - amp_mean) / amp_std).astype(np.float32)

    domain_arr = meta["domain_id"].to_numpy(dtype=int)
    raw_feat = np.hstack(
        [
            wf_patch[:, 0, 5, :],
            log_amp_z[:, None],
            np.log1p(acg3d_hz).mean(axis=1),
        ]
    )
    y_allen_ibl = (domain_arr == DOMAINS["ibl_wt"]).astype(int)
    raw_auc_allen_vs_ibl = _linear_domain_probe_auc(raw_feat, y_allen_ibl, seed=seed)
    vc_vb_mask = np.isin(domain_arr, [DOMAINS["allen_vc"], DOMAINS["allen_vb"]])
    raw_auc_vc_vs_vb = _linear_domain_probe_auc(
        raw_feat[vc_vb_mask], (domain_arr[vc_vb_mask] == DOMAINS["allen_vb"]).astype(int), seed=seed
    )

    emb_dim = int(nemo_cfg["emb_dim"])
    model = NEMOContrastiveModel(emb_dim=emb_dim)

    init_embs = _encode_all(model, wf_patch, wf_mask, log_amp_z, acg3d_hz, acg3d_act_hz, acg3d_pas_hz)
    init_mm = np.hstack([init_embs["emb_wf"], init_embs["emb_acg"]])
    init_auc_allen_vs_ibl = _linear_domain_probe_auc(init_mm, y_allen_ibl, seed=seed)
    init_auc_vc_vs_vb = _linear_domain_probe_auc(
        init_mm[vc_vb_mask], (domain_arr[vc_vb_mask] == DOMAINS["allen_vb"]).astype(int), seed=seed
    )

    idx_vc = np.where(domain_arr == DOMAINS["allen_vc"])[0]
    idx_vb = np.where(domain_arr == DOMAINS["allen_vb"])[0]
    idx_ibl = np.where(domain_arr == DOMAINS["ibl_wt"])[0]

    epochs = int(nemo_cfg["epochs"])
    lr = float(nemo_cfg["lr"])
    wd = float(nemo_cfg["weight_decay"])
    lambda_cross = float(nemo_cfg.get("lambda_cross", 0.5))
    lambda_var = float(nemo_cfg.get("lambda_var", 0.5))
    lambda_coral = float(nemo_cfg.get("lambda_coral", 0.3))
    coral_warmup = max(1, int(nemo_cfg.get("coral_warmup_epochs", 5)))
    n_b_vc, n_b_vb, n_b_ibl = 104, 104, 48
    steps_per_epoch = max(1, (len(idx_vc) + len(idx_vb)) // (n_b_vc + n_b_vb))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    wf_patch_t = torch.from_numpy(wf_patch)
    wf_mask_t = torch.from_numpy(wf_mask)
    log_amp_t = torch.from_numpy(log_amp_z)
    acg_hz_t = torch.from_numpy(acg3d_hz)
    acg_act_t = torch.from_numpy(acg3d_act_hz)
    acg_pas_t = torch.from_numpy(acg3d_pas_hz)
    has_ap_t = torch.from_numpy(has_act_pas)

    history: list[dict[str, float]] = []
    t_start = time.time()
    print(
        f"Starting multi-view NEMO pretraining: {len(meta)} WT units "
        f"(VC={len(idx_vc)}, VB={len(idx_vb)}, IBL={len(idx_ibl)}), "
        f"{epochs} epochs x {steps_per_epoch} steps..."
    )

    for epoch in range(1, epochs + 1):
        model.train()
        coral_w = lambda_coral * min(1.0, float(epoch) / float(coral_warmup))
        ep_tot, ep_wf, ep_acg, ep_cross, ep_coral = [], [], [], [], []
        ep_wf_t1, ep_acg_t1, ep_cross_t1, ep_std_wf, ep_std_acg = [], [], [], [], []
        vc_perm = rng.permutation(idx_vc)
        vb_perm = rng.permutation(idx_vb)

        for step in range(steps_per_epoch):
            s_vc = (step * n_b_vc) % len(idx_vc)
            b_vc = vc_perm[s_vc : s_vc + n_b_vc]
            if len(b_vc) < n_b_vc:
                b_vc = np.concatenate([b_vc, rng.choice(idx_vc, size=n_b_vc - len(b_vc), replace=True)])
            s_vb = (step * n_b_vb) % len(idx_vb)
            b_vb = vb_perm[s_vb : s_vb + n_b_vb]
            if len(b_vb) < n_b_vb:
                b_vb = np.concatenate([b_vb, rng.choice(idx_vb, size=n_b_vb - len(b_vb), replace=True)])
            b_ibl = rng.choice(idx_ibl, size=n_b_ibl, replace=len(idx_ibl) < n_b_ibl)

            batch_idx = np.concatenate([b_vc, b_vb, b_ibl])
            dom_b = torch.cat(
                [
                    torch.zeros(n_b_vc, dtype=torch.long),
                    torch.ones(n_b_vb, dtype=torch.long),
                    torch.full((n_b_ibl,), 2, dtype=torch.long),
                ]
            )
            idx_t = torch.from_numpy(batch_idx)

            # Paired within-modality waveform views
            w1, mk1, a1 = augment_waveform(wf_patch_t[idx_t], wf_mask_t[idx_t], log_amp_t[idx_t])
            w2, mk2, a2 = augment_waveform(wf_patch_t[idx_t], wf_mask_t[idx_t], log_amp_t[idx_t])

            # Paired within-modality ACG views: VB uses active vs passive blocks directly!
            ap_b = has_ap_t[idx_t]
            raw_acg_v1 = torch.where(ap_b[:, None, None], acg_act_t[idx_t], acg_hz_t[idx_t])
            raw_acg_v2 = torch.where(ap_b[:, None, None], acg_pas_t[idx_t], acg_hz_t[idx_t])
            c1 = augment_acg(raw_acg_v1)
            c2 = augment_acg(raw_acg_v2)

            ew1, sw1, cw1 = model.wf_encoder(w1, mk1, a1)
            _, sw2, _ = model.wf_encoder(w2, mk2, a2)
            ea1, sa1, ca1 = model.acg_encoder(c1)
            _, sa2, _ = model.acg_encoder(c2)

            l_wf, wf_t1 = symmetric_infonce_loss(sw1, sw2, temperature=0.10)
            l_acg, acg_t1 = symmetric_infonce_loss(sa1, sa2, temperature=0.10)
            l_cross, cross_t1 = symmetric_infonce_loss(cw1, ca1, temperature=0.15)
            l_var = variance_floor_loss(ew1) + variance_floor_loss(ea1)

            m0, m1, m2 = dom_b == 0, dom_b == 1, dom_b == 2
            l_coral = (
                coral_loss(ew1[m0], ew1[m1])
                + coral_loss(ew1[m0], ew1[m2])
                + coral_loss(ew1[m1], ew1[m2])
                + coral_loss(ea1[m0], ea1[m1])
                + coral_loss(ea1[m0], ea1[m2])
                + coral_loss(ea1[m1], ea1[m2])
            ) / 6.0

            loss = l_wf + l_acg + lambda_cross * l_cross + lambda_var * l_var + coral_w * l_coral
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            ep_tot.append(float(loss.item()))
            ep_wf.append(float(l_wf.item()))
            ep_acg.append(float(l_acg.item()))
            ep_cross.append(float(l_cross.item()))
            ep_coral.append(float(l_coral.item()))
            ep_wf_t1.append(wf_t1)
            ep_acg_t1.append(acg_t1)
            ep_cross_t1.append(cross_t1)
            ep_std_wf.append(float(ew1.detach().std(dim=0).mean().item()))
            ep_std_acg.append(float(ea1.detach().std(dim=0).mean().item()))

        scheduler.step()
        rec = {
            "epoch": epoch,
            "loss_total": float(np.mean(ep_tot)),
            "loss_wf": float(np.mean(ep_wf)),
            "loss_acg": float(np.mean(ep_acg)),
            "loss_infonce": float(np.mean(ep_cross)),
            "loss_state": float(np.mean(ep_acg)),
            "loss_coral": float(np.mean(ep_coral)),
            "wf_top1": float(np.mean(ep_wf_t1)),
            "acg_top1": float(np.mean(ep_acg_t1)),
            "cross_top1": float(np.mean(ep_cross_t1)),
            "std_wf": float(np.mean(ep_std_wf)),
            "std_acg": float(np.mean(ep_std_acg)),
        }
        history.append(rec)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  Epoch {epoch:02d}/{epochs} ({time.time()-t_start:.1f}s) | "
                f"tot={rec['loss_total']:.3f} wf={rec['loss_wf']:.2f}(t1={rec['wf_top1']:.2f}) "
                f"acg={rec['loss_acg']:.2f}(t1={rec['acg_top1']:.2f}) "
                f"cross={rec['loss_infonce']:.2f}(t1={rec['cross_top1']:.3f}) "
                f"coral={rec['loss_coral']:.4f} std={rec['std_wf']:.2f}/{rec['std_acg']:.2f}"
            )

    embs = _encode_all(model, wf_patch, wf_mask, log_amp_z, acg3d_hz, acg3d_act_hz, acg3d_pas_hz)
    final_mm = np.hstack([embs["emb_wf"], embs["emb_acg"]])
    final_auc_allen_vs_ibl = _linear_domain_probe_auc(final_mm, y_allen_ibl, seed=seed)
    final_auc_vc_vs_vb = _linear_domain_probe_auc(
        final_mm[vc_vb_mask], (domain_arr[vc_vb_mask] == DOMAINS["allen_vb"]).astype(int), seed=seed
    )
    final_wf_auc_allen_vs_ibl = _linear_domain_probe_auc(embs["emb_wf"], y_allen_ibl, seed=seed)

    act_ap = embs["emb_acg_act"][has_act_pas]
    pas_ap = embs["emb_acg_pas"][has_act_pas]
    act_n = act_ap / np.maximum(np.linalg.norm(act_ap, axis=1, keepdims=True), 1e-8)
    pas_n = pas_ap / np.maximum(np.linalg.norm(pas_ap, axis=1, keepdims=True), 1e-8)
    vb_ap_cos = float(np.mean(np.sum(act_n * pas_n, axis=1))) if len(act_ap) else float("nan")

    # 512-way cross-modal retrieval in cross projection space (plus normalized embedding cosine)
    sub_idx = rng.choice(len(meta), size=min(512, len(meta)), replace=False)
    model.eval()
    with torch.no_grad():
        _, _, cw_eval = model.wf_encoder(
            wf_patch_t[sub_idx], wf_mask_t[sub_idx], log_amp_t[sub_idx]
        )
        _, _, ca_eval = model.acg_encoder(torch.from_numpy(format_acg_channels(acg3d_hz[sub_idx])))
        sim = (cw_eval @ ca_eval.T).cpu().numpy()
    ranks = np.argsort(-sim, axis=1)
    targets = np.arange(len(sub_idx))
    ret_top1 = float(np.mean(ranks[:, 0] == targets))
    ret_top5 = float(np.mean([targets[i] in ranks[i, :5] for i in range(len(sub_idx))]))

    summary = {
        "n_pretrain_units": int(len(meta)),
        "domain_counts": meta["dataset"].value_counts().to_dict(),
        "raw_domain_probe_auc_allen_vs_ibl": raw_auc_allen_vs_ibl,
        "raw_domain_probe_auc_vc_vs_vb": raw_auc_vc_vs_vb,
        "init_emb_domain_probe_auc_allen_vs_ibl": init_auc_allen_vs_ibl,
        "init_emb_domain_probe_auc_vc_vs_vb": init_auc_vc_vs_vb,
        "final_emb_domain_probe_auc_allen_vs_ibl": final_auc_allen_vs_ibl,
        "final_wf_emb_domain_probe_auc_allen_vs_ibl": final_wf_auc_allen_vs_ibl,
        "final_emb_domain_probe_auc_vc_vs_vb": final_auc_vc_vs_vb,
        "vb_active_vs_passive_emb_cosine": vb_ap_cos,
        "eval_512_retrieval_top1": ret_top1,
        "eval_512_retrieval_top5": ret_top5,
        "history": history,
    }

    ckpt_path = ckpt_dir / "nemo_pretrained.pt"
    emb_path = ckpt_dir / "nemo_embeddings.npz"
    hist_path = ckpt_dir / "nemo_pretrain_history.json"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "emb_dim": emb_dim,
            "amp_mean": amp_mean,
            "amp_std": amp_std,
            "nemo_cfg": nemo_cfg,
        },
        ckpt_path,
    )
    np.savez_compressed(
        emb_path,
        emb_wf=embs["emb_wf"],
        emb_acg=embs["emb_acg"],
        emb_acg_act=embs["emb_acg_act"],
        emb_acg_pas=embs["emb_acg_pas"],
        wf_log_amp_z=log_amp_z,
    )
    hist_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Multi-view NEMO Pretraining complete -> {ckpt_path}\n"
        f"  Domain AUC (Allen vs IBL WT): raw={raw_auc_allen_vs_ibl:.3f}, "
        f"init={init_auc_allen_vs_ibl:.3f} -> final={final_auc_allen_vs_ibl:.3f} "
        f"(wf_only={final_wf_auc_allen_vs_ibl:.3f})\n"
        f"  Domain AUC (VC vs VB):        raw={raw_auc_vc_vs_vb:.3f}, "
        f"init={init_auc_vc_vs_vb:.3f} -> final={final_auc_vc_vs_vb:.3f}\n"
        f"  VB Active-vs-Passive ACG cosine={vb_ap_cos:.4f} | 512-way cross retrieval top1={ret_top1:.3f}, top5={ret_top5:.3f}"
    )
    return ckpt_path, emb_path
