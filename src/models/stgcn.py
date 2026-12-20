"""E-05: PyTorch Spatio-Temporal Graph Convolutional Network (STGCN, Yu et al. 2018) — GPU-optimized."""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_chebyshev_polynomials(adj_mx: np.ndarray, K: int = 3) -> np.ndarray:
    """
    Compute Chebyshev polynomial basis T_0(L_tilde), ..., T_{K-1}(L_tilde) over the
    symmetrized normalized graph Laplacian L_tilde = (2 / lambda_max) * L - I.
    """
    n = adj_mx.shape[0]
    A = np.maximum(adj_mx.astype(np.float64), adj_mx.T.astype(np.float64))
    np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=1)
    safe_deg = np.where(deg > 0.0, deg, 1.0)
    d_inv_sqrt = np.where(deg > 0.0, np.power(safe_deg, -0.5), 0.0)
    D_inv_sqrt = np.diag(d_inv_sqrt)
    L_sym = np.eye(n) - D_inv_sqrt @ A @ D_inv_sqrt
    eigvals = np.linalg.eigvalsh(L_sym)
    lambda_max = max(float(eigvals.max()), 1e-6)
    L_tilde = (2.0 / lambda_max) * L_sym - np.eye(n)

    cheb = [np.eye(n, dtype=np.float32)]
    if K > 1:
        cheb.append(L_tilde.astype(np.float32))
    for _ in range(2, K):
        cheb.append((2.0 * (L_tilde @ cheb[-1]) - cheb[-2]).astype(np.float32))
    return np.stack(cheb, axis=0)  # (K, N, N)


class TemporalGLUConv(nn.Module):
    """Unpadded 1D Gated Linear Unit (GLU) temporal convolution (Yu et al., 2018): P * sigmoid(Q) + res."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.kt = kernel_size
        self.conv = nn.Conv2d(in_channels, 2 * out_channels, kernel_size=(kernel_size, 1))
        self.res_proj = (
            nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1))
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        p, q = torch.chunk(out, 2, dim=1)
        res = self.res_proj(x[:, :, self.kt - 1 :, :])
        return p * torch.sigmoid(q) + res


class ChebGraphConv(nn.Module):
    """Contiguous Chebyshev spectral graph convolution using cuDNN 1x1 Conv2d (zero permute copies)."""

    def __init__(self, in_channels: int, out_channels: int, K: int) -> None:
        super().__init__()
        self.K = K
        self.proj = nn.Conv2d(K * in_channels, out_channels, kernel_size=(1, 1))

    def forward(self, x: torch.Tensor, cheb_poly: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, T, N), cheb_poly: (K, N, N)
        supports = [torch.matmul(x, cheb_poly[k]) for k in range(self.K)]
        cat = torch.cat(supports, dim=1)  # (B, K*C_in, T, N) contiguous
        return self.proj(cat)


class STConvBlock(nn.Module):
    """Yu et al. (2018) Sandwich ST-Conv block: TemporalGLU -> ChebGraphConv + ReLU -> TemporalGLU -> BN."""

    def __init__(
        self,
        in_channels: int,
        spatial_channels: int,
        out_channels: int,
        K: int = 3,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.t_conv1 = TemporalGLUConv(in_channels, spatial_channels, kernel_size=3)
        self.g_conv = ChebGraphConv(spatial_channels, spatial_channels, K=K)
        self.t_conv2 = TemporalGLUConv(spatial_channels, out_channels, kernel_size=3)
        self.norm = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cheb_poly: torch.Tensor) -> torch.Tensor:
        h = self.t_conv1(x)
        h = F.relu(self.g_conv(h, cheb_poly))
        h = self.t_conv2(h)
        return self.dropout(self.norm(h))


class STGCNNet(nn.Module):
    """
    Multi-Horizon STGCN (Yu et al., 2018) with residual anchor around current speed.
    Temporal length shrinks naturally across two unpadded ST-Conv blocks: T=12 -> 8 -> 4 -> 1.
    Input:  (B, 5, 12, N)  [z_speed, sin_tod, cos_tod, sin_dow, is_wknd]
    Output: (B, num_horizons, N) predicted speeds in z-scored space.
    """

    def __init__(
        self,
        num_nodes: int,
        cheb_poly: np.ndarray,
        in_channels: int = 5,
        hidden_channels: int = 64,
        spatial_channels: int = 32,
        history_steps: int = 12,
        num_horizons: int = 3,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        K = cheb_poly.shape[0]
        self.register_buffer("cheb_poly", torch.tensor(cheb_poly, dtype=torch.float32))
        self.block1 = STConvBlock(in_channels, spatial_channels, hidden_channels, K=K, dropout=dropout)
        self.block2 = STConvBlock(hidden_channels, spatial_channels, hidden_channels, K=K, dropout=dropout)
        rem_t = history_steps - 8  # Two blocks x 2 convs x (kt-1=2) = 8 steps trimmed -> rem_t = 4
        self.temporal_out = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=(rem_t, 1))
        self.head = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv2d(hidden_channels, num_horizons, kernel_size=(1, 1)),
        )
        self.node_bias = nn.Parameter(torch.zeros(1, num_horizons, num_nodes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last_speed = x[:, 0, -1, :].unsqueeze(1)
        h = self.block1(x, self.cheb_poly)
        h = self.block2(h, self.cheb_poly)
        h = self.temporal_out(h)
        delta = self.head(h).squeeze(2)
        return last_speed + delta + self.node_bias


def compute_time_features(timestamps: pd.DatetimeIndex) -> np.ndarray:
    """Four cyclical calendar features: sin_tod, cos_tod, sin_dow, is_weekend."""
    hour_f = (timestamps.hour + timestamps.minute / 60.0).values.astype(np.float32)
    dow = timestamps.dayofweek.values.astype(np.float32)
    return np.stack(
        [
            np.sin(2.0 * np.pi * hour_f / 24.0),
            np.cos(2.0 * np.pi * hour_f / 24.0),
            np.sin(2.0 * np.pi * dow / 7.0),
            (dow >= 5).astype(np.float32),
        ],
        axis=1,
    ).astype(np.float32)


def _gather_batch_gpu(
    z_gpu: torch.Tensor,
    zh_gpu: torch.Tensor,
    tf_gpu: torch.Tensor,
    raw_gpu: torch.Tensor,
    t_batch: torch.Tensor,
    hist_offsets: torch.Tensor,
    horizon_offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    w_idx = t_batch.unsqueeze(1) + hist_offsets.unsqueeze(0)
    zs = z_gpu[w_idx]           # (B, T_h, N)
    # Historical slot prior shifted +3 steps (15-min ahead calendar context, train-only lookup)
    z_prior = zh_gpu[torch.clamp(w_idx + 3, max=zh_gpu.shape[0] - 1)]  # (B, T_h, N)
    tf = tf_gpu[w_idx]          # (B, T_h, 4)
    n_nodes = zs.shape[2]
    tf_exp = tf.permute(0, 2, 1).unsqueeze(-1).expand(-1, -1, -1, n_nodes)
    xb = torch.cat([zs.unsqueeze(1), z_prior.unsqueeze(1), tf_exp], dim=1)  # (B, 6, T_h, N)
    y_idx = t_batch.unsqueeze(1) + horizon_offsets.unsqueeze(0)
    yb = raw_gpu[y_idx]
    return xb, yb


class STGCNModel:
    """E-05: Multi-Horizon PyTorch STGCN Trainer & Predictor (GPU-resident vectorized training)."""

    def __init__(
        self,
        adj_mx: np.ndarray,
        hist_model: Any | None = None,
        horizons: Sequence[int] = (1, 3, 6),
        cfg: Dict[str, Any] | None = None,
        seed: int = 42,
        min_speed: float = 5.0,
        max_speed: float = 120.0,
    ) -> None:
        self.adj_mx = adj_mx
        self.hist_model = hist_model
        self.horizons = [int(h) for h in horizons]
        self.cfg = cfg or {}
        self.seed = int(seed)
        self.min_speed = float(min_speed)
        self.max_speed = float(max_speed)
        self.history_steps = int(self.cfg.get("history_steps", 12))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = torch.cuda.is_available()

        self.cheb_poly = compute_chebyshev_polynomials(adj_mx, K=int(self.cfg.get("cheb_k", 3)))
        self.net: STGCNNet | None = None
        self.mean_: float = 0.0
        self.std_: float = 1.0
        self.train_time_sec: float = 0.0
        self.n_params: int = 0
        self.batch_infer_cpu_ms: float = 0.0
        self.batch_infer_gpu_ms: float = 0.0
        self.best_epoch: int = 0
        self.best_val_mae_15m: float = float("inf")
        self.device_name: str = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        )

    def _set_seed(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def fit(
        self,
        speeds: np.ndarray,
        timestamps: pd.DatetimeIndex,
        train_end: int,
        val_end: int,
    ) -> "STGCNModel":
        self._set_seed()
        t0 = time.perf_counter()

        self.mean_ = float(speeds[:train_end].mean())
        self.std_ = max(float(speeds[:train_end].std()), 1e-6)
        z_speeds = ((speeds - self.mean_) / self.std_).astype(np.float32)
        if self.hist_model is not None:
            hist_full = self.hist_model.predict_for_timestamps(timestamps)
            z_hist = ((hist_full - self.mean_) / self.std_).astype(np.float32)
        else:
            z_hist = np.zeros_like(z_speeds, dtype=np.float32)
        time_feats = compute_time_features(timestamps)

        z_gpu = torch.from_numpy(z_speeds).to(self.device)
        zh_gpu = torch.from_numpy(z_hist).to(self.device)
        tf_gpu = torch.from_numpy(time_feats).to(self.device)
        raw_gpu = torch.from_numpy(speeds.astype(np.float32)).to(self.device)
        hist_offsets = torch.arange(-(self.history_steps - 1), 1, dtype=torch.long, device=self.device)
        h_offsets = torch.tensor(self.horizons, dtype=torch.long, device=self.device)

        max_h = max(self.horizons)
        stride = int(self.cfg.get("train_stride", 2))
        train_t = torch.arange(self.history_steps - 1, train_end - max_h, stride, dtype=torch.long, device=self.device)
        val_t = torch.arange(train_end + self.history_steps - 1, val_end - max_h, dtype=torch.long, device=self.device)

        num_nodes = speeds.shape[1]
        self.net = STGCNNet(
            num_nodes=num_nodes,
            cheb_poly=self.cheb_poly,
            in_channels=6,
            hidden_channels=int(self.cfg.get("hidden_channels", 64)),
            spatial_channels=int(self.cfg.get("spatial_channels", 48)),
            history_steps=self.history_steps,
            num_horizons=len(self.horizons),
            dropout=float(self.cfg.get("dropout", 0.10)),
        ).to(self.device)

        self.n_params = int(sum(p.numel() for p in self.net.parameters() if p.requires_grad))

        bs = int(self.cfg.get("batch_size", 256))
        epochs = int(self.cfg.get("epochs", 35))
        patience = int(self.cfg.get("patience", 7))
        lr = float(self.cfg.get("learning_rate", 0.0025))
        wd = float(self.cfg.get("weight_decay", 1e-4))
        huber_delta = float(self.cfg.get("huber_delta", 3.0))

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=wd)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
        criterion = nn.HuberLoss(delta=huber_delta)

        primary_idx = self.horizons.index(3) if 3 in self.horizons else 0
        best_state = None
        best_val = float("inf")
        no_improve = 0
        n_train = train_t.numel()
        n_val = val_t.numel()

        for ep in range(1, epochs + 1):
            self.net.train()
            perm = torch.randperm(n_train, device=self.device)
            for start in range(0, n_train, bs):
                t_b = train_t[perm[start : start + bs]]
                xb, yb = _gather_batch_gpu(z_gpu, zh_gpu, tf_gpu, raw_gpu, t_b, hist_offsets, h_offsets)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                    pred_z = self.net(xb)
                    pred_kmh = pred_z * self.std_ + self.mean_
                    loss = criterion(pred_kmh, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=5.0)
                optimizer.step()
            scheduler.step()

            self.net.eval()
            val_abs_sum = 0.0
            val_cnt = 0
            with torch.no_grad():
                for start in range(0, n_val, 512):
                    t_b = val_t[start : start + 512]
                    xb, yb = _gather_batch_gpu(z_gpu, zh_gpu, tf_gpu, raw_gpu, t_b, hist_offsets, h_offsets)
                    with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                        pred_kmh = torch.clamp(self.net(xb).float() * self.std_ + self.mean_, self.min_speed, self.max_speed)
                    val_abs_sum += float(torch.abs(pred_kmh[:, primary_idx] - yb[:, primary_idx]).sum().item())
                    val_cnt += int(yb[:, primary_idx].numel())
            val_mae = val_abs_sum / max(val_cnt, 1)

            if val_mae < best_val - 1e-4:
                best_val = val_mae
                self.best_epoch = ep
                self.best_val_mae_15m = best_val
                best_state = copy.deepcopy(self.net.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"    [STGCN] Early stop at ep {ep}/{epochs} | best_val_15m_mae={best_val:.3f} ({time.perf_counter()-t0:.1f}s)")
                    break
            if ep == 1 or ep % 5 == 0:
                print(f"    [STGCN] ep {ep:2d}/{epochs} | val_15m_mae={val_mae:.3f} (best={best_val:.3f}, {time.perf_counter()-t0:.1f}s)")

        if best_state is not None:
            self.net.load_state_dict(best_state)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.train_time_sec = time.perf_counter() - t0

        sample_x, _ = _gather_batch_gpu(z_gpu, zh_gpu, tf_gpu, raw_gpu, val_t[:1], hist_offsets, h_offsets)
        self.net.eval()
        if torch.cuda.is_available():
            with torch.no_grad():
                for _ in range(10):
                    _ = self.net(sample_x)
                torch.cuda.synchronize()
                t_g0 = time.perf_counter()
                for _ in range(50):
                    _ = self.net(sample_x)
                torch.cuda.synchronize()
                self.batch_infer_gpu_ms = (time.perf_counter() - t_g0) * 1000.0 / 50.0

        sample_x_cpu = sample_x.cpu()
        net_cpu = copy.deepcopy(self.net).to("cpu").eval()
        with torch.no_grad():
            for _ in range(5):
                _ = net_cpu(sample_x_cpu)
            t_c0 = time.perf_counter()
            for _ in range(30):
                _ = net_cpu(sample_x_cpu)
            self.batch_infer_cpu_ms = (time.perf_counter() - t_c0) * 1000.0 / 30.0

        del net_cpu, z_gpu, zh_gpu, tf_gpu, raw_gpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    def predict_horizons(
        self,
        speeds: np.ndarray,
        timestamps: pd.DatetimeIndex,
        query_indices: np.ndarray,
        horizons: Sequence[int] | None = None,
    ) -> Dict[int, np.ndarray]:
        assert self.net is not None
        z_speeds = ((speeds - self.mean_) / self.std_).astype(np.float32)
        if self.hist_model is not None:
            hist_full = self.hist_model.predict_for_timestamps(timestamps)
            z_hist = ((hist_full - self.mean_) / self.std_).astype(np.float32)
        else:
            z_hist = np.zeros_like(z_speeds, dtype=np.float32)
        time_feats = compute_time_features(timestamps)

        z_gpu = torch.from_numpy(z_speeds).to(self.device)
        zh_gpu = torch.from_numpy(z_hist).to(self.device)
        tf_gpu = torch.from_numpy(time_feats).to(self.device)
        raw_gpu = torch.from_numpy(speeds.astype(np.float32)).to(self.device)
        hist_offsets = torch.arange(-(self.history_steps - 1), 1, dtype=torch.long, device=self.device)
        h_offsets = torch.tensor(self.horizons, dtype=torch.long, device=self.device)
        q_t = torch.from_numpy(query_indices.astype(np.int64)).to(self.device)

        self.net.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, q_t.numel(), 512):
                t_b = q_t[start : start + 512]
                xb, _ = _gather_batch_gpu(z_gpu, zh_gpu, tf_gpu, raw_gpu, t_b, hist_offsets, h_offsets)
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                    pred_kmh = torch.clamp(self.net(xb).float() * self.std_ + self.mean_, self.min_speed, self.max_speed)
                chunks.append(pred_kmh.cpu().numpy())

        del z_gpu, zh_gpu, tf_gpu, raw_gpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        all_preds = np.concatenate(chunks, axis=0)
        out: Dict[int, np.ndarray] = {}
        wanted = [int(h) for h in (horizons or self.horizons)]
        for i, h in enumerate(self.horizons):
            if h in wanted:
                out[h] = all_preds[:, i, :].astype(np.float32)
        return out
