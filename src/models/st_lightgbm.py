"""E-04: Spatially-Enriched Tuned LightGBM (ST-LightGBM, 26 spatial + temporal + momentum features)."""

from __future__ import annotations

import time
from typing import Any, Dict, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from .baselines import HistoricalSlotMeanModel


def precompute_spatial_operators(adj_mx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build normalized directed 1-hop upstream, 1-hop downstream, 2-hop corridor diffusion matrices,
    and binary 1-hop adjacency mask (excluding self-loops) from `adj_mx_bay.pkl`.
    """
    n = adj_mx.shape[0]
    A = adj_mx.astype(np.float32).copy()
    np.fill_diagonal(A, 0.0)

    # Downstream outgoing neighbors (row-normalized A)
    row_sum = A.sum(axis=1, keepdims=True)
    A_down = np.divide(A, np.maximum(row_sum, 1e-6))
    no_down = (row_sum.squeeze() < 1e-6)
    A_down[no_down, no_down] = 1.0  # self fallback if isolated

    # Upstream incoming neighbors (row-normalized A^T)
    AT = A.T
    up_sum = AT.sum(axis=1, keepdims=True)
    A_up = np.divide(AT, np.maximum(up_sum, 1e-6))
    no_up = (up_sum.squeeze() < 1e-6)
    A_up[no_up, no_up] = 1.0

    # Symmetric 2-hop corridor diffusion operator
    A_sym = np.maximum(A, AT)
    A2 = A_sym @ A_sym
    np.fill_diagonal(A2, 0.0)
    r2_sum = A2.sum(axis=1, keepdims=True)
    A_2hop = np.divide(A2, np.maximum(r2_sum, 1e-6))
    no_2 = (r2_sum.squeeze() < 1e-6)
    A_2hop[no_2, no_2] = 1.0

    # 1-hop undirected neighbor mask (including self for safe min reduction)
    nbr_mask = (A_sym > 0.0) | np.eye(n, dtype=bool)
    return A_up.astype(np.float32), A_down.astype(np.float32), A_2hop.astype(np.float32), nbr_mask


def build_st_features(
    speeds: np.ndarray,
    timestamps: pd.DatetimeIndex,
    t_indices: np.ndarray,
    A_up: np.ndarray,
    A_down: np.ndarray,
    A_2hop: np.ndarray,
    nbr_lists: Sequence[np.ndarray],
    hist_model: HistoricalSlotMeanModel,
    sensor_train_mean: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """
    Construct the 26-dimensional spatially-enriched feature tensor for timestamps `t_indices`.
    Strictly causal at time `t` (plus training-split historical slot mean for target timestamp `t+h`).

    Features (26):
      Calendar (6):   sin_tod, cos_tod, sin_dow, cos_dow, is_weekend, is_peak_transition
      Own lags (9):   v(t), v(t-1), v(t-2), v(t-3), v(t-5), v(t-11), roll30_mean, roll30_std, roll60_mean
      Momentum (3):   dv_5m, dv_15m, accel_5m
      Prior (1):      hist_slot_mean(t + h)
      Spatial (7):    up_1hop_wmean(t), down_1hop_wmean(t), nbr_1hop_min(t),
                      up_1hop_delta_15m, corridor_2hop_mean(t), spatial_grad(v - up), sensor_base_mean
    """
    n_t = len(t_indices)
    n_s = speeds.shape[1]

    ts = timestamps[t_indices]
    hour_f = (ts.hour + ts.minute / 60.0).values.astype(np.float32)
    dow = ts.dayofweek.values.astype(np.float32)
    sin_tod = np.sin(2.0 * np.pi * hour_f / 24.0)
    cos_tod = np.cos(2.0 * np.pi * hour_f / 24.0)
    sin_dow = np.sin(2.0 * np.pi * dow / 7.0)
    cos_dow = np.cos(2.0 * np.pi * dow / 7.0)
    is_wknd = (dow >= 5).astype(np.float32)
    is_peak = (
        (dow < 5)
        & (((hour_f >= 6.5) & (hour_f <= 10.0)) | ((hour_f >= 15.5) & (hour_f <= 19.5)))
    ).astype(np.float32)

    v0 = speeds[t_indices]
    v1 = speeds[t_indices - 1]
    v2 = speeds[t_indices - 2]
    v3 = speeds[t_indices - 3]
    v5 = speeds[t_indices - 5]
    v11 = speeds[t_indices - 11]

    win6 = np.stack([speeds[t_indices - k] for k in range(6)], axis=0)
    r30_mean = win6.mean(axis=0).astype(np.float32)
    r30_std = win6.std(axis=0).astype(np.float32)

    win12 = np.stack([speeds[t_indices - k] for k in range(12)], axis=0)
    r60_mean = win12.mean(axis=0).astype(np.float32)

    dv_5m = v0 - v1
    dv_15m = v0 - v3
    accel = (v0 - v1) - (v1 - v2)

    # Target-slot historical mean from training split only
    hist_target = hist_model.predict_for_timestamps(timestamps[t_indices + int(horizon)])

    # Spatial graph propagations via BLAS matrix multiplication
    up_mean = v0 @ A_up.T
    down_mean = v0 @ A_down.T
    up_mean_prev = v3 @ A_up.T
    up_delta_15m = up_mean - up_mean_prev
    corridor_2hop = v0 @ A_2hop.T
    spatial_grad = v0 - up_mean

    # 1-hop neighborhood minimum speed (bottleneck detector)
    nbr_min = np.empty((n_t, n_s), dtype=np.float32)
    for j, n_idx in enumerate(nbr_lists):
        nbr_min[:, j] = v0[:, n_idx].min(axis=1)

    X = np.empty((n_t, n_s, 26), dtype=np.float32)
    X[:, :, 0] = sin_tod[:, None]
    X[:, :, 1] = cos_tod[:, None]
    X[:, :, 2] = sin_dow[:, None]
    X[:, :, 3] = cos_dow[:, None]
    X[:, :, 4] = is_wknd[:, None]
    X[:, :, 5] = is_peak[:, None]
    X[:, :, 6] = v0
    X[:, :, 7] = v1
    X[:, :, 8] = v2
    X[:, :, 9] = v3
    X[:, :, 10] = v5
    X[:, :, 11] = v11
    X[:, :, 12] = r30_mean
    X[:, :, 13] = r30_std
    X[:, :, 14] = r60_mean
    X[:, :, 15] = dv_5m
    X[:, :, 16] = dv_15m
    X[:, :, 17] = accel
    X[:, :, 18] = hist_target
    X[:, :, 19] = up_mean
    X[:, :, 20] = down_mean
    X[:, :, 21] = nbr_min
    X[:, :, 22] = up_delta_15m
    X[:, :, 23] = corridor_2hop
    X[:, :, 24] = spatial_grad
    X[:, :, 25] = sensor_train_mean[None, :]
    return X.reshape(-1, 26)


class STLightGBMModel:
    """E-04: Spatially-Enriched Tuned ST-LightGBM (26 spatial + temporal + momentum features)."""

    def __init__(
        self,
        adj_mx: np.ndarray,
        hist_model: HistoricalSlotMeanModel,
        horizons: Sequence[int] = (1, 3, 6),
        cfg: Dict[str, Any] | None = None,
        seed: int = 42,
        min_speed: float = 5.0,
        max_speed: float = 120.0,
    ) -> None:
        self.horizons = [int(h) for h in horizons]
        self.cfg = cfg or {}
        self.seed = int(seed)
        self.min_speed = float(min_speed)
        self.max_speed = float(max_speed)
        self.hist_model = hist_model
        self.A_up, self.A_down, self.A_2hop, nbr_mask = precompute_spatial_operators(adj_mx)
        self.nbr_lists = [np.where(nbr_mask[j])[0] for j in range(adj_mx.shape[0])]
        self.sensor_train_mean_: np.ndarray | None = None
        self.models: Dict[int, lgb.LGBMRegressor] = {}
        self.train_time_sec: float = 0.0
        self.batch_infer_ms: float = 0.0
        self.total_trees: int = 0

    def fit(
        self,
        speeds: np.ndarray,
        timestamps: pd.DatetimeIndex,
        train_end: int,
        val_end: int,
    ) -> "STLightGBMModel":
        t0 = time.perf_counter()
        self.sensor_train_mean_ = speeds[:train_end].mean(axis=0).astype(np.float32)

        stride = int(self.cfg.get("train_stride", 4))
        max_h = max(self.horizons)
        train_t = np.arange(11, train_end - max_h, stride, dtype=np.int64)
        val_t = np.arange(train_end + 11, val_end - max_h, max(1, stride), dtype=np.int64)

        total_trees = 0
        for h in self.horizons:
            X_train = build_st_features(
                speeds, timestamps, train_t,
                self.A_up, self.A_down, self.A_2hop, self.nbr_lists,
                self.hist_model, self.sensor_train_mean_, horizon=h,
            )
            y_train = speeds[train_t + h].reshape(-1)

            X_val = build_st_features(
                speeds, timestamps, val_t,
                self.A_up, self.A_down, self.A_2hop, self.nbr_lists,
                self.hist_model, self.sensor_train_mean_, horizon=h,
            )
            y_val = speeds[val_t + h].reshape(-1)

            model = lgb.LGBMRegressor(
                objective="huber",
                alpha=3.0,
                n_estimators=int(self.cfg.get("n_estimators", 500)),
                learning_rate=float(self.cfg.get("learning_rate", 0.05)),
                max_depth=int(self.cfg.get("max_depth", 8)),
                num_leaves=int(self.cfg.get("num_leaves", 63)),
                subsample=float(self.cfg.get("subsample", 0.85)),
                subsample_freq=1,
                colsample_bytree=float(self.cfg.get("colsample_bytree", 0.80)),
                reg_alpha=float(self.cfg.get("reg_alpha", 0.1)),
                reg_lambda=float(self.cfg.get("reg_lambda", 1.0)),
                random_state=self.seed + 100 + h,
                n_jobs=-1,
                force_col_wise=True,
                verbose=-1,
            )
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=35, verbose=False)],
            )
            self.models[h] = model
            total_trees += int(model.best_iteration_ or model.n_estimators)

        self.total_trees = total_trees
        self.train_time_sec = time.perf_counter() - t0

        # Measure single-cycle (325 sensors) CPU batch inference latency
        primary_h = 3 if 3 in self.models else self.horizons[0]
        single_X = build_st_features(
            speeds, timestamps, np.array([val_end - max_h - 1]),
            self.A_up, self.A_down, self.A_2hop, self.nbr_lists,
            self.hist_model, self.sensor_train_mean_, horizon=primary_h,
        )
        _ = self.models[primary_h].predict(single_X)
        reps = 30
        ti0 = time.perf_counter()
        for _ in range(reps):
            _ = self.models[primary_h].predict(single_X)
        self.batch_infer_ms = (time.perf_counter() - ti0) * 1000.0 / reps
        return self

    def predict_horizons(
        self,
        speeds: np.ndarray,
        timestamps: pd.DatetimeIndex,
        query_indices: np.ndarray,
        horizons: Sequence[int] | None = None,
    ) -> Dict[int, np.ndarray]:
        assert self.sensor_train_mean_ is not None
        hs = [int(h) for h in (horizons or self.horizons)]
        n_q = len(query_indices)
        n_s = speeds.shape[1]
        out: Dict[int, np.ndarray] = {}
        for h in hs:
            X = build_st_features(
                speeds, timestamps, query_indices,
                self.A_up, self.A_down, self.A_2hop, self.nbr_lists,
                self.hist_model, self.sensor_train_mean_, horizon=h,
            )
            pred = self.models[h].predict(X).reshape(n_q, n_s).astype(np.float32)
            out[h] = np.clip(pred, self.min_speed, self.max_speed)
        return out
