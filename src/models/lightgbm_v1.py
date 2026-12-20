"""E-03: Lag-Only LightGBM traffic speed predictor (10 temporal + lag features per sensor)."""

from __future__ import annotations

import time
from typing import Any, Dict, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd


def build_lag_features(
    speeds: np.ndarray,
    timestamps: pd.DatetimeIndex,
    t_indices: np.ndarray,
) -> np.ndarray:
    """
    Construct the 10-dimensional M2 lag-only feature matrix for timestamps `t_indices` across all N sensors.
    All features are strictly causal (using observations <= t).

    Features (10):
      0: sin(2*pi * hour_float / 24)
      1: cos(2*pi * hour_float / 24)
      2: sin(2*pi * dayofweek / 7)
      3: is_weekend
      4: v(t)         (latest 5-min reading)
      5: v(t - 2)     (10 min prior)
      6: v(t - 5)     (25 min prior)
      7: v(t - 11)    (55 min prior)
      8: roll30_mean  (mean over [t-5..t])
      9: roll30_std   (std over [t-5..t])

    Returns shape: (len(t_indices) * N, 10) float32.
    """
    n_t = len(t_indices)
    n_s = speeds.shape[1]

    ts = timestamps[t_indices]
    hour_f = (ts.hour + ts.minute / 60.0).values.astype(np.float32)
    dow = ts.dayofweek.values.astype(np.float32)
    sin_tod = np.sin(2.0 * np.pi * hour_f / 24.0)
    cos_tod = np.cos(2.0 * np.pi * hour_f / 24.0)
    sin_dow = np.sin(2.0 * np.pi * dow / 7.0)
    is_wknd = (dow >= 5).astype(np.float32)

    v0 = speeds[t_indices]
    v2 = speeds[t_indices - 2]
    v5 = speeds[t_indices - 5]
    v11 = speeds[t_indices - 11]

    # Rolling 30-min window [t-5 .. t] (6 steps)
    win = np.stack([speeds[t_indices - k] for k in range(6)], axis=0)  # (6, n_t, n_s)
    r_mean = win.mean(axis=0).astype(np.float32)
    r_std = win.std(axis=0).astype(np.float32)

    X = np.empty((n_t, n_s, 10), dtype=np.float32)
    X[:, :, 0] = sin_tod[:, None]
    X[:, :, 1] = cos_tod[:, None]
    X[:, :, 2] = sin_dow[:, None]
    X[:, :, 3] = is_wknd[:, None]
    X[:, :, 4] = v0
    X[:, :, 5] = v2
    X[:, :, 6] = v5
    X[:, :, 7] = v11
    X[:, :, 8] = r_mean
    X[:, :, 9] = r_std
    return X.reshape(-1, 10)


class LagLightGBMModel:
    """E-03 Basic Main Approach v1: Lag-only LightGBM speed predictor for multiple horizons."""

    def __init__(
        self,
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
    ) -> "LagLightGBMModel":
        t0 = time.perf_counter()
        stride = int(self.cfg.get("train_stride", 4))
        max_h = max(self.horizons)
        # Strictly inside training split: inputs start at 11, targets end at train_end - 1
        train_t = np.arange(11, train_end - max_h, stride, dtype=np.int64)
        val_t = np.arange(train_end + 11, val_end - max_h, max(1, stride), dtype=np.int64)

        X_train = build_lag_features(speeds, timestamps, train_t)
        X_val = build_lag_features(speeds, timestamps, val_t)

        total_trees = 0
        for h in self.horizons:
            y_train = speeds[train_t + h].reshape(-1)
            y_val = speeds[val_t + h].reshape(-1)

            model = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=int(self.cfg.get("n_estimators", 200)),
                learning_rate=float(self.cfg.get("learning_rate", 0.10)),
                max_depth=int(self.cfg.get("max_depth", 6)),
                num_leaves=int(self.cfg.get("num_leaves", 31)),
                subsample=float(self.cfg.get("subsample", 0.80)),
                subsample_freq=1,
                colsample_bytree=float(self.cfg.get("colsample_bytree", 0.80)),
                random_state=self.seed + h,
                n_jobs=-1,
                force_col_wise=True,
                verbose=-1,
            )
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
            )
            self.models[h] = model
            total_trees += int(model.best_iteration_ or model.n_estimators)

        self.total_trees = total_trees
        self.train_time_sec = time.perf_counter() - t0

        # Measure single-cycle (325 sensors) batch inference latency on CPU
        single_X = build_lag_features(speeds, timestamps, np.array([val_end - max_h - 1]))
        primary_h = 3 if 3 in self.models else self.horizons[0]
        # Warmup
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
        hs = [int(h) for h in (horizons or self.horizons)]
        n_q = len(query_indices)
        n_s = speeds.shape[1]
        X = build_lag_features(speeds, timestamps, query_indices)
        out: Dict[int, np.ndarray] = {}
        for h in hs:
            pred = self.models[h].predict(X).reshape(n_q, n_s).astype(np.float32)
            out[h] = np.clip(pred, self.min_speed, self.max_speed)
        return out
