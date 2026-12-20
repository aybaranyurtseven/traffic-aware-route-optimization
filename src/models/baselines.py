"""Baseline traffic speed predictors: E-01 (Free-Flow) and E-02 (Historical Slot-Mean Lookup)."""

from __future__ import annotations

import time
from typing import Dict, Sequence

import numpy as np
import pandas as pd


class FreeFlowBaseline:
    """E-01 Naive baseline: assumes constant free-flow speed (105 km/h) across all freeway sensors."""

    def __init__(self, free_flow_kmh: float = 105.0) -> None:
        self.free_flow_kmh = float(free_flow_kmh)
        self.train_time_sec: float = 0.0
        self.n_params: int = 1

    def fit(self, speeds_train: np.ndarray, ts_train: pd.DatetimeIndex) -> "FreeFlowBaseline":
        t0 = time.perf_counter()
        self.n_sensors = speeds_train.shape[1]
        self.train_time_sec = time.perf_counter() - t0
        return self

    def predict_horizons(
        self,
        speeds_full: np.ndarray,
        timestamps: pd.DatetimeIndex,
        query_indices: np.ndarray,
        horizons: Sequence[int],
    ) -> Dict[int, np.ndarray]:
        n_q = len(query_indices)
        return {
            h: np.full((n_q, self.n_sensors), self.free_flow_kmh, dtype=np.float32)
            for h in horizons
        }


class HistoricalSlotMeanModel:
    """
    E-02 Classical baseline: empirical lookup table indexed by (is_weekend, 5-min slot, sensor_id).
    Fitted strictly on the training split to prevent temporal leakage.
    """

    def __init__(self, min_speed: float = 5.0, max_speed: float = 120.0) -> None:
        self.min_speed = float(min_speed)
        self.max_speed = float(max_speed)
        self.lookup_: np.ndarray | None = None  # (2, 288, N)
        self.sensor_mean_: np.ndarray | None = None
        self.train_time_sec: float = 0.0
        self.n_params: int = 0

    def fit(self, speeds_train: np.ndarray, ts_train: pd.DatetimeIndex) -> "HistoricalSlotMeanModel":
        t0 = time.perf_counter()
        n_sensors = speeds_train.shape[1]
        self.sensor_mean_ = speeds_train.mean(axis=0).astype(np.float32)
        lookup = np.zeros((2, 288, n_sensors), dtype=np.float32)

        is_wknd = (ts_train.dayofweek >= 5).astype(np.int32)
        slots = (ts_train.hour * 12 + ts_train.minute // 5).astype(np.int32)

        for wk in (0, 1):
            wk_mask = is_wknd == wk
            for s in range(288):
                mask = wk_mask & (slots == s)
                if np.any(mask):
                    lookup[wk, s] = speeds_train[mask].mean(axis=0)
                else:
                    lookup[wk, s] = self.sensor_mean_

        self.lookup_ = np.clip(lookup, self.min_speed, self.max_speed)
        self.n_params = int(self.lookup_.size)
        self.train_time_sec = time.perf_counter() - t0
        return self

    def predict_for_timestamps(self, target_ts: pd.DatetimeIndex) -> np.ndarray:
        assert self.lookup_ is not None
        is_wknd = (target_ts.dayofweek >= 5).astype(np.int32)
        slots = (target_ts.hour * 12 + target_ts.minute // 5).astype(np.int32)
        return self.lookup_[is_wknd, slots].astype(np.float32)

    def predict_horizons(
        self,
        speeds_full: np.ndarray,
        timestamps: pd.DatetimeIndex,
        query_indices: np.ndarray,
        horizons: Sequence[int],
    ) -> Dict[int, np.ndarray]:
        preds: Dict[int, np.ndarray] = {}
        for h in horizons:
            target_idx = query_indices + int(h)
            preds[int(h)] = self.predict_for_timestamps(timestamps[target_idx])
        return preds
