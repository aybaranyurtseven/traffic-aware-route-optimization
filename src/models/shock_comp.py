"""
Online Exponentially Weighted Residual Shock Compensator.

Maintains a strictly causal per-sensor exponentially weighted moving average (EWMA)
of recent 5-minute prediction residuals:
    e_i(t) = v_hat^{(5m)}_i(t | t-1) - v_obs_i(t)
    e_bar_i(t) = beta * e_i(t) + (1 - beta) * e_bar_i(t - 1)

During persistent non-recurrent congestion shocks (sudden incidents/bottlenecks),
models exhibit smoothing lag (e_bar_i > 0). Adjusting forecasted speeds via:
    v_tilde_i(t + h) = clip(v_hat^{(h)}_i(t + h | t) - alpha * g(e_bar_i(t)), 5, 120)
where g(e) applies a deadzone threshold tau so calm free-flow noise is untouched while
sudden shock onset is rapidly dampened. All parameters (beta, alpha, tau) are tuned
strictly on the validation split.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np


def _compute_ewma_residuals(
    pred_5m: np.ndarray,
    obs_seq: np.ndarray,
    beta: float,
) -> np.ndarray:
    """
    Compute strictly causal EWMA residual sequence e_bar[k] available at step k.
    `pred_5m[k]` is prediction made at step k for step k+1; therefore at step k,
    the latest realized 5-min error is `pred_5m[k - 1] - obs_seq[k]`.
    """
    n_t, n_s = pred_5m.shape
    e_bar = np.zeros((n_t, n_s), dtype=np.float32)
    prev = np.zeros(n_s, dtype=np.float32)
    b = float(beta)
    one_m_b = 1.0 - b
    for k in range(1, n_t):
        err = pred_5m[k - 1] - obs_seq[k]
        prev = b * err + one_m_b * prev
        e_bar[k] = prev
    return e_bar


def _soft_deadzone(e_bar: np.ndarray, tau: float) -> np.ndarray:
    """Deadzone shrinkage: zero inside [-tau, +tau], linear excess outside."""
    if tau <= 0.0:
        return e_bar
    return np.sign(e_bar) * np.maximum(np.abs(e_bar) - tau, 0.0)


class OnlineShockCompensator:
    """Causal online EWMA residual shock compensator tuned strictly on validation."""

    def __init__(
        self,
        min_speed: float = 5.0,
        max_speed: float = 120.0,
        shock_drop_kmh: float = 15.0,
    ) -> None:
        self.min_speed = float(min_speed)
        self.max_speed = float(max_speed)
        self.shock_drop_kmh = float(shock_drop_kmh)
        self.params_: Dict[int, Dict[str, float]] = {}

    def fit(
        self,
        val_preds: Dict[int, np.ndarray],
        speeds_full: np.ndarray,
        val_indices: np.ndarray,
        cfg: Dict[str, Any] | None = None,
    ) -> "OnlineShockCompensator":
        """Tune (beta, alpha, tau) per horizon strictly on the validation sequence."""
        cfg = cfg or {}
        betas = cfg.get("beta_grid", [0.40, 0.55, 0.65, 0.75])
        alphas = cfg.get("alpha_grid", [0.0, 0.15, 0.25, 0.35, 0.45, 0.55])
        taus = cfg.get("shock_only_threshold_kmh", [0.0, 3.0, 5.0])

        obs_seq = speeds_full[val_indices]
        pred_5m = val_preds[1]
        # Identify shock sensor-steps on val: speed dropped > shock_drop_kmh in last 10 min
        drop_10m = speeds_full[val_indices - 2] - speeds_full[val_indices]
        shock_mask = drop_10m >= self.shock_drop_kmh

        ewma_cache = {float(b): _compute_ewma_residuals(pred_5m, obs_seq, float(b)) for b in betas}

        for h, pred_h in val_preds.items():
            y_true = speeds_full[val_indices + int(h)]
            base_mae = float(np.abs(pred_h - y_true).mean())
            base_shock_mae = (
                float(np.abs(pred_h[shock_mask] - y_true[shock_mask]).mean())
                if shock_mask.any()
                else base_mae
            )
            best_score = base_mae + 0.35 * base_shock_mae
            best_cfg = {"beta": 0.65, "alpha": 0.0, "tau": 3.0, "val_mae": base_mae, "val_shock_mae": base_shock_mae}

            for b in betas:
                e_bar = ewma_cache[float(b)]
                for tau in taus:
                    g_e = _soft_deadzone(e_bar, float(tau))
                    for a in alphas:
                        if a == 0.0:
                            continue
                        adj = np.clip(pred_h - float(a) * g_e, self.min_speed, self.max_speed)
                        mae = float(np.abs(adj - y_true).mean())
                        s_mae = (
                            float(np.abs(adj[shock_mask] - y_true[shock_mask]).mean())
                            if shock_mask.any()
                            else mae
                        )
                        # Require non-degradation on overall MAE (within +0.005 km/h) while prioritizing shock accuracy
                        score = mae + 0.35 * s_mae
                        if mae <= base_mae + 0.005 and score < best_score - 1e-5:
                            best_score = score
                            best_cfg = {
                                "beta": float(b),
                                "alpha": float(a),
                                "tau": float(tau),
                                "val_mae": mae,
                                "val_shock_mae": s_mae,
                            }
            self.params_[int(h)] = best_cfg
        return self

    def transform(
        self,
        preds: Dict[int, np.ndarray],
        speeds_full: np.ndarray,
        indices: np.ndarray,
    ) -> Dict[int, np.ndarray]:
        """Apply locked validation-tuned online residual compensation strictly causally."""
        obs_seq = speeds_full[indices]
        pred_5m = preds[1]
        out: Dict[int, np.ndarray] = {}
        ewma_cache: Dict[float, np.ndarray] = {}
        for h, pred_h in preds.items():
            p = self.params_.get(int(h), {"beta": 0.65, "alpha": 0.0, "tau": 3.0})
            if p["alpha"] <= 0.0:
                out[int(h)] = pred_h.copy()
                continue
            b = p["beta"]
            if b not in ewma_cache:
                ewma_cache[b] = _compute_ewma_residuals(pred_5m, obs_seq, b)
            g_e = _soft_deadzone(ewma_cache[b], p["tau"])
            out[int(h)] = np.clip(pred_h - p["alpha"] * g_e, self.min_speed, self.max_speed).astype(np.float32)
        return out
