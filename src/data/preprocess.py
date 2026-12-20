"""PeMS-BAY data preprocessing, EDA statistics, chronological splits, and directed road graph builder."""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import yaml


@dataclass
class PreparedDataset:
    """Container for cleaned PeMS-BAY speeds, timestamps, sensor metadata, and graph arrays."""

    speeds_kmh: np.ndarray          # (T, N) float32 cleaned speeds in km/h
    timestamps: pd.DatetimeIndex    # length T
    sensor_ids: np.ndarray          # (N,) int64
    meta: pd.DataFrame              # (N, ...) indexed by sensor_id in exact order
    adj_mx: np.ndarray              # (N, N) float32 original DCRNN Gaussian adjacency
    haversine_km: np.ndarray        # (N, N) float32 geodesic distance matrix
    train_end: int
    val_end: int
    graph: nx.DiGraph               # Strongly connected directed routing graph
    eda_stats: Dict[str, Any]


def resolve_raw_data_dir(config: Dict[str, Any], repo_root: Path) -> Path:
    """Locate PeMS-BAY raw files from configured candidate paths."""
    speed_file = config["data"]["speed_file"]
    for rel in config["data"]["raw_dirs"]:
        cand = (repo_root / rel).resolve()
        if (cand / speed_file).exists():
            return cand
    raise FileNotFoundError(
        f"Could not locate {speed_file} in candidate dirs: {config['data']['raw_dirs']}. "
        "Run `python data/link_or_download.py` to fetch or link PeMS-BAY."
    )


def compute_haversine_matrix(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Vectorized pairwise geodesic Haversine distance matrix in kilometers."""
    earth_r_km = 6371.0
    lat_r = np.radians(lats.astype(np.float64))[:, None]
    lon_r = np.radians(lons.astype(np.float64))[:, None]
    dlat = lat_r - lat_r.T
    dlon = lon_r - lon_r.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_r) * np.cos(lat_r.T) * np.sin(dlon / 2.0) ** 2
    dist = 2.0 * earth_r_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    np.fill_diagonal(dist, 0.0)
    return dist.astype(np.float32)


def build_routing_graph(
    sensor_ids: np.ndarray,
    meta: pd.DataFrame,
    adj_mx: np.ndarray,
    hav_km: np.ndarray,
    gcfg: Dict[str, Any],
) -> nx.DiGraph:
    """
    Construct a strongly connected directed routing graph over the 325 PeMS-BAY loop detectors.

    Edge layers:
      1. Freeway & interchange directed links from `adj_mx_bay.pkl` (Li et al., 2018).
      2. Short-range arterial/ramp connectors linking nearby cross-freeway / opposite-direction
         detectors within `arterial_radius_km` plus minimal bridge links if needed for strong
         connectivity.
    Every edge length strictly satisfies `length_km >= haversine_km(u, v)` to guarantee
    mathematical admissibility and consistency of the geodesic Haversine heuristic.
    """
    n = len(sensor_ids)
    lats = meta["Latitude"].values.astype(np.float64)
    lons = meta["Longitude"].values.astype(np.float64)
    fwys = meta["Fwy"].values.astype(int)
    dirs = meta["Dir"].astype(str).values
    names = meta["Name"].astype(str).values if "Name" in meta.columns else [str(s) for s in sensor_ids]
    lanes = meta["Lanes"].fillna(3).values.astype(int) if "Lanes" in meta.columns else np.full(n, 3)

    fwy_factor = float(gcfg["freeway_tortuosity"])
    ic_factor = float(gcfg["interchange_tortuosity"])
    art_factor = float(gcfg["arterial_tortuosity"])
    art_radius = float(gcfg["arterial_radius_km"])
    art_max_nbrs = int(gcfg["arterial_max_neighbors"])

    G = nx.DiGraph()
    for i in range(n):
        G.add_node(
            i,
            sensor_id=int(sensor_ids[i]),
            lat=float(lats[i]),
            lon=float(lons[i]),
            fwy=int(fwys[i]),
            direction=str(dirs[i]),
            name=str(names[i]),
            lanes=int(lanes[i]),
        )

    # Layer 1: Original directed freeway & interchange edges from adj_mx_bay.pkl
    for i in range(n):
        for j in range(n):
            if i != j and adj_mx[i, j] > 0.0:
                same_corridor = (fwys[i] == fwys[j]) and (dirs[i] == dirs[j])
                factor = fwy_factor if same_corridor else ic_factor
                etype = "freeway" if same_corridor else "interchange"
                length_km = max(float(hav_km[i, j]) * factor, float(hav_km[i, j]) + 0.05)
                G.add_edge(
                    i,
                    j,
                    length_km=length_km,
                    etype=etype,
                    etype_id=0 if etype == "freeway" else 1,
                    adj_w=float(adj_mx[i, j]),
                )

    # Layer 2: Short-range arterial/interchange ramp connectors
    for i in range(n):
        dists = hav_km[i].copy()
        dists[i] = np.inf
        nbrs = np.argsort(dists)
        added = 0
        for j in nbrs:
            j = int(j)
            if dists[j] > art_radius or added >= art_max_nbrs:
                break
            if not G.has_edge(i, j):
                length_km = max(float(hav_km[i, j]) * art_factor, float(hav_km[i, j]) + 0.15)
                G.add_edge(
                    i,
                    j,
                    length_km=length_km,
                    etype="arterial",
                    etype_id=2,
                    adj_w=0.0,
                )
                added += 1

    # Layer 3: Ensure 100% strong connectivity via minimal nearest-bridge connectors
    while not nx.is_strongly_connected(G):
        sccs = sorted(nx.strongly_connected_components(G), key=len, reverse=True)
        main_scc = sorted(sccs[0])
        other = sorted(sccs[1])
        sub_d = hav_km[np.ix_(main_scc, other)]
        idx_min = np.unravel_index(int(np.argmin(sub_d)), sub_d.shape)
        u, v = main_scc[idx_min[0]], other[idx_min[1]]
        length_km = max(float(hav_km[u, v]) * art_factor, float(hav_km[u, v]) + 0.15)
        for a, b in ((u, v), (v, u)):
            if not G.has_edge(a, b):
                G.add_edge(a, b, length_km=length_km, etype="arterial", etype_id=2, adj_w=0.0)

    return G


def compute_eda_stats(
    speeds_kmh: np.ndarray,
    timestamps: pd.DatetimeIndex,
    raw_zero_count: int,
    G: nx.DiGraph,
    hav_km: np.ndarray,
    train_end: int,
    val_end: int,
) -> Dict[str, Any]:
    """Compute exact descriptive statistics, diurnal speed profiles, and autocorrelations."""
    is_wknd = timestamps.dayofweek >= 5
    hours = timestamps.hour + timestamps.minute / 60.0
    am_peak = (~is_wknd) & (hours >= 7.5) & (hours <= 9.5)
    pm_peak = (~is_wknd) & (hours >= 16.5) & (hours <= 19.0)
    off_peak = is_wknd | ((~am_peak) & (~pm_peak))

    def summarize(arr: np.ndarray) -> Dict[str, float]:
        return {
            "mean": round(float(arr.mean()), 2),
            "std": round(float(arr.std()), 2),
            "median": round(float(np.median(arr)), 2),
            "p5": round(float(np.percentile(arr, 5)), 2),
            "congested_lt55_pct": round(float((arr < 55.0).mean() * 100.0), 2),
        }

    # Diurnal profiles on Train + Val (matching leakage-free EDA protocol)
    tv_speeds = speeds_kmh[:val_end]
    tv_ts = timestamps[:val_end]
    tv_wknd = tv_ts.dayofweek >= 5
    tv_hour = tv_ts.hour
    weekday_hourly = [
        round(float(tv_speeds[(~tv_wknd) & (tv_hour == h)].mean()), 2) for h in range(24)
    ]
    weekend_hourly = [
        round(float(tv_speeds[tv_wknd & (tv_hour == h)].mean()), 2) for h in range(24)
    ]

    # Temporal autocorrelations across the full sensor matrix
    autocorr = {}
    for lag, label in [(1, "5min"), (3, "15min"), (6, "30min"), (12, "60min")]:
        r = float(np.corrcoef(speeds_kmh[:-lag].ravel(), speeds_kmh[lag:].ravel())[0, 1])
        autocorr[label] = round(r, 4)

    edge_counts = pd.Series([d["etype"] for _, _, d in G.edges(data=True)]).value_counts().to_dict()

    # Sensor spatial density (number of other sensors within 2 km)
    density_2km = ((hav_km > 0) & (hav_km <= 2.0)).sum(axis=1)

    return {
        "n_timesteps": int(speeds_kmh.shape[0]),
        "n_sensors": int(speeds_kmh.shape[1]),
        "total_observations": int(speeds_kmh.size),
        "date_start": str(timestamps[0]),
        "date_end": str(timestamps[-1]),
        "raw_zero_dropouts": int(raw_zero_count),
        "raw_zero_pct": round(float(raw_zero_count / speeds_kmh.size * 100.0), 4),
        "splits": {
            "train_steps": int(train_end),
            "val_steps": int(val_end - train_end),
            "test_steps": int(speeds_kmh.shape[0] - val_end),
            "train_range": [str(timestamps[0]), str(timestamps[train_end - 1])],
            "val_range": [str(timestamps[train_end]), str(timestamps[val_end - 1])],
            "test_range": [str(timestamps[val_end]), str(timestamps[-1])],
        },
        "regimes_kmh": {
            "overall": summarize(speeds_kmh),
            "weekday_am_peak": summarize(speeds_kmh[am_peak]),
            "weekday_pm_peak": summarize(speeds_kmh[pm_peak]),
            "off_peak_weekend": summarize(speeds_kmh[off_peak]),
        },
        "diurnal_hourly_kmh": {
            "hours": list(range(24)),
            "weekday_mean": weekday_hourly,
            "weekend_mean": weekend_hourly,
        },
        "autocorrelations": autocorr,
        "graph": {
            "num_nodes": int(G.number_of_nodes()),
            "num_edges": int(G.number_of_edges()),
            "strongly_connected": bool(nx.is_strongly_connected(G)),
            "edge_types": {str(k): int(v) for k, v in edge_counts.items()},
            "sensor_density_2km_q25": float(np.percentile(density_2km, 25)),
            "sensor_density_2km_q75": float(np.percentile(density_2km, 75)),
        },
    }


def load_and_prepare_dataset(config: Dict[str, Any], repo_root: Path, save_cache: bool = True) -> PreparedDataset:
    """End-to-end deterministic ingestion, cleaning, chronological splitting, and graph creation."""
    raw_dir = resolve_raw_data_dir(config, repo_root)
    dcfg = config["data"]

    with open(raw_dir / dcfg["adj_file"], "rb") as fp:
        sensor_ids_raw, _, adj_mx = pickle.load(fp, encoding="latin1")
    sensor_ids = np.array([int(s) for s in sensor_ids_raw], dtype=np.int64)
    adj_mx = adj_mx.astype(np.float32)

    df_speed = pd.read_hdf(raw_dir / dcfg["speed_file"])
    # Ensure columns align strictly to sensor_ids order
    df_speed = df_speed[sensor_ids]
    timestamps = pd.DatetimeIndex(df_speed.index)

    meta_full = pd.read_hdf(raw_dir / dcfg["meta_file"])
    meta = meta_full.loc[sensor_ids].copy()

    # Convert mph -> km/h, mask exact zeros, linear temporal interpolation + physical clamp
    raw_kmh = df_speed.values.astype(np.float32) * float(dcfg["mph_to_kmh"])
    raw_zero_count = int((raw_kmh <= 0.0).sum())

    kmh_df = pd.DataFrame(raw_kmh, index=timestamps, columns=sensor_ids)
    kmh_df = (
        kmh_df.mask(kmh_df <= 0.0)
        .interpolate(method="linear", limit=3, limit_direction="both")
    )
    # Fallback for any residual gaps > 15 min: fill with training-split sensor historical slot mean
    n_total = len(timestamps)
    train_end = int(n_total * float(dcfg["train_ratio"]))
    val_end = int(n_total * (float(dcfg["train_ratio"]) + float(dcfg["val_ratio"])))

    if kmh_df.isna().any().any():
        slot_key = timestamps[:train_end].hour * 12 + timestamps[:train_end].minute // 5
        train_slot_means = kmh_df.iloc[:train_end].groupby(slot_key).transform("mean")
        sensor_means = kmh_df.iloc[:train_end].mean()
        full_slots = timestamps.hour * 12 + timestamps.minute // 5
        slot_lookup = kmh_df.iloc[:train_end].groupby(slot_key).mean()
        fallback = slot_lookup.reindex(full_slots).set_index(timestamps).fillna(sensor_means)
        kmh_df = kmh_df.fillna(fallback)

    speeds_kmh = kmh_df.clip(float(dcfg["min_speed_kmh"]), float(dcfg["max_speed_kmh"])).values.astype(np.float32)

    hav_km = compute_haversine_matrix(meta["Latitude"].values, meta["Longitude"].values)
    G = build_routing_graph(sensor_ids, meta, adj_mx, hav_km, config["graph"])
    eda_stats = compute_eda_stats(speeds_kmh, timestamps, raw_zero_count, G, hav_km, train_end, val_end)

    if save_cache:
        out_dir = (repo_root / dcfg["processed_dir"]).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "eda_summary.json", "w", encoding="utf-8") as fp:
            json.dump(eda_stats, fp, indent=2)

    return PreparedDataset(
        speeds_kmh=speeds_kmh,
        timestamps=timestamps,
        sensor_ids=sensor_ids,
        meta=meta,
        adj_mx=adj_mx,
        haversine_km=hav_km,
        train_end=train_end,
        val_end=val_end,
        graph=G,
        eda_stats=eda_stats,
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    with open(root / "configs" / "experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ds = load_and_prepare_dataset(cfg, root, save_cache=True)
    print(json.dumps(ds.eda_stats, indent=2))
