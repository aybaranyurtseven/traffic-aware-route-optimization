"""Automated verification of graph admissibility, A* exactness, and Bi-A* optimality."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.preprocess import load_and_prepare_dataset
from src.routing.astar import astar_search
from src.routing.bi_astar import bi_astar_search
from src.routing.dijkstra import dijkstra_search
from src.routing.graph_csr import CSRRoadGraph


def run_tests() -> None:
    with open(REPO_ROOT / "configs" / "experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ds = load_and_prepare_dataset(cfg, REPO_ROOT, save_cache=False)
    csr = CSRRoadGraph(ds.graph, ds.haversine_km, cfg["graph"])

    assert csr.num_nodes == 325, f"Expected 325 nodes, got {csr.num_nodes}"
    assert ds.eda_stats["graph"]["strongly_connected"], "Graph must be strongly connected!"

    rng = np.random.default_rng(42)
    # Test on 100 random OD pairs using real congested PM-peak test speeds
    test_speeds = ds.speeds_kmh[ds.val_end:]
    w_dyn = csr.compute_edge_weights_from_node_speeds(test_speeds[500])

    dijk_nodes, astar_nodes, bi_unpruned_nodes, bi_ellip_nodes = [], [], [], []
    exact_ellip_matches = 0
    max_gap_sec = 0.0

    for _ in range(100):
        s, g = int(rng.integers(0, 325)), int(rng.integers(0, 325))
        while s == g or ds.haversine_km[s, g] < 3.0:
            s, g = int(rng.integers(0, 325)), int(rng.integers(0, 325))

        r_d = dijkstra_search(csr, w_dyn, s, g)
        r_a = astar_search(csr, w_dyn, s, g)
        r_bu = bi_astar_search(csr, w_dyn, s, g, gamma=None)
        r_be = bi_astar_search(csr, w_dyn, s, g, gamma=1.25)

        assert len(r_d.path) >= 2 and r_d.path[0] == s and r_d.path[-1] == g
        assert abs(r_a.predicted_cost_sec - r_d.predicted_cost_sec) < 1e-3, (
            f"Unidirectional A* optimality mismatch: {r_a.predicted_cost_sec} vs {r_d.predicted_cost_sec}"
        )
        assert abs(r_bu.predicted_cost_sec - r_d.predicted_cost_sec) < 1e-3, (
            f"Unpruned Bi-A* optimality mismatch: {r_bu.predicted_cost_sec} vs {r_d.predicted_cost_sec}"
        )
        assert len(r_be.path) >= 2 and r_be.path[0] == s and r_be.path[-1] == g

        gap = r_be.predicted_cost_sec - r_d.predicted_cost_sec
        if gap <= 1e-3:
            exact_ellip_matches += 1
        max_gap_sec = max(max_gap_sec, gap)

        dijk_nodes.append(r_d.nodes_expanded)
        astar_nodes.append(r_a.nodes_expanded)
        bi_unpruned_nodes.append(r_bu.nodes_expanded)
        bi_ellip_nodes.append(r_be.nodes_expanded)

    print("[PASS] 100/100 exact optimality verified for Unidirectional A* and Unpruned Bi-A*!")
    print(
        f"Mean nodes expanded | Dijkstra: {np.mean(dijk_nodes):.1f} | "
        f"A*: {np.mean(astar_nodes):.1f} | Bi-A* (exact): {np.mean(bi_unpruned_nodes):.1f} | "
        f"Bi-A* (gamma=1.25): {np.mean(bi_ellip_nodes):.1f}"
    )
    print(f"Elliptical Bi-A* (gamma=1.25): {exact_ellip_matches}% exact match, max gap = {max_gap_sec:.2f}s")


if __name__ == "__main__":
    run_tests()
