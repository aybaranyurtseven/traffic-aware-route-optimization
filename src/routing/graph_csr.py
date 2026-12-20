"""Compressed Sparse Row (CSR) road graph, dynamic float32 edge-weight caching, and traversal simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np


@dataclass
class RouteResult:
    """Output container for a single shortest-path query."""

    path: List[int]
    predicted_cost_sec: float
    total_distance_km: float
    nodes_expanded: int
    runtime_ms: float
    pruned_checks: int = 0
    fallback_used: bool = False
    expanded_nodes: Optional[List[int]] = None


class CSRRoadGraph:
    """
    Memory-resident forward + reverse CSR road graph with precomputed geodesic distance table.
    Eliminates Python dictionary lookups inside Dijkstra / A* / Bi-A* priority queues.
    """

    def __init__(
        self,
        G: nx.DiGraph,
        haversine_km: np.ndarray,
        gcfg: Dict[str, Any],
    ) -> None:
        self.num_nodes = G.number_of_nodes()
        self.haversine_km = haversine_km.astype(np.float32)
        self.vmax_kmh = float(gcfg.get("vmax_kmh", 120.0))
        self.sec_per_km_min = 3600.0 / self.vmax_kmh

        ff = gcfg["free_flow_speeds_kmh"]
        self.ff_freeway = float(ff["freeway"])
        self.ff_interchange = float(ff["interchange"])
        self.ff_arterial = float(ff["arterial"])
        self.ic_factor = float(gcfg.get("interchange_speed_factor", 0.85))
        self.art_factor = float(gcfg.get("arterial_speed_factor", 0.70))

        # Node metadata arrays
        self.lats = np.array([G.nodes[i]["lat"] for i in range(self.num_nodes)], dtype=np.float64)
        self.lons = np.array([G.nodes[i]["lon"] for i in range(self.num_nodes)], dtype=np.float64)
        self.sensor_ids = np.array([G.nodes[i]["sensor_id"] for i in range(self.num_nodes)], dtype=np.int64)
        self.fwys = np.array([G.nodes[i]["fwy"] for i in range(self.num_nodes)], dtype=np.int32)
        self.dirs = [str(G.nodes[i]["direction"]) for i in range(self.num_nodes)]
        self.names = [str(G.nodes[i]["name"]) for i in range(self.num_nodes)]

        # Build forward CSR arrays sorted by source node
        indptr = [0]
        indices: List[int] = []
        edge_src: List[int] = []
        edge_dst: List[int] = []
        edge_len_km: List[float] = []
        edge_etype_id: List[int] = []
        self.edge_lookup: Dict[Tuple[int, int], int] = {}

        for u in range(self.num_nodes):
            nbrs = sorted(G.successors(u))
            for v in nbrs:
                d = G[u][v]
                eid = len(indices)
                indices.append(v)
                edge_src.append(u)
                edge_dst.append(v)
                edge_len_km.append(float(d["length_km"]))
                edge_etype_id.append(int(d["etype_id"]))
                self.edge_lookup[(u, v)] = eid
            indptr.append(len(indices))

        self.num_edges = len(indices)
        self.indptr = np.array(indptr, dtype=np.int32)
        self.indices = np.array(indices, dtype=np.int32)
        self.edge_src = np.array(edge_src, dtype=np.int32)
        self.edge_dst = np.array(edge_dst, dtype=np.int32)
        self.edge_len_km = np.array(edge_len_km, dtype=np.float32)
        self.edge_etype_id = np.array(edge_etype_id, dtype=np.int8)

        # Admissibility assertion: every edge length must be >= Haversine geodesic distance
        hav_edge = self.haversine_km[self.edge_src, self.edge_dst]
        if np.any(self.edge_len_km + 1e-5 < hav_edge):
            raise ValueError("Graph violates geodesic admissibility: edge_len_km < haversine_km!")

        # Build reverse CSR for O(in-degree) backward search in Bidirectional A*
        rev_lists: List[List[Tuple[int, int]]] = [[] for _ in range(self.num_nodes)]
        for eid in range(self.num_edges):
            u = int(self.edge_src[eid])
            v = int(self.edge_dst[eid])
            rev_lists[v].append((u, eid))

        rev_indptr = [0]
        rev_indices: List[int] = []
        rev_eids: List[int] = []
        for v in range(self.num_nodes):
            for u, eid in rev_lists[v]:
                rev_indices.append(u)
                rev_eids.append(eid)
            rev_indptr.append(len(rev_indices))

        self.rev_indptr = np.array(rev_indptr, dtype=np.int32)
        self.rev_indices = np.array(rev_indices, dtype=np.int32)
        self.rev_eids = np.array(rev_eids, dtype=np.int32)

        # Precompute free-flow static edge speeds & weights (for E-01)
        ff_speeds = np.where(
            self.edge_etype_id == 0,
            self.ff_freeway,
            np.where(self.edge_etype_id == 1, self.ff_interchange, self.ff_arterial),
        ).astype(np.float32)
        self.static_edge_weights_sec = (self.edge_len_km / ff_speeds * 3600.0).astype(np.float32)

        # Pre-extract fast Python lists for minimal per-iteration overhead inside heapq loops
        self.indptr_list = self.indptr.tolist()
        self.indices_list = self.indices.tolist()
        self.rev_indptr_list = self.rev_indptr.tolist()
        self.rev_indices_list = self.rev_indices.tolist()
        self.rev_eids_list = self.rev_eids.tolist()

    def compute_edge_weights_from_node_speeds(self, node_speeds_kmh: np.ndarray) -> np.ndarray:
        """
        Convert a 325-dim sensor speed vector (km/h) into a contiguous float32 edge-cost array (seconds).
        Freeway edges use endpoint mean speed; interchange/arterial connectors apply physical ramp factors.
        All effective speeds are strictly clamped to [5.0, vmax_kmh] so Haversine heuristic stays admissible.
        """
        v_mean = 0.5 * (node_speeds_kmh[self.edge_src] + node_speeds_kmh[self.edge_dst])
        spd = np.where(
            self.edge_etype_id == 0,
            v_mean,
            np.where(
                self.edge_etype_id == 1,
                np.minimum(self.ff_interchange, self.ic_factor * v_mean),
                np.minimum(self.ff_arterial, self.art_factor * v_mean),
            ),
        )
        spd = np.clip(spd, 5.0, self.vmax_kmh).astype(np.float32)
        return (self.edge_len_km / spd * 3600.0).astype(np.float32)

    def path_distance_km(self, path: List[int]) -> float:
        if len(path) < 2:
            return 0.0
        return float(sum(self.edge_len_km[self.edge_lookup[(a, b)]] for a, b in zip(path[:-1], path[1:])))

    def evaluate_realized_travel_time(
        self,
        path: List[int],
        depart_t_idx: int,
        true_speeds_kmh: np.ndarray,
    ) -> Tuple[float, float]:
        """
        Time-dependent ground-truth traversal simulation along `path` starting at `depart_t_idx`.
        For each traversed segment, looks up the real observed PeMS-BAY speed frame corresponding
        to the vehicle's actual arrival timestamp `depart_t_idx + floor(elapsed_sec / 300)`.
        """
        if len(path) < 2:
            return 0.0, 0.0
        max_t = true_speeds_kmh.shape[0] - 1
        elapsed_sec = 0.0
        total_km = 0.0
        for u, v in zip(path[:-1], path[1:]):
            eid = self.edge_lookup[(u, v)]
            dist_km = float(self.edge_len_km[eid])
            etype = int(self.edge_etype_id[eid])
            t_curr = min(depart_t_idx + int(elapsed_sec // 300.0), max_t)
            v_mean = 0.5 * (float(true_speeds_kmh[t_curr, u]) + float(true_speeds_kmh[t_curr, v]))
            if etype == 0:
                spd = v_mean
            elif etype == 1:
                spd = min(self.ff_interchange, self.ic_factor * v_mean)
            else:
                spd = min(self.ff_arterial, self.art_factor * v_mean)
            spd = min(max(spd, 5.0), self.vmax_kmh)
            elapsed_sec += dist_km / spd * 3600.0
            total_km += dist_km
        return elapsed_sec, total_km

    def memory_bytes(self) -> int:
        arrays = [
            self.indptr, self.indices, self.edge_src, self.edge_dst,
            self.edge_len_km, self.edge_etype_id, self.rev_indptr,
            self.rev_indices, self.rev_eids, self.haversine_km,
            self.static_edge_weights_sec,
        ]
        return int(sum(a.nbytes for a in arrays))
