"""E-02..E-05: Admissible & consistent Unidirectional Dynamic A* search over CSR graph."""

from __future__ import annotations

import heapq
import time
from typing import List

import numpy as np

from .graph_csr import CSRRoadGraph, RouteResult


def astar_search(
    graph: CSRRoadGraph,
    edge_weights: np.ndarray,
    source: int,
    goal: int,
    record_expanded: bool = False,
) -> RouteResult:
    """
    Execute exact Unidirectional Dynamic A* with the admissible, consistent geodesic heuristic:
        h(u) = d_Haversine(u, goal) / v_max * 3600
    """
    t0 = time.perf_counter()
    n = graph.num_nodes
    indptr = graph.indptr_list
    indices = graph.indices_list
    weights = edge_weights.tolist()
    h_vals = (graph.haversine_km[:, goal] * graph.sec_per_km_min).tolist()

    inf = float("inf")
    g_score = [inf] * n
    parent = [-1] * n
    closed = [False] * n
    g_score[source] = 0.0

    heap: List[tuple[float, int]] = [(h_vals[source], source)]
    nodes_expanded = 0
    expanded_list: List[int] = []

    while heap:
        _, u = heapq.heappop(heap)
        if closed[u]:
            continue
        closed[u] = True
        nodes_expanded += 1
        if record_expanded:
            expanded_list.append(u)
        if u == goal:
            break

        g_u = g_score[u]
        start = indptr[u]
        end = indptr[u + 1]
        for eid in range(start, end):
            v = indices[eid]
            if closed[v]:
                continue
            ng = g_u + weights[eid]
            if ng < g_score[v]:
                g_score[v] = ng
                parent[v] = u
                heapq.heappush(heap, (ng + h_vals[v], v))

    runtime_ms = (time.perf_counter() - t0) * 1000.0

    path: List[int] = []
    if g_score[goal] < inf:
        cur = goal
        while cur != -1:
            path.append(cur)
            cur = parent[cur]
        path.reverse()

    return RouteResult(
        path=path,
        predicted_cost_sec=float(g_score[goal]),
        total_distance_km=graph.path_distance_km(path),
        nodes_expanded=nodes_expanded,
        runtime_ms=runtime_ms,
        expanded_nodes=expanded_list if record_expanded else None,
    )
