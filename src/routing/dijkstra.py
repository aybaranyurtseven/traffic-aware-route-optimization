"""E-01: Uninformed CSR Dijkstra shortest-path engine."""

from __future__ import annotations

import heapq
import time
from typing import List

import numpy as np

from .graph_csr import CSRRoadGraph, RouteResult


def dijkstra_search(
    graph: CSRRoadGraph,
    edge_weights: np.ndarray,
    source: int,
    goal: int,
    record_expanded: bool = False,
) -> RouteResult:
    """Execute exact Dijkstra's algorithm on the CSR graph."""
    t0 = time.perf_counter()
    n = graph.num_nodes
    indptr = graph.indptr_list
    indices = graph.indices_list
    weights = edge_weights.tolist()

    inf = float("inf")
    dist = [inf] * n
    parent = [-1] * n
    visited = [False] * n
    dist[source] = 0.0

    heap: List[tuple[float, int]] = [(0.0, source)]
    nodes_expanded = 0
    expanded_list: List[int] = []

    while heap:
        d_u, u = heapq.heappop(heap)
        if visited[u]:
            continue
        visited[u] = True
        nodes_expanded += 1
        if record_expanded:
            expanded_list.append(u)
        if u == goal:
            break

        start = indptr[u]
        end = indptr[u + 1]
        for eid in range(start, end):
            v = indices[eid]
            if visited[v]:
                continue
            nd = d_u + weights[eid]
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, v))

    runtime_ms = (time.perf_counter() - t0) * 1000.0

    path: List[int] = []
    if dist[goal] < inf:
        cur = goal
        while cur != -1:
            path.append(cur)
            cur = parent[cur]
        path.reverse()

    return RouteResult(
        path=path,
        predicted_cost_sec=float(dist[goal]),
        total_distance_km=graph.path_distance_km(path),
        nodes_expanded=nodes_expanded,
        runtime_ms=runtime_ms,
        expanded_nodes=expanded_list if record_expanded else None,
    )
