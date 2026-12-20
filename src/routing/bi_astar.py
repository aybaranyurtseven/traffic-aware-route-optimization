"""
E-06..E-07: Bidirectional Dynamic A* with Consistent Average Potential Function
(Goldberg & Harrelson, 2005) and Optional Elliptical Spatial Pruning.
"""

from __future__ import annotations

import heapq
import time
from typing import List, Optional

import numpy as np

from .graph_csr import CSRRoadGraph, RouteResult


def _bi_astar_core(
    graph: CSRRoadGraph,
    edge_weights: np.ndarray,
    source: int,
    goal: int,
    gamma: Optional[float] = 1.25,
    record_expanded: bool = False,
) -> RouteResult:
    """Core CSR Bidirectional A* engine with consistent potentials p_f(u) = (h_f(u) - h_b(u)) / 2."""
    t0 = time.perf_counter()
    if source == goal:
        return RouteResult(
            path=[source],
            predicted_cost_sec=0.0,
            total_distance_km=0.0,
            nodes_expanded=1,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            expanded_nodes=[source] if record_expanded else None,
        )

    n = graph.num_nodes
    indptr = graph.indptr_list
    indices = graph.indices_list
    rev_indptr = graph.rev_indptr_list
    rev_indices = graph.rev_indices_list
    rev_eids = graph.rev_eids_list
    weights = edge_weights.tolist()

    # Precomputed geodesic distances from source and to goal
    d_from_s = graph.haversine_km[source]
    d_to_g = graph.haversine_km[:, goal]
    d_sg = float(d_from_s[goal])

    # Consistent potential function p_f(u) = (h_f(u) - h_b(u)) / 2, p_b(u) = -p_f(u)
    half_scale = 0.5 * graph.sec_per_km_min
    p_f = ((d_to_g - d_from_s) * half_scale).tolist()

    # Elliptical spatial bounding mask: d_Hav(s, u) + d_Hav(u, g) <= max(gamma * d_sg, d_sg + 1.0 km)
    use_ellipse = gamma is not None and gamma < 50.0
    if use_ellipse:
        ellipse_limit = max(float(gamma) * d_sg, d_sg + 1.0)
        allowed = ((d_from_s + d_to_g) <= ellipse_limit).tolist()
        allowed[source] = True
        allowed[goal] = True
    else:
        allowed = None

    inf = float("inf")
    g_f = [inf] * n
    g_b = [inf] * n
    par_f = [-1] * n
    par_b = [-1] * n
    closed_f = [False] * n
    closed_b = [False] * n

    g_f[source] = 0.0
    g_b[goal] = 0.0

    # Heap keys use consistent potentials: f_f(u) = g_f(u) + p_f(u), f_b(u) = g_b(u) - p_f(u)
    # Exact stopping condition: top_f + top_b >= best_mu (since p_f(u) + p_b(u) == 0).
    heap_f: List[tuple[float, int]] = [(p_f[source], source)]
    heap_b: List[tuple[float, int]] = [(-p_f[goal], goal)]

    best_mu = inf
    meet_node = -1
    nodes_expanded = 0
    pruned_checks = 0
    expanded_list: List[int] = []

    while heap_f and heap_b:
        # Discard stale heap entries at top before checking exact termination
        while heap_f and closed_f[heap_f[0][1]]:
            heapq.heappop(heap_f)
        while heap_b and closed_b[heap_b[0][1]]:
            heapq.heappop(heap_b)
        if not heap_f or not heap_b:
            break

        top_f = heap_f[0][0]
        top_b = heap_b[0][0]
        if top_f + top_b >= best_mu - 1e-9:
            break

        # Expand whichever frontier has the smaller heap (balanced bidirectional progression)
        if len(heap_f) <= len(heap_b):
            _, u = heapq.heappop(heap_f)
            closed_f[u] = True
            nodes_expanded += 1
            if record_expanded:
                expanded_list.append(u)

            g_u = g_f[u]
            if g_b[u] < inf:
                cand = g_u + g_b[u]
                if cand < best_mu:
                    best_mu = cand
                    meet_node = u

            start = indptr[u]
            end = indptr[u + 1]
            for eid in range(start, end):
                v = indices[eid]
                if closed_f[v]:
                    continue
                if allowed is not None and not allowed[v]:
                    pruned_checks += 1
                    continue
                ng = g_u + weights[eid]
                if ng < g_f[v]:
                    g_f[v] = ng
                    par_f[v] = u
                    heapq.heappush(heap_f, (ng + p_f[v], v))
                    if g_b[v] < inf:
                        cand = ng + g_b[v]
                        if cand < best_mu:
                            best_mu = cand
                            meet_node = v
        else:
            _, v = heapq.heappop(heap_b)
            closed_b[v] = True
            nodes_expanded += 1
            if record_expanded:
                expanded_list.append(v)

            g_v = g_b[v]
            if g_f[v] < inf:
                cand = g_f[v] + g_v
                if cand < best_mu:
                    best_mu = cand
                    meet_node = v

            start = rev_indptr[v]
            end = rev_indptr[v + 1]
            for ridx in range(start, end):
                u = rev_indices[ridx]
                if closed_b[u]:
                    continue
                if allowed is not None and not allowed[u]:
                    pruned_checks += 1
                    continue
                ng = g_v + weights[rev_eids[ridx]]
                if ng < g_b[u]:
                    g_b[u] = ng
                    par_b[u] = v
                    heapq.heappush(heap_b, (ng - p_f[u], u))
                    if g_f[u] < inf:
                        cand = g_f[u] + ng
                        if cand < best_mu:
                            best_mu = cand
                            meet_node = u

    runtime_ms = (time.perf_counter() - t0) * 1000.0

    path: List[int] = []
    if meet_node != -1 and best_mu < inf:
        # Reconstruct s -> meet_node
        cur = meet_node
        while cur != -1:
            path.append(cur)
            cur = par_f[cur]
        path.reverse()
        # Reconstruct meet_node -> goal
        cur = par_b[meet_node]
        while cur != -1:
            path.append(cur)
            cur = par_b[cur]

    return RouteResult(
        path=path,
        predicted_cost_sec=float(best_mu),
        total_distance_km=graph.path_distance_km(path),
        nodes_expanded=nodes_expanded,
        runtime_ms=runtime_ms,
        pruned_checks=pruned_checks,
        fallback_used=False,
        expanded_nodes=expanded_list if record_expanded else None,
    )


def bi_astar_search(
    graph: CSRRoadGraph,
    edge_weights: np.ndarray,
    source: int,
    goal: int,
    gamma: Optional[float] = 1.25,
    record_expanded: bool = False,
) -> RouteResult:
    """
    Bidirectional Dynamic A* with elliptical spatial pruning and automatic unpruned fallback
    so routing completeness is guaranteed (100%) on all strongly connected OD pairs.
    """
    res = _bi_astar_core(graph, edge_weights, source, goal, gamma=gamma, record_expanded=record_expanded)
    if not res.path and gamma is not None:
        fb = _bi_astar_core(graph, edge_weights, source, goal, gamma=None, record_expanded=record_expanded)
        fb.fallback_used = True
        fb.runtime_ms += res.runtime_ms
        fb.nodes_expanded += res.nodes_expanded
        return fb
    return res
