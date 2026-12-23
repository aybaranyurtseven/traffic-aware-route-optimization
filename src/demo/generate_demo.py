"""
Interactive Folium + OpenStreetMap Live Route Comparison Demo Generator.

Reads verified Test-Set scenarios from `results/demo_scenarios.json` and builds:
  - `results/demo/interactive_route_demo.html` (all 3 scenarios with clean scenario switcher)
  - `results/demo/scenario_1_am_peak.html` (individual focused map per scenario)
  - `results/demo/scenario_2_pm_peak.html`
  - `results/demo/scenario_3_shock.html`
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import folium
import numpy as np
import pandas as pd
import yaml
from folium.plugins import Fullscreen, MiniMap

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data.preprocess import load_and_prepare_dataset
from src.routing.graph_csr import CSRRoadGraph


def speed_to_color(speed_kmh: float) -> str:
    if speed_kmh < 45.0:
        return "#dc2626"  # Severe congestion (red)
    if speed_kmh < 70.0:
        return "#f59e0b"  # Moderate slowdown (amber)
    if speed_kmh < 90.0:
        return "#eab308"  # Mild slowdown (yellow)
    return "#10b981"      # Free flow (emerald)


def compute_geodesic_ellipse_polygon(
    lat1: float, lon1: float, lat2: float, lon2: float, gamma: float = 1.25, n_pts: int = 96
) -> List[Tuple[float, float]]:
    """
    Compute the exact 2D geodesic-projected ellipse polygon around foci (origin, dest):
        d(s, u) + d(u, g) = gamma * d(s, g)
    using local equirectangular tangent plane projection (sub-0.1% error over 20 km).
    """
    mid_lat = 0.5 * (lat1 + lat2)
    mid_lon = 0.5 * (lon1 + lon2)
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * math.cos(math.radians(mid_lat))

    dx = (lon2 - lon1) * km_per_deg_lon
    dy = (lat2 - lat1) * km_per_deg_lat
    dist = math.hypot(dx, dy)
    if dist < 1e-4:
        return []

    c = 0.5 * dist
    a = max(0.5 * gamma * dist, c + 0.5)
    b = math.sqrt(max(a * a - c * c, 0.04))
    theta = math.atan2(dy, dx)
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    pts: List[Tuple[float, float]] = []
    for k in range(n_pts + 1):
        ang = 2.0 * math.pi * k / n_pts
        ex = a * math.cos(ang)
        ey = b * math.sin(ang)
        rx = ex * cos_t - ey * sin_t
        ry = ex * sin_t + ey * cos_t
        pts.append((mid_lat + ry / km_per_deg_lat, mid_lon + rx / km_per_deg_lon))
    return pts


def build_scenario_map(
    scenario: Dict[str, Any],
    lats: np.ndarray,
    lons: np.ndarray,
    sensor_ids: np.ndarray,
    fwys: np.ndarray,
    dirs: List[str],
    gamma: float = 1.25,
) -> folium.Map:
    """Create a rich interactive Folium/OSM map for a single verified test scenario."""
    o = scenario["origin"]
    d = scenario["destination"]
    center_lat = 0.5 * (o["lat"] + d["lat"])
    center_lon = 0.5 * (o["lon"] + d["lon"])

    zoom_start = 11 if float(scenario["haversine_km"]) >= 14.0 else 12
    m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom_start, tiles=None, control_scale=True)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ, TomTom, Intermap, iPC, USGS, FAO, NPS, NRCAN, GeoBase, Kadaster NL, Ordnance Survey, Esri Japan, METI, Esri China (Hong Kong), and the GIS User Community",
        name="Highway & Topo Map (Esri)",
        show=True,
    ).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Source: Esri, DeLorme, NAVTEQ, USGS, Intermap, iPC, NRCAN, Esri Japan, METI, Esri China (Hong Kong), Esri (Thailand), TomTom",
        name="Street Map (Esri)",
        show=False,
    ).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ",
        name="Clean Light Map (Esri Gray)",
        show=False,
    ).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics",
        name="Satellite Imagery (Esri)",
        show=False,
    ).add_to(m)

    Fullscreen(position="topleft").add_to(m)
    minimap_tiles = folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
    )
    MiniMap(tile_layer=minimap_tiles, toggle_display=True, position="bottomleft").add_to(m)

    true_spds = scenario["true_speeds_snapshot_kmh"]
    pred_spds = scenario["pred_e07_snapshot_kmh"]

    # Layer 1: Live Congestion Sensor Network (all 325 PeMS-BAY detectors)
    fg_sensors = folium.FeatureGroup(name="PeMS-BAY Live Congestion (325 Sensors)", show=True)
    for i in range(len(lats)):
        sp = true_spds[i]
        psp = pred_spds[i]
        col = speed_to_color(sp)
        rad = 5.5 if sp < 55.0 else 3.2
        folium.CircleMarker(
            location=[float(lats[i]), float(lons[i])],
            radius=rad,
            color=col,
            fill=True,
            fill_color=col,
            fill_opacity=0.80 if sp < 55.0 else 0.45,
            weight=1,
            tooltip=(
                f"<b>Sensor {int(sensor_ids[i])}</b> (Fwy {int(fwys[i])}-{dirs[i]})<br>"
                f"Observed Speed: <b>{sp:.1f} km/h</b><br>"
                f"E-07 STGCN Forecast: <b>{psp:.1f} km/h</b>"
            ),
        ).add_to(fg_sensors)
    fg_sensors.add_to(m)

    # Layer 2: Elliptical Spatial Pruning Boundary (gamma = 1.25)
    fg_ellipse = folium.FeatureGroup(name=f"Elliptical Pruning Region (gamma={gamma})", show=True)
    ell_pts = compute_geodesic_ellipse_polygon(o["lat"], o["lon"], d["lat"], d["lon"], gamma=gamma)
    if ell_pts:
        folium.Polygon(
            locations=ell_pts,
            color="#0d9488",
            weight=2,
            dash_array="6 6",
            fill=True,
            fill_color="#14b8a6",
            fill_opacity=0.07,
            tooltip=f"Elliptical Search Pruning Boundary (gamma = {gamma})",
        ).add_to(fg_ellipse)
    fg_ellipse.add_to(m)

    # Layer 3: Expanded Search Space Comparison (Dijkstra vs Bi-A*)
    fg_exp_dijk = folium.FeatureGroup(
        name=f"Search Space: E-01 Dijkstra ({scenario['e01_static_dijkstra']['nodes_expanded']} nodes)",
        show=False,
    )
    for u in scenario["e01_static_dijkstra"]["expanded_nodes"]:
        folium.CircleMarker(
            location=[float(lats[u]), float(lons[u])],
            radius=7,
            color="#ef4444",
            fill=True,
            fill_color="#ef4444",
            fill_opacity=0.18,
            weight=0.8,
        ).add_to(fg_exp_dijk)
    fg_exp_dijk.add_to(m)

    fg_exp_bi = folium.FeatureGroup(
        name=f"Search Space: E-07 Bi-A* ({scenario['e07_stgcn_shock_biastar']['nodes_expanded']} nodes)",
        show=False,
    )
    for u in scenario["e07_stgcn_shock_biastar"]["expanded_nodes"]:
        folium.CircleMarker(
            location=[float(lats[u]), float(lons[u])],
            radius=7,
            color="#0d9488",
            fill=True,
            fill_color="#0d9488",
            fill_opacity=0.30,
            weight=1.0,
        ).add_to(fg_exp_bi)
    fg_exp_bi.add_to(m)

    # Layer 4: Route Trajectories (E-01, E-02, E-07)
    def path_coords(node_list: List[int]) -> List[Tuple[float, float]]:
        return [(float(lats[u]), float(lons[u])) for u in node_list]

    r1 = scenario["e01_static_dijkstra"]
    r2 = scenario["e02_hist_astar"]
    r7 = scenario["e07_stgcn_shock_biastar"]

    fg_r1 = folium.FeatureGroup(name=f"E-01 Static Dijkstra ({r1['realized_sec']:.0f}s)", show=True)
    folium.PolyLine(
        locations=path_coords(r1["path"]),
        color="#dc2626",
        weight=5,
        opacity=0.85,
        dash_array="10 6",
        tooltip=f"E-01 Static Dijkstra | Realized: {r1['realized_sec']:.1f}s | {r1['distance_km']:.2f} km | {r1['nodes_expanded']} nodes",
    ).add_to(fg_r1)
    fg_r1.add_to(m)

    fg_r2 = folium.FeatureGroup(name=f"E-02 Historical Mean A* ({r2['realized_sec']:.0f}s)", show=True)
    folium.PolyLine(
        locations=path_coords(r2["path"]),
        color="#d97706",
        weight=4,
        opacity=0.80,
        dash_array="4 6",
        tooltip=f"E-02 Hist Mean A* | Realized: {r2['realized_sec']:.1f}s | {r2['distance_km']:.2f} km | {r2['nodes_expanded']} nodes",
    ).add_to(fg_r2)
    fg_r2.add_to(m)

    fg_r7 = folium.FeatureGroup(name=f"E-07 Proposed STGCN + Shock + Bi-A* ({r7['realized_sec']:.0f}s)", show=True)
    folium.PolyLine(
        locations=path_coords(r7["path"]),
        color="#0d9488",
        weight=6,
        opacity=0.95,
        tooltip=f"E-07 Full Proposed | Realized: {r7['realized_sec']:.1f}s | {r7['distance_km']:.2f} km | {r7['nodes_expanded']} nodes",
    ).add_to(fg_r7)
    fg_r7.add_to(m)

    # Origin & Destination Pins
    folium.Marker(
        location=[o["lat"], o["lon"]],
        icon=folium.Icon(color="blue", icon="play", prefix="fa"),
        tooltip=f"ORIGIN: Sensor {o['sensor_id']} (Fwy {o['fwy']}-{o['dir']}, {o['name']})",
    ).add_to(m)
    folium.Marker(
        location=[d["lat"], d["lon"]],
        icon=folium.Icon(color="darkgreen", icon="flag-checkered", prefix="fa"),
        tooltip=f"DESTINATION: Sensor {d['sensor_id']} (Fwy {d['fwy']}-{d['dir']}, {d['name']})",
    ).add_to(m)

    folium.LayerControl(collapsed=False, position="topleft").add_to(m)

    # Floating Telemetry HUD Card
    hud_html = f"""
    <div style="
        position: fixed; bottom: 20px; right: 20px; z-index: 9999;
        width: 350px; background: rgba(15, 23, 42, 0.94); color: #f8fafc;
        border: 1px solid #334155; border-radius: 12px; padding: 14px 16px;
        font-family: 'Segoe UI', system-ui, sans-serif; box-shadow: 0 12px 30px rgba(0,0,0,0.4);
    ">
      <div style="font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: #38bdf8; font-weight: 700;">
        BIL539 Live Route Telemetry &bull; PeMS-BAY Test Split
      </div>
      <div style="font-size: 15px; font-weight: 700; margin-top: 3px; color: #ffffff;">
        {scenario['title']}
      </div>
      <div style="font-size: 11.5px; color: #cbd5e1; margin-top: 2px;">
        Timestamp: <b>{scenario['timestamp']}</b> &bull; Geodesic: <b>{scenario['haversine_km']} km</b>
      </div>
      <div style="font-size: 11px; color: #94a3b8; margin-top: 2px;">
        Fwy {o['fwy']}-{o['dir']} (Sensor {o['sensor_id']}) &rarr; Fwy {d['fwy']}-{d['dir']} (Sensor {d['sensor_id']})
      </div>
      <hr style="border: none; border-top: 1px solid #334155; margin: 9px 0;">
      <table style="width: 100%; border-collapse: collapse; font-size: 11.5px;">
        <tr style="color: #94a3b8; border-bottom: 1px solid #334155;">
          <th style="text-align:left; padding: 3px 0;">System</th>
          <th style="text-align:right; padding: 3px 0;">Time (s)</th>
          <th style="text-align:right; padding: 3px 0;">Nodes</th>
          <th style="text-align:right; padding: 3px 0;">Query</th>
        </tr>
        <tr>
          <td style="padding: 4px 0;"><span style="color:#f87171;">&#9644;</span> E-01 Dijkstra</td>
          <td style="text-align:right;">{r1['realized_sec']:.1f}s</td>
          <td style="text-align:right;">{r1['nodes_expanded']}</td>
          <td style="text-align:right;">{r1['runtime_ms']:.2f} ms</td>
        </tr>
        <tr>
          <td style="padding: 4px 0;"><span style="color:#fbbf24;">&#9644;</span> E-02 Hist A*</td>
          <td style="text-align:right;">{r2['realized_sec']:.1f}s</td>
          <td style="text-align:right;">{r2['nodes_expanded']}</td>
          <td style="text-align:right;">{r2['runtime_ms']:.2f} ms</td>
        </tr>
        <tr style="font-weight: 700; color: #2dd4bf;">
          <td style="padding: 4px 0;">&#9644; E-07 Proposed</td>
          <td style="text-align:right;">{r7['realized_sec']:.1f}s</td>
          <td style="text-align:right;">{r7['nodes_expanded']}</td>
          <td style="text-align:right;">{r7['runtime_ms']:.2f} ms</td>
        </tr>
      </table>
      <div style="
        margin-top: 10px; padding: 8px 10px; border-radius: 8px;
        background: rgba(13, 148, 136, 0.22); border: 1px solid rgba(45, 212, 191, 0.4);
        display: flex; justify-content: space-between; font-size: 12px;
      ">
        <span><b>Saved vs E-01:</b> {scenario['savings_vs_e01_sec']:.1f}s ({scenario['savings_vs_e01_pct']:.1f}%)</span>
        <span><b>Nodes:</b> -{scenario['node_reduction_vs_e01_pct']:.0f}%</span>
      </div>
      <div style="font-size: 10px; color: #94a3b8; margin-top: 7px;">
        Dots: <span style="color:#10b981;">&#9679;</span> &ge;90 km/h &nbsp;
        <span style="color:#f59e0b;">&#9679;</span> 45–89 km/h &nbsp;
        <span style="color:#dc2626;">&#9679;</span> &lt;45 km/h Jam
      </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(hud_html))
    return m


def extract_route_segments(
    path: List[int],
    depart_t_idx: int,
    csr: CSRRoadGraph,
    speeds_kmh: np.ndarray,
    true_snapshot: List[float],
    pred_snapshot: List[float],
    baseline_nodes: set,
) -> Dict[str, Any]:
    """Compute exact per-segment traversal telemetry matching CSRRoadGraph.evaluate_realized_travel_time."""
    etype_names = {0: "Freeway", 1: "Interchange", 2: "Arterial"}
    max_t = speeds_kmh.shape[0] - 1
    elapsed_sec = 0.0
    total_km = 0.0
    segments = []

    for idx, (u, v) in enumerate(zip(path[:-1], path[1:]), 1):
        eid = csr.edge_lookup[(u, v)]
        dist_km = float(csr.edge_len_km[eid])
        etype = int(csr.edge_etype_id[eid])
        t_curr = min(depart_t_idx + int(elapsed_sec // 300.0), max_t)
        v_mean = 0.5 * (float(speeds_kmh[t_curr, u]) + float(speeds_kmh[t_curr, v]))
        if etype == 0:
            spd = v_mean
        elif etype == 1:
            spd = min(csr.ff_interchange, csr.ic_factor * v_mean)
        else:
            spd = min(csr.ff_arterial, csr.art_factor * v_mean)
        spd = min(max(spd, 5.0), csr.vmax_kmh)
        seg_sec = dist_km / spd * 3600.0
        elapsed_sec += seg_sec
        total_km += dist_km

        segments.append(
            {
                "step": idx,
                "u": int(u),
                "v": int(v),
                "from_lat": float(csr.lats[u]),
                "from_lon": float(csr.lons[u]),
                "to_lat": float(csr.lats[v]),
                "to_lon": float(csr.lons[v]),
                "from_fwy": f"Fwy {int(csr.fwys[u])}-{csr.dirs[u]}",
                "to_fwy": f"Fwy {int(csr.fwys[v])}-{csr.dirs[v]}",
                "from_sensor": int(csr.sensor_ids[u]),
                "to_sensor": int(csr.sensor_ids[v]),
                "to_name": str(csr.names[v]),
                "etype": etype_names.get(etype, "Arterial"),
                "dist_km": round(dist_km, 2),
                "speed_kmh": round(spd, 1),
                "seg_sec": round(seg_sec, 1),
                "cum_sec": round(elapsed_sec, 1),
                "is_detour": (int(v) not in baseline_nodes),
                "is_jam": spd < 45.0,
            }
        )

    stops = []
    for s_idx, u in enumerate(path):
        stops.append(
            {
                "idx": s_idx,
                "label": "A" if s_idx == 0 else ("B" if s_idx == len(path) - 1 else str(s_idx)),
                "node": int(u),
                "sensor_id": int(csr.sensor_ids[u]),
                "fwy": f"Fwy {int(csr.fwys[u])}-{csr.dirs[u]}",
                "name": str(csr.names[u]),
                "lat": float(csr.lats[u]),
                "lon": float(csr.lons[u]),
                "obs_kmh": round(float(true_snapshot[u]), 1),
                "pred_kmh": round(float(pred_snapshot[u]), 1),
                "is_detour": (int(u) not in baseline_nodes),
            }
        )

    return {
        "stops": stops,
        "segments": segments,
        "elapsed_sec": round(elapsed_sec, 1),
        "total_km": round(total_km, 2),
    }


def build_side_by_side_nav_html(
    scenario: Dict[str, Any],
    depart_t_idx: int,
    csr: CSRRoadGraph,
    speeds_kmh: np.ndarray,
    out_path: Path,
) -> None:
    """Build a 3-column synchronized traffic-colored navigation comparison view for E-01, E-02, and E-07."""
    true_snap = scenario["true_speeds_snapshot_kmh"]
    pred_snap = scenario["pred_e07_snapshot_kmh"]
    e01_nodes = set(int(u) for u in scenario["e01_static_dijkstra"]["path"])
    e01_sec = float(scenario["e01_static_dijkstra"]["realized_sec"])

    systems_spec = [
        ("e01", "e01_static_dijkstra", "E-01 Static Dijkstra", "Baseline (Traffic-Blind)", "#dc2626"),
        ("e02", "e02_hist_astar", "E-02 Historical Mean A*", "Time-of-Day Average", "#d97706"),
        ("e07", "e07_stgcn_shock_biastar", "E-07 Proposed (STGCN + Bi-A*)", "Live Spatiotemporal Forecast", "#0d9488"),
    ]

    all_lats: List[float] = []
    all_lons: List[float] = []
    routes_payload = []

    for sid, key, title, subtitle, accent in systems_spec:
        r = scenario[key]
        detail = extract_route_segments(
            r["path"],
            depart_t_idx,
            csr,
            speeds_kmh,
            true_snap,
            pred_snap,
            baseline_nodes=e01_nodes if sid != "e01" else set(int(u) for u in r["path"]),
        )
        for st in detail["stops"]:
            all_lats.append(st["lat"])
            all_lons.append(st["lon"])
        diff_sec = e01_sec - float(r["realized_sec"])
        diff_pct = (diff_sec / e01_sec * 100.0) if e01_sec > 0 else 0.0
        routes_payload.append(
            {
                "id": sid,
                "title": title,
                "subtitle": subtitle,
                "accent": accent,
                "realized_sec": round(float(r["realized_sec"]), 1),
                "realized_min": round(float(r["realized_sec"]) / 60.0, 1),
                "distance_km": round(float(r["distance_km"]), 2),
                "nodes_expanded": int(r["nodes_expanded"]),
                "runtime_ms": round(float(r["runtime_ms"]), 2),
                "saved_sec": round(diff_sec, 1),
                "saved_pct": round(diff_pct, 1),
                "stops": detail["stops"],
                "segments": detail["segments"],
            }
        )

    bg_sensors = [
        [round(float(csr.lats[i]), 5), round(float(csr.lons[i]), 5), round(float(true_snap[i]), 1)]
        for i in range(csr.num_nodes)
    ]
    o, d = scenario["origin"], scenario["destination"]
    gmaps_url = (
        f"https://www.google.com/maps/dir/?api=1"
        f"&origin={o['lat']:.6f},{o['lon']:.6f}"
        f"&destination={d['lat']:.6f},{d['lon']:.6f}&travelmode=driving"
    )

    payload = {
        "title": scenario["title"],
        "timestamp": scenario["timestamp"],
        "haversine_km": scenario["haversine_km"],
        "bounds": [
            [min(all_lats) - 0.008, min(all_lons) - 0.012],
            [max(all_lats) + 0.008, max(all_lons) + 0.012],
        ],
        "routes": routes_payload,
        "sensors": bg_sensors,
    }
    payload_json = json.dumps(payload, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>3-Route Navigation Comparison &mdash; {scenario['title']}</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/leaflet@1.9.3/dist/leaflet.css" />
  <script src="https://cdn.jsdelivr.net/npm/leaflet@1.9.3/dist/leaflet.js"></script>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{ height: 100%; font-family: 'Segoe UI', system-ui, sans-serif; background: #0f172a; color: #f8fafc; overflow: hidden; }}
    .shell {{ display: flex; flex-direction: column; height: 100vh; }}
    .toolbar {{
      display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
      padding: 7px 14px; background: #1e293b; border-bottom: 1px solid #334155; font-size: 12px;
    }}
    .tb-group {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .legend-pill {{ display: inline-flex; align-items: center; gap: 5px; font-size: 11.5px; color: #cbd5e1; }}
    .swatch {{ width: 14px; height: 4px; border-radius: 2px; display: inline-block; }}
    .btn-sm {{
      background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px;
      padding: 4px 9px; font-size: 11.5px; cursor: pointer; text-decoration: none; font-weight: 600;
    }}
    .btn-sm:hover, .btn-sm.active {{ border-color: #38bdf8; color: #ffffff; background: #0c4a6e; }}
    .grid {{
      flex: 1; display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;
      padding: 8px; min-height: 0;
    }}
    .card {{
      display: flex; flex-direction: column; background: #111827; border: 1px solid #334155;
      border-radius: 10px; overflow: hidden; min-height: 0;
    }}
    .card-head {{
      padding: 9px 12px; background: #1e293b; border-bottom: 1px solid #334155;
      border-top: 4px solid #38bdf8;
    }}
    .head-top {{ display: flex; justify-content: space-between; align-items: baseline; gap: 6px; }}
    .head-title {{ font-size: 13.5px; font-weight: 700; color: #ffffff; }}
    .head-sub {{ font-size: 10.5px; color: #94a3b8; }}
    .kpi-row {{
      display: flex; align-items: center; justify-content: space-between; gap: 6px;
      margin-top: 5px; font-size: 11.5px; color: #cbd5e1; flex-wrap: wrap;
    }}
    .time-big {{ font-size: 15px; font-weight: 800; color: #ffffff; }}
    .pill {{
      padding: 1px 6px; border-radius: 99px; font-size: 10.5px; font-weight: 700;
      display: inline-block;
    }}
    .pill-save {{ background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid rgba(52,211,153,0.4); }}
    .pill-base {{ background: rgba(220,38,38,0.2); color: #fca5a5; border: 1px solid rgba(248,113,113,0.4); }}
    .map-box {{ flex: 1.35; min-height: 220px; width: 100%; position: relative; }}
    .itin-wrap {{
      flex: 1; min-height: 150px; overflow-y: auto; background: #0f172a;
      border-top: 1px solid #334155; padding: 6px 8px;
    }}
    .itin-title {{
      font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8;
      margin-bottom: 5px; display: flex; justify-content: space-between;
    }}
    .step-row {{
      display: grid; grid-template-columns: 36px 1fr auto; align-items: center; gap: 7px;
      padding: 5px 7px; border-radius: 6px; margin-bottom: 4px; cursor: pointer;
      background: #1e293b; border-left: 3px solid #10b981; transition: background 0.12s;
      font-size: 11px;
    }}
    .step-row:hover {{ background: #26354d; }}
    .step-row.jam {{ border-left-color: #dc2626; background: rgba(127, 29, 29, 0.25); }}
    .step-row.slow {{ border-left-color: #f59e0b; }}
    .step-num {{
      font-weight: 800; color: #e2e8f0; text-align: center; font-size: 10.5px;
      background: #0f172a; border-radius: 5px; padding: 2px 3px;
    }}
    .step-road {{ font-weight: 600; color: #f8fafc; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .step-meta {{ font-size: 10px; color: #94a3b8; margin-top: 1px; }}
    .step-right {{ text-align: right; white-space: nowrap; }}
    .spd-tag {{ font-weight: 700; font-size: 11px; }}
    .tag-jam {{ background: #dc2626; color: #fff; padding: 0 4px; border-radius: 3px; font-size: 9px; margin-left: 4px; }}
    .tag-detour {{ background: #0d9488; color: #fff; padding: 0 4px; border-radius: 3px; font-size: 9px; margin-left: 4px; }}
    .stop-icon {{
      border-radius: 50%; color: #fff; font-weight: 800; font-size: 10px;
      display: flex; align-items: center; justify-content: center;
      border: 2px solid #ffffff; box-shadow: 0 1px 4px rgba(0,0,0,0.45);
    }}
  </style>
</head>
<body>
<div class="shell">
  <div class="toolbar">
    <div class="tb-group">
      <b style="color:#38bdf8;">{scenario['title']}</b>
      <span style="color:#94a3b8;">{scenario['timestamp']} &bull; Geodesic {scenario['haversine_km']} km</span>
    </div>
    <div class="tb-group">
      <span class="legend-pill"><span class="swatch" style="background:#10b981;"></span>&ge;75 km/h Free Flow</span>
      <span class="legend-pill"><span class="swatch" style="background:#f59e0b;"></span>45&ndash;74 km/h Slowdown</span>
      <span class="legend-pill"><span class="swatch" style="background:#dc2626;"></span>&lt;45 km/h Jam</span>
    </div>
    <div class="tb-group">
      <button class="btn-sm active" id="bm-topo" onclick="setBasemap('topo')">Topo</button>
      <button class="btn-sm" id="bm-gray" onclick="setBasemap('gray')">Light Gray</button>
      <button class="btn-sm" id="bm-sat" onclick="setBasemap('sat')">Satellite</button>
      <label style="display:inline-flex;align-items:center;gap:4px;cursor:pointer;color:#cbd5e1;">
        <input type="checkbox" id="syncToggle" checked /> Sync Maps
      </label>
      <button class="btn-sm" onclick="resetViews()">Reset Zoom</button>
      <a class="btn-sm" href="{gmaps_url}" target="_blank" rel="noopener">Google Maps &#8599;</a>
    </div>
  </div>
  <div class="grid" id="grid"></div>
</div>
<script>
const DATA = {payload_json};
const BASEMAPS = {{
  topo: {{
    url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{{z}}/{{y}}/{{x}}',
    attr: 'Tiles &copy; Esri'
  }},
  gray: {{
    url: 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}',
    attr: 'Tiles &copy; Esri'
  }},
  sat: {{
    url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
    attr: 'Tiles &copy; Esri'
  }}
}};

function spdColor(s) {{
  if (s < 45) return '#dc2626';
  if (s < 75) return '#f59e0b';
  return '#10b981';
}}

const maps = [];
const tileLayers = [];
let syncing = false;

function buildPanel(rt) {{
  const grid = document.getElementById('grid');
  const card = document.createElement('div');
  card.className = 'card';

  const pillHtml = rt.id === 'e01'
    ? '<span class="pill pill-base">Static Baseline</span>'
    : `<span class="pill pill-save">-${{rt.saved_sec}}s (-${{rt.saved_pct}}%)</span>`;

  card.innerHTML = `
    <div class="card-head" style="border-top-color:${{rt.accent}};">
      <div class="head-top">
        <span class="head-title">${{rt.title}}</span>
        <span class="head-sub">${{rt.subtitle}}</span>
      </div>
      <div class="kpi-row">
        <span><span class="time-big">${{rt.realized_sec}}s</span> <span style="color:#94a3b8;">(${{rt.realized_min}} min)</span></span>
        ${{pillHtml}}
      </div>
      <div class="kpi-row" style="font-size:11px;color:#94a3b8;margin-top:3px;">
        <span>Dist: <b style="color:#e2e8f0;">${{rt.distance_km}} km</b></span>
        <span>Stops: <b style="color:#e2e8f0;">${{rt.stops.length}}</b></span>
        <span>Expanded: <b style="color:#e2e8f0;">${{rt.nodes_expanded}} nodes</b></span>
        <span>Query: <b style="color:#e2e8f0;">${{rt.runtime_ms}} ms</b></span>
      </div>
    </div>
    <div class="map-box" id="map-${{rt.id}}"></div>
    <div class="itin-wrap">
      <div class="itin-title">
        <span>Step-by-Step Navigation (${{rt.segments.length}} segments)</span>
        <span>Click step to zoom</span>
      </div>
      <div id="itin-${{rt.id}}"></div>
    </div>
  `;
  grid.appendChild(card);

  const m = L.map('map-' + rt.id, {{ zoomControl: true, preferCanvas: true }});
  const tl = L.tileLayer(BASEMAPS.topo.url, {{ attribution: BASEMAPS.topo.attr, maxZoom: 18 }}).addTo(m);
  maps.push(m);
  tileLayers.push(tl);

  // Subtle background congestion network
  DATA.sensors.forEach(s => {{
    L.circleMarker([s[0], s[1]], {{
      radius: s[2] < 45 ? 3.5 : 2.0,
      color: spdColor(s[2]),
      fillColor: spdColor(s[2]),
      fillOpacity: s[2] < 45 ? 0.55 : 0.22,
      weight: 0
    }}).addTo(m);
  }});

  // Traffic-colored route segments
  const segLines = [];
  rt.segments.forEach(seg => {{
    const pts = [[seg.from_lat, seg.from_lon], [seg.to_lat, seg.to_lon]];
    const col = spdColor(seg.speed_kmh);
    L.polyline(pts, {{ color: '#0f172a', weight: 9, opacity: 0.45 }}).addTo(m);
    const pl = L.polyline(pts, {{ color: col, weight: 5.5, opacity: 0.96 }}).addTo(m);
    pl.bindPopup(
      `<b>Step #${{seg.step}}: ${{seg.from_fwy}} &rarr; ${{seg.to_fwy}}</b><br>` +
      `To: ${{seg.to_name}} (Sensor ${{seg.to_sensor}})<br>` +
      `Type: ${{seg.etype}} &bull; Length: <b>${{seg.dist_km}} km</b><br>` +
      `Realized Speed: <b style="color:${{col}};">${{seg.speed_kmh}} km/h</b><br>` +
      `Segment Time: <b>+${{seg.seg_sec}}s</b> (Cumulative: ${{seg.cum_sec}}s)`
    );
    segLines.push(pl);
  }});

  // Numbered stop markers
  rt.stops.forEach(st => {{
    const isEnd = (st.label === 'A' || st.label === 'B');
    const bg = st.label === 'A' ? '#2563eb' : (st.label === 'B' ? '#15803d' : spdColor(st.obs_kmh));
    const sz = isEnd ? 24 : 18;
    const icon = L.divIcon({{
      className: '',
      html: `<div class="stop-icon" style="width:${{sz}}px;height:${{sz}}px;background:${{bg}};">${{st.label}}</div>`,
      iconSize: [sz, sz],
      iconAnchor: [sz/2, sz/2]
    }});
    L.marker([st.lat, st.lon], {{ icon, zIndexOffset: isEnd ? 1000 : 100 }}).addTo(m).bindTooltip(
      `<b>Stop ${{st.label}} &bull; Sensor ${{st.sensor_id}}</b> (${{st.fwy}})<br>` +
      `${{st.name}}<br>` +
      `Observed: <b>${{st.obs_kmh}} km/h</b> &bull; STGCN Pred: <b>${{st.pred_kmh}} km/h</b>`
    );
  }});

  m.fitBounds(DATA.bounds, {{ padding: [18, 18] }});

  // Sync pan/zoom across all 3 maps
  m.on('moveend zoomend', () => {{
    if (syncing || !document.getElementById('syncToggle').checked) return;
    syncing = true;
    const c = m.getCenter();
    const z = m.getZoom();
    maps.forEach(other => {{
      if (other !== m) other.setView(c, z, {{ animate: false }});
    }});
    syncing = false;
  }});

  // Build step-by-step itinerary rows
  const itin = document.getElementById('itin-' + rt.id);
  rt.segments.forEach((seg, idx) => {{
    const row = document.createElement('div');
    const cls = seg.is_jam ? 'jam' : (seg.speed_kmh < 75 ? 'slow' : '');
    row.className = 'step-row ' + cls;
    const col = spdColor(seg.speed_kmh);
    const badges = (seg.is_jam ? '<span class="tag-jam">JAM</span>' : '')
                 + (seg.is_detour ? '<span class="tag-detour">DETOUR</span>' : '');
    row.innerHTML = `
      <div class="step-num">${{seg.step}}</div>
      <div style="min-width:0;">
        <div class="step-road">${{seg.from_fwy}} &rarr; ${{seg.to_fwy}}${{badges}}</div>
        <div class="step-meta">${{seg.to_name}} &bull; ${{seg.etype}} &bull; ${{seg.dist_km}} km</div>
      </div>
      <div class="step-right">
        <div class="spd-tag" style="color:${{col}};">${{seg.speed_kmh}} km/h</div>
        <div class="step-meta">+${{seg.seg_sec}}s (&Sigma; ${{seg.cum_sec}}s)</div>
      </div>
    `;
    row.onclick = () => {{
      const midLat = 0.5 * (seg.from_lat + seg.to_lat);
      const midLon = 0.5 * (seg.from_lon + seg.to_lon);
      m.setView([midLat, midLon], 14, {{ animate: true }});
      segLines[idx].openPopup([midLat, midLon]);
    }};
    itin.appendChild(row);
  }});
}}

function setBasemap(key) {{
  const cfg = BASEMAPS[key];
  maps.forEach((m, i) => {{
    m.removeLayer(tileLayers[i]);
    tileLayers[i] = L.tileLayer(cfg.url, {{ attribution: cfg.attr, maxZoom: 18 }}).addTo(m);
  }});
  ['topo', 'gray', 'sat'].forEach(k => {{
    document.getElementById('bm-' + k).classList.toggle('active', k === key);
  }});
}}

function resetViews() {{
  syncing = true;
  maps.forEach(m => m.fitBounds(DATA.bounds, {{ padding: [18, 18] }}));
  syncing = false;
}}

DATA.routes.forEach(buildPanel);
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")


def build_unified_dashboard(
    scenario_files: List[Tuple[str, str, Dict[str, Any]]],
    out_path: Path,
) -> None:
    """Create a sleek multi-scenario wrapper HTML supporting both Overlay Map and 3-Route Navigation views."""
    tabs_html = []
    js_entries = []
    for idx, (overlay_fname, nav_fname, sc) in enumerate(scenario_files):
        active = "active" if idx == 0 else ""
        tabs_html.append(
            f'<button class="tab-btn {active}" onclick="selectScenario({idx}, this)">'
            f'Scenario {idx+1}: {sc["title"]} '
            f'<span class="badge">-{sc["savings_vs_e01_pct"]:.1f}% Time</span></button>'
        )
        js_entries.append({"overlay": overlay_fname, "nav": nav_fname})
    first_file = scenario_files[0][0]
    js_scenarios = json.dumps(js_entries)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>BIL539 — Dynamic Traffic-Aware Route Optimization Live Demo</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0f172a; color: #f8fafc; height: 100vh; display: flex; flex-direction: column; }}
    header {{
      background: linear-gradient(90deg, #0f2942 0%, #1d4ed8 100%);
      padding: 10px 18px; display: flex; align-items: center; justify-content: space-between;
      border-bottom: 1px solid #334155; gap: 12px; flex-wrap: wrap;
    }}
    .title {{ font-size: 16px; font-weight: 700; }}
    .subtitle {{ font-size: 11.5px; color: #cbd5e1; }}
    .tabs-bar {{
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      padding: 8px 18px; background: #1e293b; border-bottom: 1px solid #334155; flex-wrap: wrap;
    }}
    .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .mode-switch {{
      display: inline-flex; background: #0f172a; border: 1px solid #475569; border-radius: 8px; padding: 2px;
    }}
    .mode-btn {{
      background: transparent; color: #cbd5e1; border: none; border-radius: 6px;
      padding: 5px 11px; cursor: pointer; font-size: 12px; font-weight: 700; transition: all 0.15s;
    }}
    .mode-btn.active {{ background: #2563eb; color: #ffffff; }}
    .tab-btn {{
      background: #0f172a; color: #cbd5e1; border: 1px solid #334155; border-radius: 8px;
      padding: 7px 13px; cursor: pointer; font-size: 12.5px; font-weight: 600; transition: all 0.15s;
    }}
    .tab-btn:hover {{ border-color: #38bdf8; color: #ffffff; }}
    .tab-btn.active {{ background: #0d9488; color: #ffffff; border-color: #2dd4bf; }}
    .badge {{
      margin-left: 6px; padding: 2px 6px; border-radius: 99px; font-size: 11px;
      background: rgba(15, 23, 42, 0.45); color: #ccfbf1;
    }}
    iframe {{ flex: 1; width: 100%; border: none; }}
  </style>
</head>
<body>
  <header>
    <div>
      <div class="title">Dynamic Traffic-Aware Route Optimization &mdash; Interactive Bay Area Demo</div>
      <div class="subtitle">BIL539 Artificial Intelligence (EST&Uuml;) &bull; Aybaran Yurtseven &bull; PeMS-BAY (325 Sensors) + STGCN + Online Shock Comp. + Bidirectional A*</div>
    </div>
    <div style="font-size: 12px; color: #bae6fd;">Real Held-Out Test Split Trajectories</div>
  </header>
  <div class="tabs-bar">
    <div class="tabs">
      {''.join(tabs_html)}
    </div>
    <div class="mode-switch">
      <button class="mode-btn active" id="mode-overlay" onclick="selectMode('overlay')">Overlay Map</button>
      <button class="mode-btn" id="mode-nav" onclick="selectMode('nav')">3-Route Navigation View</button>
    </div>
  </div>
  <iframe id="mapFrame" src="{first_file}"></iframe>
  <script>
    const SCENARIOS = {js_scenarios};
    let curIdx = 0;
    let curMode = 'overlay';
    function refreshFrame() {{
      document.getElementById('mapFrame').src = SCENARIOS[curIdx][curMode];
    }}
    function selectScenario(idx, btn) {{
      curIdx = idx;
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      refreshFrame();
    }}
    function selectMode(mode) {{
      curMode = mode;
      document.getElementById('mode-overlay').classList.toggle('active', mode === 'overlay');
      document.getElementById('mode-nav').classList.toggle('active', mode === 'nav');
      refreshFrame();
    }}
  </script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    with open(REPO_ROOT / "configs" / "experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ds = load_and_prepare_dataset(cfg, REPO_ROOT, save_cache=False)
    csr = CSRRoadGraph(ds.graph, ds.haversine_km, cfg["graph"])

    scenarios_path = REPO_ROOT / "results" / "demo_scenarios.json"
    with open(scenarios_path, "r", encoding="utf-8") as f:
        scenarios = json.load(f)

    macro_path = REPO_ROOT / "results" / "demo_macro_scenarios.json"
    if macro_path.exists():
        with open(macro_path, "r", encoding="utf-8") as f:
            scenarios.extend(json.load(f))

    demo_dir = REPO_ROOT / "results" / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)

    lats = ds.meta["Latitude"].values
    lons = ds.meta["Longitude"].values
    fwys = ds.meta["Fwy"].values
    dirs = ds.meta["Dir"].astype(str).tolist()
    gamma = float(cfg["routing"]["elliptical_gamma"])

    scenario_files = []
    for idx, sc in enumerate(scenarios, 1):
        fname = f"scenario_{idx}_{sc['regime']}.html" if idx <= 3 else f"scenario_{idx}_macro_detour.html"
        m = build_scenario_map(sc, lats, lons, ds.sensor_ids, fwys, dirs, gamma=gamma)
        m.save(str(demo_dir / fname))
        print(f"[DEMO] Generated {demo_dir / fname}")

        nav_fname = f"scenario_{idx}_nav.html"
        depart_t_idx = int(ds.timestamps.get_loc(pd.Timestamp(sc["timestamp"])))
        build_side_by_side_nav_html(sc, depart_t_idx, csr, ds.speeds_kmh, demo_dir / nav_fname)
        print(f"[DEMO] Generated {demo_dir / nav_fname}")

        scenario_files.append((fname, nav_fname, sc))

    dashboard_path = demo_dir / "interactive_route_demo.html"
    build_unified_dashboard(scenario_files, dashboard_path)
    print(f"[DEMO] Generated unified interactive dashboard: {dashboard_path}")


if __name__ == "__main__":
    main()
