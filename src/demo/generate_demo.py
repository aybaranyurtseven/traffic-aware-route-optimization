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
import yaml
from folium.plugins import Fullscreen, MiniMap

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data.preprocess import load_and_prepare_dataset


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

    m = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap (Standard)", show=True).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, HERE, Garmin, OpenStreetMap contributors",
        name="Clean Light Map (Esri Gray)",
        show=False,
    ).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, Maxar, Earthstar Geographics",
        name="Satellite Imagery (Esri)",
        show=False,
    ).add_to(m)

    Fullscreen(position="topleft").add_to(m)
    MiniMap(toggle_display=True, position="bottomleft").add_to(m)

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


def build_unified_dashboard(scenario_files: List[Tuple[str, Dict[str, Any]]], out_path: Path) -> None:
    """Create a sleek multi-scenario wrapper HTML embedding all 3 Folium maps with instant tabs."""
    tabs_html = []
    for idx, (fname, sc) in enumerate(scenario_files):
        active = "active" if idx == 0 else ""
        tabs_html.append(
            f'<button class="tab-btn {active}" onclick="switchMap(\'{fname}\', this)">'
            f'Scenario {idx+1}: {sc["title"]} '
            f'<span class="badge">-{sc["savings_vs_e01_pct"]:.1f}% Time</span></button>'
        )
    first_file = scenario_files[0][0]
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
      border-bottom: 1px solid #334155;
    }}
    .title {{ font-size: 16px; font-weight: 700; }}
    .subtitle {{ font-size: 11.5px; color: #cbd5e1; }}
    .tabs {{
      display: flex; gap: 8px; padding: 8px 18px; background: #1e293b; border-bottom: 1px solid #334155;
      flex-wrap: wrap;
    }}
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
  <div class="tabs">
    {''.join(tabs_html)}
  </div>
  <iframe id="mapFrame" src="{first_file}"></iframe>
  <script>
    function switchMap(src, btn) {{
      document.getElementById('mapFrame').src = src;
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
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

    scenarios_path = REPO_ROOT / "results" / "demo_scenarios.json"
    with open(scenarios_path, "r", encoding="utf-8") as f:
        scenarios = json.load(f)

    demo_dir = REPO_ROOT / "results" / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)

    lats = ds.meta["Latitude"].values
    lons = ds.meta["Longitude"].values
    fwys = ds.meta["Fwy"].values
    dirs = ds.meta["Dir"].astype(str).tolist()
    gamma = float(cfg["routing"]["elliptical_gamma"])

    scenario_files = []
    for idx, sc in enumerate(scenarios, 1):
        fname = f"scenario_{idx}_{sc['regime']}.html"
        m = build_scenario_map(sc, lats, lons, ds.sensor_ids, fwys, dirs, gamma=gamma)
        m.save(str(demo_dir / fname))
        scenario_files.append((fname, sc))
        print(f"[DEMO] Generated {demo_dir / fname}")

    dashboard_path = demo_dir / "interactive_route_demo.html"
    build_unified_dashboard(scenario_files, dashboard_path)
    print(f"[DEMO] Generated unified interactive dashboard: {dashboard_path}")


if __name__ == "__main__":
    main()
