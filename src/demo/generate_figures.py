"""
Generate publication-grade 300-DPI PNG and vector PDF figures directly from
`results/full_benchmark_results.json` and `results/demo_scenarios.json` for
the M4 Final Presentation and M5 Final Report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data.preprocess import load_and_prepare_dataset
from src.demo.generate_demo import compute_geodesic_ellipse_polygon

NAVY = "#0f2942"
BLUE = "#1d4ed8"
TEAL = "#0d9488"
AMBER = "#d97706"
RED = "#dc2626"
VIOLET = "#7c3aed"
SLATE = "#475569"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.8,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "legend.framealpha": 0.95,
    "figure.facecolor": "white",
})


def save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {stem}.png & {stem}.pdf")


def main() -> None:
    with open(REPO_ROOT / "configs" / "experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(REPO_ROOT / "results" / "full_benchmark_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)
    with open(REPO_ROOT / "results" / "demo_scenarios.json", "r", encoding="utf-8") as f:
        scenarios = json.load(f)

    ds = load_and_prepare_dataset(cfg, REPO_ROOT, save_cache=False)
    fig_dir = REPO_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    gamma_cfg = float(cfg["routing"]["elliptical_gamma"])

    # --- Fig 1: Real PeMS-BAY Diurnal Speed Profile ---
    diurnal = res["eda"]["diurnal_hourly_kmh"]
    hrs = diurnal["hours"]
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    ax.axvspan(7.5, 9.5, color=RED, alpha=0.10, label="Weekday AM Peak (07:30–09:30)")
    ax.axvspan(16.5, 19.0, color=AMBER, alpha=0.12, label="Weekday PM Peak (16:30–19:00)")
    ax.plot(hrs, diurnal["weekday_mean"], color=BLUE, marker="o", linewidth=2.2, markersize=4.5, label="Weekday Mean Speed")
    ax.plot(hrs, diurnal["weekend_mean"], color=TEAL, marker="s", linestyle="--", linewidth=2.0, markersize=4.0, label="Weekend Mean Speed")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Mean Network Speed (km/h)")
    ax.set_title("PeMS-BAY Diurnal Speed Profile (325 Silicon Valley Sensors, Train + Val)")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(-0.3, 23.3)
    ax.set_ylim(77.5, 111.5)
    ax.grid(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8.8, ncol=2, frameon=True)
    ac = res["eda"]["autocorrelations"]
    ax.text(
        0.50, 0.96,
        f"Temporal Autocorr: 5m = {ac['5min']:.3f}  |  15m = {ac['15min']:.3f}  |  30m = {ac['30min']:.3f}  |  60m = {ac['60min']:.3f}",
        transform=ax.transAxes, ha="center", va="top", fontsize=8.3, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    save_both(fig, fig_dir, "fig1_eda_diurnal")

    # --- Fig 2: Master Travel Time Savings & Accuracy-Efficiency Pareto ---
    mb = res["master_test_benchmark"]
    cids = ["E-02", "E-03", "E-04", "E-05", "E-06", "E-07", "E-07-exact"]
    clbls = ["E-02\nHist A*", "E-03\nLGBM", "E-04\nST-LGBM", "E-05\nSTGCN", "E-06\nBi-A*", "E-07\n(γ=1.40)", "E-07\n(Exact)"]
    savings = [mb[c]["savings_vs_e01_pct"] for c in cids]
    oracle_sav = mb["Oracle"]["savings_vs_e01_pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3))
    colors_bar = [SLATE, AMBER, BLUE, VIOLET, "#0284c7", "#14b8a6", TEAL]
    bars = ax1.bar(clbls, savings, color=colors_bar, edgecolor=NAVY, linewidth=0.8, width=0.60)
    ax1.axhline(oracle_sav, color=RED, linestyle="--", linewidth=1.4, label=f"True Time-Dependent Oracle ({oracle_sav:.2f}%)")
    for b, val in zip(bars, savings):
        ax1.text(b.get_x() + b.get_width() / 2.0, val + 0.35, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Realized Travel Time Savings vs. E-01 (%)")
    ax1.set_title("(a) Progressive End-to-End Travel Time Savings")
    ax1.set_ylim(0, oracle_sav * 1.28)
    ax1.tick_params(axis="x", labelsize=8.3)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", fontsize=8.4)

    # Panel (b): Pareto Frontier (Mean Nodes Expanded vs 15-min Speed MAE)
    groups = [
        (["E-01", "E-02"], "^", RED, "Baselines (Dijkstra / Hist A*)"),
        (["E-03", "E-04", "E-05"], "s", AMBER, "Unidirectional Dynamic A*"),
        (["E-06", "E-07", "E-07-exact"], "o", TEAL, "Bidirectional A* + Shock (Pareto Best)"),
    ]
    for gcids, mk, col, lbl in groups:
        gx = [mb[c]["nodes_mean"] for c in gcids]
        gy = [mb[c]["mae_mean"] for c in gcids]
        ax2.scatter(gx, gy, marker=mk, s=90, color=col, edgecolor=NAVY, linewidth=0.85, label=lbl, zorder=4)

    ann_cfg = {
        "E-01": ("E-01", (-12, -14)),
        "E-02": ("E-02", (8, 5)),
        "E-03": ("E-03", (10, 12)),
        "E-04": ("E-04", (12, 1)),
        "E-05": ("E-05", (10, -13)),
        "E-06": ("E-06", (-16, 22)),
        "E-07": ("E-07 (γ=1.40)", (-32, -20)),
        "E-07-exact": ("E-07 (Exact)", (10, 18)),
    }
    for c, (txt, offset) in ann_cfg.items():
        x, y = mb[c]["nodes_mean"], mb[c]["mae_mean"]
        weight = "bold" if "E-07" in c else "normal"
        col_txt = TEAL if "E-07" in c else NAVY
        ax2.annotate(
            txt, (x, y), xytext=offset, textcoords="offset points",
            fontsize=8.2, fontweight=weight, color=col_txt,
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7),
        )
    ax2.set_xlim(48, 160)
    ax2.set_ylim(1.2, 9.1)
    ax2.set_xlabel("Mean Search Nodes Expanded per Query (Lower is Faster)")
    ax2.set_ylabel("15-min Speed MAE (km/h, Lower is Better)")
    ax2.set_title("(b) Predictive Accuracy vs. Search Efficiency Pareto")
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=8.2)
    fig.tight_layout()
    save_both(fig, fig_dir, "fig2_master_savings_pareto")

    # --- Fig 3: Multi-Horizon Forecasting MAE & RMSE ---
    mh = res["multi_horizon_forecasting"]
    m_list = ["E-02", "E-03", "E-04", "E-05", "E-07"]
    m_labels = ["E-02 Hist Mean", "E-03 LGBM-Lag", "E-04 ST-LGBM", "E-05 STGCN", "E-07 STGCN+Shock"]
    m_cols = [RED, AMBER, BLUE, VIOLET, TEAL]
    horizons_lbl = ["5min", "15min", "30min"]
    x_pos = np.arange(len(horizons_lbl))
    w = 0.155

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))
    for i, (cid, lbl, col) in enumerate(zip(m_list, m_labels, m_cols)):
        maes = [mh[cid][h]["mae_mean"] for h in horizons_lbl]
        rmses = [mh[cid][h]["rmse_mean"] for h in horizons_lbl]
        offset = (i - 2) * w
        b1 = ax1.bar(x_pos + offset, maes, width=w, color=col, edgecolor=NAVY, linewidth=0.5, label=lbl)
        b2 = ax2.bar(x_pos + offset, rmses, width=w, color=col, edgecolor=NAVY, linewidth=0.5, label=lbl)
        for rect, v in zip(b1, maes):
            ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
        for rect, v in zip(b2, rmses):
            ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["5-min Horizon", "15-min Horizon", "30-min Horizon"])
    ax1.set_ylabel("MAE (km/h)")
    ax1.set_title("(a) Multi-Horizon Speed Forecasting MAE (Test Set)")
    ax1.set_ylim(0, 5.45)
    ax1.grid(True, axis="y")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["5-min Horizon", "15-min Horizon", "30-min Horizon"])
    ax2.set_ylabel("RMSE (km/h)")
    ax2.set_title("(b) Multi-Horizon Speed Forecasting RMSE (Test Set)")
    ax2.set_ylim(0, 10.6)
    ax2.grid(True, axis="y")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=5, fontsize=8.4, frameon=True)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save_both(fig, fig_dir, "fig3_multi_horizon_forecast")

    # --- Fig 4: Regime-Stratified Error & Multi-Agent Spillover Fairness ---
    ra = res["regime_error_analysis"]
    regimes = ["off_peak", "recurrent_peak", "non_recurrent_shock"]
    reg_labels = ["Off-Peak", "Recurrent Peak", "Non-Recurrent Shock"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))

    xr = np.arange(len(regimes))
    wr = 0.19
    for i, (cid, lbl, col) in enumerate([("E-02", "E-02 Hist", RED), ("E-04", "E-04 ST-LGBM", AMBER), ("E-05", "E-05 STGCN", BLUE), ("E-07", "E-07 Full", TEAL)]):
        vals = [ra[r]["models"][cid]["mae"] for r in regimes]
        bars = ax1.bar(xr + (i - 1.5) * wr, vals, width=wr, color=col, edgecolor=NAVY, linewidth=0.6, label=lbl)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax1.set_xticks(xr)
    ax1.set_xticklabels(reg_labels)
    ax1.set_ylabel("15-min Speed MAE (km/h)")
    ax1.set_title("(a) Regime-Stratified Forecast Error Analysis")
    ax1.set_ylim(0, max(ra[r]["models"]["E-02"]["mae"] for r in regimes) * 1.24)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", fontsize=8.2)

    mf = res["multi_agent_spillover_fairness"]
    modes = ["Static\n(E-01)", "Greedy Dynamic\n(E-07)", "Coordinated Disp.\n(E-07 + Mitigation)"]
    ginis = [mf["static_e01"]["edge_load_gini"], mf["greedy_dynamic_e07"]["edge_load_gini"], mf["coordinated_dispersion_e07"]["edge_load_gini"]]
    max_loads = [mf["static_e01"]["max_single_edge_load"], mf["greedy_dynamic_e07"]["max_single_edge_load"], mf["coordinated_dispersion_e07"]["max_single_edge_load"]]
    xm = np.arange(len(modes))
    ax2_r = ax2.twinx()
    b_g = ax2.bar(xm - 0.17, ginis, width=0.32, color=BLUE, edgecolor=NAVY, alpha=0.85, label="Edge-Load Gini Index")
    b_m = ax2_r.bar(xm + 0.17, max_loads, width=0.32, color=AMBER, edgecolor=NAVY, alpha=0.85, label="Peak Single-Edge Load (veh)")
    for b, v in zip(b_g, ginis):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2, color=NAVY, fontweight="bold")
    for b, v in zip(b_m, max_loads):
        ax2_r.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v}", ha="center", va="bottom", fontsize=8.2, color="#92400e", fontweight="bold")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(modes, fontsize=8.8)
    ax2.set_ylabel("Edge-Load Gini Index (Lower = Fairer)", color=BLUE)
    ax2_r.set_ylabel("Max Single-Edge Vehicle Load", color=AMBER)
    ax2.set_ylim(0, max(ginis) * 1.35)
    ax2_r.set_ylim(0, max(max_loads) * 1.35)
    ax2.set_title("(b) 50-Vehicle Spillover & Fairness Mitigation")
    ax2.grid(True, axis="y")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0)
    fig.tight_layout()
    save_both(fig, fig_dir, "fig4_regime_and_bias")

    # --- Fig 5: Distance-Tier Node Scaling & Elliptical Gamma Ablation ---
    ts = res["distance_tier_scaling"]
    ga = res["elliptical_gamma_ablation"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))

    tiers = ["short", "medium", "long"]
    t_lbls = ["Short (<5 km)", "Medium (5–12 km)", "Long (>12 km)"]
    xt = np.arange(len(tiers))
    wt = 0.25
    for i, (key, lbl, col) in enumerate([("e01_nodes", "E-01 Dijkstra", RED), ("e05_nodes", "E-05 Unidir A*", AMBER), ("e07_nodes", f"E-07 Bi-A* (γ={gamma_cfg:.2f})", TEAL)]):
        vals = [ts[t][key] for t in tiers]
        bars = ax1.bar(xt + (i - 1) * wt, vals, width=wt, color=col, edgecolor=NAVY, linewidth=0.6, label=lbl)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 3.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(xt)
    ax1.set_xticklabels(t_lbls)
    ax1.set_ylabel("Mean Nodes Expanded")
    ax1.set_title("(a) Search-Space Scaling Across Trip Distance Tiers")
    ax1.set_ylim(0, max(ts[t]["e01_nodes"] for t in tiers) * 1.22)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", fontsize=8.3)

    g_keys = list(ga.keys())
    g_lbls = ["Unpruned\n(Exact Bi-A*)" if ga[k]["gamma"] is None else f"γ = {ga[k]['gamma']:.2f}" for k in g_keys]
    g_nodes = [ga[k]["mean_nodes"] for k in g_keys]
    g_opt = [ga[k]["within_1pct_opt_pct"] for k in g_keys]
    xg = np.arange(len(g_keys))
    ax2_r = ax2.twinx()
    ax2.bar(xg, g_nodes, width=0.44, color="#93c5fd", edgecolor=BLUE, linewidth=1.0, label="Mean Nodes Expanded", zorder=2)
    ax2_r.plot(xg, g_opt, color=TEAL, marker="o", linewidth=2.5, markersize=7.0, label="Within 1% Exact Optimality (%)", zorder=5)
    for x, n_v, o_v in zip(xg, g_nodes, g_opt):
        ax2.text(x, n_v * 0.50, f"{n_v:.1f}\nnodes", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY, zorder=3)
        ax2_r.text(
            x, o_v + 1.1, f"{o_v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=TEAL, zorder=6,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=TEAL, alpha=0.95),
        )
    ax2.set_xticks(xg)
    ax2.set_xticklabels(g_lbls, fontsize=8.6)
    ax2.set_ylabel("Mean Nodes Expanded", color=BLUE)
    ax2_r.set_ylabel("Near-Exact Optimality Retention (%)", color=TEAL)
    ax2.set_ylim(0, max(g_nodes) * 1.42)
    ax2_r.set_ylim(82, 105.5)
    ax2.set_title("(b) Elliptical Pruning Slack (γ) Ablation")
    ax2.grid(True, axis="y")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8.0)
    fig.tight_layout()
    save_both(fig, fig_dir, "fig5_tier_and_gamma_ablation")

    # --- Fig 6: Static High-DPI Silicon Valley Route Comparison Map (Scenario 1) ---
    if scenarios:
        sc = scenarios[0]
        lats = ds.meta["Latitude"].values
        lons = ds.meta["Longitude"].values
        spds = np.array(sc["true_speeds_snapshot_kmh"])

        fig, ax = plt.subplots(figsize=(8.0, 5.5))
        scat = ax.scatter(lons, lats, c=spds, cmap="RdYlGn", vmin=20, vmax=110, s=28, alpha=0.80, edgecolors="#334155", linewidths=0.3, zorder=2)
        cbar = plt.colorbar(scat, ax=ax, shrink=0.84, pad=0.02)
        cbar.set_label("Observed PeMS-BAY Speed (km/h)", fontsize=9.2)

        o, d = sc["origin"], sc["destination"]
        ell = compute_geodesic_ellipse_polygon(o["lat"], o["lon"], d["lat"], d["lon"], gamma=gamma_cfg)
        if ell:
            el_lats, el_lons = zip(*ell)
            ax.fill(el_lons, el_lats, color=TEAL, alpha=0.08, zorder=1)
            ax.plot(el_lons, el_lats, color=TEAL, linestyle=":", linewidth=1.4, label=f"Elliptical Pruning Region (γ={gamma_cfg:.2f})", zorder=3)

        p1 = sc["e01_static_dijkstra"]["path"]
        p2 = sc["e02_hist_astar"]["path"]
        p7 = sc["e07_stgcn_shock_biastar"]["path"]
        ax.plot(lons[p1], lats[p1], color=RED, linestyle="--", linewidth=2.6, label=f"E-01 Static Dijkstra ({sc['e01_static_dijkstra']['realized_sec']:.0f}s, {sc['e01_static_dijkstra']['nodes_expanded']} nodes)", zorder=4)
        ax.plot(lons[p2], lats[p2], color=AMBER, linestyle="-.", linewidth=2.2, label=f"E-02 Hist Mean A* ({sc['e02_hist_astar']['realized_sec']:.0f}s, {sc['e02_hist_astar']['nodes_expanded']} nodes)", zorder=5)
        ax.plot(lons[p7], lats[p7], color=TEAL, linestyle="-", linewidth=3.1, label=f"E-07 Proposed ({sc['e07_stgcn_shock_biastar']['realized_sec']:.0f}s, -{sc['savings_vs_e01_pct']:.1f}%, {sc['e07_stgcn_shock_biastar']['nodes_expanded']} nodes)", zorder=6)

        ax.scatter([o["lon"]], [o["lat"]], marker="^", s=135, color=BLUE, edgecolors="white", linewidths=1.2, zorder=7, label=f"Origin: Fwy {o['fwy']}-{o['dir']} (Sensor {o['sensor_id']})")
        ax.scatter([d["lon"]], [d["lat"]], marker="*", s=190, color=NAVY, edgecolors="white", linewidths=1.0, zorder=7, label=f"Destination: Fwy {d['fwy']}-{d['dir']} (Sensor {d['sensor_id']})")

        ax.set_xlabel("Longitude (°W)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_title(f"Real Silicon Valley Test Route: {sc['title']} ({sc['timestamp']})")
        ax.grid(True, alpha=0.5)
        ax.legend(loc="lower left", fontsize=7.8, ncol=1)
        save_both(fig, fig_dir, "fig6_bay_area_routes_static")


if __name__ == "__main__":
    main()
