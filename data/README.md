# Dataset Sources & Licenses

## 1. Caltrans PeMS-BAY Traffic Speed Benchmark
- **Source:** California Department of Transportation (Caltrans) Performance Measurement System (PeMS), curated by Li et al. (2018) *DCRNN* (ICLR 2018) and archived on Zenodo (`DOI: 10.5281/zenodo.4263971`).
- **Scope:** 325 loop detectors across 8 San Francisco Bay Area / Silicon Valley freeways (SR-85, US-101, SR-87, I-280, I-880, I-680, SR-237, SR-17), 5-minute intervals from January 1, 2017 to June 30, 2017 (52,116 time steps; 16,937,700 sensor-time readings).
- **Files:** `pems-bay.h5`, `pems-bay-meta.h5`, `adj_mx_bay.pkl`.
- **License & Privacy:** Public-domain California state public-sector aggregated traffic sensor data; contains zero personally identifiable information (PII), vehicle plates, or individual GPS trajectories.

## 2. OpenStreetMap (OSM) Map Tiles & Spatial Context
- **Source:** OpenStreetMap contributors (rendered via Folium / Leaflet for interactive route visualization).
- **License:** Open Database License (ODbL 1.0) / CC-BY-SA 2.0 for map tiles.
