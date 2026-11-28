# Coarse-Map Route Geometry and Corruption

Standalone reference Python implementation of the world-frame coarse-map noise and route geometry primitives used in closed-loop evaluation of driving policies under consumer GPS and OpenStreetMap (OSM) drift.

## Evidence Grades

- **Measured (simulation):** world-frame GPS lag, road-normal lateral drift (`2.1 m` median / `4.8 m` p90), and road-anchored heading jitter (`17 deg` std) were verified on a 60-scene single-camera closed-loop AlpaSim benchmark.
- **Derived:** coordinate transforms, quantile bijection fitting, and local-arc turn classification are verified by deterministic unit tests.

## Coordinate Convention

All rig-frame polylines use ISO 8855 coordinates: `+x` forward, `+y` left, `+z` up, in meters.

## Key Primitives (`route_adapter/route_geometry.py`)

- `ego_to_world`, `world_to_ego`: exact 2D rigid transforms between rig and world frames.
- `apply_kinematic_gps_lag`: projects a rig-frame route into the stale GPS pose `P(t - lag_s)` under constant `(v_ego, yaw_rate)` motion, shifting upcoming turns `+v * lag_s` later along track rather than absorbing lag via ego-origin buffering.
- `CoarseMapRouteCorruptor`: deterministic per-scene Ornstein-Uhlenbeck plus static bias corruption across five modes (`clean`, `none`, `osm_lat_only`, `coarse_drift`, `coarse_wrong_turn`) using local road left-normals and near-anchor heading pivots.
- `is_genuine_turn_sample`: classifies genuine urban/suburban turn approaches by local unwrapped heading change (`>= 18 deg` over any `<= 60 m` arc) or low-speed short-range excursion, avoiding false positives on gentle high-speed highway sweeps.

## Running the Tests

```bash
uv run --with numpy --with pytest pytest public/route-adapter/tests
```
