# Coarse-Map Route Geometry and Zero-Leak Odd-Even FiLM Adapter

Standalone reference Python and PyTorch implementations of the coarse-map route geometry, drift simulation, causal route memory, and zero-leak Odd-Even FiLM SE(2) route adapter primitives developed for frozen end-to-end driving policies.

## Evidence Grades

- **Measured (simulation):** world-frame GPS lag, road-normal lateral drift (`2.1 m` median / `4.8 m` p90), and road-anchored heading jitter (`17 deg` std) were verified on a 60-scene single-camera closed-loop AlpaSim benchmark. Rigid-aligned `CausalRouteMemory` plus exact SE(2) cold-start back-extension lifted 40-scene drifted performance from `0.7279` to `0.7779` (`+0.0500`, 2 wins / 0 losses) with zero retraining.
- **Measured (offline canary and neutralization checks):** the 823,941-parameter `OddEvenFiLMRouteAdapter` cleared all 6 of 6 blocking offline canary gates after 8 epochs on an 86,185-frame North American corpus and showed an identical `+0.35 m` batch-mean vision neutralization delta on training and unseen validation splits. Closed-loop 60-scene AlpaSim evaluation and 147-scene untouched validation are not yet finished.
- **Derived:** SE(2) equivariance, osculating-circle accuracy (`< 0.03 m`), bit-exact `0.00e+00` zero-leak on agreed curves, odd/even symmetry, and `none`-mode gradient isolation are proven directly by deterministic unit tests.

## Coordinate Convention

All rig-frame polylines and trajectories use ISO 8855 coordinates: `+x` forward, `+y` left, `+z` up, in meters.

## Modules

### `route_adapter/route_geometry.py`

- `ego_to_world`, `world_to_ego`: exact 2D rigid transforms between rig and world frames.
- `apply_kinematic_gps_lag`: projects a rig-frame route into the stale GPS pose `P(t - lag_s)` under constant `(v_ego, yaw_rate)` motion, shifting upcoming turns `+v * lag_s` later along track.
- `CoarseMapRouteCorruptor`: deterministic per-scene Ornstein-Uhlenbeck plus static bias corruption across five modes (`clean`, `none`, `osm_lat_only`, `coarse_drift`, `coarse_wrong_turn`) using local road left-normals and near-anchor heading pivots.
- `extract_coarse_route_5pt`: samples 5 lookahead waypoints at `(15, 30, 45, 60, 80) m` with SE(2)-equivariant osculating-circle, L-corner, and kink-safe tangent cold-start back-extension (eliminating synthetic 7.7 to 33.8 deg S-curve kinks when incoming routes start 42 to 94 m ahead).
- `CausalRouteMemory`: stateful, parameter-free world-frame route buffer (`-6..+72 m`) with matched-overlap-chord rigid SE(2) prefix alignment and automatic reroute reset.
- `is_genuine_turn_sample`: local-arc unwrapped heading classifier (`>= 18 deg` over any `<= 60 m` arc) that rejects gentle high-speed highway sweeps.

### `route_adapter/odd_even_adapter.py`

- `extract_zero_leak_disagree_17`: rank-1 17-dim sign-monotone SE(2) disagreement representation strictly between `route` and a single reference (`base_plan` or `base_action` rollout) with zero standalone `r_bend` or `chord_y` in odd channels, sealing the `r_bend - bend_diff = +b_bend` algebraic nullspace leak to `0.00e+00`.
- `OddEvenFiLMRouteAdapter` (`RouteAdapterConfig`, `AdapterOutput`): ~824k-parameter adapter combining a shielded pure-visual decoder (zero-slot temporal LayerNorm guard and split road-geometry/dynamic scene scaling), strictly separate plan and action disagreement bottlenecks, bounded multiplicative FiLM (`gamma in [0.5, 1.5]`), exact Odd-Even residual symmetry, an asymmetric bilinear visual-affordance gate, batch-rolled vision-swap regularization, and a decoupled low-speed standstill launch head.
- `limit_decel`, `action_to_trajectory`, `rollout_action_xy_torch`: exact NumPy and differentiable PyTorch trajectory rollout parity helpers.

## Running the Tests

```bash
uv run --with numpy --with torch --with pytest pytest public/route-adapter/tests
```
