"""Unit tests for coarse-map route geometry, lag, corruption, and turn classification."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from route_adapter.route_geometry import (
    CoarseMapRouteCorruptor,
    CoarseRouteCorruptionConfig,
    apply_kinematic_gps_lag,
    ego_to_world,
    is_genuine_turn_sample,
    world_to_ego,
)


def test_ego_world_roundtrip_is_exact() -> None:
    pts = np.array([[10.0, 1.5], [25.0, -3.2], [50.0, 12.0]], dtype=np.float64)
    world = ego_to_world(pts, ego_x=123.4, ego_y=-56.7, ego_yaw=0.83)
    back = world_to_ego(world, ego_x=123.4, ego_y=-56.7, ego_yaw=0.83)
    np.testing.assert_allclose(back, pts, atol=1e-10)


def test_kinematic_stale_gps_lag_shifts_upcoming_turn_ahead() -> None:
    # Straight approach for 30 m, then 90-degree left turn.
    pts = np.vstack(
        [
            np.column_stack((np.linspace(0.0, 30.0, 16), np.zeros(16))),
            np.column_stack((np.full(15, 30.0), np.linspace(2.0, 30.0, 15))),
        ]
    )
    lagged = apply_kinematic_gps_lag(pts, v_ego_mps=15.0, yaw_rate_rps=0.0, lag_s=0.6)
    # Turn corner originally at x=30 m shifts to x=39 m (+v * lag_s = +9.0 m).
    corner_idx = 15
    assert abs(float(lagged[corner_idx, 0]) - 39.0) < 1e-6
    assert abs(float(lagged[corner_idx, 1])) < 1e-6


def test_world_lag_stale_pose_vs_current_frame_reprojection() -> None:
    cfg = CoarseRouteCorruptionConfig(
        mode="coarse_drift",
        seed=7,
        lateral_median_m=0.0,
        lateral_p90_m=0.0,
        heading_std_deg=0.0,
        lag_s=0.6,
    )
    c_stale = CoarseMapRouteCorruptor("scene_a", cfg)
    c_curr = CoarseMapRouteCorruptor("scene_a", cfg)
    world_road = np.column_stack((np.linspace(0.0, 200.0, 201), np.zeros(201)))

    # Ego moves at 10 m/s along +x for 1.0 s (10 ticks at 10 Hz).
    out_stale = np.zeros((0, 2))
    out_curr = np.zeros((0, 2))
    for k in range(11):
        ts = k * 100_000
        ex = k * 1.0
        # Incoming rig route spans [x_ego, x_ego + 80 m] in world coordinates.
        mask = (world_road[:, 0] >= ex) & (world_road[:, 0] <= ex + 80.0)
        rig_route = world_to_ego(world_road[mask], ex, 0.0, 0.0)
        out_stale = c_stale.apply(rig_route, ts, ego_pose_xy_yaw=(ex, 0.0, 0.0), return_in_current_frame=False)
        out_curr = c_curr.apply(rig_route, ts, ego_pose_xy_yaw=(ex, 0.0, 0.0), return_in_current_frame=True)

    # Stale-pose projection puts the current near vertex (x_w=10) at +6 m ahead of the stale pose (x_w=4).
    assert abs(float(out_stale[0, 0]) - 6.0) < 1e-6
    # Current-frame re-projection truncates the far horizon by 6 m (80 -> 74 m) without shifting geometry.
    assert abs(float(out_curr[-1, 0]) - 74.0) < 1e-6


def test_lateral_drift_quantiles_match_configured_median_and_p90() -> None:
    cfg = CoarseRouteCorruptionConfig(
        mode="osm_lat_only",
        seed=0,
        lateral_median_m=2.1,
        lateral_p90_m=4.8,
        osm_heading_std_deg=0.0,
        lag_s=0.0,
    )
    straight = np.column_stack((np.linspace(15.0, 80.0, 14), np.zeros(14)))
    offsets = []
    for i in range(600):
        corr = CoarseMapRouteCorruptor(f"scene_{i}", cfg)
        out = corr.apply(straight, timestamp_us=0)
        offsets.append(abs(float(out[0, 1])))
    arr = np.asarray(offsets, dtype=np.float64)
    assert abs(float(np.median(arr)) - 2.1) < 0.25
    assert abs(float(np.percentile(arr, 90)) - 4.8) < 0.45


def test_is_genuine_turn_rejects_gentle_highway_sweep_and_catches_urban_turn() -> None:
    # 30 m/s gentle highway sweep (R = 800 m over 10 s -> 300 m arc, ~21 deg total, only ~4.3 deg per 60 m).
    t = np.array([10.0 * ((i / 32.0) ** 2) for i in range(33)], dtype=np.float64)
    s = 30.0 * t
    r_hwy = 800.0
    ang = s / r_hwy
    hwy_xy = np.column_stack((r_hwy * np.sin(ang), r_hwy * (1.0 - np.cos(ang))))
    assert float(np.max(np.abs(hwy_xy[:, 1]))) > 50.0  # naive |y| >= 4.5 m falsely flags this
    assert is_genuine_turn_sample(hwy_xy) is False

    # 8 m/s urban 90-degree left turn starting 15 m ahead.
    s_urb = 8.0 * t
    x_u = np.minimum(s_urb, 15.0)
    y_u = np.maximum(0.0, s_urb - 15.0)
    urb_xy = np.column_stack((x_u, y_u))
    assert is_genuine_turn_sample(urb_xy) is True
