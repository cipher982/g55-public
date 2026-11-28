"""Standalone coarse-map route geometry, world-frame lag, and corruption primitives.

Coordinate convention: ISO 8855 vehicle rig frame (+x forward, +y left, +z up).

This module isolates two geometric bugs caught while stressing route-conditioned
driving policies under consumer-grade GPS and OpenStreetMap (OSM) drift:

1. World-frame lag (`0.6 s` default): buffering an ego-relative polyline makes lag a
   silent no-op on straight roads and corrupts headings in turns. Instead, incoming
   routes are converted into world coordinates using `(ego_x, ego_y, ego_yaw)` (or
   back-projected kinematically when only speed and yaw rate are available). Projecting
   into the stale pose `P(t - lag)` produces a genuine `+v * lag` longitudinal turn-onset
   delay; re-projecting the buffered world route from `t - lag` into the current pose
   `P(t)` models far-end horizon reveal delay without shifting road geometry.
2. Road-normal lateral drift and road-anchored heading jitter: shifting waypoints along
   local road left-normals and pivoting heading error around the route's near anchor
   preserves the target lateral error quantiles (default 2.1 m median, 4.8 m p90) rather
   than amplifying them through a 40 m ego-origin lever arm.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math
from typing import Sequence

import numpy as np

ROUTE_LOOKAHEADS_M: tuple[float, ...] = (15.0, 30.0, 45.0, 60.0, 80.0)
NUM_ROUTE_PTS: int = len(ROUTE_LOOKAHEADS_M)

_T_IDXS_33 = np.array([10.0 * ((i / 32.0) ** 2) for i in range(33)], dtype=np.float64)
_PUBLIC_HORIZONS_8 = np.array([0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0], dtype=np.float64)

VALID_CORRUPTION_MODES: tuple[str, ...] = (
    "clean",
    "none",
    "osm_lat_only",
    "coarse_drift",
    "coarse_wrong_turn",
)

# Standard normal quantiles for |Z|, Z ~ N(0, 1).
_NORM_ABS_Q50 = 0.6744897501960817
_NORM_ABS_Q90 = 1.6448536269514722
_GAUSS_P90_OVER_MED = _NORM_ABS_Q90 / _NORM_ABS_Q50


# ---------------------------------------------------------------------------
# Rigid 2D Frame Transforms & Polyline Geometry Helpers
# ---------------------------------------------------------------------------


def ego_to_world(pts_rig_xy: np.ndarray, ego_x: float, ego_y: float, ego_yaw: float) -> np.ndarray:
    """Transform `(N, 2)` ISO rig-frame points (+x fwd, +y left) into world `(x, y)`."""
    arr = np.asarray(pts_rig_xy, dtype=np.float64)
    pts = arr.reshape(-1, 2) if arr.size else np.zeros((0, 2), dtype=np.float64)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    c, s = math.cos(float(ego_yaw)), math.sin(float(ego_yaw))
    wx = float(ego_x) + c * pts[:, 0] - s * pts[:, 1]
    wy = float(ego_y) + s * pts[:, 0] + c * pts[:, 1]
    return np.column_stack((wx, wy))


def world_to_ego(pts_world_xy: np.ndarray, ego_x: float, ego_y: float, ego_yaw: float) -> np.ndarray:
    """Transform `(N, 2)` world `(x, y)` points into ISO rig frame (+x fwd, +y left)."""
    arr = np.asarray(pts_world_xy, dtype=np.float64)
    pts = arr.reshape(-1, 2) if arr.size else np.zeros((0, 2), dtype=np.float64)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    dx = pts[:, 0] - float(ego_x)
    dy = pts[:, 1] - float(ego_y)
    c, s = math.cos(float(ego_yaw)), math.sin(float(ego_yaw))
    return np.column_stack((c * dx + s * dy, -s * dx + c * dy))


def apply_kinematic_gps_lag(
    pts_rig_xy: np.ndarray,
    v_ego_mps: float,
    yaw_rate_rps: float,
    lag_s: float,
) -> np.ndarray:
    """Apply stale-GPS pose lag `P(t - lag_s)` under constant `(v_ego, yaw_rate)` motion.

    A consumer GPS receiver lagged by `lag_s` estimates ego at the past pose
    `P(t - lag_s)` behind the current vehicle. Expressing the physical road in that
    stale pose shifts upcoming turns `+v * lag_s` further ahead in rig frame.
    """
    arr = np.asarray(pts_rig_xy, dtype=np.float64)
    pts = arr.reshape(-1, 2) if arr.size else np.zeros((0, 2), dtype=np.float64)
    if len(pts) == 0 or float(lag_s) <= 1e-6:
        return pts.copy()
    v = max(0.0, float(v_ego_mps))
    omega = float(yaw_rate_rps)
    dt = float(lag_s)
    if abs(omega) < 1e-4:
        px_past, py_past, pyaw_past = -v * dt, 0.0, 0.0
    else:
        theta = omega * dt
        radius = v / omega
        px_past = -radius * math.sin(theta)
        py_past = radius * (1.0 - math.cos(theta))
        pyaw_past = -theta
    return world_to_ego(pts, px_past, py_past, pyaw_past)


def compute_polyline_tangents_and_normals(pts_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit forward tangents and ISO left-normals `(-ty, tx)` for `(N, 2)` points."""
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    if n == 1:
        norm = math.hypot(float(pts[0, 0]), float(pts[0, 1]))
        t0 = (pts[0] / norm) if norm > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)
        tangents = t0.reshape(1, 2)
    else:
        diffs = np.empty_like(pts)
        diffs[0] = pts[1] - pts[0]
        diffs[-1] = pts[-1] - pts[-2]
        if n > 2:
            diffs[1:-1] = pts[2:] - pts[:-2]
        norms = np.hypot(diffs[:, 0], diffs[:, 1])
        tangents = np.where(
            norms[:, None] > 1e-6,
            diffs / np.maximum(norms[:, None], 1e-6),
            np.array([[1.0, 0.0]], dtype=np.float64),
        )
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    return tangents, normals


def _rotate_about_point(pts: np.ndarray, angle_rad: float, pivot: np.ndarray) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return (pts - pivot[None, :]) @ rot.T + pivot[None, :]


def route_curvature_info(route_xy: np.ndarray) -> tuple[float, float]:
    """Return `(max_turn_deg, signed_bearing_deg)` for a rig-frame route polyline."""
    arr = np.asarray(route_xy, dtype=np.float64)
    pts = arr.reshape(-1, 2) if arr.size else np.zeros((0, 2), dtype=np.float64)
    if len(pts) == 0:
        return 0.0, 0.0
    far_pt = pts[-1]
    bearing_deg = math.degrees(math.atan2(float(far_pt[1]), max(float(far_pt[0]), 1e-3)))
    bend_deg = 0.0
    if len(pts) >= 3:
        v0 = pts[min(2, len(pts) - 1)] - pts[0]
        v1 = pts[-1] - pts[max(0, len(pts) - 3)]
        n0 = math.hypot(float(v0[0]), float(v0[1]))
        n1 = math.hypot(float(v1[0]), float(v1[1]))
        if n0 > 0.5 and n1 > 0.5:
            a0 = math.atan2(float(v0[1]), float(v0[0]))
            a1 = math.atan2(float(v1[1]), float(v1[0]))
            diff = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
            bend_deg = abs(math.degrees(diff))
            if abs(bearing_deg) < 1e-3:
                bearing_deg = math.degrees(diff)
    return max(abs(bearing_deg), bend_deg), bearing_deg


# ---------------------------------------------------------------------------
# Local-Arc Genuine Turn Detection (Rejects Gentle Highway Sweeps)
# ---------------------------------------------------------------------------


def _subdivide_polyline(pts: np.ndarray, max_seg_m: float = 5.0) -> np.ndarray:
    if len(pts) < 2 or max_seg_m <= 0.0:
        return pts
    out: list[np.ndarray] = [pts[0:1]]
    for k in range(len(pts) - 1):
        p0, p1 = pts[k], pts[k + 1]
        seg_len = math.hypot(float(p1[0] - p0[0]), float(p1[1] - p0[1]))
        if seg_len > max_seg_m:
            n_sub = max(2, int(math.ceil(seg_len / max_seg_m)))
            u = np.linspace(0.0, 1.0, n_sub + 1, dtype=np.float64)[1:]
            out.append(p0[None, :] + u[:, None] * (p1 - p0)[None, :])
        else:
            out.append(p1[None, :])
    return np.vstack(out)


def _decimate_polyline(pts: np.ndarray, min_step_m: float = 1.5) -> np.ndarray:
    if len(pts) <= 2 or min_step_m <= 0.0:
        return pts
    kept = [pts[0]]
    for k in range(1, len(pts) - 1):
        if math.hypot(float(pts[k, 0] - kept[-1][0]), float(pts[k, 1] - kept[-1][1])) >= min_step_m:
            kept.append(pts[k])
    if math.hypot(float(pts[-1, 0] - kept[-1][0]), float(pts[-1, 1] - kept[-1][1])) > 1e-4:
        kept.append(pts[-1])
    return np.asarray(kept, dtype=np.float64)


def _max_local_heading_change_deg(
    pts_xy: np.ndarray,
    *,
    max_arc_m: float = 60.0,
    max_horizon_arc_m: float = 90.0,
    anchor_ego_heading: bool = True,
) -> float:
    """Maximum integrated unwrapped heading change (deg) over any `<= max_arc_m` arc window."""
    arr = np.asarray(pts_xy, dtype=np.float64)
    pts = arr.reshape(-1, 2) if arr.size else np.zeros((0, 2), dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 2:
        return 0.0

    segs0 = np.diff(pts, axis=0)
    lens0 = np.hypot(segs0[:, 0], segs0[:, 1])
    pts = pts[np.concatenate(([True], lens0 > 1e-4))]
    if len(pts) < 2:
        return 0.0
    if float(np.sum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))) < 2.0:
        return 0.0

    sub = _decimate_polyline(_subdivide_polyline(pts, max_seg_m=5.0), min_step_m=1.5)
    if len(sub) < 2:
        return 0.0
    segs = np.diff(sub, axis=0)
    seg_lens = np.hypot(segs[:, 0], segs[:, 1])
    valid_seg = seg_lens > 1e-4
    if not np.any(valid_seg):
        return 0.0
    segs = segs[valid_seg]
    seg_lens = seg_lens[valid_seg]
    seg_angles = np.arctan2(segs[:, 1], segs[:, 0])

    d0 = math.hypot(float(sub[0, 0]), float(sub[0, 1]))
    s_offset = d0 if (float(sub[0, 0]) > 0.0 and d0 > 1.0) else 0.0
    s_end = s_offset + np.cumsum(seg_lens)

    if anchor_ego_heading and float(sub[0, 0]) >= -1.0:
        s_nodes = np.concatenate(([0.0], s_end))
        a_nodes = np.concatenate(([0.0], seg_angles))
    else:
        s_nodes = s_end
        a_nodes = seg_angles

    a_unwrapped = np.unwrap(a_nodes)
    if max_horizon_arc_m > 0.0:
        keep_mask = s_nodes <= float(max_horizon_arc_m)
        if np.any(keep_mask) and int(np.sum(keep_mask)) < len(s_nodes):
            first_over = int(np.argmax(~keep_mask))
            keep_mask[first_over] = True
        if int(np.sum(keep_mask)) >= 2:
            s_nodes = s_nodes[keep_mask]
            a_unwrapped = a_unwrapped[keep_mask]

    n_nodes = len(s_nodes)
    if n_nodes < 2:
        return 0.0

    max_delta_rad = 0.0
    for i in range(n_nodes - 1):
        si = float(s_nodes[i])
        ai = float(a_unwrapped[i])
        for j in range(i + 1, n_nodes):
            if float(s_nodes[j]) - si > float(max_arc_m) + 1e-6:
                break
            d = abs(float(a_unwrapped[j]) - ai)
            if d > max_delta_rad:
                max_delta_rad = d
    return math.degrees(max_delta_rad)


def _max_abs_y_within_arc(pts_xy: np.ndarray, max_arc_m: float = 35.0) -> float:
    arr = np.asarray(pts_xy, dtype=np.float64)
    pts = arr.reshape(-1, 2) if arr.size else np.zeros((0, 2), dtype=np.float64)
    if len(pts) == 0:
        return 0.0
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) == 0:
        return 0.0
    d0 = math.hypot(float(pts[0, 0]), float(pts[0, 1]))
    if d0 > 0.25 and float(pts[0, 0]) >= 0.0:
        pts = np.vstack((np.zeros((1, 2), dtype=np.float64), pts))
    if len(pts) < 2:
        return abs(float(pts[0, 1])) if d0 <= max_arc_m else 0.0
    segs = np.diff(pts, axis=0)
    cum_s = np.concatenate(([0.0], np.cumsum(np.hypot(segs[:, 0], segs[:, 1]))))
    within = cum_s <= float(max_arc_m) + 1e-6
    vals = [float(np.max(np.abs(pts[within, 1])))] if np.any(within) else [0.0]
    if float(cum_s[-1]) > float(max_arc_m):
        vals.append(abs(float(np.interp(float(max_arc_m), cum_s, pts[:, 1]))))
    return max(vals)


def _estimate_ego_speed_mps(
    raw_plan_xy: np.ndarray,
    expert_plan_valid: np.ndarray | None = None,
) -> float | None:
    arr = np.asarray(raw_plan_xy, dtype=np.float64)
    raw = arr.reshape(-1, 2) if arr.size else np.zeros((0, 2), dtype=np.float64)
    n = len(raw)
    if n == 0:
        return None
    if expert_plan_valid is not None:
        mask = np.asarray(expert_plan_valid, dtype=bool).reshape(-1)
        if len(mask) != n:
            return None
    else:
        mask = np.all(np.isfinite(raw), axis=1)

    if n == 33:
        valid_idx = np.flatnonzero(mask & np.all(np.isfinite(raw), axis=1))
        if len(valid_idx) < 2:
            return None
        xy = raw[valid_idx]
        t_v = _T_IDXS_33[valid_idx]
        segs = np.diff(xy, axis=0)
        cum_s = np.concatenate(([0.0], np.cumsum(np.hypot(segs[:, 0], segs[:, 1]))))
        cands = np.flatnonzero((t_v >= 0.4) & (t_v <= 2.5))
        pick = int(cands[-1]) if len(cands) > 0 else int(len(t_v) - 1)
        dt = float(t_v[pick] - t_v[0])
        return max(0.0, float(cum_s[pick] / dt)) if dt > 0.1 else None

    if n == 8:
        valid_idx = np.flatnonzero(mask & np.all(np.isfinite(raw), axis=1))
        if len(valid_idx) == 0:
            return None
        cands = [int(i) for i in valid_idx if _PUBLIC_HORIZONS_8[int(i)] <= 2.5]
        pick = cands[-1] if cands else int(valid_idx[0])
        t_p = float(_PUBLIC_HORIZONS_8[pick])
        return max(0.0, math.hypot(float(raw[pick, 0]), float(raw[pick, 1])) / t_p) if t_p > 0.1 else None

    return None


def is_genuine_turn_sample(
    expert_plan_xy: np.ndarray,
    expert_plan_valid: np.ndarray | None = None,
    clean_route_xy: np.ndarray | None = None,
    *,
    v_ego_mps: float | None = None,
    turn_heading_deg: float = 18.0,
    max_arc_m: float = 60.0,
    short_range_arc_m: float = 35.0,
    short_range_lat_m: float = 3.5,
    short_range_max_speed_mps: float = 20.0,
) -> bool:
    """Detect genuine intersection or tight-curve approaches while rejecting gentle highway sweeps.

    Returns True iff either:
      1. Integrated unwrapped heading change is `>= turn_heading_deg` over any local
         `<= max_arc_m` arc along the valid expert trajectory or clean route, or
      2. Short-range lateral excursion `|y(s <= short_range_arc_m)| >= short_range_lat_m`
         occurs below `short_range_max_speed_mps`.
    """
    arr = np.asarray(expert_plan_xy, dtype=np.float64)
    raw_xy = arr.reshape(-1, 2) if arr.size else np.zeros((0, 2), dtype=np.float64)
    if expert_plan_valid is not None:
        mask = np.asarray(expert_plan_valid, dtype=bool).reshape(-1)
        xy = raw_xy[mask]
    else:
        xy = raw_xy
    xy = xy[np.all(np.isfinite(xy), axis=1)]

    if len(xy) >= 2:
        plan_hdg_deg = _max_local_heading_change_deg(
            xy,
            max_arc_m=max_arc_m,
            max_horizon_arc_m=max(max_arc_m + 30.0, 90.0),
            anchor_ego_heading=True,
        )
        if plan_hdg_deg >= float(turn_heading_deg):
            return True

        v_est = float(v_ego_mps) if v_ego_mps is not None else _estimate_ego_speed_mps(raw_xy, expert_plan_valid)
        if v_est is None:
            total_arc = float(np.sum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))))
            is_low_speed = total_arc < 160.0
        else:
            is_low_speed = v_est < float(short_range_max_speed_mps)

        if is_low_speed and _max_abs_y_within_arc(xy, max_arc_m=short_range_arc_m) >= float(short_range_lat_m):
            return True

    if clean_route_xy is not None and np.asarray(clean_route_xy).size > 0:
        route_pts = np.asarray(clean_route_xy, dtype=np.float64).reshape(-1, 2)
        route_hdg_deg = _max_local_heading_change_deg(
            route_pts,
            max_arc_m=max_arc_m,
            max_horizon_arc_m=max(max_arc_m + 30.0, 90.0),
            anchor_ego_heading=True,
        )
        if route_hdg_deg >= float(turn_heading_deg):
            return True

    return False


# ---------------------------------------------------------------------------
# Stateful World-Frame Coarse-Map Corruptor
# ---------------------------------------------------------------------------


def _scene_seed_u64(scene_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{scene_id}:{int(seed)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def _fit_lateral_map(median_m: float, p90_m: float) -> tuple[str, float, float]:
    """Fit smooth odd bijection mapping Z ~ N(0, 1) to exact `(|e| median, |e| p90)`."""
    if median_m <= 0.0:
        return ("zero", 0.0, 0.0)
    ratio = p90_m / median_m
    if abs(ratio - _GAUSS_P90_OVER_MED) < 1e-6:
        return ("linear", median_m / _NORM_ABS_Q50, 1.0)
    if ratio < _GAUSS_P90_OVER_MED:
        lo, hi = 1e-6, 10.0
        for _ in range(96):
            mid = 0.5 * (lo + hi)
            r = math.tanh(mid * _NORM_ABS_Q90) / math.tanh(mid * _NORM_ABS_Q50)
            if r > ratio:
                lo = mid
            else:
                hi = mid
        b = 0.5 * (lo + hi)
        a = median_m / math.tanh(b * _NORM_ABS_Q50)
        return ("tanh", a, b)
    gamma = math.log(ratio) / math.log(_GAUSS_P90_OVER_MED)
    a = median_m / (_NORM_ABS_Q50**gamma)
    return ("power", a, gamma)


def _apply_lateral_map(z: float, params: tuple[str, float, float]) -> float:
    kind, a, b = params
    if kind == "zero":
        return 0.0
    if kind == "linear":
        return a * z
    if kind == "tanh":
        return a * math.tanh(b * z)
    return math.copysign(a * (abs(z) ** b), z)


@dataclass(frozen=True)
class CoarseRouteCorruptionConfig:
    """Configuration for stateful world-frame coarse-map route corruption."""

    mode: str = "clean"
    seed: int = 0
    lateral_median_m: float = 2.1
    lateral_p90_m: float = 4.8
    heading_std_deg: float = 17.0
    osm_heading_std_deg: float = 2.0
    lag_s: float = 0.6
    tau_s: float = 6.0
    static_frac: float = 0.5
    rotate_about_anchor: bool = True
    wrong_turn_prob: float = 0.08
    wrong_turn_angle_deg: float = 55.0
    wrong_turn_burst_s: float = 1.8
    wrong_turn_curve_thresh_deg: float = 15.0

    def __post_init__(self) -> None:
        if self.mode not in VALID_CORRUPTION_MODES:
            raise ValueError(f"mode must be one of {VALID_CORRUPTION_MODES}, got {self.mode!r}")
        if self.lateral_median_m < 0.0 or self.lateral_p90_m < 0.0:
            raise ValueError("lateral_median_m and lateral_p90_m must be non-negative")
        if self.lateral_median_m > 0.0 and self.lateral_p90_m <= self.lateral_median_m:
            raise ValueError("lateral_p90_m must exceed lateral_median_m")
        if self.heading_std_deg < 0.0 or self.osm_heading_std_deg < 0.0:
            raise ValueError("heading std must be non-negative")
        if self.lag_s < 0.0:
            raise ValueError("lag_s must be non-negative")
        if self.tau_s <= 0.0:
            raise ValueError("tau_s must be positive")
        if not (0.0 <= self.static_frac <= 1.0):
            raise ValueError("static_frac must be in [0, 1]")
        if not (0.0 <= self.wrong_turn_prob <= 1.0):
            raise ValueError("wrong_turn_prob must be in [0, 1]")
        if self.wrong_turn_angle_deg < 45.0:
            raise ValueError("wrong_turn_angle_deg must be >= 45.0 deg")
        if self.wrong_turn_burst_s <= 0.0:
            raise ValueError("wrong_turn_burst_s must be positive")

    @property
    def effective_heading_std_deg(self) -> float:
        if self.mode == "osm_lat_only":
            return float(self.osm_heading_std_deg)
        return float(self.heading_std_deg)


@dataclass(frozen=True)
class CoarseMapStepDiagnostics:
    timestamp_us: int
    mode: str
    lateral_offset_m: float
    heading_error_deg: float
    lag_applied_s: float
    world_lag_used: bool
    wrong_turn_active: bool
    wrong_turn_diversion_deg: float


class CoarseMapRouteCorruptor:
    """Deterministic per-scene coarse-map route corruptor with world-frame lag."""

    def __init__(self, scene_id: str, config: CoarseRouteCorruptionConfig | None = None) -> None:
        self.scene_id = str(scene_id)
        self.config = config or CoarseRouteCorruptionConfig()
        self._lat_map = _fit_lateral_map(self.config.lateral_median_m, self.config.lateral_p90_m)
        self.last_state: CoarseMapStepDiagnostics | None = None
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(_scene_seed_u64(self.scene_id, self.config.seed))
        self._static_lat_z = float(self._rng.standard_normal())
        self._static_yaw_z = float(self._rng.standard_normal())
        self._ar_lat_z = float(self._rng.standard_normal())
        self._ar_yaw_z = float(self._rng.standard_normal())
        self._default_wrong_turn_sign = 1.0 if float(self._rng.random()) < 0.5 else -1.0
        self._burst_active = float(self._rng.random()) < self.config.wrong_turn_prob
        self._burst_sign = self._default_wrong_turn_sign
        self._last_ts_us: int | None = None
        self._last_out: np.ndarray | None = None
        self._ego_pose_buffer: deque[tuple[int, tuple[float, float, float], np.ndarray]] = deque()
        self.last_state = None

    def _advance_processes(self, dt_s: float) -> None:
        if dt_s <= 0.0:
            return
        phi = math.exp(-dt_s / self.config.tau_s)
        innov = math.sqrt(max(0.0, 1.0 - phi * phi))
        self._ar_lat_z = phi * self._ar_lat_z + innov * float(self._rng.standard_normal())
        self._ar_yaw_z = phi * self._ar_yaw_z + innov * float(self._rng.standard_normal())

        p = self.config.wrong_turn_prob
        if p <= 0.0:
            self._burst_active = False
        elif p >= 1.0:
            self._burst_active = True
        else:
            p_off = 1.0 - math.exp(-dt_s / self.config.wrong_turn_burst_s)
            p_on = min(1.0, p_off * (p / max(1.0 - p, 1e-6)))
            if self._burst_active:
                if float(self._rng.random()) < p_off:
                    self._burst_active = False
            else:
                if float(self._rng.random()) < p_on:
                    self._burst_active = True
                    self._burst_sign = 1.0 if float(self._rng.random()) < 0.5 else -1.0

    def _apply_world_lag(
        self,
        route_rig_xy: np.ndarray,
        timestamp_us: int,
        ego_pose_xy_yaw: tuple[float, float, float] | None,
        ego_speed_mps: float | None,
        ego_yaw_rate_rps: float,
        *,
        return_in_current_frame: bool = False,
    ) -> tuple[np.ndarray, float, bool]:
        lag_us = int(round(self.config.lag_s * 1e6))
        if len(route_rig_xy) == 0 or lag_us <= 0:
            return route_rig_xy.copy(), 0.0, False

        if ego_pose_xy_yaw is not None:
            ex, ey, eyaw = (
                float(ego_pose_xy_yaw[0]),
                float(ego_pose_xy_yaw[1]),
                float(ego_pose_xy_yaw[2]),
            )
            world_pts = ego_to_world(route_rig_xy, ex, ey, eyaw)
            self._ego_pose_buffer.append((timestamp_us, (ex, ey, eyaw), world_pts))
            retain_us = max(lag_us * 4, 5_000_000)
            while len(self._ego_pose_buffer) > 1 and (timestamp_us - self._ego_pose_buffer[0][0]) > retain_us:
                self._ego_pose_buffer.popleft()
            if len(self._ego_pose_buffer) == 1:
                return route_rig_xy.copy(), 0.0, True
            target_us = timestamp_us - lag_us
            past = [entry for entry in self._ego_pose_buffer if entry[0] <= target_us]
            chosen_ts, (lx, ly, lyaw), chosen_world = past[-1] if past else self._ego_pose_buffer[0]
            if return_in_current_frame:
                lagged_rig = world_to_ego(chosen_world, ex, ey, eyaw)
            else:
                lagged_rig = world_to_ego(world_pts, lx, ly, lyaw)
            return lagged_rig, (timestamp_us - chosen_ts) * 1e-6, True

        if ego_speed_mps is not None:
            lagged_rig = apply_kinematic_gps_lag(route_rig_xy, ego_speed_mps, ego_yaw_rate_rps, self.config.lag_s)
            return lagged_rig, self.config.lag_s, True

        return route_rig_xy.copy(), 0.0, False

    def _inject_wrong_turn(self, clean_lagged: np.ndarray, drifted: np.ndarray) -> tuple[np.ndarray, bool, float]:
        turn_deg, signed_bearing_deg = route_curvature_info(clean_lagged)
        is_curved = turn_deg >= self.config.wrong_turn_curve_thresh_deg
        if not is_curved and not self._burst_active:
            return drifted, False, 0.0

        min_div_deg = max(45.0, self.config.wrong_turn_angle_deg)
        pivot = drifted[0] if self.config.rotate_about_anchor else np.zeros(2, dtype=np.float64)
        if is_curved:
            if 2.0 * abs(signed_bearing_deg) >= 45.0:
                out = drifted.copy()
                out[:, 1] = -out[:, 1]
                div_deg = max(45.0, 2.0 * abs(signed_bearing_deg))
                return out, True, div_deg
            sign = -1.0 if signed_bearing_deg >= 0.0 else 1.0
            out = _rotate_about_point(drifted, math.radians(sign * min_div_deg), pivot)
            return out, True, min_div_deg

        out = _rotate_about_point(drifted, math.radians(self._burst_sign * min_div_deg), pivot)
        return out, True, min_div_deg

    def apply(
        self,
        route_rig_xy: np.ndarray,
        timestamp_us: int,
        *,
        ego_pose_xy_yaw: tuple[float, float, float] | None = None,
        ego_speed_mps: float | None = None,
        ego_yaw_rate_rps: float = 0.0,
        return_in_current_frame: bool = False,
    ) -> np.ndarray:
        """Apply configured coarse-map corruption to a rig-frame `(N, 2)` route polyline."""
        arr = np.asarray(route_rig_xy, dtype=np.float64)
        pts = arr.reshape(-1, 2) if arr.size else np.zeros((0, 2), dtype=np.float64)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        ts = int(timestamp_us)

        if self.config.mode == "clean":
            self.last_state = CoarseMapStepDiagnostics(ts, "clean", 0.0, 0.0, 0.0, False, False, 0.0)
            return pts.copy()

        if self.config.mode == "none":
            self.last_state = CoarseMapStepDiagnostics(ts, "none", 0.0, 0.0, 0.0, False, False, 0.0)
            return np.zeros((0, 2), dtype=np.float64)

        if self._last_ts_us is not None and ts <= self._last_ts_us and self._last_out is not None:
            return self._last_out.copy()

        dt_s = 0.0 if self._last_ts_us is None else max(0.0, (ts - self._last_ts_us) * 1e-6)
        self._advance_processes(dt_s)
        self._last_ts_us = ts

        lagged, lag_applied_s, world_lag_used = self._apply_world_lag(
            pts,
            ts,
            ego_pose_xy_yaw,
            ego_speed_mps,
            ego_yaw_rate_rps,
            return_in_current_frame=return_in_current_frame,
        )

        sf = self.config.static_frac
        w_s = math.sqrt(sf)
        w_d = math.sqrt(1.0 - sf)
        z_lat = w_s * self._static_lat_z + w_d * self._ar_lat_z
        z_yaw = w_s * self._static_yaw_z + w_d * self._ar_yaw_z

        lat_offset_m = _apply_lateral_map(z_lat, self._lat_map)
        yaw_err_deg = z_yaw * self.config.effective_heading_std_deg

        if len(lagged) == 0:
            self._last_out = lagged
            self.last_state = CoarseMapStepDiagnostics(
                ts, self.config.mode, lat_offset_m, yaw_err_deg, lag_applied_s, world_lag_used, False, 0.0
            )
            return lagged

        _, normals = compute_polyline_tangents_and_normals(lagged)
        drifted = lagged + lat_offset_m * normals
        pivot = drifted[0] if self.config.rotate_about_anchor else np.zeros(2, dtype=np.float64)
        drifted = _rotate_about_point(drifted, math.radians(yaw_err_deg), pivot)

        wrong_turn_active = False
        wrong_turn_div_deg = 0.0
        out = drifted
        if self.config.mode == "coarse_wrong_turn":
            out, wrong_turn_active, wrong_turn_div_deg = self._inject_wrong_turn(lagged, drifted)

        self._last_out = out.copy()
        self.last_state = CoarseMapStepDiagnostics(
            timestamp_us=ts,
            mode=self.config.mode,
            lateral_offset_m=lat_offset_m,
            heading_error_deg=yaw_err_deg,
            lag_applied_s=lag_applied_s,
            world_lag_used=world_lag_used,
            wrong_turn_active=wrong_turn_active,
            wrong_turn_diversion_deg=wrong_turn_div_deg,
        )
        return out
