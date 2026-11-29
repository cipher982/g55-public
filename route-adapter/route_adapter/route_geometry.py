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

ROUTE_MEMORY_BEHIND_M: float = 6.0
ROUTE_MEMORY_AHEAD_M: float = 72.0
ROUTE_MEMORY_S_M: tuple[float, ...] = tuple(float(s) for s in range(-6, 73, 3))
NUM_ROUTE_MEMORY_PTS: int = len(ROUTE_MEMORY_S_M)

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
# SE(2)-Equivariant Cold-Start Back-Extension & Stateful Causal Route Memory
# ---------------------------------------------------------------------------


def _clean_polyline_xy(pts_xy: np.ndarray, min_spacing_m: float = 1e-4) -> np.ndarray:
    arr = np.asarray(pts_xy, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    arr = arr.reshape(-1, 2)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    if len(arr) <= 1:
        return arr.copy()
    kept = [arr[0]]
    thresh = max(1e-4, float(min_spacing_m))
    for k in range(1, len(arr) - 1):
        if math.hypot(float(arr[k, 0] - kept[-1][0]), float(arr[k, 1] - kept[-1][1])) >= thresh:
            kept.append(arr[k])
    if math.hypot(float(arr[-1, 0] - kept[-1][0]), float(arr[-1, 1] - kept[-1][1])) > 1e-4:
        kept.append(arr[-1])
    return np.asarray(kept, dtype=np.float64)


def _project_point_to_polyline(
    pt_xy: np.ndarray,
    poly_xy: np.ndarray,
    cum_s: np.ndarray,
) -> tuple[float, float, int, float]:
    """Project 2D point `pt_xy` onto polyline `poly_xy` -> `(s_proj, dist2, seg_idx, t_seg)`."""
    p = np.asarray(pt_xy, dtype=np.float64).reshape(2)
    d = poly_xy[1:] - poly_xy[:-1]
    l2 = np.sum(d * d, axis=1)
    seg_lens = np.sqrt(l2)
    v = p[None, :] - poly_xy[:-1]
    t = np.where(l2 > 1e-12, np.sum(v * d, axis=1) / np.maximum(l2, 1e-12), 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = poly_xy[:-1] + t[:, None] * d
    diff = proj - p[None, :]
    dist2 = np.sum(diff * diff, axis=1)
    best_k = int(np.argmin(dist2))
    best_t = float(t[best_k])
    s_proj = float(cum_s[best_k] + best_t * seg_lens[best_k])
    return s_proj, float(dist2[best_k]), best_k, best_t


def _signed_along_track_s(ego_pts: np.ndarray) -> np.ndarray:
    """Compute signed along-track arc length `s_rel` (0 at ego projection, <0 behind, >0 ahead)."""
    segs = np.diff(ego_pts, axis=0)
    seg_lens = np.hypot(segs[:, 0], segs[:, 1])
    cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
    s_proj, _, best_k, best_t = _project_point_to_polyline(np.zeros(2, dtype=np.float64), ego_pts, cum_s)

    if best_k == 0 and best_t <= 1e-6 and seg_lens[0] > 1e-6:
        t0 = segs[0] / seg_lens[0]
        if float(np.dot(ego_pts[0], t0)) > 0.0:
            s_proj = -math.hypot(float(ego_pts[0, 0]), float(ego_pts[0, 1]))
    elif best_k == len(segs) - 1 and best_t >= 1.0 - 1e-6 and seg_lens[-1] > 1e-6:
        tn = segs[-1] / seg_lens[-1]
        if float(np.dot(ego_pts[-1], tn)) < 0.0:
            s_proj = float(cum_s[-1]) + math.hypot(float(ego_pts[-1, 0]), float(ego_pts[-1, 1]))

    return cum_s - s_proj


def _crop_polyline_by_s(
    pts: np.ndarray,
    s_rel: np.ndarray,
    s_min: float,
    s_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop `(pts, s_rel)` to `[s_min, s_max]` with exact boundary interpolation."""
    if len(pts) < 2 or float(s_rel[-1]) < s_min or float(s_rel[0]) > s_max:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    lo = max(float(s_min), float(s_rel[0]))
    hi = min(float(s_max), float(s_rel[-1]))
    if hi - lo < 1e-4:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    out_pts: list[np.ndarray] = []
    out_s: list[float] = []
    if lo > float(s_rel[0]) + 1e-6:
        out_pts.append(
            np.array(
                [float(np.interp(lo, s_rel, pts[:, 0])), float(np.interp(lo, s_rel, pts[:, 1]))],
                dtype=np.float64,
            )
        )
        out_s.append(lo)

    mid_mask = (s_rel >= lo - 1e-6) & (s_rel <= hi + 1e-6)
    for p, sv in zip(pts[mid_mask], s_rel[mid_mask]):
        if not out_s or float(sv) > out_s[-1] + 1e-4:
            out_pts.append(p.copy())
            out_s.append(float(sv))

    if hi < float(s_rel[-1]) - 1e-6 and (not out_s or hi > out_s[-1] + 1e-4):
        out_pts.append(
            np.array(
                [float(np.interp(hi, s_rel, pts[:, 0])), float(np.interp(hi, s_rel, pts[:, 1]))],
                dtype=np.float64,
            )
        )
        out_s.append(hi)

    if len(out_pts) < 2:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    return np.asarray(out_pts, dtype=np.float64), np.asarray(out_s, dtype=np.float64)


def extract_coarse_route_5pt(
    polyline_xy: np.ndarray,
    lookaheads_m: Sequence[float] = ROUTE_LOOKAHEADS_M,
    *,
    min_arc_len_m: float = 8.0,
    extrapolate_min_arc_m: float = 8.0,
) -> tuple[np.ndarray, float]:
    """Sample `(K, 2)` coarse route waypoints at fixed arc-length lookaheads `(15, 30, 45, 60, 80) m`.

    Preserves exact SE(2) intrinsic bend invariance even when an incoming polyline starts
    far ahead of ego (`d0 = 42..94 m` during cold start before `CausalRouteMemory` fills `[0..42 m]`):
      1. Curved road (`|kappa0| >= 5e-4`, R in `[12, 2000] m`) whose osculating circle passes
         near ego: back-integrates the exact osculating circle (`< 0.025 m` error on clean
         R = 25..200 m arcs).
      2. Straight post-corner leg (`|t_use_y| >= 0.70`, near intersection ahead of ego):
         constructs an exact L-corner bridge.
      3. Straight road under arbitrary `(lat_err, yaw_err)` drift: extends backward along the
         kink-free local entry tangent -> `0.00000 deg` fake bend (exact SE(2) equivariance).

    Returns:
      `(route_pts (K, 2) float32, route_valid float in {0.0, 1.0})`.
    """
    k_pts = len(lookaheads_m)
    out = np.zeros((k_pts, 2), dtype=np.float32)
    pts = np.asarray(polyline_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) == 0:
        return out, 0.0
    pts = pts[:, :2]
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) == 0:
        return out, 0.0

    if len(pts) >= 2:
        pts_clean = _clean_polyline_xy(pts, min_spacing_m=1e-4)
        if len(pts_clean) < 2:
            return out, 0.0
        s_rel = _signed_along_track_s(pts_clean)
        if float(s_rel[0]) < 0.0 < float(s_rel[-1]):
            fwd, _ = _crop_polyline_by_s(pts_clean, s_rel, 0.0, float(s_rel[-1]))
        else:
            d2 = np.sum(pts_clean * pts_clean, axis=1)
            fwd = pts_clean[int(np.argmin(d2)) :]
    else:
        fwd = pts

    if len(fwd) == 0:
        return out, 0.0
    if float(fwd[0, 0]) < -0.5 and abs(float(fwd[0, 1])) < 5.0:
        ahead_mask = fwd[:, 0] >= -0.5
        if np.any(ahead_mask):
            fwd = fwd[int(np.argmax(ahead_mask)) :]
        else:
            return out, 0.0
    if len(fwd) < 2:
        return out, 0.0
    if abs(float(fwd[0, 1])) < 5.0 and not np.any(fwd[:, 0] >= 0.0):
        return out, 0.0

    segs0 = np.diff(fwd, axis=0)
    lens0 = np.hypot(segs0[:, 0], segs0[:, 1])
    cum0 = np.concatenate(([0.0], np.cumsum(lens0)))
    k_ref = int(np.argmin(np.abs(cum0[1:] - min(15.0, float(cum0[-1]))))) + 1
    v0 = fwd[k_ref] - fwd[0]
    nv0 = float(math.hypot(float(v0[0]), float(v0[1])))
    if nv0 > 1e-4:
        t0 = v0 / nv0
        s_back_lin = float(np.dot(fwd[0], t0))
        d0_ego = float(math.hypot(float(fwd[0, 0]), float(fwd[0, 1])))
        if s_back_lin > 0.25 or d0_ego > 1.0:
            kappa0 = 0.0
            l0_arc = float(cum0[k_ref])
            if d0_ego > 5.0 and float(cum0[-1]) >= 15.0 and len(fwd) >= 3 and k_ref < len(fwd) - 1:
                k_ref2 = min(
                    max(k_ref + 1, int(np.argmin(np.abs(cum0[1:] - min(35.0, float(cum0[-1]))))) + 1),
                    len(fwd) - 1,
                )
                if k_ref2 > k_ref:
                    v1 = fwd[k_ref2] - fwd[k_ref]
                    l1_arc = float(cum0[k_ref2] - cum0[k_ref])
                    if float(math.hypot(float(v1[0]), float(v1[1]))) > 1.0 and l1_arc > 1.0:
                        a0 = math.atan2(float(v0[1]), float(v0[0]))
                        a1 = math.atan2(float(v1[1]), float(v1[0]))
                        da = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
                        kappa0 = da / max(0.5 * (l0_arc + l1_arc), 1.0)
                        kappa0 = max(-1.0 / 12.0, min(1.0 / 12.0, kappa0))

            used_circle = False
            if abs(kappa0) >= 5e-4 and d0_ego > 2.0:
                th0 = math.atan2(float(v0[1]), float(v0[0]))
                th_start = th0 - 0.5 * kappa0 * l0_arc
                rad = 1.0 / kappa0
                cx = float(fwd[0, 0]) - rad * math.sin(th_start)
                cy = float(fwd[0, 1]) + rad * math.cos(th_start)
                phi0 = math.atan2(float(fwd[0, 1]) - cy, float(fwd[0, 0]) - cx)
                phi_near = math.atan2(-cy, -cx)
                raw_dphi = (phi_near - phi0 + math.pi) % (2.0 * math.pi) - math.pi
                back_sweep = (-raw_dphi) if kappa0 > 0.0 else raw_dphi
                if back_sweep < 0.0:
                    back_sweep += 2.0 * math.pi
                p_near_x = cx + abs(rad) * math.cos(phi_near)
                p_near_y = cy + abs(rad) * math.sin(phi_near)
                near_err = math.hypot(p_near_x, p_near_y)
                if 1e-3 < back_sweep <= math.radians(110.0) and near_err <= max(12.0, 0.40 * d0_ego):
                    n_sub = max(8, min(33, int(round(back_sweep * abs(rad) / 2.5)) + 2))
                    phis = np.linspace(
                        phi0 - math.copysign(back_sweep, kappa0), phi0, n_sub, dtype=np.float64
                    )[:-1]
                    bx = cx + abs(rad) * np.cos(phis)
                    by = cy + abs(rad) * np.sin(phis)
                    fwd = np.vstack((np.column_stack((bx, by)), fwd))
                    used_circle = True

            if not used_circle:
                k_loc = 1
                seg0_ang = math.atan2(float(segs0[0, 1]), float(segs0[0, 0]))
                for j in range(1, len(segs0)):
                    if float(cum0[j]) >= 5.0:
                        break
                    if lens0[j] > 1e-4:
                        ang_j = math.atan2(float(segs0[j, 1]), float(segs0[j, 0]))
                        if abs((ang_j - seg0_ang + math.pi) % (2.0 * math.pi) - math.pi) > math.radians(15.0):
                            break
                    k_loc = j + 1
                v_loc = fwd[k_loc] - fwd[0]
                nv_loc = float(math.hypot(float(v_loc[0]), float(v_loc[1])))
                t_use = (v_loc / nv_loc) if nv_loc > 1e-4 else t0
                s_back_loc = float(np.dot(fwd[0], t_use))
                if s_back_loc > 0.25:
                    p_near = fwd[0] - s_back_loc * t_use
                    is_past_corner = (
                        s_back_loc > 5.0
                        and abs(float(t_use[1])) >= 0.70
                        and float(p_near[0]) >= 6.0
                        and abs(float(p_near[1])) < 0.6 * float(p_near[0])
                    )
                    if is_past_corner:
                        u = np.linspace(0.0, 1.0, 17, dtype=np.float64)[:-1]
                        b1 = u[:, None] * p_near[None, :]
                        b2 = p_near[None, :] + u[:, None] * (fwd[0] - p_near)[None, :]
                        fwd = np.vstack((b1, b2, fwd))
                    else:
                        n_sub = 17 if s_back_loc > 5.0 else 4
                        s_vals = np.linspace(-s_back_loc, 0.0, n_sub, dtype=np.float64)[:-1]
                        bx = fwd[0, 0] + s_vals * float(t_use[0])
                        by = fwd[0, 1] + s_vals * float(t_use[1])
                        fwd = np.vstack((np.column_stack((bx, by)), fwd))

    if len(fwd) < 2:
        return out, 0.0

    segs = np.diff(fwd, axis=0)
    seg_lens = np.hypot(segs[:, 0], segs[:, 1])
    fwd = fwd[np.concatenate(([True], seg_lens > 1e-4))]
    if len(fwd) < 2:
        return out, 0.0

    segs = np.diff(fwd, axis=0)
    seg_lens = np.hypot(segs[:, 0], segs[:, 1])
    cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_s = float(cum_s[-1])
    if total_s < float(min_arc_len_m):
        return out, 0.0

    tail_idx = int(np.searchsorted(cum_s, max(0.0, total_s - 3.0)))
    tail_vec = fwd[-1] - fwd[min(tail_idx, len(fwd) - 2)]
    tail_norm = float(math.hypot(float(tail_vec[0]), float(tail_vec[1])))
    tail_dir = (tail_vec / tail_norm) if tail_norm > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)
    if tail_dir[0] < -0.2:
        tail_dir = np.array([1.0, 0.0], dtype=np.float64)
    elif tail_dir[0] < 0.0:
        tail_dir = np.array([0.0, float(tail_dir[1])], dtype=np.float64)
        tn = float(math.hypot(float(tail_dir[0]), float(tail_dir[1])))
        tail_dir = (tail_dir / tn) if tn > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)

    for idx, dist_m in enumerate(lookaheads_m):
        L = float(dist_m)
        if L <= total_s:
            x = float(np.interp(L, cum_s, fwd[:, 0]))
            y = float(np.interp(L, cum_s, fwd[:, 1]))
        elif total_s >= float(extrapolate_min_arc_m):
            extra = L - total_s
            x = float(fwd[-1, 0] + tail_dir[0] * extra)
            y = float(fwd[-1, 1] + tail_dir[1] * extra)
        else:
            x = float(fwd[-1, 0])
            y = float(fwd[-1, 1])
        out[idx, 0] = x
        out[idx, 1] = y

    return out, 1.0


def extract_route_memory_points(
    polyline_xy: np.ndarray,
    sample_s_m: Sequence[float] = ROUTE_MEMORY_S_M,
    *,
    behind_m: float = ROUTE_MEMORY_BEHIND_M,
    ahead_m: float = ROUTE_MEMORY_AHEAD_M,
    min_arc_len_m: float = 4.0,
    allow_cold_start_bridge: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample an ego-frame polyline onto `sample_s_m` (`-6..+72 m`) with explicit per-knot validity.

    Knots inside the observed along-track span receive `point_valid == 1.0`; unobserved
    prefix or suffix knots are flagged `point_valid == 0.0`.
    """
    k_pts = len(sample_s_m)
    out = np.zeros((k_pts, 2), dtype=np.float32)
    pt_valid = np.zeros((k_pts,), dtype=np.float32)
    pts = _clean_polyline_xy(polyline_xy, min_spacing_m=1e-4)
    if len(pts) < 2:
        return out, pt_valid, 0.0

    s_rel = _signed_along_track_s(pts)
    cropped, cropped_s = _crop_polyline_by_s(pts, s_rel, -float(behind_m), float(ahead_m))
    if len(cropped) < 2:
        return out, pt_valid, 0.0
    if float(cropped_s[-1] - cropped_s[0]) < float(min_arc_len_m):
        return out, pt_valid, 0.0

    s_obs_min = float(cropped_s[0])
    s_obs_max = float(cropped_s[-1])
    tail_idx = int(np.searchsorted(cropped_s, max(s_obs_min, s_obs_max - 3.0)))
    tail_vec = cropped[-1] - cropped[min(tail_idx, len(cropped) - 2)]
    tail_norm = math.hypot(float(tail_vec[0]), float(tail_vec[1]))
    tail_dir = (tail_vec / tail_norm) if tail_norm > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)

    for idx, s_q in enumerate(sample_s_m):
        sq = float(s_q)
        if s_obs_min - 1e-5 <= sq <= s_obs_max + 1e-5:
            sq_c = float(np.clip(sq, s_obs_min, s_obs_max))
            out[idx, 0] = float(np.interp(sq_c, cropped_s, cropped[:, 0]))
            out[idx, 1] = float(np.interp(sq_c, cropped_s, cropped[:, 1]))
            pt_valid[idx] = 1.0
        elif sq > s_obs_max:
            extra = sq - s_obs_max
            out[idx, 0] = float(cropped[-1, 0] + tail_dir[0] * extra)
            out[idx, 1] = float(cropped[-1, 1] + tail_dir[1] * extra)
            pt_valid[idx] = 0.0
        elif allow_cold_start_bridge and sq >= 0.0 and s_obs_min > 0.5:
            frac = float(np.clip(sq / max(s_obs_min, 1e-4), 0.0, 1.0))
            out[idx, 0] = float(frac * cropped[0, 0])
            out[idx, 1] = float(frac * cropped[0, 1])
            pt_valid[idx] = 0.0

    route_valid = 1.0 if float(pt_valid.sum()) >= 2.0 else 0.0
    return out, pt_valid, route_valid


class CausalRouteMemory:
    """Stateful, parameter-free world-frame route memory (`-6 m .. +72 m`) with rigid SE(2) merge.

    Caches incoming route vertices in world coordinates, aligns the retained near-range
    prefix onto each new update via the matched forward overlap chord `L`, and transforms
    the combined polyline back into the current ego frame without synthesizing a fake
    circular arc across already-observed near-field geometry.
    """

    def __init__(
        self,
        *,
        behind_m: float = ROUTE_MEMORY_BEHIND_M,
        ahead_m: float = ROUTE_MEMORY_AHEAD_M,
        min_vertex_spacing_m: float = 0.5,
        max_buffer_behind_m: float = 25.0,
        max_buffer_ahead_m: float = 160.0,
        reroute_reset_dist_m: float = 25.0,
        reroute_reset_deg: float = 35.0,
        rigid_align: bool = True,
    ) -> None:
        self.behind_m = float(behind_m)
        self.ahead_m = float(ahead_m)
        self.min_vertex_spacing_m = float(min_vertex_spacing_m)
        self.max_buffer_behind_m = max(float(max_buffer_behind_m), self.behind_m + 5.0)
        self.max_buffer_ahead_m = max(float(max_buffer_ahead_m), self.ahead_m + 20.0)
        self.reroute_reset_dist_m = float(reroute_reset_dist_m)
        self.reroute_reset_deg = float(reroute_reset_deg)
        self.rigid_align = bool(rigid_align)
        self._world_pts: np.ndarray = np.zeros((0, 2), dtype=np.float64)

    def reset(self) -> None:
        self._world_pts = np.zeros((0, 2), dtype=np.float64)

    @property
    def world_points(self) -> np.ndarray:
        return self._world_pts.copy()

    def _merge_world_points(self, w_new: np.ndarray) -> None:
        w_new = _clean_polyline_xy(w_new, min_spacing_m=self.min_vertex_spacing_m)
        if len(w_new) == 0:
            return
        if len(self._world_pts) < 2 or len(w_new) < 2:
            merged = w_new if len(self._world_pts) == 0 else np.vstack((self._world_pts, w_new))
            self._world_pts = _clean_polyline_xy(merged, min_spacing_m=self.min_vertex_spacing_m)
            return

        segs = np.diff(self._world_pts, axis=0)
        cum_s = np.concatenate(([0.0], np.cumsum(np.hypot(segs[:, 0], segs[:, 1]))))
        s_join, dist2_join, best_k, best_t = _project_point_to_polyline(w_new[0], self._world_pts, cum_s)
        if math.sqrt(dist2_join) > self.reroute_reset_dist_m:
            self._world_pts = w_new
            return

        keep_prefix = self._world_pts[cum_s < (s_join - self.min_vertex_spacing_m)]
        if len(keep_prefix) == 0:
            self._world_pts = w_new
            return

        if self.rigid_align:
            p_old_join = self._world_pts[best_k] + best_t * (self._world_pts[best_k + 1] - self._world_pts[best_k])
            segs_n = np.diff(w_new, axis=0)
            cum_n = np.concatenate(([0.0], np.cumsum(np.hypot(segs_n[:, 0], segs_n[:, 1]))))
            overlap_L = min(20.0, float(cum_s[-1]) - s_join, float(cum_n[-1]))
            if overlap_L >= 2.0:
                p_old_end = np.array(
                    [
                        float(np.interp(s_join + overlap_L, cum_s, self._world_pts[:, 0])),
                        float(np.interp(s_join + overlap_L, cum_s, self._world_pts[:, 1])),
                    ],
                    dtype=np.float64,
                )
                p_new_end = np.array(
                    [
                        float(np.interp(overlap_L, cum_n, w_new[:, 0])),
                        float(np.interp(overlap_L, cum_n, w_new[:, 1])),
                    ],
                    dtype=np.float64,
                )
                vo = p_old_end - p_old_join
                vn = p_new_end - w_new[0]
                if math.hypot(float(vo[0]), float(vo[1])) > 1e-4 and math.hypot(float(vn[0]), float(vn[1])) > 1e-4:
                    ao = math.atan2(float(vo[1]), float(vo[0]))
                    an = math.atan2(float(vn[1]), float(vn[0]))
                    da = (an - ao + math.pi) % (2.0 * math.pi) - math.pi
                    if abs(math.degrees(da)) > self.reroute_reset_deg:
                        self._world_pts = w_new
                        return
                    ca, sa = math.cos(da), math.sin(da)
                    rel = keep_prefix - p_old_join[None, :]
                    keep_prefix = (
                        np.column_stack((ca * rel[:, 0] - sa * rel[:, 1], sa * rel[:, 0] + ca * rel[:, 1]))
                        + w_new[0][None, :]
                    )

        merged = np.vstack((keep_prefix, w_new))
        self._world_pts = _clean_polyline_xy(merged, min_spacing_m=1e-4)

    def _prune_world_buffer(self, ego_x: float, ego_y: float, ego_yaw: float) -> None:
        if len(self._world_pts) < 2:
            return
        ego_pts = world_to_ego(self._world_pts, ego_x, ego_y, ego_yaw)
        s_rel = _signed_along_track_s(ego_pts)
        keep = (s_rel >= -self.max_buffer_behind_m) & (s_rel <= self.max_buffer_ahead_m)
        if int(np.sum(keep)) >= 2:
            self._world_pts = self._world_pts[keep]
        elif float(s_rel[-1]) < -self.max_buffer_behind_m:
            self._world_pts = np.zeros((0, 2), dtype=np.float64)

    def update(
        self,
        route_rig_xy: np.ndarray,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
    ) -> np.ndarray:
        """Ingest rig-frame route at `(ego_x, ego_y, ego_yaw)` and return cropped `[-6..+72 m]` ego polyline."""
        raw = _clean_polyline_xy(route_rig_xy, min_spacing_m=1e-4)
        if len(raw) > 0:
            w_new = ego_to_world(raw, ego_x, ego_y, ego_yaw)
            self._merge_world_points(w_new)
        self._prune_world_buffer(ego_x, ego_y, ego_yaw)
        return self.get_ego_polyline(ego_x, ego_y, ego_yaw)

    def get_ego_polyline(self, ego_x: float, ego_y: float, ego_yaw: float) -> np.ndarray:
        """Transform cached world vertices into current ego frame and crop to `[-behind_m, +ahead_m]`."""
        if len(self._world_pts) < 2:
            return np.zeros((0, 2), dtype=np.float64)
        ego_pts = world_to_ego(self._world_pts, ego_x, ego_y, ego_yaw)
        s_rel = _signed_along_track_s(ego_pts)
        cropped, _ = _crop_polyline_by_s(ego_pts, s_rel, -self.behind_m, self.ahead_m)
        return cropped

    def extract_route_memory_points(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        *,
        sample_s_m: Sequence[float] = ROUTE_MEMORY_S_M,
        min_arc_len_m: float = 4.0,
        allow_cold_start_bridge: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        ego_poly = self.get_ego_polyline(ego_x, ego_y, ego_yaw)
        return extract_route_memory_points(
            ego_poly,
            sample_s_m=sample_s_m,
            behind_m=self.behind_m,
            ahead_m=self.ahead_m,
            min_arc_len_m=min_arc_len_m,
            allow_cold_start_bridge=allow_cold_start_bridge,
        )

    def extract_coarse_route_5pt(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        *,
        lookaheads_m: Sequence[float] = ROUTE_LOOKAHEADS_M,
    ) -> tuple[np.ndarray, float]:
        ego_poly = self.get_ego_polyline(ego_x, ego_y, ego_yaw)
        return extract_coarse_route_5pt(ego_poly, lookaheads_m=lookaheads_m)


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
