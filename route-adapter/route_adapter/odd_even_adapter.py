"""v6.2 Zero-Leak Dual-Disagreement Odd-Even FiLM SE(2) Route Adapter.

Standalone reference PyTorch implementation (~823,941 trainable parameters) of a
coarse-map residual route adapter over a frozen end-to-end driving policy.

Key architectural invariants verified by unit tests:
1. Exact zero-init parity (`max_abs_diff == 0.0`) at step 0 via zero-initialized final
   residual projections and bounded zero-init FiLM generators (`gamma = 1.0`).
2. Exact forward and backward isolation (`0.00e+00`) when `route_valid == 0` (`none` mode).
3. Zero-leak rank-1 SE(2) disagreement (`extract_zero_leak_disagree_17`): strictly
   separates `route - base_plan` (plan head) from `route - base_action_rollout` (action
   head) with zero standalone `r_bend` or `chord_y` in odd channels. This seals the
   `r_bend - bend_diff = +b_bend` algebraic nullspace leak to bit-exact `0.00e+00` on
   agreed straight and curved roads.
4. Exact Odd-Even symmetry over the disagreement bottleneck: lateral residuals are
   strictly odd (`0.5 * (f(+u) - f(-u))`), eliminating vision-only turn-sign shortcuts
   and straight-road drift bias; longitudinal residuals are strictly even
   (`0.5 * (f(+u) + f(-u))`), braking symmetrically into left and right turns.
5. Shielded visual conditioning with bounded multiplicative FiLM (`gamma in [0.5, 1.5]`),
   zero raw visual feature concatenation into residual trunks (preventing clip-fingerprint
   memorization), zero-slot temporal LayerNorm guarding (preventing gradient spikes on
   empty clip-start slots), and physically scaled split road-geometry vs dynamic scene
   encoders (preventing 100+ m lead distances from crushing road-edge features).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .route_geometry import ROUTE_LOOKAHEADS_M

# ---------------------------------------------------------------------------
# Coordinate & Trajectory Grid Constants (ISO 8855: +x forward, +y left)
# ---------------------------------------------------------------------------

IDX_N: int = 33
T_IDXS: np.ndarray = np.array([10.0 * ((i / 32.0) ** 2) for i in range(IDX_N)], dtype=np.float32)
X_IDXS: np.ndarray = np.array([192.0 * ((i / 32.0) ** 2) for i in range(IDX_N)], dtype=np.float32)

SPATIAL_TOKENS: int = 32
TEMPORAL_SLOTS: int = 8
TOKEN_DIM: int = 512

SCENE_X_SAMPLE_IDXS: tuple[int, ...] = (0, 4, 8, 12, 16, 20, 24, 28)
SCENE_X_SAMPLE_M: np.ndarray = X_IDXS[list(SCENE_X_SAMPLE_IDXS)].copy()
SCENE_ROAD_EDGES_START: int = 44
SCENE_ROAD_EDGES_END: int = 60
SCENE_SUMMARY_DIM: int = 188
EGO_KIN_DIM: int = 3  # [v_ego, yaw_rate, a_ego]


# ---------------------------------------------------------------------------
# Differentiable SE(2) Disagreement & Corridor Primitives
# ---------------------------------------------------------------------------


def sample_plan_at_distances(
    plan_xy: torch.Tensor,
    lookaheads_m: torch.Tensor,
) -> torch.Tensor:
    """Interpolate `(B, N, 2)` rig-frame trajectory at arc-length lookaheads `(K,)`."""
    bsz, n_pts, _ = plan_xy.shape
    device = plan_xy.device
    dtype = plan_xy.dtype

    diffs = plan_xy[:, 1:, :] - plan_xy[:, :-1, :]
    seg_lens = torch.linalg.norm(diffs, dim=-1)
    cum_s = torch.cat(
        [torch.zeros((bsz, 1), device=device, dtype=dtype), torch.cumsum(seg_lens, dim=-1)],
        dim=-1,
    )
    total_s = cum_s[:, -1:]

    tail_back = min(4, n_pts - 1)
    tail_vec = plan_xy[:, -1, :] - plan_xy[:, -1 - tail_back, :]
    tail_norm = torch.linalg.norm(tail_vec, dim=-1, keepdim=True)
    default_dir = torch.tensor([[1.0, 0.0]], device=device, dtype=dtype).expand(bsz, 2)
    tail_dir = torch.where(tail_norm > 0.25, tail_vec / tail_norm.clamp(min=1e-4), default_dir)

    L = lookaheads_m.to(device=device, dtype=dtype).view(1, -1)
    L_clamped = torch.minimum(L, total_s.clamp(min=1e-4))
    idx_hi = torch.searchsorted(cum_s.contiguous(), L_clamped.contiguous()).clamp(1, n_pts - 1)
    idx_lo = idx_hi - 1

    s_lo = torch.gather(cum_s, 1, idx_lo)
    s_hi = torch.gather(cum_s, 1, idx_hi)
    alpha = ((L_clamped - s_lo) / (s_hi - s_lo).clamp(min=1e-4)).clamp(0.0, 1.0)

    p_lo = torch.gather(plan_xy, 1, idx_lo.unsqueeze(-1).expand(-1, -1, 2))
    p_hi = torch.gather(plan_xy, 1, idx_hi.unsqueeze(-1).expand(-1, -1, 2))
    interp_xy = p_lo + alpha.unsqueeze(-1) * (p_hi - p_lo)

    extra = (L - total_s).clamp(min=0.0).unsqueeze(-1)
    extrap_xy = plan_xy[:, -1:, :] + extra * tail_dir.unsqueeze(1)
    return torch.where((L > total_s).unsqueeze(-1), extrap_xy, interp_xy)


def road_edge_corridor_violation(
    route_pts: torch.Tensor,
    scene_summary: torch.Tensor,
    edge_x_m: torch.Tensor,
) -> torch.Tensor:
    """Normalized road-edge exceedance `(B, K)` of coarse route waypoints against visual road edges."""
    device = route_pts.device
    dtype = route_pts.dtype
    edges = scene_summary[:, SCENE_ROAD_EDGES_START:SCENE_ROAD_EDGES_END].view(-1, 2, len(SCENE_X_SAMPLE_IDXS))
    left_edge_y = edges[:, 0, :]
    right_edge_y = edges[:, 1, :]

    rx = route_pts[:, :, 0].clamp(min=0.0, max=float(SCENE_X_SAMPLE_M[-1]))
    ry = route_pts[:, :, 1]
    ex = edge_x_m.to(device=device, dtype=dtype)

    idx_hi = torch.searchsorted(ex.contiguous(), rx.contiguous()).clamp(1, ex.numel() - 1)
    idx_lo = idx_hi - 1
    x_lo = ex[idx_lo]
    x_hi = ex[idx_hi]
    w = ((rx - x_lo) / (x_hi - x_lo).clamp(min=1e-4)).clamp(0.0, 1.0)

    l_y = torch.gather(left_edge_y, 1, idx_lo) + w * (
        torch.gather(left_edge_y, 1, idx_hi) - torch.gather(left_edge_y, 1, idx_lo)
    )
    r_y = torch.gather(right_edge_y, 1, idx_lo) + w * (
        torch.gather(right_edge_y, 1, idx_hi) - torch.gather(right_edge_y, 1, idx_lo)
    )
    hi_y = torch.maximum(l_y, r_y)
    lo_y = torch.minimum(l_y, r_y)
    over_left = (ry - hi_y).clamp(min=0.0)
    over_right = (lo_y - ry).clamp(min=0.0)
    return (over_left + over_right) / 5.0


def intrinsic_bend_pts(pts: torch.Tensor) -> torch.Tensor:
    """SE(2)-invariant (translation and rotation invariant) intrinsic heading bend relative to segment 0->1."""
    seg = pts[:, 1:, :] - pts[:, :-1, :]
    seg_len = torch.sqrt((seg * seg).sum(dim=-1) + 1e-8)
    seg_ok = seg_len > 0.5
    safe_x = torch.where(seg_ok, seg[:, :, 0], torch.ones_like(seg[:, :, 0]))
    safe_y = torch.where(seg_ok, seg[:, :, 1], torch.zeros_like(seg[:, :, 1]))
    hdg = torch.atan2(safe_y, safe_x)
    rel_h = hdg - hdg[:, 0:1]
    bend = torch.atan2(torch.sin(rel_h), torch.cos(rel_h))
    bend = torch.where(seg_ok & seg_ok[:, 0:1], bend, torch.zeros_like(bend))
    return torch.cat([torch.zeros((pts.shape[0], 1), device=pts.device, dtype=pts.dtype), bend], dim=-1)


def compute_route_plan_disagreement(
    route_pts: torch.Tensor,
    route_valid: torch.Tensor,
    base_plan: torch.Tensor,
    scene_summary: torch.Tensor,
    lookaheads_m: torch.Tensor,
    edge_x_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-waypoint `(B, 5, 15)` and global `(B, 8)` route-vs-base-plan context for the affordance gate."""
    device = route_pts.device
    dtype = route_pts.dtype
    valid = route_valid.view(-1, 1).to(device=device, dtype=dtype).clamp(0.0, 1.0)
    L = lookaheads_m.to(device=device, dtype=dtype).view(1, -1)
    L_expand = L.unsqueeze(-1)

    base_at_L = sample_plan_at_distances(base_plan[:, :, :2], lookaheads_m)
    diff = route_pts - base_at_L

    ang_r = torch.atan2(route_pts[:, :, 1], route_pts[:, :, 0].clamp(min=0.5))
    ang_b = torch.atan2(base_at_L[:, :, 1], base_at_L[:, :, 0].clamp(min=0.5))
    bearing_diff = torch.atan2(torch.sin(ang_r - ang_b), torch.cos(ang_r - ang_b))

    b_norm = torch.linalg.norm(base_at_L, dim=-1, keepdim=True).clamp(min=1.0)
    b_unit = base_at_L / b_norm
    b_left = torch.stack([-b_unit[:, :, 1], b_unit[:, :, 0]], dim=-1)
    signed_perp_m = (diff * b_left).sum(dim=-1)

    dist_ratio = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8) / L.clamp(min=1.0)
    corridor_viol = road_edge_corridor_violation(route_pts, scene_summary, edge_x_m)

    r_norm = (route_pts / L_expand).clamp(-3.0, 3.0)
    b_norm_xy = (base_at_L / L_expand).clamp(-3.0, 3.0)
    d_norm = (diff / L_expand).clamp(-3.0, 3.0)

    r_rel = route_pts - route_pts[:, 0:1, :]
    b_rel = base_at_L - base_at_L[:, 0:1, :]
    rel_diff_norm = ((r_rel - b_rel) / L_expand).clamp(-3.0, 3.0)

    r_bend = intrinsic_bend_pts(route_pts)
    b_bend = intrinsic_bend_pts(base_at_L)
    bend_diff = torch.atan2(torch.sin(r_bend - b_bend), torch.cos(r_bend - b_bend))

    wp_feats = torch.cat(
        [
            r_norm,
            b_norm_xy,
            d_norm,
            (signed_perp_m / 10.0).clamp(-3.0, 3.0).unsqueeze(-1),
            (bearing_diff / math.pi).unsqueeze(-1),
            dist_ratio.clamp(0.0, 3.0).unsqueeze(-1),
            corridor_viol.clamp(0.0, 4.0).unsqueeze(-1),
            valid.unsqueeze(1).expand(-1, route_pts.shape[1], 1),
            rel_diff_norm,
            (3.0 * r_bend / math.pi).clamp(-1.5, 1.5).unsqueeze(-1),
            (3.0 * bend_diff / math.pi).clamp(-1.5, 1.5).unsqueeze(-1),
        ],
        dim=-1,
    )

    abs_bearing = bearing_diff.abs() / math.pi
    abs_perp = (signed_perp_m.abs() / 10.0).clamp(0.0, 3.0)
    near_perp = signed_perp_m[:, 0] / 10.0
    far_perp = signed_perp_m[:, -1] / 10.0
    route_bend = (bend_diff.abs().max(dim=-1).values / math.pi).clamp(0.0, 1.0)
    global_feats = torch.stack(
        [
            abs_bearing.mean(dim=-1),
            abs_bearing.max(dim=-1).values,
            abs_perp.mean(dim=-1),
            abs_perp.max(dim=-1).values,
            near_perp.clamp(-3.0, 3.0),
            (far_perp - near_perp).clamp(-3.0, 3.0),
            corridor_viol.mean(dim=-1).clamp(0.0, 4.0),
            route_bend.clamp(0.0, 1.0),
        ],
        dim=-1,
    )
    return wp_feats * valid.unsqueeze(-1), global_feats * valid


def _extract_gate_se2_feats_29(
    wp_feats: torch.Tensor,
    global_disagree: torch.Tensor,
    rt: torch.Tensor,
    rv: torch.Tensor,
    ek_norm: torch.Tensor,
) -> torch.Tensor:
    """29-dim SE(2) route + corridor summary used exclusively by the asymmetric affordance gate."""
    chord = rt[:, -1, :] - rt[:, 0, :]
    chord_norm = torch.sqrt((chord * chord).sum(dim=-1, keepdim=True) + 1e-6)
    chord_unit = torch.where(chord_norm > 1.0, chord / chord_norm.clamp(min=1.0), torch.zeros_like(chord)) * rv
    return torch.cat(
        [
            wp_feats[:, :, 12],        # rel_diff_y (5)
            wp_feats[:, :, 13],        # r_bend (5)
            wp_feats[:, :, 14],        # bend_diff (5)
            chord_unit[:, 1:2],        # chord_y (1)
            wp_feats[:, :, 9],         # corridor_viol (5)
            wp_feats[:, :, 11],        # rel_diff_x (5)
            chord_unit[:, 0:1],        # chord_x (1)
            global_disagree[:, 7:8],   # bend_max (1)
            ek_norm[:, 0:1] * rv,      # v_norm (1)
        ],
        dim=-1,
    )


def rollout_base_action_capped_xy(
    accel: torch.Tensor,
    curv: torch.Tensor,
    v_ego: torch.Tensor,
    *,
    horizon_s: float = 5.0,
    dt: float = 0.1,
    max_abs_psi: float = 0.5 * math.pi,
) -> torch.Tensor:
    """5 s unicycle rollout of `base_action` with heading capped at +/-90 deg so low-speed curves never loop."""
    device = accel.device
    n = int(round(float(horizon_s) / float(dt))) + 1
    t = torch.arange(n, device=device, dtype=torch.float32) * float(dt)
    a = accel.float().clamp(-8.0, 6.0).unsqueeze(-1)
    k = curv.float().clamp(-0.25, 0.25).unsqueeze(-1)
    v0 = v_ego.float().clamp(min=0.0).unsqueeze(-1)
    v = F.relu(v0 + a * t.unsqueeze(0))
    ds = 0.5 * (v[:, 1:] + v[:, :-1]) * float(dt)
    zeros = torch.zeros((v.shape[0], 1), device=device, dtype=torch.float32)
    s = torch.cat([zeros, torch.cumsum(ds, dim=-1)], dim=-1)
    psi = (k * s).clamp(-float(max_abs_psi), float(max_abs_psi))
    psi_mid = 0.5 * (psi[:, 1:] + psi[:, :-1])
    x = torch.cat([zeros, torch.cumsum(torch.cos(psi_mid) * ds, dim=-1)], dim=-1)
    y = torch.cat([zeros, torch.cumsum(torch.sin(psi_mid) * ds, dim=-1)], dim=-1)
    return torch.stack([x, y], dim=-1)


def _unit_seg01(pts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    seg = pts[:, 1, :] - pts[:, 0, :]
    n = torch.sqrt((seg * seg).sum(dim=-1, keepdim=True) + 1e-8)
    ok = n > 0.5
    default = torch.tensor([[1.0, 0.0]], device=pts.device, dtype=pts.dtype).expand_as(seg)
    u = torch.where(ok, seg / n.clamp(min=0.5), default)
    return u, ok.squeeze(-1)


def _chord_unit(pts: torch.Tensor) -> torch.Tensor:
    ch = pts[:, -1, :] - pts[:, 0, :]
    n = torch.sqrt((ch * ch).sum(dim=-1, keepdim=True) + 1e-6)
    return torch.where(n > 1.0, ch / n.clamp(min=1.0), torch.zeros_like(ch))


def extract_zero_leak_disagree_17(
    rt: torch.Tensor,
    ref_at_L: torch.Tensor,
    rv: torch.Tensor,
    lookaheads_m: torch.Tensor,
    ek_norm: torch.Tensor,
    *,
    sign_flip: float = 1.0,
) -> torch.Tensor:
    """Rank-1 zero-leak, sign-monotone, clamp-free 17-dim SE(2) disagreement between `rt` and `ref_at_L`.

    Odd channels (7 dims; negated under `sign_flip=-1.0`, bit-exact 0.0 whenever `rt == ref_at_L`
    or `rv == 0`, sealing the `r_bend - bend_diff = b_bend` nullspace leak):
      - `rel_diff_y` (5): translation-invariant `(r_rel_y - ref_rel_y) / L`
      - `hdg_diff_01` (1): clamp-free vector `atan2(t_ref x t_r, t_ref . t_r)` on segment 0->1
      - `chord_diff_y` (1): translation-invariant unit-chord lateral difference `ch_r_y - ch_ref_y`
    Even channels (10 dims; invariant under `sign_flip`):
      - `rel_diff_x` (5), `|bend_diff[:, 2:]|` (3), `bend_diff_max` (1), `v_norm` (1).
    """
    s = float(sign_flip)
    L = lookaheads_m.to(device=rt.device, dtype=rt.dtype).view(1, -1, 1)
    r_rel = rt - rt[:, 0:1, :]
    ref_rel = ref_at_L - ref_at_L[:, 0:1, :]
    rel_diff = ((r_rel - ref_rel) / L).clamp(-3.0, 3.0)

    r_bend = intrinsic_bend_pts(rt)
    ref_bend = intrinsic_bend_pts(ref_at_L)
    bend_diff = torch.atan2(torch.sin(r_bend - ref_bend), torch.cos(r_bend - ref_bend))

    u_r, ok_r = _unit_seg01(rt)
    u_ref, ok_ref = _unit_seg01(ref_at_L)
    cross = u_ref[:, 0] * u_r[:, 1] - u_ref[:, 1] * u_r[:, 0]
    dot = u_ref[:, 0] * u_r[:, 0] + u_ref[:, 1] * u_r[:, 1]
    hdg_diff_01 = torch.where(ok_r & ok_ref, torch.atan2(cross, dot), torch.zeros_like(cross)).unsqueeze(-1)

    ch_r = _chord_unit(rt)
    ch_ref = _chord_unit(ref_at_L)
    chord_diff_y = (ch_r[:, 1:2] - ch_ref[:, 1:2]).clamp(-2.0, 2.0)

    odd_rel_y = (rel_diff[:, :, 1] * s) * rv
    odd_hdg01 = ((2.0 * hdg_diff_01 / math.pi).clamp(-1.5, 1.5) * s) * rv
    odd_chord_y = (chord_diff_y * s) * rv

    even_rel_x = rel_diff[:, :, 0] * rv
    even_abs_bend = ((3.0 * bend_diff[:, 2:].abs() / math.pi).clamp(0.0, 1.5)) * rv
    even_bend_max = ((bend_diff.abs().max(dim=-1, keepdim=True).values / math.pi).clamp(0.0, 1.0)) * rv
    v_norm = ek_norm[:, 0:1] * rv
    return torch.cat([odd_rel_y, odd_hdg01, odd_chord_y, even_rel_x, even_abs_bend, even_bend_max, v_norm], dim=-1)


# ---------------------------------------------------------------------------
# Odd-Even Shielded-Vision FiLM SE(2) Route Adapter (~823,941 params)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RouteAdapterConfig:
    """Hyperparameters for `OddEvenFiLMRouteAdapter` (v6.2 Zero-Leak Dual-Disagreement default)."""

    d_model: int = 128
    n_heads: int = 4
    n_vis_layers: int = 1
    n_dec_layers: int = 1
    vis_ffn_mult: int = 3
    dec_ffn_mult: int = 4
    route_bottleneck_dim: int = 64
    dropout: float = 0.20
    ego_kin_dropout_p: float = 0.25
    vis_dropout_p: float = 0.30
    adapt_accel: bool = True
    decoupled_launch: bool = True
    launch_v_thresh_mps: float = 1.35
    launch_v_slope: float = 5.0
    max_route_decel_mps2: float = 4.0
    max_route_accel_mps2: float = 1.5
    min_lat_accel_speed_mps: float = 3.0
    max_delta_lat_accel_mps2: float = 5.0
    spatial_tokens: int = SPATIAL_TOKENS
    temporal_slots: int = TEMPORAL_SLOTS
    token_dim: int = TOKEN_DIM
    scene_summary_dim: int = SCENE_SUMMARY_DIM
    ego_kin_dim: int = EGO_KIN_DIM
    route_lookaheads_m: tuple[float, ...] = ROUTE_LOOKAHEADS_M

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AdapterOutput:
    """Structured residual and adapted trajectory outputs of `OddEvenFiLMRouteAdapter`."""

    delta_plan_xy: torch.Tensor          # (B, 33, 2)
    delta_plan_v: torch.Tensor           # (B, 33)
    delta_action_accel: torch.Tensor     # (B,)
    delta_action_curv: torch.Tensor      # (B,)
    adapted_plan_xy: torch.Tensor        # (B, 33, 2)
    adapted_plan_v: torch.Tensor         # (B, 33)
    adapted_action_accel: torch.Tensor   # (B,)
    adapted_action_curv: torch.Tensor    # (B,)
    route_trust_gate: torch.Tensor       # (B,) in [0, 1]
    gate_logit: torch.Tensor             # (B,)
    delta_action_lat_accel: torch.Tensor  # (B,) ISO +left m/s^2
    aux_vis_turn_logit: torch.Tensor     # (B,) pure-vision turn affordance logit


class _PreLNSelfAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class _PreLNCrossDecBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm_sa = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q: torch.Tensor,
        mem: torch.Tensor,
        mem_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hq = self.norm_sa(q)
        sa_out, _ = self.self_attn(hq, hq, hq, need_weights=False)
        q = q + sa_out
        hq2 = self.norm_q(q)
        hmem = self.norm_kv(mem)
        ca_out, _ = self.cross_attn(
            hq2, hmem, hmem, key_padding_mask=mem_key_padding_mask, need_weights=False
        )
        q = q + ca_out
        q = q + self.ffn(self.norm_ffn(q))
        return q


class OddEvenFiLMRouteAdapter(nn.Module):
    """Zero-leak dual-disagreement Odd-Even FiLM SE(2) route adapter (~823,941 params)."""

    def __init__(self, cfg: RouteAdapterConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or RouteAdapterConfig()
        d = int(self.cfg.d_model)
        d_r = int(self.cfg.route_bottleneck_dim)
        n_h = int(self.cfg.n_heads)
        drop = float(self.cfg.dropout)

        self.register_buffer(
            "lookaheads_m",
            torch.tensor(self.cfg.route_lookaheads_m, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "edge_x_m",
            torch.tensor(SCENE_X_SAMPLE_M, dtype=torch.float32),
            persistent=False,
        )
        # Unit-variance alternating fill prevents 1/sqrt(eps) LayerNorm gradient spikes on zero slots.
        tm_safe_fill = torch.ones((1, 1, int(self.cfg.token_dim)), dtype=torch.float32)
        tm_safe_fill[:, :, 1::2] = -1.0
        self.register_buffer("_tm_safe_fill", tm_safe_fill, persistent=False)

        # 1. Frozen visual spatial + temporal encoders.
        self.spatial_proj = nn.Sequential(
            nn.LayerNorm(self.cfg.token_dim),
            nn.Linear(self.cfg.token_dim, d),
            nn.LayerNorm(d),
        )
        self.temporal_proj = nn.Sequential(
            nn.LayerNorm(self.cfg.token_dim),
            nn.Linear(self.cfg.token_dim, d),
            nn.LayerNorm(d),
        )
        self.spatial_pos = nn.Parameter(torch.randn(1, self.cfg.spatial_tokens, d) * 0.02)
        self.temporal_pos = nn.Parameter(torch.randn(1, self.cfg.temporal_slots, d) * 0.02)
        self.vis_blocks = nn.ModuleList(
            [
                _PreLNSelfAttnBlock(d, n_h, d * int(self.cfg.vis_ffn_mult), drop)
                for _ in range(int(self.cfg.n_vis_layers))
            ]
        )

        # 2. Base plan, physically scaled split scene summary, and ego kinematics encoders.
        self.base_plan_enc = nn.Sequential(
            nn.Linear(IDX_N * 3 + 2, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.ego_enc = nn.Sequential(
            nn.Linear(self.cfg.ego_kin_dim, d // 2),
            nn.LayerNorm(d // 2),
            nn.GELU(),
            nn.Linear(d // 2, d),
            nn.LayerNorm(d),
        )
        self.road_geom_enc = nn.Sequential(
            nn.Linear(62, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.scene_dyn_enc = nn.Sequential(
            nn.Linear(126, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # 3. Shielded pure-visual decoder (zero route tokens): [q_plan_v, q_act_v, q_gate_v].
        self.vis_queries = nn.Parameter(torch.randn(1, 3, d) * 0.02)
        self.vis_dec_blocks = nn.ModuleList(
            [
                _PreLNCrossDecBlock(d, n_h, d * int(self.cfg.dec_ffn_mult), drop)
                for _ in range(int(self.cfg.n_dec_layers))
            ]
        )
        self.vis_dec_norm = nn.LayerNorm(d)
        self.aux_vis_turn_head = nn.Linear(d, 1)

        # 4. Separate gate bottleneck (29-dim) and dual rank-1 zero-leak disagreement bottlenecks (17-dim each).
        self.route_bottleneck = nn.Sequential(
            nn.Linear(29, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(128, d_r),
            nn.LayerNorm(d_r),
            nn.GELU(),
        )
        self.route_bottleneck_plan = nn.Sequential(
            nn.Linear(17, d_r * 2),
            nn.LayerNorm(d_r * 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_r * 2, d_r),
            nn.LayerNorm(d_r),
            nn.GELU(),
        )
        self.route_bottleneck_act = nn.Sequential(
            nn.Linear(17, d_r * 2),
            nn.LayerNorm(d_r * 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_r * 2, d_r),
            nn.LayerNorm(d_r),
            nn.GELU(),
        )

        # 5. Bounded multiplicative FiLM generators (gamma in [0.5, 1.5], zero-init -> 1.0 at step 0).
        self.plan_film_gen = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d // 2, d_r),
        )
        self.act_film_gen = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d // 2, d_r),
        )
        nn.init.zeros_(self.plan_film_gen[-1].weight)
        nn.init.zeros_(self.plan_film_gen[-1].bias)
        nn.init.zeros_(self.act_film_gen[-1].weight)
        nn.init.zeros_(self.act_film_gen[-1].bias)

        # 6. Asymmetric bilinear visual-affordance gate.
        self.gate_vis_proj = nn.Linear(d, d_r)
        self.gate_head = nn.Sequential(
            nn.Linear(d + d_r * 2, d // 2),
            nn.LayerNorm(d // 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d // 2, 1),
        )

        # 7. Odd-Even residual heads (evaluated at +u and -u; zero-init final linear layers).
        self.plan_unified_trunk = nn.Sequential(
            nn.Linear(d_r * 2, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.plan_unified_out = nn.Linear(d, (IDX_N - 1) * 3)
        self.action_unified_trunk = nn.Sequential(
            nn.Linear(d_r * 2 + 8, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d, d // 2),
            nn.LayerNorm(d // 2),
            nn.GELU(),
        )
        self.action_unified_out = nn.Linear(d // 2, 2)

        # 8. Decoupled low-speed standstill launch head (no LayerNorm(5), independent of route_trust_gate).
        if self.cfg.decoupled_launch:
            l_fc0 = nn.Linear(5, 32)
            l_fc1 = nn.Linear(32, 1)
            nn.init.zeros_(l_fc1.weight)
            nn.init.zeros_(l_fc1.bias)
            self.launch_lon_mlp: nn.Sequential | None = nn.Sequential(l_fc0, nn.GELU(), l_fc1)
        else:
            self.launch_lon_mlp = None

        nn.init.zeros_(self.plan_unified_out.weight)
        nn.init.zeros_(self.plan_unified_out.bias)
        nn.init.zeros_(self.action_unified_out.weight)
        nn.init.zeros_(self.action_unified_out.bias)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_vision_context(
        self,
        spatial_tokens: torch.Tensor,
        temporal_tokens: torch.Tensor,
        base_plan: torch.Tensor,
        base_action: torch.Tensor,
        scene_summary: torch.Tensor,
        ego_kin: torch.Tensor,
        *,
        apply_ego_dropout: bool = True,
        apply_vis_dropout: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode route-independent shielded visual and kinematic context once (reusable across paired routes)."""
        bsz = spatial_tokens.shape[0]
        device = spatial_tokens.device
        dtype = self.spatial_pos.dtype

        sp = spatial_tokens.to(device=device, dtype=dtype)
        tm = temporal_tokens.to(device=device, dtype=dtype)
        bp = base_plan.to(device=device, dtype=dtype)
        ba = base_action.to(device=device, dtype=dtype)
        sc = scene_summary.to(device=device, dtype=dtype)
        ek = ego_kin.to(device=device, dtype=dtype)

        use_vis_drop = apply_ego_dropout if apply_vis_dropout is None else bool(apply_vis_dropout)
        if use_vis_drop and self.training and float(self.cfg.vis_dropout_p) > 0.0:
            p_drop = float(self.cfg.vis_dropout_p)
            tok_keep = (torch.rand(sp.shape[:2], device=device) >= p_drop).unsqueeze(-1).to(dtype=dtype)
            whole_keep = (torch.rand((bsz, 1, 1), device=device) >= 0.15).to(dtype=dtype)
            sp = (sp + 0.05 * torch.randn_like(sp)) * tok_keep * whole_keep
            tm_nz = (tm.abs().amax(dim=-1, keepdim=True) > 1e-4).to(dtype=dtype)
            tm = (tm + 0.05 * torch.randn_like(tm) * tm_nz) * whole_keep

        if apply_ego_dropout and self.training and self.cfg.ego_kin_dropout_p > 0.0:
            keep = (
                torch.rand((bsz, 1), device=device, dtype=dtype) >= float(self.cfg.ego_kin_dropout_p)
            ).to(dtype=dtype)
            ek = torch.cat([ek[:, 0:1], ek[:, 1:3] * keep], dim=-1)

        sp_tok = self.spatial_proj(sp) + self.spatial_pos
        tm_valid = tm.abs().amax(dim=-1, keepdim=True) > 1e-4
        tm_safe = torch.where(tm_valid, tm, self._tm_safe_fill.to(device=device, dtype=dtype).expand_as(tm))
        tm_tok = (self.temporal_proj(tm_safe) + self.temporal_pos) * tm_valid.to(dtype=dtype)
        vis_mem = torch.cat([sp_tok, tm_tok], dim=1)
        for blk in self.vis_blocks:
            vis_mem = blk(vis_mem)

        bp_norm = torch.stack(
            [
                (bp[:, :, 0] / 100.0).clamp(-2.0, 3.0),
                (bp[:, :, 1] / 20.0).clamp(-3.0, 3.0),
                (bp[:, :, 2] / 30.0).clamp(0.0, 2.0),
            ],
            dim=-1,
        ).reshape(bsz, IDX_N * 3)
        ba_norm = torch.stack(
            [
                (ba[:, 0] / 5.0).clamp(-3.0, 3.0),
                (ba[:, 1] * 50.0).clamp(-5.0, 5.0),
            ],
            dim=-1,
        )
        ek_norm = torch.stack(
            [
                (ek[:, 0] / 30.0).clamp(0.0, 2.0),
                ek[:, 1].clamp(-2.0, 2.0),
                (ek[:, 2] / 5.0).clamp(-3.0, 3.0),
            ],
            dim=-1,
        )

        sc_road = torch.cat(
            [
                (sc[:, 0:32] / 15.0).clamp(-4.0, 4.0),
                (sc[:, 32:36] / 3.0).clamp(-4.0, 4.0),
                sc[:, 36:44].clamp(0.0, 1.0),
                (sc[:, 44:60] / 15.0).clamp(-4.0, 4.0),
                (sc[:, 60:62] / 3.0).clamp(-4.0, 4.0),
            ],
            dim=-1,
        )
        lead_mu = sc[:, 62:134].reshape(bsz, 3, 6, 4)
        lead_norm = torch.stack(
            [
                (lead_mu[:, :, :, 0] / 50.0).clamp(-1.0, 4.0),
                (lead_mu[:, :, :, 1] / 15.0).clamp(-4.0, 4.0),
                (lead_mu[:, :, :, 2] / 20.0).clamp(-2.0, 3.0),
                (lead_mu[:, :, :, 3] / 5.0).clamp(-3.0, 3.0),
            ],
            dim=-1,
        ).reshape(bsz, 72)
        sc_dyn = torch.cat(
            [
                lead_norm,
                sc[:, 134:137].clamp(0.0, 1.0),
                (sc[:, 137:143] / 5.0).clamp(-4.0, 4.0),
                sc[:, 143:151].clamp(0.0, 1.0),
                sc[:, 151:184].clamp(-3.2, 3.2),
                (sc[:, 184:188] / 3.0).clamp(-4.0, 4.0),
            ],
            dim=-1,
        )

        bp_tok = self.base_plan_enc(torch.cat([bp_norm, ba_norm], dim=-1)).unsqueeze(1)
        road_tok = self.road_geom_enc(sc_road).unsqueeze(1)
        dyn_tok = self.scene_dyn_enc(sc_dyn).unsqueeze(1)
        ek_tok = self.ego_enc(ek_norm).unsqueeze(1)

        vis_ctx_mem = torch.cat([vis_mem, bp_tok, road_tok, dyn_tok, ek_tok], dim=1)
        vis_pad = torch.zeros((bsz, vis_ctx_mem.shape[1]), device=device, dtype=torch.bool)
        n_sp = int(self.cfg.spatial_tokens)
        n_tm = int(self.cfg.temporal_slots)
        vis_pad[:, n_sp : n_sp + n_tm] = ~tm_valid.squeeze(-1)
        q = self.vis_queries.expand(bsz, -1, -1)
        for dec in self.vis_dec_blocks:
            q = dec(q, vis_ctx_mem, mem_key_padding_mask=vis_pad)
        q = self.vis_dec_norm(q)

        return {
            "h_vis_plan": q[:, 0, :],
            "h_vis_act": q[:, 1, :],
            "h_vis_gate": q[:, 2, :],
            "aux_vis_turn_logit": self.aux_vis_turn_head(vis_mem.mean(dim=1)).squeeze(-1),
            "bp": bp,
            "ba": ba,
            "sc": sc,
            "ek": ek,
            "ba_norm": ba_norm,
            "ek_norm": ek_norm,
            "lead_p": sc[:, 134:137].clamp(0.0, 1.0),
        }

    def _decode_odd_even_heads(
        self,
        h_vp: torch.Tensor,
        h_va: torch.Tensor,
        h_rp_pos: torch.Tensor,
        h_rp_neg: torch.Tensor,
        h_ra_pos: torch.Tensor,
        h_ra_neg: torch.Tensor,
        ba_norm: torch.Tensor,
        ek_norm: torch.Tensor,
        lead_p: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = h_vp.shape[0]
        p_gamma = 1.0 + 0.5 * torch.tanh(self.plan_film_gen(h_vp))
        a_gamma = 1.0 + 0.5 * torch.tanh(self.act_film_gen(h_va))

        plan_pos = self.plan_unified_out(
            self.plan_unified_trunk(torch.cat([h_rp_pos, p_gamma * h_rp_pos], dim=-1))
        ).view(bsz, IDX_N - 1, 3)
        plan_neg = self.plan_unified_out(
            self.plan_unified_trunk(torch.cat([h_rp_neg, p_gamma * h_rp_neg], dim=-1))
        ).view(bsz, IDX_N - 1, 3)
        act_pos = self.action_unified_out(
            self.action_unified_trunk(torch.cat([h_ra_pos, a_gamma * h_ra_pos, ba_norm, ek_norm, lead_p], dim=-1))
        )
        act_neg = self.action_unified_out(
            self.action_unified_trunk(torch.cat([h_ra_neg, a_gamma * h_ra_neg, ba_norm, ek_norm, lead_p], dim=-1))
        )

        plan_eff = torch.stack(
            [
                0.5 * (plan_pos[:, :, 0] + plan_neg[:, :, 0]),
                0.5 * (plan_pos[:, :, 1] - plan_neg[:, :, 1]),
                0.5 * (plan_pos[:, :, 2] + plan_neg[:, :, 2]),
            ],
            dim=-1,
        )
        act_lon_eff = 0.5 * (act_pos[:, 0] + act_neg[:, 0])
        act_lat_eff = 0.5 * (act_pos[:, 1] - act_neg[:, 1])
        return plan_eff, act_lon_eff, act_lat_eff

    def decode_with_route(
        self,
        vctx: Mapping[str, torch.Tensor],
        route_pts: torch.Tensor,
        route_valid: torch.Tensor,
        *,
        base_plan_orig_dtype: torch.dtype,
        base_action_orig_dtype: torch.dtype,
        return_vis_swap_loss: bool = False,
    ) -> AdapterOutput | tuple[AdapterOutput, torch.Tensor]:
        """Decode coarse route over cached shielded visual context with Zero-Leak Dual-Disagreement Odd-Even."""
        bsz = route_pts.shape[0]
        device = route_pts.device
        dtype = self.spatial_pos.dtype

        rv = route_valid.view(bsz, 1).to(device=device, dtype=dtype).clamp(0.0, 1.0)
        rt = route_pts.to(device=device, dtype=dtype) * rv.unsqueeze(-1)

        bp, ba, sc, ek = vctx["bp"], vctx["ba"], vctx["sc"], vctx["ek"]
        ek_norm, ba_norm, lead_p = vctx["ek_norm"], vctx["ba_norm"], vctx["lead_p"]

        wp_feats, global_disagree = compute_route_plan_disagreement(
            rt, rv, bp, sc, self.lookaheads_m, self.edge_x_m
        )
        se2_gate = _extract_gate_se2_feats_29(wp_feats, global_disagree, rt, rv, ek_norm)
        h_r_gate = self.route_bottleneck(se2_gate) * rv

        h_vp, h_va, h_vg = vctx["h_vis_plan"], vctx["h_vis_act"], vctx["h_vis_gate"]
        vg_proj = self.gate_vis_proj(h_vg)
        gate_logit = self.gate_head(torch.cat([h_vg, h_r_gate, vg_proj * h_r_gate], dim=-1)).squeeze(-1)
        route_trust_gate = torch.sigmoid(gate_logit) * rv.squeeze(-1)

        bp_at_L = sample_plan_at_distances(bp[:, :, :2], self.lookaheads_m)
        ba_xy = rollout_base_action_capped_xy(ba[:, 0], ba[:, 1], ek[:, 0]).to(dtype=dtype)
        ba_at_L = sample_plan_at_distances(ba_xy, self.lookaheads_m)

        se2_p_pos = extract_zero_leak_disagree_17(rt, bp_at_L, rv, self.lookaheads_m, ek_norm, sign_flip=+1.0)
        se2_p_neg = extract_zero_leak_disagree_17(rt, bp_at_L, rv, self.lookaheads_m, ek_norm, sign_flip=-1.0)
        se2_a_pos = extract_zero_leak_disagree_17(rt, ba_at_L, rv, self.lookaheads_m, ek_norm, sign_flip=+1.0)
        se2_a_neg = extract_zero_leak_disagree_17(rt, ba_at_L, rv, self.lookaheads_m, ek_norm, sign_flip=-1.0)

        h_rp_pos = self.route_bottleneck_plan(se2_p_pos) * rv
        h_rp_neg = self.route_bottleneck_plan(se2_p_neg) * rv
        h_ra_pos = self.route_bottleneck_act(se2_a_pos) * rv
        h_ra_neg = self.route_bottleneck_act(se2_a_neg) * rv

        plan_eff, act_lon_eff, act_lat_eff = self._decode_odd_even_heads(
            h_vp, h_va, h_rp_pos, h_rp_neg, h_ra_pos, h_ra_neg, ba_norm, ek_norm, lead_p
        )

        vis_swap_loss = torch.zeros((), device=device, dtype=torch.float32)
        if return_vis_swap_loss and bsz > 1:
            perm = torch.roll(torch.arange(bsz, device=device), shifts=1)
            pl_sw, _, lat_sw = self._decode_odd_even_heads(
                h_vp[perm].detach(),
                h_va[perm].detach(),
                h_rp_pos,
                h_rp_neg,
                h_ra_pos,
                h_ra_neg,
                ba_norm,
                ek_norm,
                lead_p,
            )
            valid_m = (rv.squeeze(-1) > 0.5).float()
            vis_swap_loss = (
                (
                    (lat_sw.float() - act_lat_eff.float().detach()).pow(2)
                    + 0.1 * (pl_sw[:, 10:24, 1].float() - plan_eff[:, 10:24, 1].float().detach()).pow(2).mean(dim=-1)
                )
                * valid_m
            ).sum() / valid_m.sum().clamp(min=1.0)

        delta_plan_tail = route_trust_gate.view(bsz, 1, 1) * plan_eff
        raw_a = route_trust_gate * act_lon_eff
        raw_lat = route_trust_gate * act_lat_eff

        if self.cfg.adapt_accel:
            v_move_gate = torch.sigmoid(
                (ek[:, 0].clamp(min=0.0) - float(self.cfg.launch_v_thresh_mps)) * 3.0
            )
            max_acc = max(float(self.cfg.max_route_accel_mps2), 1e-4)
            max_dec = max(float(self.cfg.max_route_decel_mps2), 1e-4)
            delta_action_accel = (
                torch.where(
                    raw_a >= 0.0,
                    max_acc * torch.tanh(raw_a / max_acc),
                    max_dec * torch.tanh(raw_a / max_dec),
                )
                * v_move_gate
            )
        else:
            delta_action_accel = torch.zeros_like(raw_a)

        if self.cfg.decoupled_launch and self.launch_lon_mlp is not None:
            v_ego_col = ek[:, 0:1].clamp(min=0.0)
            low_speed_gate = torch.sigmoid(
                (float(self.cfg.launch_v_thresh_mps) - v_ego_col) * float(self.cfg.launch_v_slope)
            )
            launch_in = torch.cat(
                [(v_ego_col / 10.0).clamp(0.0, 3.0), (ba[:, 0:1] / 5.0).clamp(-3.0, 3.0), lead_p],
                dim=-1,
            )
            launch_delta = 4.0 * torch.tanh(self.launch_lon_mlp(launch_in) / 4.0) * low_speed_gate
            delta_action_accel = delta_action_accel + launch_delta.squeeze(-1)

        max_alat = float(self.cfg.max_delta_lat_accel_mps2)
        delta_action_lat_accel = max_alat * torch.tanh(raw_lat / max(max_alat, 1e-4))
        v_lat = ek[:, 0].clamp(min=float(self.cfg.min_lat_accel_speed_mps))
        delta_action_curv = delta_action_lat_accel / (v_lat * v_lat)

        zero_head = torch.zeros((bsz, 1, 3), device=device, dtype=delta_plan_tail.dtype)
        delta_plan_full = torch.cat([zero_head, delta_plan_tail], dim=1)
        d_xy = delta_plan_full[:, :, :2].to(dtype=base_plan_orig_dtype)
        d_v = delta_plan_full[:, :, 2].to(dtype=base_plan_orig_dtype)
        d_acc = delta_action_accel.to(dtype=base_action_orig_dtype)
        d_curv = delta_action_curv.to(dtype=base_action_orig_dtype)

        out = AdapterOutput(
            delta_plan_xy=d_xy,
            delta_plan_v=d_v,
            delta_action_accel=d_acc,
            delta_action_curv=d_curv,
            adapted_plan_xy=bp[:, :, :2].to(dtype=base_plan_orig_dtype) + d_xy,
            adapted_plan_v=bp[:, :, 2].to(dtype=base_plan_orig_dtype) + d_v,
            adapted_action_accel=ba[:, 0].to(dtype=base_action_orig_dtype) + d_acc,
            adapted_action_curv=ba[:, 1].to(dtype=base_action_orig_dtype) + d_curv,
            route_trust_gate=route_trust_gate.to(dtype=torch.float32),
            gate_logit=gate_logit.to(dtype=torch.float32),
            delta_action_lat_accel=delta_action_lat_accel.to(dtype=torch.float32),
            aux_vis_turn_logit=vctx["aux_vis_turn_logit"].to(dtype=torch.float32),
        )
        return (out, vis_swap_loss) if return_vis_swap_loss else out

    def forward(
        self,
        spatial_tokens: torch.Tensor,
        temporal_tokens: torch.Tensor,
        base_plan: torch.Tensor,
        base_action: torch.Tensor,
        scene_summary: torch.Tensor,
        ego_kin: torch.Tensor,
        route_pts: torch.Tensor,
        route_valid: torch.Tensor,
        *,
        apply_ego_dropout: bool = True,
        apply_vis_dropout: bool | None = None,
    ) -> AdapterOutput:
        vctx = self.encode_vision_context(
            spatial_tokens,
            temporal_tokens,
            base_plan,
            base_action,
            scene_summary,
            ego_kin,
            apply_ego_dropout=apply_ego_dropout,
            apply_vis_dropout=apply_vis_dropout,
        )
        out = self.decode_with_route(
            vctx,
            route_pts,
            route_valid,
            base_plan_orig_dtype=base_plan.dtype,
            base_action_orig_dtype=base_action.dtype,
        )
        assert isinstance(out, AdapterOutput)
        return out


# ---------------------------------------------------------------------------
# Trajectory Rollout & Deceleration Clamp Utilities (NumPy / PyTorch Parity)
# ---------------------------------------------------------------------------


def limit_decel(t: np.ndarray, xy: np.ndarray, v0: float, max_decel: float = 6.0) -> np.ndarray:
    """Clip along-path distance so a trajectory never demands more than `max_decel` m/s^2."""
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t_stop = float(v0) / float(max_decel)
    s_min = np.where(
        t < t_stop,
        float(v0) * t - 0.5 * float(max_decel) * (t**2),
        float(v0) * t_stop - 0.5 * float(max_decel) * (t_stop**2),
    )
    if np.all(s >= s_min - 1e-6) or s[-1] < 1e-3:
        return xy
    s_new = np.maximum.accumulate(np.maximum(s, s_min))
    end_dir = (xy[-1] - xy[-2]) / seg[-1] if seg[-1] > 1e-6 else np.array([1.0, 0.0])
    out = np.stack([np.interp(s_new, s, xy[:, 0]), np.interp(s_new, s, xy[:, 1])], axis=-1)
    beyond = s_new > s[-1]
    out[beyond] = xy[-1] + np.outer(s_new[beyond] - s[-1], end_dir)
    return out


def action_to_trajectory(
    accel: float,
    curvature_left: float,
    v_ego: float,
    *,
    horizon_s: float = 5.0,
    dt: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll out constant-curvature, constant-acceleration action onto a uniform `(t, xy, yaw)` grid."""
    n = int(round(float(horizon_s) / float(dt))) + 1
    t = np.arange(n, dtype=np.float64) * float(dt)
    v = np.maximum(0.0, float(v_ego) + float(accel) * t)
    s = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * float(dt))])
    psi = float(curvature_left) * s
    x = np.concatenate([[0.0], np.cumsum(np.cos(0.5 * (psi[1:] + psi[:-1])) * np.diff(s))])
    y = np.concatenate([[0.0], np.cumsum(np.sin(0.5 * (psi[1:] + psi[:-1])) * np.diff(s))])
    return t, np.stack([x, y], axis=-1), psi


def rollout_action_xy_torch(
    accel: torch.Tensor,
    curv: torch.Tensor,
    v_ego: torch.Tensor,
    *,
    horizon_s: float = 5.0,
    dt: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch mirror of `action_to_trajectory`, matching NumPy to `< 1e-5 m`."""
    device = accel.device
    n = int(round(float(horizon_s) / float(dt))) + 1
    t = torch.arange(n, device=device, dtype=torch.float32) * float(dt)
    a = accel.float().clamp(-8.0, 6.0).unsqueeze(-1)
    k = curv.float().clamp(-0.25, 0.25).unsqueeze(-1)
    v0 = v_ego.float().clamp(min=0.0).unsqueeze(-1)

    v = F.relu(v0 + a * t.unsqueeze(0))
    ds = 0.5 * (v[:, 1:] + v[:, :-1]) * float(dt)
    zeros = torch.zeros((v.shape[0], 1), device=device, dtype=torch.float32)
    s = torch.cat([zeros, torch.cumsum(ds, dim=-1)], dim=-1)
    psi = k * s
    psi_mid = 0.5 * (psi[:, 1:] + psi[:, :-1])
    x = torch.cat([zeros, torch.cumsum(torch.cos(psi_mid) * ds, dim=-1)], dim=-1)
    y = torch.cat([zeros, torch.cumsum(torch.sin(psi_mid) * ds, dim=-1)], dim=-1)
    return torch.stack([x, y], dim=-1), psi, s
