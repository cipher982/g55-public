"""Invariant unit tests for OddEvenFiLMRouteAdapter (v6.2 Zero-Leak Dual-Disagreement)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from route_adapter.odd_even_adapter import (
    IDX_N,
    OddEvenFiLMRouteAdapter,
    RouteAdapterConfig,
    SCENE_SUMMARY_DIM,
    SPATIAL_TOKENS,
    TEMPORAL_SLOTS,
    TOKEN_DIM,
    T_IDXS,
    action_to_trajectory,
    extract_zero_leak_disagree_17,
    limit_decel,
    rollout_action_xy_torch,
    rollout_base_action_capped_xy,
    sample_plan_at_distances,
)


def _make_batch(bsz: int = 4, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    sp = torch.randn((bsz, SPATIAL_TOKENS, TOKEN_DIM), generator=g)
    tm = torch.randn((bsz, TEMPORAL_SLOTS, TOKEN_DIM), generator=g)
    t = torch.tensor(T_IDXS, dtype=torch.float32)
    v0 = torch.linspace(8.0, 20.0, bsz)
    x = v0[:, None] * t[None, :]
    y = torch.zeros_like(x)
    v = v0[:, None].expand(-1, IDX_N)
    base_plan = torch.stack([x, y, v], dim=-1)
    base_action = torch.stack([torch.zeros(bsz), torch.zeros(bsz)], dim=-1)
    sc = torch.randn((bsz, SCENE_SUMMARY_DIM), generator=g) * 0.2
    sc[:, 134:137] = 0.05  # low lead prob
    ek = torch.stack([v0, torch.zeros(bsz), torch.zeros(bsz)], dim=-1)
    look = torch.tensor([15.0, 30.0, 45.0, 60.0, 80.0], dtype=torch.float32)
    route_pts = torch.stack([look.expand(bsz, -1), torch.zeros((bsz, 5))], dim=-1)
    route_valid = torch.ones(bsz)
    return {
        "spatial_tokens": sp,
        "temporal_tokens": tm,
        "base_plan": base_plan,
        "base_action": base_action,
        "scene_summary": sc,
        "ego_kin": ek,
        "route_pts": route_pts,
        "route_valid": route_valid,
    }


def _randomize_residual_heads(model: OddEvenFiLMRouteAdapter, seed: int = 123) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for head in (
            model.plan_unified_out,
            model.action_unified_out,
            model.plan_film_gen[-1],
            model.act_film_gen[-1],
        ):
            head.weight.copy_(torch.randn(head.weight.shape, generator=g) * 0.2)
            head.bias.copy_(torch.randn(head.bias.shape, generator=g) * 0.2)


def test_parameter_count_and_exact_zero_init_parity() -> None:
    model = OddEvenFiLMRouteAdapter(RouteAdapterConfig())
    assert model.count_parameters() == 823_941
    model.eval()
    b = _make_batch(bsz=3)
    with torch.no_grad():
        out = model(**b)
    assert float(out.delta_plan_xy.abs().max()) == 0.0
    assert float(out.delta_plan_v.abs().max()) == 0.0
    assert float(out.delta_action_accel.abs().max()) == 0.0
    assert float(out.delta_action_curv.abs().max()) == 0.0
    assert float(out.delta_action_lat_accel.abs().max()) == 0.0


def test_exact_none_mode_forward_and_gradient_isolation() -> None:
    model = OddEvenFiLMRouteAdapter(RouteAdapterConfig(decoupled_launch=False))
    _randomize_residual_heads(model)
    model.eval()
    b = _make_batch(bsz=2)
    rt_leaf = (torch.randn((2, 5, 2)) * 50.0).detach().requires_grad_(True)
    b["route_pts"] = rt_leaf
    b["route_valid"] = torch.zeros(2)

    out = model(**b)
    assert float(out.route_trust_gate.detach().abs().max()) == 0.0
    assert float(out.delta_plan_xy.detach().abs().max()) == 0.0
    assert float(out.delta_action_lat_accel.detach().abs().max()) == 0.0

    loss = out.delta_plan_xy.sum() + out.delta_action_lat_accel.sum() + out.delta_action_accel.sum()
    loss.backward()
    assert rt_leaf.grad is not None
    assert float(rt_leaf.grad.abs().max()) == 0.0


def test_zero_leak_on_agreed_hard_curved_roads() -> None:
    """Seals the r_bend - bend_diff = +b_bend nullspace leak to bit-exact 0.00e+00 on hard curves."""
    model = OddEvenFiLMRouteAdapter(RouteAdapterConfig())
    _randomize_residual_heads(model)
    model.eval()
    b = _make_batch(bsz=2)

    # Hard curves: R = 25 m left turn and R = 40 m right turn.
    t = torch.tensor(T_IDXS, dtype=torch.float32)
    v0 = torch.tensor([10.0, 12.0], dtype=torch.float32)
    curv = torch.tensor([1.0 / 25.0, -1.0 / 40.0], dtype=torch.float32)
    s = v0[:, None] * t[None, :]
    psi = curv[:, None] * s
    px = torch.where(curv[:, None].abs() > 1e-6, torch.sin(psi) / curv[:, None], s)
    py = torch.where(curv[:, None].abs() > 1e-6, (1.0 - torch.cos(psi)) / curv[:, None], torch.zeros_like(s))
    b["base_plan"] = torch.stack([px, py, v0[:, None].expand(-1, IDX_N)], dim=-1)
    b["base_action"] = torch.stack([torch.zeros(2), curv], dim=-1)
    b["ego_kin"] = torch.stack([v0, curv * v0, torch.zeros(2)], dim=-1)

    with torch.no_grad():
        # 1. Exact agreed hard curve: bit-exact 0.00e+00 leak on plan head.
        bp_at_L = sample_plan_at_distances(b["base_plan"][:, :, :2], model.lookaheads_m)
        b["route_pts"] = bp_at_L.clone()
        out_plan_exact = model(**b)
        assert float(out_plan_exact.delta_plan_xy[:, :, 1].abs().max()) == 0.0

        # Constant +3.5 m OSM lateral offset on agreed hard curve stays at float32 ULP (< 1e-6 m).
        b["route_pts"] = bp_at_L + torch.tensor([[[0.0, 3.5]]])
        out_plan_shift = model(**b)
        assert float(out_plan_shift.delta_plan_xy[:, :, 1].abs().max()) < 1e-6

        # 2. Exact agreed hard curve for base_action unicycle rollout: bit-exact 0.00e+00 leak on action head.
        ba_xy = rollout_base_action_capped_xy(b["base_action"][:, 0], b["base_action"][:, 1], b["ego_kin"][:, 0])
        ba_at_L = sample_plan_at_distances(ba_xy, model.lookaheads_m)
        b["route_pts"] = ba_at_L.clone()
        out_act_exact = model(**b)
        assert float(out_act_exact.delta_action_lat_accel.abs().max()) == 0.0

        # Constant -4.2 m OSM lateral offset on agreed hard curve stays at float32 ULP (< 1e-6 m/s^2).
        b["route_pts"] = ba_at_L + torch.tensor([[[0.0, -4.2]]])
        out_act_shift = model(**b)
        assert float(out_act_shift.delta_action_lat_accel.abs().max()) < 1e-6


def test_exact_odd_lateral_and_even_longitudinal_symmetry() -> None:
    model = OddEvenFiLMRouteAdapter(RouteAdapterConfig())
    _randomize_residual_heads(model)
    model.eval()
    b = _make_batch(bsz=2)
    # Mirror route across y = 0 against straight base_plan / base_action.
    left_route = torch.tensor(
        [
            [[15.0, 0.5], [30.0, 4.0], [45.0, 12.0], [60.0, 22.0], [80.0, 35.0]],
            [[15.0, 1.0], [30.0, 6.0], [45.0, 16.0], [60.0, 28.0], [80.0, 40.0]],
        ],
        dtype=torch.float32,
    )
    right_route = left_route.clone()
    right_route[:, :, 1] = -right_route[:, :, 1]

    vctx = model.encode_vision_context(
        b["spatial_tokens"], b["temporal_tokens"], b["base_plan"], b["base_action"], b["scene_summary"], b["ego_kin"]
    )
    rv = torch.ones((2, 1))
    bp_at_L = sample_plan_at_distances(vctx["bp"][:, :, :2], model.lookaheads_m)
    ba_xy = rollout_base_action_capped_xy(vctx["ba"][:, 0], vctx["ba"][:, 1], vctx["ek"][:, 0])
    ba_at_L = sample_plan_at_distances(ba_xy, model.lookaheads_m)

    # Evaluate odd-even heads directly (before asymmetric gate) to verify algebraic symmetry.
    def _raw_heads(rt: torch.Tensor):
        hp_p = model.route_bottleneck_plan(extract_zero_leak_disagree_17(rt, bp_at_L, rv, model.lookaheads_m, vctx["ek_norm"], sign_flip=+1.0))
        hp_n = model.route_bottleneck_plan(extract_zero_leak_disagree_17(rt, bp_at_L, rv, model.lookaheads_m, vctx["ek_norm"], sign_flip=-1.0))
        ha_p = model.route_bottleneck_act(extract_zero_leak_disagree_17(rt, ba_at_L, rv, model.lookaheads_m, vctx["ek_norm"], sign_flip=+1.0))
        ha_n = model.route_bottleneck_act(extract_zero_leak_disagree_17(rt, ba_at_L, rv, model.lookaheads_m, vctx["ek_norm"], sign_flip=-1.0))
        return model._decode_odd_even_heads(
            vctx["h_vis_plan"], vctx["h_vis_act"], hp_p, hp_n, ha_p, ha_n, vctx["ba_norm"], vctx["ek_norm"], vctx["lead_p"]
        )

    with torch.no_grad():
        pl_l, lon_l, lat_l = _raw_heads(left_route)
        pl_r, lon_r, lat_r = _raw_heads(right_route)

    assert float(lat_l.abs().max()) > 1e-3
    assert float((lat_l + lat_r).abs().max()) < 1e-5
    assert float((lon_l - lon_r).abs().max()) < 1e-5
    assert float((pl_l[:, :, 1] + pl_r[:, :, 1]).abs().max()) < 1e-5
    assert float((pl_l[:, :, 2] - pl_r[:, :, 2]).abs().max()) < 1e-5


def test_zero_slot_temporal_grad_guard_and_vis_swap_loss() -> None:
    model = OddEvenFiLMRouteAdapter(RouteAdapterConfig())
    _randomize_residual_heads(model)
    model.train()
    b = _make_batch(bsz=4)
    # Simulate clip-start zero slots (first 4 temporal slots all zero).
    b["temporal_tokens"][:, :4, :] = 0.0
    b["route_pts"][:, :, 1] = torch.linspace(0.0, 12.0, 5)[None, :]

    vctx = model.encode_vision_context(
        b["spatial_tokens"], b["temporal_tokens"], b["base_plan"], b["base_action"], b["scene_summary"], b["ego_kin"]
    )
    out, vis_swap_loss = model.decode_with_route(
        vctx,
        b["route_pts"],
        b["route_valid"],
        base_plan_orig_dtype=b["base_plan"].dtype,
        base_action_orig_dtype=b["base_action"].dtype,
        return_vis_swap_loss=True,
    )
    assert torch.isfinite(vis_swap_loss) and float(vis_swap_loss.detach()) >= 0.0
    total = out.delta_action_lat_accel.pow(2).mean() + out.delta_plan_xy.pow(2).mean() + vis_swap_loss
    total.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"
            assert float(p.grad.norm()) < 1e3, f"Exploding gradient in {name}: {float(p.grad.norm())}"


def test_rollout_torch_matches_numpy_and_limit_decel_clamps() -> None:
    accels = [0.0, -2.5, 1.8]
    curvs = [0.0, 0.025, -0.04]
    speeds = [15.0, 8.0, 12.0]
    xy_t, psi_t, _ = rollout_action_xy_torch(
        torch.tensor(accels), torch.tensor(curvs), torch.tensor(speeds), horizon_s=5.0, dt=0.1
    )
    for i, (a, k, v) in enumerate(zip(accels, curvs, speeds)):
        t_np, xy_np, psi_np = action_to_trajectory(a, k, v, horizon_s=5.0, dt=0.1)
        np.testing.assert_allclose(xy_t[i].numpy(), xy_np, atol=1e-5)
        np.testing.assert_allclose(psi_t[i].numpy(), psi_np, atol=1e-5)
        # Benign trajectory is unchanged by limit_decel(6.0).
        np.testing.assert_allclose(limit_decel(t_np, xy_np, v, max_decel=6.0), xy_np, atol=1e-6)

    # An unphysical instant stop from 20 m/s is clamped to <= 6 m/s^2 decel.
    t = np.arange(51, dtype=np.float64) * 0.1
    bad_xy = np.column_stack((np.minimum(t * 20.0, 5.0), np.zeros(51)))
    clamped = limit_decel(t, bad_xy, v0=20.0, max_decel=6.0)
    assert float(clamped[-1, 0]) > 30.0
