"""Standalone reference primitives for coarse-map route geometry and corruption."""

from .route_geometry import (
    CoarseMapRouteCorruptor,
    CoarseMapStepDiagnostics,
    CoarseRouteCorruptionConfig,
    NUM_ROUTE_PTS,
    ROUTE_LOOKAHEADS_M,
    VALID_CORRUPTION_MODES,
    apply_kinematic_gps_lag,
    compute_polyline_tangents_and_normals,
    ego_to_world,
    is_genuine_turn_sample,
    route_curvature_info,
    world_to_ego,
)

__all__ = [
    "CoarseMapRouteCorruptor",
    "CoarseMapStepDiagnostics",
    "CoarseRouteCorruptionConfig",
    "NUM_ROUTE_PTS",
    "ROUTE_LOOKAHEADS_M",
    "VALID_CORRUPTION_MODES",
    "apply_kinematic_gps_lag",
    "compute_polyline_tangents_and_normals",
    "ego_to_world",
    "is_genuine_turn_sample",
    "route_curvature_info",
    "world_to_ego",
]
