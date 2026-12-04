"""Public interface for PathHomFast."""

from .angle import (
    AngleEdgeRecord,
    AngleFiltrationMetadata,
    build_angle_digraph,
    build_angle_point_cloud,
)
from .api import HigherDimensionWarning, PersistentPathHomology
from .limits import PathComplexLimitReport, PathComplexLimits
from .features import (
    BettiCurveFeatures,
    fixed_length_betti_features,
    sample_betti_features,
)
from .low_dimensional import compute_fast_h0, compute_fast_h0_h1
from .model import WeightedDigraph, WeightedEdge
from .omega import (
    ExplicitOmegaPersistenceResult,
    FilteredOmegaBasisData,
    PathExplosionError,
    compute_explicit_omega_persistence,
    snapshot_betti_numbers,
)
from .results import BarcodeInterval, PersistenceDiagnostics, PersistenceResult

__all__ = [
    "AngleEdgeRecord",
    "AngleFiltrationMetadata",
    "BarcodeInterval",
    "BettiCurveFeatures",
    "ExplicitOmegaPersistenceResult",
    "FilteredOmegaBasisData",
    "HigherDimensionWarning",
    "PathComplexLimitReport",
    "PathComplexLimits",
    "PathExplosionError",
    "PersistenceDiagnostics",
    "PersistenceResult",
    "PersistentPathHomology",
    "WeightedDigraph",
    "WeightedEdge",
    "build_angle_digraph",
    "build_angle_point_cloud",
    "compute_explicit_omega_persistence",
    "compute_fast_h0",
    "compute_fast_h0_h1",
    "fixed_length_betti_features",
    "sample_betti_features",
    "snapshot_betti_numbers",
]
