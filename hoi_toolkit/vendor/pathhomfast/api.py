"""High-level hybrid persistent path-homology interface."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable
from dataclasses import replace
from typing import Any
import warnings

from .angle import (
    AngleFiltrationMetadata,
    build_angle_digraph,
    build_angle_point_cloud,
)
from .low_dimensional import compute_fast_h0, compute_fast_h0_h1
from .limits import (
    PathComplexLimitReport,
    PathComplexLimits,
    apply_path_complex_limits,
)
from .model import WeightedDigraph, WeightedEdge
from .omega import (
    ExplicitOmegaPersistenceResult,
    compute_explicit_omega_persistence,
)
from .results import BarcodeInterval, PersistenceDiagnostics, PersistenceResult


class HigherDimensionWarning(UserWarning):
    """Warning emitted before an explicit H2-or-higher computation."""


_HIGHER_DIMENSION_WARNING = (
    "Computing H2 or higher can consume substantial time and memory. "
    "Prefer smaller systems and consider PathComplexLimits; see the "
    "PathHomFast repository document code_complexity_tests/RESULTS.md."
)


def _validate_compute_options(
    max_dimension: int,
    include_diagonal: bool,
    max_paths: int,
    verify_low_dimensions: bool,
) -> None:
    if isinstance(max_dimension, bool) or not isinstance(max_dimension, int):
        raise TypeError("max_dimension must be a non-negative integer")
    if max_dimension < 0:
        raise ValueError("max_dimension must be non-negative")
    if not isinstance(include_diagonal, bool):
        raise TypeError("include_diagonal must be a Boolean")
    if isinstance(max_paths, bool) or not isinstance(max_paths, int):
        raise TypeError("max_paths must be a positive integer")
    if max_paths <= 0:
        raise ValueError("max_paths must be positive")
    if not isinstance(verify_low_dimensions, bool):
        raise TypeError("verify_low_dimensions must be a Boolean")


def _select_intervals(
    intervals: Iterable[BarcodeInterval],
    *,
    dimensions: set[int],
    include_diagonal: bool,
) -> tuple[BarcodeInterval, ...]:
    return tuple(
        interval
        for interval in intervals
        if interval.dimension in dimensions
        and (include_diagonal or interval.birth < interval.death)
    )


def _off_diagonal_signature(
    intervals: Iterable[BarcodeInterval], dimensions: set[int]
) -> Counter[tuple[int, float, float]]:
    return Counter(
        (interval.dimension, interval.birth, interval.death)
        for interval in intervals
        if interval.dimension in dimensions and interval.birth < interval.death
    )


def _limit_diagnostic_notes(
    report: PathComplexLimitReport | None,
) -> tuple[str, ...]:
    if report is None:
        return ()
    if report.truncated:
        constraints = ", ".join(report.binding_constraints) or "the supplied limits"
        return (
            "Path-complex limits retained "
            f"{report.retained_edge_count} of {report.original_edge_count} edges "
            f"through filtration value {report.terminal_filtration_value:g} "
            f"({constraints}).",
            "Infinite bars survive through the retained filtration only; "
            "the discarded suffix was not computed.",
        )
    if report.limits.is_unconstrained:
        return ("The supplied PathComplexLimits object imposed no constraints.",)
    return ("Path-complex limits were nonbinding; the full graph was retained.",)


class PersistentPathHomology:
    """Persistent path homology of one validated weighted directed graph.

    Vertices are present at filtration value zero and an edge is present at
    every threshold greater than or equal to its weight.  The main
    :meth:`compute` method uses the incremental H0/H1 backend and switches to
    the explicit filtered-Omega backend for H2 and higher.
    """

    __slots__ = (
        "_graph",
        "_angle_filtration",
        "_path_complex_limit_report",
    )

    def __init__(
        self,
        graph: WeightedDigraph,
        *,
        angle_filtration: AngleFiltrationMetadata | None = None,
        path_complex_limits: PathComplexLimits | None = None,
    ) -> None:
        if not isinstance(graph, WeightedDigraph):
            raise TypeError("graph must be a WeightedDigraph")
        if angle_filtration is not None and not isinstance(
            angle_filtration, AngleFiltrationMetadata
        ):
            raise TypeError("angle_filtration must be AngleFiltrationMetadata or None")
        if path_complex_limits is not None and not isinstance(
            path_complex_limits, PathComplexLimits
        ):
            raise TypeError("path_complex_limits must be PathComplexLimits or None")
        if path_complex_limits is None:
            limited_graph = graph
            limit_report = None
        else:
            limited_graph, limit_report = apply_path_complex_limits(
                graph,
                path_complex_limits,
            )
        self._graph = limited_graph
        self._angle_filtration = angle_filtration
        self._path_complex_limit_report = limit_report

    @property
    def graph(self) -> WeightedDigraph:
        """The immutable weighted directed graph used by this computation."""

        return self._graph

    @property
    def angle_filtration(self) -> AngleFiltrationMetadata | None:
        """Angular grid metadata, or ``None`` for a non-angular filtration."""

        return self._angle_filtration

    @property
    def path_complex_limit_report(self) -> PathComplexLimitReport | None:
        """Details of applied path-complex limits, if limits were supplied."""

        return self._path_complex_limit_report

    @classmethod
    def from_weighted_edges(
        cls,
        vertices: Iterable[Hashable],
        edges: Iterable[WeightedEdge | Iterable[Any]],
        *,
        path_complex_limits: PathComplexLimits | None = None,
    ) -> PersistentPathHomology:
        """Create an engine from ``(source, target, filtration_weight)`` rows."""

        return cls(
            WeightedDigraph.from_weighted_edges(vertices, edges),
            path_complex_limits=path_complex_limits,
        )

    @classmethod
    def from_point_cloud(
        cls,
        points: Iterable[Iterable[Any]],
        point_weights: Iterable[Any],
        max_distance: Any | None = None,
        equal_weight_policy: str = "both",
        *,
        path_complex_limits: PathComplexLimits | None = None,
    ) -> PersistentPathHomology:
        """Create a distance filtration directed by scalar point weights."""

        return cls(
            WeightedDigraph.from_point_cloud(
                points,
                point_weights,
                max_distance=max_distance,
                equal_weight_policy=equal_weight_policy,
            ),
            path_complex_limits=path_complex_limits,
        )

    @classmethod
    def from_digraph_and_points(
        cls,
        points: Iterable[Iterable[Any]],
        directed_edges: Iterable[Iterable[Any]],
        max_distance: Any | None = None,
        *,
        path_complex_limits: PathComplexLimits | None = None,
    ) -> PersistentPathHomology:
        """Create an engine from explicit directions weighted by distance."""

        return cls(
            WeightedDigraph.from_digraph_and_points(
                points,
                directed_edges,
                max_distance=max_distance,
            ),
            path_complex_limits=path_complex_limits,
        )

    @classmethod
    def from_angle_point_cloud(
        cls,
        points: Iterable[Iterable[Any]],
        point_weights: Iterable[Any],
        angle_step_degrees: Any = 30,
        initial_axes: Iterable[Iterable[Any]] | None = None,
        *,
        path_complex_limits: PathComplexLimits | None = None,
    ) -> PersistentPathHomology:
        """Create an angular-grid filtration of a weighted 3D point cloud.

        Candidate directions use ``point_weight[i] <= point_weight[j]``;
        consequently equal weights produce both directed edges.  Angular grid
        cells are encoded by scalar filtration values starting at one.
        """

        graph, metadata = build_angle_point_cloud(
            points,
            point_weights,
            angle_step_degrees=angle_step_degrees,
            initial_axes=initial_axes,
        )
        return cls(
            graph,
            angle_filtration=metadata,
            path_complex_limits=path_complex_limits,
        )

    @classmethod
    def from_angle_digraph(
        cls,
        points: Iterable[Iterable[Any]],
        directed_edges: Iterable[Iterable[Any]],
        angle_step_degrees: Any = 30,
        initial_axes: Iterable[Iterable[Any]] | None = None,
        *,
        path_complex_limits: PathComplexLimits | None = None,
    ) -> PersistentPathHomology:
        """Create an angular-grid filtration of a predefined 3D digraph."""

        graph, metadata = build_angle_digraph(
            points,
            directed_edges,
            angle_step_degrees=angle_step_degrees,
            initial_axes=initial_axes,
        )
        return cls(
            graph,
            angle_filtration=metadata,
            path_complex_limits=path_complex_limits,
        )

    def compute(
        self,
        max_dimension: int = 1,
        *,
        include_diagonal: bool = False,
        max_paths: int = 100_000,
        verify_low_dimensions: bool = True,
    ) -> PersistenceResult:
        """Compute a hybrid persistent path-homology barcode.

        H0 and H1 always come from the incremental backend.  If
        ``max_dimension >= 2``, the explicit backend is constructed through
        ``Omega_(max_dimension + 1)`` and supplies H2 and higher.  Its H0/H1
        intervals are also compared with the fast result by default.

        Diagonal intervals are internal artifacts of an edgewise refinement
        of simultaneous events and are omitted unless ``include_diagonal`` is
        true.
        """

        _validate_compute_options(
            max_dimension,
            include_diagonal,
            max_paths,
            verify_low_dimensions,
        )
        if max_dimension >= 2:
            warnings.warn(
                _HIGHER_DIMENSION_WARNING,
                HigherDimensionWarning,
                stacklevel=2,
            )
        low_result = (
            compute_fast_h0(self._graph)
            if max_dimension == 0
            else compute_fast_h0_h1(self._graph)
        )
        low_dimensions = {dimension for dimension in (0, 1) if dimension <= max_dimension}
        intervals = list(
            _select_intervals(
                low_result.intervals,
                dimensions=low_dimensions,
                include_diagonal=include_diagonal,
            )
        )
        diagnostics = low_result.diagnostics

        if max_dimension >= 2:
            explicit = compute_explicit_omega_persistence(
                self._graph,
                max_dimension=max_dimension,
                max_paths=max_paths,
            )
            if verify_low_dimensions:
                fast_signature = _off_diagonal_signature(
                    low_result.intervals, {0, 1}
                )
                explicit_signature = _off_diagonal_signature(
                    explicit.intervals, {0, 1}
                )
                if fast_signature != explicit_signature:
                    raise RuntimeError(
                        "the fast H0/H1 barcode did not agree with the explicit "
                        "filtered-Omega cross-check"
                    )

            intervals.extend(
                _select_intervals(
                    explicit.intervals,
                    dimensions=set(range(2, max_dimension + 1)),
                    include_diagonal=include_diagonal,
                )
            )
            diagnostics = replace(
                diagnostics,
                notes=diagnostics.notes
                + (
                    "H2 and higher use explicit filtration-compatible Omega bases.",
                    "Explicit backend enumerated "
                    f"{sum(explicit.allowed_path_counts)} allowed paths and "
                    f"{sum(explicit.compatible_basis_counts)} Omega generators.",
                    "Fast H0/H1 was checked against the explicit backend."
                    if verify_low_dimensions
                    else "Fast H0/H1 cross-check was disabled by the caller.",
                ),
            )

        limit_notes = _limit_diagnostic_notes(self._path_complex_limit_report)
        if limit_notes:
            diagnostics = replace(
                diagnostics,
                notes=diagnostics.notes + limit_notes,
            )

        return PersistenceResult(
            intervals=intervals,
            diagnostics=diagnostics,
            max_dimension=max_dimension,
        )

    def compute_reference(
        self,
        max_dimension: int = 1,
        *,
        include_diagonal: bool = False,
        max_paths: int = 100_000,
    ) -> PersistenceResult:
        """Compute every requested dimension with the explicit Omega backend.

        This slower entry point is useful for small-input validation and for
        comparing the hybrid result with the traditional construction.
        """

        _validate_compute_options(
            max_dimension,
            include_diagonal,
            max_paths,
            True,
        )
        if max_dimension >= 2:
            warnings.warn(
                _HIGHER_DIMENSION_WARNING,
                HigherDimensionWarning,
                stacklevel=2,
            )
        explicit: ExplicitOmegaPersistenceResult = (
            compute_explicit_omega_persistence(
                self._graph,
                max_dimension=max_dimension,
                max_paths=max_paths,
            )
        )
        intervals = _select_intervals(
            explicit.intervals,
            dimensions=set(range(max_dimension + 1)),
            include_diagonal=include_diagonal,
        )
        diagnostics = PersistenceDiagnostics(
            vertex_count=len(self._graph.vertices),
            edge_count=len(self._graph.edges),
            critical_weight_count=len(
                {edge.weight for edge in self._graph.edges}
            ),
            h0_backend="explicit_filtered_omega",
            h1_backend="explicit_filtered_omega",
            coefficient_field="GF(2)",
            notes=(
                "All requested dimensions use explicit filtration-compatible Omega bases.",
                f"Enumerated {sum(explicit.allowed_path_counts)} allowed paths.",
                "Raw diagonal intervals retained."
                if include_diagonal
                else "Diagonal intervals omitted.",
            ),
        )
        limit_notes = _limit_diagnostic_notes(self._path_complex_limit_report)
        if limit_notes:
            diagnostics = replace(
                diagnostics,
                notes=diagnostics.notes + limit_notes,
            )
        return PersistenceResult(
            intervals=intervals,
            diagnostics=diagnostics,
            max_dimension=max_dimension,
        )


__all__ = ["HigherDimensionWarning", "PersistentPathHomology"]
