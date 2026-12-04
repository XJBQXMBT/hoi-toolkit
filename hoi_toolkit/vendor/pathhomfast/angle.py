"""Angular-grid filtrations for three-dimensional directed graphs.

The filtration samples a nested angular grid and adds each directed edge at
the first grid cell that contains its direction.  The grid order is total, so
it can be encoded by ordinary scalar filtration values ``1, 2, ...``.  Once
those values have been assigned, the same persistent path-homology algorithms
used by distance filtrations apply without modification.

Degenerate axis construction is reported explicitly instead of allowing NaNs
to pass silently through the filtration.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math
import operator
from typing import Any

from .model import WeightedDigraph, WeightedEdge, _finite_float, _materialize_points


Vector3 = tuple[float, float, float]
AngleThreshold = tuple[int, int]


def _validate_angle_step(value: Any) -> int:
    """Return a positive integer step that closes the 180-degree grid."""

    if isinstance(value, bool):
        raise TypeError("angle_step_degrees must be an integer, not a Boolean")
    try:
        step = operator.index(value)
    except TypeError as exc:
        raise TypeError("angle_step_degrees must be an integer") from exc
    if step <= 0 or step > 180:
        raise ValueError("angle_step_degrees must be between 1 and 180")
    if 180 % step:
        raise ValueError(
            "angle_step_degrees must divide 180 so the angular filtration is complete"
        )
    return step


def _validate_three_dimensional_points(
    points: Iterable[Iterable[Any]],
) -> tuple[Vector3, ...]:
    coordinates = _materialize_points(points)
    if len(coordinates) < 2:
        raise ValueError("an angle filtration requires at least two points")
    if len(coordinates[0]) != 3:
        raise ValueError("angle filtrations require three-dimensional points")
    return coordinates  # type: ignore[return-value]


def _dot(first: Vector3, second: Vector3) -> float:
    return sum(left * right for left, right in zip(first, second))


def _norm(vector: Vector3) -> float:
    return math.sqrt(_dot(vector, vector))


def _subtract(first: Vector3, second: Vector3) -> Vector3:
    return (
        first[0] - second[0],
        first[1] - second[1],
        first[2] - second[2],
    )


def _negate(vector: Vector3) -> Vector3:
    return (-vector[0], -vector[1], -vector[2])


def _cross(first: Vector3, second: Vector3) -> Vector3:
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _vector_angle(first: Vector3, second: Vector3) -> float:
    first_norm = _norm(first)
    second_norm = _norm(second)
    if first_norm == 0.0 or second_norm == 0.0:
        raise ValueError("an angle is undefined for a zero-length vector")
    cosine = _dot(first, second) / (first_norm * second_norm)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _angle_grid(step: int) -> tuple[AngleThreshold, ...]:
    return tuple(
        (polar_threshold, azimuth_threshold + hemisphere_offset)
        for polar_threshold in range(step, 181, step)
        for hemisphere_offset in (0, 180)
        for azimuth_threshold in range(step, 181, step)
    )


def _materialize_initial_axes(
    initial_axes: Iterable[Iterable[Any]],
) -> tuple[Vector3, Vector3, Vector3]:
    if isinstance(initial_axes, (str, bytes, bytearray)):
        raise TypeError("initial_axes must contain x, y, and z vectors")
    try:
        raw_axes = tuple(initial_axes)
    except TypeError as exc:
        raise TypeError("initial_axes must contain x, y, and z vectors") from exc
    if len(raw_axes) != 3:
        raise ValueError("initial_axes must contain exactly three vectors")

    axes: list[Vector3] = []
    for axis_index, raw_axis in enumerate(raw_axes):
        if isinstance(raw_axis, (str, bytes, bytearray)):
            raise TypeError(f"initial_axes[{axis_index}] must be a coordinate vector")
        try:
            raw_coordinates = tuple(raw_axis)
        except TypeError as exc:
            raise TypeError(
                f"initial_axes[{axis_index}] must be a coordinate vector"
            ) from exc
        if len(raw_coordinates) != 3:
            raise ValueError(f"initial_axes[{axis_index}] must have three coordinates")
        axis: Vector3 = tuple(  # type: ignore[assignment]
            _finite_float(
                coordinate,
                label=f"initial_axes[{axis_index}][{coordinate_index}]",
            )
            for coordinate_index, coordinate in enumerate(raw_coordinates)
        )
        if _norm(axis) == 0.0:
            raise ValueError(f"initial_axes[{axis_index}] must be nonzero")
        axes.append(axis)
    return axes[0], axes[1], axes[2]


def _derive_initial_axes(
    points: tuple[Vector3, ...],
    edge_vectors: tuple[Vector3, ...],
) -> tuple[Vector3, Vector3, Vector3]:
    axis_x: Vector3 = (
        math.fsum(vector[0] for vector in edge_vectors),
        math.fsum(vector[1] for vector in edge_vectors),
        math.fsum(vector[2] for vector in edge_vectors),
    )
    if _norm(axis_x) == 0.0:
        raise ValueError(
            "the angle x-axis is zero because the directed edge vectors "
            "cancel; provide explicit initial_axes"
        )

    farthest_pair: tuple[int, int] | None = None
    farthest_distance = 0.0
    for first in range(len(points) - 1):
        for second in range(first + 1, len(points)):
            distance = math.dist(points[first], points[second])
            if distance > farthest_distance:
                farthest_distance = distance
                farthest_pair = (first, second)
    if farthest_pair is None or farthest_distance == 0.0:
        raise ValueError("the angle axes are undefined for coincident points")

    first, second = farthest_pair
    axis_y = _subtract(points[first], points[second])
    if _vector_angle(axis_x, axis_y) >= 90.0:
        axis_y = _negate(axis_y)
    axis_z = _cross(axis_x, axis_y)
    scale = _norm(axis_x) * _norm(axis_y)
    if _norm(axis_z) <= 1e-15 * scale:
        raise ValueError(
            "the angle axes are degenerate because the edge-sum and "
            "farthest-pair directions are collinear; provide explicit initial_axes"
        )
    axis_y = _cross(axis_x, axis_z)
    return axis_x, axis_y, axis_z


def _edge_angles(
    edge_vector: Vector3,
    axes: tuple[Vector3, Vector3, Vector3],
) -> tuple[float, float] | None:
    axis_x, axis_y, axis_z = axes
    polar = _vector_angle(edge_vector, axis_z)
    projected_cross = _cross(edge_vector, axis_z)
    if _norm(projected_cross) == 0.0:
        # An edge parallel to the z-axis has undefined azimuth and therefore
        # never satisfies a sampled angular threshold. Represent that outcome
        # explicitly rather than allowing NaNs into the weighted graph.
        return None
    cross_angle = _vector_angle(projected_cross, axis_x)
    hemisphere_flag = math.floor(_vector_angle(edge_vector, axis_y) / 90.0)
    return polar, cross_angle + 180.0 * hemisphere_flag


def _first_filtration_step(
    polar: float,
    azimuth: float,
    *,
    angle_step: int,
    grid: tuple[AngleThreshold, ...],
) -> int | None:
    for index, (polar_threshold, azimuth_threshold) in enumerate(grid, start=1):
        if polar < polar_threshold or (
            polar <= polar_threshold
            and polar > polar_threshold - angle_step
            and azimuth <= azimuth_threshold
        ):
            return index
    return None


@dataclass(frozen=True, slots=True)
class AngleEdgeRecord:
    """Angular coordinates and scalar filtration step of one candidate edge."""

    source: int
    target: int
    polar_angle_degrees: float | None
    azimuth_angle_degrees: float | None
    filtration_step: int | None


@dataclass(frozen=True, slots=True)
class AngleFiltrationMetadata:
    """Geometry metadata for a scalarized angular-grid filtration.

    ``filtration_grid[k - 1]`` gives the pair
    ``(polar_threshold, azimuth_threshold)`` represented by scalar filtration
    value ``k``. An edge with ``filtration_step=None`` has undefined angular
    coordinates and is absent from every sampled snapshot.
    """

    angle_step_degrees: int
    initial_axis_x: Vector3
    initial_axis_y: Vector3
    initial_axis_z: Vector3
    filtration_grid: tuple[AngleThreshold, ...]
    edge_records: tuple[AngleEdgeRecord, ...]
    axes_source: str

    @property
    def step_count(self) -> int:
        return len(self.filtration_grid)

    @property
    def filtration_scales(self) -> tuple[float, ...]:
        """One-based scalar values at which to sample a Betti table."""

        return tuple(float(index) for index in range(1, self.step_count + 1))

    @property
    def assigned_edge_count(self) -> int:
        return sum(record.filtration_step is not None for record in self.edge_records)

    @property
    def unassigned_edges(self) -> tuple[AngleEdgeRecord, ...]:
        return tuple(
            record for record in self.edge_records if record.filtration_step is None
        )

    def threshold_at(self, filtration_step: Any) -> AngleThreshold:
        """Map a one-based scalar filtration value back to angular thresholds."""

        if isinstance(filtration_step, bool):
            raise TypeError("filtration_step must be an integer")
        try:
            index = operator.index(filtration_step)
        except TypeError as exc:
            raise TypeError("filtration_step must be an integer") from exc
        if index < 1 or index > self.step_count:
            raise ValueError(
                f"filtration_step must be between 1 and {self.step_count}"
            )
        return self.filtration_grid[index - 1]


def _build_angle_graph(
    points: tuple[Vector3, ...],
    candidate_edges: tuple[tuple[int, int], ...],
    *,
    angle_step_degrees: Any,
    initial_axes: Iterable[Iterable[Any]] | None,
) -> tuple[WeightedDigraph, AngleFiltrationMetadata]:
    step = _validate_angle_step(angle_step_degrees)
    grid = _angle_grid(step)
    edge_vectors = tuple(
        _subtract(points[target], points[source])
        for source, target in candidate_edges
    )
    if not edge_vectors:
        raise ValueError("an angle filtration requires at least one directed edge")
    if initial_axes is None:
        axes = _derive_initial_axes(points, edge_vectors)
        axes_source = "derived"
    else:
        axes = _materialize_initial_axes(initial_axes)
        axes_source = "caller_supplied"

    records: list[AngleEdgeRecord] = []
    weighted_edges: list[WeightedEdge] = []
    for (source, target), edge_vector in zip(candidate_edges, edge_vectors):
        angles = _edge_angles(edge_vector, axes)
        if angles is None:
            record = AngleEdgeRecord(source, target, None, None, None)
        else:
            polar, azimuth = angles
            filtration_step = _first_filtration_step(
                polar,
                azimuth,
                angle_step=step,
                grid=grid,
            )
            record = AngleEdgeRecord(
                source,
                target,
                polar,
                azimuth,
                filtration_step,
            )
            if filtration_step is not None:
                weighted_edges.append(
                    WeightedEdge(source, target, float(filtration_step))
                )
        records.append(record)

    metadata = AngleFiltrationMetadata(
        angle_step_degrees=step,
        initial_axis_x=axes[0],
        initial_axis_y=axes[1],
        initial_axis_z=axes[2],
        filtration_grid=grid,
        edge_records=tuple(records),
        axes_source=axes_source,
    )
    return WeightedDigraph(range(len(points)), weighted_edges), metadata


def build_angle_point_cloud(
    points: Iterable[Iterable[Any]],
    point_weights: Iterable[Any],
    *,
    angle_step_degrees: Any = 30,
    initial_axes: Iterable[Iterable[Any]] | None = None,
) -> tuple[WeightedDigraph, AngleFiltrationMetadata]:
    """Build a point-weight-directed angular-grid filtration.

    An ordered edge ``i -> j`` is a candidate exactly when
    ``point_weights[i] <= point_weights[j]``.  Equal point weights therefore
    produce reciprocal edges.
    """

    coordinates = _validate_three_dimensional_points(points)
    if isinstance(point_weights, (str, bytes, bytearray)):
        raise TypeError("point_weights must be an iterable of real numbers")
    try:
        raw_weights = tuple(point_weights)
    except TypeError as exc:
        raise TypeError("point_weights must be an iterable of real numbers") from exc
    if len(raw_weights) != len(coordinates):
        raise ValueError(
            "point_weights must contain exactly one value per point; "
            f"received {len(raw_weights)} weights for {len(coordinates)} points"
        )
    weights = tuple(
        _finite_float(value, label=f"point_weights[{index}]")
        for index, value in enumerate(raw_weights)
    )
    candidate_edges = tuple(
        (source, target)
        for source in range(len(coordinates))
        for target in range(len(coordinates))
        if source != target and weights[source] <= weights[target]
    )
    return _build_angle_graph(
        coordinates,
        candidate_edges,
        angle_step_degrees=angle_step_degrees,
        initial_axes=initial_axes,
    )


def build_angle_digraph(
    points: Iterable[Iterable[Any]],
    directed_edges: Iterable[Iterable[Any]],
    *,
    angle_step_degrees: Any = 30,
    initial_axes: Iterable[Iterable[Any]] | None = None,
) -> tuple[WeightedDigraph, AngleFiltrationMetadata]:
    """Build an angular-grid filtration of a predefined directed graph."""

    coordinates = _validate_three_dimensional_points(points)
    if isinstance(directed_edges, (str, bytes, bytearray)):
        raise TypeError("directed_edges must be an iterable of endpoint pairs")
    try:
        raw_edges = tuple(directed_edges)
    except TypeError as exc:
        raise TypeError("directed_edges must be an iterable of endpoint pairs") from exc

    candidate_edges: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for input_position, raw_edge in enumerate(raw_edges):
        if isinstance(raw_edge, (str, bytes, bytearray)):
            raise TypeError(
                f"directed_edges[{input_position}] must be a two-item iterable"
            )
        try:
            endpoint_values = tuple(raw_edge)
        except TypeError as exc:
            raise TypeError(
                f"directed_edges[{input_position}] must be a two-item iterable"
            ) from exc
        if len(endpoint_values) != 2:
            raise ValueError(
                f"directed_edges[{input_position}] must contain source and target"
            )
        endpoints: list[int] = []
        for endpoint_name, raw_endpoint in zip(("source", "target"), endpoint_values):
            if isinstance(raw_endpoint, bool):
                raise TypeError(
                    f"directed_edges[{input_position}] {endpoint_name} must be an integer index"
                )
            try:
                endpoint = operator.index(raw_endpoint)
            except TypeError as exc:
                raise TypeError(
                    f"directed_edges[{input_position}] {endpoint_name} must be an integer index"
                ) from exc
            if endpoint < 0 or endpoint >= len(coordinates):
                raise ValueError(
                    f"directed_edges[{input_position}] has out-of-range "
                    f"{endpoint_name} index {endpoint}"
                )
            endpoints.append(endpoint)
        source, target = endpoints
        if source == target:
            raise ValueError(
                f"self-loops are not supported: directed_edges[{input_position}]"
            )
        pair = (source, target)
        if pair in seen:
            raise ValueError(f"duplicate directed edge: {source} -> {target}")
        seen.add(pair)
        candidate_edges.append(pair)

    return _build_angle_graph(
        coordinates,
        tuple(candidate_edges),
        angle_step_degrees=angle_step_degrees,
        initial_axes=initial_axes,
    )


__all__ = [
    "AngleEdgeRecord",
    "AngleFiltrationMetadata",
    "build_angle_digraph",
    "build_angle_point_cloud",
]
