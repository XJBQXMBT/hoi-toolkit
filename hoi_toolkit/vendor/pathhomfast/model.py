"""Validated, dependency-free input models for persistent path homology.

The numerical algorithms in :mod:`pathhomfast` operate on a fixed vertex set
and a stream of directed edges ordered by filtration value.  This module keeps
that representation deliberately small and independent of NumPy.  NumPy
arrays are nevertheless accepted because the constructors consume only the
ordinary Python iteration and numeric protocols.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
import math
import operator
from types import MappingProxyType
from typing import Any


def _require_hashable(value: Any, *, label: str) -> None:
    """Raise a helpful error when ``value`` cannot be used as a vertex key."""

    try:
        hash(value)
    except TypeError as exc:
        raise TypeError(f"{label} must be hashable; got {value!r}") from exc


def _finite_float(value: Any, *, label: str, nonnegative: bool = False) -> float:
    """Convert a real-like value to a finite float and validate its range."""

    if isinstance(value, bool):
        raise TypeError(f"{label} must be a real number, not a Boolean")
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{label} must be a real number; got {value!r}") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{label} must be finite; got {value!r}")
    if nonnegative and converted < 0.0:
        raise ValueError(f"{label} must be nonnegative; got {value!r}")
    return converted


def _materialize_points(points: Iterable[Iterable[Any]]) -> tuple[tuple[float, ...], ...]:
    """Convert a NumPy-like point collection to a rectangular float tuple."""

    if isinstance(points, (str, bytes, bytearray)):
        raise TypeError("points must be an iterable of coordinate rows")
    try:
        raw_points = tuple(points)
    except TypeError as exc:
        raise TypeError("points must be an iterable of coordinate rows") from exc
    if not raw_points:
        raise ValueError("points must contain at least one point")

    converted_points: list[tuple[float, ...]] = []
    dimension: int | None = None
    for point_index, raw_point in enumerate(raw_points):
        if isinstance(raw_point, (str, bytes, bytearray)):
            raise TypeError(f"point {point_index} must be an iterable of coordinates")
        try:
            raw_coordinates = tuple(raw_point)
        except TypeError as exc:
            raise TypeError(
                f"point {point_index} must be an iterable of coordinates"
            ) from exc
        if not raw_coordinates:
            raise ValueError(f"point {point_index} must have at least one coordinate")
        coordinates = tuple(
            _finite_float(value, label=f"points[{point_index}][{coordinate_index}]")
            for coordinate_index, value in enumerate(raw_coordinates)
        )
        if dimension is None:
            dimension = len(coordinates)
        elif len(coordinates) != dimension:
            raise ValueError(
                "points must form a rectangular array; "
                f"point 0 has dimension {dimension}, but point {point_index} "
                f"has dimension {len(coordinates)}"
            )
        converted_points.append(coordinates)
    return tuple(converted_points)


def _cutoff(max_distance: Any | None) -> float | None:
    """Validate an optional inclusive Euclidean-distance cutoff."""

    if max_distance is None:
        return None
    return _finite_float(max_distance, label="max_distance", nonnegative=True)


@dataclass(frozen=True, slots=True)
class WeightedEdge:
    """One loop-free directed edge with a nonnegative filtration weight.

    Parameters
    ----------
    source, target:
        Hashable vertex identifiers.  ``source`` and ``target`` must differ.
    weight:
        A finite, nonnegative filtration value.  It is normalized to ``float``.

    ``tail`` and ``head`` are read-only aliases used by some graph APIs.
    """

    source: Hashable
    target: Hashable
    weight: float

    def __post_init__(self) -> None:
        _require_hashable(self.source, label="edge source")
        _require_hashable(self.target, label="edge target")
        if self.source == self.target:
            raise ValueError(f"self-loops are not supported: {self.source!r} -> {self.target!r}")
        object.__setattr__(
            self,
            "weight",
            _finite_float(self.weight, label="edge weight", nonnegative=True),
        )

    @property
    def tail(self) -> Hashable:
        """Alias for :attr:`source`."""

        return self.source

    @property
    def head(self) -> Hashable:
        """Alias for :attr:`target`."""

        return self.target


class WeightedDigraph:
    """A validated weighted digraph with deterministic filtration ordering.

    Vertices retain their input order.  Edges are sorted by
    ``(edge.weight, original_input_position)``, so equal-weight edges retain a
    deterministic stable order while still representing a simultaneous
    filtration event.  Public collections are tuples or read-only mappings;
    attributes cannot be reassigned after construction.

    ``edges`` may contain :class:`WeightedEdge` objects or three-item iterables
    ``(source, target, weight)``.  There may be no duplicate ordered pair, even
    when two proposed copies have different weights.
    """

    __slots__ = (
        "_vertices",
        "_edges",
        "_vertex_index",
        "_edge_index",
        "_edge_lookup",
    )

    def __init__(
        self,
        vertices: Iterable[Hashable],
        edges: Iterable[WeightedEdge | Iterable[Any]] = (),
    ) -> None:
        if isinstance(vertices, (str, bytes, bytearray)):
            raise TypeError("vertices must be an iterable of hashable identifiers")
        try:
            vertex_tuple = tuple(vertices)
        except TypeError as exc:
            raise TypeError("vertices must be an iterable of hashable identifiers") from exc
        if not vertex_tuple:
            raise ValueError("a weighted digraph must contain at least one vertex")

        mutable_vertex_index: dict[Hashable, int] = {}
        for index, vertex in enumerate(vertex_tuple):
            _require_hashable(vertex, label=f"vertices[{index}]")
            if vertex in mutable_vertex_index:
                raise ValueError(f"duplicate vertex identifier: {vertex!r}")
            mutable_vertex_index[vertex] = index

        if isinstance(edges, (str, bytes, bytearray)):
            raise TypeError("edges must be an iterable of WeightedEdge objects or triples")
        try:
            raw_edges = tuple(edges)
        except TypeError as exc:
            raise TypeError(
                "edges must be an iterable of WeightedEdge objects or triples"
            ) from exc

        validated_edges: list[WeightedEdge] = []
        seen_pairs: set[tuple[Hashable, Hashable]] = set()
        for input_position, raw_edge in enumerate(raw_edges):
            if isinstance(raw_edge, WeightedEdge):
                edge = raw_edge
            else:
                if isinstance(raw_edge, (str, bytes, bytearray)):
                    raise TypeError(
                        f"edges[{input_position}] must be a three-item iterable"
                    )
                try:
                    edge_values = tuple(raw_edge)
                except TypeError as exc:
                    raise TypeError(
                        f"edges[{input_position}] must be a three-item iterable"
                    ) from exc
                if len(edge_values) != 3:
                    raise ValueError(
                        f"edges[{input_position}] must contain source, target, and weight"
                    )
                edge = WeightedEdge(edge_values[0], edge_values[1], edge_values[2])

            if edge.source not in mutable_vertex_index:
                raise ValueError(
                    f"edge {input_position} has unknown source vertex {edge.source!r}"
                )
            if edge.target not in mutable_vertex_index:
                raise ValueError(
                    f"edge {input_position} has unknown target vertex {edge.target!r}"
                )
            pair = (edge.source, edge.target)
            if pair in seen_pairs:
                raise ValueError(
                    f"duplicate directed edge: {edge.source!r} -> {edge.target!r}"
                )
            seen_pairs.add(pair)
            validated_edges.append(edge)

        ordered_edges = tuple(
            edge
            for _, edge in sorted(
                enumerate(validated_edges),
                key=lambda item: (item[1].weight, item[0]),
            )
        )
        mutable_edge_index = {
            (edge.source, edge.target): index for index, edge in enumerate(ordered_edges)
        }
        mutable_edge_lookup = {
            (edge.source, edge.target): edge for edge in ordered_edges
        }

        object.__setattr__(self, "_vertices", vertex_tuple)
        object.__setattr__(self, "_edges", ordered_edges)
        object.__setattr__(
            self, "_vertex_index", MappingProxyType(mutable_vertex_index)
        )
        object.__setattr__(self, "_edge_index", MappingProxyType(mutable_edge_index))
        object.__setattr__(self, "_edge_lookup", MappingProxyType(mutable_edge_lookup))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __len__(self) -> int:
        """Return the number of vertices."""

        return len(self._vertices)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(vertices={self._vertices!r}, "
            f"edges={self._edges!r})"
        )

    @property
    def vertices(self) -> tuple[Hashable, ...]:
        """Vertices in their original stable order."""

        return self._vertices

    @property
    def edges(self) -> tuple[WeightedEdge, ...]:
        """Edges in stable nondecreasing filtration order."""

        return self._edges

    @property
    def vertex_index(self) -> Mapping[Hashable, int]:
        """Read-only mapping from vertex identifier to zero-based position."""

        return self._vertex_index

    @property
    def edge_index(self) -> Mapping[tuple[Hashable, Hashable], int]:
        """Read-only mapping from ``(source, target)`` to sorted edge position."""

        return self._edge_index

    @property
    def edge_lookup(self) -> Mapping[tuple[Hashable, Hashable], WeightedEdge]:
        """Read-only mapping from ``(source, target)`` to its edge record."""

        return self._edge_lookup

    @classmethod
    def from_weighted_edges(
        cls,
        vertices: Iterable[Hashable],
        edges: Iterable[WeightedEdge | Iterable[Any]],
    ) -> WeightedDigraph:
        """Construct a graph from weighted records using canonical validation.

        Records may be :class:`WeightedEdge` instances or three-item iterables
        ``(source, target, weight)``.  This named constructor is equivalent to
        calling :class:`WeightedDigraph` directly and is convenient for public
        APIs that support several input modes.
        """

        return cls(vertices, edges)

    @classmethod
    def from_point_cloud(
        cls,
        points: Iterable[Iterable[Any]],
        point_weights: Iterable[Any],
        max_distance: Any | None = None,
        equal_weight_policy: str = "both",
    ) -> WeightedDigraph:
        """Build a score-directed distance filtration from a point cloud.

        Each point becomes a vertex with its zero-based row index.  For two
        points with unequal scalar weights, the directed edge points from the
        smaller point weight to the larger point weight.  When the weights are
        equal, ``equal_weight_policy='both'`` inserts both directions and
        ``'omit'`` inserts neither.  Edge filtration weights are Euclidean
        distances, optionally restricted by the inclusive ``max_distance``
        cutoff.
        """

        coordinates = _materialize_points(points)
        if isinstance(point_weights, (str, bytes, bytearray)):
            raise TypeError("point_weights must be an iterable of real numbers")
        try:
            raw_point_weights = tuple(point_weights)
        except TypeError as exc:
            raise TypeError("point_weights must be an iterable of real numbers") from exc
        if len(raw_point_weights) != len(coordinates):
            raise ValueError(
                "point_weights must contain exactly one value per point; "
                f"received {len(raw_point_weights)} weights for {len(coordinates)} points"
            )
        weights = tuple(
            _finite_float(value, label=f"point_weights[{index}]")
            for index, value in enumerate(raw_point_weights)
        )
        if equal_weight_policy not in {"both", "omit"}:
            raise ValueError("equal_weight_policy must be either 'both' or 'omit'")
        cutoff = _cutoff(max_distance)

        weighted_edges: list[WeightedEdge] = []
        for first in range(len(coordinates) - 1):
            for second in range(first + 1, len(coordinates)):
                distance = math.dist(coordinates[first], coordinates[second])
                if cutoff is not None and distance > cutoff:
                    continue
                if weights[first] < weights[second]:
                    weighted_edges.append(WeightedEdge(first, second, distance))
                elif weights[second] < weights[first]:
                    weighted_edges.append(WeightedEdge(second, first, distance))
                elif equal_weight_policy == "both":
                    weighted_edges.append(WeightedEdge(first, second, distance))
                    weighted_edges.append(WeightedEdge(second, first, distance))

        return cls(range(len(coordinates)), weighted_edges)

    @classmethod
    def from_digraph_and_points(
        cls,
        points: Iterable[Iterable[Any]],
        directed_edges: Iterable[Iterable[Any]],
        max_distance: Any | None = None,
    ) -> WeightedDigraph:
        """Weight a predefined zero-based digraph by endpoint distance.

        ``directed_edges`` contains two-item ``(source_index, target_index)``
        rows.  Indices follow Python's integer-index protocol, so NumPy integer
        scalars work without importing NumPy.  ``max_distance`` is an optional
        inclusive cutoff; the supplied digraph is validated for loops,
        duplicates, and out-of-range endpoints before filtering.
        """

        coordinates = _materialize_points(points)
        cutoff = _cutoff(max_distance)
        if isinstance(directed_edges, (str, bytes, bytearray)):
            raise TypeError("directed_edges must be an iterable of endpoint pairs")
        try:
            raw_edges = tuple(directed_edges)
        except TypeError as exc:
            raise TypeError("directed_edges must be an iterable of endpoint pairs") from exc

        weighted_edges: list[WeightedEdge] = []
        seen_pairs: set[tuple[int, int]] = set()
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
            for endpoint_name, raw_endpoint in zip(
                ("source", "target"), endpoint_values
            ):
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
            if pair in seen_pairs:
                raise ValueError(f"duplicate directed edge: {source} -> {target}")
            seen_pairs.add(pair)

            distance = math.dist(coordinates[source], coordinates[target])
            if cutoff is None or distance <= cutoff:
                weighted_edges.append(WeightedEdge(source, target, distance))

        return cls(range(len(coordinates)), weighted_edges)
