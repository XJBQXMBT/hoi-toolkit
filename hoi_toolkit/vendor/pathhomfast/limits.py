"""Exact workload limits obtained by truncating a graph filtration.

The limits in this module never select an arbitrary subset of paths.  They
retain a prefix of the weighted-edge filtration, ending between complete
equal-weight events, so the retained object is still the path complex of a
well-defined filtered directed graph.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any

from .model import WeightedDigraph


def _nonnegative_integer(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be a non-negative integer")
    if value < 0:
        raise ValueError(f"{label} must be non-negative")
    return value


def _filtration_value(value: Any) -> float:
    if isinstance(value, bool):
        raise TypeError("max_filtration_value must be a non-negative real number")
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(
            "max_filtration_value must be a non-negative real number"
        ) from exc
    if not math.isfinite(converted) or converted < 0.0:
        raise ValueError("max_filtration_value must be finite and non-negative")
    return converted


@dataclass(frozen=True, slots=True)
class PathComplexLimits:
    """Optional upper bounds on the final retained path complex.

    ``max_filtration_value`` is an inclusive scalar filtration cutoff.
    ``max_edges`` bounds allowed one-paths.  ``max_paths_per_dimension[q]``
    bounds allowed regular q-paths, where a q-path contains q directed edges.
    Dimension zero is not configurable because all ambient vertices are
    present throughout the filtration.

    When several constraints are supplied, all of them must hold.  In
    particular, ``max_edges`` and a dimension-one path cap combine by taking
    the stricter bound.  ``None`` means that a constraint is absent.
    """

    max_filtration_value: float | None = None
    max_edges: int | None = None
    max_paths_per_dimension: Mapping[int, int] | None = None

    def __post_init__(self) -> None:
        if self.max_filtration_value is not None:
            object.__setattr__(
                self,
                "max_filtration_value",
                _filtration_value(self.max_filtration_value),
            )

        if self.max_edges is not None:
            object.__setattr__(
                self,
                "max_edges",
                _nonnegative_integer(self.max_edges, label="max_edges"),
            )

        raw_caps = self.max_paths_per_dimension
        if raw_caps is None:
            normalized_caps: dict[int, int] = {}
        else:
            if not isinstance(raw_caps, Mapping):
                raise TypeError("max_paths_per_dimension must be a mapping or None")
            normalized_caps = {}
            for raw_dimension, raw_cap in raw_caps.items():
                if isinstance(raw_dimension, bool) or not isinstance(
                    raw_dimension, int
                ):
                    raise TypeError(
                        "max_paths_per_dimension keys must be positive integers"
                    )
                if raw_dimension <= 0:
                    raise ValueError(
                        "max_paths_per_dimension keys must be positive; "
                        "dimension-zero paths are the fixed vertex set"
                    )
                normalized_caps[raw_dimension] = _nonnegative_integer(
                    raw_cap,
                    label=f"max_paths_per_dimension[{raw_dimension}]",
                )
        object.__setattr__(
            self,
            "max_paths_per_dimension",
            MappingProxyType(dict(sorted(normalized_caps.items()))),
        )

    @property
    def is_unconstrained(self) -> bool:
        """Whether this object imposes no filtration or size constraint."""

        return (
            self.max_filtration_value is None
            and self.max_edges is None
            and not self.max_paths_per_dimension
        )


@dataclass(frozen=True, slots=True)
class PathComplexLimitReport:
    """Structured description of an applied :class:`PathComplexLimits`.

    A truncated computation is exact for the retained filtration.  Its
    infinite bars mean survival through ``terminal_filtration_value`` rather
    than survival through the discarded suffix of the original graph.
    """

    limits: PathComplexLimits
    truncated: bool
    original_edge_count: int
    retained_edge_count: int
    discarded_edge_count: int
    terminal_filtration_value: float
    last_included_edge_weight: float | None
    first_excluded_edge_weight: float | None
    retained_path_counts: Mapping[int, int]
    binding_constraints: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.limits, PathComplexLimits):
            raise TypeError("limits must be a PathComplexLimits object")
        for field_name in (
            "original_edge_count",
            "retained_edge_count",
            "discarded_edge_count",
        ):
            object.__setattr__(
                self,
                field_name,
                _nonnegative_integer(getattr(self, field_name), label=field_name),
            )
        if self.retained_edge_count + self.discarded_edge_count != self.original_edge_count:
            raise ValueError("retained and discarded edge counts must sum to the original")
        if not isinstance(self.truncated, bool):
            raise TypeError("truncated must be a Boolean")
        object.__setattr__(
            self,
            "terminal_filtration_value",
            _filtration_value(self.terminal_filtration_value),
        )
        for field_name in (
            "last_included_edge_weight",
            "first_excluded_edge_weight",
        ):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, _filtration_value(value))

        if not isinstance(self.retained_path_counts, Mapping):
            raise TypeError("retained_path_counts must be a mapping")
        normalized_counts = {
            _nonnegative_integer(dimension, label="retained path dimension"):
            _nonnegative_integer(count, label=f"retained_path_counts[{dimension}]")
            for dimension, count in self.retained_path_counts.items()
        }
        object.__setattr__(
            self,
            "retained_path_counts",
            MappingProxyType(dict(sorted(normalized_counts.items()))),
        )
        constraints = tuple(self.binding_constraints)
        if any(not isinstance(item, str) or not item for item in constraints):
            raise ValueError("binding_constraints must contain nonempty strings")
        object.__setattr__(self, "binding_constraints", constraints)


def _weight_block_ends(graph: WeightedDigraph) -> tuple[int, ...]:
    """Return exclusive edge indices after every complete weight block."""

    edges = graph.edges
    if not edges:
        return ()
    ends: list[int] = []
    for index in range(1, len(edges)):
        if edges[index].weight != edges[index - 1].weight:
            ends.append(index)
    ends.append(len(edges))
    return tuple(ends)


def _allowed_path_counts(
    graph: WeightedDigraph,
    edge_end: int,
    dimensions: tuple[int, ...],
) -> dict[int, int]:
    """Count requested allowed regular paths in one graph prefix.

    The recurrence counts directed walks of a fixed length.  Self-loops are
    absent from :class:`WeightedDigraph`, so adjacent repetitions are excluded
    automatically, while nonconsecutive repetitions remain allowed exactly as
    in the explicit Omega backend.
    """

    if not dimensions:
        return {}
    requested = set(dimensions)
    counts: dict[int, int] = {}
    if 1 in requested:
        counts[1] = edge_end
    maximum_dimension = max(dimensions)
    if maximum_dimension == 1:
        return counts

    vertex_index = graph.vertex_index
    compiled_edges = tuple(
        (vertex_index[edge.source], vertex_index[edge.target])
        for edge in graph.edges[:edge_end]
    )
    previous = [1] * len(graph.vertices)
    for dimension in range(1, maximum_dimension + 1):
        current = [0] * len(previous)
        for source, target in compiled_edges:
            current[target] += previous[source]
        if dimension in requested:
            counts[dimension] = sum(current)
        previous = current
    return counts


def apply_path_complex_limits(
    graph: WeightedDigraph,
    limits: PathComplexLimits,
) -> tuple[WeightedDigraph, PathComplexLimitReport]:
    """Return the largest complete filtration prefix satisfying ``limits``."""

    if not isinstance(graph, WeightedDigraph):
        raise TypeError("graph must be a WeightedDigraph")
    if not isinstance(limits, PathComplexLimits):
        raise TypeError("limits must be a PathComplexLimits object")

    edges = graph.edges
    block_ends = _weight_block_ends(graph)
    total_blocks = len(block_ends)

    upper_blocks = total_blocks
    cutoff_binding = False
    if limits.max_filtration_value is not None:
        upper_blocks = 0
        for block_number, edge_end in enumerate(block_ends, start=1):
            if edges[edge_end - 1].weight > limits.max_filtration_value:
                break
            upper_blocks = block_number
        cutoff_binding = upper_blocks < total_blocks

    monitored_dimensions = tuple(
        sorted({1, *limits.max_paths_per_dimension.keys()})
    )

    def feasible(block_count: int) -> bool:
        edge_end = block_ends[block_count - 1] if block_count else 0
        if limits.max_edges is not None and edge_end > limits.max_edges:
            return False
        counts = _allowed_path_counts(graph, edge_end, monitored_dimensions)
        return all(
            counts[dimension] <= cap
            for dimension, cap in limits.max_paths_per_dimension.items()
        )

    if limits.max_edges is None and not limits.max_paths_per_dimension:
        retained_blocks = upper_blocks
    else:
        lower = 0
        upper = upper_blocks
        while lower < upper:
            middle = (lower + upper + 1) // 2
            if feasible(middle):
                lower = middle
            else:
                upper = middle - 1
        retained_blocks = lower

    retained_edge_count = (
        block_ends[retained_blocks - 1] if retained_blocks else 0
    )
    retained_counts = _allowed_path_counts(
        graph,
        retained_edge_count,
        monitored_dimensions,
    )

    binding: list[str] = []
    if cutoff_binding:
        binding.append("max_filtration_value")
    capacity_binding = retained_blocks < upper_blocks
    if capacity_binding:
        next_edge_end = block_ends[retained_blocks]
        next_counts = _allowed_path_counts(
            graph,
            next_edge_end,
            monitored_dimensions,
        )
        if limits.max_edges is not None and next_edge_end > limits.max_edges:
            binding.append("max_edges")
        binding.extend(
            f"max_paths_per_dimension[{dimension}]"
            for dimension, cap in limits.max_paths_per_dimension.items()
            if next_counts[dimension] > cap
        )

    original_edge_count = len(edges)
    truncated = retained_edge_count < original_edge_count
    last_included_weight = (
        edges[retained_edge_count - 1].weight if retained_edge_count else None
    )
    first_excluded_weight = (
        edges[retained_edge_count].weight if truncated else None
    )
    if capacity_binding:
        terminal_value = last_included_weight if last_included_weight is not None else 0.0
    elif cutoff_binding:
        # The graph is observed through the caller's inclusive cutoff even if
        # there is no edge event exactly at that value.
        assert limits.max_filtration_value is not None
        terminal_value = limits.max_filtration_value
    else:
        terminal_value = last_included_weight if last_included_weight is not None else 0.0

    limited_graph = (
        graph
        if not truncated
        else WeightedDigraph(graph.vertices, edges[:retained_edge_count])
    )
    report = PathComplexLimitReport(
        limits=limits,
        truncated=truncated,
        original_edge_count=original_edge_count,
        retained_edge_count=retained_edge_count,
        discarded_edge_count=original_edge_count - retained_edge_count,
        terminal_filtration_value=terminal_value,
        last_included_edge_weight=last_included_weight,
        first_excluded_edge_weight=first_excluded_weight,
        retained_path_counts=retained_counts,
        binding_constraints=tuple(binding),
    )
    return limited_graph, report


__all__ = [
    "PathComplexLimitReport",
    "PathComplexLimits",
    "apply_path_complex_limits",
]
