"""Practical persistent path homology in dimensions zero and one.

Edges are processed in stable nondecreasing-weight order over ``GF(2)``.  A
union--find structure identifies component deaths and the edges that create
one-cycles.  Newly available one-boundaries are represented by a compact stream
of bigon, boundary-triangle, and boundary-quadrangle generators.

The reducer works in fundamental-cycle coordinates rather than in the full
edge space.  Its pivot columns use an adaptive sparse/dense representation:
short and unit columns remain tuples of coordinate indices, while genuinely
dense columns become packed Python integers.  This avoids the quadratic
high-bit payload caused by storing every sparse pivot as an arbitrarily wide
integer.  The implementation is exact and reciprocal-edge safe.  It returns
diagonal intervals as well as off-diagonal intervals; presentation-level
filtering belongs to the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Hashable, Iterable, Literal, Sequence

from .model import WeightedDigraph
from .results import BarcodeInterval, PersistenceDiagnostics, PersistenceResult


_GeneratorKind = Literal["bigon", "triangle", "quadrangle"]


@dataclass(frozen=True, slots=True)
class _CompiledEdge:
    """An edge in stable filtration order, with integer vertex coordinates."""

    tail: int
    head: int
    weight: float


@dataclass(frozen=True, slots=True)
class _BoundaryGenerator:
    """A local boundary generator and a compact combinatorial witness.

    ``witness`` is ``(u, v)`` for a bigon, ``(source, sink, middle)``
    for a triangle, and ``(source, sink, middle_1, middle_2)`` for a
    quadrangle.  The vertices are compiled integer vertex indices.
    """

    kind: _GeneratorKind
    edge_indices: tuple[int, ...]
    witness: tuple[int, ...]
    filtration_step: int


_FrozenColumn = tuple[int, ...] | int


def _iter_set_bits(bits: int) -> Iterable[int]:
    """Yield set-bit indices in increasing order without materializing them."""

    remaining = bits
    while remaining:
        lowest_bit = remaining & -remaining
        yield lowest_bit.bit_length() - 1
        remaining ^= lowest_bit


def _indices_to_bits(indices: Iterable[int]) -> int:
    """Pack a collection of nonnegative coordinates into one Python integer."""

    bits = 0
    for index in indices:
        bits |= 1 << index
    return bits


class _AdaptiveGF2Basis:
    """Incremental highest-pivot GF(2) basis with compact sparse columns.

    A Python integer with one high bit still allocates storage through that
    bit.  Storing one such integer for every pivot creates a triangular
    quadratic payload even when all columns are units.  This basis keeps a
    column as a sorted tuple while that is smaller, and switches to an integer
    only when the support is dense enough for packing to win.
    """

    __slots__ = (
        "_pivots",
        "_dense_promotions",
        "_xor_count",
    )

    # A working Python set has substantially more overhead than the eventual
    # frozen tuple.  Promote once a packed bitset is competitive with roughly
    # twelve bytes per active sparse coordinate, but never for tiny supports.
    _MIN_DENSE_SUPPORT = 64
    _WORKING_SPARSE_BYTES_PER_ENTRY = 12

    def __init__(self) -> None:
        self._pivots: dict[int, _FrozenColumn] = {}
        self._dense_promotions = 0
        self._xor_count = 0

    @staticmethod
    def _toggle_sparse(work: set[int], column: tuple[int, ...]) -> None:
        for coordinate in column:
            if coordinate in work:
                work.remove(coordinate)
            else:
                work.add(coordinate)

    def _maybe_promote(self, work: set[int]) -> set[int] | int:
        if len(work) < self._MIN_DENSE_SUPPORT:
            return work
        highest = max(work)
        dense_bytes = 32 + (highest + 8) // 8
        sparse_working_bytes = (
            64 + self._WORKING_SPARSE_BYTES_PER_ENTRY * len(work)
        )
        if dense_bytes > sparse_working_bytes:
            return work
        self._dense_promotions += 1
        return _indices_to_bits(work)

    @staticmethod
    def _freeze(work: set[int] | int) -> _FrozenColumn:
        if isinstance(work, set):
            return tuple(sorted(work))

        support_size = work.bit_count()
        dense_bytes = 32 + (work.bit_length() + 7) // 8
        sparse_bytes = 48 + 8 * support_size
        if dense_bytes <= sparse_bytes:
            return work
        return tuple(_iter_set_bits(work))

    def reduce_and_insert(self, coordinates: Iterable[int]) -> int | None:
        """Reduce one column, insert it if independent, and return its pivot."""

        work: set[int] | int = set(coordinates)
        while work:
            pivot = (
                work.bit_length() - 1
                if isinstance(work, int)
                else max(work)
            )
            previous = self._pivots.get(pivot)
            if previous is None:
                self._pivots[pivot] = self._freeze(work)
                return pivot

            self._xor_count += 1
            if isinstance(work, int):
                if isinstance(previous, int):
                    work ^= previous
                else:
                    for coordinate in previous:
                        work ^= 1 << coordinate
            elif isinstance(previous, int):
                work = _indices_to_bits(work) ^ previous
                self._dense_promotions += 1
            else:
                self._toggle_sparse(work, previous)
                work = self._maybe_promote(work)
        return None

    @property
    def rank(self) -> int:
        return len(self._pivots)

    @property
    def sparse_pivot_count(self) -> int:
        return sum(isinstance(column, tuple) for column in self._pivots.values())

    @property
    def dense_pivot_count(self) -> int:
        return self.rank - self.sparse_pivot_count

    @property
    def dense_promotion_count(self) -> int:
        return self._dense_promotions

    @property
    def xor_count(self) -> int:
        return self._xor_count


class _DisjointSet:
    """Union--find with a deterministic component representative."""

    def __init__(self, size: int) -> None:
        self._parent = list(range(size))
        self._rank = [0] * size
        self._representative = list(range(size))

    def find(self, item: int) -> int:
        parent = self._parent
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(self, first: int, second: int) -> int:
        """Merge two distinct sets and return the killed representative."""

        root_first = self.find(first)
        root_second = self.find(second)
        if root_first == root_second:
            raise ValueError("union requires vertices in distinct components")

        # Rank controls the forest shape.  Separately, the smaller component
        # representative is declared to survive the equal-birth H0 merge so
        # every vertex index labels exactly one interval.
        rank = self._rank
        representative_first = self._representative[root_first]
        representative_second = self._representative[root_second]
        survivor = min(representative_first, representative_second)
        killed = max(representative_first, representative_second)
        if rank[root_first] < rank[root_second] or (
            rank[root_first] == rank[root_second]
            and representative_first > representative_second
        ):
            root_first, root_second = root_second, root_first

        self._parent[root_second] = root_first
        self._representative[root_first] = survivor
        if rank[root_first] == rank[root_second]:
            rank[root_first] += 1
        return killed

    def representatives(self) -> tuple[int, ...]:
        roots: dict[int, int] = {}
        for vertex in range(len(self._parent)):
            root = self.find(vertex)
            roots[root] = self._representative[root]
        return tuple(sorted(roots.values()))


def _stable_filtration(
    graph: WeightedDigraph,
) -> tuple[tuple[Hashable, ...], tuple[_CompiledEdge, ...]]:
    """Compile labels and stably sort edges by nondecreasing weight."""

    vertices = tuple(graph.vertices)
    vertex_index = {vertex: index for index, vertex in enumerate(vertices)}

    # WeightedDigraph already validates and stable-sorts this immutable tuple.
    compiled = tuple(
        _CompiledEdge(
            tail=vertex_index[edge.tail],
            head=vertex_index[edge.head],
            weight=edge.weight,
        )
        for edge in graph.edges
    )
    return vertices, compiled


def _xor_edges(edge_indices: Iterable[int]) -> tuple[int, ...]:
    """Return the canonical sorted support after GF(2) cancellation."""

    support: set[int] = set()
    for edge_index in edge_indices:
        if edge_index in support:
            support.remove(edge_index)
        else:
            support.add(edge_index)
    return tuple(sorted(support))


def _unique_generator(
    seen_columns: set[tuple[int, ...]],
    *,
    kind: _GeneratorKind,
    edge_indices: Sequence[int],
    witness: tuple[int, ...],
    filtration_step: int,
) -> _BoundaryGenerator | None:
    column = _xor_edges(edge_indices)
    if not column or column in seen_columns:
        return None
    seen_columns.add(column)
    return _BoundaryGenerator(
        kind=kind,
        edge_indices=column,
        witness=witness,
        filtration_step=filtration_step,
    )


def _discover_generators(
    step: int,
    edge: _CompiledEdge,
    out_neighbors: Sequence[int],
    in_neighbors: Sequence[int],
    old_edge_index: Sequence[dict[int, int]],
) -> Iterable[_BoundaryGenerator]:
    """Yield the local boundary candidates for one positive edge lazily.

    Every query uses the graph at step ``s - 1``.  The current edge is not
    inserted into the adjacency structures until iteration finishes.  Lazy
    generation lets the caller stop once ``B1 == Z1``; all remaining local
    relations are then necessarily dependent.
    """

    u, v = edge.tail, edge.head
    seen_columns: set[tuple[int, ...]] = set()

    # (i) The sole possible new bigon.
    reverse = old_edge_index[v].get(u)
    if reverse is not None:
        candidate = _unique_generator(
            seen_columns,
            kind="bigon",
            edge_indices=(step, reverse),
            witness=(u, v),
            filtration_step=step,
        )
        if candidate is not None:
            yield candidate

    # (ii-a) The new edge is the source-to-sink shortcut.  Only one old
    # two-path is needed; differences between choices are old quadrangles.
    shortcut_middles = out_neighbors[u] & in_neighbors[v]
    if shortcut_middles:
        middle = (shortcut_middles & -shortcut_middles).bit_length() - 1
        candidate = _unique_generator(
            seen_columns,
            kind="triangle",
            edge_indices=(
                old_edge_index[u][middle],
                old_edge_index[middle][v],
                step,
            ),
            witness=(u, v, middle),
            filtration_step=step,
        )
        if candidate is not None:
            yield candidate

    # (ii-b) The new edge is the first edge of a two-path.
    for sink in _iter_set_bits(out_neighbors[u] & out_neighbors[v]):
        candidate = _unique_generator(
            seen_columns,
            kind="triangle",
            edge_indices=(
                step,
                old_edge_index[v][sink],
                old_edge_index[u][sink],
            ),
            witness=(u, sink, v),
            filtration_step=step,
        )
        if candidate is not None:
            yield candidate

    # (ii-c) The new edge is the second edge of a two-path.
    for source in _iter_set_bits(in_neighbors[u] & in_neighbors[v]):
        candidate = _unique_generator(
            seen_columns,
            kind="triangle",
            edge_indices=(
                old_edge_index[source][u],
                step,
                old_edge_index[source][v],
            ),
            witness=(source, v, u),
            filtration_step=step,
        )
        if candidate is not None:
            yield candidate

    # (iii-a) Source-side quadrangles: u -> v is the new first leg.  Pick one
    # old alternative u -> z -> sink for each new u -> v -> sink path.
    source_candidates: dict[int, list[tuple[int, _BoundaryGenerator]]] = {}
    for sink in _iter_set_bits(out_neighbors[v]):
        # If u -> sink already exists, this quadrangle is the sum of the new
        # triangle u-v-sink and an old triangle.  If sink == u, it is a sum of
        # bigons.  Neither case can enlarge B1 beyond generators already seen.
        if sink == u or sink in old_edge_index[u]:
            continue
        alternatives = out_neighbors[u] & in_neighbors[sink]
        if not alternatives:
            continue
        old_middle = (alternatives & -alternatives).bit_length() - 1
        column = _xor_edges(
            (
                step,
                old_edge_index[v][sink],
                old_edge_index[u][old_middle],
                old_edge_index[old_middle][sink],
            )
        )
        candidate = _BoundaryGenerator(
            kind="quadrangle",
            edge_indices=column,
            witness=(u, sink, v, old_middle),
            filtration_step=step,
        )
        source_candidates.setdefault(old_middle, []).append((sink, candidate))

    for old_middle in sorted(source_candidates):
        group = sorted(source_candidates[old_middle], key=lambda item: item[0])
        other_sources = in_neighbors[old_middle] & in_neighbors[v]
        retained = group[:1] if other_sources else group
        for _, candidate in retained:
            if candidate.edge_indices and candidate.edge_indices not in seen_columns:
                seen_columns.add(candidate.edge_indices)
                yield candidate

    # (iii-b) Sink-side quadrangles, symmetric under reversing every edge:
    # u -> v is the new final leg of source -> u -> v.
    sink_candidates: dict[int, list[tuple[int, _BoundaryGenerator]]] = {}
    for source in _iter_set_bits(in_neighbors[u]):
        # Symmetric shortcut/bigon pruning for source-u-v.
        if source == v or v in old_edge_index[source]:
            continue
        alternatives = out_neighbors[source] & in_neighbors[v]
        if not alternatives:
            continue
        old_middle = (alternatives & -alternatives).bit_length() - 1
        column = _xor_edges(
            (
                old_edge_index[source][u],
                step,
                old_edge_index[source][old_middle],
                old_edge_index[old_middle][v],
            )
        )
        candidate = _BoundaryGenerator(
            kind="quadrangle",
            edge_indices=column,
            witness=(source, v, u, old_middle),
            filtration_step=step,
        )
        sink_candidates.setdefault(old_middle, []).append((source, candidate))

    for old_middle in sorted(sink_candidates):
        group = sorted(sink_candidates[old_middle], key=lambda item: item[0])
        other_sinks = out_neighbors[old_middle] & out_neighbors[u]
        retained = group[:1] if other_sinks else group
        for _, candidate in retained:
            if candidate.edge_indices and candidate.edge_indices not in seen_columns:
                seen_columns.add(candidate.edge_indices)
                yield candidate


def _vertex_boundary(
    edge_indices: Iterable[int],
    edges: Sequence[_CompiledEdge],
) -> int:
    """Return the GF(2) vertex boundary of an edge-coordinate column."""

    boundary = 0
    for edge_index in edge_indices:
        edge = edges[edge_index]
        boundary ^= 1 << edge.tail
        boundary ^= 1 << edge.head
    return boundary


def _cycle_coordinates(
    edge_indices: Iterable[int],
    positive_coordinate_by_edge: Sequence[int],
) -> tuple[int, ...]:
    """Project a graph cycle to its non-tree/fundamental-cycle coordinates.

    Negative edges selected by union--find form a forest.  Projection onto the
    complementary positive edges is therefore an isomorphism from the graph
    cycle space to ``GF(2)^g``, where ``g`` is the number of positive edges.
    """

    coordinates = tuple(
        positive_coordinate_by_edge[edge_index]
        for edge_index in edge_indices
        if positive_coordinate_by_edge[edge_index] >= 0
    )
    if not coordinates:
        raise AssertionError("a nonzero graph cycle projected to zero coordinates")
    return coordinates


def _interval(
    *,
    dimension: int,
    birth: float,
    death: float,
    birth_index: int | None,
    death_index: int | None,
    kind: str,
) -> BarcodeInterval:
    return BarcodeInterval(
        dimension=dimension,
        birth=birth,
        death=death,
        birth_index=birth_index,
        death_index=death_index,
        kind=kind,
    )


def compute_fast_h0(graph: WeightedDigraph) -> PersistenceResult:
    """Compute persistent H0 alone with union--find.

    This avoids all cycle and path-boundary work when a caller requests only
    connected-component persistence.  Direction is ignored for H0, as in the
    underlying weakly connected graph.
    """

    vertices, edges = _stable_filtration(graph)
    disjoint_set = _DisjointSet(len(vertices))
    intervals: list[BarcodeInterval] = []
    negative_edge_count = 0

    for step, edge in enumerate(edges):
        if disjoint_set.find(edge.tail) == disjoint_set.find(edge.head):
            continue
        killed_vertex = disjoint_set.union(edge.tail, edge.head)
        negative_edge_count += 1
        intervals.append(
            _interval(
                dimension=0,
                birth=0.0,
                death=edge.weight,
                birth_index=killed_vertex,
                death_index=step,
                kind="h0_component",
            )
        )

    for representative in disjoint_set.representatives():
        intervals.append(
            _interval(
                dimension=0,
                birth=0.0,
                death=math.inf,
                birth_index=representative,
                death_index=None,
                kind="h0_component",
            )
        )

    edge_weights = tuple(edge.weight for edge in edges)
    diagnostics = PersistenceDiagnostics(
        vertex_count=len(vertices),
        edge_count=len(edges),
        critical_weight_count=len(set(edge_weights)),
        negative_edge_count=negative_edge_count,
        positive_edge_count=len(edges) - negative_edge_count,
        h0_backend="union_find",
        h1_backend="not_computed",
        coefficient_field="GF(2)",
        notes=("Only H0 was requested; H1 generator work was skipped.",),
    )
    return PersistenceResult(
        intervals=intervals,
        diagnostics=diagnostics,
        max_dimension=0,
    )


def compute_fast_h0_h1(graph: WeightedDigraph) -> PersistenceResult:
    """Compute raw persistent path-homology intervals in dimensions 0 and 1.

    Coefficients are exactly ``GF(2)``.  Equal-weight edges are processed in
    stable input order, and diagonal intervals are retained.  ``birth_index``
    and ``death_index`` use the internal zero-based filtration-edge order for
    H1; for H0, ``birth_index`` is a deterministic compiled vertex index.
    """

    vertices, edges = _stable_filtration(graph)
    vertex_count = len(vertices)
    edge_count = len(edges)

    disjoint_set = _DisjointSet(vertex_count)
    # Packed adjacency makes common-neighbor and two-path queries word-parallel
    # while supporting arbitrary directions, reciprocal pairs, and cycles.
    out_neighbors = [0] * vertex_count
    in_neighbors = [0] * vertex_count
    old_edge_index: list[dict[int, int]] = [dict() for _ in range(vertex_count)]

    h0_intervals: list[BarcodeInterval] = []
    h1_intervals: list[BarcodeInterval] = []
    positive_edges: list[int] = []
    positive_coordinate_by_edge = [-1] * edge_count
    paired_birth_coordinates: set[int] = set()

    # The stored columns have unique highest nonzero cycle coordinates.  They
    # form a basis for B1 of the current graph prefix.
    boundary_basis = _AdaptiveGF2Basis()
    generator_counts: dict[_GeneratorKind, int] = {
        "bigon": 0,
        "triangle": 0,
        "quadrangle": 0,
    }
    boundary_generator_count = 0
    negative_edge_count = 0

    edge_weights = tuple(edge.weight for edge in edges)

    for step, edge in enumerate(edges):
        u, v = edge.tail, edge.head
        if disjoint_set.find(u) != disjoint_set.find(v):
            # A negative edge kills H0 and cannot introduce a one-boundary:
            # any cycle containing it would already connect its endpoints.
            killed_vertex = disjoint_set.union(u, v)
            negative_edge_count += 1
            h0_intervals.append(
                _interval(
                    dimension=0,
                    birth=0.0,
                    death=edge.weight,
                    birth_index=killed_vertex,
                    death_index=step,
                    kind="h0_component",
                )
            )
        else:
            # A positive edge raises dim(Z1) by exactly one.
            positive_coordinate = len(positive_edges)
            positive_edges.append(step)
            positive_coordinate_by_edge[step] = positive_coordinate
            generators = _discover_generators(
                step,
                edge,
                out_neighbors,
                in_neighbors,
                old_edge_index,
            )

            for generator in generators:
                boundary_generator_count += 1
                generator_counts[generator.kind] += 1

                if (
                    generator.filtration_step != step
                    or step not in generator.edge_indices
                    or generator.edge_indices[-1] > step
                ):
                    raise AssertionError(
                        "a local boundary generator does not belong to the "
                        "current filtration event"
                    )
                # Each local bigon/triangle/quadrangle must be a graph cycle.
                if _vertex_boundary(generator.edge_indices, edges) != 0:
                    raise AssertionError(
                        f"{generator.kind} witness {generator.witness!r} "
                        "does not have zero GF(2) vertex boundary"
                    )

                coordinates = _cycle_coordinates(
                    generator.edge_indices,
                    positive_coordinate_by_edge,
                )
                pivot = boundary_basis.reduce_and_insert(coordinates)
                if pivot is not None:
                    if pivot in paired_birth_coordinates:
                        raise AssertionError(
                            "an H1 birth coordinate was paired more than once"
                        )
                    paired_birth_coordinates.add(pivot)
                    birth_edge = positive_edges[pivot]
                    h1_intervals.append(
                        _interval(
                            dimension=1,
                            birth=edge_weights[birth_edge],
                            death=edge.weight,
                            birth_index=birth_edge,
                            death_index=step,
                            kind=f"h1_boundary_{generator.kind}",
                        )
                    )

                # Once rank(B1) reaches dim(Z1), the boundary space is the
                # entire graph cycle space.  No remaining relation generated
                # by this edge can be independent, so lazy discovery may stop
                # without changing either the space or any off-diagonal pair.
                if boundary_basis.rank == len(positive_edges):
                    break

        # All generator queries above intentionally saw only G^(s-1).
        out_neighbors[u] |= 1 << v
        in_neighbors[v] |= 1 << u
        old_edge_index[u][v] = step

        # A useful stage invariant: independent boundaries can kill no more
        # classes than positive edges have created.
        if boundary_basis.rank > len(positive_edges):
            raise AssertionError("rank(B1) exceeded dim(Z1)")

    for representative in disjoint_set.representatives():
        h0_intervals.append(
            _interval(
                dimension=0,
                birth=0.0,
                death=math.inf,
                birth_index=representative,
                death_index=None,
                kind="h0_component",
            )
        )

    for birth_coordinate, birth_edge in enumerate(positive_edges):
        if birth_coordinate not in paired_birth_coordinates:
            h1_intervals.append(
                _interval(
                    dimension=1,
                    birth=edge_weights[birth_edge],
                    death=math.inf,
                    birth_index=birth_edge,
                    death_index=None,
                    kind="h1_cycle",
                )
            )

    generator_count_items = tuple(
        (kind, generator_counts[kind])
        for kind in ("bigon", "triangle", "quadrangle")
    )
    diagnostics = PersistenceDiagnostics(
        vertex_count=vertex_count,
        edge_count=edge_count,
        critical_weight_count=len(set(edge_weights)),
        negative_edge_count=negative_edge_count,
        positive_edge_count=len(positive_edges),
        boundary_generator_count=boundary_generator_count,
        boundary_rank=boundary_basis.rank,
        h0_backend="union_find",
        h1_backend="incremental_cycle_boundary_reduction",
        coefficient_field="GF(2)",
        generator_counts=generator_count_items,
        notes=(
            "Edges are stably refined inside equal-weight blocks.",
            "Raw diagonal intervals are retained.",
            "Generator-family counts record unique local columns sent to "
            "the reducer.",
            "Boundary columns use fundamental-cycle coordinates with "
            f"{boundary_basis.sparse_pivot_count} sparse and "
            f"{boundary_basis.dense_pivot_count} dense retained pivots.",
            f"Adaptive reduction performed {boundary_basis.xor_count} pivot "
            f"XORs and {boundary_basis.dense_promotion_count} dense promotions.",
            "Packed adjacency supports DAGs, reciprocal equal-weight edges, "
            "and general directed cycles without changing the algorithm.",
        ),
    )
    return PersistenceResult(
        intervals=tuple(h0_intervals + h1_intervals),
        diagnostics=diagnostics,
        max_dimension=1,
    )


__all__ = ["compute_fast_h0", "compute_fast_h0_h1"]
