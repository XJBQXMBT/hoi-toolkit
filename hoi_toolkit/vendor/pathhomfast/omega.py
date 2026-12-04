r"""Exact explicit persistent path homology over :math:`GF(2)`.

This module is the correctness-first fallback for dimensions not covered by the
specialized low-dimensional algorithm.  It deliberately constructs the
filtered path-chain spaces

.. math::

   \Omega_q(G^t) = \{x \in A_q(G^t): \partial x \in A_{q-1}(G^t)\}

in fixed final-graph coordinates.  Compatible bases are obtained by extending,
rather than replacing, the basis at every critical value.  Consequently the
resulting boundary matrix is a genuine filtered chain complex and ordinary
left-to-right persistence reduction is valid.

The implementation is exponential in the requested dimension because the
number of allowed paths is exponential.  It is intended for small inputs,
testing, and validation; ``max_paths`` makes that limitation explicit.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, isfinite, isnan
from types import MappingProxyType
from typing import Any, Hashable, Iterable, Mapping, Sequence

from .model import WeightedDigraph
from .results import BarcodeInterval


Path = tuple[Hashable, ...]


class PathExplosionError(RuntimeError):
    """Raised when explicit allowed-path enumeration exceeds ``max_paths``."""


@dataclass(frozen=True)
class FilteredOmegaBasisData:
    """Filtration-compatible bases in compact bit-vector coordinates.

    ``allowed_paths[q]`` is the fixed ambient basis of final allowed regular
    q-paths.  Each integer in ``omega_generators[q]`` is a bit mask in that
    ambient basis.  Each integer in ``boundary_columns[q]`` is a bit mask in
    the compatible basis ``omega_generators[q - 1]``.  The entries of every
    boundary column have birth no later than the corresponding source.
    """

    allowed_paths: tuple[tuple[Path, ...], ...]
    allowed_path_births: tuple[tuple[float, ...], ...]
    omega_generators: tuple[tuple[int, ...], ...]
    generator_births: tuple[tuple[float, ...], ...]
    boundary_columns: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class ExplicitOmegaPersistenceResult:
    """Output of :func:`compute_explicit_omega_persistence`.

    Intervals include diagonal intervals.  Consumers that suppress diagonal
    points should filter them after this exact algebraic computation.

    ``omega_dimensions`` is threshold-major: its i-th row lists
    ``dim Omega_q(G^{thresholds[i]})`` for all constructed dimensions
    ``q = 0, ..., max_dimension + 1``.
    """

    intervals: tuple[BarcodeInterval, ...]
    thresholds: tuple[float, ...]
    allowed_path_counts: tuple[int, ...]
    omega_dimensions: tuple[tuple[int, ...], ...]
    compatible_basis_counts: tuple[int, ...]
    diagnostics: Mapping[str, Any]
    basis_data: FilteredOmegaBasisData | None = None


@dataclass(frozen=True)
class _PreparedPaths:
    """Final ambient path bases and regularized boundary data."""

    thresholds: tuple[float, ...]
    paths: tuple[tuple[Path, ...], ...]
    path_births: tuple[tuple[float, ...], ...]
    path_indices: tuple[Mapping[Path, int], ...]
    boundary_rows: tuple[tuple[Path, ...], ...]
    boundary_row_births: tuple[tuple[float, ...], ...]
    boundary_columns: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class _GeneratorRecord:
    birth: float
    dimension: int
    local_index: int


class _VectorSpan:
    """Incremental exact GF(2) independence tester for integer bit vectors."""

    def __init__(self, vectors: Iterable[int] = ()) -> None:
        self._pivots: dict[int, int] = {}
        self.rank = 0
        for vector in vectors:
            if not self.add(vector):
                raise ValueError("the supplied vectors are not independent")

    def add(self, vector: int) -> bool:
        work = vector
        while work:
            pivot = work.bit_length() - 1
            known = self._pivots.get(pivot)
            if known is None:
                self._pivots[pivot] = work
                self.rank += 1
                return True
            work ^= known
        return False


class _CoordinateSolver:
    """Express vectors in an incrementally supplied independent GF(2) basis."""

    def __init__(self) -> None:
        # pivot -> (reduced vector, coordinates in the original supplied basis)
        self._pivots: dict[int, tuple[int, int]] = {}

    def add(self, vector: int, basis_index: int) -> None:
        work = vector
        coordinates = 1 << basis_index
        while work:
            pivot = work.bit_length() - 1
            known = self._pivots.get(pivot)
            if known is None:
                self._pivots[pivot] = (work, coordinates)
                return
            work ^= known[0]
            coordinates ^= known[1]
        raise RuntimeError("compatible Omega generators lost independence")

    def solve(self, vector: int) -> int:
        work = vector
        coordinates = 0
        while work:
            pivot = work.bit_length() - 1
            known = self._pivots.get(pivot)
            if known is None:
                raise RuntimeError("a boundary is not in the lower Omega space")
            work ^= known[0]
            coordinates ^= known[1]
        return coordinates


def _validate_parameters(max_dimension: int, max_paths: int) -> None:
    if isinstance(max_dimension, bool) or not isinstance(max_dimension, int):
        raise TypeError("max_dimension must be a non-negative integer")
    if max_dimension < 0:
        raise ValueError("max_dimension must be non-negative")
    if isinstance(max_paths, bool) or not isinstance(max_paths, int):
        raise TypeError("max_paths must be a positive integer")
    if max_paths <= 0:
        raise ValueError("max_paths must be positive")


def _iter_set_bits(vector: int) -> Iterable[int]:
    while vector:
        least = vector & -vector
        yield least.bit_length() - 1
        vector ^= least


def _rank(vectors: Iterable[int]) -> int:
    span = _VectorSpan()
    for vector in vectors:
        span.add(vector)
    return span.rank


def _nullspace(equations: Iterable[int], number_of_columns: int) -> tuple[int, ...]:
    """Return a GF(2) nullspace basis for row equations stored as bit masks."""

    rows = [row for row in equations if row]
    pivot_columns: list[int] = []
    rank = 0

    # Full reduced row-echelon form, with the lowest available column used as
    # pivot.  Exact elimination makes later invariant checks deterministic.
    for column in range(number_of_columns):
        pivot_row = next(
            (index for index in range(rank, len(rows)) if (rows[index] >> column) & 1),
            None,
        )
        if pivot_row is None:
            continue
        rows[rank], rows[pivot_row] = rows[pivot_row], rows[rank]
        pivot = rows[rank]
        for index, row in enumerate(rows):
            if index != rank and ((row >> column) & 1):
                rows[index] = row ^ pivot
        pivot_columns.append(column)
        rank += 1
        if rank == len(rows):
            break

    pivot_set = set(pivot_columns)
    basis: list[int] = []
    for free_column in range(number_of_columns):
        if free_column in pivot_set:
            continue
        vector = 1 << free_column
        for row_index, pivot_column in enumerate(pivot_columns):
            # The pivot itself is not set yet.  An odd contribution from free
            # variables forces its coefficient to one.
            if (rows[row_index] & vector).bit_count() & 1:
                vector |= 1 << pivot_column
        basis.append(vector)

    expected_dimension = number_of_columns - rank
    if len(basis) != expected_dimension or _rank(basis) != expected_dimension:
        raise RuntimeError("internal GF(2) nullspace construction failed")
    for equation in rows:
        for vector in basis:
            if (equation & vector).bit_count() & 1:
                raise RuntimeError("constructed vector violates a kernel constraint")
    return tuple(basis)


def _regular_boundary_faces(path: Path) -> tuple[Path, ...]:
    """Return nonzero regular boundary faces, accumulated modulo two."""

    coefficients: dict[Path, int] = {}
    for removed in range(len(path)):
        face = path[:removed] + path[removed + 1 :]
        # In the regular path quotient, a face with an adjacent repetition is
        # zero.  Nonconsecutive repetitions remain valid.
        if any(face[index] == face[index + 1] for index in range(len(face) - 1)):
            continue
        coefficients[face] = coefficients.get(face, 0) ^ 1
    return tuple(face for face, coefficient in coefficients.items() if coefficient)


def _path_birth(path: Path, edge_weights: Mapping[tuple[Hashable, Hashable], float]) -> float:
    if len(path) == 1:
        return 0.0
    birth = 0.0
    for source, target in zip(path, path[1:]):
        weight = edge_weights.get((source, target))
        if weight is None:
            return inf
        birth = max(birth, weight)
    return birth


def _prepare_paths(
    graph: WeightedDigraph,
    through_dimension: int,
    max_paths: int,
) -> _PreparedPaths:
    vertices = tuple(graph.vertices)
    vertex_set = set(vertices)

    # A path complex has at most one allowed elementary path for each vertex
    # sequence.  If a permissive model supplies parallel arcs, their earliest
    # weight is the only one relevant to the filtration.
    edge_weights: dict[tuple[Hashable, Hashable], float] = {}
    for edge in graph.edges:
        source = edge.source
        target = edge.target
        if source not in vertex_set or target not in vertex_set:
            raise ValueError("every weighted edge endpoint must be an ambient vertex")
        weight = float(edge.weight)
        if not isfinite(weight) or weight < 0:
            raise ValueError("explicit Omega persistence requires finite non-negative weights")
        if source == target:
            # Consecutive repeated vertices are zero in the regular quotient.
            continue
        key = (source, target)
        previous = edge_weights.get(key)
        if previous is None or weight < previous:
            edge_weights[key] = weight

    adjacency: dict[Hashable, list[tuple[Hashable, float]]] = {
        vertex: [] for vertex in vertices
    }
    vertex_order = {vertex: index for index, vertex in enumerate(vertices)}
    for (source, target), weight in edge_weights.items():
        adjacency[source].append((target, weight))
    for source in vertices:
        adjacency[source].sort(key=lambda item: (item[1], vertex_order[item[0]]))

    paths: list[tuple[Path, ...]] = [tuple((vertex,) for vertex in vertices)]
    path_births: list[tuple[float, ...]] = [tuple(0.0 for _ in vertices)]
    total_paths = len(vertices)
    if total_paths > max_paths:
        raise PathExplosionError(
            f"explicit path enumeration found {total_paths} vertex paths, "
            f"exceeding max_paths={max_paths}"
        )

    for dimension in range(1, through_dimension + 1):
        current_paths: list[Path] = []
        current_births: list[float] = []
        for prefix, prefix_birth in zip(paths[dimension - 1], path_births[dimension - 1]):
            for target, weight in adjacency[prefix[-1]]:
                # Self loops were removed above, but retaining this check makes
                # the regular-path invariant local and explicit.
                if target == prefix[-1]:
                    continue
                current_paths.append(prefix + (target,))
                current_births.append(max(prefix_birth, weight))
                total_paths += 1
                if total_paths > max_paths:
                    raise PathExplosionError(
                        "explicit allowed-path enumeration exceeded "
                        f"max_paths={max_paths} while constructing dimension "
                        f"{dimension}; increase max_paths only for intentionally "
                        "small higher-dimensional calculations"
                    )
        paths.append(tuple(current_paths))
        path_births.append(tuple(current_births))

    path_indices = tuple(
        MappingProxyType({path: index for index, path in enumerate(dimension_paths)})
        for dimension_paths in paths
    )

    boundary_rows: list[tuple[Path, ...]] = [tuple()]
    boundary_row_births: list[tuple[float, ...]] = [tuple()]
    boundary_columns: list[tuple[int, ...]] = [tuple(0 for _ in paths[0])]

    for dimension in range(1, through_dimension + 1):
        row_index: dict[Path, int] = {}
        faces_by_column: list[tuple[Path, ...]] = []
        for path in paths[dimension]:
            faces = _regular_boundary_faces(path)
            faces_by_column.append(faces)
            for face in faces:
                if face not in row_index:
                    row_index[face] = len(row_index)

        rows = tuple(row_index)
        columns: list[int] = []
        for faces in faces_by_column:
            column = 0
            for face in faces:
                column ^= 1 << row_index[face]
            columns.append(column)

        boundary_rows.append(rows)
        boundary_row_births.append(
            tuple(_path_birth(face, edge_weights) for face in rows)
        )
        boundary_columns.append(tuple(columns))

    thresholds = tuple(sorted({0.0, *edge_weights.values()}))
    return _PreparedPaths(
        thresholds=thresholds,
        paths=tuple(paths),
        path_births=tuple(path_births),
        path_indices=path_indices,
        boundary_rows=tuple(boundary_rows),
        boundary_row_births=tuple(boundary_row_births),
        boundary_columns=tuple(boundary_columns),
    )


def _active(birth: float, threshold: float) -> bool:
    # An infinite birth denotes a regular face that is never allowed, even for
    # a caller asking for the final snapshot via threshold=+infinity.
    return isfinite(birth) and birth <= threshold


def _apply_boundary(columns: Sequence[int], chain: int) -> int:
    boundary = 0
    for column_index in _iter_set_bits(chain):
        boundary ^= columns[column_index]
    return boundary


def _omega_basis_at(
    prepared: _PreparedPaths,
    dimension: int,
    threshold: float,
) -> tuple[int, ...]:
    active_indices = tuple(
        index
        for index, birth in enumerate(prepared.path_births[dimension])
        if _active(birth, threshold)
    )
    active_count = len(active_indices)
    if active_count == 0:
        return tuple()

    if dimension == 0:
        return tuple(1 << index for index in active_indices)

    equations = [0] * len(prepared.boundary_rows[dimension])
    for local_column, ambient_column in enumerate(active_indices):
        boundary = prepared.boundary_columns[dimension][ambient_column]
        for row in _iter_set_bits(boundary):
            if not _active(prepared.boundary_row_births[dimension][row], threshold):
                equations[row] ^= 1 << local_column

    local_basis = _nullspace(equations, active_count)
    ambient_basis: list[int] = []
    for local_vector in local_basis:
        ambient_vector = 0
        for local_column in _iter_set_bits(local_vector):
            ambient_vector |= 1 << active_indices[local_column]
        ambient_basis.append(ambient_vector)

    # Verify the defining invariant directly in regular-face coordinates.
    forbidden_rows = 0
    for row, birth in enumerate(prepared.boundary_row_births[dimension]):
        if not _active(birth, threshold):
            forbidden_rows |= 1 << row
    for vector in ambient_basis:
        if _apply_boundary(prepared.boundary_columns[dimension], vector) & forbidden_rows:
            raise RuntimeError("Omega basis contains a forbidden boundary face")
    return tuple(ambient_basis)


def _build_compatible_bases(
    prepared: _PreparedPaths,
) -> tuple[
    tuple[tuple[int, ...], ...],
    tuple[tuple[float, ...], ...],
    tuple[tuple[int, ...], ...],
]:
    number_of_dimensions = len(prepared.paths)
    generators: list[list[int]] = [[] for _ in range(number_of_dimensions)]
    births: list[list[float]] = [[] for _ in range(number_of_dimensions)]
    omega_dimensions: list[tuple[int, ...]] = []

    for threshold in prepared.thresholds:
        dimensions_at_threshold: list[int] = []
        for dimension in range(number_of_dimensions):
            snapshot_basis = _omega_basis_at(prepared, dimension, threshold)
            dimensions_at_threshold.append(len(snapshot_basis))

            active_mask = 0
            for index, birth in enumerate(prepared.path_births[dimension]):
                if _active(birth, threshold):
                    active_mask |= 1 << index

            for old_generator in generators[dimension]:
                if old_generator & ~active_mask:
                    raise RuntimeError("an old Omega generator left the allowed path space")
                if dimension:
                    boundary = _apply_boundary(
                        prepared.boundary_columns[dimension], old_generator
                    )
                    for row, row_birth in enumerate(
                        prepared.boundary_row_births[dimension]
                    ):
                        if not _active(row_birth, threshold) and ((boundary >> row) & 1):
                            raise RuntimeError("Omega filtration is not nested")

            span = _VectorSpan(generators[dimension])
            for candidate in snapshot_basis:
                if span.add(candidate):
                    generators[dimension].append(candidate)
                    births[dimension].append(threshold)

            if len(generators[dimension]) != len(snapshot_basis):
                raise RuntimeError(
                    "failed to extend the previous basis to the current Omega space"
                )
        omega_dimensions.append(tuple(dimensions_at_threshold))

    return (
        tuple(tuple(items) for items in generators),
        tuple(tuple(items) for items in births),
        tuple(omega_dimensions),
    )


def _express_boundaries(
    prepared: _PreparedPaths,
    generators: tuple[tuple[int, ...], ...],
    generator_births: tuple[tuple[float, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    expressed: list[tuple[int, ...]] = [tuple(0 for _ in generators[0])]

    for dimension in range(1, len(generators)):
        lower_solver = _CoordinateSolver()
        lower_cursor = 0
        columns: list[int] = []
        lower_paths = prepared.path_indices[dimension - 1]

        for generator, birth in zip(
            generators[dimension], generator_births[dimension]
        ):
            while (
                lower_cursor < len(generators[dimension - 1])
                and generator_births[dimension - 1][lower_cursor] <= birth
            ):
                lower_solver.add(
                    generators[dimension - 1][lower_cursor], lower_cursor
                )
                lower_cursor += 1

            regular_boundary = _apply_boundary(
                prepared.boundary_columns[dimension], generator
            )
            allowed_boundary = 0
            for row in _iter_set_bits(regular_boundary):
                face = prepared.boundary_rows[dimension][row]
                ambient_index = lower_paths.get(face)
                if ambient_index is None:
                    raise RuntimeError(
                        "an Omega generator has a boundary face absent from the final graph"
                    )
                allowed_boundary ^= 1 << ambient_index

            coordinates = lower_solver.solve(allowed_boundary)
            for lower_index in _iter_set_bits(coordinates):
                if generator_births[dimension - 1][lower_index] > birth:
                    raise RuntimeError("boundary violates the filtration grade")
            columns.append(coordinates)
        expressed.append(tuple(columns))

    # The coordinate matrices must still form a chain complex.
    for dimension in range(2, len(expressed)):
        for column in expressed[dimension]:
            second_boundary = 0
            for lower_index in _iter_set_bits(column):
                second_boundary ^= expressed[dimension - 1][lower_index]
            if second_boundary:
                raise RuntimeError("expressed Omega boundary does not square to zero")
    return tuple(expressed)


def _total_boundary_reduction(
    generator_births: tuple[tuple[float, ...], ...],
    boundary_columns: tuple[tuple[int, ...], ...],
) -> tuple[
    tuple[_GeneratorRecord, ...],
    tuple[int, ...],
    Mapping[int, int],
    int,
]:
    records = [
        _GeneratorRecord(birth, dimension, local_index)
        for dimension, births in enumerate(generator_births)
        for local_index, birth in enumerate(births)
    ]
    records.sort(key=lambda item: (item.birth, item.dimension, item.local_index))
    record_tuple = tuple(records)
    total_index = {
        (record.dimension, record.local_index): index
        for index, record in enumerate(record_tuple)
    }

    total_columns: list[int] = []
    boundary_nonzeros = 0
    for column_index, record in enumerate(record_tuple):
        total_column = 0
        if record.dimension:
            local_column = boundary_columns[record.dimension][record.local_index]
            for lower_local_index in _iter_set_bits(local_column):
                row_index = total_index[(record.dimension - 1, lower_local_index)]
                if row_index >= column_index:
                    raise RuntimeError(
                        "filtered generator order is incompatible with the boundary"
                    )
                total_column ^= 1 << row_index
        boundary_nonzeros += total_column.bit_count()
        total_columns.append(total_column)

    reduced: list[int] = [0] * len(total_columns)
    pivot_to_column: dict[int, int] = {}
    for column_index, original in enumerate(total_columns):
        column = original
        while column:
            pivot = column.bit_length() - 1
            previous = pivot_to_column.get(pivot)
            if previous is None:
                break
            column ^= reduced[previous]
        reduced[column_index] = column
        if column:
            pivot = column.bit_length() - 1
            pivot_to_column[pivot] = column_index

    for pivot, death_column in pivot_to_column.items():
        if reduced[pivot] != 0:
            raise RuntimeError("a persistence pivot does not represent a birth column")
        if record_tuple[death_column].dimension != record_tuple[pivot].dimension + 1:
            raise RuntimeError("persistence pairing crossed nonadjacent chain dimensions")

    return (
        record_tuple,
        tuple(reduced),
        MappingProxyType(pivot_to_column),
        boundary_nonzeros,
    )


def _make_intervals(
    records: tuple[_GeneratorRecord, ...],
    reduced_columns: tuple[int, ...],
    pivot_to_column: Mapping[int, int],
    thresholds: tuple[float, ...],
    max_dimension: int,
) -> tuple[BarcodeInterval, ...]:
    threshold_index = {threshold: index for index, threshold in enumerate(thresholds)}
    intervals: list[BarcodeInterval] = []

    for birth_column, death_column in pivot_to_column.items():
        birth_record = records[birth_column]
        death_record = records[death_column]
        if birth_record.dimension <= max_dimension:
            intervals.append(
                BarcodeInterval(
                    dimension=birth_record.dimension,
                    birth=birth_record.birth,
                    death=death_record.birth,
                    birth_index=threshold_index[birth_record.birth],
                    death_index=threshold_index[death_record.birth],
                    kind="ordinary",
                )
            )

    paired_births = set(pivot_to_column)
    for column_index, (record, reduced) in enumerate(zip(records, reduced_columns)):
        if (
            record.dimension <= max_dimension
            and reduced == 0
            and column_index not in paired_births
        ):
            intervals.append(
                BarcodeInterval(
                    dimension=record.dimension,
                    birth=record.birth,
                    death=inf,
                    birth_index=threshold_index[record.birth],
                    death_index=None,
                    kind="ordinary",
                )
            )

    intervals.sort(
        key=lambda interval: (
            interval.dimension,
            interval.birth,
            interval.death,
            -1 if interval.birth_index is None else interval.birth_index,
        )
    )
    return tuple(intervals)


def compute_explicit_omega_persistence(
    graph: WeightedDigraph,
    max_dimension: int,
    max_paths: int = 100_000,
) -> ExplicitOmegaPersistenceResult:
    """Compute ordinary persistent path homology explicitly over GF(2).

    Parameters
    ----------
    graph:
        A weighted directed graph with a fixed vertex set and non-negative,
        finite edge weights.  At threshold ``t`` an edge is present precisely
        when its weight is at most ``t``.
    max_dimension:
        Largest homology dimension returned.  Allowed paths and Omega spaces
        are constructed through ``max_dimension + 1`` so deaths in the target
        dimension are included.
    max_paths:
        Maximum total number of explicitly enumerated allowed paths across all
        constructed dimensions, including vertex paths.

    Returns
    -------
    ExplicitOmegaPersistenceResult
        Raw intervals (including diagonal pairs), path/Omega counts,
        diagnostics, and filtration-compatible basis data.

    Notes
    -----
    Adjacent vertex repetitions are forbidden, while nonconsecutive repeats
    are intentionally retained.  Equal-weight edges are handled as a single
    critical level.  All calculations are exact bit-vector linear algebra.
    """

    _validate_parameters(max_dimension, max_paths)
    through_dimension = max_dimension + 1
    prepared = _prepare_paths(graph, through_dimension, max_paths)
    generators, generator_births, omega_dimensions = _build_compatible_bases(
        prepared
    )
    expressed_boundaries = _express_boundaries(
        prepared, generators, generator_births
    )
    records, reduced, pivot_to_column, boundary_nonzeros = _total_boundary_reduction(
        generator_births, expressed_boundaries
    )
    intervals = _make_intervals(
        records,
        reduced,
        pivot_to_column,
        prepared.thresholds,
        max_dimension,
    )

    basis_data = FilteredOmegaBasisData(
        allowed_paths=prepared.paths,
        allowed_path_births=prepared.path_births,
        omega_generators=generators,
        generator_births=generator_births,
        boundary_columns=expressed_boundaries,
    )
    allowed_path_counts = tuple(len(items) for items in prepared.paths)
    compatible_basis_counts = tuple(len(items) for items in generators)
    diagonal_count = sum(
        1 for interval in intervals if interval.birth == interval.death
    )
    infinite_count = sum(1 for interval in intervals if interval.death == inf)
    diagnostics = MappingProxyType(
        {
            "backend": "explicit_filtered_omega_gf2",
            "field": "GF(2)",
            "max_dimension": max_dimension,
            "constructed_through_dimension": through_dimension,
            "max_paths": max_paths,
            "critical_value_count": len(prepared.thresholds),
            "total_allowed_paths": sum(allowed_path_counts),
            "allowed_path_counts": allowed_path_counts,
            "total_omega_generators": sum(compatible_basis_counts),
            "compatible_basis_counts": compatible_basis_counts,
            "omega_dimensions": omega_dimensions,
            "total_boundary_nonzeros": boundary_nonzeros,
            "raw_interval_count": len(intervals),
            "diagonal_interval_count": diagonal_count,
            "infinite_interval_count": infinite_count,
        }
    )
    return ExplicitOmegaPersistenceResult(
        intervals=intervals,
        thresholds=prepared.thresholds,
        allowed_path_counts=allowed_path_counts,
        omega_dimensions=omega_dimensions,
        compatible_basis_counts=compatible_basis_counts,
        diagnostics=diagnostics,
        basis_data=basis_data,
    )


def snapshot_betti_numbers(
    graph: WeightedDigraph,
    threshold: float,
    max_dimension: int,
    max_paths: int = 100_000,
) -> tuple[int, ...]:
    """Return exact path-homology Betti numbers at one graph threshold.

    This routine independently recomputes the snapshot Omega spaces and ranks
    and is therefore useful as a correctness oracle for persistent output.  It
    returns ``(beta_0, ..., beta_max_dimension)`` over GF(2).
    """

    _validate_parameters(max_dimension, max_paths)
    value = float(threshold)
    if isnan(value) or value < 0:
        raise ValueError("threshold must be a non-negative real value")

    prepared = _prepare_paths(graph, max_dimension + 1, max_paths)
    omega_bases = tuple(
        _omega_basis_at(prepared, dimension, value)
        for dimension in range(max_dimension + 2)
    )

    boundary_ranks: list[int] = []
    for dimension, basis in enumerate(omega_bases):
        if dimension == 0:
            boundary_ranks.append(0)
            continue
        images = (
            _apply_boundary(prepared.boundary_columns[dimension], generator)
            for generator in basis
        )
        boundary_ranks.append(_rank(images))

    betti_numbers: list[int] = []
    for dimension in range(max_dimension + 1):
        betti = (
            len(omega_bases[dimension])
            - boundary_ranks[dimension]
            - boundary_ranks[dimension + 1]
        )
        if betti < 0:
            raise RuntimeError("negative Betti number indicates an invalid chain complex")
        betti_numbers.append(betti)
    return tuple(betti_numbers)


__all__ = [
    "ExplicitOmegaPersistenceResult",
    "FilteredOmegaBasisData",
    "PathExplosionError",
    "compute_explicit_omega_persistence",
    "snapshot_betti_numbers",
]
