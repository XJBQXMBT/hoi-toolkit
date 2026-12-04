"""Immutable result objects for persistent path-homology computations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
import sys
from types import MappingProxyType
from typing import Any, TextIO


def _integer(value: Any, *, label: str, optional: bool = False) -> int | None:
    """Validate a nonnegative integer metadata field."""

    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        suffix = " or None" if optional else ""
        raise TypeError(f"{label} must be a nonnegative integer{suffix}")
    if value < 0:
        raise ValueError(f"{label} must be nonnegative")
    return value


def _real(value: Any, *, label: str, allow_positive_infinity: bool = False) -> float:
    """Normalize and validate a real-valued filtration coordinate."""

    if isinstance(value, bool):
        raise TypeError(f"{label} must be a real number, not a Boolean")
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{label} must be a real number; got {value!r}") from exc
    if math.isnan(converted) or converted == -math.inf:
        raise ValueError(f"{label} must not be NaN or negative infinity")
    if converted == math.inf and not allow_positive_infinity:
        raise ValueError(f"{label} must be finite")
    return converted


@dataclass(frozen=True, slots=True)
class BarcodeInterval:
    """One half-open persistence interval ``[birth, death)``.

    ``death`` defaults to positive infinity for an essential class.
    ``birth_index`` and ``death_index`` optionally identify the zero-based
    filtration events paired by reduction.  ``kind`` is a short backend label,
    with ``"ordinary"`` as the default for ordinary persistent homology.
    """

    dimension: int
    birth: float
    death: float = math.inf
    birth_index: int | None = None
    death_index: int | None = None
    kind: str = "ordinary"

    def __post_init__(self) -> None:
        dimension = _integer(self.dimension, label="dimension")
        birth_index = _integer(
            self.birth_index, label="birth_index", optional=True
        )
        death_index = _integer(
            self.death_index, label="death_index", optional=True
        )
        birth = _real(self.birth, label="birth")
        death = _real(
            self.death, label="death", allow_positive_infinity=True
        )
        if death < birth:
            raise ValueError(
                f"interval death ({death}) cannot precede birth ({birth})"
            )
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("kind must be a nonempty string")

        object.__setattr__(self, "dimension", dimension)
        object.__setattr__(self, "birth", birth)
        object.__setattr__(self, "death", death)
        object.__setattr__(self, "birth_index", birth_index)
        object.__setattr__(self, "death_index", death_index)
        object.__setattr__(self, "kind", self.kind.strip())

    @property
    def is_infinite(self) -> bool:
        """Whether the class survives the complete finite filtration."""

        return math.isinf(self.death)

    def contains(self, filtration_value: Any) -> bool:
        """Return whether this interval is alive at ``filtration_value``."""

        value = _real(
            filtration_value,
            label="filtration_value",
            allow_positive_infinity=True,
        )
        if value == math.inf:
            return self.is_infinite
        return self.birth <= value < self.death

    def as_pair(self) -> tuple[float, float]:
        """Return the numerical ``(birth, death)`` pair."""

        return (self.birth, self.death)


@dataclass(frozen=True, slots=True)
class PersistenceDiagnostics:
    """Compact provenance and workload statistics from the H0/H1 core.

    All counters default to zero so partial backends can report only the
    quantities they naturally maintain.  ``generator_counts`` stores named
    families such as ``("bigon", 12)`` and remains immutable and serializable.
    """

    vertex_count: int = 0
    edge_count: int = 0
    critical_weight_count: int = 0
    negative_edge_count: int = 0
    positive_edge_count: int = 0
    boundary_generator_count: int = 0
    boundary_rank: int = 0
    generator_counts: tuple[tuple[str, int], ...] = ()
    h0_backend: str = "union-find"
    h1_backend: str = "incremental-boundary-reduction"
    coefficient_field: str = "unspecified"
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        count_names = (
            "vertex_count",
            "edge_count",
            "critical_weight_count",
            "negative_edge_count",
            "positive_edge_count",
            "boundary_generator_count",
            "boundary_rank",
        )
        for name in count_names:
            object.__setattr__(self, name, _integer(getattr(self, name), label=name))

        try:
            raw_generator_counts = tuple(self.generator_counts)
        except TypeError as exc:
            raise TypeError(
                "generator_counts must be an iterable of (name, count) pairs"
            ) from exc
        normalized_counts: list[tuple[str, int]] = []
        seen_names: set[str] = set()
        for position, item in enumerate(raw_generator_counts):
            try:
                values = tuple(item)
            except TypeError as exc:
                raise TypeError(
                    f"generator_counts[{position}] must be a (name, count) pair"
                ) from exc
            if len(values) != 2:
                raise ValueError(
                    f"generator_counts[{position}] must be a (name, count) pair"
                )
            name, count = values
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    f"generator_counts[{position}] name must be a nonempty string"
                )
            name = name.strip()
            if name in seen_names:
                raise ValueError(f"duplicate generator family name: {name!r}")
            seen_names.add(name)
            normalized_counts.append(
                (name, _integer(count, label=f"generator_counts[{position}] count"))
            )
        object.__setattr__(self, "generator_counts", tuple(normalized_counts))

        for name in ("h0_backend", "h1_backend", "coefficient_field"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
            object.__setattr__(self, name, value.strip())

        try:
            notes = tuple(self.notes)
        except TypeError as exc:
            raise TypeError("notes must be an iterable of strings") from exc
        if any(not isinstance(note, str) for note in notes):
            raise TypeError("every diagnostics note must be a string")
        object.__setattr__(self, "notes", notes)

    @property
    def generator_count_by_kind(self) -> Mapping[str, int]:
        """Read-only named view of :attr:`generator_counts`."""

        return MappingProxyType(dict(self.generator_counts))


class PersistenceResult:
    """Sorted persistence intervals with barcode and Betti-curve helpers.

    Intervals are canonicalized into dimension-first order.  The object exposes
    only immutable tuples and read-only mappings, making it safe to share
    between compatibility wrappers and presentation code.
    """

    __slots__ = (
        "_intervals",
        "_by_dimension",
        "_diagnostics",
        "_max_dimension",
    )

    def __init__(
        self,
        intervals: Iterable[BarcodeInterval] = (),
        diagnostics: PersistenceDiagnostics | None = None,
        max_dimension: int | None = None,
    ) -> None:
        if isinstance(intervals, (str, bytes, bytearray)):
            raise TypeError("intervals must be an iterable of BarcodeInterval objects")
        try:
            interval_tuple = tuple(intervals)
        except TypeError as exc:
            raise TypeError(
                "intervals must be an iterable of BarcodeInterval objects"
            ) from exc
        if any(not isinstance(interval, BarcodeInterval) for interval in interval_tuple):
            raise TypeError("every interval must be a BarcodeInterval")

        ordered = tuple(
            sorted(
                interval_tuple,
                key=lambda interval: (
                    interval.dimension,
                    interval.birth,
                    interval.death,
                    math.inf if interval.birth_index is None else interval.birth_index,
                    math.inf if interval.death_index is None else interval.death_index,
                    interval.kind,
                ),
            )
        )
        grouped: dict[int, list[BarcodeInterval]] = {}
        for interval in ordered:
            grouped.setdefault(interval.dimension, []).append(interval)
        immutable_grouped = {
            dimension: tuple(dimension_intervals)
            for dimension, dimension_intervals in grouped.items()
        }

        if diagnostics is None:
            diagnostics = PersistenceDiagnostics()
        if not isinstance(diagnostics, PersistenceDiagnostics):
            raise TypeError("diagnostics must be a PersistenceDiagnostics object")

        largest_present = max(immutable_grouped, default=None)
        if max_dimension is None:
            normalized_max_dimension = largest_present
        else:
            normalized_max_dimension = _integer(
                max_dimension, label="max_dimension"
            )
            if (
                largest_present is not None
                and normalized_max_dimension < largest_present
            ):
                raise ValueError(
                    "max_dimension cannot be smaller than an interval dimension"
                )

        object.__setattr__(self, "_intervals", ordered)
        object.__setattr__(
            self, "_by_dimension", MappingProxyType(immutable_grouped)
        )
        object.__setattr__(self, "_diagnostics", diagnostics)
        object.__setattr__(self, "_max_dimension", normalized_max_dimension)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __len__(self) -> int:
        """Return the total number of barcode intervals."""

        return len(self._intervals)

    def __iter__(self):
        """Iterate over all intervals in canonical order."""

        return iter(self._intervals)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(intervals={self._intervals!r}, "
            f"diagnostics={self._diagnostics!r}, "
            f"max_dimension={self._max_dimension!r})"
        )

    @property
    def intervals(self) -> tuple[BarcodeInterval, ...]:
        """All intervals in canonical dimension-first order."""

        return self._intervals

    @property
    def intervals_by_dimension(self) -> Mapping[int, tuple[BarcodeInterval, ...]]:
        """Read-only grouping of intervals by homological dimension."""

        return self._by_dimension

    @property
    def diagnostics(self) -> PersistenceDiagnostics:
        """Backend provenance and computation statistics."""

        return self._diagnostics

    @property
    def max_dimension(self) -> int | None:
        """Largest requested dimension, if it was supplied or inferable."""

        return self._max_dimension

    @property
    def dimensions(self) -> tuple[int, ...]:
        """Dimensions present in the barcode, in increasing order."""

        return tuple(self._by_dimension)

    def barcode(self, dimension: int) -> tuple[BarcodeInterval, ...]:
        """Return the sorted barcode for one homological dimension."""

        normalized_dimension = _integer(dimension, label="dimension")
        return self._by_dimension.get(normalized_dimension, ())

    def as_pairs(self, dimension: int) -> tuple[tuple[float, float], ...]:
        """Return one dimension as numerical ``(birth, death)`` pairs."""

        return tuple(interval.as_pair() for interval in self.barcode(dimension))

    def betti_numbers_at(
        self,
        filtration_value: Any,
        max_dimension: int | None = None,
    ) -> tuple[int, ...]:
        """Evaluate Betti numbers using half-open interval membership.

        At positive infinity, only essential intervals are counted.  When
        ``max_dimension`` is omitted, the tuple ends at the result's stored
        requested dimension (or the largest represented dimension for a
        directly constructed result).  A result with no inferable or supplied
        dimension returns ``()``.
        """

        value = _real(
            filtration_value,
            label="filtration_value",
            allow_positive_infinity=True,
        )
        if max_dimension is None:
            if self._max_dimension is None:
                return ()
            final_dimension = self._max_dimension
        else:
            final_dimension = _integer(max_dimension, label="max_dimension")

        return tuple(
            sum(interval.contains(value) for interval in self.barcode(dimension))
            for dimension in range(final_dimension + 1)
        )

    def betti_curve(
        self,
        thresholds: Iterable[Any],
        max_dimension: int | None = None,
    ) -> tuple[tuple[int, ...], ...]:
        """Evaluate :meth:`betti_numbers_at` at each supplied threshold."""

        if isinstance(thresholds, (str, bytes, bytearray)):
            raise TypeError("thresholds must be an iterable of real numbers")
        try:
            threshold_tuple = tuple(thresholds)
        except TypeError as exc:
            raise TypeError("thresholds must be an iterable of real numbers") from exc
        return tuple(
            self.betti_numbers_at(value, max_dimension=max_dimension)
            for value in threshold_tuple
        )

    def print_barcodes(
        self,
        *,
        file: TextIO | None = None,
        show_kind: bool = False,
    ) -> None:
        """Print grouped half-open intervals in a compact traditional form.

        Set ``show_kind=True`` to append the internal pairing or backend label
        stored on each interval.
        """

        if not isinstance(show_kind, bool):
            raise TypeError("show_kind must be a Boolean")

        destination = sys.stdout if file is None else file
        if not self._by_dimension:
            print("(no barcode intervals)", file=destination)
            return
        for dimension in self.dimensions:
            print(f"H{dimension}:", file=destination)
            for interval in self.barcode(dimension):
                death = "inf" if interval.is_infinite else f"{interval.death:g}"
                kind = (
                    f" ({interval.kind})"
                    if show_kind and interval.kind != "ordinary"
                    else ""
                )
                print(
                    f"  [{interval.birth:g}, {death}){kind}",
                    file=destination,
                )
