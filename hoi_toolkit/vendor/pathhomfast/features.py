"""Fixed-length Betti-curve features derived from persistence barcodes.

The functions in this module sample half-open barcode intervals on a shared
filtration grid.  Rows correspond to filtration thresholds, columns correspond
to selected homology dimensions, and the flattened vector is threshold-major.
Using the same thresholds and dimensions for every sample produces features of
identical length for machine-learning workflows.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math
import operator
from typing import Any

from .results import PersistenceResult


def _finite_real(value: Any, *, label: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{label} must be a finite real number")
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{label} must be a finite real number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{label} must be finite")
    return converted


def _dimensions(
    result: PersistenceResult,
    dimensions: Iterable[Any] | None,
) -> tuple[int, ...]:
    if dimensions is None:
        if result.max_dimension is None:
            inferred = result.dimensions
            if not inferred:
                raise ValueError(
                    "dimensions must be supplied when the result has no requested dimension"
                )
            return inferred
        return tuple(range(result.max_dimension + 1))

    if isinstance(dimensions, (str, bytes, bytearray)):
        raise TypeError("dimensions must be an iterable of non-negative integers")
    try:
        raw_dimensions = tuple(dimensions)
    except TypeError as exc:
        raise TypeError(
            "dimensions must be an iterable of non-negative integers"
        ) from exc
    if not raw_dimensions:
        raise ValueError("dimensions must contain at least one dimension")

    normalized: list[int] = []
    for position, raw_dimension in enumerate(raw_dimensions):
        if isinstance(raw_dimension, bool):
            raise TypeError(f"dimensions[{position}] must be a non-negative integer")
        try:
            dimension = operator.index(raw_dimension)
        except TypeError as exc:
            raise TypeError(
                f"dimensions[{position}] must be a non-negative integer"
            ) from exc
        if dimension < 0:
            raise ValueError(f"dimensions[{position}] must be non-negative")
        if dimension in normalized:
            raise ValueError(f"duplicate dimension: {dimension}")
        normalized.append(dimension)
    return tuple(normalized)


def _thresholds(values: Iterable[Any]) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError("thresholds must be an iterable of finite real numbers")
    try:
        raw_values = tuple(values)
    except TypeError as exc:
        raise TypeError(
            "thresholds must be an iterable of finite real numbers"
        ) from exc
    if not raw_values:
        raise ValueError("thresholds must contain at least one value")
    normalized = tuple(
        _finite_real(value, label=f"thresholds[{index}]")
        for index, value in enumerate(raw_values)
    )
    if any(left > right for left, right in zip(normalized, normalized[1:])):
        raise ValueError("thresholds must be in nondecreasing order")
    return normalized


@dataclass(frozen=True, slots=True)
class BettiCurveFeatures:
    """A sampled Betti table and its deterministic fixed-length vector.

    ``values[i][j]`` is the Betti number at ``thresholds[i]`` in homology
    dimension ``dimensions[j]``.  ``vector`` flattens rows from left to right.
    """

    thresholds: tuple[float, ...]
    dimensions: tuple[int, ...]
    values: tuple[tuple[int, ...], ...]

    @property
    def shape(self) -> tuple[int, int]:
        """Return ``(number_of_thresholds, number_of_dimensions)``."""

        return (len(self.thresholds), len(self.dimensions))

    @property
    def vector(self) -> tuple[int, ...]:
        """Return the threshold-major flattened feature vector."""

        return tuple(value for row in self.values for value in row)


def sample_betti_features(
    result: PersistenceResult,
    thresholds: Iterable[Any],
    *,
    dimensions: Iterable[Any] | None = None,
) -> BettiCurveFeatures:
    """Sample a barcode on caller-supplied thresholds.

    Barcode intervals use half-open membership ``birth <= t < death``.
    Infinite intervals therefore remain active at every finite threshold.
    """

    if not isinstance(result, PersistenceResult):
        raise TypeError("result must be a PersistenceResult")
    normalized_thresholds = _thresholds(thresholds)
    normalized_dimensions = _dimensions(result, dimensions)
    values = tuple(
        tuple(
            sum(interval.contains(threshold) for interval in result.barcode(dimension))
            for dimension in normalized_dimensions
        )
        for threshold in normalized_thresholds
    )
    return BettiCurveFeatures(
        thresholds=normalized_thresholds,
        dimensions=normalized_dimensions,
        values=values,
    )


def fixed_length_betti_features(
    result: PersistenceResult,
    *,
    bins: int,
    filtration_range: Iterable[Any],
    dimensions: Iterable[Any] | None = None,
) -> BettiCurveFeatures:
    """Sample a barcode on an evenly spaced fixed-length grid.

    ``filtration_range=(start, stop)`` is inclusive at both ends of the sample
    grid.  When ``bins == 1``, the sole threshold is ``start``.  Reuse the same
    range, bin count, and dimensions for every item in a data set.
    """

    if isinstance(bins, bool):
        raise TypeError("bins must be a positive integer")
    try:
        normalized_bins = operator.index(bins)
    except TypeError as exc:
        raise TypeError("bins must be a positive integer") from exc
    if normalized_bins <= 0:
        raise ValueError("bins must be positive")

    if isinstance(filtration_range, (str, bytes, bytearray)):
        raise TypeError("filtration_range must contain exactly (start, stop)")
    try:
        raw_range = tuple(filtration_range)
    except TypeError as exc:
        raise TypeError(
            "filtration_range must contain exactly (start, stop)"
        ) from exc
    if len(raw_range) != 2:
        raise ValueError("filtration_range must contain exactly (start, stop)")
    start = _finite_real(raw_range[0], label="filtration_range start")
    stop = _finite_real(raw_range[1], label="filtration_range stop")
    if stop < start:
        raise ValueError("filtration_range stop must not be smaller than start")

    if normalized_bins == 1:
        grid = (start,)
    else:
        step = (stop - start) / (normalized_bins - 1)
        grid = tuple(
            stop if index == normalized_bins - 1 else start + index * step
            for index in range(normalized_bins)
        )
    return sample_betti_features(result, grid, dimensions=dimensions)


__all__ = [
    "BettiCurveFeatures",
    "fixed_length_betti_features",
    "sample_betti_features",
]
