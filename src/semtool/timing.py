"""Timing helper for benchmarking processing functions."""

import statistics
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Timing:
    """Runtimes of a benchmarked function: one entry per timed run, in seconds per call."""

    times_s: tuple[float, ...]

    @property
    def median_s(self) -> float:
        """Typical runtime; robust to the occasional run slowed by background activity."""
        return statistics.median(self.times_s)

    @property
    def min_s(self) -> float:
        """Best-case runtime; the closest estimate of the code's intrinsic cost."""
        return min(self.times_s)


def time_call(
    func: Callable[..., T],
    *args: Any,
    repeat: int = 7,
    warmup: int = 1,
    number: int = 1,
    **kwargs: Any,
) -> tuple[T, Timing]:
    """Call ``func(*args, **kwargs)`` repeatedly and measure its runtime.

    The function is first called ``warmup`` times untimed (thread pools, caches and
    allocations settle). Then ``repeat`` timed runs follow; each run calls the function
    ``number`` times and records the average time per call, which keeps very fast
    functions above the timer's resolution.

    ``repeat``, ``warmup`` and ``number`` are consumed here, so ``func`` cannot receive
    keyword arguments with those names; wrap it in a lambda if it needs them.

    Returns the result of the last call and the :class:`Timing`.
    """
    if repeat < 1:
        raise ValueError(f"repeat must be >= 1, got {repeat}")
    if number < 1:
        raise ValueError(f"number must be >= 1, got {number}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")

    for _ in range(warmup):
        func(*args, **kwargs)

    times = []
    for _ in range(repeat):
        start = perf_counter()
        for _ in range(number):
            result = func(*args, **kwargs)
        times.append((perf_counter() - start) / number)

    return result, Timing(times_s=tuple(times))
