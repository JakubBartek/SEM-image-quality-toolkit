"""Tests for semtool.timing.

Real runtimes vary between runs, so the arithmetic is tested with a fake clock.
"""

import dataclasses

import pytest

from semtool import timing
from semtool.timing import Timing, time_call


@pytest.fixture
def fake_clock(monkeypatch):
    """Replace perf_counter with a clock that returns the given readings in order."""

    def install(*readings: float) -> None:
        it = iter(readings)
        monkeypatch.setattr(timing, "perf_counter", lambda: next(it))

    return install


class Counter:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1


# --- call behaviour ---------------------------------------------------------


@pytest.mark.parametrize(
    ("warmup", "repeat", "number"),
    [(0, 1, 1), (1, 7, 1), (2, 3, 5)],
)
def test_calls_function_warmup_plus_repeat_times_number(warmup, repeat, number):
    func = Counter()

    time_call(func, warmup=warmup, repeat=repeat, number=number)

    assert func.calls == warmup + repeat * number


def test_returns_function_result():
    result, _ = time_call(lambda: [1, 2, 3])

    assert result == [1, 2, 3]


def test_passes_positional_and_keyword_arguments():
    def func(a, b, *, scale):
        return (a + b) * scale

    result, _ = time_call(func, 2, 3, scale=10)

    assert result == 50


def test_records_one_time_per_timed_run():
    _, t = time_call(lambda: None, repeat=4)

    assert len(t.times_s) == 4
    assert all(x >= 0 for x in t.times_s)


# --- arithmetic (fake clock) ------------------------------------------------


def test_median_and_min_from_fake_clock(fake_clock):
    # Three timed runs: start/stop readings give durations 1, 3 and 2 seconds.
    fake_clock(0.0, 1.0, 1.0, 4.0, 4.0, 6.0)

    _, t = time_call(lambda: None, repeat=3, warmup=0)

    assert t.times_s == (1.0, 3.0, 2.0)
    assert t.median_s == 2.0
    assert t.min_s == 1.0


def test_median_ignores_one_slow_outlier(fake_clock):
    # Durations 1, 1, 100, 1, 1: the mean would be 20.8, the median stays 1.
    fake_clock(0, 1, 1, 2, 2, 102, 102, 103, 103, 104)

    _, t = time_call(lambda: None, repeat=5, warmup=0)

    assert t.median_s == 1


def test_number_divides_run_time_into_per_call_time(fake_clock):
    # One run of 4 calls taking 2 seconds in total: 0.5 s per call.
    fake_clock(0.0, 2.0)

    _, t = time_call(lambda: None, repeat=1, warmup=0, number=4)

    assert t.times_s == (0.5,)


def test_warmup_calls_are_not_timed(fake_clock):
    # Only the single timed run reads the clock; warmup calls must not consume readings.
    fake_clock(10.0, 13.0)

    _, t = time_call(lambda: None, repeat=1, warmup=3)

    assert t.times_s == (3.0,)


def test_median_of_even_repeat_averages_middle_values():
    t = Timing(times_s=(4.0, 1.0, 3.0, 2.0))

    assert t.median_s == 2.5


# --- validation and immutability --------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [{"repeat": 0}, {"number": 0}, {"warmup": -1}],
)
def test_rejects_invalid_settings(kwargs):
    func = Counter()

    with pytest.raises(ValueError):
        time_call(func, **kwargs)
    assert func.calls == 0  # validated before anything runs


def test_timing_is_immutable():
    t = Timing(times_s=(1.0,))

    with pytest.raises(dataclasses.FrozenInstanceError):
        t.times_s = (2.0,)
