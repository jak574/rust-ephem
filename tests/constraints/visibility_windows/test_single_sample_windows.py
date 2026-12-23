"""A run of one visible sample is a visibility window, wherever it lies in the
evaluated period and whichever method reports the windows."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from rust_ephem import EarthLimbConstraint, TLEEphemeris

TLE1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
TLE2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"
BEGIN = datetime(2024, 1, 1, tzinfo=timezone.utc)
RA, DEC = 120.0, 10.0


@pytest.fixture(scope="module")
def ephem(ensure_planetary_data: None) -> TLEEphemeris:
    return TLEEphemeris(TLE1, TLE2, BEGIN, BEGIN + timedelta(hours=6), 60)


def select(ephem: TLEEphemeris, pattern: str) -> list[datetime]:
    """Increasing ephemeris times that are visible ("v") or violated ("x") in turn."""
    constraint = EarthLimbConstraint(min_angle=15)
    violated = np.asarray(constraint.in_constraint_batch(ephem, [RA], [DEC]))[0]
    times: list[datetime] = []
    last = -1
    for wanted in pattern:
        pool = np.flatnonzero(violated == (wanted == "x"))
        last = int(pool[pool > last][0])
        times.append(ephem.timestamp[last])
    return times


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("v", [(0, 0)]),
        ("x", []),
        ("vx", [(0, 0)]),
        ("xv", [(1, 1)]),
        ("xvx", [(1, 1)]),
        ("vxv", [(0, 0), (2, 2)]),
        ("xvxvvx", [(1, 1), (3, 4)]),
    ],
)
def test_single_sample_runs_are_windows(
    ephem: TLEEphemeris, pattern: str, expected: list[tuple[int, int]]
) -> None:
    constraint = EarthLimbConstraint(min_angle=15)
    times = select(ephem, pattern)
    bounds = [(times[first], times[last]) for first, last in expected]

    result = constraint.evaluate(ephem, RA, DEC, times=times)
    assert [(w.start_time, w.end_time) for w in result.visibility] == bounds

    indexed = constraint.visibility_windows(ephem, [RA], [DEC], times=times)[0]
    assert [tuple(w) for w in indexed.tolist()] == expected

    moving = constraint.evaluate_moving_body(
        ephem,
        target_ras=[RA] * len(times),
        target_decs=[DEC] * len(times),
        times=times,
    )
    assert [(w.start_time, w.end_time) for w in moving.visibility] == bounds

    durations = [
        (times[last] - times[first]).total_seconds() for first, last in expected
    ]
    assert [w.duration_seconds for w in result.visibility] == durations
    assert [w.duration_seconds for w in moving.visibility] == durations


def test_single_sample_window_has_zero_duration_and_causes(
    ephem: TLEEphemeris,
) -> None:
    times = select(ephem, "xvx")
    result = EarthLimbConstraint(min_angle=15).evaluate(ephem, RA, DEC, times=times)
    (window,) = result.visibility
    assert window.start_time == window.end_time == times[1]
    assert window.duration_seconds == 0
    assert window.start_cause == window.end_cause == ["earth_limb"]
