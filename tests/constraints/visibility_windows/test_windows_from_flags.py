"""``visibility_windows_from_flags`` builds windows from caller-supplied flags
by the rule the library uses for its own."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from astropy.time import Time  # type: ignore[import-untyped]

from rust_ephem import (
    EarthLimbConstraint,
    SunConstraint,
    TLEEphemeris,
    VisibilityWindowResult,
    visibility_windows_from_flags,
)

TLE1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
TLE2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"
BEGIN = datetime(2024, 1, 1, tzinfo=timezone.utc)
TIMES = [BEGIN + timedelta(minutes=i) for i in range(6)]
VISIBLE = [True, False, True, True, False, True]


def test_windows_are_runs_of_visible_samples() -> None:
    windows = visibility_windows_from_flags(TIMES, VISIBLE)
    assert [(w.start_time, w.end_time, w.duration_seconds) for w in windows] == [
        (TIMES[0], TIMES[0], 0.0),
        (TIMES[2], TIMES[3], 60.0),
        (TIMES[5], TIMES[5], 0.0),
    ]
    assert all(w.start_cause is None and w.end_cause is None for w in windows)


def test_causes_are_the_rules_violated_next_to_the_window() -> None:
    causes = {
        "wind": [False, True, False, False, True, False],
        "cloud": [False, True, False, False, False, False],
        "dew": [False] * 6,
    }
    windows = visibility_windows_from_flags(TIMES, VISIBLE, causes)
    assert [(w.start_cause, w.end_cause) for w in windows] == [
        (None, ["wind", "cloud"]),
        (["wind", "cloud"], ["wind"]),
        (["wind"], None),
    ]


def test_no_rule_violated_next_to_a_window_is_an_empty_list() -> None:
    windows = visibility_windows_from_flags(
        TIMES[:3], [False, True, False], {"wind": [False, False, False]}
    )
    assert [(w.start_cause, w.end_cause) for w in windows] == [([], [])]


def test_time_forms_agree() -> None:
    expected = visibility_windows_from_flags(TIMES, VISIBLE)
    naive = np.array([t.replace(tzinfo=None) for t in TIMES], dtype="datetime64[us]")
    assert visibility_windows_from_flags(naive, np.array(VISIBLE)) == expected
    assert visibility_windows_from_flags(Time(TIMES), VISIBLE) == expected


def test_no_visible_sample_and_no_sample_give_no_window() -> None:
    assert visibility_windows_from_flags(TIMES, [False] * 6) == []
    assert visibility_windows_from_flags([], []) == []


def test_matches_the_windows_of_evaluate(ensure_planetary_data: None) -> None:
    ephem = TLEEphemeris(TLE1, TLE2, BEGIN, BEGIN + timedelta(hours=6), 60)
    result = (SunConstraint(min_angle=45) | EarthLimbConstraint(min_angle=15)).evaluate(
        ephem, 120.0, 10.0
    )
    assert len(result.visibility) > 1
    visible = ~np.asarray(result.constraint_array)
    windows = visibility_windows_from_flags(result.timestamps, visible)
    assert [(w.start_time, w.end_time, w.duration_seconds) for w in windows] == [
        (w.start_time, w.end_time, w.duration_seconds) for w in result.visibility
    ]


def test_invalid_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="same length"):
        visibility_windows_from_flags(TIMES[:3], VISIBLE)
    with pytest.raises(ValueError, match="increasing order"):
        visibility_windows_from_flags(TIMES[::-1], VISIBLE)
    with pytest.raises(ValueError, match="increasing order"):
        visibility_windows_from_flags([TIMES[0], TIMES[0]], [True, True])
    with pytest.raises(ValueError, match="one value per time"):
        visibility_windows_from_flags(TIMES, VISIBLE, {"wind": [True]})
    with pytest.raises(ValueError, match="one-dimensional"):
        visibility_windows_from_flags(TIMES, [VISIBLE])


def test_fractional_window_duration() -> None:
    times = [BEGIN, BEGIN + timedelta(microseconds=500123)]
    (window,) = visibility_windows_from_flags(times, [True, True])
    assert isinstance(window, VisibilityWindowResult)
    assert window.duration_seconds == pytest.approx(0.500123)
