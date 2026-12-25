"""roll_range(tolerance_deg=...) refines range ends by bisection."""

from __future__ import annotations

from datetime import datetime

import pytest

import rust_ephem
from rust_ephem.constraints import (
    BrightStarConstraint,
    RustConstraintMixin,
    SolarRollConstraint,
    SunConstraint,
)

TOLERANCE = 0.001

_STRIP = [(-0.05, 0.1), (0.05, 0.1), (0.05, 0.3), (-0.05, 0.3)]


@pytest.fixture
def time(tle_ephem: rust_ephem.TLEEphemeris) -> datetime:
    return tle_ephem.timestamp[len(tle_ephem.timestamp) // 2]  # type: ignore


def _satisfied(
    constraint: RustConstraintMixin,
    ephem: rust_ephem.TLEEphemeris,
    time: datetime,
    ra: float,
    dec: float,
    roll: float,
) -> bool:
    return not constraint.in_constraint(time, ephem, ra, dec, target_roll=roll)


def _edge(
    constraint: RustConstraintMixin,
    ephem: rust_ephem.TLEEphemeris,
    time: datetime,
    ra: float,
    dec: float,
    satisfied: float,
    violated: float,
) -> float:
    """Independent bisection of a range end with in_constraint."""
    for _ in range(40):
        middle = 0.5 * (satisfied + violated)
        if _satisfied(constraint, ephem, time, ra, dec, middle):
            satisfied = middle
        else:
            violated = middle
    return satisfied


def test_solar_roll_band_ends_match_analytic_ends(
    tle_ephem: rust_ephem.TLEEphemeris, time: datetime
) -> None:
    half_width = 20.0
    constraint = SolarRollConstraint(tolerance_deg=half_width)
    ra, dec = 250.0, -30.0
    ((lo, hi),) = constraint.roll_range(
        time, tle_ephem, ra, dec, tolerance_deg=TOLERANCE
    )

    # The band is 2 * half_width wide about the optimum roll.
    middle = 0.5 * (lo + hi)
    low_edge = _edge(constraint, tle_ephem, time, ra, dec, middle, middle - 30.0)
    high_edge = _edge(constraint, tle_ephem, time, ra, dec, middle, middle + 30.0)
    assert high_edge - low_edge == pytest.approx(2.0 * half_width, abs=1e-6)
    optimum = 0.5 * (low_edge + high_edge)

    assert 0.0 <= lo - (optimum - half_width) <= TOLERANCE
    assert 0.0 <= (optimum + half_width) - hi <= TOLERANCE
    assert _satisfied(constraint, tle_ephem, time, ra, dec, lo)
    assert _satisfied(constraint, tle_ephem, time, ra, dec, hi)
    assert not _satisfied(constraint, tle_ephem, time, ra, dec, lo - TOLERANCE)
    assert not _satisfied(constraint, tle_ephem, time, ra, dec, hi + TOLERANCE)


def test_refined_range_through_360_reaches_the_seam(
    tle_ephem: rust_ephem.TLEEphemeris, time: datetime
) -> None:
    half_width = 60.0
    constraint = SolarRollConstraint(tolerance_deg=half_width)
    ra, dec = 60.0, 5.0
    first, last = constraint.roll_range(
        time, tle_ephem, ra, dec, tolerance_deg=TOLERANCE
    )
    assert first[0] == 0.0
    assert last[1] == 360.0

    hi, lo = first[1], last[0]
    assert (hi + 360.0) - lo == pytest.approx(2.0 * half_width, abs=2.0 * TOLERANCE)
    assert (hi + 360.0) - lo <= 2.0 * half_width
    assert _satisfied(constraint, tle_ephem, time, ra, dec, lo)
    assert _satisfied(constraint, tle_ephem, time, ra, dec, hi)
    assert not _satisfied(constraint, tle_ephem, time, ra, dec, lo - TOLERANCE)
    assert not _satisfied(constraint, tle_ephem, time, ra, dec, hi + TOLERANCE)


def test_two_ranges_have_every_end_refined(
    tle_ephem: rust_ephem.TLEEphemeris, time: datetime
) -> None:
    star = BrightStarConstraint(stars=[(60.0, 5.2)], fov_polygon=_STRIP)
    constraint = SolarRollConstraint(tolerance_deg=60.0) | star
    ra, dec = 60.0, 5.0
    step = 5.0
    sampled = constraint.roll_range(time, tle_ephem, ra, dec, n_roll_samples=72)
    refined = constraint.roll_range(
        time, tle_ephem, ra, dec, n_roll_samples=72, tolerance_deg=TOLERANCE
    )
    assert len(sampled) == len(refined) == 2

    for (sampled_lo, sampled_hi), (lo, hi) in zip(sampled, refined):
        # Each end moves outward from its sample by less than one step.
        assert sampled_lo - step < lo < sampled_lo
        assert sampled_hi < hi < sampled_hi + step
        assert _satisfied(constraint, tle_ephem, time, ra, dec, lo)
        assert _satisfied(constraint, tle_ephem, time, ra, dec, hi)
        assert not _satisfied(constraint, tle_ephem, time, ra, dec, lo - TOLERANCE)
        assert not _satisfied(constraint, tle_ephem, time, ra, dec, hi + TOLERANCE)


def test_upper_end_is_refined_past_the_last_sample(
    tle_ephem: rust_ephem.TLEEphemeris, time: datetime
) -> None:
    constraint = SolarRollConstraint(tolerance_deg=20.0)
    ra, dec = 120.0, 40.0
    assert constraint.roll_range(time, tle_ephem, ra, dec)[-1][1] == 359.0
    ((_, hi),) = constraint.roll_range(
        time, tle_ephem, ra, dec, tolerance_deg=TOLERANCE
    )
    assert 359.0 < hi < 360.0
    assert _satisfied(constraint, tle_ephem, time, ra, dec, hi)
    assert not _satisfied(constraint, tle_ephem, time, ra, dec, hi + TOLERANCE)


def test_lower_end_at_zero_is_refined_across_the_seam(
    tle_ephem: rust_ephem.TLEEphemeris, time: datetime
) -> None:
    constraint = SolarRollConstraint(tolerance_deg=20.0)
    ra, dec = 30.0, 10.0
    # The edge is between the last violated sample and 360 degrees.
    assert not _satisfied(constraint, tle_ephem, time, ra, dec, -5.0)
    (lo, hi), (wrapped, end) = constraint.roll_range(
        time, tle_ephem, ra, dec, n_roll_samples=72, tolerance_deg=TOLERANCE
    )
    assert lo == 0.0 and end == 360.0
    assert 355.0 < wrapped < end
    assert _satisfied(constraint, tle_ephem, time, ra, dec, wrapped)
    assert not _satisfied(constraint, tle_ephem, time, ra, dec, wrapped - TOLERANCE)
    assert hi + end - wrapped == pytest.approx(40.0, abs=2 * TOLERANCE)
    assert not _satisfied(constraint, tle_ephem, time, ra, dec, hi + TOLERANCE)


def test_full_circle_and_empty_result_are_unchanged(
    tle_ephem: rust_ephem.TLEEphemeris, time: datetime
) -> None:
    always = SunConstraint(min_angle=1.0)
    never = SunConstraint(min_angle=179.0)
    assert always.roll_range(time, tle_ephem, 30.0, 10.0, tolerance_deg=TOLERANCE) == [
        (0.0, 359.0)
    ]
    assert never.roll_range(time, tle_ephem, 30.0, 10.0, tolerance_deg=TOLERANCE) == []


def test_no_tolerance_returns_the_sampled_ends(
    tle_ephem: rust_ephem.TLEEphemeris, time: datetime
) -> None:
    constraint = SolarRollConstraint(tolerance_deg=20.0)
    assert constraint.roll_range(time, tle_ephem, 250.0, -30.0, tolerance_deg=None) == [
        (150.0, 189.0)
    ]


def test_apparent_ends_are_satisfied_as_seen(
    tle_ephem: rust_ephem.TLEEphemeris, time: datetime
) -> None:
    constraint = SunConstraint(min_angle=80.0).boresight_offset(yaw_deg=90.0)
    ra, dec = 30.0, 10.0
    ((lo, hi),) = constraint.roll_range(
        time, tle_ephem, ra, dec, apparent=True, tolerance_deg=TOLERANCE
    )
    for inside, outside in ((lo, lo - TOLERANCE), (hi, hi + TOLERANCE)):
        assert not constraint.in_constraint(
            time, tle_ephem, ra, dec, target_roll=inside, apparent=True
        )
        assert constraint.in_constraint(
            time, tle_ephem, ra, dec, target_roll=outside, apparent=True
        )


@pytest.mark.parametrize("tolerance", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_tolerance_is_rejected(
    tle_ephem: rust_ephem.TLEEphemeris, time: datetime, tolerance: float
) -> None:
    constraint = SolarRollConstraint(tolerance_deg=20.0)
    with pytest.raises(ValueError, match="tolerance_deg"):
        constraint.roll_range(time, tle_ephem, 30.0, 10.0, tolerance_deg=tolerance)


@pytest.mark.parametrize("apparent", [False, True])
def test_roll_range_requires_one_time(
    tle_ephem: rust_ephem.TLEEphemeris, time: datetime, apparent: bool
) -> None:
    constraint = SunConstraint(min_angle=20.0)
    for times in ([], [time, time]):
        with pytest.raises(ValueError, match="exactly one time"):
            constraint.roll_range(times, tle_ephem, 30.0, 10.0, apparent=apparent)  # type: ignore[arg-type]
