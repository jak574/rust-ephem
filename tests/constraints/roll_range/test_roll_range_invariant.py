"""roll_range must agree with in_constraint evaluated one roll at a time.

Every sampled roll inside a returned range is satisfied at that fixed
``target_roll`` and every sampled roll outside is violated, for each kind of
roll-dependent leaf.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

import pytest

import rust_ephem
from rust_ephem.constraints import (
    BodyConstraint,
    BrightStarConstraint,
    RustConstraintMixin,
    SolarRollConstraint,
    SunConstraint,
)

N_ROLL_SAMPLES = 72

# Off-centre strip: a star 0.2 deg from the boresight is inside at some rolls only.
_STRIP = [(-0.05, 0.1), (0.05, 0.1), (0.05, 0.3), (-0.05, 0.3)]
_SQUARE = [(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)]
_WIDE_STRIP = [(-15.0, 5.0), (15.0, 5.0), (15.0, 25.0), (-15.0, 25.0)]

Case = tuple[RustConstraintMixin, float, float]


def _polygon_bright_star(ephem: rust_ephem.TLEEphemeris, index: int) -> Case:
    return BrightStarConstraint(stars=[(60.2, 5.0)], fov_polygon=_STRIP), 60.0, 5.0


def _pinned_star_count(ephem: rust_ephem.TLEEphemeris, index: int) -> Case:
    star = BrightStarConstraint(
        stars=[(60.2, 5.0), (60.21, 5.0)],
        fov_polygon=_STRIP,
        roll_deg=45.0,
        min_stars=2,
    )
    return star, 60.0, 5.0


def _pinned_panel(ephem: rust_ephem.TLEEphemeris, index: int) -> Case:
    solar = SolarRollConstraint(
        tolerance_deg=15.0, roll_deg=45.0, panel_normal=(0.0, 0.0, 1.0)
    )
    return solar, 60.0, 5.0


def _polygon_body(ephem: rust_ephem.TLEEphemeris, index: int) -> Case:
    moon = ephem.moon[index]
    constraint = BodyConstraint(body="Moon", fov_polygon=_WIDE_STRIP)
    return constraint, float(moon.ra.deg) + 12.0, float(moon.dec.deg)


def _solar_roll_or_polygon_bright_star(
    ephem: rust_ephem.TLEEphemeris, index: int
) -> Case:
    star = BrightStarConstraint(stars=[(60.0, 5.2)], fov_polygon=_STRIP)
    return SolarRollConstraint(tolerance_deg=60.0) | star, 60.0, 5.0


def _offset_direction(ephem: rust_ephem.TLEEphemeris, index: int) -> Case:
    return SunConstraint(min_angle=80.0).boresight_offset(yaw_deg=90.0), 30.0, 10.0


def _offset_polygon(ephem: rust_ephem.TLEEphemeris, index: int) -> Case:
    star = BrightStarConstraint(stars=[(60.3, 5.0)], fov_polygon=_SQUARE)
    return star.boresight_offset(pitch_deg=0.3, yaw_deg=0.2), 60.0, 5.0


CASES: list[Callable[[rust_ephem.TLEEphemeris, int], Case]] = [
    _polygon_bright_star,
    _pinned_star_count,
    _pinned_panel,
    _polygon_body,
    _solar_roll_or_polygon_bright_star,
    _offset_direction,
    _offset_polygon,
]


def assert_ranges_match_fixed_rolls(
    constraint: RustConstraintMixin,
    ephem: rust_ephem.TLEEphemeris,
    time: datetime,
    ra: float,
    dec: float,
    apparent: bool = False,
) -> list[tuple[float, float]]:
    """Check every sampled roll against in_constraint and return the ranges."""
    ranges = constraint.roll_range(
        time, ephem, ra, dec, n_roll_samples=N_ROLL_SAMPLES, apparent=apparent
    )
    rolls = [i * 360.0 / N_ROLL_SAMPLES for i in range(N_ROLL_SAMPLES)]
    satisfied = [
        not constraint.in_constraint(
            time, ephem, ra, dec, target_roll=roll, apparent=apparent
        )
        for roll in rolls
    ]
    in_range = [any(lo <= roll <= hi for lo, hi in ranges) for roll in rolls]
    assert in_range == satisfied
    # A case that every roll satisfies, or none, would not test the roll.
    assert any(satisfied) and not all(satisfied)
    return ranges


@pytest.mark.parametrize("apparent", [False, True])
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__.lstrip("_"))
def test_roll_range_matches_in_constraint_at_each_roll(
    tle_ephem: rust_ephem.TLEEphemeris,
    case: Callable[[rust_ephem.TLEEphemeris, int], Case],
    apparent: bool,
) -> None:
    index = len(tle_ephem.timestamp) // 2
    constraint, ra, dec = case(tle_ephem, index)
    assert_ranges_match_fixed_rolls(
        constraint, tle_ephem, tle_ephem.timestamp[index], ra, dec, apparent
    )


def _largest_satisfied_sun_angle(
    ephem: rust_ephem.TLEEphemeris, time: datetime, roll: float, apparent: bool
) -> float:
    """Bisect the Sun-angle limit an offset boresight just satisfies at one roll."""
    satisfied, violated = 0.0, 180.0
    for _ in range(50):
        limit = 0.5 * (satisfied + violated)
        constraint = SunConstraint(min_angle=limit).boresight_offset(yaw_deg=90.0)
        if constraint.in_constraint(
            time, ephem, 30.0, 10.0, target_roll=roll, apparent=apparent
        ):
            violated = limit
        else:
            satisfied = limit
    return satisfied


def test_apparent_roll_range_differs_from_geometric_at_a_boundary(
    tle_ephem: rust_ephem.TLEEphemeris,
) -> None:
    time = tle_ephem.timestamp[len(tle_ephem.timestamp) // 2]
    roll = 90.0
    geometric = _largest_satisfied_sun_angle(tle_ephem, time, roll, apparent=False)
    apparent = _largest_satisfied_sun_angle(tle_ephem, time, roll, apparent=True)
    # The apparent Sun is seen arcseconds closer to the offset boresight here.
    assert 1.0 < (geometric - apparent) * 3600.0 < 60.0

    # A limit between the two: satisfied geometrically, violated as seen.
    constraint = SunConstraint(min_angle=0.5 * (geometric + apparent)).boresight_offset(
        yaw_deg=90.0
    )
    geometric_ranges = assert_ranges_match_fixed_rolls(
        constraint, tle_ephem, time, 30.0, 10.0, apparent=False
    )
    apparent_ranges = assert_ranges_match_fixed_rolls(
        constraint, tle_ephem, time, 30.0, 10.0, apparent=True
    )
    assert any(lo <= roll <= hi for lo, hi in geometric_ranges)
    assert not any(lo <= roll <= hi for lo, hi in apparent_ranges)


def test_range_ends_are_satisfied_sampled_rolls(
    tle_ephem: rust_ephem.TLEEphemeris,
) -> None:
    index = len(tle_ephem.timestamp) // 2
    constraint, ra, dec = _offset_direction(tle_ephem, index)
    time = tle_ephem.timestamp[index]
    step = 360.0 / N_ROLL_SAMPLES
    for end in sum(
        assert_ranges_match_fixed_rolls(constraint, tle_ephem, time, ra, dec), ()
    ):
        assert end / step == pytest.approx(round(end / step))
        assert not constraint.in_constraint(time, tle_ephem, ra, dec, target_roll=end)


def test_range_through_360_is_returned_as_two_ranges(
    tle_ephem: rust_ephem.TLEEphemeris,
) -> None:
    index = len(tle_ephem.timestamp) // 2
    step = 360.0 / N_ROLL_SAMPLES
    ranges = SolarRollConstraint(tolerance_deg=60.0).roll_range(
        tle_ephem.timestamp[index], tle_ephem, 60.0, 5.0, n_roll_samples=N_ROLL_SAMPLES
    )
    assert len(ranges) == 2
    assert ranges[0][0] == 0.0
    assert ranges[1][1] == pytest.approx(360.0 - step)
