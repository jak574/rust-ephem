"""Tests for ``get_body_rates``: the motion of a body on the sky relative to
the fixed stars."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

import rust_ephem

VALID_TLE1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
VALID_TLE2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"

BEGIN = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
END = datetime(2024, 1, 1, 1, 0, 0, tzinfo=timezone.utc)
STEP = 60
# On grid rows and between them, out of order.
TIMES = [
    BEGIN + timedelta(seconds=1830.5),
    BEGIN + timedelta(seconds=120),
    BEGIN + timedelta(seconds=90.25),
    BEGIN + timedelta(seconds=1800),
    BEGIN + timedelta(seconds=3333.3),
]
# The default kernel holds the barycentres of the planets, not their centres.
BODIES = ["moon", "sun", "mars barycenter", "jupiter barycenter"]
ARCSEC = np.degrees(1.0) * 3600.0
# Half-width in seconds of the differences the references take.
H = 0.25
# Radius in degrees of the ring of reference stars: outside the Sun's limb.
RING = 0.5

# Agreement required with the references, in arcsec/s.
#
# Geometric: the reference differences positions across a grid row, where the
# acceleration of the interpolated orbit steps (SGP4 velocities are not the
# derivative of SGP4 positions). That leaves up to 2e-6 for the Moon from low
# orbit; from the ground the agreement is 1e-10.
GEOMETRIC_TOLERANCE = 5e-6
# Apparent: the mean shift of stars half a degree away differs from the shift
# at the centre of the ring by the square of its radius, 2e-7 in low orbit
# where the aberration changes by 0.006 arcsec/s. From the ground the agreement
# is 4e-8, the changing light deflection of the stars near Mars.
APPARENT_TOLERANCE = 1e-6

Vectors = npt.NDArray[np.float64]
Observer = (
    rust_ephem.TLEEphemeris | rust_ephem.GroundEphemeris | rust_ephem.FileEphemeris
)


@pytest.fixture
def tle(ensure_planetary_data: None) -> rust_ephem.TLEEphemeris:
    return rust_ephem.TLEEphemeris(VALID_TLE1, VALID_TLE2, BEGIN, END, STEP)


@pytest.fixture
def ground(ensure_planetary_data: None) -> rust_ephem.GroundEphemeris:
    return rust_ephem.GroundEphemeris(
        latitude=34.0,
        longitude=-118.0,
        height=100.0,
        begin=BEGIN,
        end=END,
        step_size=STEP,
    )


@pytest.fixture(params=["tle", "ground"])
def ephem(request: pytest.FixtureRequest) -> Observer:
    observer: Observer = request.getfixturevalue(request.param)
    return observer


def unit(vectors: Vectors) -> Vectors:
    normalised: Vectors = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    return normalised


def radec_deg(vectors: Vectors) -> tuple[Vectors, Vectors]:
    ra = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0])) % 360.0
    dec = np.degrees(np.arctan2(vectors[:, 2], np.hypot(vectors[:, 0], vectors[:, 1])))
    return ra, dec


def east_north(ra_deg: Vectors, dec_deg: Vectors) -> tuple[Vectors, Vectors]:
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    east = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)], axis=1)
    north = np.stack(
        [-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)], axis=1
    )
    return east, north


def shifted(times: list[datetime], seconds: float) -> list[datetime]:
    return [time + timedelta(seconds=seconds) for time in times]


def reference_motion(
    ephem: Observer, body: str, times: list[datetime], apparent: bool
) -> Vectors:
    """Rate of change (N x 3, arcsec/s) of the body's direction by centred
    differences. With ``apparent``, measured in the frame of four catalogue
    stars placed around the body: their mean shift is removed."""
    before, after = shifted(times, -H), shifted(times, H)

    def direction(at: list[datetime]) -> Vectors:
        return unit(ephem.get_body_pv(body, times=at, apparent=apparent).position)

    shift = direction(after) - direction(before)
    if apparent:
        # Centre the ring on the catalogue place that is seen where the body is.
        seen = direction(times)
        centre = unit(2 * seen - ephem.apparent_target_at(*radec_deg(seen), times))
        east, north = east_north(*radec_deg(centre))
        star_shift = np.zeros_like(shift)
        offsets = [east, -east, north, -north]
        for offset in offsets:
            star = radec_deg(centre + np.tan(np.radians(RING)) * offset)
            star_shift += ephem.apparent_target_at(*star, after)
            star_shift -= ephem.apparent_target_at(*star, before)
        shift -= star_shift / len(offsets)
    motion: Vectors = shift / (2 * H) * ARCSEC
    return motion


@pytest.mark.parametrize("body", BODIES)
class TestAgainstFiniteDifferences:
    def test_geometric_rates_are_the_derivative_of_the_geometric_direction(
        self, ephem: Observer, body: str
    ) -> None:
        rates = ephem.get_body_rates(body, times=TIMES)
        motion = reference_motion(ephem, body, TIMES, apparent=False)
        east, north = east_north(rates.ra, rates.dec)
        np.testing.assert_allclose(
            rates.ra_rate, np.sum(motion * east, axis=1), atol=GEOMETRIC_TOLERANCE
        )
        np.testing.assert_allclose(
            rates.dec_rate, np.sum(motion * north, axis=1), atol=GEOMETRIC_TOLERANCE
        )

    def test_apparent_rates_are_the_motion_against_the_star_field(
        self, ephem: Observer, body: str
    ) -> None:
        rates = ephem.get_body_rates(body, times=TIMES, apparent=True)
        motion = reference_motion(ephem, body, TIMES, apparent=True)
        east, north = east_north(rates.ra, rates.dec)
        np.testing.assert_allclose(
            rates.ra_rate, np.sum(motion * east, axis=1), atol=APPARENT_TOLERANCE
        )
        np.testing.assert_allclose(
            rates.dec_rate, np.sum(motion * north, axis=1), atol=APPARENT_TOLERANCE
        )

    def test_direction_is_that_of_get_body_pv(self, ephem: Observer, body: str) -> None:
        for apparent in (False, True):
            rates = ephem.get_body_rates(body, times=TIMES, apparent=apparent)
            state = ephem.get_body_pv(body, times=TIMES, apparent=apparent)
            np.testing.assert_allclose(rates.ra, state.ra_deg, rtol=0, atol=1e-12)
            np.testing.assert_allclose(rates.dec, state.dec_deg, rtol=0, atol=1e-12)

    def test_rate_and_position_angle_follow_the_components(
        self, ephem: Observer, body: str
    ) -> None:
        for apparent in (False, True):
            rates = ephem.get_body_rates(body, times=TIMES, apparent=apparent)
            np.testing.assert_allclose(
                rates.rate, np.hypot(rates.ra_rate, rates.dec_rate), rtol=1e-14
            )
            angle = np.radians(rates.position_angle)
            assert np.all((rates.position_angle >= 0) & (rates.position_angle < 360))
            np.testing.assert_allclose(
                rates.rate * np.sin(angle), rates.ra_rate, atol=1e-12
            )
            np.testing.assert_allclose(
                rates.rate * np.cos(angle), rates.dec_rate, atol=1e-12
            )


def test_changing_aberration_is_removed_in_low_orbit(
    tle: rust_ephem.TLEEphemeris,
) -> None:
    """The apparent velocity of ``get_body_pv`` carries the turning of the
    aberration, thousandths of an arcsecond per second in low orbit. Jupiter
    moves far less than that against the stars, so its rate shows whether the
    turning was taken out."""
    state = tle.get_body_pv("jupiter barycenter", times=TIMES, apparent=True)
    direction = unit(state.position)
    radial = np.sum(direction * state.velocity, axis=1)[:, None]
    distance = np.linalg.norm(state.position, axis=1)[:, None]
    raw = (state.velocity - direction * radial) / distance * ARCSEC
    assert np.linalg.norm(raw, axis=1).max() > 3e-3

    apparent = tle.get_body_rates("jupiter barycenter", times=TIMES, apparent=True)
    geometric = tle.get_body_rates("jupiter barycenter", times=TIMES)
    # What is left is the parallax of the orbit, the same in both.
    np.testing.assert_allclose(apparent.ra_rate, geometric.ra_rate, atol=1e-6)
    np.testing.assert_allclose(apparent.dec_rate, geometric.dec_rate, atol=1e-6)


@pytest.mark.parametrize("apparent", [False, True])
def test_moon_rate_has_the_expected_size(
    tle: rust_ephem.TLEEphemeris, ground: rust_ephem.GroundEphemeris, apparent: bool
) -> None:
    # About 0.55 arcsec/s of orbital motion, changed by the rotation of the site.
    from_ground = ground.get_body_rates("moon", apparent=apparent).rate
    assert np.all((from_ground > 0.3) & (from_ground < 0.9))
    # Parallax of 7.5 km/s seen from 380,000 km: up to 4 arcsec/s.
    from_orbit = tle.get_body_rates("moon", apparent=apparent).rate
    assert 2.0 < from_orbit.max() < 6.0


@pytest.mark.parametrize("apparent", [False, True])
def test_sun_rate_has_the_expected_size(
    ground: rust_ephem.GroundEphemeris, apparent: bool
) -> None:
    # A degree a day is 0.041 arcsec/s, eastward.
    rates = ground.get_body_rates("sun", apparent=apparent)
    assert np.all((rates.rate > 0.03) & (rates.rate < 0.05))
    assert np.all(rates.ra_rate > 0)


@pytest.mark.parametrize("apparent", [False, True])
def test_default_times_are_the_ephemeris_timestamps(
    ephem: Observer, apparent: bool
) -> None:
    rates = ephem.get_body_rates("moon", apparent=apparent)
    count = len(ephem.timestamp)
    for values in (
        rates.ra,
        rates.dec,
        rates.ra_rate,
        rates.dec_rate,
        rates.rate,
        rates.position_angle,
    ):
        assert values.shape == (count,)
        assert np.all(np.isfinite(values))
    # Rows of the grid are the rows asked for by time.
    index = [2, 30]
    at_times = ephem.get_body_rates(
        "moon",
        times=[BEGIN + timedelta(seconds=STEP * i) for i in index],
        apparent=apparent,
    )
    np.testing.assert_allclose(rates.ra_rate[index], at_times.ra_rate, atol=1e-9)
    np.testing.assert_allclose(rates.dec_rate[index], at_times.dec_rate, atol=1e-9)


def test_result_type_and_single_time(ground: rust_ephem.GroundEphemeris) -> None:
    rates = ground.get_body_rates("moon", times=TIMES[0], apparent=True)
    assert isinstance(rates, rust_ephem.BodyRates)
    assert rates.rate.shape == (1,)


def test_times_may_be_an_iterator(tle: rust_ephem.TLEEphemeris) -> None:
    expected = tle.get_body_rates("moon", times=TIMES, apparent=True)
    rates = tle.get_body_rates("moon", times=iter(TIMES), apparent=True)
    np.testing.assert_array_equal(rates.rate, expected.rate)


def test_apparent_with_horizons_keeps_kernel_rates(
    ground: rust_ephem.GroundEphemeris,
) -> None:
    expected = ground.get_body_rates("moon", apparent=True)
    rates = ground.get_body_rates("moon", use_horizons=True, apparent=True)
    np.testing.assert_array_equal(rates.ra_rate, expected.ra_rate)
    np.testing.assert_array_equal(rates.dec_rate, expected.dec_rate)


def test_spice_kernel_is_passed_through(
    ground: rust_ephem.GroundEphemeris,
) -> None:
    kernel = str(Path(__file__).parents[1] / "test_data" / "de440s.bsp")
    for apparent in (False, True):
        expected = ground.get_body_rates("moon", times=TIMES, apparent=apparent)
        rates = ground.get_body_rates(
            "moon", spice_kernel=kernel, times=TIMES, apparent=apparent
        )
        # The apparent velocity read through a named kernel is noisy at a few
        # mm/s: 2e-6 arcsec/s at the Moon.
        np.testing.assert_allclose(rates.ra_rate, expected.ra_rate, atol=1e-5)
        np.testing.assert_allclose(rates.dec_rate, expected.dec_rate, atol=1e-5)


def test_time_outside_the_span_is_rejected(ground: rust_ephem.GroundEphemeris) -> None:
    with pytest.raises(ValueError):
        ground.get_body_rates("moon", times=END + timedelta(seconds=1))


@pytest.mark.parametrize("apparent", [False, True])
def test_rate_is_defined_near_the_celestial_pole(
    tmp_path: Path, ground: rust_ephem.GroundEphemeris, apparent: bool
) -> None:
    """An observer at rest straight below the Moon sees it pass within a few
    arcseconds of the pole. East and north swing round there, so only the
    total rate is compared; it stays finite and right."""
    middle = BEGIN + timedelta(seconds=1800)
    moon = ground.moon_pv_at(middle).position[0]
    position = moon - np.array([0.0, 0.0, 100000.0])
    lines = [f"ScenarioEpoch {BEGIN.isoformat()}", "CoordinateSystem GCRS"]
    for seconds in (0, 3600):
        lines.append(f"{seconds} " + " ".join(map(str, [*position, 0.0, 0.0, 0.0])))
    path = tmp_path / "observer.txt"
    path.write_text("\n".join(lines) + "\n")
    below = rust_ephem.FileEphemeris(str(path), begin=BEGIN, end=END, step_size=STEP)

    times = [middle + timedelta(seconds=s) for s in (-600, -1, 0, 1, 600)]
    rates = below.get_body_rates("moon", times=times, apparent=apparent)
    assert rates.dec[2] > 89.99
    assert np.all(np.isfinite(rates.ra_rate) & np.isfinite(rates.dec_rate))
    assert np.all((rates.position_angle >= 0) & (rates.position_angle < 360))
    motion = reference_motion(below, "moon", times, apparent)
    np.testing.assert_allclose(
        rates.rate, np.linalg.norm(motion, axis=1), atol=APPARENT_TOLERANCE
    )
