"""The solar-optimal roll as a value.

``Ephemeris.solar_optimal_roll`` returns the roll ``SolarRollConstraint``
measures its tolerance from and ``roll_offsets`` are measured from, so a roll
taken from it and passed back as ``target_rolls`` lands where they say."""

from datetime import timedelta

import numpy as np
import numpy.typing as npt
import pytest

import rust_ephem as re
from rust_ephem import BodyConstraint, SolarRollConstraint

from ..roll_offsets.test_roll_offsets import BEGIN, N_ROWS, STEP, N, elements, stray

PANELS = [
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.3, -0.5, 0.8),
    (5.0, 0.2, -1.0),
]
EPSILON = 1e-6
POLYGON = [(-6.0, -3.0), (6.0, -3.0), (6.0, 3.0), (-6.0, 3.0)]


def orbit() -> re.FileEphemeris:
    """A circular orbit 60,000 km from the Earth's centre."""
    seconds = np.arange(N_ROWS) * float(STEP)
    radius = 60000.0
    rate = np.sqrt(398600.4418 / radius**3)
    angle = rate * seconds
    position = radius * np.stack(
        [np.cos(angle), 0.8 * np.sin(angle), 0.6 * np.sin(angle)], axis=1
    )
    velocity = (
        radius
        * rate
        * np.stack([-np.sin(angle), 0.8 * np.cos(angle), 0.6 * np.cos(angle)], axis=1)
    )
    times = [BEGIN + timedelta(seconds=float(s)) for s in seconds]
    return re.FileEphemeris.from_arrays(times, position, velocity, step_size=STEP)


@pytest.fixture(scope="module")
def ephem(ensure_planetary_data: None) -> re.FileEphemeris:
    return orbit()


@pytest.mark.parametrize("apparent", [False, True])
@pytest.mark.parametrize("on_grid", [True, False])
@pytest.mark.parametrize("panel", PANELS)
@pytest.mark.parametrize("tolerance", [0.0, 0.2, 15.0, 120.0])
def test_the_solar_roll_limit_is_centred_on_it(
    ephem: re.FileEphemeris,
    apparent: bool,
    on_grid: bool,
    panel: tuple[float, float, float],
    tolerance: float,
) -> None:
    ras, decs, times = elements(on_grid)
    optimum = ephem.solar_optimal_roll(
        ras, decs, times, panel_normal=panel, apparent=apparent
    )
    assert optimum.shape == (N,)
    assert ((optimum >= 0.0) & (optimum < 360.0)).all()
    constraint = SolarRollConstraint(tolerance_deg=tolerance, panel_normal=panel)

    def violated(offset: float) -> npt.NDArray[np.bool_]:
        return constraint.in_constraint_elementwise(
            ephem,
            ras,
            decs,
            times=times,
            target_rolls=(optimum + offset).tolist(),
            apparent=apparent,
        )

    for sign in (-1.0, 1.0):
        assert violated(sign * (tolerance + EPSILON)).all()
        if tolerance > 0.0:
            assert not violated(sign * (tolerance - EPSILON)).any()
    assert not violated(0.0).any()


@pytest.mark.parametrize("apparent", [False, True])
@pytest.mark.parametrize("on_grid", [True, False])
def test_roll_offsets_are_measured_from_it(
    ephem: re.FileEphemeris, apparent: bool, on_grid: bool
) -> None:
    ras, decs, times = elements(on_grid)
    optimum = ephem.solar_optimal_roll(ras, decs, times, apparent=apparent)
    offsets = np.random.default_rng(11).uniform(-180.0, 180.0, N)
    probe = stray().evaluate_elementwise(
        ephem, ras, decs, times=times, roll_offsets=offsets.tolist(), apparent=apparent
    )
    limit = float(np.nanmedian(probe.constraint_values["stray_light_ratio"]))
    decided = 0
    for constraint in (
        stray(max_ratio=limit),
        BodyConstraint(body="sun", fov_polygon=POLYGON) | stray(max_ratio=limit),
        SolarRollConstraint(tolerance_deg=40.0, panel_normal=(0.0, 1.0, 1.0)),
    ):
        expected = constraint.in_constraint_elementwise(
            ephem,
            ras,
            decs,
            times=times,
            target_rolls=(optimum + offsets).tolist(),
            apparent=apparent,
        )
        result = constraint.in_constraint_elementwise(
            ephem,
            ras,
            decs,
            times=times,
            roll_offsets=offsets.tolist(),
            apparent=apparent,
        )
        np.testing.assert_array_equal(result, expected)
        decided += int(result.any() and not result.all())
    # The rolls decide the answer both ways.
    assert decided >= 2


@pytest.mark.parametrize("apparent", [False, True])
def test_sparse_offsets_keep_free_elements_and_duplicate_times(
    ephem: re.FileEphemeris, apparent: bool
) -> None:
    ras, decs, times = elements(on_grid=False)
    times[::2] = times[1]
    optimum = ephem.solar_optimal_roll(ras, decs, times, apparent=apparent)
    rule = SolarRollConstraint(tolerance_deg=0.0)
    for offsets in ([None] * N, [None, 0.0, None, 90.0] * (N // 4)):
        expected = rule.in_constraint_elementwise(
            ephem,
            ras,
            decs,
            times=times,
            target_rolls=[
                None if offset is None else float(angle + offset)
                for angle, offset in zip(optimum, offsets, strict=True)
            ],
            n_roll_samples=4,
            apparent=apparent,
        )
        actual = rule.in_constraint_elementwise(
            ephem,
            ras,
            decs,
            times=times,
            roll_offsets=offsets,
            n_roll_samples=4,
            apparent=apparent,
        )
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("apparent", [False, True])
def test_it_is_the_nominal_roll_a_stray_light_limit_reports(
    ephem: re.FileEphemeris, apparent: bool
) -> None:
    ras, decs, times = elements(on_grid=False)
    nominal = stray().evaluate_elementwise(
        ephem, ras, decs, times=times, apparent=apparent
    )
    optimum = ephem.solar_optimal_roll(ras, decs, times, apparent=apparent)
    turned = optimum - np.asarray(nominal.constraint_values["roll_deg"])
    np.testing.assert_allclose((turned + 180.0) % 360.0 - 180.0, 0.0, atol=1e-9)


def test_the_panel_normal_turns_it(ephem: re.FileEphemeris) -> None:
    ras, decs, times = elements(on_grid=True)
    y_panel = ephem.solar_optimal_roll(ras, decs, times)
    z_panel = ephem.solar_optimal_roll(ras, decs, times, panel_normal=(0.0, 0.0, 1.0))
    np.testing.assert_allclose((y_panel - z_panel) % 360.0, 90.0, atol=1e-9)


def test_apparent_moves_it(ephem: re.FileEphemeris) -> None:
    ras, decs, times = elements(on_grid=True)
    moved = ephem.solar_optimal_roll(
        ras, decs, times, apparent=True
    ) - ephem.solar_optimal_roll(ras, decs, times)
    moved = np.abs((moved + 180.0) % 360.0 - 180.0)
    assert (moved > 0.0).any() and (moved < 0.1).all()


def test_arguments_broadcast(ephem: re.FileEphemeris) -> None:
    ras, decs, times = elements(on_grid=False)
    every = ephem.solar_optimal_roll(ras, decs, times)
    one_time = ephem.solar_optimal_roll(ras, decs, times[3])
    one_target = ephem.solar_optimal_roll(ras[5], decs[5], times)
    assert one_time.shape == one_target.shape == (N,)
    assert one_time[3] == every[3] and one_target[5] == every[5]
    scalar = ephem.solar_optimal_roll(float(ras[5]), float(decs[5]), times[5])
    assert scalar.shape == (1,) and scalar[0] == every[5]
    when = BEGIN + timedelta(seconds=7 * STEP)
    np.testing.assert_array_equal(
        ephem.solar_optimal_roll(ras, decs, when),
        ephem.solar_optimal_roll(ras, decs, [when] * N),
    )


# Light from along the apparent Sun line is deflected without limit, so no
# catalogue direction is seen there: only the anti-Sun line is tried apparent.
@pytest.mark.parametrize(
    ("away", "apparent"), [(False, False), (True, False), (True, True)]
)
def test_along_the_sun_line_every_roll_is_allowed(
    ephem: re.FileEphemeris, away: bool, apparent: bool
) -> None:
    """No roll is preferred there: the value is finite and arbitrary."""
    times = [BEGIN + timedelta(seconds=k * STEP) for k in (0, 40, 200)]
    sun = ephem.get_body_pv("sun", times=times, apparent=apparent).position
    sun = (-1.0 if away else 1.0) * sun / np.linalg.norm(sun, axis=1, keepdims=True)
    if apparent:
        # The catalogue directions that are seen along the Sun line.
        seen = ephem.apparent_target_at(
            np.degrees(np.arctan2(sun[:, 1], sun[:, 0])),
            np.degrees(np.arcsin(sun[:, 2])),
            times,
        )
        sun = sun - (seen - sun)
    ras = np.degrees(np.arctan2(sun[:, 1], sun[:, 0])) % 360.0
    decs = np.degrees(np.arcsin(np.clip(sun[:, 2], -1.0, 1.0)))
    optimum = ephem.solar_optimal_roll(ras, decs, times, apparent=apparent)
    assert np.isfinite(optimum).all()
    assert ((optimum >= 0.0) & (optimum < 360.0)).all()
    constraint = SolarRollConstraint(tolerance_deg=0.0)
    for offset in (0.0, 77.0, 180.0, 301.5):
        at_roll = constraint.in_constraint_elementwise(
            ephem,
            ras,
            decs,
            times=times,
            target_rolls=(optimum + offset).tolist(),
            apparent=apparent,
        )
        assert not at_roll.any()
        np.testing.assert_array_equal(
            stray().in_constraint_elementwise(
                ephem,
                ras,
                decs,
                times=times,
                target_rolls=(optimum + offset).tolist(),
                apparent=apparent,
            ),
            stray().in_constraint_elementwise(
                ephem,
                ras,
                decs,
                times=times,
                roll_offsets=[offset] * 3,
                apparent=apparent,
            ),
        )


def test_invalid_arguments_are_rejected(ephem: re.FileEphemeris) -> None:
    when = BEGIN + timedelta(seconds=30)
    with pytest.raises(ValueError, match="panel_normal"):
        ephem.solar_optimal_roll(10.0, 20.0, when, panel_normal=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="panel_normal"):
        ephem.solar_optimal_roll(10.0, 20.0, when, panel_normal=(0.0, np.nan, 1.0))
    with pytest.raises(ValueError, match="expected 1 or 3"):
        ephem.solar_optimal_roll([1.0, 2.0], [0.0, 1.0, 2.0], when)
    with pytest.raises(ValueError, match="decs"):
        ephem.solar_optimal_roll(10.0, 95.0, when)
    with pytest.raises(ValueError, match="outside ephemeris range"):
        ephem.solar_optimal_roll(10.0, 20.0, BEGIN - timedelta(days=1))


def test_every_ephemeris_type_has_it() -> None:
    for kind in (
        re.TLEEphemeris,
        re.SPICEEphemeris,
        re.OEMEphemeris,
        re.FileEphemeris,
        re.ParquetEphemeris,
        re.GroundEphemeris,
    ):
        assert callable(kind.solar_optimal_roll)


def test_panel_normal_sequences(ephem: re.FileEphemeris) -> None:
    normal = [0.0, 0.0, 1.0]
    expected = ephem.solar_optimal_roll(10.0, 20.0, BEGIN, panel_normal=tuple(normal))
    for panel in (normal, np.array(normal)):
        np.testing.assert_array_equal(
            ephem.solar_optimal_roll(10.0, 20.0, BEGIN, panel_normal=panel), expected
        )


@pytest.mark.parametrize("y", [1e-15, 1e-12])
def test_nearly_axial_panel(ephem: re.FileEphemeris, y: float) -> None:
    with pytest.raises(ValueError, match="panel_normal"):
        ephem.solar_optimal_roll(10.0, 20.0, BEGIN, panel_normal=[1.0, y, 0.0])
