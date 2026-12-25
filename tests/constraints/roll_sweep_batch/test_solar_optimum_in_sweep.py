"""A roll sweep also tests the solar-optimal rolls of its solar roll limits.

The uniform candidates are 360 / ``n_roll_samples`` degrees apart, so a solar
roll band narrower than that step can lie between two of them. Each sample is
therefore also tested at the optimum of every ``SolarRollConstraint`` in the
tree, and is satisfied if any uniform roll or any of those rolls satisfies it.
"""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest

import rust_ephem as re
from rust_ephem import (
    BodyConstraint,
    EarthLimbConstraint,
    SolarRollConstraint,
    SunConstraint,
)
from rust_ephem.constraints import ConstraintConfig, RollReference

from ..roll_offsets.test_roll_offsets import BEGIN, N_ROWS, STEP
from ..solar_optimal_roll.test_solar_optimal_roll import orbit

Floats = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]
# The spacecraft rolls, besides the uniform ones, a sweep of a tree must test.
ExtraRolls = Callable[[Callable[..., Floats]], list[Floats]]

N_TARGETS = 6
INDICES = list(range(0, N_ROWS, 8))
POLYGON = [(-6.0, -3.0), (6.0, -3.0), (6.0, 3.0), (-6.0, 3.0)]
Z_PANEL = (0.0, 0.0, 1.0)


def narrow(**kwargs: object) -> SolarRollConstraint:
    """A solar roll band five times narrower than the default 1 degree step."""
    return SolarRollConstraint(tolerance_deg=0.2, **kwargs)  # type: ignore[arg-type]


def sun_in_view() -> BodyConstraint:
    return BodyConstraint(body="sun", fov_polygon=POLYGON)


TREES: dict[str, tuple[ConstraintConfig, ExtraRolls]] = {
    "alone": (narrow(), lambda optimum: [optimum()]),
    "or_sun": (narrow() | SunConstraint(min_angle=45), lambda optimum: [optimum()]),
    "or_polygon": (narrow() | sun_in_view(), lambda optimum: [optimum()]),
    "two_panels": (
        narrow(panel_normal=Z_PANEL)
        | SolarRollConstraint(tolerance_deg=100.0)
        | sun_in_view(),
        lambda optimum: [optimum(panel_normal=Z_PANEL), optimum()],
    ),
    "and": (
        (narrow() | sun_in_view())
        & (SunConstraint(min_angle=45) | EarthLimbConstraint(min_angle=10)),
        lambda optimum: [optimum()],
    ),
    # A mounting roll and a twist shift the roll the limit sees by their sum.
    "mounted": (
        narrow().boresight_offset(roll_deg=33.3, twist_deg=5.0) | sun_in_view(),
        lambda optimum: [optimum() - 38.3],
    ),
    "mounted_clockwise": (
        narrow().boresight_offset(roll_deg=20.0, roll_clockwise=True),
        lambda optimum: [optimum() + 20.0],
    ),
    # Sun-referenced roll zero has body +Z toward the Sun: +Y is 90 degrees on.
    "sun_referenced": (
        narrow().boresight_offset(roll_deg=0.37, roll_reference=RollReference.SUN)
        | sun_in_view(),
        lambda optimum: [np.full_like(optimum(), 90.0 - 0.37)],
    ),
}


@pytest.fixture(scope="module")
def ephem(ensure_planetary_data: None) -> re.FileEphemeris:
    return orbit()


@pytest.fixture(scope="module")
def grid() -> tuple[Floats, Floats]:
    rng = np.random.default_rng(21)
    ras = rng.uniform(0.0, 360.0, N_TARGETS)
    decs = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, N_TARGETS)))
    return ras, decs


def grid_times(indices: list[int]) -> npt.NDArray[np.datetime64]:
    start = np.datetime64(BEGIN.replace(tzinfo=None), "us")
    times: npt.NDArray[np.datetime64] = start + (
        np.array(indices) * STEP * 1_000_000
    ).astype("timedelta64[us]")
    return times


def flattened(
    ephem: re.FileEphemeris,
    grid: tuple[Floats, Floats],
) -> tuple[Floats, Floats, npt.NDArray[np.datetime64]]:
    """Every (target, time) cell of the grid as paired elements, row by row."""
    ras, decs = grid
    times = grid_times(INDICES)
    return (
        np.repeat(ras, len(INDICES)),
        np.repeat(decs, len(INDICES)),
        np.tile(times, N_TARGETS),
    )


def oracle(
    name: str,
    ephem: re.FileEphemeris,
    ras: Floats,
    decs: Floats,
    times: npt.NDArray[np.datetime64],
) -> Bools:
    """Violated at every uniform roll and at every solar-optimal roll."""
    constraint, extra_rolls = TREES[name]

    def optimum(**kwargs: object) -> Floats:
        return ephem.solar_optimal_roll(ras, decs, times, **kwargs)  # type: ignore[arg-type]

    rolls = [np.full(ras.size, float(k)) for k in range(360)] + extra_rolls(optimum)
    violated = np.ones(ras.size, dtype=bool)
    for roll in rolls:
        violated &= constraint.in_constraint_elementwise(
            ephem, ras, decs, times=times, target_rolls=roll.tolist()
        )
    return violated


@pytest.mark.parametrize("name", TREES)
def test_every_sweeping_method_tests_the_optimum_rolls(
    name: str,
    ephem: re.FileEphemeris,
    grid: tuple[Floats, Floats],
) -> None:
    constraint = TREES[name][0]
    ras, decs = grid
    flat_ras, flat_decs, flat_times = flattened(ephem, grid)
    expected = oracle(name, ephem, flat_ras, flat_decs, flat_times).reshape(
        N_TARGETS, len(INDICES)
    )
    targets = (list(ras), list(decs))

    np.testing.assert_array_equal(
        constraint.in_constraint_batch(ephem, *targets, indices=INDICES), expected
    )
    np.testing.assert_array_equal(
        constraint.evaluate_grid(ephem, ras, decs, indices=INDICES).constraint_array,
        expected,
    )
    np.testing.assert_array_equal(
        constraint.violated_count(ephem, ras, decs, indices=INDICES),
        expected.sum(axis=1),
    )
    windows = constraint.visibility_windows(ephem, ras, decs, indices=INDICES)
    for row, bounds in zip(expected, windows, strict=True):
        visible = np.zeros(len(INDICES), dtype=bool)
        for first, last in bounds:
            visible[first : last + 1] = True
        np.testing.assert_array_equal(visible, ~row)
    batch = constraint.evaluate_batch(ephem, *targets, indices=INDICES)
    for i in range(N_TARGETS):
        single = constraint.evaluate(ephem, ras[i], decs[i], indices=INDICES)
        np.testing.assert_array_equal(single.constraint_array, expected[i])
        np.testing.assert_array_equal(batch[i].constraint_array, expected[i])
    np.testing.assert_array_equal(
        constraint.in_constraint_elementwise(
            ephem, flat_ras, flat_decs, times=flat_times
        ),
        expected.ravel(),
    )
    np.testing.assert_array_equal(
        constraint.evaluate_elementwise(
            ephem, flat_ras, flat_decs, times=flat_times
        ).constraint_array,
        expected.ravel(),
    )
    when = np.asarray(ephem.timestamp)[INDICES[3]]
    assert constraint.in_constraint(when, ephem, ras[2], decs[2]) == expected[2, 3]


@pytest.mark.parametrize("name", TREES)
def test_the_field_of_regard_tests_the_optimum_rolls(
    name: str, ephem: re.FileEphemeris
) -> None:
    n_points = 256
    # The Fibonacci sphere the field-of-regard integration samples.
    z = 1 - 2 * (np.arange(n_points) + 0.5) / n_points
    ras = np.degrees(np.arange(n_points) * np.pi * (3 - np.sqrt(5)) % (2 * np.pi))
    decs = np.degrees(np.arcsin(z))
    index = INDICES[5]
    times = np.repeat(grid_times([index]), n_points)
    expected = oracle(name, ephem, ras, decs, times)
    actual = TREES[name][0].instantaneous_field_of_regard(
        ephem, index=index, n_points=n_points
    )
    assert actual == pytest.approx(4 * np.pi * np.mean(~expected))


def test_every_rule_is_tried_at_the_optimum_roll(ephem: re.FileEphemeris) -> None:
    """A rule without a solar roll limit shares the roll of one that has it."""
    # The first rule is violated at every roll where the Sun is within 60
    # degrees. A square field looks the same at each of four uniform rolls,
    # so the second is violated at all of them where the Sun is in a corner
    # of the square, yet not at the optimum roll, which turns the corner away.
    limited = narrow() | SunConstraint(min_angle=60)
    square = BodyConstraint(
        body="sun",
        fov_polygon=[(-40.0, -40.0), (40.0, -40.0), (40.0, 40.0), (-40.0, 40.0)],
    )
    constraint = limited & square
    n_points = 2000
    z = 1 - 2 * (np.arange(n_points) + 0.5) / n_points
    ras = np.degrees(np.arange(n_points) * np.pi * (3 - np.sqrt(5)) % (2 * np.pi))
    decs = np.degrees(np.arcsin(z))
    index = INDICES[5]
    times = np.repeat(grid_times([index]), n_points)

    def at(rule: ConstraintConfig, rolls: Floats) -> Bools:
        return rule.in_constraint_elementwise(
            ephem, ras, decs, times=times, target_rolls=rolls.tolist()
        )

    optimum = ephem.solar_optimal_roll(ras, decs, times)
    uniform = [np.full(n_points, roll) for roll in (0.0, 90.0, 180.0, 270.0)]
    expected = np.logical_and.reduce([at(constraint, r) for r in [*uniform, optimum]])
    # Each rule swept on its own, and the two answers combined afterwards.
    apart = np.logical_and.reduce(
        [at(limited, r) for r in [*uniform, optimum]]
    ) & np.logical_and.reduce([at(square, r) for r in uniform])
    assert (apart & ~expected).any()

    swept = constraint.in_constraint_elementwise(
        ephem, ras, decs, times=times, n_roll_samples=4
    )
    np.testing.assert_array_equal(swept, expected)
    area = constraint.instantaneous_field_of_regard(
        ephem, index=index, n_points=n_points, n_roll_samples=4
    )
    assert area == pytest.approx(4 * np.pi * np.mean(~expected))


@pytest.mark.parametrize("name", TREES)
def test_the_narrow_band_is_missed_by_uniform_rolls_alone(
    name: str,
    ephem: re.FileEphemeris,
    grid: tuple[Floats, Floats],
) -> None:
    """The oracle would report more violations without the optimum rolls."""
    constraint = TREES[name][0]
    ras, decs, times = flattened(ephem, grid)
    uniform = np.ones(ras.size, dtype=bool)
    for k in range(360):
        uniform &= constraint.in_constraint_elementwise(
            ephem, ras, decs, times=times, target_rolls=[float(k)] * ras.size
        )
    assert (uniform & ~oracle(name, ephem, ras, decs, times)).any()


def test_a_narrow_solar_band_alone_is_never_violated(
    ephem: re.FileEphemeris,
    grid: tuple[Floats, Floats],
) -> None:
    constraint = narrow()
    ras, decs, times = flattened(ephem, grid)
    optimum = ephem.solar_optimal_roll(ras, decs, times)
    at_optimum = constraint.in_constraint_elementwise(
        ephem, ras, decs, times=times, target_rolls=optimum.tolist()
    )
    swept = constraint.in_constraint_elementwise(ephem, ras, decs, times=times)
    assert not at_optimum.any()
    np.testing.assert_array_equal(swept, at_optimum)
    for count in (1, 7, 360):
        assert not constraint.in_constraint_batch(
            ephem, list(grid[0]), list(grid[1]), n_roll_samples=count
        ).any()
        result = constraint.evaluate_grid(
            ephem, *grid, indices=INDICES, n_roll_samples=count
        )
        assert not result.constraint_array.any()
        assert not result.component_violated["solar_roll"].any()
        # Grid values are signed, while the helper returns [0, 360).
        delta = result.constraint_values["solar_optimal_roll_deg"].ravel() - optimum
        np.testing.assert_allclose((delta + 180.0) % 360.0 - 180.0, 0.0, atol=1e-10)
    # Explicit attitudes and a pinned solar limit still use the given angle.
    fixed = constraint.evaluate_grid(
        ephem, *grid, indices=INDICES, target_rolls=[0.0] * N_TARGETS
    )
    pinned = narrow(roll_deg=0.0).evaluate_grid(ephem, *grid, indices=INDICES)
    assert fixed.constraint_array.any()
    np.testing.assert_array_equal(fixed.constraint_array, pinned.constraint_array)
    # The whole sky is open at the right roll.
    assert constraint.instantaneous_field_of_regard(
        ephem, index=10, n_points=2000
    ) == pytest.approx(4.0 * np.pi)


def test_a_sample_open_only_at_the_optimum_has_no_cause(
    ephem: re.FileEphemeris,
    grid: tuple[Floats, Floats],
) -> None:
    """The witness roll of such a sample is the optimum, where nothing is violated."""
    constraint = narrow() | SunConstraint(min_angle=45)
    ras, decs, times = flattened(ephem, grid)
    result = constraint.evaluate_elementwise(ephem, ras, decs, times=times)
    violated = np.asarray(result.constraint_array)
    assert violated.any() and not violated.all()
    solar, sun = (
        np.asarray(result.component_violated[key]) for key in result.component_order
    )
    assert not solar[~violated].any() and not sun[~violated].any()
    # Where the Sun limit blocks every roll the witness is still the optimum:
    # it leaves the fewest rules violated.
    assert sun[violated].all() and not solar[violated].any()
    grid_result = constraint.evaluate_grid(ephem, *grid, indices=INDICES)
    for key in result.component_order:
        np.testing.assert_array_equal(
            grid_result.component_violated[key].ravel(), result.component_violated[key]
        )
    single = constraint.evaluate(ephem, grid[0][0], grid[1][0], indices=INDICES)
    row = violated.reshape(N_TARGETS, -1)[0]
    assert all(window.start_cause != ["solar_roll"] for window in single.visibility)
    np.testing.assert_array_equal(single.constraint_array, row)


def test_trees_without_a_solar_roll_limit_sweep_uniform_rolls_only(
    ephem: re.FileEphemeris,
    grid: tuple[Floats, Floats],
) -> None:
    constraint = sun_in_view() | SunConstraint(min_angle=45).boresight_offset(
        pitch_deg=30.0
    )
    ras, decs, times = flattened(ephem, grid)
    uniform = np.ones(ras.size, dtype=bool)
    for k in range(360):
        uniform &= constraint.in_constraint_elementwise(
            ephem, ras, decs, times=times, target_rolls=[float(k)] * ras.size
        )
    np.testing.assert_array_equal(
        constraint.in_constraint_elementwise(ephem, ras, decs, times=times), uniform
    )


def test_roll_range_includes_isolated_optimum(ephem: re.FileEphemeris) -> None:
    solar = SolarRollConstraint(tolerance_deg=0.0)
    time = ephem.timestamp[0]
    optimum = float(ephem.solar_optimal_roll(125.0, 10.0, time)[0])
    assert optimum % 90.0 > 0.0
    assert not solar.in_constraint(time, ephem, 125.0, 10.0, n_roll_samples=4)
    assert solar.roll_range(time, ephem, 125.0, 10.0, n_roll_samples=4) == [
        (optimum, optimum)
    ]


def test_free_offset_only_tests_uniform_rolls(ephem: re.FileEphemeris) -> None:
    # A change in roll moves the line of sight as well as the panel. The
    # optimum at a fixed pointing cannot be used as a spacecraft roll.
    rule = narrow().boresight_offset(pitch_deg=25.0, yaw_deg=12.0)
    time = ephem.timestamp[0]
    ra, dec = 125.0, 10.0
    assert all(
        rule.in_constraint(time, ephem, ra, dec, target_roll=r)
        for r in (0, 90, 180, 270)
    )
    assert rule.in_constraint(time, ephem, ra, dec, n_roll_samples=4)
    assert rule.roll_range(time, ephem, ra, dec, n_roll_samples=4) == []
    assert not rule.in_constraint(time, ephem, ra, dec, n_roll_samples=3600)


def test_optimum_batches_match_individual_witnesses(
    ephem: re.FileEphemeris, grid: tuple[Floats, Floats]
) -> None:
    from ..roll_offsets.test_roll_offsets import stray

    # No uniform roll is inside the solar band. The stray light mask at
    # the optimum decides which cells can be cleared.
    ras, decs = grid
    indices = [1, 17, 21, 33]
    times = grid_times(indices)
    rule = narrow() | stray()
    ra = np.repeat(ras, len(times))
    dec = np.repeat(decs, len(times))
    stamps = np.tile(times, len(ras))
    optimum = ephem.solar_optimal_roll(ra, dec, stamps)
    assert np.all(np.abs((optimum + 45) % 90 - 45) > 0.2)
    expected = rule.in_constraint_elementwise(
        ephem, ra, dec, times=stamps, target_rolls=optimum.tolist()
    )
    swept = rule.evaluate_grid(ephem, ras, decs, indices=indices, n_roll_samples=4)
    mask = rule.in_constraint_batch(
        ephem, ras.tolist(), decs.tolist(), indices=indices, n_roll_samples=4
    )
    np.testing.assert_array_equal(mask.ravel(), expected)
    np.testing.assert_array_equal(swept.constraint_array, mask)
    assert not swept.component_violated["solar_roll"][~mask].any()
