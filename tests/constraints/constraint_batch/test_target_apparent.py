"""Targets supplied as proper directions (``target_apparent=True``): the
library's own proper direction of a catalogue target, passed back with the
flag, gives what the catalogue target gives with ``apparent=True``."""

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import rust_ephem as re

TLE1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
TLE2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"
BEGIN = datetime(2008, 9, 20, 12, tzinfo=timezone.utc)
STEP = 300
N = 72
END = BEGIN + timedelta(seconds=STEP * N)
ROLL_SAMPLES = 12
ARCSEC = 1 / 3600
Floats = npt.NDArray[np.float64]


@pytest.fixture(scope="module", params=["leo", "ground", "distant"])
def ephem(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    ensure_planetary_data: None,
) -> Any:
    if request.param == "leo":
        return re.TLEEphemeris(TLE1, TLE2, BEGIN, END, STEP)
    if request.param == "ground":
        return re.GroundEphemeris(34.0, -118.0, 100.0, BEGIN, END, STEP)
    # A fast, distant observer: 250,000 km out, moving at 3 km/s.
    r, v = np.array([180000.0, -150000.0, 90000.0]), np.array([1.4, 2.2, -1.5])
    lines = [f"ScenarioEpoch {BEGIN.isoformat()}", "CoordinateSystem GCRS"]
    for seconds in (0, STEP * N):
        lines.append(f"{seconds} " + " ".join(map(str, [*(r + seconds * v), *v])))
    path = tmp_path_factory.mktemp("target_apparent") / "observer.txt"
    path.write_text("\n".join(lines) + "\n")
    return re.FileEphemeris(str(path), begin=BEGIN, end=END, step_size=STEP)


@pytest.fixture(scope="module")
def leo(ensure_planetary_data: None) -> Any:
    return re.TLEEphemeris(TLE1, TLE2, BEGIN, END, STEP)


LIMITS = (
    re.SunConstraint(min_angle=45)
    | re.MoonConstraint(min_angle=10)
    | re.EarthLimbConstraint(min_angle=10)
)
OFFSET = (
    re.SunConstraint(min_angle=60) | re.MoonConstraint(min_angle=25)
).boresight_offset(pitch_deg=25, yaw_deg=13)
SOLAR_ROLL = re.SolarRollConstraint(tolerance_deg=30) | re.SunConstraint(min_angle=45)
# Constraint tree and spacecraft roll (None: every roll is swept).
CASES: dict[str, tuple[Any, float | None]] = {
    "limits": (LIMITS, None),
    "offset_fixed_roll": (OFFSET, 40.0),
    "solar_roll_fixed_roll": (SOLAR_ROLL, 25.0),
    "offset_free_roll": (OFFSET, None),
    "solar_roll_free_roll": (SOLAR_ROLL | OFFSET, None),
}
METHODS = [
    "in_constraint",
    "in_constraint_batch",
    "in_constraint_elementwise",
    "evaluate",
    "evaluate_batch",
    "evaluate_elementwise",
    "evaluate_grid",
    "violated_count",
    "visibility_windows",
]


def targets(n: int, seed: int = 5) -> tuple[Floats, Floats]:
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 360, n), np.degrees(np.arcsin(rng.uniform(-1, 1, n)))


def radec(vectors: Floats) -> tuple[Floats, Floats]:
    x, y, z = np.atleast_2d(vectors).T
    return np.degrees(np.arctan2(y, x)) % 360, np.degrees(np.arctan2(z, np.hypot(x, y)))


def proper(ephem: Any, ras: Any, decs: Any, times: Any) -> tuple[Floats, Floats]:
    """Where the observer sees catalogue targets, as the library computes it."""
    return radec(ephem.apparent_target_at(ras, decs, times))


def sample_times(ephem: Any) -> list[datetime]:
    """Ephemeris samples and times between them."""
    stamps = ephem.timestamp
    return [
        stamps[3],
        stamps[17] + timedelta(seconds=77),
        stamps[40],
        stamps[58] + timedelta(seconds=211),
    ]


def run(
    method: str,
    constraint: Any,
    ephem: Any,
    ras: Floats,
    decs: Floats,
    time: datetime,
    roll: float | None,
    **kw: Any,
) -> tuple[list[bool], dict[str, Floats]]:
    """Violation flag, and values where the method reports them, of every
    target at one time."""
    kw["n_roll_samples"] = ROLL_SAMPLES
    n = len(ras)
    if method in ("in_constraint", "evaluate"):
        flags, values = [], []
        for ra, dec in zip(ras.tolist(), decs.tolist(), strict=True):
            if method == "in_constraint":
                flags.append(
                    constraint.in_constraint(
                        time, ephem, ra, dec, target_roll=roll, **kw
                    )
                )
                continue
            result = constraint.evaluate(
                ephem, ra, dec, times=[time], target_roll=roll, **kw
            )
            flags.append(result.constraint_array[0])
            values.append(result.constraint_values)
        keys = values[0] if values else {}
        return flags, {k: np.array([v[k][0] for v in values]) for k in keys}
    if roll is not None:
        kw["target_rolls"] = [roll] * n
    call = getattr(constraint, method)
    if method.endswith("elementwise"):
        result = call(ephem, ras, decs, times=[time] * n, **kw)
        if method == "in_constraint_elementwise":
            return result.tolist(), {}
        return result.constraint_array.tolist(), dict(result.constraint_values)
    if method in ("in_constraint_batch", "evaluate_batch"):
        result = call(ephem, ras.tolist(), decs.tolist(), times=[time], **kw)
        if method == "in_constraint_batch":
            return result[:, 0].tolist(), {}
        keys = result[0].constraint_values
        return (
            [r.constraint_array[0] for r in result],
            {k: np.array([r.constraint_values[k][0] for r in result]) for k in keys},
        )
    result = call(ephem, ras, decs, times=[time], **kw)
    if method == "evaluate_grid":
        return (
            result.constraint_array[:, 0].tolist(),
            {k: v[:, 0] for k, v in result.constraint_values.items()},
        )
    if method == "violated_count":
        return (result == 1).tolist(), {}
    assert method == "visibility_windows"
    return [len(windows) == 0 for windows in result], {}


def test_proper_direction_is_the_correction_evaluation_applies(ephem: Any) -> None:
    """The Sun angle of apparent evaluation is the angle between
    ``apparent_target_at`` and the apparent Sun."""
    ras, decs = targets(40)
    times = [sample_times(ephem)[i % 4] for i in range(len(ras))]
    seen = ephem.apparent_target_at(ras, decs, times)
    sun = ephem.get_body_pv("sun", times=times, apparent=True).position
    sun /= np.linalg.norm(sun, axis=1, keepdims=True)
    angle = np.degrees(
        np.arctan2(
            np.linalg.norm(np.cross(seen, sun), axis=1), np.sum(seen * sun, axis=1)
        )
    )
    result = re.SunConstraint(min_angle=45).evaluate_elementwise(
        ephem, ras, decs, times=times, apparent=True
    )
    np.testing.assert_allclose(
        result.constraint_values["sun_angle_deg"], angle, atol=1e-9, rtol=0
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("case", list(CASES))
def test_proper_target_equals_catalogue_target(
    ephem: Any, case: str, method: str
) -> None:
    constraint, roll = CASES[case]
    ras, decs = targets(10)
    flags_seen, compared = set(), 0
    for time in sample_times(ephem):
        args = (method, constraint, ephem)
        expected, expected_values = run(*args, ras, decs, time, roll, apparent=True)
        ras_p, decs_p = proper(ephem, ras, decs, [time] * len(ras))
        flags, values = run(
            *args, ras_p, decs_p, time, roll, apparent=True, target_apparent=True
        )
        assert flags == expected
        assert values.keys() == expected_values.keys()
        for key, value in values.items():
            np.testing.assert_allclose(
                value, expected_values[key], atol=1e-9, rtol=0, equal_nan=True
            )
            compared += 1
        flags_seen.update(expected)
    assert flags_seen == {True, False}
    assert (compared > 0) == method.startswith("evaluate")


def test_uncorrected_proper_target_is_corrected_twice(ephem: Any) -> None:
    """Without the flag a proper direction is displaced again, by the 20 to
    25 arcsec of aberration."""
    ras, decs = targets(400, seed=8)
    times = [sample_times(ephem)[i % 4] for i in range(len(ras))]
    ras_p, decs_p = proper(ephem, ras, decs, times)
    args = (ephem, ras_p, decs_p)
    expected = LIMITS.evaluate_elementwise(ephem, ras, decs, times=times, apparent=True)
    flagged = LIMITS.evaluate_elementwise(
        *args, times=times, apparent=True, target_apparent=True
    )
    twice = LIMITS.evaluate_elementwise(*args, times=times, apparent=True)
    for key, value in expected.constraint_values.items():
        np.testing.assert_allclose(
            flagged.constraint_values[key], value, atol=1e-9, rtol=0
        )
        error = np.abs(twice.constraint_values[key] - value).max()
        assert 10 * ARCSEC < error < 30 * ARCSEC, key
    np.testing.assert_array_equal(flagged.ras, ras_p)


@pytest.mark.parametrize("method", METHODS)
def test_flag_decides_a_target_at_a_sun_limit(leo: Any, method: str) -> None:
    """A target a few arcseconds from a Sun-angle limit: corrected twice it is
    on the wrong side, taken as proper it is on the right one."""
    ras, decs = targets(500, seed=11)
    time = leo.timestamp[30] + timedelta(seconds=140)
    times = [time] * len(ras)
    ras_p, decs_p = proper(leo, ras, decs, times)
    probe = re.SunConstraint(min_angle=0.0)
    angle = probe.evaluate_elementwise(
        leo, ras, decs, times=times, apparent=True
    ).constraint_values["sun_angle_deg"]
    twice = probe.evaluate_elementwise(
        leo, ras_p, decs_p, times=times, apparent=True
    ).constraint_values["sun_angle_deg"]
    i = int(np.argmax(np.abs(twice - angle)))
    assert abs(twice[i] - angle[i]) > 10 * ARCSEC
    limit = float((twice[i] + angle[i]) / 2)
    truth = bool(angle[i] < limit)

    args = (method, re.SunConstraint(min_angle=limit), leo)
    one = slice(i, i + 1)
    assert run(*args, ras[one], decs[one], time, None, apparent=True)[0] == [truth]
    seen: tuple[Any, ...] = (ras_p[one], decs_p[one], time, None)
    assert run(*args, *seen, apparent=True, target_apparent=True)[0] == [truth]
    assert run(*args, *seen, apparent=True)[0] == [not truth]


def test_bright_star_field_of_a_proper_target(leo: Any) -> None:
    """Stars stay catalogue positions: a proper boresight is compared with them
    as the catalogue boresight it stands for."""
    star = (90.0, 0.0)
    # 4 arcsec inside and outside the edge of the field, on eight bearings.
    bearings = np.radians(np.arange(0, 360, 45))
    offsets = (0.5 + np.array([-4.0, 4.0])[:, None] * ARCSEC) * np.ones_like(bearings)
    ras = (star[0] + offsets * np.sin(bearings)).ravel()
    decs = (star[1] + offsets * np.cos(bearings)).ravel()
    constraint = re.BrightStarConstraint(stars=[star], fov_radius=0.5)
    time = leo.timestamp[10]
    ras_p, decs_p = proper(leo, ras, decs, [time] * len(ras))
    for method in ("evaluate_elementwise", "evaluate_grid", "in_constraint_batch"):
        expected, _ = run(method, constraint, leo, ras, decs, time, None, apparent=True)
        assert expected == [True] * 8 + [False] * 8
        flags, _ = run(
            method,
            constraint,
            leo,
            ras_p,
            decs_p,
            time,
            None,
            apparent=True,
            target_apparent=True,
        )
        assert flags == expected


def test_moving_body_track_of_proper_directions(ephem: Any) -> None:
    stamps = ephem.timestamp
    ras, decs = targets(len(stamps), seed=3)
    ras_p, decs_p = proper(ephem, ras, decs, stamps)
    constraint, roll = CASES["solar_roll_fixed_roll"]
    expected = constraint.evaluate_moving_body(
        ephem, target_ras=ras, target_decs=decs, target_roll=roll, apparent=True
    )
    track: dict[str, Any] = {
        "target_ras": ras_p,
        "target_decs": decs_p,
        "target_roll": roll,
    }
    result = constraint.evaluate_moving_body(
        ephem, **track, apparent=True, target_apparent=True
    )
    twice = constraint.evaluate_moving_body(ephem, **track, apparent=True)
    assert result.constraint_array == expected.constraint_array
    assert {True, False} == set(expected.constraint_array)
    np.testing.assert_array_equal(result.ras, ras_p)
    for key, value in expected.constraint_values.items():
        np.testing.assert_allclose(
            result.constraint_values[key], value, atol=1e-9, rtol=0
        )
    key = "sun.sun_angle_deg"
    error = np.abs(
        np.array(twice.constraint_values[key]) - expected.constraint_values[key]
    ).max()
    assert 10 * ARCSEC < error < 30 * ARCSEC


def test_moving_body_by_name_is_unaffected(leo: Any) -> None:
    """A named body is placed by the library: the flag changes nothing."""
    constraint = re.SunConstraint(min_angle=30)
    kw: dict[str, Any] = {"body": "Jupiter barycenter", "apparent": True}
    expected = constraint.evaluate_moving_body(leo, **kw)
    result = constraint.evaluate_moving_body(leo, **kw, target_apparent=True)
    assert result.constraint_array == expected.constraint_array
    assert result.ras == expected.ras and result.decs == expected.decs
    np.testing.assert_array_equal(
        result.constraint_values["sun_angle_deg"],
        expected.constraint_values["sun_angle_deg"],
    )


def test_route_around_between_proper_end_points(leo: Any) -> None:
    """Proper end points give the same route, with the waypoint a proper
    direction too."""
    index = 20
    time = leo.timestamp[index]
    sun = leo.get_body_pv("sun", times=[time], apparent=True).position[0]
    sun /= np.linalg.norm(sun)
    east = np.cross([0.0, 0.0, 1.0], sun)
    east /= np.linalg.norm(east)
    north = np.cross(sun, east)
    # A slew passing 10 degrees from the Sun.
    closest = np.cos(np.radians(10)) * sun + np.sin(np.radians(10)) * east
    ends = [np.cos(a) * closest + np.sin(a) * north for a in np.radians([-50.0, 50.0])]
    ras, decs = radec(np.array(ends))
    ras_p, decs_p = proper(leo, ras, decs, [time] * 2)
    constraint = re.SunConstraint(min_angle=30)
    expected = constraint.route_around(
        leo, ras[0], decs[0], ras[1], decs[1], index=index, apparent=True
    )
    route = constraint.route_around(
        leo,
        ras_p[0],
        decs_p[0],
        ras_p[1],
        decs_p[1],
        index=index,
        apparent=True,
        target_apparent=True,
    )
    assert expected.violated and route.violated
    assert route.first_violation == expected.first_violation
    assert route.detour_deg == pytest.approx(expected.detour_deg, abs=1e-9)
    assert expected.waypoint is not None and route.waypoint is not None
    waypoint = proper(leo, *expected.waypoint, [time])
    np.testing.assert_allclose(route.waypoint[0], waypoint[0][0], atol=1e-9, rtol=0)
    np.testing.assert_allclose(route.waypoint[1], waypoint[1][0], atol=1e-9, rtol=0)
    # The catalogue waypoint is about 20 arcsec away.
    assert (
        np.hypot(
            (route.waypoint[0] - expected.waypoint[0])
            * np.cos(np.radians(route.waypoint[1])),
            route.waypoint[1] - expected.waypoint[1],
        )
        > 5 * ARCSEC
    )


@pytest.mark.parametrize("method", [*METHODS, "evaluate_moving_body", "route_around"])
def test_flag_needs_apparent_evaluation(leo: Any, method: str) -> None:
    constraint = re.SunConstraint(min_angle=45)
    time = leo.timestamp[0]
    with pytest.raises(ValueError, match="target_apparent=True requires apparent=True"):
        if method == "route_around":
            constraint.route_around(
                leo, 10.0, 20.0, 40.0, 20.0, index=0, target_apparent=True
            )
        elif method == "evaluate_moving_body":
            constraint.evaluate_moving_body(
                leo,
                target_ras=[10.0],
                target_decs=[20.0],
                times=[time],
                target_apparent=True,
            )
        else:
            ras, decs = np.array([10.0]), np.array([20.0])
            run(method, constraint, leo, ras, decs, time, None, target_apparent=True)


def test_flag_defaults_to_catalogue_targets(leo: Any) -> None:
    ras, decs = targets(30)
    times = leo.timestamp[:30]
    default = LIMITS.evaluate_elementwise(leo, ras, decs, times=times, apparent=True)
    explicit = LIMITS.evaluate_elementwise(
        leo, ras, decs, times=times, apparent=True, target_apparent=False
    )
    np.testing.assert_array_equal(default.constraint_array, explicit.constraint_array)
    for key, value in default.constraint_values.items():
        np.testing.assert_array_equal(explicit.constraint_values[key], value)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("n", [2, 4, 5, 7])
def test_proper_bright_star_grid_across_times(leo: Any, mixed: bool, n: int) -> None:
    """Both grid orientations must undo aberration separately for each time."""
    star = re.BrightStarConstraint(stars=[(90.0, 0.0)], fov_radius=0.5)
    constraint: Any = star | re.SunConstraint(min_angle=1) if mixed else star
    times = sample_times(leo)
    ras = np.linspace(90.0, 91.0, n, dtype=np.float64)
    decs = np.zeros(n, dtype=np.float64)
    kw = {"apparent": True, "target_apparent": True}
    columns = [
        run("evaluate_grid", constraint, leo, ras, decs, t, None, **kw) for t in times
    ]
    flags = np.array([col[0] for col in columns]).T
    assert flags.any() and not flags.all()
    args = (leo, ras, decs)
    grid = constraint.evaluate_grid(*args, times=times, **kw)
    np.testing.assert_array_equal(grid.constraint_array, flags)
    # A circular catalogue ignores commanded roll, even when several
    # targets share a block and a roll group.
    rolled = constraint.evaluate_grid(*args, times=times, target_rolls=[13.0] * n, **kw)
    np.testing.assert_array_equal(rolled.constraint_array, flags)
    assert rolled.cause_value_keys == grid.cause_value_keys
    for key, mask in grid.component_violated.items():
        np.testing.assert_array_equal(rolled.component_violated[key], mask)
    for key, values in grid.constraint_values.items():
        np.testing.assert_allclose(
            values, np.stack([col[1][key] for col in columns], axis=1), atol=1e-10
        )
    mask = constraint.in_constraint_batch(*args, times=times, **kw)
    np.testing.assert_array_equal(mask, flags)
    counts = constraint.violated_count(*args, times=times, **kw)
    np.testing.assert_array_equal(counts, flags.sum(axis=1))
    windows = constraint.visibility_windows(*args, times=times, **kw)
    batch = constraint.evaluate_batch(*args, times=times, **kw)
    for i, row in enumerate(flags):
        single = constraint.evaluate(leo, ras[i], decs[i], times=times, **kw)
        np.testing.assert_array_equal(single.constraint_array, row)
        np.testing.assert_array_equal(batch[i].constraint_array, row)
        visible = np.zeros(len(times), dtype=bool)
        for first, last in windows[i]:
            visible[first : last + 1] = True
        np.testing.assert_array_equal(visible, ~row)


def test_proper_grid_keeps_target_order_across_blocks(leo: Any) -> None:
    """Cross the 65,536-cell block boundary and finish with a partial block."""
    star = re.BrightStarConstraint(stars=[(90.0, 0.0)], fov_radius=0.5)
    tree = star | re.SunConstraint(min_angle=1)
    ras = np.array([90.0, 91.0, 90.5])
    decs = np.array([0.1, 0.2, 0.0])
    reference = tree.evaluate_grid(leo, ras, decs, apparent=True, target_apparent=True)
    rows = np.arange(1025) % len(ras)
    grid = tree.evaluate_grid(
        leo, ras[rows], decs[rows], apparent=True, target_apparent=True
    )
    assert grid.constraint_array.size > 65_536
    assert reference.constraint_array.any() and not reference.constraint_array.all()
    np.testing.assert_array_equal(
        grid.constraint_array, reference.constraint_array[rows]
    )
    assert grid.cause_value_keys == reference.cause_value_keys
    for key, flags in reference.component_violated.items():
        np.testing.assert_array_equal(grid.component_violated[key], flags[rows])
    for key, values in reference.constraint_values.items():
        np.testing.assert_allclose(
            grid.constraint_values[key], values[rows], atol=1e-10, rtol=0.0
        )


def test_paired_star_count_uses_each_times_catalogue_frame(leo: Any) -> None:
    star = re.BrightStarConstraint(
        stars=[(90.0, 0.0), (90.1, 0.0)], fov_radius=0.5, min_stars=2
    )
    times = sample_times(leo)
    times = [times[i] for i in (3, 0, 3, 1, 2)]
    ras = np.array([90.5, 90.5, 90.0, 90.58, 90.2])
    decs = np.zeros_like(ras)
    kw: dict[str, Any] = {"apparent": True, "target_apparent": True}
    pairs = star.evaluate_elementwise(leo, ras, decs, times=times, **kw)
    for i, time in enumerate(times):
        single = star.evaluate(leo, ras[i], decs[i], times=[time], **kw)
        assert pairs.constraint_array[i] == single.constraint_array[0]
        assert pairs.cause_value_keys == single.cause_value_keys
        for key, values in single.constraint_values.items():
            assert pairs.constraint_values[key][i] == pytest.approx(
                values[0], abs=1e-10
            )


def test_proper_track_preserves_per_sample_rolls(leo: Any) -> None:
    times = list(leo.timestamp[:6])
    ra, dec = targets(len(times))
    seen_ra, seen_dec = proper(leo, ra, dec, times)
    rolls = [None, 0.0, 80.0, None, 155.0, 277.0]
    options: dict[str, Any] = {
        "times": times,
        "target_rolls": rolls,
        "n_roll_samples": 7,
        "apparent": True,
    }
    expected = SOLAR_ROLL.evaluate_elementwise(leo, ra, dec, **options)
    track = SOLAR_ROLL.evaluate_moving_body(
        leo, seen_ra, seen_dec, target_apparent=True, **options
    )
    np.testing.assert_array_equal(track.constraint_array, expected.constraint_array)


@pytest.mark.parametrize(("n_targets", "n_times"), [(0, 3), (2, 0), (0, 0)])
@pytest.mark.parametrize("target_apparent", [False, True])
def test_empty_bright_star_grid_preserves_schema(
    leo: Any, n_targets: int, n_times: int, target_apparent: bool
) -> None:
    star = re.BrightStarConstraint(stars=[(90.0, 0.0)], fov_radius=0.5)
    constraint = star | re.SunConstraint(min_angle=1)
    args = (leo, *targets(n_targets))
    times = list(leo.timestamp[:n_times])
    reference = constraint.evaluate_grid(*args, times=times)
    result = constraint.evaluate_grid(
        *args, times=times, apparent=True, target_apparent=target_apparent
    )
    assert result.constraint_array.shape == (n_targets, n_times)
    assert result.constraint_values.keys() == reference.constraint_values.keys()
    assert all(
        v.shape == (n_targets, n_times) for v in result.constraint_values.values()
    )
