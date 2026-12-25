"""Roll handling of evaluate_moving_body against the elementwise evaluation."""

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import rust_ephem as re
from rust_ephem.constraints import MovingVisibilityResult, RustConstraintMixin

BEGIN = datetime(2026, 3, 20, tzinfo=timezone.utc)
STEP = 1800
N = 120
N_ROLLS = 24
ROLL_GRID = 360.0 * np.arange(N_ROLLS) / N_ROLLS
BODY = "Moon"


@pytest.fixture(scope="module")
def spacecraft(
    tmp_path_factory: pytest.TempPathFactory, ensure_planetary_data: None
) -> Any:
    """A distant observer that sees the Moon cross a third of the sky."""
    r, v = np.array([180000.0, -150000.0, 90000.0]), np.array([1.4, 2.2, -1.5])
    lines = [f"ScenarioEpoch {BEGIN.isoformat()}", "CoordinateSystem GCRS"]
    for seconds in (0, STEP * N):
        lines.append(f"{seconds} " + " ".join(map(str, [*(r + seconds * v), *v])))
    path = tmp_path_factory.mktemp("moving_roll") / "observer.txt"
    path.write_text("\n".join(lines) + "\n")
    end = BEGIN + timedelta(seconds=STEP * N)
    return re.FileEphemeris(str(path), begin=BEGIN, end=end, step_size=STEP)


def roll_dependent() -> RustConstraintMixin:
    """Rules inside boresight offsets under a solar roll limit."""
    return (
        re.SolarRollConstraint(tolerance_deg=30)
        | re.SunConstraint(min_angle=75).boresight_offset(pitch_deg=45)
        | re.EarthLimbConstraint(min_angle=40).boresight_offset(yaw_deg=-25)
    )


def track(n: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """A smooth track, so that visibility windows last several samples."""
    return (40 + np.linspace(0, 300, n)) % 360, 50 * np.sin(np.linspace(0, 9, n))


def target(mode: str, n: int) -> dict[str, Any]:
    if mode == "body":
        return {"body": BODY}
    ras, decs = track(n)
    return {"target_ras": ras, "target_decs": decs}


def runs(visible: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    """First and last sample of each visibility window: a run of visible
    samples, more than one sample long unless it reaches the end."""
    windows, start = [], None
    for i, seen in enumerate(visible):
        if seen and start is None:
            start = i
        elif not seen and start is not None:
            if i - 1 != start:
                windows.append((start, i - 1))
            start = None
    if start is not None:
        windows.append((start, len(visible) - 1))
    return windows


def flipped(
    components: dict[str, npt.NDArray[np.bool_]], before: int, after: int
) -> list[str] | None:
    """The rules whose own state differs between two samples."""
    return sorted(k for k, v in components.items() if v[before] != v[after]) or None


def assert_matches_elementwise(
    result: MovingVisibilityResult, reference: Any, times: Any
) -> None:
    """Flags, windows, causes and values are those of the paired evaluation."""
    violated = np.asarray(reference.constraint_array)
    np.testing.assert_array_equal(result.constraint_array, violated)
    np.testing.assert_array_equal(result.visibility_flags, ~violated)
    assert result.all_satisfied == (not violated.any())
    components = reference.component_violated
    expected = [
        (
            times[first],
            times[last],
            flipped(components, first - 1, first) if first else None,
            flipped(components, last, last + 1) if last + 1 < len(violated) else None,
        )
        for first, last in runs(~violated)
    ]
    assert [
        (w.start_time, w.end_time, w.start_cause, w.end_cause)
        for w in result.visibility
    ] == expected
    assert result.cause_value_keys == reference.cause_value_keys
    assert result.constraint_values.keys() == reference.constraint_values.keys()
    for key, values in reference.constraint_values.items():
        np.testing.assert_array_equal(result.constraint_values[key], values)


def fixed_roll_flags(
    constraint: RustConstraintMixin, ephem: Any, apparent: bool, mode: str
) -> npt.NDArray[np.bool_]:
    """The flags of the whole track held at each roll of the sweep grid."""
    kwargs = target(mode, len(ephem.timestamp))
    return np.array(
        [
            constraint.evaluate_moving_body(
                ephem, apparent=apparent, target_roll=roll, **kwargs
            ).constraint_array
            for roll in ROLL_GRID
        ]
    )


def test_roll_zero_differed_from_every_roll(spacecraft: Any) -> None:
    """Without a roll the track is swept, not evaluated at one roll: roll 0
    violates samples that another roll clears."""
    constraint = roll_dependent()
    ras, decs = track(len(spacecraft.timestamp))
    swept = constraint.evaluate_moving_body(spacecraft, ras, decs, apparent=True)
    at_zero = constraint.evaluate_moving_body(
        spacecraft, ras, decs, apparent=True, target_roll=0.0
    )
    paired = constraint.in_constraint_elementwise(
        spacecraft, ras, decs, times=spacecraft.timestamp, apparent=True
    )
    np.testing.assert_array_equal(swept.constraint_array, paired)
    cleared = np.array(at_zero.constraint_array) & ~paired
    assert cleared.sum() > 10
    assert paired.any() and not paired.all()


@pytest.mark.parametrize("apparent", [False, True])
@pytest.mark.parametrize("mode", ["track", "body"])
def test_free_roll_is_violated_only_at_every_roll(
    spacecraft: Any, apparent: bool, mode: str
) -> None:
    constraint = roll_dependent()
    swept = constraint.evaluate_moving_body(
        spacecraft,
        apparent=apparent,
        n_roll_samples=N_ROLLS,
        **target(mode, len(spacecraft.timestamp)),
    )
    held = fixed_roll_flags(constraint, spacecraft, apparent, mode)
    every_roll = held.all(axis=0)
    np.testing.assert_array_equal(swept.constraint_array, every_roll)
    # The geometry separates the sweep from any single roll.
    assert every_roll.any() and not every_roll.all()
    assert (held[0] & ~every_roll).any()
    assert len(swept.visibility) >= 1


@pytest.mark.parametrize("apparent", [False, True])
@pytest.mark.parametrize("mode", ["track", "body"])
@pytest.mark.parametrize("rolls", ["free", "each", "mixed"])
def test_matches_elementwise(
    spacecraft: Any, apparent: bool, mode: str, rolls: str
) -> None:
    if apparent and mode == "body":
        pytest.skip("an apparent body's place cannot be passed as a catalogue target")
    constraint = roll_dependent()
    n = len(spacecraft.timestamp)
    target_rolls: list[float | None] | None = None
    if rolls != "free":
        target_rolls = list(np.random.default_rng(7).uniform(0, 360, n))
    if target_rolls is not None and rolls == "mixed":
        target_rolls[::3] = [None] * len(target_rolls[::3])
    result = constraint.evaluate_moving_body(
        spacecraft,
        apparent=apparent,
        target_rolls=target_rolls,
        n_roll_samples=N_ROLLS,
        **target(mode, n),
    )
    reference = constraint.evaluate_elementwise(
        spacecraft,
        result.ras,
        result.decs,
        times=spacecraft.timestamp,
        target_rolls=target_rolls,
        n_roll_samples=N_ROLLS,
        apparent=apparent,
    )
    assert_matches_elementwise(result, reference, spacecraft.timestamp)
    assert reference.constraint_array.any() and not reference.constraint_array.all()


@pytest.mark.parametrize("apparent", [False, True])
@pytest.mark.parametrize("mode", ["track", "body"])
def test_each_sample_at_its_own_roll(
    spacecraft: Any, apparent: bool, mode: str
) -> None:
    constraint = roll_dependent()
    n = len(spacecraft.timestamp)
    steps = np.random.default_rng(11).integers(0, N_ROLLS, n)
    result = constraint.evaluate_moving_body(
        spacecraft,
        apparent=apparent,
        target_rolls=ROLL_GRID[steps].tolist(),
        **target(mode, n),
    )
    held = fixed_roll_flags(constraint, spacecraft, apparent, mode)
    expected = held[steps, np.arange(n)]
    np.testing.assert_array_equal(result.constraint_array, expected)
    assert expected.any() and not expected.all()


@pytest.mark.parametrize("apparent", [False, True])
def test_default_sweep_matches_elementwise(spacecraft: Any, apparent: bool) -> None:
    constraint = roll_dependent()
    ras, decs = track(len(spacecraft.timestamp))
    result = constraint.evaluate_moving_body(spacecraft, ras, decs, apparent=apparent)
    reference = constraint.evaluate_elementwise(
        spacecraft, ras, decs, times=spacecraft.timestamp, apparent=apparent
    )
    assert_matches_elementwise(result, reference, spacecraft.timestamp)


def test_explicit_times_select_the_rolls_of_their_samples(spacecraft: Any) -> None:
    constraint = roll_dependent()
    rows = np.arange(10, 70, 3)
    ras, decs = track(len(spacecraft.timestamp))
    times = spacecraft.timestamp[rows]
    rolls = np.random.default_rng(5).uniform(0, 360, len(rows)).tolist()
    result = constraint.evaluate_moving_body(
        spacecraft, ras[rows], decs[rows], times=times, target_rolls=rolls
    )
    reference = constraint.evaluate_elementwise(
        spacecraft, ras[rows], decs[rows], times=times, target_rolls=rolls
    )
    assert_matches_elementwise(result, reference, times)


@pytest.mark.parametrize("apparent", [False, True])
@pytest.mark.parametrize("mode", ["track", "body"])
def test_roll_independent_tree_ignores_rolls(
    spacecraft: Any, apparent: bool, mode: str
) -> None:
    constraint = re.SunConstraint(min_angle=95) | re.EarthLimbConstraint(min_angle=70)
    n = len(spacecraft.timestamp)
    kwargs = target(mode, n)
    plain = constraint.evaluate_moving_body(spacecraft, apparent=apparent, **kwargs)
    rolled = constraint.evaluate_moving_body(
        spacecraft, apparent=apparent, target_rolls=[33.0] * n, **kwargs
    )
    assert rolled == plain
    assert any(plain.constraint_array) and not all(plain.constraint_array)


def test_roll_arguments_are_validated(spacecraft: Any) -> None:
    constraint = roll_dependent()
    n = len(spacecraft.timestamp)
    ras, decs = track(n)
    with pytest.raises(ValueError, match="one entry per sample"):
        constraint.evaluate_moving_body(spacecraft, ras, decs, target_rolls=[0.0])
    with pytest.raises(ValueError, match="one entry per sample"):
        constraint.evaluate_moving_body(
            spacecraft, body=BODY, target_rolls=[0.0] * (n - 1)
        )
    with pytest.raises(ValueError, match="target_roll.*target_rolls"):
        constraint.evaluate_moving_body(
            spacecraft, ras, decs, target_roll=0.0, target_rolls=[0.0] * n
        )
    with pytest.raises(ValueError, match="n_roll_samples"):
        constraint.evaluate_moving_body(spacecraft, ras, decs, n_roll_samples=0)
    with pytest.raises(ValueError, match="finite"):
        constraint.evaluate_moving_body(
            spacecraft, ras, decs, target_rolls=[float("nan")] * n
        )
