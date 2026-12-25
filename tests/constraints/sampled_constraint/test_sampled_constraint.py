"""
Test suite for SampledConstraint: violation flags supplied by the caller.
"""

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

import rust_ephem
from rust_ephem import (
    Constraint,
    EarthLimbConstraint,
    MoonConstraint,
    SampledConstraint,
    SunConstraint,
)
from rust_ephem.constraint_toml import parse_constraint_toml
from rust_ephem.constraints import (
    AtLeastConstraint,
    BoresightOffsetConstraint,
    CombinedConstraintConfig,
    ConstraintResult,
    OrConstraint,
    RustConstraintMixin,
    SolarRollConstraint,
)

HOUR = timedelta(hours=1)
MINUTE = timedelta(minutes=1)

MONTH_START = datetime(2024, 1, 1, tzinfo=timezone.utc)
MONTH_END = MONTH_START + 30 * 24 * HOUR
# A target the Sun and the Moon each close on during the month.
MONTH_RA, MONTH_DEC = 345.0, -8.0
# The caller's condition holds from between two hourly samples to between two
# others, in the middle of the first visible stretch.
BLOCK_START = MONTH_START + 100.5 * HOUR
BLOCK_END = MONTH_START + 120.5 * HOUR

ORBIT_START = datetime(2025, 11, 13, 6, tzinfo=timezone.utc)
_TLE1 = "1 28485U 04047A   25317.24527149  .00068512  00000+0  12522-2 0  9999"
_TLE2 = "2 28485  20.5556  25.5469 0004740 206.7882 153.2316 15.47667717153136"
# Coarse enough to keep the sweeps cheap.
_N_ROLL_SAMPLES = 24


@pytest.fixture
def month(ensure_planetary_data: None) -> rust_ephem.GroundEphemeris:
    """Thirty days sampled every hour (721 samples)."""
    return rust_ephem.GroundEphemeris(
        latitude=34.0,
        longitude=-118.0,
        height=100.0,
        begin=MONTH_START,
        end=MONTH_END,
        step_size=3600,
    )


@pytest.fixture
def orbit(ensure_planetary_data: None) -> rust_ephem.TLEEphemeris:
    """Two hours of a low Earth orbit sampled every 2 minutes (61 samples)."""
    return rust_ephem.TLEEphemeris(
        _TLE1, _TLE2, ORBIT_START, ORBIT_START + 2 * HOUR, 120
    )


def _month_block() -> SampledConstraint:
    return SampledConstraint(
        times=[MONTH_START, BLOCK_START, BLOCK_END, MONTH_END],
        violated=[False, True, False, False],
    )


def _orbit_steps() -> SampledConstraint:
    """Clear, violated from 06:31, clear from 07:00, violated at 08:00."""
    return SampledConstraint(
        times=[
            ORBIT_START,
            ORBIT_START + 31 * MINUTE,
            ORBIT_START + 60 * MINUTE,
            ORBIT_START + 120 * MINUTE,
        ],
        violated=[False, True, False, True],
    )


def _step_flags(
    constraint: SampledConstraint, times: Sequence[datetime]
) -> npt.NDArray[np.bool_]:
    """The flags worked out by hand: the latest sample at or before each time."""
    flags = []
    for time in times:
        held = [
            flag
            for sample, flag in zip(constraint.times, constraint.violated)
            if sample <= time
        ]
        flags.append(held[-1])
    return np.array(flags)


def _mask(result: ConstraintResult) -> npt.NDArray[np.bool_]:
    return np.asarray(result.constraint_array, dtype=bool)


def _visible_runs(
    violated: npt.NDArray[np.bool_], times: Sequence[datetime]
) -> list[tuple[datetime, datetime]]:
    """First and last time of each run of unviolated samples."""
    runs = []
    start = None
    for i, flag in enumerate(violated):
        if not flag and start is None:
            start = i
        if flag and start is not None:
            runs.append((times[start], times[i - 1]))
            start = None
    if start is not None:
        runs.append((times[start], times[-1]))
    return runs


class TestValidation:
    def test_numpy_samples_are_immutable_utc(self) -> None:
        times = np.array(
            ["2024-01-01T00:00", "2024-01-01T01:00"], dtype="datetime64[ns]"
        )
        flags = np.array([True, False])
        sampled = SampledConstraint(times=times, violated=flags)
        flags[0] = False
        assert sampled.times == (MONTH_START, MONTH_START + HOUR)
        assert sampled.violated == (True, False)
        with pytest.raises(TypeError):
            cast(Any, sampled.violated)[0] = False
        with pytest.raises(ValidationError):
            sampled.times = (MONTH_START,)

    @pytest.mark.parametrize(
        "time, flag",
        [
            (1704067200, False),
            (np.datetime64("NaT", "us"), False),
            (MONTH_START, "yes"),
            (MONTH_START, 1),
        ],
    )
    def test_no_implicit_coercion(self, time: Any, flag: Any) -> None:
        with pytest.raises(ValidationError):
            SampledConstraint(times=[time], violated=[flag])

    def test_fields(self) -> None:
        constraint = _month_block()
        assert constraint.type == "sampled"
        assert constraint.times[1] == BLOCK_START
        assert constraint.violated == (False, True, False, False)

    @pytest.mark.parametrize(
        "times, violated",
        [
            ([], []),
            ([MONTH_START], []),
            ([MONTH_START, MONTH_END], [True]),
            ([MONTH_START, MONTH_START], [True, False]),
            ([MONTH_END, MONTH_START], [True, False]),
            ([datetime(2024, 1, 1)], [True]),
        ],
    )
    def test_bad_samples_are_rejected(
        self, times: list[datetime], violated: list[bool]
    ) -> None:
        with pytest.raises(ValueError):
            SampledConstraint(times=times, violated=violated)

    def test_times_are_compared_as_instants(self) -> None:
        east = timezone(timedelta(hours=5))
        # 05:00+05:00 is the instant 00:00 UTC: not later than the first.
        with pytest.raises(ValidationError, match="strictly increasing"):
            SampledConstraint(
                times=[MONTH_START, MONTH_START.astimezone(east)],
                violated=[True, False],
            )

    @pytest.mark.parametrize(
        "payload, message",
        [
            ('"times": [], "violated": []', "at least one sample"),
            (
                '"times": ["2024-01-01T00:00:00Z"], "violated": []',
                "same length",
            ),
            (
                '"times": ["2024-01-01T01:00:00Z", "2024-01-01T00:00:00Z"],'
                + ' "violated": [true, false]',
                "strictly increasing",
            ),
        ],
    )
    def test_native_constraint_rejects_bad_samples(
        self, payload: str, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            Constraint.from_json(f'{{"type": "sampled", {payload}}}')


class TestStepSemantics:
    def test_each_sample_holds_until_the_next(
        self, orbit: rust_ephem.TLEEphemeris
    ) -> None:
        constraint = _orbit_steps()
        result = constraint.evaluate(orbit, target_ra=10.0, target_dec=20.0)
        minutes = np.arange(0, 121, 2)
        # 06:31 is between samples, so the flag is first seen at 06:32; 07:00
        # and 08:00 are evaluated times, where the new flag already holds.
        expected = ((minutes >= 31) & (minutes < 60)) | (minutes == 120)
        np.testing.assert_array_equal(_mask(result), expected)
        np.testing.assert_array_equal(
            _mask(result), _step_flags(constraint, list(result.timestamps))
        )

    def test_evaluated_times_off_the_sample_grid(
        self, orbit: rust_ephem.TLEEphemeris
    ) -> None:
        constraint = _orbit_steps()
        times = [
            ORBIT_START + 30.5 * MINUTE,
            ORBIT_START + 31 * MINUTE,
            ORBIT_START + 31.25 * MINUTE,
            ORBIT_START + 59.75 * MINUTE,
            ORBIT_START + 60 * MINUTE,
        ]
        expected = [False, True, True, True, False]
        assert constraint.in_constraint(times, orbit, 10.0, 20.0) == expected
        result = constraint.evaluate(orbit, 10.0, 20.0, times=times)
        assert _mask(result).tolist() == expected
        for time, flag in zip(times, expected):
            assert constraint.in_constraint(time, orbit, 10.0, 20.0) is flag

    def test_windows_and_causes_of_a_lone_constraint(
        self, orbit: rust_ephem.TLEEphemeris
    ) -> None:
        result = _orbit_steps().evaluate(orbit, target_ra=10.0, target_dec=20.0)
        windows = [
            (w.start_time, w.end_time, w.start_cause, w.end_cause)
            for w in result.visibility
        ]
        assert windows == [
            (ORBIT_START, ORBIT_START + 30 * MINUTE, None, ["sampled"]),
            (
                ORBIT_START + 60 * MINUTE,
                ORBIT_START + 118 * MINUTE,
                ["sampled"],
                ["sampled"],
            ),
        ]
        assert not result.all_satisfied
        assert [(v.start_time, v.end_time) for v in result.violations] == [
            (ORBIT_START + 32 * MINUTE, ORBIT_START + 58 * MINUTE),
            (ORBIT_START + 120 * MINUTE, ORBIT_START + 120 * MINUTE),
        ]

    def test_reports_no_values(self, orbit: rust_ephem.TLEEphemeris) -> None:
        result = _orbit_steps().evaluate(orbit, target_ra=10.0, target_dec=20.0)
        assert result.constraint_values == {}
        assert result.cause_value_keys == {"sampled": []}

    def test_same_on_another_ephemeris_type(
        self, month: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = _month_block()
        result = constraint.evaluate(month, MONTH_RA, MONTH_DEC)
        hours = np.arange(721)
        np.testing.assert_array_equal(_mask(result), (hours >= 101) & (hours <= 120))


class TestUncoveredTimes:
    def test_expensive_branch_cannot_hide_missing_samples(
        self, orbit: rust_ephem.TLEEphemeris
    ) -> None:
        from ..roll_offsets.test_roll_offsets import stray

        short = SampledConstraint(times=[ORBIT_START], violated=[False])
        always = SunConstraint(min_angle=180.0)
        tree = always | (short & stray())
        with pytest.raises(ValueError, match="60 of 61 evaluated times"):
            tree.in_constraint_batch(orbit, [10.0], [20.0])
        with pytest.raises(ValueError, match="outside the sampled span"):
            tree.in_constraint_elementwise(
                orbit, [10.0], [20.0], times=[ORBIT_START + MINUTE]
            )
        with pytest.raises(ValueError, match="outside the sampled span"):
            tree.evaluate_grid(orbit, [10.0], [20.0])
        assert tree.in_constraint_batch(orbit, [10.0], [20.0], indices=[0]).all()

    def test_time_after_the_last_sample_raises(
        self, orbit: rust_ephem.TLEEphemeris
    ) -> None:
        short = SampledConstraint(
            times=[ORBIT_START, ORBIT_START + 60 * MINUTE], violated=[False, True]
        )
        with pytest.raises(ValueError) as error:
            short.evaluate(orbit, target_ra=10.0, target_dec=20.0)
        message = str(error.value)
        assert "30 of 61 evaluated times" in message
        assert "first 2025-11-13T07:02:00Z" in message
        assert "last 2025-11-13T08:00:00Z" in message
        assert "2025-11-13T06:00:00Z to 2025-11-13T07:00:00Z" in message

    def test_time_before_the_first_sample_raises(
        self, orbit: rust_ephem.TLEEphemeris
    ) -> None:
        late = SampledConstraint(
            times=[ORBIT_START + 1 * MINUTE, ORBIT_START + 2 * HOUR],
            violated=[False, False],
        )
        with pytest.raises(ValueError, match="1 of 61 evaluated times"):
            late.in_constraint_batch(orbit, [10.0], [20.0])
        with pytest.raises(ValueError, match="first 2025-11-13T06:00:30Z"):
            late.in_constraint(ORBIT_START + 0.5 * MINUTE, orbit, 10.0, 20.0)

    def test_covered_times_evaluate(self, orbit: rust_ephem.TLEEphemeris) -> None:
        short = SampledConstraint(
            times=[ORBIT_START, ORBIT_START + 60 * MINUTE], violated=[False, True]
        )
        # The last sample holds at its own time and no later.
        result = short.evaluate(orbit, 10.0, 20.0, indices=list(range(31)))
        assert _mask(result).tolist() == [False] * 30 + [True]

    def test_uncovered_time_raises_inside_a_combination(
        self, orbit: rust_ephem.TLEEphemeris
    ) -> None:
        short = SampledConstraint(
            times=[ORBIT_START, ORBIT_START + 60 * MINUTE], violated=[False, True]
        )
        tree = SunConstraint(min_angle=45.0) | short
        with pytest.raises(ValueError, match="outside the sampled span"):
            tree.evaluate_batch(orbit, [10.0, 100.0], [20.0, -30.0])


class TestCombinations:
    def test_sampled_leaf_closes_a_window_mid_stretch(
        self, month: rust_ephem.GroundEphemeris
    ) -> None:
        """The motivating use: an outside condition beside Sun and Moon limits."""
        limits = SunConstraint(min_angle=45.0) | MoonConstraint(min_angle=20.0)
        sampled = _month_block()

        alone = limits.evaluate(month, MONTH_RA, MONTH_DEC)
        times = list(alone.timestamps)
        library_flags = _mask(alone)
        sampled_flags = np.array([BLOCK_START <= t < BLOCK_END for t in times])
        # The condition holds inside a stretch the limits leave visible.
        assert not library_flags[95:126].any()
        assert sampled_flags[101:121].all() and sampled_flags.sum() == 20

        result = (limits | sampled).evaluate(month, MONTH_RA, MONTH_DEC)
        expected_flags = library_flags | sampled_flags
        np.testing.assert_array_equal(_mask(result), expected_flags)

        windows = result.visibility
        assert [(w.start_time, w.end_time) for w in windows] == _visible_runs(
            expected_flags, times
        )

        # The edges the sampled leaf makes carry its tag.
        last_before = MONTH_START + 100 * HOUR
        first_after = MONTH_START + 121 * HOUR
        assert windows[0].start_time == MONTH_START
        assert windows[0].end_time == last_before
        assert windows[0].end_cause == ["sampled"]
        assert windows[1].start_time == first_after
        assert windows[1].start_cause == ["sampled"]

        # Every other edge keeps the cause it has without the sampled leaf.
        starts = {w.start_time: w.start_cause for w in alone.visibility}
        ends = {w.end_time: w.end_cause for w in alone.visibility}
        assert windows[0].start_cause == starts[MONTH_START]
        assert windows[1].end_cause == ends[windows[1].end_time]
        for window in windows[2:]:
            assert window.start_cause == starts[window.start_time]
            assert window.end_cause == ends[window.end_time]
        others = [windows[1].end_cause] + [
            cause for w in windows[2:] for cause in (w.start_cause, w.end_cause)
        ]
        assert ["sun"] in others and ["moon"] in others
        assert ["sampled"] not in others

    def test_evaluate_batch_equals_hand_combination(
        self, month: rust_ephem.GroundEphemeris
    ) -> None:
        limits = SunConstraint(min_angle=45.0) | MoonConstraint(min_angle=20.0)
        sampled = _month_block()
        ras = [345.0, 336.0, 340.0, 120.0]
        decs = [-8.0, -10.0, -5.0, 35.0]

        library_flags = limits.in_constraint_batch(month, ras, decs)
        times = list(month.timestamp)
        sampled_flags = _step_flags(sampled, times)
        expected = library_flags | sampled_flags[np.newaxis, :]
        # Not every target is clear when the condition starts to hold.
        assert library_flags.any(axis=1).sum() >= 3
        assert not np.array_equal(expected, library_flags)

        tree = limits | sampled
        np.testing.assert_array_equal(
            tree.in_constraint_batch(month, ras, decs), expected
        )
        results = tree.evaluate_batch(month, ras, decs)
        for result, row in zip(results, expected):
            np.testing.assert_array_equal(_mask(result), row)
            assert [(w.start_time, w.end_time) for w in result.visibility] == (
                _visible_runs(row, times)
            )
        np.testing.assert_array_equal(
            tree.violated_count(month, ras, decs), expected.sum(axis=1)
        )

    def test_same_flags_for_every_target(self, orbit: rust_ephem.TLEEphemeris) -> None:
        constraint = _orbit_steps()
        mask = constraint.in_constraint_batch(
            orbit, [10.0, 100.0, 200.0], [20.0, -30.0, 5.0]
        )
        assert mask.shape == (3, 61)
        assert (mask == mask[0]).all()
        grid = constraint.evaluate_grid(orbit, [10.0, 100.0], [20.0, -30.0])
        np.testing.assert_array_equal(grid.constraint_array, mask[:2])

    def test_negation(self, orbit: rust_ephem.TLEEphemeris) -> None:
        constraint = _orbit_steps()
        flags = _mask(constraint.evaluate(orbit, 10.0, 20.0))
        result = (~constraint).evaluate(orbit, target_ra=10.0, target_dec=20.0)
        np.testing.assert_array_equal(_mask(result), ~flags)
        assert [
            (w.start_time, w.end_time, w.start_cause, w.end_cause)
            for w in result.visibility
        ] == [
            (
                ORBIT_START + 32 * MINUTE,
                ORBIT_START + 58 * MINUTE,
                ["not.sampled"],
                ["not.sampled"],
            ),
            (ORBIT_START + 2 * HOUR, ORBIT_START + 2 * HOUR, ["not.sampled"], None),
        ]

    def test_and_and_at_least(self, orbit: rust_ephem.TLEEphemeris) -> None:
        constraint = _orbit_steps()
        sun = SunConstraint(min_angle=45.0)
        limb = EarthLimbConstraint(min_angle=20.0)
        ras, decs = [10.0, 100.0, 200.0], [20.0, -30.0, 5.0]
        flags = constraint.in_constraint_batch(orbit, ras, decs)
        sun_flags = sun.in_constraint_batch(orbit, ras, decs)
        limb_flags = limb.in_constraint_batch(orbit, ras, decs)
        assert limb_flags.any() and not limb_flags.all()

        np.testing.assert_array_equal(
            (limb & constraint).in_constraint_batch(orbit, ras, decs),
            limb_flags & flags,
        )
        two_of_three = AtLeastConstraint(
            min_violated=2, constraints=[sun, limb, constraint]
        )
        count = flags.astype(int) + sun_flags + limb_flags
        np.testing.assert_array_equal(
            two_of_three.in_constraint_batch(orbit, ras, decs), count >= 2
        )

    def test_repeated_leaves_are_numbered(self, orbit: rust_ephem.TLEEphemeris) -> None:
        first = _orbit_steps()
        second = SampledConstraint(
            times=[ORBIT_START, ORBIT_START + 90 * MINUTE, ORBIT_START + 2 * HOUR],
            violated=[False, True, True],
        )
        result = (first | second).evaluate(orbit, target_ra=10.0, target_dec=20.0)
        assert result.cause_value_keys == {"sampled": [], "sampled_2": []}
        causes = [(w.start_cause, w.end_cause) for w in result.visibility]
        assert causes == [(None, ["sampled"]), (["sampled"], ["sampled_2"])]


class TestEvaluationMethods:
    def test_elementwise_reports_the_component(
        self, month: rust_ephem.GroundEphemeris
    ) -> None:
        sampled = _month_block()
        tree = SunConstraint(min_angle=45.0) | MoonConstraint(min_angle=20.0) | sampled
        # Pairs of a target and a time, the times between hourly samples.
        times = [MONTH_START + hours * HOUR for hours in (50.25, 100.75, 110.5, 121.0)]
        ras = [MONTH_RA] * 4
        decs = [MONTH_DEC] * 4
        expected = [False, True, True, False]

        result = tree.evaluate_elementwise(month, ras, decs, times)
        assert result.component_order == ["sun", "moon", "sampled"]
        assert result.component_violated["sampled"].tolist() == expected
        assert not result.component_violated["sun"].any()
        assert result.constraint_array.tolist() == expected
        assert result.first_violated.tolist() == ["", "sampled", "sampled", ""]
        assert result.cause_value_keys["sampled"] == []
        assert not any("sampled" in key for key in result.constraint_values)
        assert (
            tree.in_constraint_elementwise(month, ras, decs, times).tolist() == expected
        )

    def test_moving_body(self, orbit: rust_ephem.TLEEphemeris) -> None:
        sampled = _orbit_steps()
        limb = EarthLimbConstraint(min_angle=20.0)
        ras = np.linspace(200.0, 230.0, 61)
        decs = np.linspace(5.0, 25.0, 61)
        limb_flags = np.asarray(
            limb.evaluate_moving_body(
                orbit, target_ras=ras, target_decs=decs
            ).constraint_array
        )
        assert limb_flags.any() and not limb_flags.all()
        times = list(orbit.timestamp)
        expected = limb_flags | _step_flags(sampled, times)
        assert not np.array_equal(expected, limb_flags)

        result = (limb | sampled).evaluate_moving_body(
            orbit, target_ras=ras, target_decs=decs
        )
        np.testing.assert_array_equal(np.asarray(result.constraint_array), expected)
        assert [(w.start_time, w.end_time) for w in result.visibility] == (
            _visible_runs(expected, times)
        )

    def test_field_of_regard(self, orbit: rust_ephem.TLEEphemeris) -> None:
        sampled = _orbit_steps()
        clear = sampled.instantaneous_field_of_regard(
            orbit, time=ORBIT_START + 10 * MINUTE, n_points=2000
        )
        blocked = sampled.instantaneous_field_of_regard(
            orbit, time=ORBIT_START + 40 * MINUTE, n_points=2000
        )
        assert clear == pytest.approx(4.0 * np.pi)
        assert blocked == 0.0


class TestRoll:
    def test_does_not_make_a_tree_roll_dependent(self) -> None:
        sampled = _orbit_steps()
        sun = SunConstraint(min_angle=45.0)
        roll = SolarRollConstraint(tolerance_deg=20.0)
        # Only a roll-dependent tree is swept over rolls.
        assert not cast(Any, sampled)._is_roll_dependent()
        assert not cast(Any, sun | sampled)._is_roll_dependent()
        assert cast(Any, roll | sampled)._is_roll_dependent()

    def test_explicit_roll_does_not_change_it(
        self, orbit: rust_ephem.TLEEphemeris
    ) -> None:
        sampled = _orbit_steps()
        flags = _mask(sampled.evaluate(orbit, 10.0, 20.0))
        for roll in (0.0, 33.0, 270.0):
            rolled = sampled.evaluate(orbit, 10.0, 20.0, target_roll=roll)
            np.testing.assert_array_equal(_mask(rolled), flags)

    def test_roll_range_with_a_solar_roll_limit(
        self, orbit: rust_ephem.TLEEphemeris
    ) -> None:
        roll = SolarRollConstraint(tolerance_deg=20.0)
        tree = roll | _orbit_steps()
        clear_time = ORBIT_START + 10 * MINUTE
        blocked_time = ORBIT_START + 40 * MINUTE

        allowed = roll.roll_range(clear_time, orbit, 10.0, 20.0)
        assert allowed
        # Where the flag is clear the roll limit alone decides.
        assert tree.roll_range(clear_time, orbit, 10.0, 20.0) == allowed
        # Where it is violated no roll helps.
        assert roll.roll_range(blocked_time, orbit, 10.0, 20.0)
        assert tree.roll_range(blocked_time, orbit, 10.0, 20.0) == []

    def test_sweep_retains_the_first_clear_or_least_blocked_causes(
        self, orbit: rust_ephem.TLEEphemeris
    ) -> None:
        # One of the 15-degree steps always satisfies this solar limit.
        roll = SolarRollConstraint(tolerance_deg=10.0)
        schedule = _orbit_steps()
        ras, decs = [10.0, 100.0], [20.0, -30.0]
        flags = schedule.in_constraint_batch(orbit, ras, decs)
        first = roll.in_constraint_batch(orbit, ras, decs, target_rolls=[0.0, 0.0])
        assert (first & ~flags).any() and (first & flags).any()

        # OR stays blocked during the schedule. Its best witness still
        # clears the solar limit, leaving only the schedule as a cause.
        either = (roll | schedule).evaluate_grid(
            orbit, ras, decs, n_roll_samples=_N_ROLL_SAMPLES
        )
        np.testing.assert_array_equal(either.constraint_array, flags)
        np.testing.assert_array_equal(either.component_violated["sampled"], flags)
        assert not either.component_violated["solar_roll"].any()

        # AND clears on the first roll outside the schedule. An even
        # better later roll must not replace that first witness.
        both = (roll & schedule).evaluate_grid(
            orbit, ras, decs, n_roll_samples=_N_ROLL_SAMPLES
        )
        assert not both.constraint_array.any()
        np.testing.assert_array_equal(both.component_violated["sampled"], flags)
        np.testing.assert_array_equal(
            both.component_violated["solar_roll"], first & ~flags
        )

    def test_free_roll_sweep_with_a_boresight_offset(
        self, orbit: rust_ephem.TLEEphemeris
    ) -> None:
        sampled = _orbit_steps()
        offset = BoresightOffsetConstraint(
            constraint=EarthLimbConstraint(min_angle=20.0), pitch_deg=30.0
        )
        ras, decs = [10.0, 100.0, 200.0], [20.0, -30.0, 5.0]
        swept = offset.in_constraint_batch(
            orbit, ras, decs, n_roll_samples=_N_ROLL_SAMPLES
        )
        assert swept.any() and not swept.all()
        flags = _step_flags(sampled, list(orbit.timestamp))
        expected = swept | flags[np.newaxis, :]
        assert not np.array_equal(expected, swept)

        tree = offset | sampled
        np.testing.assert_array_equal(
            tree.in_constraint_batch(orbit, ras, decs, n_roll_samples=_N_ROLL_SAMPLES),
            expected,
        )
        result = tree.evaluate(orbit, ras[0], decs[0], n_roll_samples=_N_ROLL_SAMPLES)
        np.testing.assert_array_equal(_mask(result), expected[0])
        causes = [(w.start_cause, w.end_cause) for w in result.visibility]
        assert causes == [(None, ["earth_limb"]), (["sampled"], ["earth_limb"])]

    def test_unaffected_by_an_enclosing_boresight_offset(
        self, orbit: rust_ephem.TLEEphemeris
    ) -> None:
        sampled = _orbit_steps()
        flags = _mask(sampled.evaluate(orbit, 10.0, 20.0))
        offset = BoresightOffsetConstraint(constraint=sampled, pitch_deg=30.0)
        swept = offset.evaluate(orbit, 10.0, 20.0, n_roll_samples=_N_ROLL_SAMPLES)
        fixed = offset.evaluate(orbit, 10.0, 20.0, target_roll=33.0)
        np.testing.assert_array_equal(_mask(swept), flags)
        np.testing.assert_array_equal(_mask(fixed), flags)


class TestSerialization:
    def _trees(self) -> list[RustConstraintMixin]:
        sampled = _orbit_steps()
        return [
            sampled,
            ~sampled,
            OrConstraint(constraints=[SunConstraint(min_angle=45.0), sampled]),
            BoresightOffsetConstraint(constraint=sampled, pitch_deg=2.0),
        ]

    def test_json_round_trip(self) -> None:
        sampled = _orbit_steps()
        text = sampled.model_dump_json()
        assert '"type":"sampled"' in text
        assert '"2025-11-13T06:31:00Z"' in text
        assert SampledConstraint.model_validate_json(text) == sampled
        for tree in self._trees():
            loaded = CombinedConstraintConfig.validate_json(tree.model_dump_json())
            assert loaded == tree

    def test_native_constraint_from_json(self, orbit: rust_ephem.TLEEphemeris) -> None:
        sampled = _orbit_steps()
        tree = SunConstraint(min_angle=45.0) | sampled
        native = Constraint.from_json(tree.model_dump_json())
        np.testing.assert_array_equal(
            np.asarray(native.evaluate(orbit, 100.0, -30.0).constraint_array),
            _mask(tree.evaluate(orbit, 100.0, -30.0)),
        )
        # A time given with an offset is read as the same instant.
        offset = Constraint.from_json(
            '{"type": "sampled", "times": ["2025-11-13T08:00:00+02:00", '
            '"2025-11-13T09:01:00+02:00", "2025-11-13T10:00:00+02:00"], '
            '"violated": [false, true, true]}'
        )
        hand = np.arange(0, 121, 2) >= 61
        np.testing.assert_array_equal(
            np.asarray(offset.evaluate(orbit, 10.0, 20.0).constraint_array), hand
        )

    def test_toml_round_trip(self) -> None:
        for tree in self._trees():
            assert parse_constraint_toml(tree.to_toml()) == tree


@pytest.mark.parametrize("apparent", [False, True])
def test_mixed_tree_reuses_samples_at_different_rolls(
    orbit: rust_ephem.TLEEphemeris, monkeypatch: pytest.MonkeyPatch, apparent: bool
) -> None:
    """Scalar rolls use the cached backend even when another leaf rotates."""
    tree = _orbit_steps() | SolarRollConstraint(tolerance_deg=35, roll_deg=18)
    ras, decs = [15.0, 123.0, 200.0], [15.0, -23.0, 0.0]
    times = list(orbit.timestamp[:3])
    sky: dict[str, Any] = {"index": 0, "n_points": 256, "apparent": apparent}
    fixed = cast(Any, tree)._to_rust_constraint(target_roll=78.0)
    expected_sky = fixed.instantaneous_field_of_regard(orbit, **sky)
    expected_track = fixed.evaluate_moving_body(
        orbit, ras, decs, times, apparent=apparent
    )
    # Populate the fixed and free caches before forbidding any serialization.
    tree.evaluate(orbit, 15.0, 15.0, target_roll=12.0)
    tree.evaluate(orbit, 15.0, 15.0, n_roll_samples=4)

    def unexpected_serialization(*args: Any, **kwargs: Any) -> None:
        pytest.fail("cached sample arrays were serialized again")

    monkeypatch.setattr(RustConstraintMixin, "model_dump", unexpected_serialization)
    monkeypatch.setattr(
        RustConstraintMixin, "model_dump_json", unexpected_serialization
    )
    tree.in_constraint_batch(orbit, ras, decs, n_roll_samples=4)
    assert tree.instantaneous_field_of_regard(
        orbit, target_roll=78.0, **sky
    ) == pytest.approx(expected_sky)
    track = tree.evaluate_moving_body(
        orbit, ras, decs, times, target_roll=78.0, apparent=apparent
    )
    np.testing.assert_array_equal(
        track.constraint_array, expected_track.constraint_array
    )
    assert track.constraint_name == expected_track.constraint_name
    assert track.cause_value_keys == expected_track.cause_value_keys
    for name, expected in expected_track.constraint_values.items():
        np.testing.assert_allclose(track.constraint_values[name], expected, atol=1e-12)


@pytest.mark.parametrize("apparent", [False, True])
def test_circular_catalogue_track_ignores_roll_but_validates_it(
    orbit: rust_ephem.TLEEphemeris, apparent: bool
) -> None:
    tree = _orbit_steps() | rust_ephem.BrightStarConstraint(
        stars=[(45.0, 10.0)], fov_radius=1.0
    )
    ras = [45.0, 120.0, 45.0, 120.0]
    decs = [10.0] * len(ras)
    times = [orbit.timestamp[i] for i in (0, 2, 17, 34)]
    expected = tree.evaluate_moving_body(orbit, ras, decs, times, apparent=apparent)
    assert list(expected.constraint_array) == [True, False, True, False]
    for rolled in (
        tree.evaluate_moving_body(
            orbit, ras, decs, times, target_roll=17.0, apparent=apparent
        ),
        tree.evaluate_moving_body(
            orbit,
            ras,
            decs,
            times,
            target_rolls=[0.0, None, 18.0, -25.0],
            apparent=apparent,
        ),
    ):
        np.testing.assert_array_equal(
            rolled.constraint_array, expected.constraint_array
        )
        assert rolled.constraint_values == expected.constraint_values
        assert rolled.cause_value_keys == expected.cause_value_keys
    with pytest.raises(ValueError, match="target_rolls"):
        tree.evaluate_moving_body(orbit, ras, decs, times, target_rolls=[17.0])
